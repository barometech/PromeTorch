// PIR-Δ на PromeTorch: слитый CUDA-тренер языковой модели на gated delta rule.
// Модель (как в лаборатории, models.py, mixer "gdn"): эмбеддинг (связан с выходом) → L блоков
// [x += Mix(RMSNorm(x)); x += SwiGLU(RMSNorm(x))] → RMSNorm → логиты.
// Mix: q,k,v,gate,b,a = h·Wᵀ (одно умножение); q,k,v — короткая свёртка k=4 + SiLU; q,k — L2 по
// голове; β = σ(b), g = −e^{A_log}·softplus(a + dt_bias); o = DeltaRule(q,k,v,g,β) (DeltaRuleBF16.cu);
// y = RMSNorm_голова(o)·w ⊙ SiLU(gate); x += y·Woᵀ.
// Смешанная точность как autocast bf16: веса-мастер fp32, умножения bf16 с накоплением fp32,
// остаточный поток fp32. Оптимизатор AdamW (β 0.9/0.95, затухание только у матриц, кроме эмбеддинга),
// обрезка нормы градиента 1.0, прогрев + косинус до 0.1·lr. Несколько GPU — NCCL (данные-параллель).
//
// Сборка:  nvcc -O3 -arch=sm_80 -o train_pir_delta train_pir_delta.cu ../../aten/src/ATen/cuda/DeltaRuleBF16.cu
//          -lcublas [-DPT_NCCL -lnccl]
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#ifdef PT_NCCL
#include <nccl.h>
#endif

typedef __nv_bfloat16 bf16;

extern "C" {
int64_t drb_saved_bytes(int B, int T, int H);
int64_t drb_bwd_scratch_bytes(int B, int T, int H);
int drb_forward(const void* q, const void* k, const void* v, const float* g, const float* beta, void* o, void* saved,
                float* Sfinal, int B, int T, int H, int K, int V, float scale, cudaStream_t st);
int drb_backward(const void* q, const void* k, const void* v, const float* g, const float* beta, const void* dout,
                 const void* saved, void* scratch, void* dq, void* dk, void* dv, float* dg, float* dbeta, int B, int T,
                 int H, int K, int V, float scale, cudaStream_t st);
}

#define CU(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));           \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)
#define CB(x)                                                                                   \
  do {                                                                                          \
    cublasStatus_t s_ = (x);                                                                    \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                                          \
      fprintf(stderr, "cuBLAS %s:%d код %d\n", __FILE__, __LINE__, (int)s_);                    \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

// ---------------------------------------------------------------- размеры
struct Cfg {
  int V = 16064, D = 1024, L = 16, H = 8, HK = 128, F = 2752;
  __host__ __device__ int NIN() const { return 4 * D + 2 * H; }
  // раскладка параметров слоя: блок с затуханием, затем без
  int64_t oWin() const { return 0; }
  int64_t oConv() const { return oWin() + (int64_t)NIN() * D; }
  int64_t oWo() const { return oConv() + 3LL * D * 4; }
  int64_t oWi() const { return oWo() + (int64_t)D * D; }
  int64_t oWo2() const { return oWi() + 2LL * F * D; }
  int64_t decay() const { return oWo2() + (int64_t)D * F; }
  int64_t oN1() const { return decay(); }
  int64_t oN2() const { return oN1() + D; }
  int64_t oAlog() const { return oN2() + D; }
  int64_t oDt() const { return oAlog() + H; }
  int64_t oBb() const { return oDt() + H; }
  int64_t oOnw() const { return oBb() + H; }
  int64_t layer() const { return oOnw() + HK; }
  int64_t oEmb() const { return layer() * L; }
  int64_t oNf() const { return oEmb() + (int64_t)V * D; }
  int64_t total() const { return oNf() + D; }
};

// ---------------------------------------------------------------- GEMM (строчная семантика)
// C[M×N] = alpha·op(A)·op(B) + beta·C;  A,B — bf16, C — bf16 или fp32
static cublasHandle_t g_cb;
static void gemm(bool ta, bool tb, int M, int N, int K, const bf16* A, int lda, const bf16* B, int ldb, void* Cm,
                 int ldc, bool cf32, float alpha, float beta) {
  CB(cublasGemmEx(g_cb, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha, B,
                  CUDA_R_16BF, ldb, A, CUDA_R_16BF, lda, &beta, Cm, cf32 ? CUDA_R_32F : CUDA_R_16BF, ldc,
                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

// ---------------------------------------------------------------- ядра
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16(x)); }  // округление bf16
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float block_sum(float v, float* red) {  // 256 потоков
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
  if (threadIdx.x < 32) t = warp_sum(t);
  if (threadIdx.x == 0) red[8] = t;
  __syncthreads();
  float r = red[8];
  __syncthreads();
  return r;
}

__global__ void k_embed(const int* idx, const float* E, float* x, int D) {
  int64_t m = blockIdx.x;
  const float4* s = (const float4*)(E + (int64_t)idx[m] * D);
  float4* d = (float4*)(x + m * D);
  for (int i = threadIdx.x; i < D / 4; i += blockDim.x) d[i] = s[i];
}
__global__ void k_embed_bwd(const int* idx, const float* dx, float* dE, int D) {
  int64_t m = blockIdx.x;
  float* d = dE + (int64_t)idx[m] * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) atomicAdd(d + i, dx[m * D + i]);
}
// RMSNorm (D=1024, 256 потоков × 4): h = bf16(x·r·w)
__global__ void k_rms_fwd(const float* x, const float* w, bf16* h, float* rs, int D) {
  __shared__ float red[9];
  int64_t m = blockIdx.x;
  float4 a = ((const float4*)(x + m * D))[threadIdx.x];
  float ss = block_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, red);
  float r = rsqrtf(ss / D + 1e-6f);
  if (threadIdx.x == 0) rs[m] = r;
  float4 ww = ((const float4*)w)[threadIdx.x];
  __nv_bfloat162* o = (__nv_bfloat162*)(h + m * D) + threadIdx.x * 2;
  o[0] = __floats2bfloat162_rn(a.x * r * ww.x, a.y * r * ww.y);
  o[1] = __floats2bfloat162_rn(a.z * r * ww.z, a.w * r * ww.w);
}
// обратный: dxo += r·(gw − x̂·⟨gw,x̂⟩/D), gw = dh·w;  dw += Σ dh·x̂.  RB строк на блок
__global__ void k_rms_bwd(const float* dh, const float* x, const float* rs, const float* w, float* dxo, float* dw,
                          int D, int RB) {
  __shared__ float red[9];
  float4 ww = ((const float4*)w)[threadIdx.x];
  float4 aw = make_float4(0, 0, 0, 0);
  for (int rr = 0; rr < RB; ++rr) {
    int64_t m = (int64_t)blockIdx.x * RB + rr;
    float4 g = ((const float4*)(dh + m * D))[threadIdx.x];
    float4 a = ((const float4*)(x + m * D))[threadIdx.x];
    float r = rs[m];
    float4 xh = make_float4(a.x * r, a.y * r, a.z * r, a.w * r);
    float4 gw = make_float4(g.x * ww.x, g.y * ww.y, g.z * ww.z, g.w * ww.w);
    float dot = block_sum(gw.x * xh.x + gw.y * xh.y + gw.z * xh.z + gw.w * xh.w, red) / D;
    float4* o = (float4*)(dxo + m * D) + threadIdx.x;
    float4 cur = *o;
    cur.x += r * (gw.x - xh.x * dot);
    cur.y += r * (gw.y - xh.y * dot);
    cur.z += r * (gw.z - xh.z * dot);
    cur.w += r * (gw.w - xh.w * dot);
    *o = cur;
    aw.x += g.x * xh.x;
    aw.y += g.y * xh.y;
    aw.z += g.z * xh.z;
    aw.w += g.w * xh.w;
  }
  atomicAdd(dw + threadIdx.x * 4 + 0, aw.x);
  atomicAdd(dw + threadIdx.x * 4 + 1, aw.y);
  atomicAdd(dw + threadIdx.x * 4 + 2, aw.z);
  atomicAdd(dw + threadIdx.x * 4 + 3, aw.w);
}
// fp32 → bf16
__global__ void k_tobf(const float* a, bf16* b, int64_t n) {
  int64_t i = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  float4 v = *(const float4*)(a + i);
  __nv_bfloat162* o = (__nv_bfloat162*)(b + i);
  o[0] = __floats2bfloat162_rn(v.x, v.y);
  o[1] = __floats2bfloat162_rn(v.z, v.w);
}

// свёртка k=4 (каузальная) + SiLU, канал c, позиция tt в последовательности; веса округлены до bf16 (autocast)
__device__ __forceinline__ float conv_z(const bf16* P, int64_t m, int tt, int ld, int col, const float4 w) {
  float z = 0.f;
  const float wv[4] = {bfr(w.x), bfr(w.y), bfr(w.z), bfr(w.w)};
  for (int j = 0; j < 4; ++j) {
    int s = tt - 3 + j;
    if (s >= 0) z += wv[j] * __bfloat162float(P[(m - 3 + j) * ld + col]);
  }
  return bfr(z);
}
__device__ __forceinline__ float silu_b(float z) { return bfr(z * sigm(z)); }

// подготовка смесителя: q,k,v (свёртка+SiLU, L2 у q,k), β, g. Блок = токен, 256 потоков, варп = голова
__global__ void k_mix_fwd(Cfg c, int T, const bf16* P, const float* conv, const float* bb, const float* Alog,
                          const float* dtb, bf16* qn, bf16* kn, bf16* vc, float* qinv, float* kinv, float* g,
                          float* beta) {
  int64_t m = blockIdx.x;
  int tt = m % T;
  const int D = c.D, ld = c.NIN(), H = c.H;
  const int c0 = threadIdx.x * 4, head = threadIdx.x >> 5;
  for (int grp = 0; grp < 3; ++grp) {
    float s[4];
    float ss = 0.f;
    for (int j = 0; j < 4; ++j) {
      int ch = c0 + j;
      float4 w = ((const float4*)conv)[grp * D + ch];
      s[j] = silu_b(conv_z(P, m, tt, ld, grp * D + ch, w));
      ss += s[j] * s[j];
    }
    bf16* out = grp == 0 ? qn : grp == 1 ? kn : vc;
    float inv = 1.f;
    if (grp < 2) {
      ss = warp_sum(ss);
      inv = 1.f / fmaxf(sqrtf(ss), 1e-12f);
      if ((threadIdx.x & 31) == 0) (grp == 0 ? qinv : kinv)[m * H + head] = inv;
    }
    __nv_bfloat162* o = (__nv_bfloat162*)(out + m * D + c0);
    o[0] = __floats2bfloat162_rn(s[0] * inv, s[1] * inv);
    o[1] = __floats2bfloat162_rn(s[2] * inv, s[3] * inv);
  }
  if (threadIdx.x < H) {
    int h = threadIdx.x;
    float bp = bfr(__bfloat162float(P[m * ld + 4 * D + h]) + bb[h]);
    beta[m * H + h] = sigm(bp);
    float ap = __bfloat162float(P[m * ld + 4 * D + H + h]) + dtb[h];
    float sp = ap > 20.f ? ap : log1pf(__expf(ap));
    g[m * H + h] = -__expf(Alog[h]) * sp;
  }
}
// норма по голове + гейт: y = bf16( bf16(o·r)·w ⊙ SiLU(gate) )
__global__ void k_onorm_fwd(Cfg c, const bf16* o, const bf16* P, const float* onw, bf16* y, float* orst) {
  int64_t m = blockIdx.x;
  const int D = c.D, c0 = threadIdx.x * 4, head = threadIdx.x >> 5;
  float a[4], ss = 0.f;
  for (int j = 0; j < 4; ++j) {
    a[j] = __bfloat162float(o[m * D + c0 + j]);
    ss += a[j] * a[j];
  }
  ss = warp_sum(ss);
  float r = rsqrtf(ss / c.HK + 1e-6f);
  if ((threadIdx.x & 31) == 0) orst[m * c.H + head] = r;
  float out[4];
  for (int j = 0; j < 4; ++j) {
    float on = bfr(a[j] * r) * onw[(c0 + j) % c.HK];
    float z = __bfloat162float(P[m * c.NIN() + 3 * D + c0 + j]);
    out[j] = on * silu_b(z);
  }
  __nv_bfloat162* yo = (__nv_bfloat162*)(y + m * D + c0);
  yo[0] = __floats2bfloat162_rn(out[0], out[1]);
  yo[1] = __floats2bfloat162_rn(out[2], out[3]);
}
// обратный нормы по голове и гейта (RB токенов на блок): do → выход ядра, dP_gate, d onw
__global__ void k_onorm_bwd(Cfg c, const bf16* dy, const bf16* o, const bf16* P, const float* onw, const float* orst,
                            bf16* dO, bf16* dP, float* donw, int RB) {
  __shared__ float acc[128];
  if (threadIdx.x < 128) acc[threadIdx.x] = 0.f;
  __syncthreads();
  const int D = c.D, c0 = threadIdx.x * 4, head = threadIdx.x >> 5, ld = c.NIN();
  float pw[4] = {0, 0, 0, 0};
  for (int rr = 0; rr < RB; ++rr) {
    int64_t m = (int64_t)blockIdx.x * RB + rr;
    float r = orst[m * c.H + head];
    float on[4], don[4], dot = 0.f;
    for (int j = 0; j < 4; ++j) {
      int ch = c0 + j;
      float w = onw[ch % c.HK];
      on[j] = bfr(__bfloat162float(o[m * D + ch]) * r);
      float z = __bfloat162float(P[m * ld + 3 * D + ch]);
      float sg = silu_b(z), s = sigm(z);
      float g = __bfloat162float(dy[m * D + ch]);
      pw[j] += g * sg * on[j];
      don[j] = g * sg * w;
      dot += don[j] * on[j];
      float dz = g * on[j] * w * s * (1.f + z * (1.f - s));
      dP[m * ld + 3 * D + ch] = __float2bfloat16(dz);
    }
    dot = warp_sum(dot) / c.HK;
    __nv_bfloat162* od = (__nv_bfloat162*)(dO + m * D + c0);
    od[0] = __floats2bfloat162_rn(r * (don[0] - on[0] * dot), r * (don[1] - on[1] * dot));
    od[1] = __floats2bfloat162_rn(r * (don[2] - on[2] * dot), r * (don[3] - on[3] * dot));
  }
  for (int j = 0; j < 4; ++j) atomicAdd(acc + (c0 + j) % c.HK, pw[j]);
  __syncthreads();
  if (threadIdx.x < 128) atomicAdd(donw + threadIdx.x, acc[threadIdx.x]);
}
// обратный подготовки смесителя, проход A (RB токенов на блок): dz (fp32, [M,3D]) для свёрток,
// dP_b, dP_a; d bb, d A_log, d dt_bias
__global__ void k_mix_bwdA(Cfg c, int T, const bf16* P, const float* conv, const float* bb, const float* Alog,
                           const float* dtb, const float* qinv, const float* kinv, const float* beta,
                           const bf16* dqn, const bf16* dkn, const bf16* dvc, const float* dg, const float* dbeta,
                           float* dz, bf16* dP, float* dbb, float* dAlog, float* ddtb, int RB) {
  __shared__ float acc[3][8];
  if (threadIdx.x < 24) acc[threadIdx.x / 8][threadIdx.x % 8] = 0.f;
  __syncthreads();
  const int D = c.D, ld = c.NIN(), H = c.H, c0 = threadIdx.x * 4, head = threadIdx.x >> 5;
  for (int rr = 0; rr < RB; ++rr) {
    int64_t m = (int64_t)blockIdx.x * RB + rr;
    int tt = m % T;
    for (int grp = 0; grp < 3; ++grp) {
      float z[4], s[4], gd[4], dot = 0.f;
      const bf16* gsrc = grp == 0 ? dqn : grp == 1 ? dkn : dvc;
      float inv = grp == 0 ? qinv[m * H + head] : grp == 1 ? kinv[m * H + head] : 1.f;
      for (int j = 0; j < 4; ++j) {
        int ch = c0 + j;
        float4 w = ((const float4*)conv)[grp * D + ch];
        z[j] = conv_z(P, m, tt, ld, grp * D + ch, w);
        s[j] = silu_b(z[j]);
        gd[j] = __bfloat162float(gsrc[m * D + ch]);
        dot += (s[j] * inv) * gd[j];
      }
      if (grp < 2) dot = warp_sum(dot);
      float4 out;
      float* po = (float*)&out;
      for (int j = 0; j < 4; ++j) {
        float ds = grp < 2 ? inv * (gd[j] - s[j] * inv * dot) : gd[j];
        float sg = sigm(z[j]);
        po[j] = ds * sg * (1.f + z[j] * (1.f - sg));
      }
      *(float4*)(dz + m * 3 * D + grp * D + c0) = out;
    }
    if (threadIdx.x < H) {
      int h = threadIdx.x;
      float be = beta[m * H + h];
      float dbp = dbeta[m * H + h] * be * (1.f - be);
      dP[m * ld + 4 * D + h] = __float2bfloat16(dbp);
      float ap = __bfloat162float(P[m * ld + 4 * D + H + h]) + dtb[h];
      float sp = ap > 20.f ? ap : log1pf(__expf(ap));
      float eA = __expf(Alog[h]);
      float gg = dg[m * H + h];
      float dza = gg * (-eA) * sigm(ap);
      dP[m * ld + 4 * D + H + h] = __float2bfloat16(dza);
      atomicAdd(&acc[0][h], dbp);
      atomicAdd(&acc[1][h], gg * (-eA * sp));
      atomicAdd(&acc[2][h], dza);
    }
  }
  __syncthreads();
  if (threadIdx.x < 8) {
    atomicAdd(dbb + threadIdx.x, acc[0][threadIdx.x]);
    atomicAdd(dAlog + threadIdx.x, acc[1][threadIdx.x]);
    atomicAdd(ddtb + threadIdx.x, acc[2][threadIdx.x]);
  }
}
// проход B: dP (q,k,v-столбцы) = Σ_j w_j·dz[t+3−j];  d conv_w[c][j] += Σ_t dz[t]·P[t−3+j].
// Сетка (каналы/256, токены/RB): блок — 256 каналов × RB токенов одной последовательности.
__global__ void k_mix_bwdB(Cfg c, int T, const bf16* P, const float* conv, const float* dz, bf16* dP, float* dconv,
                           int RB) {
  const int D3 = 3 * c.D, ld = c.NIN();
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  int64_t m0 = (int64_t)blockIdx.y * RB;
  int tt0 = m0 % T;
  float4 w4 = ((const float4*)conv)[ch];
  const float wv[4] = {bfr(w4.x), bfr(w4.y), bfr(w4.z), bfr(w4.w)};
  float aw[4] = {0, 0, 0, 0};
  for (int rr = 0; rr < RB; ++rr) {
    int64_t m = m0 + rr;
    int tt = tt0 + rr;
    float s = 0.f;
    for (int j = 0; j < 4; ++j) {
      int t2 = tt + 3 - j;
      if (t2 < T) s += wv[j] * dz[(m + 3 - j) * D3 + ch];
    }
    dP[m * ld + ch] = __float2bfloat16(s);
    float d = dz[m * D3 + ch];
    for (int j = 0; j < 4; ++j) {
      int t1 = tt - 3 + j;
      if (t1 >= 0) aw[j] += d * __bfloat162float(P[(m - 3 + j) * ld + ch]);
    }
  }
  for (int j = 0; j < 4; ++j) atomicAdd(dconv + ch * 4 + j, aw[j]);
}
// SwiGLU: act = bf16(SiLU(a)·b), a = U[:, :F], b = U[:, F:]; сетка (F/256, M), по 2 элемента на поток
__global__ void k_swiglu(const bf16* U, bf16* act, int64_t M, int F) {
  int f = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (f >= F) return;
  int64_t m = blockIdx.y;
  float2 a = __bfloat1622float2(*(const __nv_bfloat162*)(U + m * 2 * F + f));
  float2 b = __bfloat1622float2(*(const __nv_bfloat162*)(U + m * 2 * F + F + f));
  *(__nv_bfloat162*)(act + m * F + f) = __floats2bfloat162_rn(silu_b(a.x) * b.x, silu_b(a.y) * b.y);
}
__global__ void k_swiglu_bwd(const bf16* U, const bf16* dact, bf16* dU, bf16* act, int64_t M, int F) {
  int f = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (f >= F) return;
  int64_t m = blockIdx.y;
  float2 a = __bfloat1622float2(*(const __nv_bfloat162*)(U + m * 2 * F + f));
  float2 b = __bfloat1622float2(*(const __nv_bfloat162*)(U + m * 2 * F + F + f));
  float2 g = __bfloat1622float2(*(const __nv_bfloat162*)(dact + m * F + f));
  float s0 = sigm(a.x), s1 = sigm(a.y);
  *(__nv_bfloat162*)(dU + m * 2 * F + f) =
      __floats2bfloat162_rn(g.x * b.x * s0 * (1.f + a.x * (1.f - s0)), g.y * b.y * s1 * (1.f + a.y * (1.f - s1)));
  *(__nv_bfloat162*)(dU + m * 2 * F + F + f) = __floats2bfloat162_rn(g.x * silu_b(a.x), g.y * silu_b(a.y));
}
// кросс-энтропия + градиент на месте: dlogits = (softmax − onehot)·gs; loss += Σ (lse − z_t)
__global__ void k_ce(bf16* logits, const int* tgt, int V, float gs, float* loss, float* cnt) {
  __shared__ float red[9];
  int64_t m = blockIdx.x;
  bf16* z = logits + m * V;
  int t = tgt[m];
  float mx = -1e30f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) mx = fmaxf(mx, __bfloat162float(z[i]));
  // максимум по блоку
  {
    float v = mx;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = threadIdx.x < 8 ? red[threadIdx.x] : -1e30f;
    if (threadIdx.x < 32)
      for (int o = 16; o; o >>= 1) r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o));
    if (threadIdx.x == 0) red[8] = r;
    __syncthreads();
    mx = red[8];
    __syncthreads();
  }
  float se = 0.f;
  for (int i = threadIdx.x; i < V; i += blockDim.x) se += __expf(__bfloat162float(z[i]) - mx);
  se = block_sum(se, red);
  float lse = mx + logf(se);
  if (t < 0) {
    for (int i = threadIdx.x; i < V; i += blockDim.x) z[i] = __float2bfloat16(0.f);
    return;
  }
  float zt = __bfloat162float(z[t]);
  __syncthreads();
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    float p = __expf(__bfloat162float(z[i]) - lse);
    z[i] = __float2bfloat16((p - (i == t ? 1.f : 0.f)) * gs);
  }
  if (threadIdx.x == 0) {
    atomicAdd(loss, lse - zt);
    atomicAdd(cnt, 1.f);
  }
}
// сумма квадратов (норма градиента)
__global__ void k_sumsq(const float* g, int64_t n, float* out) {
  __shared__ float red[9];
  float s = 0.f;
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x)
    s += g[i] * g[i];
  s = block_sum(s, red);
  if (threadIdx.x == 0) atomicAdd(out, s);
}
// AdamW (как torch: p ← p(1−lr·wd), затем шаг Адама); пишет fp32-мастер и bf16-копию
__global__ void k_adamw(float* p, bf16* pb, const float* g, float* m1, float* m2, int64_t n, float lr, float wd,
                        float b1, float b2, float eps, float bc1, float bc2, const float* gnorm2, float clip,
                        float gscale) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  float nrm = sqrtf(*gnorm2) * gscale;
  float sc = gscale * (nrm > clip ? clip / (nrm + 1e-6f) : 1.f);
  float gg = g[i] * sc;
  float a = b1 * m1[i] + (1.f - b1) * gg;
  float b = b2 * m2[i] + (1.f - b2) * gg * gg;
  m1[i] = a;
  m2[i] = b;
  float w = p[i] * (1.f - lr * wd);
  w -= lr * (a / bc1) / (sqrtf(b / bc2) + eps);
  p[i] = w;
  pb[i] = __float2bfloat16(w);
}

// ---------------------------------------------------------------- хронометраж стадий (режим сверки)
struct Prof {
  bool on = false;
  std::vector<std::pair<std::string, cudaEvent_t>> ev;
  void mark(const char* nm) {
    if (!on) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e);
    ev.push_back({nm, e});
  }
  void report() {
    if (!on || ev.size() < 2) return;
    cudaDeviceSynchronize();
    std::vector<std::pair<std::string, float>> acc;
    float tot = 0;
    for (size_t i = 0; i + 1 < ev.size(); ++i) {
      float ms;
      cudaEventElapsedTime(&ms, ev[i].second, ev[i + 1].second);
      tot += ms;
      bool f = false;
      for (auto& a : acc)
        if (a.first == ev[i].first) {
          a.second += ms;
          f = true;
        }
      if (!f) acc.push_back({ev[i].first, ms});
    }
    std::sort(acc.begin(), acc.end(), [](auto& a, auto& b) { return a.second > b.second; });
    for (auto& a : acc) printf("  %-28s %7.2f мс  %4.1f%%\n", a.first.c_str(), a.second, 100 * a.second / tot);
    ev.clear();
  }
} g_prof;
#define MK(n) g_prof.mark(n)

// ---------------------------------------------------------------- модель
struct Layer {  // сохранённое для обратного прохода
  float *x, *r1, *xm, *r2;
  bf16 *h1, *P, *qn, *kn, *vc, *o, *y, *h2, *U;
  float *qinv, *kinv, *g, *beta, *orst;
  void* ks;
};
struct Model {
  Cfg c;
  int B, T;
  int64_t M;
  float *Wm, *Gw, *Am, *Av;
  bf16* Wb;
  std::vector<Layer> Ls;
  float *xL, *rf;
  bf16 *hf, *logits, *act, *dxb, *dyb, *dO, *dP, *dU, *dact, *dq, *dk, *dv;
  float *dx, *dh, *dz, *dg, *dbeta, *scal;
  void* kscr;
  int *idx, *tgt;
  float* W(int64_t o) { return Wm + o; }
  bf16* WB(int64_t o) { return Wb + o; }
  float* G(int64_t o) { return Gw + o; }
};
template <class T_>
static T_* dalloc(int64_t n) {
  void* p;
  CU(cudaMalloc(&p, n * sizeof(T_)));
  return (T_*)p;
}
static void build(Model& md, int B, int T) {
  Cfg& c = md.c;
  md.B = B;
  md.T = T;
  int64_t M = md.M = (int64_t)B * T, D = c.D, N = c.total();
  md.Wm = dalloc<float>(N);
  md.Gw = dalloc<float>(N);
  md.Am = dalloc<float>(N);
  md.Av = dalloc<float>(N);
  md.Wb = dalloc<bf16>(N);
  CU(cudaMemset(md.Am, 0, N * 4));
  CU(cudaMemset(md.Av, 0, N * 4));
  md.Ls.resize(c.L);
  for (auto& L : md.Ls) {
    L.x = dalloc<float>(M * D);
    L.r1 = dalloc<float>(M);
    L.xm = dalloc<float>(M * D);
    L.r2 = dalloc<float>(M);
    L.h1 = dalloc<bf16>(M * D);
    L.P = dalloc<bf16>(M * c.NIN());
    L.qn = dalloc<bf16>(M * D);
    L.kn = dalloc<bf16>(M * D);
    L.vc = dalloc<bf16>(M * D);
    L.o = dalloc<bf16>(M * D);
    L.y = dalloc<bf16>(M * D);
    L.h2 = dalloc<bf16>(M * D);
    L.U = dalloc<bf16>(M * 2 * c.F);
    L.qinv = dalloc<float>(M * c.H);
    L.kinv = dalloc<float>(M * c.H);
    L.g = dalloc<float>(M * c.H);
    L.beta = dalloc<float>(M * c.H);
    L.orst = dalloc<float>(M * c.H);
    L.ks = dalloc<char>(drb_saved_bytes(B, T, c.H));
  }
  md.xL = dalloc<float>(M * D);
  md.rf = dalloc<float>(M);
  md.hf = dalloc<bf16>(M * D);
  md.logits = dalloc<bf16>(M * c.V);
  md.act = dalloc<bf16>(M * c.F);
  md.dxb = dalloc<bf16>(M * D);
  md.dyb = dalloc<bf16>(M * D);
  md.dO = dalloc<bf16>(M * D);
  md.dP = dalloc<bf16>(M * c.NIN());
  md.dU = dalloc<bf16>(M * 2 * c.F);
  md.dact = dalloc<bf16>(M * c.F);
  md.dq = dalloc<bf16>(M * D);
  md.dk = dalloc<bf16>(M * D);
  md.dv = dalloc<bf16>(M * D);
  md.dx = dalloc<float>(M * D);
  md.dh = dalloc<float>(M * D);
  md.dz = dalloc<float>(M * 3 * D);
  md.dg = dalloc<float>(M * c.H);
  md.dbeta = dalloc<float>(M * c.H);
  md.scal = dalloc<float>(16);
  md.kscr = dalloc<char>(drb_bwd_scratch_bytes(B, T, c.H));
  md.idx = dalloc<int>(M);
  md.tgt = dalloc<int>(M);
}
static void sync_bf16(Model& md) {
  int64_t n = md.c.total();
  k_tobf<<<(n / 4 + 255) / 256, 256>>>(md.Wm, md.Wb, n);
}

// прямой проход; возвращает (через scal[0], scal[1]) сумму потерь и число токенов, и пишет dlogits
static void forward(Model& md, float gs, bool ce = true) {
  Cfg& c = md.c;
  const int64_t M = md.M, D = c.D;
  const int NIN = c.NIN(), F = c.F;
  const float scale = 1.f / sqrtf((float)c.HK);
  MK("вперёд: эмбеддинг");
  k_embed<<<M, 256>>>(md.idx, md.W(c.oEmb()), md.Ls[0].x, D);
  for (int l = 0; l < c.L; ++l) {
    Layer& L = md.Ls[l];
    int64_t o = c.layer() * l;
    MK("вперёд: RMSNorm");
    k_rms_fwd<<<M, 256>>>(L.x, md.W(o + c.oN1()), L.h1, L.r1, D);
    MK("вперёд: GEMM");
    gemm(false, true, M, NIN, D, L.h1, D, md.WB(o + c.oWin()), D, L.P, NIN, false, 1.f, 0.f);
    MK("вперёд: свёртки/β/g");
    k_mix_fwd<<<M, 256>>>(c, md.T, L.P, md.W(o + c.oConv()), md.W(o + c.oBb()), md.W(o + c.oAlog()),
                          md.W(o + c.oDt()), L.qn, L.kn, L.vc, L.qinv, L.kinv, L.g, L.beta);
    MK("вперёд: delta rule");
    int rc = drb_forward(L.qn, L.kn, L.vc, L.g, L.beta, L.o, L.ks, nullptr, md.B, md.T, c.H, c.HK, c.HK, scale, 0);
    if (rc) {
      fprintf(stderr, "drb_forward: %d\n", rc);
      exit(1);
    }
    MK("вперёд: норма головы+гейт");
    k_onorm_fwd<<<M, 256>>>(c, L.o, L.P, md.W(o + c.oOnw()), L.y, L.orst);
    MK("вперёд: GEMM");
    CU(cudaMemcpyAsync(L.xm, L.x, M * D * 4, cudaMemcpyDeviceToDevice));
    gemm(false, true, M, D, D, L.y, D, md.WB(o + c.oWo()), D, L.xm, D, true, 1.f, 1.f);
    MK("вперёд: RMSNorm");
    k_rms_fwd<<<M, 256>>>(L.xm, md.W(o + c.oN2()), L.h2, L.r2, D);
    MK("вперёд: GEMM");
    gemm(false, true, M, 2 * F, D, L.h2, D, md.WB(o + c.oWi()), D, L.U, 2 * F, false, 1.f, 0.f);
    MK("вперёд: SwiGLU");
    k_swiglu<<<dim3((F / 2 + 255) / 256, M), 256>>>(L.U, md.act, M, F);
    MK("вперёд: GEMM");
    float* xn = l + 1 < c.L ? md.Ls[l + 1].x : md.xL;
    CU(cudaMemcpyAsync(xn, L.xm, M * D * 4, cudaMemcpyDeviceToDevice));
    gemm(false, true, M, D, F, md.act, F, md.WB(o + c.oWo2()), F, xn, D, true, 1.f, 1.f);
  }
  MK("вперёд: RMSNorm");
  k_rms_fwd<<<M, 256>>>(md.xL, md.W(c.oNf()), md.hf, md.rf, D);
  MK("вперёд: логиты GEMM");
  gemm(false, true, M, c.V, D, md.hf, D, md.WB(c.oEmb()), D, md.logits, c.V, false, 1.f, 0.f);
  MK("вперёд: кросс-энтропия");
  if (ce) k_ce<<<M, 256>>>(md.logits, md.tgt, c.V, gs, md.scal, md.scal + 1);
}

static void backward(Model& md) {
  Cfg& c = md.c;
  const int64_t M = md.M, D = c.D;
  const int NIN = c.NIN(), F = c.F;
  const float scale = 1.f / sqrtf((float)c.HK);
  const int RB = 16;
  // логиты: dh = dlogits·E, dE += dlogitsᵀ·hf
  MK("логиты: GEMM");
  gemm(false, false, M, D, c.V, md.logits, c.V, md.WB(c.oEmb()), D, md.dh, D, true, 1.f, 0.f);
  gemm(true, false, c.V, D, M, md.logits, c.V, md.hf, D, md.G(c.oEmb()), D, true, 1.f, 1.f);
  MK("RMSNorm назад");
  CU(cudaMemsetAsync(md.dx, 0, M * D * 4));
  k_rms_bwd<<<M / RB, 256>>>(md.dh, md.xL, md.rf, md.W(c.oNf()), md.dx, md.G(c.oNf()), D, RB);
  for (int l = c.L - 1; l >= 0; --l) {
    Layer& L = md.Ls[l];
    int64_t o = c.layer() * l;
    // MLP
    MK("приведение dx к bf16");
    k_tobf<<<(M * D / 4 + 255) / 256, 256>>>(md.dx, md.dxb, M * D);
    MK("SwiGLU (пересчёт, назад)");
    k_swiglu<<<dim3((F / 2 + 255) / 256, M), 256>>>(L.U, md.act, M, F);
    MK("MLP: GEMM");
    gemm(true, false, D, F, M, md.dxb, D, md.act, F, md.G(o + c.oWo2()), F, true, 1.f, 1.f);
    gemm(false, false, M, F, D, md.dxb, D, md.WB(o + c.oWo2()), F, md.dact, F, false, 1.f, 0.f);
    MK("SwiGLU (пересчёт, назад)");
    k_swiglu_bwd<<<dim3((F / 2 + 255) / 256, M), 256>>>(L.U, md.dact, md.dU, md.act, M, F);
    MK("MLP: GEMM");
    gemm(true, false, 2 * F, D, M, md.dU, 2 * F, L.h2, D, md.G(o + c.oWi()), D, true, 1.f, 1.f);
    gemm(false, false, M, D, 2 * F, md.dU, 2 * F, md.WB(o + c.oWi()), D, md.dh, D, true, 1.f, 0.f);
    MK("RMSNorm назад");
    k_rms_bwd<<<M / RB, 256>>>(md.dh, L.xm, L.r2, md.W(o + c.oN2()), md.dx, md.G(o + c.oN2()), D, RB);
    // смеситель
    MK("приведение dx к bf16");
    k_tobf<<<(M * D / 4 + 255) / 256, 256>>>(md.dx, md.dxb, M * D);
    MK("смеситель: GEMM");
    gemm(true, false, D, D, M, md.dxb, D, L.y, D, md.G(o + c.oWo()), D, true, 1.f, 1.f);
    gemm(false, false, M, D, D, md.dxb, D, md.WB(o + c.oWo()), D, md.dyb, D, false, 1.f, 0.f);
    MK("норма головы+гейт назад");
    k_onorm_bwd<<<M / RB, 256>>>(c, md.dyb, L.o, L.P, md.W(o + c.oOnw()), L.orst, md.dO, md.dP, md.G(o + c.oOnw()),
                                 RB);
    MK("delta rule назад");
    int rc = drb_backward(L.qn, L.kn, L.vc, L.g, L.beta, md.dO, L.ks, md.kscr, md.dq, md.dk, md.dv, md.dg,
                          md.dbeta, md.B, md.T, c.H, c.HK, c.HK, scale, 0);
    if (rc) {
      fprintf(stderr, "drb_backward: %d\n", rc);
      exit(1);
    }
    MK("свёртки/β/g назад A");
    k_mix_bwdA<<<M / RB, 256>>>(c, md.T, L.P, md.W(o + c.oConv()), md.W(o + c.oBb()), md.W(o + c.oAlog()),
                                md.W(o + c.oDt()), L.qinv, L.kinv, L.beta, md.dq, md.dk, md.dv, md.dg, md.dbeta,
                                md.dz, md.dP, md.G(o + c.oBb()), md.G(o + c.oAlog()), md.G(o + c.oDt()), RB);
    MK("свёртки назад B");
    k_mix_bwdB<<<dim3(3 * D / 256, M / 64), 256>>>(c, md.T, L.P, md.W(o + c.oConv()), md.dz, md.dP, md.G(o + c.oConv()), 64);
    MK("смеситель: GEMM");
    gemm(true, false, NIN, D, M, md.dP, NIN, L.h1, D, md.G(o + c.oWin()), D, true, 1.f, 1.f);
    gemm(false, false, M, D, NIN, md.dP, NIN, md.WB(o + c.oWin()), D, md.dh, D, true, 1.f, 0.f);
    MK("RMSNorm назад");
    k_rms_bwd<<<M / RB, 256>>>(md.dh, L.x, L.r1, md.W(o + c.oN1()), md.dx, md.G(o + c.oN1()), D, RB);
  }
  MK("эмбеддинг назад");
  k_embed_bwd<<<M, 256>>>(md.idx, md.dx, md.G(c.oEmb()), D);
  MK("конец");
}

// ---------------------------------------------------------------- данные
struct Data {
  const uint16_t* tok = nullptr;
  int64_t n = 0;
  bool open(const char* path) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    fstat(fd, &st);
    n = st.st_size / 2;
    tok = (const uint16_t*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    return tok != MAP_FAILED;
  }
};
static void make_batch(const Data& dt, int64_t lo, int64_t hi, std::mt19937_64& rng, int B, int T,
                       std::vector<int>& idx, std::vector<int>& tgt) {
  std::uniform_int_distribution<int64_t> U(lo, hi - T - 2);
  for (int b = 0; b < B; ++b) {
    int64_t s = U(rng);
    for (int t = 0; t < T; ++t) {
      idx[b * T + t] = dt.tok[s + t];
      tgt[b * T + t] = dt.tok[s + t + 1];
    }
  }
}

// SFT (как SftLoader лаборатории): окно с начала диалога, цель = следующий токен, потеря только там,
// где бит маски цели = 1 (ответ ассистента и EOS); биты упакованы старшим вперёд (np.packbits)
struct Sft {
  Data t;
  const uint8_t* mb = nullptr;
  std::vector<int64_t> starts;
  bool open(const std::string& dir, const char* split, int T) {
    if (!t.open((dir + "/" + split + ".u16").c_str())) return false;
    Data m;
    if (!m.open((dir + "/" + split + ".maskbits").c_str())) return false;
    mb = (const uint8_t*)m.tok;
    FILE* f = fopen((dir + "/" + split + ".docidx").c_str(), "rb");
    if (!f) return false;
    int64_t v;
    while (fread(&v, 8, 1, f) == 1)
      if (v < t.n - T - 1) starts.push_back(v);
    fclose(f);
    return !starts.empty();
  }
  bool bit(int64_t i) const { return (mb[i >> 3] >> (7 - (i & 7))) & 1; }
  int rows(const int64_t* st, int B, int T, std::vector<int>& idx, std::vector<int>& tgt) const {
    int cnt = 0;
    for (int b = 0; b < B; ++b)
      for (int i = 0; i < T; ++i) {
        int64_t s = st[b] + i;
        idx[b * T + i] = t.tok[s];
        bool on = bit(s + 1);
        tgt[b * T + i] = on ? t.tok[s + 1] : -1;
        cnt += on;
      }
    return cnt;
  }
};

static bool rd_file(const char* p, void* dst, size_t n) {
  FILE* f = fopen(p, "rb");
  if (!f) return false;
  size_t r = fread(dst, 1, n, f);
  fclose(f);
  return r == n;
}
static void wr_file(const char* p, const void* src, size_t n) {
  FILE* f = fopen(p, "wb");
  fwrite(src, 1, n, f);
  fclose(f);
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  std::string data, init, out = "ckpt", check_batch, grad_dump, sft_dir;
  bool serve = false;
  int B = 8, T = 2048, steps = 1000, warm = 300, log_every = 10, save_every = 500, accum = 1, val_every = 250;
  int64_t bs_tokens = 0, val_tokens = 20000000;
  int stop_at = -1, start_step = 0, rewarm = 0;
  std::string init_opt;
  float lr = 3e-3f, wd = 0.1f;
  uint64_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--data") data = nx();
    else if (a == "--init") init = nx();
    else if (a == "--out") out = nx();
    else if (a == "--micro") B = std::stoi(nx());
    else if (a == "--T") T = std::stoi(nx());
    else if (a == "--steps") steps = std::stoi(nx());
    else if (a == "--warmup") warm = std::stoi(nx());
    else if (a == "--lr") lr = std::stof(nx());
    else if (a == "--wd") wd = std::stof(nx());
    else if (a == "--bs_tokens") bs_tokens = std::stoll(nx());
    else if (a == "--log") log_every = std::stoi(nx());
    else if (a == "--save") save_every = std::stoi(nx());
    else if (a == "--val") val_every = std::stoi(nx());
    else if (a == "--seed") seed = std::stoull(nx());
    else if (a == "--check") check_batch = nx();  // файл: int32 idx[M], int32 tgt[M]
    else if (a == "--grads") grad_dump = nx();
    else if (a == "--sft") sft_dir = nx();
    else if (a == "--val_tokens") val_tokens = std::stoll(nx());  // хвост файла данных — валидация
    else if (a == "--stop") stop_at = std::stoi(nx());
    else if (a == "--start") start_step = std::stoi(nx());    // продолжение: расписание lr с этого шага
    else if (a == "--rewarm") rewarm = std::stoi(nx());       // короткий повторный прогрев после продолжения
    else if (a == "--init_opt") init_opt = nx();               // моменты Адама (файл .opt)           // остановка раньше, расписание lr — по --steps
    else if (a == "--serve") serve = true;  // логиты последней позиции по запросу (для генерации)
    else {
      fprintf(stderr, "неизвестный ключ %s\n", a.c_str());
      return 1;
    }
  }
  int rank = getenv("RANK") ? atoi(getenv("RANK")) : 0;
  int world = getenv("WORLD_SIZE") ? atoi(getenv("WORLD_SIZE")) : 1;
  int local = getenv("LOCAL_RANK") ? atoi(getenv("LOCAL_RANK")) : rank;
  CU(cudaSetDevice(local));
  CB(cublasCreate(&g_cb));
#ifdef PT_NCCL
  ncclComm_t comm = nullptr;
  if (world > 1) {
    ncclUniqueId id;
    std::string idf = out + ".ncclid";
    if (rank == 0) {
      ncclGetUniqueId(&id);
      wr_file((idf + ".tmp").c_str(), &id, sizeof(id));
      rename((idf + ".tmp").c_str(), idf.c_str());
    } else {
      while (!rd_file(idf.c_str(), &id, sizeof(id))) usleep(100000);
    }
    if (ncclCommInitRank(&comm, world, id, rank) != ncclSuccess) {
      fprintf(stderr, "NCCL init\n");
      return 1;
    }
  }
#else
  if (world > 1) {
    fprintf(stderr, "собрано без NCCL\n");
    return 1;
  }
#endif
  Model md;
  if (serve) B = 1;
  build(md, B, T);
  Cfg& c = md.c;
  const int64_t NP = c.total(), M = md.M;
  if (rank == 0) fprintf(serve ? stderr : stdout, "PIR-Δ на PromeTorch: параметров %.1f млн, слоёв %d, d=%d, микро %d×%d, GPU %d\n", NP / 1e6, c.L, c.D, B, T, world);
  // инициализация
  std::vector<float> h(NP);
  if (!init.empty()) {
    if (!rd_file(init.c_str(), h.data(), NP * 4)) {
      fprintf(stderr, "не прочитал %s\n", init.c_str());
      return 1;
    }
  } else {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> N02(0.f, 0.02f);
    float so = 0.02f / sqrtf(2.f * c.L);
    std::normal_distribution<float> Nso(0.f, so);
    for (int l = 0; l < c.L; ++l) {
      float* p = h.data() + c.layer() * l;
      for (int64_t i = c.oWin(); i < c.oConv(); ++i) p[i] = N02(rng);
      // свёртки: как nn.Conv1d по умолчанию (kaiming-uniform, fan_in = 4)
      std::uniform_real_distribution<float> Uc(-0.5f, 0.5f);
      for (int64_t i = c.oConv(); i < c.oWo(); ++i) p[i] = Uc(rng);
      for (int64_t i = c.oWo(); i < c.oWi(); ++i) p[i] = Nso(rng);
      for (int64_t i = c.oWi(); i < c.oWo2(); ++i) p[i] = N02(rng);
      for (int64_t i = c.oWo2(); i < c.decay(); ++i) p[i] = Nso(rng);
      for (int i = 0; i < c.D; ++i) p[c.oN1() + i] = p[c.oN2() + i] = 1.f;
      std::uniform_real_distribution<float> Ud(logf(1e-3f), logf(1e-1f)), Ua(1.f, 16.f);
      for (int i = 0; i < c.H; ++i) {
        p[c.oAlog() + i] = 0.f;
        float hz = 1.f / (expf(Ud(rng)) * Ua(rng));
        float dtv = fmaxf(1.f / hz, 1e-6f);
        p[c.oDt() + i] = dtv + logf(-expm1f(-dtv));
        p[c.oBb() + i] = 0.f;
      }
      for (int i = 0; i < c.HK; ++i) p[c.oOnw() + i] = 1.f;
    }
    for (int64_t i = c.oEmb(); i < c.oNf(); ++i) h[i] = N02(rng);
    for (int i = 0; i < c.D; ++i) h[c.oNf() + i] = 1.f;
  }
  CU(cudaMemcpy(md.Wm, h.data(), NP * 4, cudaMemcpyHostToDevice));
  sync_bf16(md);
  std::vector<int> hi(M), ht(M);

  // ---- сервер логитов: stdin — строка «n id1 … idn», stdout — n_vocab float32 логитов позиции n
  if (serve) {
    std::vector<float> lg(c.V);
    std::vector<bf16> lb(c.V);
    int n;
    fprintf(stderr, "готов\n");
    while (scanf("%d", &n) == 1) {
      if (n < 1 || n > T) return 1;
      int Tp = (n + 63) / 64 * 64;
      for (int i = 0; i < Tp; ++i) {
        int v = 0;
        if (i < n && scanf("%d", &v) != 1) return 1;
        hi[i] = v;
      }
      md.T = Tp;
      md.M = Tp;
      CU(cudaMemcpy(md.idx, hi.data(), Tp * 4, cudaMemcpyHostToDevice));
      forward(md, 0.f, false);
      CU(cudaMemcpy(lb.data(), md.logits + (int64_t)(n - 1) * c.V, c.V * 2, cudaMemcpyDeviceToHost));
      for (int i = 0; i < c.V; ++i) lg[i] = __bfloat162float(lb[i]);
      fwrite(lg.data(), 4, c.V, stdout);
      fflush(stdout);
    }
    return 0;
  }

  // ---- режим сверки: один пакет, потеря и градиенты
  if (!check_batch.empty()) {
    std::vector<int> buf(2 * M);
    if (!rd_file(check_batch.c_str(), buf.data(), 2 * M * 4)) {
      fprintf(stderr, "не прочитал пакет %s\n", check_batch.c_str());
      return 1;
    }
    CU(cudaMemcpy(md.idx, buf.data(), M * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(md.tgt, buf.data() + M, M * 4, cudaMemcpyHostToDevice));
    int cnt = 0;
    for (int64_t i = 0; i < M; ++i) cnt += buf[M + i] >= 0;
    for (int rep = 0; rep < 2; ++rep) {
      CU(cudaMemset(md.Gw, 0, NP * 4));
      CU(cudaMemset(md.scal, 0, 64));
      CU(cudaDeviceSynchronize());
      auto t0 = std::chrono::steady_clock::now();
      forward(md, 1.f / cnt);
      CU(cudaDeviceSynchronize());
      auto t1 = std::chrono::steady_clock::now();
      backward(md);
      CU(cudaDeviceSynchronize());
      auto t2 = std::chrono::steady_clock::now();
      float sc[2];
      CU(cudaMemcpy(sc, md.scal, 8, cudaMemcpyDeviceToHost));
      printf("сверка: loss %.6f (токенов %d), вперёд %.1f мс, назад %.1f мс\n", sc[0] / sc[1], cnt,
             std::chrono::duration<double, std::milli>(t1 - t0).count(),
             std::chrono::duration<double, std::milli>(t2 - t1).count());
      if (rep == 1 && getenv("PT_PROF")) {
        g_prof.on = true;
        CU(cudaMemset(md.Gw, 0, NP * 4));
        forward(md, 1.f / cnt);
        backward(md);
        g_prof.report();
        g_prof.on = false;
      }
    }
    if (!grad_dump.empty()) {
      CU(cudaMemcpy(h.data(), md.Gw, NP * 4, cudaMemcpyDeviceToHost));
      wr_file(grad_dump.c_str(), h.data(), NP * 4);
    }
    return 0;
  }

  // ---- обучение
  Data dt;
  Sft sft, sval;
  const bool is_sft = !sft_dir.empty();
  if (is_sft) {
    if (!sft.open(sft_dir, "train", T) || !sval.open(sft_dir, "val", T)) {
      fprintf(stderr, "нет SFT-данных в %s\n", sft_dir.c_str());
      return 1;
    }
    dt = sft.t;
  } else if (!dt.open(data.c_str())) {
    fprintf(stderr, "нет данных %s\n", data.c_str());
    return 1;
  }
  int64_t val_lo = dt.n - std::min<int64_t>(dt.n / 10, val_tokens);
  if (is_sft) val_lo = dt.n;
  if (bs_tokens > 0) accum = std::max<int64_t>(1, bs_tokens / ((int64_t)B * T * world));
  if (rank == 0)
    printf("данные %.2f млрд токенов, шаг = %d×%d×%d×%d = %.0f тыс. токенов\n", dt.n / 1e9, accum, world, B, T,
           (double)accum * world * B * T / 1e3);
  std::mt19937_64 rng(seed * 1000 + rank);
  const int64_t ng = (int64_t)accum * world * B * T;
  double tok_done = 0, tok_mark = 0, t_host = 0, t_comp = 0, t_comm = 0, t_opt = 0;
  cudaEvent_t e0, e1, e2, e3;
  cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
  auto tstart = std::chrono::steady_clock::now(), tmark = tstart;
  int adam_t0 = start_step;
  if (!init_opt.empty()) {
    std::vector<float> o2(2 * NP);
    FILE* f = fopen(init_opt.c_str(), "rb");
    if (!f || fread(o2.data(), 4, 2 * NP, f) != (size_t)(2 * NP)) {
      fprintf(stderr, "не прочитал %s\n", init_opt.c_str());
      return 1;
    }
    fclose(f);
    CU(cudaMemcpy(md.Am, o2.data(), NP * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(md.Av, o2.data() + NP, NP * 4, cudaMemcpyHostToDevice));
    adam_t0 = 0;  // моменты продолжены — поправка смещения по полному счёту шагов
  }
  for (int s = start_step; s < steps; ++s) {
    if (stop_at >= 0 && s >= stop_at) break;
    float lrs = s < warm ? lr * (s + 1) / warm
                         : lr * (0.1f + 0.9f * 0.5f * (1.f + cosf(3.14159265f * std::min(1.f, (float)(s - warm) /
                                                                                              std::max(1, steps - warm)))));
    if (rewarm > 0 && s - start_step < rewarm) lrs *= (float)(s - start_step + 1) / rewarm;
    CU(cudaMemset(md.Gw, 0, NP * 4));
    CU(cudaMemset(md.scal, 0, 64));
    cudaEventRecord(e0);
    for (int a = 0; a < accum; ++a) {
      auto th0 = std::chrono::steady_clock::now();
      float gs = 1.f / (float)(M * accum);
      if (is_sft) {
        std::uniform_int_distribution<size_t> U(0, sft.starts.size() - 1);
        std::vector<int64_t> st(B);
        for (auto& x : st) x = sft.starts[U(rng)];
        int cnt = sft.rows(st.data(), B, T, hi, ht);
        gs = 1.f / (float)(std::max(cnt, 1) * accum);
      } else {
        make_batch(dt, 0, val_lo, rng, B, T, hi, ht);
      }
      CU(cudaMemcpy(md.idx, hi.data(), M * 4, cudaMemcpyHostToDevice));
      CU(cudaMemcpy(md.tgt, ht.data(), M * 4, cudaMemcpyHostToDevice));
      t_host += std::chrono::duration<double>(std::chrono::steady_clock::now() - th0).count();
      forward(md, gs);
      backward(md);
    }
    cudaEventRecord(e1);
#ifdef PT_NCCL
    if (world > 1) {
      ncclAllReduce(md.Gw, md.Gw, NP, ncclFloat, ncclSum, comm, 0);
      ncclAllReduce(md.scal, md.scal, 2, ncclFloat, ncclSum, comm, 0);
    }
#endif
    cudaEventRecord(e2);
    // норма градиента и AdamW
    k_sumsq<<<1024, 256>>>(md.Gw, NP, md.scal + 2);
    const float b1 = 0.9f, b2 = 0.95f;
    float bc1 = 1.f - powf(b1, s - adam_t0 + 1), bc2 = 1.f - powf(b2, s - adam_t0 + 1), gsc = 1.f / world;
    for (int l = 0; l <= c.L; ++l) {
      int64_t o0, nd, o1, nn;
      if (l < c.L) {
        o0 = c.layer() * l;
        nd = c.decay();
        o1 = o0 + c.decay();
        nn = c.layer() - c.decay();
      } else {
        o0 = c.oEmb();
        nd = 0;
        o1 = c.oEmb();
        nn = NP - c.oEmb();
      }
      if (nd)
        k_adamw<<<(nd + 255) / 256, 256>>>(md.Wm + o0, md.Wb + o0, md.Gw + o0, md.Am + o0, md.Av + o0, nd, lrs, wd, b1,
                                           b2, 1e-8f, bc1, bc2, md.scal + 2, 1.f, gsc);
      k_adamw<<<(nn + 255) / 256, 256>>>(md.Wm + o1, md.Wb + o1, md.Gw + o1, md.Am + o1, md.Av + o1, nn, lrs, 0.f, b1,
                                         b2, 1e-8f, bc1, bc2, md.scal + 2, 1.f, gsc);
    }
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);
    {
      float a1, a2, a3;
      cudaEventElapsedTime(&a1, e0, e1);
      cudaEventElapsedTime(&a2, e1, e2);
      cudaEventElapsedTime(&a3, e2, e3);
      t_comp += a1 / 1e3;
      t_comm += a2 / 1e3;
      t_opt += a3 / 1e3;
    }
    tok_done += ng;
    if (rank == 0 && (s % log_every == 0 || s == steps - 1)) {
      float sc[3];
      CU(cudaMemcpy(sc, md.scal, 12, cudaMemcpyDeviceToHost));
      auto now = std::chrono::steady_clock::now();
      double sec = std::chrono::duration<double>(now - tmark).count();
      double tot = std::chrono::duration<double>(now - tstart).count();
      printf("шаг %d  loss %.4f  lr %.2e  |g| %.3f  ток/с %.0f  токенов %.3f млрд  %.1f мин\n", s, sc[0] / sc[1], lrs,
             sqrtf(sc[2]) / world, (tok_done - tok_mark) / sec, tok_done / 1e9, tot / 60);
      tmark = now;
      tok_mark = tok_done;
      printf("   за интервал, с: вычисления %.1f, обмен %.1f, оптимизатор %.1f, подготовка пакетов %.1f\n", t_comp, t_comm,
             t_opt, t_host);
      t_comp = t_comm = t_opt = t_host = 0;
      fflush(stdout);
    }
    if (rank == 0 && val_every > 0 && (s + 1) % val_every == 0) {
      std::mt19937_64 vr(12345);
      double ls = 0, cn = 0;
      for (int vb = 0; vb < 8; ++vb) {
        if (is_sft) {
          std::vector<int64_t> st(B);
          for (int b = 0; b < B; ++b) st[b] = sval.starts[((int64_t)(vb * B + b) * (sval.starts.size() - 1)) / (8 * B - 1)];
          sval.rows(st.data(), B, T, hi, ht);
        } else {
          make_batch(dt, val_lo, dt.n, vr, B, T, hi, ht);
        }
        CU(cudaMemcpy(md.idx, hi.data(), M * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(md.tgt, ht.data(), M * 4, cudaMemcpyHostToDevice));
        CU(cudaMemset(md.scal, 0, 8));
        forward(md, 0.f);
        float sc[2];
        CU(cudaMemcpy(sc, md.scal, 8, cudaMemcpyDeviceToHost));
        ls += sc[0];
        cn += sc[1];
      }
      printf("val шаг %d: %.4f\n", s + 1, ls / cn);
      fflush(stdout);
    }
    if (rank == 0 && save_every > 0 && ((s + 1) % save_every == 0 || s == steps - 1 || s + 1 == stop_at)) {
      CU(cudaMemcpy(h.data(), md.Wm, NP * 4, cudaMemcpyDeviceToHost));
      std::string p = out + "_step" + std::to_string(s + 1) + ".bin";
      wr_file(p.c_str(), h.data(), NP * 4);
      {  // моменты Адама — для продолжения без потерь
        std::vector<float> o2(2 * NP);
        CU(cudaMemcpy(o2.data(), md.Am, NP * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(o2.data() + NP, md.Av, NP * 4, cudaMemcpyDeviceToHost));
        std::string po = out + "_step" + std::to_string(s + 1) + ".opt";
        wr_file(po.c_str(), o2.data(), 2 * NP * 4);
      }
      printf("сохранено %s\n", p.c_str());
    }
  }
  CU(cudaDeviceSynchronize());  // дождаться последних асинхронных обменов, иначе соседи ждут вечно
#ifdef PT_NCCL
  if (comm) ncclCommDestroy(comm);
#endif
  return 0;
}
