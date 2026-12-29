// Gated delta rule для PromeTorch — слитые ядра на bf16-тензорных ядрах (WMMA m16n16k16, накопление fp32).
// Формулы те же, что в DeltaRule.cu / DeltaRuleFast.cu; здесь вместо десятков пакетных GEMM cuBLAS —
// три ядра на прямой проход: подготовка чанка (T, u, w), последовательная рекурсия состояния
// (одно ядро на всю длину, состояние живёт в регистрах), выход. Размеры головы K=V=128, чанк C=64.
//
//   KK = K Kᵀ,  A = strict_lower(β_i e^{G_i−G_j} KK),  T = (I+A)^{-1}
//   u = T diag(β) V,  w = T diag(βe^G) K,  δ = u − w S,  Kd = diag(e^{G_C−G}) K
//   O = scale(diag(e^G) Q S + P δ),  P = M∘(Q Kᵀ),  M_ij = e^{G_i−G_j} (j≤i)
//   S' = e^{G_C} S + Kdᵀ δ

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstdint>
#include <type_traits>

using namespace nvcuda;
typedef __nv_bfloat16 bf16;

namespace drb {

constexpr int C = 64, KD = 128, VD = 128;
constexpr int LDB = 136;  // строка bf16-тайла 128 столбцов (+8 против конфликтов банков)
constexpr int LDT = 72;   // строка bf16-тайла 64 столбца
constexpr int LDF = 68;   // строка fp32-тайла 64 столбца
constexpr int LDS = 40;   // строка bf16-тайла 32 столбца
constexpr int LDSF = 36;  // строка fp32-тайла 32 столбца
constexpr int VT = 32;    // ширина полосы V в рекурсии

typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> FA;
typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::col_major> FAc;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> FB;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> FBc;
typedef wmma::fragment<wmma::accumulator, 16, 16, 16, float> FC;
typedef wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FTa;
typedef wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::row_major> FTb;
typedef wmma::fragment<wmma::accumulator, 16, 16, 8, float> FTc;
template <class F>
__device__ __forceinline__ void tf32(F& f) {
  for (int i = 0; i < f.num_elements; ++i) f.x[i] = wmma::__float_to_tf32(f.x[i]);
}

struct Dm {
  int B, T, H, NC;
};

__device__ __forceinline__ int64_t trow(const Dm& d, int b, int c, int h, int i, int D) {
  return (((int64_t)b * d.T + c * C + i) * d.H + h) * D;
}
__device__ __forceinline__ int64_t sidx(const Dm& d, int b, int c, int h, int i) {
  return ((int64_t)b * d.T + c * C + i) * d.H + h;
}
__device__ __forceinline__ void unpack(const Dm& d, int64_t n, int& b, int& c, int& h) {
  h = n % d.H;
  int64_t r = n / d.H;
  c = r % d.NC;
  b = r / d.NC;
}
__device__ __forceinline__ int64_t slot(const Dm& d, int b, int c, int h) {  // буфер состояний на NC+1 слот
  return (((int64_t)b * (d.NC + 1) + c) * d.H + h) * (int64_t)KD * VD;
}

// rows×128 bf16 из глобальной памяти (шаг строк rs) в shared со строкой LDB
__device__ __forceinline__ void ld_rows(bf16* dst, const bf16* src, int rows, int64_t rs, int tid, int nt) {
  for (int e = tid; e < rows * 16; e += nt) {
    int r = e >> 4, p = e & 15;
    *(uint4*)(dst + r * LDB + p * 8) = *(const uint4*)(src + r * rs + p * 8);
  }
}
// 64×128 fp32 → bf16 shared
__device__ __forceinline__ void ld_rows_f(bf16* dst, const float* src, int64_t rs, int tid, int nt) {
  for (int e = tid; e < 64 * 32; e += nt) {
    int r = e >> 5, p = e & 31;
    float4 f = *(const float4*)(src + r * rs + p * 4);
    __nv_bfloat162* o = (__nv_bfloat162*)(dst + r * LDB + p * 4);
    o[0] = __floats2bfloat162_rn(f.x, f.y);
    o[1] = __floats2bfloat162_rn(f.z, f.w);
  }
}

// ---------------------------------------------------------------- подготовка чанка
// Gc (fp32), T (bf16) сохраняются; u (bf16, в буфер δ) и w (bf16) — для рекурсии.
// T = (I+A)^{-1} блочно: обратные диагональных блоков 16×16 (по варпу на блок, шаффлы),
// затем внедиагональные T_IJ = −T_II Σ_{M=J}^{I−1} A_IM T_MJ по блочным строкам.
__device__ __forceinline__ float tget(const float* Af, int m, int j) {  // элемент T (единичная диагональ)
  return m == j ? 1.f : (m > j ? Af[m * LDF + j] : 0.f);
}
__global__ void __launch_bounds__(256) f_prep(Dm d, const bf16* __restrict__ k, const bf16* __restrict__ v,
                                              const float* __restrict__ g, const float* __restrict__ beta,
                                              float* __restrict__ Gc, bf16* __restrict__ Tsave,
                                              bf16* __restrict__ w, bf16* __restrict__ u) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* Ks = (bf16*)sm;
  bf16* Vs = Ks + 64 * LDB;
  float* Af = (float*)(Vs + 64 * LDB);
  bf16* Tb = (bf16*)(Af + 64 * LDF);
  bf16* Tg = Tb + 64 * LDT;
  float* scr = (float*)(Tg + 64 * LDT);
  float* G = scr + 8 * 256;
  float* Bt = G + 64;
  float* eG = Bt + 64;
  const int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid < 64) Bt[tid] = beta[sidx(d, b, c, h, tid)];
  if (warp == 0) {  // кумсумма g по чанку: по 2 элемента на поток + шаффл-скан
    float a0 = g[sidx(d, b, c, h, 2 * lane)], a1 = g[sidx(d, b, c, h, 2 * lane + 1)];
    float s = a0 + a1;
    for (int o2 = 1; o2 < 32; o2 <<= 1) {
      float t = __shfl_up_sync(0xffffffffu, s, o2);
      if (lane >= o2) s += t;
    }
    G[2 * lane + 1] = s;
    G[2 * lane] = s - a1;
  }
  const int64_t rk = (int64_t)d.H * KD, rv = (int64_t)d.H * VD;
  ld_rows(Ks, k + trow(d, b, c, h, 0, KD), 64, rk, tid, 256);
  {
    const bf16* vc = v + trow(d, b, c, h, 0, VD);
    for (int e = tid; e < 64 * 16; e += 256) {
      int r = e >> 4, p = e & 15;
      __pipeline_memcpy_async(Vs + r * LDB + p * 8, vc + r * rv + p * 8, 16);
    }
    __pipeline_commit();
  }
  __syncthreads();
  if (tid < 64) {
    Gc[n * C + tid] = G[tid];
    eG[tid] = __expf(G[tid]);
  }
  for (int s = 0; s < 2; ++s) {  // KK = K Kᵀ
    int t = warp * 2 + s, r = t >> 2, cc = t & 3;
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < KD / 16; ++kk) {
      FA a;
      FBc bb;
      wmma::load_matrix_sync(a, Ks + r * 16 * LDB + kk * 16, LDB);
      wmma::load_matrix_sync(bb, Ks + cc * 16 * LDB + kk * 16, LDB);
      wmma::mma_sync(acc, a, bb, acc);
    }
    wmma::store_matrix_sync(Af + r * 16 * LDF + cc * 16, acc, LDF, wmma::mem_row_major);
  }
  __syncthreads();
  for (int e = tid; e < C * C; e += 256) {
    int i = e >> 6, j = e & 63;
    float* p = Af + i * LDF + j;
    *p = (i > j) ? Bt[i] * __expf(G[i] - G[j]) * *p : 0.f;
  }
  __syncthreads();
  // Tf — полная T в fp32 (на время обращения живёт в области Tb/Tg): единичная диагональ
  float* Tf = (float*)Tb;
  for (int e = tid; e < 64 * LDF; e += 256) Tf[e] = (e / LDF == e % LDF) ? 1.f : 0.f;
  __syncthreads();
  if (warp < 4) {  // обратные диагональных блоков 16×16: строка i — шаффл-проход
    const int o0 = warp * 16;
    const int j = lane & 15;
    for (int i = 1; i < 16; ++i) {
      float a = Af[(o0 + i) * LDF + o0 + j];
      float s = a;
      for (int m = 1; m < i; ++m) {
        float am = __shfl_sync(0xffffffffu, a, m);
        if (m > j) s += am * Tf[(o0 + m) * LDF + o0 + j];
      }
      if (lane < 16 && j < i) Tf[(o0 + i) * LDF + o0 + j] = -s;
      __syncwarp();
    }
  }
  __syncthreads();
  // уровень 32: T_10 = −T_11 A_10 T_00,  T_32 = −T_33 A_32 T_22  (TF32-тензорные ядра)
  if (warp < 2) {
    const int I = warp * 2 + 1, J = warp * 2;
    float* xs = scr + warp * 256;
    FTc acc;
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < 2; ++kk) {
      FTa a;
      FTb bb;
      wmma::load_matrix_sync(a, Af + I * 16 * LDF + J * 16 + kk * 8, LDF);
      wmma::load_matrix_sync(bb, Tf + (J * 16 + kk * 8) * LDF + J * 16, LDF);
      tf32(a);
      tf32(bb);
      wmma::mma_sync(acc, a, bb, acc);
    }
    wmma::store_matrix_sync(xs, acc, 16, wmma::mem_row_major);
    __syncwarp();
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < 2; ++kk) {
      FTa a;
      FTb bb;
      wmma::load_matrix_sync(a, Tf + I * 16 * LDF + I * 16 + kk * 8, LDF);
      wmma::load_matrix_sync(bb, xs + kk * 8 * 16, 16);
      tf32(a);
      tf32(bb);
      wmma::mma_sync(acc, a, bb, acc);
    }
    for (int e = 0; e < acc.num_elements; ++e) acc.x[e] = -acc.x[e];
    wmma::store_matrix_sync(Tf + I * 16 * LDF + J * 16, acc, LDF, wmma::mem_row_major);
  }
  __syncthreads();
  // уровень 64: T[32:,:32] = −T[32:,32:] A[32:,:32] T[:32,:32]
  float* X = scr;  // 32×36
  if (warp < 4) {
    const int r = warp >> 1, cc = warp & 1;
    FTc acc;
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < 4; ++kk) {
      FTa a;
      FTb bb;
      wmma::load_matrix_sync(a, Af + (32 + 16 * r) * LDF + kk * 8, LDF);
      wmma::load_matrix_sync(bb, Tf + kk * 8 * LDF + 16 * cc, LDF);
      tf32(a);
      tf32(bb);
      wmma::mma_sync(acc, a, bb, acc);
    }
    wmma::store_matrix_sync(X + 16 * r * 36 + 16 * cc, acc, 36, wmma::mem_row_major);
  }
  __syncthreads();
  if (warp < 4) {
    const int r = warp >> 1, cc = warp & 1;
    FTc acc;
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < 4; ++kk) {
      FTa a;
      FTb bb;
      wmma::load_matrix_sync(a, Tf + (32 + 16 * r) * LDF + 32 + kk * 8, LDF);
      wmma::load_matrix_sync(bb, X + kk * 8 * 36 + 16 * cc, 36);
      tf32(a);
      tf32(bb);
      wmma::mma_sync(acc, a, bb, acc);
    }
    for (int e = 0; e < acc.num_elements; ++e) acc.x[e] = -acc.x[e];
    wmma::store_matrix_sync(Tf + (32 + 16 * r) * LDF + 16 * cc, acc, LDF, wmma::mem_row_major);
  }
  __syncthreads();
  for (int e = tid; e < C * C; e += 256) {  // T → Af (область Tf сейчас станет Tb/Tg)
    int i = e >> 6, j = e & 63;
    Af[i * LDF + j] = Tf[i * LDF + j];
  }
  __syncthreads();
  bf16* Tc = Tsave + n * C * C;
  for (int e = tid; e < C * C; e += 256) {
    int i = e >> 6, j = e & 63;
    float t = Af[i * LDF + j];
    Tc[e] = __float2bfloat16(t);
    Tb[i * LDT + j] = __float2bfloat16(t * Bt[j]);
    Tg[i * LDT + j] = __float2bfloat16(t * Bt[j] * eG[j]);
  }
  __pipeline_wait_prior(0);
  __syncthreads();
  // u = Tb V,  w = Tg K  (оба bf16)
  const int rt = warp >> 1;
  float* ws = scr + warp * 256;
  for (int s = 0; s < 4; ++s) {
    int ct = (warp & 1) * 4 + s;
    FC au, aw;
    wmma::fill_fragment(au, 0.f);
    wmma::fill_fragment(aw, 0.f);
    for (int kk = 0; kk < C / 16; ++kk) {
      FA a1, a2;
      FB b1, b2;
      wmma::load_matrix_sync(a1, Tb + rt * 16 * LDT + kk * 16, LDT);
      wmma::load_matrix_sync(b1, Vs + kk * 16 * LDB + ct * 16, LDB);
      wmma::mma_sync(au, a1, b1, au);
      wmma::load_matrix_sync(a2, Tg + rt * 16 * LDT + kk * 16, LDT);
      wmma::load_matrix_sync(b2, Ks + kk * 16 * LDB + ct * 16, LDB);
      wmma::mma_sync(aw, a2, b2, aw);
    }
    const int r8 = lane >> 1, c8 = (lane & 1) * 8;
    for (int pass = 0; pass < 2; ++pass) {
      wmma::store_matrix_sync(ws, pass ? aw : au, 16, wmma::mem_row_major);
      __syncwarp();
      uint4 out;
      __nv_bfloat162* y = (__nv_bfloat162*)&out;
      for (int j = 0; j < 4; ++j) y[j] = __floats2bfloat162_rn(ws[r8 * 16 + c8 + 2 * j], ws[r8 * 16 + c8 + 2 * j + 1]);
      bf16* dst = pass ? w + trow(d, b, c, h, rt * 16 + r8, KD) : u + trow(d, b, c, h, rt * 16 + r8, VD);
      *(uint4*)(dst + ct * 16 + c8) = out;
      __syncwarp();
    }
  }
}

// ---------------------------------------------------------------- рекурсия состояния
// Блок = (полоса V шириной 32, пара (b,h)), 4 варпа; состояние 128×32 — фрагменты-аккумуляторы
// (варп w держит строки 32w..32w+31). w_c и k_c подгружаются cp.async заранее: w следующего чанка —
// пока идёт обновление S, k следующего — пока идёт перевод S в bf16 и δ.
// На чанк: S_c → bf16 (shared и буфер состояний); δ = u − wS (bf16, на место u);
// S ← e^{G_C} S + Kᵀ(e^{G_C−G}∘δ).
__device__ __forceinline__ void cp_rows(bf16* dst, const bf16* src, int64_t rs, int tid) {
  for (int e = tid; e < 64 * 16; e += 128) {
    int r = e >> 4, p = e & 15;
    __pipeline_memcpy_async(dst + r * LDB + p * 8, src + r * rs + p * 8, 16);
  }
}
__global__ void __launch_bounds__(128) f_rec(Dm d, const bf16* __restrict__ k, const float* __restrict__ Gc,
                                             const bf16* __restrict__ w, bf16* __restrict__ u,
                                             bf16* __restrict__ Sb, float* __restrict__ Sfinal) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* Ws = (bf16*)sm;
  bf16* Ks = Ws + 64 * LDB;
  bf16* Sbf = Ks + 64 * LDB;
  bf16* Ds = Sbf + 128 * LDS;
  float* scr = (float*)(Ds + 64 * LDS);
  float* G = scr + 4 * 256;
  const int vt = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r8 = lane >> 1, c8 = (lane & 1) * 8;
  float* ws = scr + warp * 256;
  const int64_t rk = (int64_t)d.H * KD;
  FC S[4];
  for (int s = 0; s < 4; ++s) wmma::fill_fragment(S[s], 0.f);
  cp_rows(Ws, w + trow(d, b, 0, h, 0, KD), rk, tid);
  __pipeline_commit();
  cp_rows(Ks, k + trow(d, b, 0, h, 0, KD), rk, tid);
  __pipeline_commit();
  // u и G следующего чанка — заранее в регистры
  const int iu = warp * 16 + r8;
  uint4 un[2];
  float gn = 0.f;
  auto ld_u = [&](int cc2) {
    for (int s = 0; s < 2; ++s) un[s] = *(const uint4*)(u + trow(d, b, cc2, h, iu, VD) + vt * VT + s * 16 + c8);
    if (tid < 64) gn = Gc[(((int64_t)b * d.NC + cc2) * d.H + h) * C + tid];
  };
  ld_u(0);
  for (int c = 0; c <= d.NC; ++c) {
    if (c < d.NC && tid < 64) G[tid] = gn;
    uint4 uc[2] = {un[0], un[1]};
    bf16* Sg = Sb + slot(d, b, c, h) + vt * VT;
    for (int s = 0; s < 4; ++s) {
      wmma::store_matrix_sync(ws, S[s], 16, wmma::mem_row_major);
      __syncwarp();
      uint4 out;
      __nv_bfloat162* y = (__nv_bfloat162*)&out;
      for (int j = 0; j < 4; ++j) y[j] = __floats2bfloat162_rn(ws[r8 * 16 + c8 + 2 * j], ws[r8 * 16 + c8 + 2 * j + 1]);
      const int row = (2 * warp + (s >> 1)) * 16 + r8, col = (s & 1) * 16 + c8;
      *(uint4*)(Sbf + row * LDS + col) = out;
      *(uint4*)(Sg + (int64_t)row * VD + col) = out;
      if (c == d.NC && Sfinal) {
        float* Fg = Sfinal + ((int64_t)b * d.H + h) * KD * VD + (int64_t)row * VD + vt * VT + col;
        for (int j = 0; j < 8; ++j) Fg[j] = ws[r8 * 16 + c8 + j];
      }
      __syncwarp();
    }
    if (c == d.NC) break;
    if (c + 1 < d.NC) ld_u(c + 1);
    __pipeline_wait_prior(1);  // w_c готов (k_c может ещё идти)
    __syncthreads();
    // δ = u − w S: строки 16·warp, обе половины полосы
    const float GC = G[C - 1];
    const float fd = __expf(GC - G[iu]);
    for (int s = 0; s < 2; ++s) {
      FC acc, uf;
      wmma::fill_fragment(acc, 0.f);
      for (int kk = 0; kk < KD / 16; ++kk) {
        FA a;
        FB bb;
        wmma::load_matrix_sync(a, Ws + warp * 16 * LDB + kk * 16, LDB);
        wmma::load_matrix_sync(bb, Sbf + kk * 16 * LDS + s * 16, LDS);
        wmma::mma_sync(acc, a, bb, acc);
      }
      const __nv_bfloat162* x = (const __nv_bfloat162*)&uc[s];
      for (int j = 0; j < 4; ++j) {
        float2 t = __bfloat1622float2(x[j]);
        ws[r8 * 16 + c8 + 2 * j] = t.x;
        ws[r8 * 16 + c8 + 2 * j + 1] = t.y;
      }
      __syncwarp();
      wmma::load_matrix_sync(uf, ws, 16, wmma::mem_row_major);
      for (int j = 0; j < uf.num_elements; ++j) uf.x[j] -= acc.x[j];
      wmma::store_matrix_sync(ws, uf, 16, wmma::mem_row_major);
      __syncwarp();
      uint4 o1, o2;
      __nv_bfloat162 *y1 = (__nv_bfloat162*)&o1, *y2 = (__nv_bfloat162*)&o2;
      for (int j = 0; j < 4; ++j) {
        float a0 = ws[r8 * 16 + c8 + 2 * j], a1 = ws[r8 * 16 + c8 + 2 * j + 1];
        y1[j] = __floats2bfloat162_rn(a0, a1);
        y2[j] = __floats2bfloat162_rn(a0 * fd, a1 * fd);
      }
      *(uint4*)(u + trow(d, b, c, h, iu, VD) + vt * VT + s * 16 + c8) = o1;
      *(uint4*)(Ds + iu * LDS + s * 16 + c8) = o2;
      __syncwarp();
    }
    __pipeline_wait_prior(0);  // k_c
    __syncthreads();
    if (c + 1 < d.NC) {
      cp_rows(Ws, w + trow(d, b, c + 1, h, 0, KD), rk, tid);
      __pipeline_commit();
    }
    // S ← e^{G_C} S + Kᵀ Ds
    const float eg = __expf(GC);
    for (int s = 0; s < 4; ++s) {
      const int rt = 2 * warp + (s >> 1), ct = s & 1;
      for (int j = 0; j < S[s].num_elements; ++j) S[s].x[j] *= eg;
      for (int kk = 0; kk < C / 16; ++kk) {
        FAc a;
        FB bb;
        wmma::load_matrix_sync(a, Ks + kk * 16 * LDB + rt * 16, LDB);
        wmma::load_matrix_sync(bb, Ds + kk * 16 * LDS + ct * 16, LDS);
        wmma::mma_sync(S[s], a, bb, S[s]);
      }
    }
    __syncthreads();
    if (c + 1 < d.NC) {
      cp_rows(Ks, k + trow(d, b, c + 1, h, 0, KD), rk, tid);
      __pipeline_commit();
    }
  }
}

// ---------------------------------------------------------------- выход (параллельно по чанкам)
// Блок = (чанк, половина V). O = scale(Qg S_c + P δ), Qg = e^G∘Q, P = M∘(QKᵀ) (считается обоими
// блоками чанка). Плитки q, k, S_c, δ подгружаются в shared через cp.async.
constexpr int LDH = 72;  // строка bf16-тайла 64 столбца (половина V)
__global__ void __launch_bounds__(256) f_out(Dm d, float scale, const bf16* __restrict__ q,
                                             const bf16* __restrict__ k, const float* __restrict__ Gc,
                                             const bf16* __restrict__ dl, const bf16* __restrict__ Sb,
                                             bf16* __restrict__ o) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* Qs = (bf16*)sm;
  bf16* Ks = Qs + 64 * LDB;
  bf16* Ss = Ks + 64 * LDB;
  bf16* Dh = Ss + 128 * LDH;
  bf16* Pb = Dh + 64 * LDH;
  float* scr = (float*)(Pb + 64 * LDT);
  float* G = scr + 8 * 256;
  const int64_t n = blockIdx.x >> 1;
  const int half = blockIdx.x & 1;
  int b, c, h;
  unpack(d, n, b, c, h);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r8 = lane >> 1, c8 = (lane & 1) * 8;
  float* ws = scr + warp * 256;
  const int64_t rk = (int64_t)d.H * KD, rv = (int64_t)d.H * VD;
  const bf16* qc = q + trow(d, b, c, h, 0, KD);
  const bf16* kc = k + trow(d, b, c, h, 0, KD);
  for (int e = tid; e < 64 * 16; e += 256) {
    int r = e >> 4, p = e & 15;
    __pipeline_memcpy_async(Qs + r * LDB + p * 8, qc + r * rk + p * 8, 16);
    __pipeline_memcpy_async(Ks + r * LDB + p * 8, kc + r * rk + p * 8, 16);
  }
  __pipeline_commit();
  const bf16* Sc = Sb + slot(d, b, c, h) + half * 64;
  const bf16* dc = dl + trow(d, b, c, h, 0, VD) + half * 64;
  for (int e = tid; e < 128 * 8; e += 256) {
    int r = e >> 3, p = e & 7;
    __pipeline_memcpy_async(Ss + r * LDH + p * 8, Sc + (int64_t)r * VD + p * 8, 16);
    if (r < 64) __pipeline_memcpy_async(Dh + r * LDH + p * 8, dc + r * rv + p * 8, 16);
  }
  __pipeline_commit();
  if (tid < 64) G[tid] = Gc[n * C + tid];
  for (int e = tid; e < 64 * LDT; e += 256) Pb[e] = __float2bfloat16(0.f);
  __pipeline_wait_prior(1);
  __syncthreads();
  for (int t = warp; t < 10; t += 8) {
    int r = t < 1 ? 0 : t < 3 ? 1 : t < 6 ? 2 : 3;
    int cc = t - r * (r + 1) / 2;
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < KD / 16; ++kk) {
      FA a;
      FBc bb;
      wmma::load_matrix_sync(a, Qs + r * 16 * LDB + kk * 16, LDB);
      wmma::load_matrix_sync(bb, Ks + cc * 16 * LDB + kk * 16, LDB);
      wmma::mma_sync(acc, a, bb, acc);
    }
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int j = 0; j < 8; ++j) {
      int i = r * 16 + r8, jj = cc * 16 + c8 + j;
      Pb[i * LDT + jj] = __float2bfloat16(jj <= i ? __expf(G[i] - G[jj]) * ws[r8 * 16 + c8 + j] : 0.f);
    }
    __syncwarp();
  }
  __syncthreads();
  for (int e = tid; e < 64 * 64; e += 256) {  // Qs → Qg = e^{G_i} q_i
    int i = e >> 6, p = (e & 63) * 2;
    __nv_bfloat162* x = (__nv_bfloat162*)(Qs + i * LDB + p);
    float2 t = __bfloat1622float2(*x);
    float f = __expf(G[i]);
    *x = __floats2bfloat162_rn(t.x * f, t.y * f);
  }
  __pipeline_wait_prior(0);
  __syncthreads();
  const int rt = warp >> 1;
  for (int s = 0; s < 2; ++s) {
    const int ct = (warp & 1) * 2 + s;
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    for (int kk = 0; kk < KD / 16; ++kk) {
      FA a;
      FB bb;
      wmma::load_matrix_sync(a, Qs + rt * 16 * LDB + kk * 16, LDB);
      wmma::load_matrix_sync(bb, Ss + kk * 16 * LDH + ct * 16, LDH);
      wmma::mma_sync(acc, a, bb, acc);
    }
    for (int kk = 0; kk <= rt; ++kk) {
      FA a;
      FB bb;
      wmma::load_matrix_sync(a, Pb + rt * 16 * LDT + kk * 16, LDT);
      wmma::load_matrix_sync(bb, Dh + kk * 16 * LDH + ct * 16, LDH);
      wmma::mma_sync(acc, a, bb, acc);
    }
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    uint4 out;
    __nv_bfloat162* y = (__nv_bfloat162*)&out;
    for (int j = 0; j < 4; ++j)
      y[j] = __floats2bfloat162_rn(scale * ws[r8 * 16 + c8 + 2 * j], scale * ws[r8 * 16 + c8 + 2 * j + 1]);
    *(uint4*)(o + trow(d, b, c, h, rt * 16 + r8, VD) + half * 64 + ct * 16 + c8) = out;
    __syncwarp();
  }
}

constexpr int SM_PREP = 64 * LDB * 2 * 2 + 64 * LDF * 4 + 64 * LDT * 2 * 2 + 8 * 256 * 4 + 192 * 4;
constexpr int SM_OUT = 64 * LDB * 2 * 2 + 128 * LDH * 2 + 64 * LDH * 2 + 64 * LDT * 2 + 8 * 256 * 4 + 64 * 4;
constexpr int SM_REC = 64 * LDB * 2 * 2 + 128 * LDS * 2 + 64 * LDS * 2 + 4 * 256 * 4 + 64 * 4;

}  // namespace drb

using namespace drb;

extern "C" {

// сохраняемое между проходами, в байтах: Gc (fp32) | T (bf16) | δ (bf16) | w (bf16) | S_0..S_NC (bf16)
int64_t drb_saved_bytes(int B, int T, int H) {
  int64_t NC = T / C, N = (int64_t)B * NC * H, tok = (int64_t)B * T * H;
  return 4 * N * C + 2 * (N * C * C + tok * VD + tok * KD + (N + (int64_t)B * H) * KD * VD);
}

// q,k,v — bf16 [B,T,H,128]; g, beta — fp32 [B,T,H]; o — bf16 [B,T,H,128]
int drb_forward(const void* q, const void* k, const void* v, const float* g, const float* beta, void* o,
                void* saved, float* Sfinal, int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
  if (T % C || K != KD || V != VD) return 1;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(f_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_PREP);
    cudaFuncSetAttribute(f_rec, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_REC);
    cudaFuncSetAttribute(f_rec, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(f_out, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_OUT);
    cudaFuncSetAttribute(f_out, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(f_prep, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  Dm d{B, T, H, T / C};
  int64_t N = (int64_t)B * d.NC * H, tok = (int64_t)B * T * H;
  float* Gc = (float*)saved;
  bf16* Tm = (bf16*)(Gc + N * C);
  bf16* dl = Tm + N * C * C;
  bf16* w = dl + tok * VD;
  bf16* Sb = w + tok * KD;
  const bf16 *Q = (const bf16*)q, *Kp = (const bf16*)k, *Vp = (const bf16*)v;
  f_prep<<<N, 256, SM_PREP, st>>>(d, Kp, Vp, g, beta, Gc, Tm, w, dl);
  f_rec<<<dim3(VD / VT, B * H), 128, SM_REC, st>>>(d, Kp, Gc, w, dl, Sb, Sfinal);
  f_out<<<2 * N, 256, SM_OUT, st>>>(d, scale, Q, Kp, Gc, dl, Sb, (bf16*)o);
  return (int)cudaGetLastError();
}

}  // extern "C"

// ===================================================================== обратный проход
// dδ = scale Pᵀ dO + Kd dS',  dS = scale Qgᵀ dO + e^{G_C} dS' − wᵀ dδ   (рекурсия, b_rec)
// Rr = dO δᵀ, R = M∘Rr, Z = Rr∘P,  SdO = dO Sᵀ,  dSδ = δ dS'ᵀ,  dw = −dδ Sᵀ        (b_state, b_main)
// dq = scale(e^G SdO + R K),  dk = scale RᵀQ + e^{G_C−G} dSδ + βe^G Y + Āsym K
// X = Tᵀ dδ, Y = Tᵀ dw, dv = βX,  dT = dδ(βV)ᵀ + dw(βe^G K)ᵀ,  dA = −strict_lower(Tᵀ dT Tᵀ)
namespace drb {

template <bool AT, bool BT>
__device__ __forceinline__ void mmk(FC& acc, const bf16* A, unsigned lda, const bf16* B, unsigned ldb, int ks) {
  for (int kk = 0; kk < ks; ++kk) {
    typename std::conditional<AT, FAc, FA>::type a;
    typename std::conditional<BT, FBc, FB>::type bb;
    wmma::load_matrix_sync(a, AT ? A + kk * 16 * lda : A + kk * 16, lda);
    wmma::load_matrix_sync(bb, BT ? B + kk * 16 : B + kk * 16 * ldb, ldb);
    wmma::mma_sync(acc, a, bb, acc);
  }
}
__device__ __forceinline__ void ld8(const bf16* p, float* f) {
  uint4 raw = *(const uint4*)p;
  const __nv_bfloat162* x = (const __nv_bfloat162*)&raw;
  for (int j = 0; j < 4; ++j) {
    float2 t = __bfloat1622float2(x[j]);
    f[2 * j] = t.x;
    f[2 * j + 1] = t.y;
  }
}
__device__ __forceinline__ void st8(bf16* p, const float* f) {
  uint4 out;
  __nv_bfloat162* y = (__nv_bfloat162*)&out;
  for (int j = 0; j < 4; ++j) y[j] = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
  *(uint4*)p = out;
}
// сумма по строке тайла (2 потока на строку) → atomicAdd в shared
__device__ __forceinline__ void rowadd(float* vec, int row, float v, int lane) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  if (!(lane & 1)) atomicAdd(vec + row, v);
}
__device__ __forceinline__ void cp_tile(bf16* dst, int ld, const bf16* src, int64_t rs, int rows, int tid, int nt) {
  for (int e = tid; e < rows * 16; e += nt) {
    int r = e >> 4, p = e & 15;
    __pipeline_memcpy_async(dst + r * ld + p * 8, src + r * rs + p * 8, 16);
  }
}
// vec_i += Σ_j M_ij − Σ_m M_mi (и, если R задана, vr_i += Σ_j R_ij): 4 потока на строку + шаффл
__device__ __forceinline__ void rowcol(const float* M, const float* R, float* vec, float* vr, int tid) {
  const int i = tid >> 2, p = (tid & 3) * 16;
  float a = 0.f, rsum = 0.f;
  for (int j = p; j < p + 16; ++j) {
    a += M[i * LDF + j] - M[j * LDF + i];
    if (R) rsum += R[i * LDF + j];
  }
  a += __shfl_xor_sync(0xffffffffu, a, 1);
  a += __shfl_xor_sync(0xffffffffu, a, 2);
  rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
  rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);
  if (!(tid & 3)) {
    vec[i] += a;
    if (R) vr[i] += rsum;
  }
}
__device__ __forceinline__ void tri(int t, int& r, int& cc) {
  r = t < 1 ? 0 : t < 3 ? 1 : t < 6 ? 2 : 3;
  cc = t - r * (r + 1) / 2;
}

// ---- 1) dδ₀ = scale Pᵀ dO (bf16, в буфер dδ),  QgdO = scale Qgᵀ dO (bf16, [N,K,V])
__global__ void __launch_bounds__(256) b_pre(Dm d, float scale, const bf16* __restrict__ q,
                                             const bf16* __restrict__ k, const bf16* __restrict__ dO,
                                             const float* __restrict__ Gc, bf16* __restrict__ ddl,
                                             bf16* __restrict__ QgdO) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* Qs = (bf16*)sm;
  bf16* Ks = Qs + 64 * LDB;
  bf16* Os = Ks + 64 * LDB;
  bf16* Pb = Os + 64 * LDB;
  float* scr = (float*)(Pb + 64 * LDT);
  float* G = scr + 8 * 256;
  const int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r8 = lane >> 1, c8 = (lane & 1) * 8;
  float* ws = scr + warp * 256;
  const int64_t rk = (int64_t)d.H * KD;
  cp_tile(Qs, LDB, q + trow(d, b, c, h, 0, KD), rk, 64, tid, 256);
  cp_tile(Ks, LDB, k + trow(d, b, c, h, 0, KD), rk, 64, tid, 256);
  cp_tile(Os, LDB, dO + trow(d, b, c, h, 0, VD), rk, 64, tid, 256);
  __pipeline_commit();
  if (tid < 64) G[tid] = Gc[n * C + tid];
  for (int e = tid; e < 64 * LDT; e += 256) Pb[e] = __float2bfloat16(0.f);
  __pipeline_wait_prior(0);
  __syncthreads();
  for (int t = warp; t < 10; t += 8) {
    int r, cc;
    tri(t, r, cc);
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    mmk<false, true>(acc, Qs + r * 16 * LDB, LDB, Ks + cc * 16 * LDB, LDB, 8);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int j = 0; j < 8; ++j) {
      int i = r * 16 + r8, jj = cc * 16 + c8 + j;
      Pb[i * LDT + jj] = __float2bfloat16(jj <= i ? __expf(G[i] - G[jj]) * ws[r8 * 16 + c8 + j] : 0.f);
    }
    __syncwarp();
  }
  __syncthreads();
  const int rt = warp >> 1;
  for (int s = 0; s < 4; ++s) {
    const int ct = (warp & 1) * 4 + s;
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    mmk<true, false>(acc, Pb + rt * 16 * LDT + rt * 16, LDT, Os + rt * 16 * LDB + ct * 16, LDB, 4 - rt);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    float f[8];
    for (int j = 0; j < 8; ++j) f[j] = scale * ws[r8 * 16 + c8 + j];
    st8(ddl + trow(d, b, c, h, rt * 16 + r8, VD) + ct * 16 + c8, f);
    __syncwarp();
  }
  for (int e = tid; e < 64 * 64; e += 256) {
    int i = e >> 6, p = (e & 63) * 2;
    __nv_bfloat162* x = (__nv_bfloat162*)(Qs + i * LDB + p);
    float2 t = __bfloat1622float2(*x);
    float f = __expf(G[i]);
    *x = __floats2bfloat162_rn(t.x * f, t.y * f);
  }
  __syncthreads();
  bf16* Qo = QgdO + n * (int64_t)KD * VD;
  for (int ct = 0; ct < 8; ++ct) {
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    mmk<true, false>(acc, Qs + warp * 16, LDB, Os + ct * 16, LDB, 4);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    float f[8];
    for (int j = 0; j < 8; ++j) f[j] = scale * ws[r8 * 16 + c8 + j];
    st8(Qo + (warp * 16 + r8) * VD + ct * 16 + c8, f);
    __syncwarp();
  }
}

// ---- 2) обратная рекурсия по состоянию: dS' хранится (bf16) в слоте c+1, dδ — на месте dδ₀
__global__ void __launch_bounds__(128) b_rec(Dm d, const bf16* __restrict__ k, const float* __restrict__ Gc,
                                             const bf16* __restrict__ w, bf16* __restrict__ ddl,
                                             const bf16* __restrict__ QgdO, bf16* __restrict__ dSb) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* Ks = (bf16*)sm;
  bf16* Ws = Ks + 64 * LDB;
  bf16* Sbf = Ws + 64 * LDB;
  bf16* Dd = Sbf + 128 * LDS;
  float* scr = (float*)(Dd + 64 * LDS);
  float* G = scr + 4 * 256;
  const int vt = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r8 = lane >> 1, c8 = (lane & 1) * 8;
  float* ws = scr + warp * 256;
  const int64_t rk = (int64_t)d.H * KD;
  FC dS[4];
  for (int s = 0; s < 4; ++s) wmma::fill_fragment(dS[s], 0.f);
  const int c0 = d.NC - 1;
  cp_rows(Ks, k + trow(d, b, c0, h, 0, KD), rk, tid);
  __pipeline_commit();
  cp_rows(Ws, w + trow(d, b, c0, h, 0, KD), rk, tid);
  __pipeline_commit();
  const int iu = warp * 16 + r8;
  uint4 dn[2], qn[4];
  float gn = 0.f;
  auto ld_r = [&](int cc2) {
    const int64_t n2 = ((int64_t)b * d.NC + cc2) * d.H + h;
    for (int s = 0; s < 2; ++s) dn[s] = *(const uint4*)(ddl + trow(d, b, cc2, h, iu, VD) + vt * VT + s * 16 + c8);
    for (int s = 0; s < 4; ++s)
      qn[s] = *(const uint4*)(QgdO + n2 * KD * VD + (int64_t)((2 * warp + (s >> 1)) * 16 + r8) * VD + vt * VT +
                              (s & 1) * 16 + c8);
    if (tid < 64) gn = Gc[n2 * C + tid];
  };
  ld_r(c0);
  for (int c = c0; c >= 0; --c) {
    if (tid < 64) G[tid] = gn;
    uint4 dc[2] = {dn[0], dn[1]};
    uint4 qc[4] = {qn[0], qn[1], qn[2], qn[3]};
    bf16* Sg = dSb + slot(d, b, c + 1, h) + vt * VT;
    for (int s = 0; s < 4; ++s) {
      wmma::store_matrix_sync(ws, dS[s], 16, wmma::mem_row_major);
      __syncwarp();
      uint4 out;
      __nv_bfloat162* y = (__nv_bfloat162*)&out;
      for (int j = 0; j < 4; ++j) y[j] = __floats2bfloat162_rn(ws[r8 * 16 + c8 + 2 * j], ws[r8 * 16 + c8 + 2 * j + 1]);
      const int row = (2 * warp + (s >> 1)) * 16 + r8, col = (s & 1) * 16 + c8;
      *(uint4*)(Sbf + row * LDS + col) = out;
      *(uint4*)(Sg + (int64_t)row * VD + col) = out;
      __syncwarp();
    }
    if (c > 0) ld_r(c - 1);
    __pipeline_wait_prior(1);  // k_c
    __syncthreads();
    const float GC = G[C - 1];
    const float fd = __expf(GC - G[iu]);
    for (int s = 0; s < 2; ++s) {  // dδ = dδ₀ + e^{G_C−G}∘(K dS')
      FC acc;
      wmma::fill_fragment(acc, 0.f);
      mmk<false, false>(acc, Ks + warp * 16 * LDB, LDB, Sbf + s * 16, LDS, 8);
      wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
      __syncwarp();
      float f[8];
      const __nv_bfloat162* x = (const __nv_bfloat162*)&dc[s];
      for (int j = 0; j < 4; ++j) {
        float2 t = __bfloat1622float2(x[j]);
        f[2 * j] = t.x + fd * ws[r8 * 16 + c8 + 2 * j];
        f[2 * j + 1] = t.y + fd * ws[r8 * 16 + c8 + 2 * j + 1];
      }
      st8(ddl + trow(d, b, c, h, iu, VD) + vt * VT + s * 16 + c8, f);
      st8(Dd + iu * LDS + s * 16 + c8, f);
      __syncwarp();
    }
    __pipeline_wait_prior(0);  // w_c
    __syncthreads();
    if (c > 0) {
      cp_rows(Ks, k + trow(d, b, c - 1, h, 0, KD), rk, tid);
      __pipeline_commit();
    }
    const float eg = __expf(GC);
    for (int s = 0; s < 4; ++s) {  // dS = e^{G_C} dS' + QgdO − wᵀ dδ
      const int rt = 2 * warp + (s >> 1), ct = s & 1;
      float f[8];
      const __nv_bfloat162* x = (const __nv_bfloat162*)&qc[s];
      for (int j = 0; j < 4; ++j) {
        float2 t = __bfloat1622float2(x[j]);
        ws[r8 * 16 + c8 + 2 * j] = t.x;
        ws[r8 * 16 + c8 + 2 * j + 1] = t.y;
      }
      (void)f;
      __syncwarp();
      FC qf;
      wmma::load_matrix_sync(qf, ws, 16, wmma::mem_row_major);
      for (int j = 0; j < dS[s].num_elements; ++j) dS[s].x[j] = eg * dS[s].x[j] + qf.x[j];
      __syncwarp();
      for (int kk = 0; kk < C / 16; ++kk) {
        FAc a;
        FB bb;
        wmma::load_matrix_sync(a, Ws + kk * 16 * LDB + rt * 16, LDB);
        for (int j = 0; j < a.num_elements; ++j) a.x[j] = __hneg(a.x[j]);
        wmma::load_matrix_sync(bb, Dd + kk * 16 * LDS + ct * 16, LDS);
        wmma::mma_sync(dS[s], a, bb, dS[s]);
      }
    }
    __syncthreads();
    if (c > 0) {
      cp_rows(Ws, w + trow(d, b, c - 1, h, 0, KD), rk, tid);
      __pipeline_commit();
    }
  }
}

// ---- 3) вклады состояний: dq₀ = scale e^G dO Sᵀ, dk₀ = e^{G_C−G} δ dS'ᵀ (fp32), dw = −dδ Sᵀ (bf16),
//         dG₀_i = scale e^{G_i} q_i·(dO Sᵀ)_i − c_i,  dG₀_C += e^{G_C}⟨S,dS'⟩ + Σc,  c_i = k_i·dk₀_i
__global__ void __launch_bounds__(512) b_state(Dm d, float scale, const bf16* __restrict__ q,
                                               const bf16* __restrict__ k, const bf16* __restrict__ dO,
                                               const float* __restrict__ Gc, const bf16* __restrict__ dl,
                                               const bf16* __restrict__ ddl, const bf16* __restrict__ Sb,
                                               const bf16* __restrict__ dSb, bf16* __restrict__ dqp,
                                               bf16* __restrict__ dkp, bf16* __restrict__ dw,
                                               float* __restrict__ dGb) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* Sc = (bf16*)sm;
  bf16* dSp = Sc + 128 * LDB;
  bf16* Os = dSp + 128 * LDB;
  bf16* Dl = Os + 64 * LDB;
  bf16* DD = Dl + 64 * LDB;
  float* scr = (float*)(DD + 64 * LDB);
  float* G = scr + 16 * 256;
  float* vq = G + 64;
  float* vc = vq + 64;
  float* red = vc + 64;  // 16
  const int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r8 = lane >> 1, c8 = (lane & 1) * 8;
  float* ws = scr + warp * 256;
  const int64_t rk = (int64_t)d.H * KD;
  cp_tile(Sc, LDB, Sb + slot(d, b, c, h), VD, 128, tid, 512);
  cp_tile(dSp, LDB, dSb + slot(d, b, c + 1, h), VD, 128, tid, 512);
  cp_tile(Os, LDB, dO + trow(d, b, c, h, 0, VD), rk, 64, tid, 512);
  cp_tile(Dl, LDB, dl + trow(d, b, c, h, 0, VD), rk, 64, tid, 512);
  cp_tile(DD, LDB, ddl + trow(d, b, c, h, 0, VD), rk, 64, tid, 512);
  __pipeline_commit();
  if (tid < 64) {
    G[tid] = Gc[n * C + tid];
    vq[tid] = 0.f;
    vc[tid] = 0.f;
  }
  __pipeline_wait_prior(0);
  __syncthreads();
  const int rt = warp >> 2, i = rt * 16 + r8;
  const float GC = G[C - 1], eq = scale * __expf(G[i]), ek = __expf(GC - G[i]);
  for (int s = 0; s < 2; ++s) {
    const int ct = (warp & 3) * 2 + s;
    const int64_t o = trow(d, b, c, h, i, KD) + ct * 16 + c8;
    float f[8], x[8], dot;
    FC acc;
    // dO Sᵀ
    wmma::fill_fragment(acc, 0.f);
    mmk<false, true>(acc, Os + rt * 16 * LDB, LDB, Sc + ct * 16 * LDB, LDB, 8);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    ld8(q + o, x);
    dot = 0.f;
    for (int j = 0; j < 8; ++j) {
      f[j] = eq * ws[r8 * 16 + c8 + j];
      dot += f[j] * x[j];
    }
    st8(dqp + o, f);
    rowadd(vq, i, dot, lane);
    __syncwarp();
    // δ dS'ᵀ
    wmma::fill_fragment(acc, 0.f);
    mmk<false, true>(acc, Dl + rt * 16 * LDB, LDB, dSp + ct * 16 * LDB, LDB, 8);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    ld8(k + o, x);
    dot = 0.f;
    for (int j = 0; j < 8; ++j) {
      f[j] = ek * ws[r8 * 16 + c8 + j];
      dot += f[j] * x[j];
    }
    st8(dkp + o, f);
    rowadd(vc, i, dot, lane);
    __syncwarp();
    // dw = −dδ Sᵀ
    wmma::fill_fragment(acc, 0.f);
    mmk<false, true>(acc, DD + rt * 16 * LDB, LDB, Sc + ct * 16 * LDB, LDB, 8);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int j = 0; j < 8; ++j) f[j] = -ws[r8 * 16 + c8 + j];
    st8(dw + o, f);
    __syncwarp();
  }
  float sd = 0.f;
  for (int e = tid; e < 128 * 64; e += 512) {
    int r = e >> 6, p = (e & 63) * 2;
    float2 a = __bfloat1622float2(*(const __nv_bfloat162*)(Sc + r * LDB + p));
    float2 bq = __bfloat1622float2(*(const __nv_bfloat162*)(dSp + r * LDB + p));
    sd += a.x * bq.x + a.y * bq.y;
  }
  for (int o2 = 16; o2; o2 >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o2);
  if (lane == 0) red[warp] = sd;
  __syncthreads();
  if (tid < 64) {
    float v = vq[tid] - vc[tid];
    if (tid == 63) {
      float a = 0.f, cs = 0.f;
      for (int w2 = 0; w2 < 16; ++w2) a += red[w2];
      for (int m = 0; m < 64; ++m) cs += vc[m];
      v += __expf(GC) * a + cs;
    }
    dGb[n * C + tid] = v;
  }
}

// ---- 4) всё остальное внутри чанка; градиенты пишутся один раз
__global__ void __launch_bounds__(512) b_main(Dm d, float scale, const bf16* __restrict__ q,
                                              const bf16* __restrict__ k, const bf16* __restrict__ v,
                                              const float* __restrict__ beta, const bf16* __restrict__ dO,
                                              const float* __restrict__ Gc, const bf16* __restrict__ Tsave,
                                              const bf16* __restrict__ dl, const bf16* __restrict__ ddl,
                                              const bf16* __restrict__ dw, const float* __restrict__ dGb,
                                              bf16* __restrict__ dq, bf16* __restrict__ dk, bf16* __restrict__ dv,
                                              float* __restrict__ dg, float* __restrict__ dbeta) {
  extern __shared__ __align__(128) unsigned char sm[];
  bf16* R1 = (bf16*)sm;      // q → v
  bf16* Ks = R1 + 64 * LDB;  // k
  bf16* R3 = Ks + 64 * LDB;  // dO → dδ
  bf16* R4 = R3 + 64 * LDB;  // δ → dw
  bf16* Ts = R4 + 64 * LDB;  // T
  float* F1 = (float*)(Ts + 64 * LDT);
  float* F2 = F1 + 64 * LDF;
  bf16* B1 = (bf16*)(F2 + 64 * LDF);
  bf16* B2 = B1 + 64 * LDT;
  float* scr = (float*)(B2 + 64 * LDT);
  float* G = scr + 16 * 256;
  float* Bt = G + 64;
  float* eG = Bt + 64;
  float* dG = eG + 64;
  float* dB = dG + 64;
  const int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r8 = lane >> 1, c8 = (lane & 1) * 8;
  float* ws = scr + warp * 256;
  const int64_t rk = (int64_t)d.H * KD;
  const int64_t t0 = trow(d, b, c, h, 0, KD);
  cp_tile(R1, LDB, q + t0, rk, 64, tid, 512);
  cp_tile(Ks, LDB, k + t0, rk, 64, tid, 512);
  cp_tile(R3, LDB, dO + t0, rk, 64, tid, 512);
  cp_tile(R4, LDB, dl + t0, rk, 64, tid, 512);
  for (int e = tid; e < 64 * 8; e += 512) {
    int r = e >> 3, p = e & 7;
    __pipeline_memcpy_async(Ts + r * LDT + p * 8, Tsave + n * C * C + r * 64 + p * 8, 16);
  }
  __pipeline_commit();
  if (tid < 64) {
    G[tid] = Gc[n * C + tid];
    Bt[tid] = beta[sidx(d, b, c, h, tid)];
    eG[tid] = __expf(G[tid]);
    dG[tid] = dGb[n * C + tid];
    dB[tid] = 0.f;
  }
  for (int e = tid; e < 64 * LDT; e += 512) B1[e] = __float2bfloat16(0.f);
  __pipeline_wait_prior(0);
  __syncthreads();
  // S1: нижние тайлы QKᵀ → F1, dO δᵀ → F2
  for (int t = warp; t < 20; t += 16) {
    int r, cc;
    tri(t % 10, r, cc);
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    if (t < 10) {
      mmk<false, true>(acc, R1 + r * 16 * LDB, LDB, Ks + cc * 16 * LDB, LDB, 8);
      wmma::store_matrix_sync(F1 + r * 16 * LDF + cc * 16, acc, LDF, wmma::mem_row_major);
    } else {
      mmk<false, true>(acc, R3 + r * 16 * LDB, LDB, R4 + cc * 16 * LDB, LDB, 8);
      wmma::store_matrix_sync(F2 + r * 16 * LDF + cc * 16, acc, LDF, wmma::mem_row_major);
    }
  }
  __syncthreads();
  cp_tile(R3, LDB, dq + t0, rk, 64, tid, 512);  // dq₀, dk₀ (bf16, записаны b_state)
  cp_tile(R4, LDB, dk + t0, rk, 64, tid, 512);
  __pipeline_commit();
  // S2: R = M∘Rr (bf16 → B1), Z = scale·Rr∘P → F1 (нижний треугольник, остальное 0)
  for (int e = tid; e < C * C; e += 512) {
    int i = e >> 6, j = e & 63;
    float z = 0.f;
    if (j <= i) {
      float m = __expf(G[i] - G[j]);
      float rr = F2[i * LDF + j];
      z = scale * rr * m * F1[i * LDF + j];
      B1[i * LDT + j] = __float2bfloat16(m * rr);
    }
    F1[i * LDF + j] = z;
  }
  __syncthreads();
  if (tid < 256) rowcol(F1, nullptr, dG, nullptr, tid);  // dG_i += Σ_j Z_ij − Σ_m Z_mi
  __syncthreads();
  // S3: dq = dq₀ + scale R K;  dk-аккумуляторы = dk₀ + scale RᵀQ
  __pipeline_wait_prior(0);
  __syncthreads();
  const int rt = warp >> 2, i = rt * 16 + r8;
  FC dK[2];
  for (int s = 0; s < 2; ++s) {
    const int ct = (warp & 3) * 2 + s;
    FC acc, a2;
    ld8(R3 + i * LDB + ct * 16 + c8, ws + r8 * 16 + c8);
    __syncwarp();
    wmma::load_matrix_sync(acc, ws, 16, wmma::mem_row_major);
    __syncwarp();
    wmma::fill_fragment(a2, 0.f);
    mmk<false, false>(a2, B1 + rt * 16 * LDT, LDT, Ks + ct * 16, LDB, rt + 1);
    for (int j = 0; j < acc.num_elements; ++j) acc.x[j] += scale * a2.x[j];
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    st8(dq + trow(d, b, c, h, i, KD) + ct * 16 + c8, ws + r8 * 16 + c8);
    __syncwarp();
    ld8(R4 + i * LDB + ct * 16 + c8, ws + r8 * 16 + c8);
    __syncwarp();
    wmma::load_matrix_sync(dK[s], ws, 16, wmma::mem_row_major);
    __syncwarp();
    wmma::fill_fragment(a2, 0.f);
    mmk<true, false>(a2, B1 + rt * 16 * LDT + rt * 16, LDT, R1 + rt * 16 * LDB + ct * 16, LDB, 4 - rt);
    for (int j = 0; j < a2.num_elements; ++j) dK[s].x[j] += scale * a2.x[j];
  }
  __syncthreads();
  // S4: v → R1, dδ → R3, dw → R4
  cp_tile(R1, LDB, v + t0, rk, 64, tid, 512);
  cp_tile(R3, LDB, ddl + t0, rk, 64, tid, 512);
  cp_tile(R4, LDB, dw + t0, rk, 64, tid, 512);
  __pipeline_commit();
  __pipeline_wait_prior(0);
  __syncthreads();
  // S5: X = Tᵀ dδ → dv, dβ;  Y = Tᵀ dw → dk, dG, dβ
  {
    const float bi = Bt[i], ei = eG[i];
    for (int s = 0; s < 2; ++s) {
      const int ct = (warp & 3) * 2 + s;
      FC acc;
      wmma::fill_fragment(acc, 0.f);
      mmk<true, false>(acc, Ts + rt * 16 * LDT + rt * 16, LDT, R3 + rt * 16 * LDB + ct * 16, LDB, 4 - rt);
      wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
      __syncwarp();
      float f[8], vv[8], dot = 0.f;
      for (int j = 0; j < 8; ++j) {
        float x = ws[r8 * 16 + c8 + j];
        float2 t2 = __bfloat1622float2(*(const __nv_bfloat162*)(R1 + i * LDB + ct * 16 + c8 + (j & ~1)));
        vv[j] = (j & 1) ? t2.y : t2.x;
        dot += x * vv[j];
        f[j] = bi * x;
      }
      st8(dv + trow(d, b, c, h, i, VD) + ct * 16 + c8, f);
      rowadd(dB, i, dot, lane);
      __syncwarp();
      wmma::fill_fragment(acc, 0.f);
      mmk<true, false>(acc, Ts + rt * 16 * LDT + rt * 16, LDT, R4 + rt * 16 * LDB + ct * 16, LDB, 4 - rt);
      wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
      __syncwarp();
      dot = 0.f;
      for (int j = 0; j < 8; ++j) {
        float y = ws[r8 * 16 + c8 + j];
        float2 t2 = __bfloat1622float2(*(const __nv_bfloat162*)(Ks + i * LDB + ct * 16 + c8 + (j & ~1)));
        dot += y * ((j & 1) ? t2.y : t2.x);
        ws[r8 * 16 + c8 + j] = bi * ei * y;
      }
      rowadd(dG, i, bi * ei * dot, lane);
      rowadd(dB, i, ei * dot, lane);
      __syncwarp();
      wmma::load_matrix_sync(acc, ws, 16, wmma::mem_row_major);
      for (int j = 0; j < acc.num_elements; ++j) dK[s].x[j] += acc.x[j];
      __syncwarp();
    }
  }
  // S6: dT = dδ(βV)ᵀ + dw(βe^G K)ᵀ → B1 (bf16)
  {
    const int t = warp, r = t >> 2, cc = t & 3;
    FC a1, a2;
    wmma::fill_fragment(a1, 0.f);
    wmma::fill_fragment(a2, 0.f);
    mmk<false, true>(a1, R3 + r * 16 * LDB, LDB, R1 + cc * 16 * LDB, LDB, 8);
    mmk<false, true>(a2, R4 + r * 16 * LDB, LDB, Ks + cc * 16 * LDB, LDB, 8);
    wmma::store_matrix_sync(ws, a2, 16, wmma::mem_row_major);
    __syncwarp();
    for (int j = 0; j < 8; ++j) ws[r8 * 16 + c8 + j] *= eG[cc * 16 + c8 + j];
    __syncwarp();
    wmma::load_matrix_sync(a2, ws, 16, wmma::mem_row_major);
    for (int j = 0; j < a1.num_elements; ++j) a1.x[j] += a2.x[j];
    __syncwarp();
    wmma::store_matrix_sync(ws, a1, 16, wmma::mem_row_major);
    __syncwarp();
    float f[8];
    for (int j = 0; j < 8; ++j) f[j] = Bt[cc * 16 + c8 + j] * ws[r8 * 16 + c8 + j];
    st8(B1 + (r * 16 + r8) * LDT + cc * 16 + c8, f);
    __syncwarp();
  }
  __syncthreads();
  // S7: M2 = dT Tᵀ → B2 (bf16)
  {
    const int t = warp, r = t >> 2, cc = t & 3;
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    mmk<false, true>(acc, B1 + r * 16 * LDT, LDT, Ts + cc * 16 * LDT, LDT, cc + 1);
    wmma::store_matrix_sync(ws, acc, 16, wmma::mem_row_major);
    __syncwarp();
    st8(B2 + (r * 16 + r8) * LDT + cc * 16 + c8, ws + r8 * 16 + c8);
    __syncwarp();
  }
  __syncthreads();
  // S8: Tᵀ M2 (нижние тайлы) → F1,  KKᵀ (нижние) → F2
  for (int t = warp; t < 20; t += 16) {
    int r, cc;
    tri(t % 10, r, cc);
    FC acc;
    wmma::fill_fragment(acc, 0.f);
    if (t < 10) {
      mmk<true, false>(acc, Ts + r * 16 * LDT + r * 16, LDT, B2 + r * 16 * LDT + cc * 16, LDT, 4 - r);
      wmma::store_matrix_sync(F1 + r * 16 * LDF + cc * 16, acc, LDF, wmma::mem_row_major);
    } else {
      mmk<false, true>(acc, Ks + r * 16 * LDB, LDB, Ks + cc * 16 * LDB, LDB, 8);
      wmma::store_matrix_sync(F2 + r * 16 * LDF + cc * 16, acc, LDF, wmma::mem_row_major);
    }
  }
  __syncthreads();
  // S9: dA = −TᵀM2 (строго ниже диагонали), Ā = dA∘β_i e^{G_i−G_j}, Āsym → B2;
  //     W = Ā∘KK → F1, dA∘e^{G_i−G_j}∘KK → F2; затем свёртки по строкам/столбцам
  for (int e = tid; e < C * C; e += 512) {
    int i2 = e >> 6, j = e & 63;
    float W = 0.f, db = 0.f;
    if (i2 > j) {
      float m = __expf(G[i2] - G[j]);
      float dA = -F1[i2 * LDF + j], kk2 = F2[i2 * LDF + j];
      float ab = dA * Bt[i2] * m;
      W = ab * kk2;
      db = dA * m * kk2;
      bf16 hb = __float2bfloat16(ab);
      B2[i2 * LDT + j] = hb;
      B2[j * LDT + i2] = hb;
    } else if (i2 == j) {
      B2[i2 * LDT + j] = __float2bfloat16(0.f);
    }
    F1[i2 * LDF + j] = W;
    F2[i2 * LDF + j] = db;
  }
  __syncthreads();
  if (tid < 256) rowcol(F1, F2, dG, dB, tid);
  __syncthreads();
  // S10: dk += Āsym K → запись
  for (int s = 0; s < 2; ++s) {
    const int ct = (warp & 3) * 2 + s;
    mmk<false, false>(dK[s], B2 + rt * 16 * LDT, LDT, Ks + ct * 16, LDB, 4);
    wmma::store_matrix_sync(ws, dK[s], 16, wmma::mem_row_major);
    __syncwarp();
    st8(dk + trow(d, b, c, h, i, KD) + ct * 16 + c8, ws + r8 * 16 + c8);
    __syncwarp();
  }
  __syncthreads();
  if (tid < 64) dbeta[sidx(d, b, c, h, tid)] = dB[tid];
  if (tid == 0) {
    float acc = 0.f;
    for (int i2 = C - 1; i2 >= 0; --i2) {
      acc += dG[i2];
      dg[sidx(d, b, c, h, i2)] = acc;
    }
  }
}

constexpr int SM_BPRE = 64 * LDB * 2 * 3 + 64 * LDT * 2 + 8 * 256 * 4 + 64 * 4;
constexpr int SM_BREC = 64 * LDB * 2 * 2 + 128 * LDS * 2 + 64 * LDS * 2 + 4 * 256 * 4 + 64 * 4;
constexpr int SM_BST = 128 * LDB * 2 * 2 + 64 * LDB * 2 * 3 + 16 * 256 * 4 + 64 * 4 * 3 + 16 * 4;
constexpr int SM_BMAIN = 64 * LDB * 2 * 4 + 64 * LDT * 2 + 64 * LDF * 4 * 2 + 64 * LDT * 2 * 2 + 16 * 256 * 4 + 5 * 64 * 4;

}  // namespace drb

extern "C" {

// временное обратного прохода, в байтах: dδ, QgdO, dS, dw (bf16) | dG₀ (fp32)
int64_t drb_bwd_scratch_bytes(int B, int T, int H) {
  int64_t NC = T / C, N = (int64_t)B * NC * H, tok = (int64_t)B * T * H;
  return 2 * (tok * VD + N * KD * VD + (N + (int64_t)B * H) * KD * VD + tok * KD) + 4 * N * C;
}

// dout — bf16; dq, dk, dv — bf16; dg, dbeta — fp32
int drb_backward(const void* q, const void* k, const void* v, const float* g, const float* beta, const void* dout,
                 const void* saved, void* scratch, void* dq, void* dk, void* dv, float* dg, float* dbeta, int B,
                 int T, int H, int K, int V, float scale, cudaStream_t st) {
  if (T % C || K != KD || V != VD) return 1;
  (void)g;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(b_pre, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_BPRE);
    cudaFuncSetAttribute(b_rec, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_BREC);
    cudaFuncSetAttribute(b_rec, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(b_state, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_BST);
    cudaFuncSetAttribute(b_main, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_BMAIN);
    attr = true;
  }
  Dm d{B, T, H, T / C};
  int64_t N = (int64_t)B * d.NC * H, tok = (int64_t)B * T * H;
  const float* Gc = (const float*)saved;
  const bf16* Tm = (const bf16*)(Gc + N * C);
  const bf16* dl = Tm + N * C * C;
  const bf16* w = dl + tok * VD;
  const bf16* Sb = w + tok * KD;
  bf16* ddl = (bf16*)scratch;
  bf16* QgdO = ddl + tok * VD;
  bf16* dSb = QgdO + N * KD * VD;
  bf16* dwb = dSb + (N + (int64_t)B * H) * KD * VD;
  float* dGb = (float*)(dwb + tok * KD);
  const bf16 *Q = (const bf16*)q, *Kp = (const bf16*)k, *Vp = (const bf16*)v, *DO = (const bf16*)dout;
  b_pre<<<N, 256, SM_BPRE, st>>>(d, scale, Q, Kp, DO, Gc, ddl, QgdO);
  b_rec<<<dim3(VD / VT, B * H), 128, SM_BREC, st>>>(d, Kp, Gc, w, ddl, QgdO, dSb);
  b_state<<<N, 512, SM_BST, st>>>(d, scale, Q, Kp, DO, Gc, dl, ddl, Sb, dSb, (bf16*)dq, (bf16*)dk, dwb, dGb);
  b_main<<<N, 512, SM_BMAIN, st>>>(d, scale, Q, Kp, Vp, beta, DO, Gc, Tm, dl, ddl, dwb, dGb, (bf16*)dq,
                                   (bf16*)dk, (bf16*)dv, dg, dbeta);
  return (int)cudaGetLastError();
}

}  // extern "C"
