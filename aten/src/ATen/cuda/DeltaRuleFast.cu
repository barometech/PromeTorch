// Gated delta rule для PromeTorch, быстрая версия: формулы те же, что в DeltaRule.cu
// (там же вывод и эталонные ядра), но все произведения внутри чанков — пакетные GEMM cuBLAS
// на тензорных ядрах (TF32 с накоплением в fp32), между ними — короткие поэлементные ядра.
//
// Обозначения на чанк (C=64 позиции, S — состояние на входе, S' — на выходе):
//   KK = K Kᵀ,  A = strict_lower(β_i e^{G_i−G_j} KK),  T = (I+A)^{-1}
//   u = T diag(β) V,  w = T diag(βe^G) K,  δ = u − w S,  Kd = diag(e^{G_C−G}) K
//   O = scale(diag(e^G) Q S + P δ),  P = M∘(Q Kᵀ),  M_ij = e^{G_i−G_j} (j≤i)
//   S' = e^{G_C} S + Kdᵀ δ
// Обратный проход:
//   dδ = scale Pᵀ dO + Kd dS',   dS = scale (diag(e^G)Q)ᵀ dO + e^{G_C} dS' − wᵀ dδ   (рекурсия)
//   Rr = dO δᵀ, R = M∘Rr, Z = Rr∘P,  SdO = dO Sᵀ,  dSδ = δ dS'ᵀ,  dw = −dδ Sᵀ
//   dq = scale(diag(e^G) SdO + R K),  dk = scale Rᵀ Q + diag(e^{G_C−G}) dSδ + diag(βe^G) Y + Āsym K
//   X = Tᵀ dδ,  Y = Tᵀ dw,  dv = diag(β) X
//   dT = dδ (βV)ᵀ + dw (βe^G K)ᵀ,  dA = −strict_lower(Tᵀ dT Tᵀ),  Ā_ij = dA_ij β_i e^{G_i−G_j}
//   dG и dβ собираются построчно, dg = обратная кумсумма dG в чанке.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace drf {

constexpr int C = 64;

struct Dims {
  int B, T, H, K, V, NC;
  __host__ __device__ int64_t chunks() const { return (int64_t)B * NC * H; }
};

// Раскладка матрицы чанка: смещение (b,c,h) = b*sb + c*sc + h*sh, строки с шагом ld.
struct Lay {
  float* base;
  int64_t sb, sc, sh;
  int ld;
};
inline Lay tok(float* p, const Dims& d, int D) {  // [B,T,H,D], чанк = C строк
  return {p, (int64_t)d.T * d.H * D, (int64_t)C * d.H * D, D, d.H * D};
}
inline Lay chk(float* p, const Dims& d, int r, int c) {  // [B,NC,H,r,c]
  int64_t m = (int64_t)r * c;
  return {p, (int64_t)d.NC * d.H * m, (int64_t)d.H * m, m, c};
}

// ---- указатели для пакетных GEMM
// режим all: n = (b*NC + c)*H + h по всем чанкам; режим step: все чанки идут подряд по c,
// внутри — (b,h), т.е. n = c*(B*H) + b*H + h, чтобы шаг рекурсии брал непрерывный кусок.
__global__ void ptrs_kernel(Dims d, int step_major, Lay a, Lay b, Lay c, const float** pa,
                            const float** pb, float** pc, int a_shift, int b_shift, int c_shift) {
  int64_t n = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  int64_t N = d.chunks();
  if (n >= N) return;
  int bb, cc, hh;
  if (step_major) {
    cc = n / (d.B * d.H);
    int r = n % (d.B * d.H);
    bb = r / d.H;
    hh = r % d.H;
  } else {
    hh = n % d.H;
    int64_t r = n / d.H;
    cc = r % d.NC;
    bb = r / d.NC;
  }
  // сдвиг слота — для буферов состояний с NC+1 слотом (S_{c+1}, dS_{c+1})
  pa[n] = a.base + bb * a.sb + (cc + a_shift) * a.sc + hh * a.sh;
  pb[n] = b.base + bb * b.sb + (cc + b_shift) * b.sc + hh * b.sh;
  pc[n] = c.base + bb * c.sb + (cc + c_shift) * c.sc + hh * c.sh;
}

struct Ctx {
  cublasHandle_t h = nullptr;
  cudaStream_t st = nullptr;
  const float** pa = nullptr;
  const float** pb = nullptr;
  float** pc = nullptr;
  Dims d;
};

// Строчная (row-major) семантика: C[M×N] = alpha·op(A)·op(B) + beta·C. Через транспонированную
// постановку для столбцового cuBLAS: Cᵀ = op(B)ᵀ op(A)ᵀ.
static int gemm(Ctx& x, bool ta, bool tb, int M, int N, int K, float alpha, Lay A, Lay B, float beta, Lay Cm,
                int step_major = 0, int c_shift = 0, int64_t first = 0, int64_t count = -1, int a_shift = 0,
                int b_shift = 0) {
  int64_t total = x.d.chunks();
  ptrs_kernel<<<(total + 255) / 256, 256, 0, x.st>>>(x.d, step_major, A, B, Cm, x.pa, x.pb, x.pc, a_shift, b_shift,
                                                      c_shift);
  if (count < 0) count = total;
  cublasStatus_t s = cublasGemmBatchedEx(
      x.h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, N, M, K, &alpha,
      (const void**)(x.pb + first), CUDA_R_32F, B.ld, (const void**)(x.pa + first), CUDA_R_32F, A.ld, &beta,
      (void**)(x.pc + first), CUDA_R_32F, Cm.ld, (int)count, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT);
  return s == CUBLAS_STATUS_SUCCESS ? 0 : 100 + (int)s;
}

__device__ __forceinline__ void unpack(const Dims& d, int64_t n, int& b, int& c, int& h) {
  h = n % d.H;
  int64_t r = n / d.H;
  c = r % d.NC;
  b = r / d.NC;
}
__device__ __forceinline__ int64_t tokrow(const Dims& d, int b, int c, int h, int i, int D) {
  return (((int64_t)b * d.T + c * C + i) * d.H + h) * D;
}
__device__ __forceinline__ int64_t sc_(const Dims& d, int b, int c, int h, int i) {
  return ((int64_t)b * d.T + c * C + i) * d.H + h;
}

// ---- прямой проход: поэлементная подготовка на чанк. Gc=[chunks,C]; Kd, Qg — токенная раскладка.
__global__ void fw_prep_kernel(Dims d, const float* __restrict__ q, const float* __restrict__ k,
                               const float* __restrict__ g, float* __restrict__ Gc, float* __restrict__ Kd,
                               float* __restrict__ Qg) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  __shared__ float G[C];
  if (threadIdx.x == 0) {
    float a = 0.f;
    for (int i = 0; i < C; ++i) {
      a += g[sc_(d, b, c, h, i)];
      G[i] = a;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < C; i += blockDim.x) Gc[n * C + i] = G[i];
  const float GC = G[C - 1];
  for (int e = threadIdx.x; e < C * d.K; e += blockDim.x) {
    int i = e / d.K, x = e % d.K;
    int64_t o = tokrow(d, b, c, h, i, d.K) + x;
    Kd[o] = __expf(GC - G[i]) * k[o];
    Qg[o] = __expf(G[i]) * q[o];
  }
}

// A, T=(I+A)^{-1} (прямая подстановка в shared), Tb=T diag(β), Tbg=T diag(βe^G)
__global__ void fw_T_kernel(Dims d, const float* __restrict__ KK, const float* __restrict__ Gc,
                            const float* __restrict__ beta, float* __restrict__ Tm, float* __restrict__ Tb,
                            float* __restrict__ Tbg) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  __shared__ float Ts[C * C];
  __shared__ float G[C], Bt[C], row[C];
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < C; i += nt) {
    G[i] = Gc[n * C + i];
    Bt[i] = beta[sc_(d, b, c, h, i)];
  }
  __syncthreads();
  const float* KKc = KK + n * C * C;
  for (int e = tid; e < C * C; e += nt) {
    int i = e / C, j = e % C;
    Ts[e] = (i > j) ? Bt[i] * __expf(G[i] - G[j]) * KKc[e] : 0.f;
  }
  __syncthreads();
  for (int i = 1; i < C; ++i) {  // строка 0 = e_0
    for (int j = tid; j < C; j += nt) row[j] = Ts[i * C + j];
    __syncthreads();
    for (int j = tid; j < i; j += nt) {
      float s = 0.f;
      for (int m = j; m < i; ++m) s += row[m] * (m == j ? 1.f : Ts[m * C + j]);
      Ts[i * C + j] = -s;
    }
    __syncthreads();
  }
  float* Tc = Tm + n * C * C;
  float* Tbc = Tb + n * C * C;
  float* Tgc = Tbg + n * C * C;
  for (int e = tid; e < C * C; e += nt) {
    int i = e / C, j = e % C;
    float t = (j < i) ? Ts[e] : (i == j ? 1.f : 0.f);
    Tc[e] = t;
    Tbc[e] = t * Bt[j];
    Tgc[e] = t * Bt[j] * __expf(G[j]);
  }
}

// S_{c+1} = e^{G_C} S_c для всех (b,h) одного шага c
__global__ void scaleS_kernel(Dims d, int c, float* __restrict__ Sb, const float* __restrict__ Gc, int dir) {
  // dir=+1: Sb[c+1] = e^{G_C(c)} Sb[c];  dir=-1 (обратный): dSb[c-1] = e^{G_C(c)} dSb[c] (без доп. слагаемых)
  int bh = blockIdx.y;
  int b = bh / d.H, h = bh % d.H;
  int64_t KV = (int64_t)d.K * d.V;
  // буфер состояний имеет NC+1 слот на (b): индексы слотов считаются с шагом NC+1, Gc — с шагом NC
  int64_t ng = ((int64_t)b * d.NC + c) * d.H + h;
  int64_t n = ((int64_t)b * (d.NC + 1) + c) * d.H + h;
  int64_t n2 = ((int64_t)b * (d.NC + 1) + c + dir) * d.H + h;
  float e = __expf(Gc[ng * C + C - 1]);
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < KV; i += (int64_t)gridDim.x * blockDim.x)
    Sb[n2 * KV + i] = e * Sb[n * KV + i];
}

// маска P = M∘QK и масштаб строк выхода: O_i = scale e^{G_i} (QS)_i  (Pδ добавится GEMM'ом)
__global__ void fw_mask_kernel(Dims d, float scale, const float* __restrict__ Gc, float* __restrict__ P,
                               float* __restrict__ o) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const float* G = Gc + n * C;
  float* Pc = P + n * C * C;
  for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
    int i = e / C, j = e % C;
    Pc[e] = (j <= i) ? __expf(G[i] - G[j]) * Pc[e] : 0.f;
  }
  for (int e = threadIdx.x; e < C * d.V; e += blockDim.x) {
    int i = e / d.V, y = e % d.V;
    o[tokrow(d, b, c, h, i, d.V) + y] *= scale * __expf(G[i]);
  }
}

}  // namespace drf

using namespace drf;

static cublasHandle_t g_handle = nullptr;

extern "C" {

// сохраняется между прямым и обратным проходом
int64_t drf_saved_floats(int B, int T, int H, int K, int V) {
  int64_t NC = T / C, N = (int64_t)B * NC * H, tokK = (int64_t)B * T * H * K, tokV = (int64_t)B * T * H * V;
  return N * C          // Gc
       + 3 * N * C * C  // KK, T, P
       + tokK           // w
       + tokV           // δ
       + (N + (int64_t)B * H) * K * V;  // S_c (c = 0..NC, последний — финальное)
}
// временное (прямой и обратный)
int64_t drf_scratch_floats(int B, int T, int H, int K, int V) {
  int64_t NC = T / C, N = (int64_t)B * NC * H, tokK = (int64_t)B * T * H * K, tokV = (int64_t)B * T * H * V;
  int64_t ptrs = ((3 * N * 2 + 63) / 64) * 64;  // 3 массива указателей по N (×2 float на 64-бит указатель)
  return ptrs + 4 * N * C * C + 7 * tokK + 3 * tokV + N * (int64_t)K * V + N * C + (N + (int64_t)B * H) * K * V + 256;
}

static int setup(Ctx& x, Dims d, float* scratch, cudaStream_t st) {
  if (!g_handle) {
    if (cublasCreate(&g_handle) != CUBLAS_STATUS_SUCCESS) return 90;
  }
  x.h = g_handle;
  x.st = st;
  cublasSetStream(x.h, st);
  cublasSetMathMode(x.h, CUBLAS_TF32_TENSOR_OP_MATH);
  x.d = d;
  int64_t N = d.chunks();
  x.pa = (const float**)scratch;
  x.pb = (const float**)(scratch + 2 * N);
  x.pc = (float**)(scratch + 4 * N);
  return 0;
}

#define CK(e)              \
  do {                     \
    int _r = (e);          \
    if (_r) return _r;     \
  } while (0)

int drf_forward(const float* q, const float* k, const float* v, const float* g, const float* beta, float* o,
                float* saved, float* scratch, float* Sfinal, int B, int T, int H, int K, int V, float scale,
                cudaStream_t st) {
  if (T % C != 0) return 1;
  Dims d{B, T, H, K, V, T / C};
  Ctx x;
  CK(setup(x, d, scratch, st));
  int64_t N = d.chunks(), tokK = (int64_t)B * T * H * K, tokV = (int64_t)B * T * H * V, KV = (int64_t)K * V;
  // сохраняемое
  float* Gc = saved;
  float* KK = Gc + N * C;
  float* Tm = KK + N * C * C;
  float* P = Tm + N * C * C;
  float* w = P + N * C * C;
  float* dl = w + tokK;
  float* Sb = dl + tokV;  // [B,NC+1,H,K,V]: S_0..S_NC
  // временное
  float* s0 = scratch + ((6 * N + 63) / 64) * 64;  // выравнивание: cuBLAS на тензорных ядрах требует 16 байт
  float* Tb = s0;
  float* Tbg = Tb + N * C * C;
  float* Kd = Tbg + N * C * C;
  float* Qg = Kd + tokK;
  float* Q = (float*)q;
  float* Kp = (float*)k;
  float* Vp = (float*)v;
  // раскладки
  Dims d1 = d;
  d1.NC = d.NC + 1;  // буфер состояний на NC+1 слот
  Lay Lq = tok(Q, d, K), Lk = tok(Kp, d, K), Lv = tok(Vp, d, V), Lo = tok(o, d, V);
  Lay Lw = tok(w, d, K), Ldl = tok(dl, d, V), Lkd = tok(Kd, d, K), Lqg = tok(Qg, d, K);
  Lay LKK = chk(KK, d, C, C), LTb = chk(Tb, d, C, C), LTbg = chk(Tbg, d, C, C), LP = chk(P, d, C, C);
  Lay LS = chk(Sb, d1, K, V);
  (void)Lqg;
  fw_prep_kernel<<<N, 256, 0, st>>>(d, q, k, g, Gc, Kd, Qg);
  CK(gemm(x, false, true, C, C, K, 1.f, Lk, Lk, 0.f, LKK));            // KK = K Kᵀ
  fw_T_kernel<<<N, 256, 0, st>>>(d, KK, Gc, beta, Tm, Tb, Tbg);
  CK(gemm(x, false, false, C, V, C, 1.f, LTb, Lv, 0.f, Ldl));          // δ := u = Tb V
  CK(gemm(x, false, false, C, K, C, 1.f, LTbg, Lk, 0.f, Lw));          // w = Tbg K
  // рекурсия по чанкам: S_0 = 0
  cudaMemsetAsync(Sb, 0, sizeof(float) * (N + (int64_t)B * H) * KV, st);
  int64_t BH = (int64_t)B * H;
  for (int c = 0; c < d.NC; ++c) {
    // δ_c = u_c − w_c S_c
    CK(gemm(x, false, false, C, V, K, -1.f, Lw, LS, 1.f, Ldl, 1, 0, c * BH, BH));
    // S_{c+1} = e^{G_C} S_c + Kd_cᵀ δ_c
    scaleS_kernel<<<dim3(16, BH), 256, 0, st>>>(d, c, Sb, Gc, +1);
    CK(gemm(x, true, false, K, V, C, 1.f, Lkd, Ldl, 1.f, LS, 1, 1, c * BH, BH));
  }
  // выход: O = scale(diag(e^G) Q S + P δ)
  CK(gemm(x, false, false, C, V, K, 1.f, Lq, LS, 0.f, Lo));           // O = Q S
  CK(gemm(x, false, true, C, C, K, 1.f, Lq, Lk, 0.f, LP));            // P = Q Kᵀ (маска ниже)
  fw_mask_kernel<<<N, 256, 0, st>>>(d, scale, Gc, P, o);
  CK(gemm(x, false, false, C, V, C, scale, LP, Ldl, 1.f, Lo));        // O += scale P δ
  if (Sfinal) {
    for (int b = 0; b < B; ++b)
      cudaMemcpyAsync(Sfinal + (int64_t)b * H * KV, Sb + (((int64_t)b * (d.NC + 1) + d.NC) * H) * KV,
                      sizeof(float) * H * KV, cudaMemcpyDeviceToDevice, st);
  }
  return (int)cudaGetLastError();
}

}  // extern "C"


// ===================================================================== обратный проход
namespace drf {

// Vb = β∘V, Kbg = βe^G∘K (токенная раскладка)
__global__ void bw_scale_kernel(Dims d, const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ beta, const float* __restrict__ Gc,
                                float* __restrict__ Vb, float* __restrict__ Kbg) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const float* G = Gc + n * C;
  for (int e = threadIdx.x; e < C * d.V; e += blockDim.x) {
    int i = e / d.V, y = e % d.V;
    int64_t o = tokrow(d, b, c, h, i, d.V) + y;
    Vb[o] = beta[sc_(d, b, c, h, i)] * v[o];
  }
  for (int e = threadIdx.x; e < C * d.K; e += blockDim.x) {
    int i = e / d.K, x = e % d.K;
    int64_t o = tokrow(d, b, c, h, i, d.K) + x;
    Kbg[o] = beta[sc_(d, b, c, h, i)] * __expf(G[i]) * k[o];
  }
}

// dSb[c] = QgdO_c + e^{G_C(c)} dSb[c+1]  (−w_cᵀ dδ_c добавит GEMM) — все (b,h) одного шага c
__global__ void bw_dS_kernel(Dims d, int c, const float* __restrict__ QgdO, const float* __restrict__ Gc,
                             float* __restrict__ dSb) {
  int bh = blockIdx.y;
  int b = bh / d.H, h = bh % d.H;
  int64_t KV = (int64_t)d.K * d.V;
  int64_t ng = ((int64_t)b * d.NC + c) * d.H + h;
  int64_t n = ((int64_t)b * (d.NC + 1) + c) * d.H + h;
  int64_t n1 = ((int64_t)b * (d.NC + 1) + c + 1) * d.H + h;
  float e = __expf(Gc[ng * C + C - 1]);
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < KV; i += (int64_t)gridDim.x * blockDim.x)
    dSb[n * KV + i] = QgdO[ng * KV + i] + e * dSb[n1 * KV + i];
}

// R = M∘Rr (на месте), dG_i = scale(Σ_j Z_ij − Σ_m Z_mi), Z = Rr∘P
__global__ void bw_R_kernel(Dims d, float scale, const float* __restrict__ Gc, const float* __restrict__ P,
                            float* __restrict__ R, float* __restrict__ dG) {
  int64_t n = blockIdx.x;
  __shared__ float Zs[C * C];
  __shared__ float G[C];
  const float* Pc = P + n * C * C;
  float* Rc = R + n * C * C;
  for (int i = threadIdx.x; i < C; i += blockDim.x) G[i] = Gc[n * C + i];
  __syncthreads();
  for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
    int i = e / C, j = e % C;
    float rr = Rc[e];
    Zs[e] = rr * Pc[e];  // P уже нулевая выше диагонали
    Rc[e] = (j <= i) ? __expf(G[i] - G[j]) * rr : 0.f;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float s = 0.f;
    for (int j = 0; j < C; ++j) s += Zs[i * C + j] - Zs[j * C + i];
    dG[n * C + i] = scale * s;
  }
}

// dq += scale e^G SdO; dG_i += q_i·(scale e^{G_i} SdO_i)
__global__ void bw_q_kernel(Dims d, float scale, const float* __restrict__ q, const float* __restrict__ Gc,
                            const float* __restrict__ SdO, float* __restrict__ dq, float* __restrict__ dG) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  const float* G = Gc + n * C;
  // по строке на варп
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
  for (int i = warp; i < C; i += nw) {
    float eg = scale * __expf(G[i]);
    float acc = 0.f;
    int64_t base = tokrow(d, b, c, h, i, d.K);
    for (int x = lane; x < d.K; x += 32) {
      float t = eg * SdO[base + x];
      dq[base + x] += t;
      acc += q[base + x] * t;
    }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) dG[n * C + i] += acc;
  }
}

// dA: строгая нижняя маска; Āsym = Ā + Āᵀ, Ā_ij = dA_ij β_i e^{G_i−G_j}; вклад A в dβ и dG
__global__ void bw_A_kernel(Dims d, const float* __restrict__ beta, const float* __restrict__ Gc,
                            const float* __restrict__ KK, const float* __restrict__ dA, float* __restrict__ Asym,
                            float* __restrict__ dbeta, float* __restrict__ dG) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  __shared__ float Ab[C * C];   // Ā
  __shared__ float W[C * C];    // dA_ij A_ij
  __shared__ float G[C], Bt[C];
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    G[i] = Gc[n * C + i];
    Bt[i] = beta[sc_(d, b, c, h, i)];
  }
  __syncthreads();
  const float* dAc = dA + n * C * C;
  const float* KKc = KK + n * C * C;
  for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
    int i = e / C, j = e % C;
    float ab = 0.f, wv = 0.f;
    if (i > j) {
      float ex = __expf(G[i] - G[j]);
      ab = dAc[e] * Bt[i] * ex;
      wv = ab * KKc[e];  // dA_ij A_ij
    }
    Ab[e] = ab;
    W[e] = wv;
  }
  __syncthreads();
  float* As = Asym + n * C * C;
  for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
    int i = e / C, j = e % C;
    As[e] = Ab[e] + Ab[j * C + i];
  }
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float db = 0.f, dg = 0.f;
    for (int j = 0; j < i; ++j) {
      db += dAc[i * C + j] * __expf(G[i] - G[j]) * KKc[i * C + j];
      dg += W[i * C + j];
    }
    for (int m = i + 1; m < C; ++m) dg -= W[m * C + i];
    dbeta[sc_(d, b, c, h, i)] = db;
    dG[n * C + i] += dg;
  }
}

// финальная сборка: dk, dv, dβ, dG от состояния и от w; dg = обратная кумсумма
__global__ void bw_final_kernel(Dims d, const float* __restrict__ k, const float* __restrict__ v,
                                const float* __restrict__ beta, const float* __restrict__ Gc,
                                const float* __restrict__ Sb, const float* __restrict__ dSb,
                                const float* __restrict__ dSd, const float* __restrict__ X,
                                const float* __restrict__ Y, float* __restrict__ dk, float* __restrict__ dv,
                                float* __restrict__ dbeta, float* __restrict__ dG, float* __restrict__ dg) {
  int64_t n = blockIdx.x;
  int b, c, h;
  unpack(d, n, b, c, h);
  __shared__ float G[C], Bt[C], dGs[C], red[32];
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    G[i] = Gc[n * C + i];
    Bt[i] = beta[sc_(d, b, c, h, i)];
    dGs[i] = dG[n * C + i];
  }
  __syncthreads();
  const float GC = G[C - 1];
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nw = blockDim.x / 32;
  float csum = 0.f;  // Σ c_i (собирает поток 0 каждого варпа)
  for (int i = warp; i < C; i += nw) {
    float ed = __expf(GC - G[i]), eg = __expf(G[i]);
    int64_t bk = tokrow(d, b, c, h, i, d.K), bv = tokrow(d, b, c, h, i, d.V);
    float ci = 0.f, ky = 0.f;
    for (int x = lane; x < d.K; x += 32) {
      float kk = k[bk + x];
      ci += kk * dSd[bk + x];
      ky += kk * Y[bk + x];
      dk[bk + x] += ed * dSd[bk + x] + Bt[i] * eg * Y[bk + x];
    }
    float xv = 0.f;
    for (int y = lane; y < d.V; y += 32) {
      float xx = X[bv + y];
      xv += xx * v[bv + y];
      dv[bv + y] = Bt[i] * xx;
    }
    for (int o = 16; o; o >>= 1) {
      ci += __shfl_xor_sync(0xffffffffu, ci, o);
      ky += __shfl_xor_sync(0xffffffffu, ky, o);
      xv += __shfl_xor_sync(0xffffffffu, xv, o);
    }
    if (lane == 0) {
      ci *= ed;
      dGs[i] += -ci + Bt[i] * eg * ky;
      dbeta[sc_(d, b, c, h, i)] += xv + eg * ky;
      csum += ci;
    }
  }
  // ⟨S_c, dS'⟩
  int64_t KV = (int64_t)d.K * d.V;
  const float* S = Sb + (((int64_t)b * (d.NC + 1) + c) * d.H + h) * KV;
  const float* dS = dSb + (((int64_t)b * (d.NC + 1) + c + 1) * d.H + h) * KV;
  float sd = 0.f;
  for (int64_t e = threadIdx.x; e < KV; e += blockDim.x) sd += S[e] * dS[e];
  for (int o = 16; o; o >>= 1) sd += __shfl_xor_sync(0xffffffffu, sd, o);
  if (lane == 0) red[warp] = sd + csum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot_sd = 0.f;
    // red[w] = sd_w + csum_w: разделять не нужно — оба слагаемых идут в dG_C, но sd умножается на e^{G_C}
    (void)tot_sd;
  }
  __syncthreads();
  // отдельно: e^{G_C}·Σsd и Σc — пересчитаем чисто, без смешивания
  __shared__ float red_sd[32], red_c[32];
  if (lane == 0) {
    red_sd[warp] = sd;
    red_c[warp] = csum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float a = 0.f, cc2 = 0.f;
    for (int w2 = 0; w2 < nw; ++w2) {
      a += red_sd[w2];
      cc2 += red_c[w2];
    }
    dGs[C - 1] += __expf(GC) * a + cc2;
    float acc = 0.f;
    for (int i = C - 1; i >= 0; --i) {
      acc += dGs[i];
      dg[sc_(d, b, c, h, i)] = acc;
    }
  }
}

}  // namespace drf

extern "C" {

int drf_backward(const float* q, const float* k, const float* v, const float* g, const float* beta,
                 const float* dout, float* saved, float* scratch, float* dq, float* dk, float* dv, float* dg,
                 float* dbeta, int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
  if (T % C != 0) return 1;
  Dims d{B, T, H, K, V, T / C};
  Ctx x;
  CK(setup(x, d, scratch, st));
  int64_t N = d.chunks(), tokK = (int64_t)B * T * H * K, tokV = (int64_t)B * T * H * V, KV = (int64_t)K * V;
  int64_t BH = (int64_t)B * H;
  float* Gc = saved;
  float* KK = Gc + N * C;
  float* Tm = KK + N * C * C;
  float* P = Tm + N * C * C;
  float* w = P + N * C * C;
  float* dl = w + tokK;
  float* Sb = dl + tokV;
  float* s0 = scratch + ((6 * N + 63) / 64) * 64;
  float* R = s0;
  float* dT = R + N * C * C;
  float* M2 = dT + N * C * C;
  float* dA = M2 + N * C * C;
  float* Kd = dA + N * C * C;
  float* Qg = Kd + tokK;
  float* Kbg = Qg + tokK;
  float* dw = Kbg + tokK;
  float* SdO = dw + tokK;
  float* dSd = SdO + tokK;
  float* Y = dSd + tokK;
  float* Vb = Y + tokK;
  float* ddl = Vb + tokV;
  float* X = ddl + tokV;
  float* QgdO = X + tokV;
  float* dSb = QgdO + N * KV;
  float* dG = dSb + (N + BH) * KV;
  Dims d1 = d;
  d1.NC = d.NC + 1;
  float* Q = (float*)q;
  float* Kp = (float*)k;
  float* DO = (float*)dout;
  Lay Lq = tok(Q, d, K), Lk = tok(Kp, d, K), Ldo = tok(DO, d, V), Ldl = tok(dl, d, V), Lw = tok(w, d, K);
  Lay Lkd = tok(Kd, d, K), Lqg = tok(Qg, d, K), Lkbg = tok(Kbg, d, K), Lvb = tok(Vb, d, V);
  Lay Lddl = tok(ddl, d, V), Ldw = tok(dw, d, K), Lsdo = tok(SdO, d, K), Ldsd = tok(dSd, d, K);
  Lay Lx = tok(X, d, V), Ly = tok(Y, d, K), Ldq = tok(dq, d, K), Ldk = tok(dk, d, K);
  Lay LP = chk(P, d, C, C), LT = chk(Tm, d, C, C), LR = chk(R, d, C, C), LdT = chk(dT, d, C, C);
  Lay LM2 = chk(M2, d, C, C), LdA = chk(dA, d, C, C), LQgdO = chk(QgdO, d, K, V);
  Lay LS = chk(Sb, d1, K, V), LdS = chk(dSb, d1, K, V);
  fw_prep_kernel<<<N, 256, 0, st>>>(d, q, k, g, Gc, Kd, Qg);
  bw_scale_kernel<<<N, 256, 0, st>>>(d, k, v, beta, Gc, Vb, Kbg);
  CK(gemm(x, true, false, C, V, C, scale, LP, Ldo, 0.f, Lddl));        // dδ = scale Pᵀ dO
  CK(gemm(x, true, false, K, V, C, scale, Lqg, Ldo, 0.f, LQgdO));      // scale Qgᵀ dO
  cudaMemsetAsync(dSb, 0, sizeof(float) * (N + BH) * KV, st);
  for (int c = d.NC - 1; c >= 0; --c) {
    // dδ_c += Kd_c dS'_c,  dS'_c = dSb[c+1]
    CK(gemm(x, false, false, C, V, K, 1.f, Lkd, LdS, 1.f, Lddl, 1, 0, c * BH, BH, 0, 1));
    // dSb[c] = scale Qgᵀ dO + e^{G_C} dSb[c+1] − w_cᵀ dδ_c
    bw_dS_kernel<<<dim3(16, BH), 256, 0, st>>>(d, c, QgdO, Gc, dSb);
    CK(gemm(x, true, false, K, V, C, -1.f, Lw, Lddl, 1.f, LdS, 1, 0, c * BH, BH));
  }
  CK(gemm(x, false, true, C, C, V, 1.f, Ldo, Ldl, 0.f, LR));          // Rr = dO δᵀ
  CK(gemm(x, false, true, C, K, V, 1.f, Ldo, LS, 0.f, Lsdo));         // SdO = dO S_cᵀ
  CK(gemm(x, false, true, C, K, V, 1.f, Ldl, LdS, 0.f, Ldsd, 0, 0, 0, -1, 0, 1));  // dSδ = δ dS'ᵀ
  CK(gemm(x, false, true, C, K, V, -1.f, Lddl, LS, 0.f, Ldw));        // dw = −dδ S_cᵀ
  bw_R_kernel<<<N, 256, 0, st>>>(d, scale, Gc, P, R, dG);
  CK(gemm(x, false, false, C, K, C, scale, LR, Lk, 0.f, Ldq));        // dq = scale R K
  bw_q_kernel<<<N, 256, 0, st>>>(d, scale, q, Gc, SdO, dq, dG);
  CK(gemm(x, true, false, C, K, C, scale, LR, Lq, 0.f, Ldk));         // dk = scale Rᵀ Q
  CK(gemm(x, true, false, C, V, C, 1.f, LT, Lddl, 0.f, Lx));          // X = Tᵀ dδ
  CK(gemm(x, true, false, C, K, C, 1.f, LT, Ldw, 0.f, Ly));           // Y = Tᵀ dw
  CK(gemm(x, false, true, C, C, V, 1.f, Lddl, Lvb, 0.f, LdT));        // dT = dδ Vbᵀ
  CK(gemm(x, false, true, C, C, K, 1.f, Ldw, Lkbg, 1.f, LdT));        //    + dw Kbgᵀ
  CK(gemm(x, false, true, C, C, C, 1.f, LdT, LT, 0.f, LM2));          // M2 = dT Tᵀ
  CK(gemm(x, true, false, C, C, C, -1.f, LT, LM2, 0.f, LdA));         // dA = −Tᵀ M2
  bw_A_kernel<<<N, 256, 0, st>>>(d, beta, Gc, KK, dA, M2, dbeta, dG);  // M2 := Āsym
  CK(gemm(x, false, false, C, K, C, 1.f, LM2, Lk, 1.f, Ldk));         // dk += Āsym K
  bw_final_kernel<<<N, 256, 0, st>>>(d, k, v, beta, Gc, Sb, dSb, dSd, X, Y, dk, dv, dbeta, dG, dg);
  return (int)cudaGetLastError();
}

}  // extern "C"
