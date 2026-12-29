// Gated delta rule (Yang, Kautz, Hatamizadeh, arXiv:2412.06464) для PromeTorch: чанковый
// прямой и обратный проход на CUDA.
//
// Рекурсия на голову (состояние S: K×V):
//   S_t = e^{g_t} S_{t-1} + k_t δ_tᵀ,   δ_t = β_t (v_t − e^{g_t} S_{t-1}ᵀ k_t),   o_t = scale · S_tᵀ q_t
// В чанке из C позиций (G_i = Σ_{s≤i} g_s внутри чанка, S — состояние на входе в чанк):
//   A_ij = β_i e^{G_i−G_j} (k_i·k_j)  (i>j),  T = (I + A)^{-1}
//   u = T (β∘V),  w = T (β e^{G} ∘ K),  δ = u − w S
//   O = scale ( (e^{G}∘Q) S + P δ ),  P_ij = e^{G_i−G_j} (q_i·k_j)  (j≤i)
//   S' = e^{G_C} S + Σ_j e^{G_C−G_j} k_j δ_jᵀ
// Обратный проход выведен из этих же формул вручную (см. комментарии у ядер).
//
// Раскладка: q,k [B,T,H,K]; v,o [B,T,H,V]; g,beta [B,T,H] — как в PyTorch/fla (head_first=False).
// Версия 1: всё в fp32, простые ядра «один поток — один выход». Цель — точность; скорость дальше.

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace dr {

constexpr int C = 64;  // длина чанка

struct Dims {
  int B, T, H, K, V, NC;
};

__device__ __forceinline__ int64_t qk_idx(const Dims& d, int b, int t, int h, int x) {
  return (((int64_t)b * d.T + t) * d.H + h) * d.K + x;
}
__device__ __forceinline__ int64_t v_idx(const Dims& d, int b, int t, int h, int x) {
  return (((int64_t)b * d.T + t) * d.H + h) * d.V + x;
}
__device__ __forceinline__ int64_t s_idx(const Dims& d, int b, int t, int h) {
  return ((int64_t)b * d.T + t) * d.H + h;
}
// буферы на чанк: [B,H,NC,...]
__device__ __forceinline__ int64_t ch_base(const Dims& d, int b, int h, int c) {
  return ((int64_t)b * d.H + h) * d.NC + c;
}

// ---------------------------------------------------------------- прямой проход
// F1: накопленный распад G, матрица T=(I+A)^{-1} (храним — нужна в обратном проходе), u, w.
__global__ void prep_kernel(Dims d, const float* __restrict__ k, const float* __restrict__ v,
                            const float* __restrict__ g, const float* __restrict__ beta,
                            float* __restrict__ Gc, float* __restrict__ Tm,
                            float* __restrict__ u, float* __restrict__ w) {
  const int c = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H;
  const int t0 = c * C;
  extern __shared__ float sm[];
  float* Ks = sm;                 // C*K
  float* Ts = Ks + C * d.K;       // C*C  (A, потом T)
  float* Gs = Ts + C * C;         // C
  float* Bs = Gs + C;             // C
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < C * d.K; i += nt) {
    int r = i / d.K, x = i % d.K;
    Ks[i] = k[qk_idx(d, b, t0 + r, h, x)];
  }
  if (tid == 0) {
    float acc = 0.f;
    for (int r = 0; r < C; ++r) {
      acc += g[s_idx(d, b, t0 + r, h)];
      Gs[r] = acc;
      Bs[r] = beta[s_idx(d, b, t0 + r, h)];
    }
  }
  __syncthreads();
  for (int i = tid; i < C; i += nt) Gc[ch_base(d, b, h, c) * C + i] = Gs[i];
  // A_ij, i>j
  for (int e = tid; e < C * C; e += nt) {
    int i = e / C, j = e % C;
    float a = 0.f;
    if (i > j) {
      float dot = 0.f;
      for (int x = 0; x < d.K; ++x) dot += Ks[i * d.K + x] * Ks[j * d.K + x];
      a = Bs[i] * __expf(Gs[i] - Gs[j]) * dot;
    }
    Ts[e] = a;
  }
  __syncthreads();
  // T = (I+A)^{-1}: строка i: T_ij = −Σ_{m=j}^{i−1} A_im T_mj (j<i), T_ii = 1.
  // A_i· читаем до перезаписи строки i; строки < i уже содержат T.
  __shared__ float rowA[C];
  for (int i = 0; i < C; ++i) {
    for (int j = tid; j < C; j += nt) rowA[j] = Ts[i * C + j];
    __syncthreads();
    for (int j = tid; j < C; j += nt) {
      float val;
      if (j < i) {
        float s = 0.f;
        for (int m = j; m < i; ++m) s += rowA[m] * Ts[m * C + j];
        val = -s;
      } else {
        val = (j == i) ? 1.f : 0.f;
      }
      Ts[i * C + j] = val;
    }
    __syncthreads();
  }
  const int64_t tb = ch_base(d, b, h, c) * C * C;
  for (int e = tid; e < C * C; e += nt) Tm[tb + e] = Ts[e];
  // u = T (β V)
  for (int e = tid; e < C * d.V; e += nt) {
    int i = e / d.V, x = e % d.V;
    float s = 0.f;
    for (int j = 0; j <= i; ++j) s += Ts[i * C + j] * Bs[j] * v[v_idx(d, b, t0 + j, h, x)];
    u[v_idx(d, b, t0 + i, h, x)] = s;
  }
  // w = T (β e^G K)
  for (int e = tid; e < C * d.K; e += nt) {
    int i = e / d.K, x = e % d.K;
    float s = 0.f;
    for (int j = 0; j <= i; ++j) s += Ts[i * C + j] * Bs[j] * __expf(Gs[j]) * Ks[j * d.K + x];
    w[qk_idx(d, b, t0 + i, h, x)] = s;
  }
}

// F2: последовательно по чанкам — состояние на входе каждого чанка и δ = u − w S.
// Столбцы V независимы: блок ведёт полосу из VT столбцов. S [K×VT] в shared.
constexpr int VT = 32;
__global__ void state_kernel(Dims d, const float* __restrict__ k, const float* __restrict__ w,
                             const float* __restrict__ u, const float* __restrict__ Gc,
                             float* __restrict__ Sbuf, float* __restrict__ dl,
                             float* __restrict__ Sfinal) {
  const int vt = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H;
  const int v0 = vt * VT;
  extern __shared__ float sm[];
  float* S = sm;                  // K*VT
  float* Dl = S + d.K * VT;       // C*VT
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < d.K * VT; i += nt) S[i] = 0.f;
  __syncthreads();
  for (int c = 0; c < d.NC; ++c) {
    const int t0 = c * C;
    const int64_t sb = ch_base(d, b, h, c) * (int64_t)d.K * d.V;
    for (int i = tid; i < d.K * VT; i += nt) {
      int x = i / VT, y = i % VT;
      Sbuf[sb + (int64_t)x * d.V + v0 + y] = S[i];
    }
    // δ_iy = u_iy − Σ_x w_ix S_xy
    for (int e = tid; e < C * VT; e += nt) {
      int i = e / VT, y = e % VT;
      float s = u[v_idx(d, b, t0 + i, h, v0 + y)];
      for (int x = 0; x < d.K; ++x) s -= w[qk_idx(d, b, t0 + i, h, x)] * S[x * VT + y];
      Dl[e] = s;
      dl[v_idx(d, b, t0 + i, h, v0 + y)] = s;
    }
    __syncthreads();
    const float* G = Gc + ch_base(d, b, h, c) * C;
    const float GC = G[C - 1];
    // S = e^{G_C} S + Σ_j e^{G_C−G_j} k_j δ_jᵀ
    for (int e = tid; e < d.K * VT; e += nt) {
      int x = e / VT, y = e % VT;
      float s = __expf(GC) * S[e];
      for (int j = 0; j < C; ++j) s += __expf(GC - G[j]) * k[qk_idx(d, b, t0 + j, h, x)] * Dl[j * VT + y];
      S[e] = s;
    }
    __syncthreads();
  }
  if (Sfinal) {
    const int64_t fb = ((int64_t)b * d.H + h) * d.K * d.V;
    for (int i = tid; i < d.K * VT; i += nt) {
      int x = i / VT, y = i % VT;
      Sfinal[fb + (int64_t)x * d.V + v0 + y] = S[i];
    }
  }
}

// F3: выход O = scale((e^G ∘ Q) S + P δ), P_ij = e^{G_i−G_j}(q_i·k_j), j≤i. P сохраняем.
__global__ void out_kernel(Dims d, float scale, const float* __restrict__ q, const float* __restrict__ k,
                           const float* __restrict__ Gc, const float* __restrict__ Sbuf,
                           const float* __restrict__ dl, float* __restrict__ P, float* __restrict__ o) {
  const int c = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H;
  const int t0 = c * C;
  extern __shared__ float sm[];
  float* Ps = sm;  // C*C
  const float* G = Gc + ch_base(d, b, h, c) * C;
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int e = tid; e < C * C; e += nt) {
    int i = e / C, j = e % C;
    float p = 0.f;
    if (j <= i) {
      float s = 0.f;
      for (int x = 0; x < d.K; ++x) s += q[qk_idx(d, b, t0 + i, h, x)] * k[qk_idx(d, b, t0 + j, h, x)];
      p = __expf(G[i] - G[j]) * s;
    }
    Ps[e] = p;
    P[ch_base(d, b, h, c) * C * C + e] = p;
  }
  __syncthreads();
  const int64_t sb = ch_base(d, b, h, c) * (int64_t)d.K * d.V;
  for (int e = tid; e < C * d.V; e += nt) {
    int i = e / d.V, y = e % d.V;
    float s1 = 0.f;
    for (int x = 0; x < d.K; ++x) s1 += q[qk_idx(d, b, t0 + i, h, x)] * Sbuf[sb + (int64_t)x * d.V + y];
    float s2 = 0.f;
    for (int j = 0; j <= i; ++j) s2 += Ps[i * C + j] * dl[v_idx(d, b, t0 + j, h, y)];
    o[v_idx(d, b, t0 + i, h, y)] = scale * (__expf(G[i]) * s1 + s2);
  }
}

// ---------------------------------------------------------------- обратный проход
// B1: в обратном порядке по чанкам — градиент состояния. dS' = градиент состояния на выходе чанка.
//   dδ_j = scale Σ_{i≥j} P_ij dO_i + e^{G_C−G_j} dS'ᵀ k_j
//   dS   = scale Σ_i e^{G_i} q_i dO_iᵀ + e^{G_C} dS' − Σ_j w_j dδ_jᵀ
__global__ void dstate_kernel(Dims d, float scale, const float* __restrict__ q, const float* __restrict__ k,
                              const float* __restrict__ w, const float* __restrict__ Gc,
                              const float* __restrict__ P, const float* __restrict__ dout,
                              float* __restrict__ dSbuf, float* __restrict__ ddl) {
  const int vt = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H;
  const int v0 = vt * VT;
  extern __shared__ float sm[];
  float* dS = sm;                 // K*VT
  float* Dd = dS + d.K * VT;      // C*VT
  float* Nw = Dd + C * VT;        // K*VT
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int i = tid; i < d.K * VT; i += nt) dS[i] = 0.f;
  __syncthreads();
  for (int c = d.NC - 1; c >= 0; --c) {
    const int t0 = c * C;
    const float* G = Gc + ch_base(d, b, h, c) * C;
    const float GC = G[C - 1];
    const float* Pc = P + ch_base(d, b, h, c) * C * C;
    const int64_t sb = ch_base(d, b, h, c) * (int64_t)d.K * d.V;
    for (int i = tid; i < d.K * VT; i += nt) {
      int x = i / VT, y = i % VT;
      dSbuf[sb + (int64_t)x * d.V + v0 + y] = dS[i];
    }
    for (int e = tid; e < C * VT; e += nt) {
      int j = e / VT, y = e % VT;
      float s = 0.f;
      for (int i = j; i < C; ++i) s += Pc[i * C + j] * dout[v_idx(d, b, t0 + i, h, v0 + y)];
      s *= scale;
      float s2 = 0.f;
      for (int x = 0; x < d.K; ++x) s2 += k[qk_idx(d, b, t0 + j, h, x)] * dS[x * VT + y];
      s += __expf(GC - G[j]) * s2;
      Dd[e] = s;
      ddl[v_idx(d, b, t0 + j, h, v0 + y)] = s;
    }
    __syncthreads();
    for (int e = tid; e < d.K * VT; e += nt) {
      int x = e / VT, y = e % VT;
      float s = 0.f;
      for (int i = 0; i < C; ++i) s += __expf(G[i]) * q[qk_idx(d, b, t0 + i, h, x)] * dout[v_idx(d, b, t0 + i, h, v0 + y)];
      s *= scale;
      s += __expf(GC) * dS[e];
      for (int j = 0; j < C; ++j) s -= w[qk_idx(d, b, t0 + j, h, x)] * Dd[j * VT + y];
      Nw[e] = s;
    }
    __syncthreads();
    for (int e = tid; e < d.K * VT; e += nt) dS[e] = Nw[e];
    __syncthreads();
  }
}

// B2: градиенты параметров в чанке. Одна сетка (NC, B*H), всё внутри — по формулам:
//   R_ij = e^{G_i−G_j}(dO_i·δ_j), j≤i
//   dq_i = scale( e^{G_i} S dO_i + Σ_j R_ij k_j )
//   dk_j = scale Σ_i R_ij q_i + e^{G_C−G_j} dS' δ_j − ... (+ части от w и A ниже)
//   dw = −dδ Sᵀ ;  X = Tᵀ dδ ;  Y = Tᵀ dw
//   dv_j = β_j X_j ;  dβ_j = X_j·v_j + e^{G_j} k_j·Y_j + Σ_{i<j}... (через A)
//   dk_j += β_j e^{G_j} Y_j ;  dG_j += β_j e^{G_j} k_j·Y_j
//   dT = dδ (βV)ᵀ + dw (β e^G K)ᵀ ;  dA = −Tᵀ dT Tᵀ (строго нижняя часть)
//   A_ij = β_i e^{G_i−G_j}(k_i·k_j): dβ_i += Σ_j dA_ij e^{G_i−G_j}(k_i·k_j); dk_i += Σ_j dA_ij β_i e^{G_i−G_j} k_j;
//     dk_j += Σ_i dA_ij β_i e^{G_i−G_j} k_i; dG_i += Σ_j dA_ij A_ij; dG_j −= Σ_i dA_ij A_ij
//   выход: dG_i += q_i·(scale e^{G_i} S dO_i) + Σ_j scale R_ij (q_i·k_j) ; dG_j −= Σ_i scale R_ij (q_i·k_j)
//   состояние: dG_C += e^{G_C}⟨S, dS'⟩ + Σ_j c_j ; dG_j −= c_j,  c_j = e^{G_C−G_j} k_j·(dS' δ_j)
//   dg = обратная кумсумма dG в чанке.
// Рабочие C×C и C×K матрицы держим в глобальном scratch (на чанк), чтобы не упираться в shared.
struct Scratch {
  float *R, *dT, *dA, *dw, *X, *Y, *dG;
};

__global__ void grads_a_kernel(Dims d, float scale, const float* __restrict__ dout, const float* __restrict__ dl,
                               const float* __restrict__ Gc, float* __restrict__ R) {
  const int c = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H, t0 = c * C;
  const float* G = Gc + ch_base(d, b, h, c) * C;
  float* Rc = R + ch_base(d, b, h, c) * C * C;
  for (int e = threadIdx.x; e < C * C; e += blockDim.x) {
    int i = e / C, j = e % C;
    float r = 0.f;
    if (j <= i) {
      float s = 0.f;
      for (int y = 0; y < d.V; ++y) s += dout[v_idx(d, b, t0 + i, h, y)] * dl[v_idx(d, b, t0 + j, h, y)];
      r = __expf(G[i] - G[j]) * s;
    }
    Rc[e] = r;
  }
}

// dq, первая часть dk, dw, части dG от выхода и от состояния
__global__ void grads_b_kernel(Dims d, float scale, const float* __restrict__ q, const float* __restrict__ k,
                               const float* __restrict__ Gc, const float* __restrict__ Sbuf,
                               const float* __restrict__ dSbuf, const float* __restrict__ dl,
                               const float* __restrict__ ddl, const float* __restrict__ dout,
                               const float* __restrict__ R, float* __restrict__ dq, float* __restrict__ dk,
                               float* __restrict__ dw, float* __restrict__ dG) {
  const int c = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H, t0 = c * C;
  const float* G = Gc + ch_base(d, b, h, c) * C;
  const float GC = G[C - 1];
  const float* Rc = R + ch_base(d, b, h, c) * C * C;
  const int64_t sb = ch_base(d, b, h, c) * (int64_t)d.K * d.V;
  const float* S = Sbuf + sb;
  const float* dS = dSbuf + sb;
  float* dGc = dG + ch_base(d, b, h, c) * C;
  const int tid = threadIdx.x, nt = blockDim.x;
  // dq, dk(часть), dw  — по элементам C×K
  for (int e = tid; e < C * d.K; e += nt) {
    int i = e / d.K, x = e % d.K;
    float sdo = 0.f, dw_ = 0.f, dsd = 0.f;
    for (int y = 0; y < d.V; ++y) {
      float sxy = S[(int64_t)x * d.V + y];
      sdo += sxy * dout[v_idx(d, b, t0 + i, h, y)];
      dw_ -= ddl[v_idx(d, b, t0 + i, h, y)] * sxy;
      dsd += dS[(int64_t)x * d.V + y] * dl[v_idx(d, b, t0 + i, h, y)];
    }
    float rk = 0.f, rq = 0.f;
    for (int j = 0; j <= i; ++j) rk += Rc[i * C + j] * k[qk_idx(d, b, t0 + j, h, x)];
    for (int m = i; m < C; ++m) rq += Rc[m * C + i] * q[qk_idx(d, b, t0 + m, h, x)];
    dq[qk_idx(d, b, t0 + i, h, x)] = scale * (__expf(G[i]) * sdo + rk);
    dk[qk_idx(d, b, t0 + i, h, x)] = scale * rq + __expf(GC - G[i]) * dsd;
    dw[qk_idx(d, b, t0 + i, h, x)] = dw_;
  }
  __syncthreads();
  // dG от выхода и состояния (по одной позиции на поток)
  for (int i = tid; i < C; i += nt) {
    float acc = 0.f;
    // q_i·(scale e^{G_i} S dO_i)
    float s1 = 0.f;
    for (int x = 0; x < d.K; ++x) {
      float sdo = 0.f;
      for (int y = 0; y < d.V; ++y) sdo += S[(int64_t)x * d.V + y] * dout[v_idx(d, b, t0 + i, h, y)];
      s1 += q[qk_idx(d, b, t0 + i, h, x)] * sdo;
    }
    acc += scale * __expf(G[i]) * s1;
    // + Σ_j scale R_ij (q_i·k_j) (как i) − Σ_m scale R_mi (q_m·k_i) (как j)
    for (int j = 0; j < C; ++j) {
      float qk = 0.f, qk2 = 0.f;
      for (int x = 0; x < d.K; ++x) {
        qk += q[qk_idx(d, b, t0 + i, h, x)] * k[qk_idx(d, b, t0 + j, h, x)];
        qk2 += q[qk_idx(d, b, t0 + j, h, x)] * k[qk_idx(d, b, t0 + i, h, x)];
      }
      if (j <= i) acc += scale * Rc[i * C + j] * qk;
      if (j >= i) acc -= scale * Rc[j * C + i] * qk2;
    }
    // состояние: c_i = e^{G_C−G_i} k_i·(dS' δ_i)
    float ci = 0.f;
    for (int x = 0; x < d.K; ++x) {
      float t = 0.f;
      for (int y = 0; y < d.V; ++y) t += dS[(int64_t)x * d.V + y] * dl[v_idx(d, b, t0 + i, h, y)];
      ci += k[qk_idx(d, b, t0 + i, h, x)] * t;
    }
    ci *= __expf(GC - G[i]);
    acc -= ci;
    dGc[i] = acc;
  }
  __syncthreads();
  if (tid == 0) {
    // dG_C += e^{G_C}⟨S, dS'⟩ + Σ_j c_j
    float sd = 0.f;
    for (int64_t e = 0; e < (int64_t)d.K * d.V; ++e) sd += S[e] * dS[e];
    float sc = 0.f;
    for (int j = 0; j < C; ++j) {
      float cj = 0.f;
      for (int x = 0; x < d.K; ++x) {
        float t = 0.f;
        for (int y = 0; y < d.V; ++y) t += dS[(int64_t)x * d.V + y] * dl[v_idx(d, b, t0 + j, h, y)];
        cj += k[qk_idx(d, b, t0 + j, h, x)] * t;
      }
      sc += __expf(GC - G[j]) * cj;
    }
    dGc[C - 1] += __expf(GC) * sd + sc;
  }
}

// Части через T и A: dv, dβ, остаток dk и dG; в конце dg = обратная кумсумма dG.
__global__ void grads_c_kernel(Dims d, const float* __restrict__ k, const float* __restrict__ v,
                               const float* __restrict__ beta, const float* __restrict__ Gc,
                               const float* __restrict__ Tm, const float* __restrict__ ddl,
                               const float* __restrict__ dw, float* __restrict__ X, float* __restrict__ Y,
                               float* __restrict__ dTm, float* __restrict__ dAm,
                               float* __restrict__ dv, float* __restrict__ dk, float* __restrict__ dbeta,
                               float* __restrict__ dG, float* __restrict__ dg) {
  const int c = blockIdx.x, bh = blockIdx.y, b = bh / d.H, h = bh % d.H, t0 = c * C;
  const float* G = Gc + ch_base(d, b, h, c) * C;
  const float* Tc = Tm + ch_base(d, b, h, c) * C * C;
  float* dTc = dTm + ch_base(d, b, h, c) * C * C;
  float* dAc = dAm + ch_base(d, b, h, c) * C * C;
  float* dGc = dG + ch_base(d, b, h, c) * C;
  const int tid = threadIdx.x, nt = blockDim.x;
  // X = Tᵀ dδ (C×V), Y = Tᵀ dw (C×K)
  for (int e = tid; e < C * d.V; e += nt) {
    int j = e / d.V, y = e % d.V;
    float s = 0.f;
    for (int i = j; i < C; ++i) s += Tc[i * C + j] * ddl[v_idx(d, b, t0 + i, h, y)];
    X[v_idx(d, b, t0 + j, h, y)] = s;
  }
  for (int e = tid; e < C * d.K; e += nt) {
    int j = e / d.K, x = e % d.K;
    float s = 0.f;
    for (int i = j; i < C; ++i) s += Tc[i * C + j] * dw[qk_idx(d, b, t0 + i, h, x)];
    Y[qk_idx(d, b, t0 + j, h, x)] = s;
  }
  // dT_ij = dδ_i·(β_j v_j) + dw_i·(β_j e^{G_j} k_j), j ≤ i
  for (int e = tid; e < C * C; e += nt) {
    int i = e / C, j = e % C;
    float s = 0.f;
    if (j <= i) {
      const float bj = beta[s_idx(d, b, t0 + j, h)];
      float s1 = 0.f, s2 = 0.f;
      for (int y = 0; y < d.V; ++y) s1 += ddl[v_idx(d, b, t0 + i, h, y)] * v[v_idx(d, b, t0 + j, h, y)];
      for (int x = 0; x < d.K; ++x) s2 += dw[qk_idx(d, b, t0 + i, h, x)] * k[qk_idx(d, b, t0 + j, h, x)];
      s = bj * s1 + bj * __expf(G[j]) * s2;
    }
    dTc[e] = s;
  }
  __syncthreads();
  // dA = −Tᵀ dT Tᵀ, строго нижняя часть: dA_ij = −Σ_{a,b} T_ai dT_ab T_jb
  // сначала M = dT Tᵀ (M_aj = Σ_b dT_ab T_jb), затем dA_ij = −Σ_a T_ai M_aj
  extern __shared__ float sm[];
  float* M = sm;  // C*C
  for (int e = tid; e < C * C; e += nt) {
    int a = e / C, j = e % C;
    float s = 0.f;
    for (int bb = 0; bb <= a; ++bb) s += dTc[a * C + bb] * Tc[j * C + bb];
    M[e] = s;
  }
  __syncthreads();
  for (int e = tid; e < C * C; e += nt) {
    int i = e / C, j = e % C;
    float s = 0.f;
    if (i > j)
      for (int a = i; a < C; ++a) s -= Tc[a * C + i] * M[a * C + j];
    dAc[e] = s;
  }
  __syncthreads();
  // dv, dβ, dk (части от w и A), dG (части от w и A) — по позиции на поток / по элементу
  for (int e = tid; e < C * d.V; e += nt) {
    int j = e / d.V, y = e % d.V;
    dv[v_idx(d, b, t0 + j, h, y)] = beta[s_idx(d, b, t0 + j, h)] * X[v_idx(d, b, t0 + j, h, y)];
  }
  for (int e = tid; e < C * d.K; e += nt) {
    int i = e / d.K, x = e % d.K;
    const float bi = beta[s_idx(d, b, t0 + i, h)];
    float s = bi * __expf(G[i]) * Y[qk_idx(d, b, t0 + i, h, x)];
    for (int j = 0; j < i; ++j) s += dAc[i * C + j] * bi * __expf(G[i] - G[j]) * k[qk_idx(d, b, t0 + j, h, x)];
    for (int m = i + 1; m < C; ++m)
      s += dAc[m * C + i] * beta[s_idx(d, b, t0 + m, h)] * __expf(G[m] - G[i]) * k[qk_idx(d, b, t0 + m, h, x)];
    dk[qk_idx(d, b, t0 + i, h, x)] += s;
  }
  __syncthreads();
  for (int i = tid; i < C; i += nt) {
    const float bi = beta[s_idx(d, b, t0 + i, h)];
    float xv = 0.f, ky = 0.f;
    for (int y = 0; y < d.V; ++y) xv += X[v_idx(d, b, t0 + i, h, y)] * v[v_idx(d, b, t0 + i, h, y)];
    for (int x = 0; x < d.K; ++x) ky += k[qk_idx(d, b, t0 + i, h, x)] * Y[qk_idx(d, b, t0 + i, h, x)];
    float db = xv + __expf(G[i]) * ky;
    float dGi = bi * __expf(G[i]) * ky;
    // от A: строка i (как i) и столбец i (как j)
    for (int j = 0; j < i; ++j) {
      float kk = 0.f;
      for (int x = 0; x < d.K; ++x) kk += k[qk_idx(d, b, t0 + i, h, x)] * k[qk_idx(d, b, t0 + j, h, x)];
      float ex = __expf(G[i] - G[j]) * kk;
      db += dAc[i * C + j] * ex;
      dGi += dAc[i * C + j] * bi * ex;
    }
    for (int m = i + 1; m < C; ++m) {
      float kk = 0.f;
      for (int x = 0; x < d.K; ++x) kk += k[qk_idx(d, b, t0 + m, h, x)] * k[qk_idx(d, b, t0 + i, h, x)];
      dGi -= dAc[m * C + i] * beta[s_idx(d, b, t0 + m, h)] * __expf(G[m] - G[i]) * kk;
    }
    dbeta[s_idx(d, b, t0 + i, h)] = db;
    dGc[i] += dGi;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.f;
    for (int i = C - 1; i >= 0; --i) {
      acc += dGc[i];
      dg[s_idx(d, b, t0 + i, h)] = acc;
    }
  }
}

}  // namespace dr

// ---------------------------------------------------------------- C-интерфейс
// Рабочие буферы выделяет вызывающий (их размеры — dr_workspace_floats).
extern "C" {

// Число float в рабочем буфере прямого прохода, который нужно сохранить для обратного.
int64_t dr_fwd_saved_floats(int B, int T, int H, int K, int V) {
  int64_t NC = T / dr::C, BH = (int64_t)B * H;
  return BH * NC * dr::C            // Gc
       + BH * NC * dr::C * dr::C    // T
       + BH * NC * dr::C * dr::C    // P
       + (int64_t)B * T * H * K     // w
       + (int64_t)B * T * H * V     // u
       + (int64_t)B * T * H * V     // δ
       + BH * NC * (int64_t)K * V;  // S на входе чанков
}

int dr_forward(const float* q, const float* k, const float* v, const float* g, const float* beta,
               float* o, float* saved, float* Sfinal, int B, int T, int H, int K, int V, float scale,
               cudaStream_t st) {
  if (T % dr::C != 0 || K > 256 || V % dr::VT != 0) return 1;
  dr::Dims d{B, T, H, K, V, T / dr::C};
  int64_t BH = (int64_t)B * H, NC = d.NC;
  float* Gc = saved;
  float* Tm = Gc + BH * NC * dr::C;
  float* P = Tm + BH * NC * dr::C * dr::C;
  float* w = P + BH * NC * dr::C * dr::C;
  float* u = w + (int64_t)B * T * H * K;
  float* dl = u + (int64_t)B * T * H * V;
  float* Sb = dl + (int64_t)B * T * H * V;
  size_t sm1 = (dr::C * K + dr::C * dr::C + 2 * dr::C) * sizeof(float);
  cudaFuncSetAttribute(dr::prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm1);
  dr::prep_kernel<<<dim3(NC, BH), 256, sm1, st>>>(d, k, v, g, beta, Gc, Tm, u, w);
  size_t sm2 = (K * dr::VT + dr::C * dr::VT) * sizeof(float);
  dr::state_kernel<<<dim3(V / dr::VT, BH), 256, sm2, st>>>(d, k, w, u, Gc, Sb, dl, Sfinal);
  size_t sm3 = dr::C * dr::C * sizeof(float);
  dr::out_kernel<<<dim3(NC, BH), 256, sm3, st>>>(d, scale, q, k, Gc, Sb, dl, P, o);
  return (int)cudaGetLastError();
}

int64_t dr_bwd_scratch_floats(int B, int T, int H, int K, int V) {
  int64_t NC = T / dr::C, BH = (int64_t)B * H;
  return BH * NC * (int64_t)K * V          // dS'
       + (int64_t)B * T * H * V            // dδ
       + 3 * BH * NC * dr::C * dr::C       // R, dT, dA
       + (int64_t)B * T * H * K * 2        // dw, Y
       + (int64_t)B * T * H * V            // X
       + BH * NC * dr::C;                  // dG
}

int dr_backward(const float* q, const float* k, const float* v, const float* g, const float* beta,
                const float* dout, const float* saved, float* scratch,
                float* dq, float* dk, float* dv, float* dg, float* dbeta,
                int B, int T, int H, int K, int V, float scale, cudaStream_t st) {
  if (T % dr::C != 0 || V % dr::VT != 0) return 1;
  dr::Dims d{B, T, H, K, V, T / dr::C};
  int64_t BH = (int64_t)B * H, NC = d.NC;
  const float* Gc = saved;
  const float* Tm = Gc + BH * NC * dr::C;
  const float* P = Tm + BH * NC * dr::C * dr::C;
  const float* w = P + BH * NC * dr::C * dr::C;
  const float* u = w + (int64_t)B * T * H * K;
  const float* dl = u + (int64_t)B * T * H * V;
  const float* Sb = dl + (int64_t)B * T * H * V;
  (void)u;
  float* dSb = scratch;
  float* ddl = dSb + BH * NC * (int64_t)K * V;
  float* R = ddl + (int64_t)B * T * H * V;
  float* dT = R + BH * NC * dr::C * dr::C;
  float* dA = dT + BH * NC * dr::C * dr::C;
  float* dw = dA + BH * NC * dr::C * dr::C;
  float* Y = dw + (int64_t)B * T * H * K;
  float* X = Y + (int64_t)B * T * H * K;
  float* dG = X + (int64_t)B * T * H * V;
  size_t sm1 = (K * dr::VT * 2 + dr::C * dr::VT) * sizeof(float);
  dr::dstate_kernel<<<dim3(V / dr::VT, BH), 256, sm1, st>>>(d, scale, q, k, w, Gc, P, dout, dSb, ddl);
  dr::grads_a_kernel<<<dim3(NC, BH), 256, 0, st>>>(d, scale, dout, dl, Gc, R);
  dr::grads_b_kernel<<<dim3(NC, BH), 256, 0, st>>>(d, scale, q, k, Gc, Sb, dSb, dl, ddl, dout, R, dq, dk, dw, dG);
  size_t sm3 = dr::C * dr::C * sizeof(float);
  dr::grads_c_kernel<<<dim3(NC, BH), 256, sm3, st>>>(d, k, v, beta, Gc, Tm, ddl, dw, X, Y, dT, dA, dv, dk,
                                                       dbeta, dG, dg);
  return (int)cudaGetLastError();
}

}  // extern "C"
