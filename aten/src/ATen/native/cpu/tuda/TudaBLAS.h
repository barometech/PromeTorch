#pragma once
// ============================================================================
// TudaBLAS.h — Goto BLAS GEMM with architecture-specific micro-kernels
// ============================================================================
// Provides sgemm, sgemm_nt, sgemv, sdot, saxpy using TUDA dispatch.
// AVX2 micro-kernel from PromeBLAS; NEON/E2K/Scalar alternatives.
// ============================================================================

#include "aten/src/ATen/native/cpu/tuda/TudaConfig.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "c10/util/ThreadPool.h"

// EML / OpenBLAS на Эльбрусе: объявления cblas_* и eml_disabled() — только
// из TudaCblas.h (почему именно так — см. шапку того файла).
#include "aten/src/ATen/native/cpu/tuda/TudaCblas.h"

// System BLAS (MKL, OpenBLAS, etc.) for x86 — if available and not on Elbrus
#if !defined(TUDA_E2K) && !defined(PT_USE_EML_BLAS) && defined(PT_USE_SYSTEM_BLAS)
#if __has_include(<mkl_cblas.h>)
#include <mkl_cblas.h>
#elif __has_include(<cblas.h>)
#include <cblas.h>
#else
#undef PT_USE_SYSTEM_BLAS
#endif
#endif

// Architecture-specific micro-kernels (only compiled on matching platform)
#if defined(TUDA_NEON_A75)
#include "aten/src/ATen/native/cpu/tuda/kernels/neon/MicroKernel_8x12.h"
#elif defined(TUDA_NEON)
#include "aten/src/ATen/native/cpu/tuda/kernels/neon/MicroKernel_4x8.h"
#endif
#if defined(TUDA_E2K)
#include "aten/src/ATen/native/cpu/tuda/kernels/e2k/MicroKernel_6x6.h"
#endif
#if defined(TUDA_NMC4)
#include "aten/src/ATen/native/cpu/tuda/kernels/nmc4/MicroKernel_4x4.h"
#endif
#include "aten/src/ATen/native/cpu/tuda/kernels/scalar/MicroKernel_Scalar.h"

#if defined(TUDA_AVX2)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <immintrin.h>
#endif
#endif

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

namespace at {
namespace native {
namespace tuda {
namespace blas {

// Use tuning from TudaConfig
static constexpr int64_t MR = kTuning.MR;
static constexpr int64_t NR = kTuning.NR;
static constexpr int64_t MC = kTuning.MC;
static constexpr int64_t KC = kTuning.KC;
static constexpr int64_t NC = kTuning.NC;

// ============================================================================
// Aligned allocation helpers
// ============================================================================

static inline float* aligned_alloc_f32(int64_t n) {
#ifdef _MSC_VER
    return static_cast<float*>(_aligned_malloc(n * sizeof(float), kTuning.ALIGN));
#else
    void* p = nullptr;
    posix_memalign(&p, kTuning.ALIGN, n * sizeof(float));
    return static_cast<float*>(p);
#endif
}

static inline void aligned_free(void* p) {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    free(p);
#endif
}

// ============================================================================
// AVX2 micro-kernel 6×16 (inlined from original PromeBLAS)
// ============================================================================

#if defined(TUDA_AVX2)

static inline float hsum_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    lo = _mm_add_ss(lo, shuf);
    return _mm_cvtss_f32(lo);
}

static inline void microkernel_6x16_avx2(
    int64_t K,
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int64_t ldc,
    float alpha,
    float beta
) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    for (int64_t p = 0; p < K; ++p) {
        __m256 b0 = _mm256_loadu_ps(B + p * NR);
        __m256 b1 = _mm256_loadu_ps(B + p * NR + 8);
        __m256 a;
        a = _mm256_set1_ps(A[p * MR + 0]); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_set1_ps(A[p * MR + 1]); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_set1_ps(A[p * MR + 2]); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_set1_ps(A[p * MR + 3]); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_set1_ps(A[p * MR + 4]); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_set1_ps(A[p * MR + 5]); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
    }

    __m256 valpha = _mm256_set1_ps(alpha);
    __m256 vbeta  = _mm256_set1_ps(beta);

    #define STORE_ROW_AVX(row, r0, r1) \
    { \
        float* crow = C + (row) * ldc; \
        if (beta == 0.0f) { \
            _mm256_storeu_ps(crow,     _mm256_mul_ps(valpha, r0)); \
            _mm256_storeu_ps(crow + 8, _mm256_mul_ps(valpha, r1)); \
        } else { \
            _mm256_storeu_ps(crow,     _mm256_fmadd_ps(valpha, r0, _mm256_mul_ps(vbeta, _mm256_loadu_ps(crow)))); \
            _mm256_storeu_ps(crow + 8, _mm256_fmadd_ps(valpha, r1, _mm256_mul_ps(vbeta, _mm256_loadu_ps(crow + 8)))); \
        } \
    }

    STORE_ROW_AVX(0, c00, c01); STORE_ROW_AVX(1, c10, c11);
    STORE_ROW_AVX(2, c20, c21); STORE_ROW_AVX(3, c30, c31);
    STORE_ROW_AVX(4, c40, c41); STORE_ROW_AVX(5, c50, c51);
    #undef STORE_ROW_AVX
}

#endif // TUDA_AVX2

// ============================================================================
// Dispatch: call the right micro-kernel for current architecture
// ============================================================================

static inline void dispatch_microkernel(
    int64_t K,
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    int64_t ldc,
    float alpha,
    float beta
) {
#if defined(TUDA_AVX2)
    microkernel_6x16_avx2(K, A, B, C, ldc, alpha, beta);
#elif defined(TUDA_NEON_A75)
    kernels::microkernel_8x12_neon(K, A, B, C, ldc, alpha, beta);
#elif defined(TUDA_NEON)
    kernels::microkernel_4x8_neon(K, A, B, C, ldc, alpha, beta);
#elif defined(TUDA_E2K)
    kernels::microkernel_6x6_e2k(K, A, B, C, ldc, alpha, beta);
#elif defined(TUDA_NMC4)
    kernels::microkernel_4x4_nmc4(K, A, B, C, ldc, alpha, beta);
#else
    kernels::microkernel_scalar(MR, NR, K, A, B, C, ldc, alpha, beta, MR, NR);
#endif
}

// One m x n tile (m <= MR, n <= NR) from packed operands. A partial tile is computed whole aside:
// its scalar kernel cost several full ones.
static inline void tile(int64_t m, int64_t n, int64_t K, const float* A, const float* B, float* C, int64_t ldc,
                        float alpha, float beta) {
    if (m == MR && n == NR) { dispatch_microkernel(K, A, B, C, ldc, alpha, beta); return; }
    float full[MR * NR];
    dispatch_microkernel(K, A, B, full, NR, alpha, 0.0f);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            C[i * ldc + j] = full[i * NR + j] + (beta == 0.0f ? 0.0f : beta * C[i * ldc + j]);
        }
    }
}

// ============================================================================
// Pack A: column-major tiles [K × MR]
// ============================================================================

static inline void pack_a(
    int64_t mc, int64_t kc,
    const float* __restrict A, int64_t lda,
    float* __restrict packed
) {
    for (int64_t i = 0; i < mc; i += MR) {
        int64_t mr = std::min(MR, mc - i);
        for (int64_t p = 0; p < kc; ++p) {
            for (int64_t ii = 0; ii < mr; ++ii)
                packed[p * MR + ii] = A[(i + ii) * lda + p];
            for (int64_t ii = mr; ii < MR; ++ii)
                packed[p * MR + ii] = 0.0f;
        }
        packed += kc * MR;
    }
}

// ============================================================================
// Pack B: row-major tiles [K × NR]
// ============================================================================

static inline void pack_b(
    int64_t kc, int64_t nc,
    const float* __restrict B, int64_t ldb,
    float* __restrict packed
) {
    for (int64_t j = 0; j < nc; j += NR) {
        int64_t nr = std::min(NR, nc - j);
        for (int64_t p = 0; p < kc; ++p) {
            for (int64_t jj = 0; jj < nr; ++jj)
                packed[p * NR + jj] = B[p * ldb + (j + jj)];
            for (int64_t jj = nr; jj < NR; ++jj)
                packed[p * NR + jj] = 0.0f;
        }
        packed += kc * NR;
    }
}

// ============================================================================
// Pack B transposed: B_orig[N,K] row-major → B^T[K,N] tiles
// ============================================================================

static inline void pack_b_trans(
    int64_t kc, int64_t nc,
    const float* __restrict B, int64_t ldb,
    int64_t jc_offset, int64_t pc_offset,
    float* __restrict packed
) {
    for (int64_t j = 0; j < nc; j += NR) {
        int64_t nr = std::min(NR, nc - j);
        for (int64_t p = 0; p < kc; ++p) {
            for (int64_t jj = 0; jj < nr; ++jj)
                packed[p * NR + jj] = B[(jc_offset + j + jj) * ldb + (pc_offset + p)];
            for (int64_t jj = nr; jj < NR; ++jj)
                packed[p * NR + jj] = 0.0f;
        }
        packed += kc * NR;
    }
}

// ============================================================================
// Thread-local packing buffers
// ============================================================================

struct PackBuffers {
    float* a;
    float* b;
    PackBuffers() {
        // pack_b_trans округляет nc ВВЕРХ до кратного NR (pack_a — mc до MR).
        // Если NC не кратно NR, при полном тайле (nc=NC) запись выходит за буфер
        // KC*NC → heap overflow → segfault. E2K: NC=2048, NR=6 → нужно 2052; на
        // маленьком N (char vocab<NC) не проявлялось, на большом N (BPE) падало.
        a = aligned_alloc_f32(((MC + MR - 1) / MR * MR) * KC);
        b = aligned_alloc_f32(KC * ((NC + NR - 1) / NR * NR));
    }
    ~PackBuffers() {
        aligned_free(a);
        aligned_free(b);
    }
};

static inline PackBuffers& get_pack_buffers() {
    static thread_local PackBuffers bufs;
    return bufs;
}

// ============================================================================
// Macro-kernel
// ============================================================================

static inline void macro_kernel(
    int64_t mc, int64_t nc, int64_t kc,
    const float* __restrict packed_a,
    const float* __restrict packed_b,
    float* __restrict C, int64_t ldc,
    int64_t ic, int64_t jc,
    float alpha, float beta_k
) {
    const float* pb = packed_b;
    for (int64_t jr = 0; jr < nc; jr += NR) {
        int64_t nr = std::min(NR, nc - jr);
        const float* pa = packed_a;
        for (int64_t ir = 0; ir < mc; ir += MR) {
            int64_t mr = std::min(MR, mc - ir);
            float* c_ptr = C + (ic + ir) * ldc + (jc + jr);
            tile(mr, nr, kc, pa, pb, c_ptr, ldc, alpha, beta_k);
            pa += kc * MR;
        }
        pb += kc * NR;
    }
}

// ============================================================================
// Blocked driver shared by sgemm / sgemm_nt / sgemm_tn
// ============================================================================
// pack_a_at(ic, mc, pc, kc, dst) and pack_b_at(jc, nc, pc, kc, dst) pack a block of op(A) / op(B).
// B is packed once per block by all threads; tiles of C are then independent, so the result does
// not depend on the number of threads.
template <typename PackA, typename PackB>
static void gemm_blocked(int64_t M, int64_t K, int64_t N, float alpha, PackA pack_a_at, PackB pack_b_at,
                         float beta, float* C, int64_t ldc) {
    auto& pool = c10::get_thread_pool();
    const int64_t nt = pool.num_threads();
    const int64_t grain = M * K * N < 200000 ? INT64_MAX / 1024 : 1;   // too small to share
    float* const shared_b = get_pack_buffers().b;
    for (int64_t jc = 0; jc < N; jc += NC) {
        const int64_t nc = std::min(NC, N - jc), panels = (nc + NR - 1) / NR;
        for (int64_t pc = 0; pc < K; pc += KC) {
            const int64_t kc = std::min(KC, K - pc);
            const float beta_k = pc == 0 ? beta : 1.0f;
            pool.parallel_for(0, panels, [&](int64_t b, int64_t e) {
                pack_b_at(jc + b * NR, std::min(e * NR, nc) - b * NR, pc, kc, shared_b + b * NR * kc);
            }, grain);
            const int64_t row_step = std::max(MR, std::min(MC / MR * MR, (M / nt + MR - 1) / MR * MR));
            const int64_t rows = (M + row_step - 1) / row_step;
            const int64_t cols = rows >= nt ? 1 : std::max<int64_t>(1, std::min(panels / 4, nt / rows));
            const int64_t col_step = (panels + cols - 1) / cols;
            pool.parallel_for(0, rows * cols, [&](int64_t b, int64_t e) {
                float* const pa = get_pack_buffers().a;
                for (int64_t u = b, packed = -1; u < e; ++u) {
                    const int64_t ic = (u / cols) * row_step, mc = std::min(row_step, M - ic);
                    if (packed != ic) { pack_a_at(ic, mc, pc, kc, pa); packed = ic; }
                    const int64_t j0 = (u % cols) * col_step * NR;
                    const int64_t j1 = std::min(nc, j0 + col_step * NR);
                    if (j0 >= j1) continue;
                    macro_kernel(mc, j1 - j0, kc, pa, shared_b + j0 * kc, C, ldc, ic, jc + j0, alpha, beta_k);
                }
            }, grain);
        }
    }
}

// Splits [0, n) among the threads in multiples of `step` when the product is worth it.
template <typename F>
static void gemm_split(int64_t work, int64_t n, int64_t step, F f) {
    if (work < 200000 || n <= step) { f(0, n); return; }
    c10::get_thread_pool().parallel_for(0, (n + step - 1) / step, [&](int64_t b, int64_t e) {
        f(b * step, std::min(n, e * step));
    }, 1);
}

// ============================================================================
// sgemm: C = alpha * A @ B + beta * C
// ============================================================================

static void sgemm_unpacked(int64_t M, int64_t K, int64_t N, float alpha, const float* A, int64_t lda,
                           const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
    // Simple accumulation with VecF
    constexpr int W = VecF::width;
    if (beta == 0.0f) {
        for (int64_t i = 0; i < M; ++i) {
            int64_t j = 0;
            for (; j + W <= N; j += W) VecF::zero().store(C + i * ldc + j);
            for (; j < N; ++j) C[i * ldc + j] = 0.0f;
        }
    } else if (beta != 1.0f) {
        VecF vbeta = VecF::broadcast(beta);
        for (int64_t i = 0; i < M; ++i) {
            int64_t j = 0;
            for (; j + W <= N; j += W)
                (VecF::load(C + i*ldc + j) * vbeta).store(C + i*ldc + j);
            for (; j < N; ++j) C[i*ldc + j] *= beta;
        }
    }
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t p = 0; p < K; ++p) {
            float aval = alpha * A[i * lda + p];
            VecF va = VecF::broadcast(aval);
            const float* b_row = B + p * ldb;
            float* c_row = C + i * ldc;
            int64_t j = 0;
            for (; j + W <= N; j += W)
                VecF::fmadd(va, VecF::load(b_row + j), VecF::load(c_row + j)).store(c_row + j);
            for (; j < N; ++j) c_row[j] += aval * b_row[j];
        }
    }
}

#if defined(PT_USE_EML_BLAS)
// C[M,N] = alpha * op(A) @ op(B) + beta * C through CBLAS. PT_BLAS_SERIAL: the linked library works on
// the calling thread, and tiles of C are shared out over our pool. On E2S (4 chips x 4 cores) this gives
// 30..150 GFLOPS where libeml_mt gives 3..35: it starts and stops its own threads for every product.
[[maybe_unused]] static void cblas_product(bool ta, bool tb, int64_t M, int64_t K, int64_t N, float alpha,
                                           const float* A, int64_t lda, const float* B, int64_t ldb,
                                           float beta, float* C, int64_t ldc) {
    auto tile = [&](int64_t i0, int64_t i1, int64_t j0, int64_t j1) {
        cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans,
                    (int)(i1 - i0), (int)(j1 - j0), (int)K, alpha, A + i0 * (ta ? 1 : lda), (int)lda,
                    B + j0 * (tb ? ldb : 1), (int)ldb, beta, C + i0 * ldc + j0, (int)ldc);
    };
#if defined(PT_BLAS_SERIAL)
    auto& pool = c10::get_thread_pool();
    const int64_t threads = pool.num_threads();
    if (threads > 1 && M * K * N >= 100000) {
        // The grid whose largest tile costs least; packing makes a tile cost its perimeter as well.
        auto share = [](int64_t n, int64_t parts) { return std::min(n, (((n + parts - 1) / parts) + 7) / 8 * 8); };
        int64_t h = M, w = N, best = INT64_MAX;
        for (int64_t rows = 1; rows <= threads; ++rows) {
            const int64_t th = share(M, rows), tw = share(N, threads / rows), cost = th * tw + 16 * (th + tw);
            if (cost < best) { best = cost; h = th; w = tw; }
        }
        const int64_t cols = (N + w - 1) / w, tiles = (M + h - 1) / h * cols;
        pool.parallel_for(0, tiles, [&](int64_t b, int64_t e) {
            if (e - b == tiles) { tile(0, M, 0, N); return; }   // inside another parallel region
            for (int64_t t = b; t < e; ++t) {
                const int64_t i = t / cols * h, j = t % cols * w;
                tile(i, std::min(M, i + h), j, std::min(N, j + w));
            }
        }, /*min_grain=*/1);
        return;
    }
#endif
    tile(0, M, 0, N);
}
#endif

[[maybe_unused]] static void sgemm(
    int64_t M, int64_t K, int64_t N,
    float alpha,
    const float* __restrict A, int64_t lda,
    const float* __restrict B, int64_t ldb,
    float beta,
    float* __restrict C, int64_t ldc
) {
#if defined(PT_USE_EML_BLAS)
    if (!eml_disabled()) {
        cblas_product(false, false, M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#elif defined(PT_USE_SYSTEM_BLAS)
    // Use system BLAS (MKL, OpenBLAS) — highly optimized for x86 cache hierarchy
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K,
                alpha, A, (int)lda, B, (int)ldb,
                beta, C, (int)ldc);
    return;
#endif
    // Small matrix fast path
    if (K < 64 || (M * K < MC * KC && M < MR * 2)) {
        const int64_t work = M * K * N;
        if (M >= N / 16) {
            gemm_split(work, M, 1, [&](int64_t b, int64_t e) {
                sgemm_unpacked(e - b, K, N, alpha, A + b * lda, lda, B, ldb, beta, C + b * ldc, ldc);
            });
        } else {
            gemm_split(work, N, 16, [&](int64_t b, int64_t e) {
                sgemm_unpacked(M, K, e - b, alpha, A, lda, B + b, ldb, beta, C + b, ldc);
            });
        }
        return;
    }

    gemm_blocked(M, K, N, alpha,
        [&](int64_t ic, int64_t mc, int64_t pc, int64_t kc, float* dst) { pack_a(mc, kc, A + ic * lda + pc, lda, dst); },
        [&](int64_t jc, int64_t nc, int64_t pc, int64_t kc, float* dst) { pack_b(kc, nc, B + pc * ldb + jc, ldb, dst); },
        beta, C, ldc);
}

// ============================================================================
// sgemm_nt: C = alpha * A @ B^T + beta * C  (B stored as [N,K])
// ============================================================================

[[maybe_unused]] static void sgemm_nt(
    int64_t M, int64_t K, int64_t N,
    float alpha,
    const float* __restrict A, int64_t lda,
    const float* __restrict B, int64_t ldb,
    float beta,
    float* __restrict C, int64_t ldc
) {
#if defined(PT_USE_EML_BLAS)
    if (!eml_disabled()) {
        cblas_product(false, true, M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
#elif defined(PT_USE_SYSTEM_BLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)M, (int)N, (int)K,
                alpha, A, (int)lda, B, (int)ldb,
                beta, C, (int)ldc);
    return;
#endif
    // Small matrix fast path
    if (M * N * K < 128 * 128 * 128 || K < 64 || M < MR) {
        constexpr int W = VecF::width;
        // Split the longer side.
        const bool by_row = M >= N;
        gemm_split(M * K * N, by_row ? M : N, 1, [&](int64_t b, int64_t e) {
        for (int64_t i = by_row ? b : 0; i < (by_row ? e : M); ++i) {
            for (int64_t j = by_row ? 0 : b; j < (by_row ? N : e); ++j) {
                VecF acc = VecF::zero();
                int64_t p = 0;
                for (; p + W <= K; p += W)
                    acc = VecF::fmadd(VecF::load(A + i*lda + p), VecF::load(B + j*ldb + p), acc);
                float sum = acc.hsum();
                for (; p < K; ++p) sum += A[i*lda + p] * B[j*ldb + p];
                C[i*ldc + j] = (beta == 0.0f) ? alpha*sum : alpha*sum + beta*C[i*ldc + j];
            }
        }
        });
        return;
    }

    gemm_blocked(M, K, N, alpha,
        [&](int64_t ic, int64_t mc, int64_t pc, int64_t kc, float* dst) { pack_a(mc, kc, A + ic * lda + pc, lda, dst); },
        [&](int64_t jc, int64_t nc, int64_t pc, int64_t kc, float* dst) { pack_b_trans(kc, nc, B, ldb, jc, pc, dst); },
        beta, C, ldc);
}

// ============================================================================
// sgemm_tn: C = alpha * A^T @ B + beta * C  (C is [M,N], A stored as [K,M])
// ============================================================================

[[maybe_unused]] static void sgemm_tn(int64_t M, int64_t K, int64_t N, float alpha, const float* A, int64_t lda,
                                      const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
    gemm_blocked(M, K, N, alpha,
        [&](int64_t ic, int64_t mc, int64_t pc, int64_t kc, float* dst) {
            for (int64_t i = 0; i < mc; i += MR, dst += kc * MR) {
                const int64_t mr = std::min(MR, mc - i);
                for (int64_t p = 0; p < kc; ++p) {
                    const float* row = A + (pc + p) * lda + ic + i;
                    for (int64_t ii = 0; ii < MR; ++ii) dst[p * MR + ii] = ii < mr ? row[ii] : 0.0f;
                }
            }
        },
        [&](int64_t jc, int64_t nc, int64_t pc, int64_t kc, float* dst) { pack_b(kc, nc, B + pc * ldb + jc, ldb, dst); },
        beta, C, ldc);
}

// ============================================================================
// sgemv: y = alpha * A @ x + beta * y
// ============================================================================

[[maybe_unused]] static void sgemv(
    int64_t M, int64_t N,
    float alpha,
    const float* __restrict A, int64_t lda,
    const float* __restrict x,
    float beta,
    float* __restrict y
) {
    constexpr int W = VecF::width;
    int64_t i = 0;

    // 4-row unrolled
    for (; i + 4 <= M; i += 4) {
        VecF s0 = VecF::zero(), s1 = VecF::zero();
        VecF s2 = VecF::zero(), s3 = VecF::zero();
        const float* a0 = A + (i+0)*lda;
        const float* a1 = A + (i+1)*lda;
        const float* a2 = A + (i+2)*lda;
        const float* a3 = A + (i+3)*lda;
        int64_t j = 0;
        for (; j + W <= N; j += W) {
            VecF xv = VecF::load(x + j);
            s0 = VecF::fmadd(VecF::load(a0+j), xv, s0);
            s1 = VecF::fmadd(VecF::load(a1+j), xv, s1);
            s2 = VecF::fmadd(VecF::load(a2+j), xv, s2);
            s3 = VecF::fmadd(VecF::load(a3+j), xv, s3);
        }
        float r0=s0.hsum(), r1=s1.hsum(), r2=s2.hsum(), r3=s3.hsum();
        for (; j < N; ++j) {
            float xv = x[j];
            r0 += a0[j]*xv; r1 += a1[j]*xv;
            r2 += a2[j]*xv; r3 += a3[j]*xv;
        }
        if (beta == 0.0f) {
            y[i]=alpha*r0; y[i+1]=alpha*r1; y[i+2]=alpha*r2; y[i+3]=alpha*r3;
        } else {
            y[i]=alpha*r0+beta*y[i]; y[i+1]=alpha*r1+beta*y[i+1];
            y[i+2]=alpha*r2+beta*y[i+2]; y[i+3]=alpha*r3+beta*y[i+3];
        }
    }

    for (; i < M; ++i) {
        VecF s = VecF::zero();
        const float* ai = A + i*lda;
        int64_t j = 0;
        for (; j + W <= N; j += W)
            s = VecF::fmadd(VecF::load(ai+j), VecF::load(x+j), s);
        float r = s.hsum();
        for (; j < N; ++j) r += ai[j] * x[j];
        y[i] = (beta == 0.0f) ? alpha*r : alpha*r + beta*y[i];
    }
}

// ============================================================================
// sdot: dot product
// ============================================================================

[[maybe_unused]] static float sdot(int64_t N, const float* __restrict x, const float* __restrict y) {
    return vec_dot(N, x, y);
}

// ============================================================================
// saxpy: y = alpha * x + y
// ============================================================================

[[maybe_unused]] static void saxpy(int64_t N, float alpha, const float* __restrict x, float* __restrict y) {
    constexpr int W = VecF::width;
    VecF va = VecF::broadcast(alpha);
    int64_t i = 0;
    for (; i + W <= N; i += W)
        VecF::fmadd(va, VecF::load(x+i), VecF::load(y+i)).store(y+i);
    for (; i < N; ++i)
        y[i] += alpha * x[i];
}

} // namespace blas
} // namespace tuda
} // namespace native
} // namespace at
