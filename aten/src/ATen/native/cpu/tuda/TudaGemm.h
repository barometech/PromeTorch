#pragma once

// ============================================================================
// Blocked, threaded GEMM for double: C += A * B with arbitrary row/column strides
// ============================================================================
// Same Goto scheme as TudaBLAS.h (packed panels, register-sized tiles). The tile is written with
// compiler vector types, so one source serves AVX2, AVX-512, NEON and E2K; other compilers fall
// back to plain arrays.

#include "c10/util/ThreadPool.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace at {
namespace native {
namespace tuda {
namespace blas {

namespace dgemm_impl {

constexpr int64_t MR = 6, NR = 8, KC = 256, MC = 96, NC = 4096;

inline void tile(int64_t K, const double* a, const double* b, double* out /*[MR][NR]*/) {
#if defined(__GNUC__) || defined(__clang__)
    typedef double V __attribute__((vector_size(32), aligned(8), may_alias));
#define PT_ROW(i) V c##i##0 = {0, 0, 0, 0}, c##i##1 = {0, 0, 0, 0};
    PT_ROW(0) PT_ROW(1) PT_ROW(2) PT_ROW(3) PT_ROW(4) PT_ROW(5)
#undef PT_ROW
    for (int64_t p = 0; p < K; ++p, a += MR, b += NR) {
        const V b0 = *reinterpret_cast<const V*>(b), b1 = *reinterpret_cast<const V*>(b + 4);
#define PT_ROW(i) c##i##0 += a[i] * b0; c##i##1 += a[i] * b1;
        PT_ROW(0) PT_ROW(1) PT_ROW(2) PT_ROW(3) PT_ROW(4) PT_ROW(5)
#undef PT_ROW
    }
#define PT_ROW(i) *reinterpret_cast<V*>(out + i * NR) = c##i##0; *reinterpret_cast<V*>(out + i * NR + 4) = c##i##1;
    PT_ROW(0) PT_ROW(1) PT_ROW(2) PT_ROW(3) PT_ROW(4) PT_ROW(5)
#undef PT_ROW
#else
    double c[MR][NR] = {};
    for (int64_t p = 0; p < K; ++p, a += MR, b += NR) {
        for (int64_t i = 0; i < MR; ++i) {
            const double v = a[i];
            for (int64_t j = 0; j < NR; ++j) c[i][j] += v * b[j];
        }
    }
    for (int64_t i = 0; i < MR; ++i) for (int64_t j = 0; j < NR; ++j) out[i * NR + j] = c[i][j];
#endif
}

// Packs `count` vectors of length k into interleaved groups of W, zero-padded.
template <int64_t W>
inline void pack(int64_t count, int64_t k, const double* src, int64_t step, int64_t along, double* dst) {
    for (int64_t i = 0; i < count; i += W, dst += W * k) {
        const int64_t w = std::min(W, count - i);
        for (int64_t p = 0; p < k; ++p) {
            for (int64_t ii = 0; ii < W; ++ii) dst[p * W + ii] = ii < w ? src[(i + ii) * step + p * along] : 0.0;
        }
    }
}

}  // namespace dgemm_impl

[[maybe_unused]] static void dgemm(int64_t M, int64_t K, int64_t N, const double* A, int64_t rsa, int64_t csa,
                                   const double* B, int64_t rsb, int64_t csb, double* C, int64_t ldc) {
    using namespace dgemm_impl;
    if (M <= 0 || K <= 0 || N <= 0) return;
    if (M * K * N <= 4096) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t p = 0; p < K; ++p) {
                const double v = A[i * rsa + p * csa];
                for (int64_t j = 0; j < N; ++j) C[i * ldc + j] += v * B[p * rsb + j * csb];
            }
        }
        return;
    }
    auto& pool = c10::get_thread_pool();
    const int64_t grain = M * K * N < 100000 ? INT64_MAX / 1024 : 1;
    std::vector<double> bp(static_cast<size_t>(std::min(K, KC) * ((std::min(N, NC) + NR - 1) / NR * NR)));
    for (int64_t jc = 0; jc < N; jc += NC) {
        const int64_t nc = std::min(NC, N - jc), panels = (nc + NR - 1) / NR;
        for (int64_t pc = 0; pc < K; pc += KC) {
            const int64_t kc = std::min(KC, K - pc);
            pool.parallel_for(0, panels, [&](int64_t b, int64_t e) {
                pack<NR>(std::min(e * NR, nc) - b * NR, kc, B + pc * rsb + (jc + b * NR) * csb, csb, rsb,
                         bp.data() + b * NR * kc);
            }, grain);
            // Tiles of C: row blocks, and column blocks as well when there are few rows.
            const int64_t row_step = std::max(MR, std::min(MC, (M / pool.num_threads() + MR - 1) / MR * MR));
            const int64_t rows = (M + row_step - 1) / row_step;
            const int64_t cols = rows >= pool.num_threads()
                ? 1 : std::max<int64_t>(1, std::min<int64_t>(panels / 4, pool.num_threads() / rows));
            const int64_t col_step = (panels + cols - 1) / cols;
            pool.parallel_for(0, rows * cols, [&](int64_t b, int64_t e) {
                std::vector<double> ap(static_cast<size_t>(row_step * kc));
                double t[MR * NR];
                for (int64_t u = b, packed = -1; u < e; ++u) {
                    // Units run over the columns of one row block before the next one.
                    const int64_t ic = (u / cols) * row_step, mc = std::min(row_step, M - ic);
                    if (packed != ic) { pack<MR>(mc, kc, A + ic * rsa + pc * csa, rsa, csa, ap.data()); packed = ic; }
                    const int64_t p1 = std::min(panels, (u % cols + 1) * col_step);
                    for (int64_t q = (u % cols) * col_step; q < p1; ++q) {
                        const int64_t jr = q * NR, nr = std::min(NR, nc - jr);
                        for (int64_t ir = 0; ir < mc; ir += MR) {
                            tile(kc, ap.data() + ir * kc, bp.data() + jr * kc, t);
                            const int64_t mr = std::min(MR, mc - ir);
                            double* c = C + (ic + ir) * ldc + jc + jr;
                            for (int64_t i = 0; i < mr; ++i) for (int64_t j = 0; j < nr; ++j) c[i * ldc + j] += t[i * NR + j];
                        }
                    }
                }
            }, grain);
        }
    }
}

}  // namespace blas
}  // namespace tuda
}  // namespace native
}  // namespace at
