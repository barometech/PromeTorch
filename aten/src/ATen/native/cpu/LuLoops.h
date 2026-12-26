#pragma once

// LU factorization with partial pivoting and the solves that use it. Blocked: almost all of the
// arithmetic is matrix multiplication.

#include "aten/src/ATen/native/cpu/ElementLoops.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"

#include <cmath>
#include <numeric>
#include <vector>

namespace at {
namespace native {
namespace detail {

constexpr int64_t kLuBlock = 32;

// C -= A @ B, all row-major with leading dimensions
inline void subtract_product(int64_t m, int64_t k, int64_t n, const float* a, int64_t lda, const float* b, int64_t ldb,
                             float* c, int64_t ldc) {
    if (m > 0 && k > 0 && n > 0) hot::sgemm(m, k, n, -1.0f, a, lda, b, ldb, 1.0f, c, ldc);
}
inline void subtract_product(int64_t m, int64_t k, int64_t n, const double* a, int64_t lda, const double* b, int64_t ldb,
                             double* c, int64_t ldc) {
    if (m <= 0 || k <= 0 || n <= 0) return;
    std::vector<double> minus(static_cast<size_t>(m * k));
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < k; ++j) minus[static_cast<size_t>(i * k + j)] = -a[i * lda + j];
    }
    hot::dgemm(m, k, n, minus.data(), k, 1, b, ldb, 1, c, ldc);   // C += A @ B
}

template <typename T>
void subtract_row(T* to, const T* from, T factor, int64_t n) {
    PT_IVDEP
    for (int64_t j = 0; j < n; ++j) to[j] -= factor * from[j];
}

// In place: a = L (unit lower, below the diagonal) and U. Row i of the result came from row perm[i].
// Returns the sign of the permutation. An exactly zero pivot leaves its column alone, so U has a
// zero on the diagonal.
template <typename T>
int lu_factor(T* a, int64_t n, std::vector<int64_t>& perm) {
    perm.resize(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), int64_t(0));
    int sign = 1;
    for (int64_t k0 = 0; k0 < n; k0 += kLuBlock) {
        const int64_t k1 = std::min(n, k0 + kLuBlock);
        for (int64_t k = k0; k < k1; ++k) {
            int64_t p = k;
            for (int64_t i = k + 1; i < n; ++i) {
                if (std::abs(a[i * n + k]) > std::abs(a[p * n + k])) p = i;
            }
            if (p != k) {
                std::swap_ranges(a + k * n, a + (k + 1) * n, a + p * n);
                std::swap(perm[static_cast<size_t>(k)], perm[static_cast<size_t>(p)]);
                sign = -sign;
            }
            const T pivot = a[k * n + k];
            if (pivot == T(0)) continue;
            for (int64_t i = k + 1; i < n; ++i) {
                const T f = a[i * n + k] /= pivot;
                if (f != T(0)) subtract_row(a + i * n + k + 1, a + k * n + k + 1, f, k1 - k - 1);
            }
        }
        for (int64_t k = k0; k < k1; ++k) {
            for (int64_t i = k + 1; i < k1; ++i) subtract_row(a + i * n + k1, a + k * n + k1, a[i * n + k], n - k1);
        }
        subtract_product(n - k1, k1 - k0, n - k1, a + k1 * n + k0, n, a + k0 * n + k1, n, a + k1 * n + k1, n);
    }
    return sign;
}

// Solves L U x = b in place for the `rhs` columns of b (rows already permuted).
template <typename T>
void lu_solve(const T* a, int64_t n, T* b, int64_t rhs) {
    for (int64_t k0 = 0; k0 < n; k0 += kLuBlock) {
        const int64_t k1 = std::min(n, k0 + kLuBlock);
        for (int64_t k = k0; k < k1; ++k) {
            for (int64_t i = k + 1; i < k1; ++i) subtract_row(b + i * rhs, b + k * rhs, a[i * n + k], rhs);
        }
        subtract_product(n - k1, k1 - k0, rhs, a + k1 * n + k0, n, b + k0 * rhs, rhs, b + k1 * rhs, rhs);
    }
    for (int64_t k1 = n; k1 > 0;) {
        const int64_t k0 = (k1 - 1) / kLuBlock * kLuBlock;
        for (int64_t k = k1 - 1; k >= k0; --k) {
            const T inv = T(1) / a[k * n + k];
            for (int64_t j = 0; j < rhs; ++j) b[k * rhs + j] *= inv;
            for (int64_t i = k0; i < k; ++i) subtract_row(b + i * rhs, b + k * rhs, a[i * n + k], rhs);
        }
        subtract_product(k0, k1 - k0, rhs, a + k0, n, b + k0 * rhs, rhs, b, rhs);
        k1 = k0;
    }
}

}  // namespace detail
}  // namespace native
}  // namespace at
