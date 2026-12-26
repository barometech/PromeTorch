#pragma once

// ============================================================================
// Singular value decomposition: one-sided Jacobi (Hestenes)
// ============================================================================
// Pairs of columns are rotated until all are orthogonal; their norms are the singular values.
// Works on A itself (A^T A would square the condition number and lose the small singular values),
// in double precision. Pairs come in rounds of disjoint pairs, so a round runs in parallel and the
// result does not depend on the number of threads.

#include "aten/src/ATen/native/cpu/ReduceLoops.h"

#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace at {
namespace native {
namespace detail {

inline double dot_run(const double* a, const double* b, int64_t n) {
    return fold_map<double>(n, 0.0, [=](int64_t i) { return a[i] * b[i]; }, [](double s, double v) { return s + v; });
}

inline void rotate_rows(double* a, double* b, int64_t n, double c, double s) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        a[i] = c * x - s * y;
        b[i] = s * x + c * y;
    }
}

// Rows [0, have) of q [want, len] are orthonormal; adds the missing ones.
inline void complete_basis(double* q, int64_t have, int64_t want, int64_t len) {
    std::vector<double> left(static_cast<size_t>(len), 1.0);   // squared distance of e_i to the span
    for (int64_t r = 0; r < have; ++r) {
        for (int64_t i = 0; i < len; ++i) left[static_cast<size_t>(i)] -= q[r * len + i] * q[r * len + i];
    }
    for (int64_t r = have; r < want; ++r) {
        const int64_t at = std::max_element(left.begin(), left.end()) - left.begin();
        double* v = q + r * len;
        std::fill(v, v + len, 0.0);
        v[at] = 1.0;
        for (int pass = 0; pass < 2; ++pass) {   // the second pass removes the rounding of the first
            for (int64_t p = 0; p < r; ++p) {
                const double d = dot_run(q + p * len, v, len);
                for (int64_t i = 0; i < len; ++i) v[i] -= d * q[p * len + i];
            }
        }
        const double inv = 1.0 / std::sqrt(dot_run(v, v, len));
        for (int64_t i = 0; i < len; ++i) {
            v[i] *= inv;
            left[static_cast<size_t>(i)] -= v[i] * v[i];
        }
    }
}

// w: n rows of length m >= n, the columns of A. On return w holds left singular vectors [rows, m]
// (rows = n, or m when `full`, then w must have room), v right ones [n, n], both by rows, and
// sigma the values in descending order.
inline void jacobi_svd(std::vector<double>& w, std::vector<double>& v, std::vector<double>& sigma, int64_t n, int64_t m, bool full) {
    v.assign(static_cast<size_t>(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) v[static_cast<size_t>(i * n + i)] = 1.0;
    sigma.assign(static_cast<size_t>(n), 0.0);
    if (n == 0) return;
    const int64_t seats = n + n % 2, rounds = seats - 1;
    std::vector<int64_t> seat(static_cast<size_t>(seats));   // circle method; seat n stays empty for odd n
    std::iota(seat.begin(), seat.end(), int64_t(0));
    const double eps = std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(m));
    // Columns below this norm are rounding noise of the largest one: they count as zero.
    double largest = 0.0;
    for (int64_t i = 0; i < n; ++i) largest = std::max(largest, dot_run(&w[static_cast<size_t>(i * m)], &w[static_cast<size_t>(i * m)], m));
    PT_CHECK_MSG(std::isfinite(largest), "svd: the input contains non-finite values");
    const double noise = largest * static_cast<double>(n) * 1e-32;
    for (int sweep = 0; sweep < 60; ++sweep) {
        std::atomic<bool> rotated{false};
        for (int64_t round = 0; round < rounds; ++round) {
            parallel_units(seats / 2, 4 * (m + n), [&](int64_t begin, int64_t end) {
                for (int64_t u = begin; u < end; ++u) {
                    const int64_t p = std::min(seat[static_cast<size_t>(u)], seat[static_cast<size_t>(seats - 1 - u)]);
                    const int64_t q = std::max(seat[static_cast<size_t>(u)], seat[static_cast<size_t>(seats - 1 - u)]);
                    if (q >= n) continue;
                    double *a = &w[static_cast<size_t>(p * m)], *b = &w[static_cast<size_t>(q * m)];
                    const double aa = dot_run(a, a, m), bb = dot_run(b, b, m), ab = dot_run(a, b, m);
                    if (aa <= noise || bb <= noise || std::abs(ab) <= eps * std::sqrt(aa) * std::sqrt(bb)) continue;
                    rotated.store(true, std::memory_order_relaxed);
                    const double tau = (bb - aa) / (2.0 * ab);
                    const double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                    const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                    rotate_rows(a, b, m, c, s);
                    rotate_rows(&v[static_cast<size_t>(p * n)], &v[static_cast<size_t>(q * n)], n, c, s);
                }
            });
            std::rotate(seat.begin() + 1, seat.end() - 1, seat.end());
        }
        if (!rotated.load()) break;
    }
    std::vector<double> norm(static_cast<size_t>(n));
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), int64_t(0));
    for (int64_t i = 0; i < n; ++i) norm[static_cast<size_t>(i)] = std::sqrt(dot_run(&w[static_cast<size_t>(i * m)], &w[static_cast<size_t>(i * m)], m));
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return norm[static_cast<size_t>(a)] > norm[static_cast<size_t>(b)]; });
    std::vector<double> left(static_cast<size_t>((full ? m : n) * m)), right(v.size());
    int64_t rank = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t from = order[static_cast<size_t>(i)];
        const double s = norm[static_cast<size_t>(from)];
        sigma[static_cast<size_t>(i)] = s;
        std::copy_n(&v[static_cast<size_t>(from * n)], n, &right[static_cast<size_t>(i * n)]);
        if (s * s <= noise || s == 0.0) continue;
        for (int64_t j = 0; j < m; ++j) left[static_cast<size_t>(i * m + j)] = w[static_cast<size_t>(from * m + j)] / s;
        rank = i + 1;
    }
    complete_basis(left.data(), rank, full ? m : n, m);   // zero singular values leave the choice free
    w.swap(left);
    v.swap(right);
}

}  // namespace detail
}  // namespace native
}  // namespace at
