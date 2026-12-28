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

// Four partial sums in a fixed order: the result does not depend on the thread count, and the
// compiler keeps them in one vector register.
inline double dot_short(const double* a, const double* b, int64_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

// jacobi_core: the Jacobi sweeps on n columns of length m (arguments as in jacobi_svd).
// Columns go in blocks of kSvdBlock. A sweep first orthogonalizes the pairs inside every block,
// then pairs of blocks in rounds (circle method over blocks): one thread takes a pair of blocks
// and rotates all its column pairs while they sit in cache. That is nb rounds per sweep instead of
// n - 1, so the threads meet n / kSvdBlock times less often. The squared column norms are kept and
// updated by the rotation (|a'|^2 = |a|^2 - t (a.b), |b'|^2 = |b|^2 + t (a.b)); a norm that drops
// below a quarter is recomputed, and all are recomputed at the start of every sweep. The order of
// the rotations depends only on n, never on the thread count.
inline void jacobi_core(std::vector<double>& w, std::vector<double>& v, std::vector<double>& sigma, int64_t n, int64_t m, bool full,
                        bool accumulate = true) {
    v.assign(static_cast<size_t>(n * n), 0.0);
    for (int64_t i = 0; i < n; ++i) v[static_cast<size_t>(i * n + i)] = 1.0;
    sigma.assign(static_cast<size_t>(n), 0.0);
    if (n == 0) return;
    // Small blocks keep many pairs per round for the threads; the size depends only on n.
    const int64_t kSvdBlock = n <= 64 ? 16 : std::max<int64_t>(4, std::min<int64_t>(16, (n + 31) / 32));
    const int64_t real_blocks = (n + kSvdBlock - 1) / kSvdBlock;
    const int64_t nb = real_blocks + real_blocks % 2, rounds = nb - 1;   // block nb - 1 is empty for odd counts
    std::vector<int64_t> seat(static_cast<size_t>(nb));
    std::iota(seat.begin(), seat.end(), int64_t(0));
    const double eps = std::numeric_limits<double>::epsilon() * std::sqrt(static_cast<double>(m));
    std::vector<double> sq(static_cast<size_t>(n));
    auto col = [&](int64_t i) { return &w[static_cast<size_t>(i * m)]; };
    auto refresh = [&](int64_t i) { sq[static_cast<size_t>(i)] = dot_short(col(i), col(i), m); };
    // Columns below this norm are rounding noise of the largest one: they count as zero.
    double largest = 0.0;
    for (int64_t i = 0; i < n; ++i) { refresh(i); largest = std::max(largest, sq[static_cast<size_t>(i)]); }
    PT_CHECK_MSG(std::isfinite(largest), "svd: the input contains non-finite values");
    const double noise = largest * static_cast<double>(n) * 1e-32;
    std::atomic<bool> rotated{false};
    auto pair = [&](int64_t p, int64_t q) {
        double *a = col(p), *b = col(q);
        const double aa = sq[static_cast<size_t>(p)], bb = sq[static_cast<size_t>(q)];
        if (aa <= noise || bb <= noise) return false;
        const double ab = dot_short(a, b, m);
        if (std::abs(ab) <= eps * std::sqrt(aa) * std::sqrt(bb)) return false;
        const double tau = (bb - aa) / (2.0 * ab);
        const double t = (tau >= 0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
        rotate_rows(a, b, m, c, s);
        if (accumulate) rotate_rows(&v[static_cast<size_t>(p * n)], &v[static_cast<size_t>(q * n)], n, c, s);
        const double na = aa - t * ab, nb2 = bb + t * ab;
        if (na < 0.25 * aa) refresh(p); else sq[static_cast<size_t>(p)] = na;
        if (nb2 < 0.25 * bb) refresh(q); else sq[static_cast<size_t>(q)] = nb2;
        return true;
    };
    auto block_begin = [&](int64_t blk) { return std::min(n, blk * kSvdBlock); };
    auto block_end = [&](int64_t blk) { return std::min(n, (blk + 1) * kSvdBlock); };
    const int64_t pair_work = 8 * m + (accumulate ? 6 * n : 0);
    for (int sweep = 0; sweep < 60; ++sweep) {
        rotated.store(false, std::memory_order_relaxed);
        if (sweep > 0) for (int64_t i = 0; i < n; ++i) refresh(i);
        parallel_units(real_blocks, kSvdBlock * kSvdBlock / 2 * pair_work, [&](int64_t begin, int64_t end) {
            bool any = false;
            for (int64_t blk = begin; blk < end; ++blk) {
                for (int64_t p = block_begin(blk); p < block_end(blk); ++p)
                    for (int64_t q = p + 1; q < block_end(blk); ++q) any = pair(p, q) || any;
            }
            if (any) rotated.store(true, std::memory_order_relaxed);
        });
        for (int64_t round = 0; round < rounds; ++round) {
            parallel_units(nb / 2, kSvdBlock * kSvdBlock * pair_work, [&](int64_t begin, int64_t end) {
                bool any = false;
                for (int64_t u = begin; u < end; ++u) {
                    const int64_t bp = std::min(seat[static_cast<size_t>(u)], seat[static_cast<size_t>(nb - 1 - u)]);
                    const int64_t bq = std::max(seat[static_cast<size_t>(u)], seat[static_cast<size_t>(nb - 1 - u)]);
                    for (int64_t p = block_begin(bp); p < block_end(bp); ++p)
                        for (int64_t q = block_begin(bq); q < block_end(bq); ++q) any = pair(p, q) || any;
                }
                if (any) rotated.store(true, std::memory_order_relaxed);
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

// w: n rows of length m >= n, the columns of A. On return w holds left singular vectors [rows, m]
// (rows = n, or m when `full`), v right ones [n, n], both by rows, and sigma the values in
// descending order.
//
// Preconditioned (Drmac, Veselic: "New fast and accurate Jacobi SVD algorithm", SIMAX 2008):
// Householder QR with column pivoting A P = Q R first, then the sweeps on R^T. R^T has its large
// entries ordered, so the sweeps converge in about half as many passes, and a tall A shrinks to
// n x n. With R^T = W S Z^T: A = (Q Z) S (P W)^T, so U = Q Z is orthonormal by construction,
// also for zero singular values.
inline void jacobi_svd(std::vector<double>& w, std::vector<double>& v, std::vector<double>& sigma, int64_t n, int64_t m, bool full,
                       bool single_precision = false) {
    if (n == 0) {
        jacobi_core(w, v, sigma, n, m, full);
        return;
    }
    for (double x : w) PT_CHECK_MSG(std::isfinite(x), "svd: the input contains non-finite values");
    auto col = [&](int64_t j) { return &w[static_cast<size_t>(j * m)]; };
    std::vector<int64_t> perm(static_cast<size_t>(n));
    std::iota(perm.begin(), perm.end(), int64_t(0));
    std::vector<double> norm2(static_cast<size_t>(n)), first2(static_cast<size_t>(n)), tau(static_cast<size_t>(n), 0.0);
    for (int64_t j = 0; j < n; ++j) norm2[static_cast<size_t>(j)] = first2[static_cast<size_t>(j)] = dot_short(col(j), col(j), m);
    for (int64_t k = 0; k < n; ++k) {
        const int64_t piv = std::max_element(norm2.begin() + k, norm2.end()) - norm2.begin();
        if (piv != k) {
            std::swap_ranges(col(k), col(k) + m, col(piv));
            std::swap(norm2[static_cast<size_t>(k)], norm2[static_cast<size_t>(piv)]);
            std::swap(first2[static_cast<size_t>(k)], first2[static_cast<size_t>(piv)]);
            std::swap(perm[static_cast<size_t>(k)], perm[static_cast<size_t>(piv)]);
        }
        double* x = col(k);
        const double tail2 = k + 1 < m ? dot_short(x + k + 1, x + k + 1, m - k - 1) : 0.0;
        if (tail2 == 0.0) continue;   // already zero below the diagonal: H_k = I
        const double alpha = x[k];
        const double beta = alpha >= 0 ? -std::sqrt(alpha * alpha + tail2) : std::sqrt(alpha * alpha + tail2);
        tau[static_cast<size_t>(k)] = (beta - alpha) / beta;
        const double scale = 1.0 / (alpha - beta);
        for (int64_t i = k + 1; i < m; ++i) x[i] *= scale;
        x[k] = beta;
        const double t = tau[static_cast<size_t>(k)];
        parallel_units(n - k - 1, 4 * (m - k), [&](int64_t begin, int64_t end) {
            for (int64_t j = k + 1 + begin; j < k + 1 + end; ++j) {
                double* y = col(j);
                const double d = t * (y[k] + (k + 1 < m ? dot_short(x + k + 1, y + k + 1, m - k - 1) : 0.0));
                y[k] -= d;
                PT_IVDEP_IN_LAMBDA   // MSVC: __pragma(loop) is refused inside a lambda
                for (int64_t i = k + 1; i < m; ++i) y[i] -= d * x[i];
                // Downdate the remaining norm; recompute it once cancellation ate most of it.
                double& r = norm2[static_cast<size_t>(j)];
                r -= y[k] * y[k];
                if (r <= 0.05 * first2[static_cast<size_t>(j)]) {
                    r = k + 1 < m ? dot_short(y + k + 1, y + k + 1, m - k - 1) : 0.0;
                    first2[static_cast<size_t>(j)] = r;
                }
            }
        });
    }
    // Columns of R^T are the rows of R: x_i[j] = R[i][j] = col(j)[i] for j >= i.
    std::vector<double> rt(static_cast<size_t>(n * n), 0.0), z;
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i; j < n; ++j) rt[static_cast<size_t>(i * n + j)] = col(j)[i];
    // For a float result Z (the rotations) is not accumulated when R is well conditioned: R^T Z = W S
    // gives it by one triangular solve (Drmac, Veselic), so the sweeps rotate two rows instead of
    // four. The error of Z is about eps_double * cond(R) <= 1e3 * 2e-16, far below float rounding;
    // a double result would lose those digits, so it always accumulates. The pivoted R has a
    // decreasing diagonal: |R_00| / |R_n-1,n-1| estimates the condition.
    const double r_first = std::abs(col(0)[0]), r_last = std::abs(col(n - 1)[n - 1]);
    const bool solve = single_precision && r_last > 0.0 && r_first <= 1e3 * r_last;
    jacobi_core(rt, z, sigma, n, n, false, !solve);   // rt: rows of W; z: rows of Z when accumulated
    if (solve) {
        z.assign(static_cast<size_t>(n * n), 0.0);
        parallel_units(n, n * n, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                const double s = sigma[static_cast<size_t>(i)];
                const double* wi = &rt[static_cast<size_t>(i * n)];
                double* zi = &z[static_cast<size_t>(i * n)];
                for (int64_t r = 0; r < n; ++r) {   // (R^T)[r][j] = R[j][r] = col(r)[j], j <= r
                    const double* cr = col(r);
                    zi[r] = (s * wi[r] - dot_short(cr, zi, r)) / cr[r];
                }
            }
        });
    }
    const int64_t rows = full ? m : n;
    std::vector<double> left(static_cast<size_t>(rows * m), 0.0);
    for (int64_t i = 0; i < n; ++i) std::copy_n(&z[static_cast<size_t>(i * n)], n, &left[static_cast<size_t>(i * m)]);
    for (int64_t i = n; i < rows; ++i) left[static_cast<size_t>(i * m + i)] = 1.0;
    // U rows = Q z_i (and Q e_i for the completion): apply H_{n-1}, ..., H_0.
    parallel_units(rows, 4 * m * n, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            double* y = &left[static_cast<size_t>(r * m)];
            for (int64_t k = n - 1; k >= 0; --k) {
                const double t = tau[static_cast<size_t>(k)];
                if (t == 0.0) continue;
                const double* x = col(k);
                const double d = t * (y[k] + (k + 1 < m ? dot_short(x + k + 1, y + k + 1, m - k - 1) : 0.0));
                y[k] -= d;
                PT_IVDEP_IN_LAMBDA
                for (int64_t i = k + 1; i < m; ++i) y[i] -= d * x[i];
            }
        }
    });
    // V rows = P w_i: (P w)[perm[k]] = w[k].
    std::vector<double> right(static_cast<size_t>(n * n));
    for (int64_t i = 0; i < n; ++i)
        for (int64_t k = 0; k < n; ++k) right[static_cast<size_t>(i * n + perm[static_cast<size_t>(k)])] = rt[static_cast<size_t>(i * n + k)];
    w.swap(left);
    v.swap(right);
}

}  // namespace detail
}  // namespace native
}  // namespace at
