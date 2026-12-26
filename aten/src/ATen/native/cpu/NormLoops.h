#pragma once

// ============================================================================
// Normalization kernels: layer norm / group norm over dense runs, batch norm over channels
// ============================================================================

#include "aten/src/ATen/native/cpu/ReduceLoops.h"

#include <cmath>
#include <vector>

namespace at {
namespace native {
namespace detail {

struct RunStats { float mean, inv_std; };

inline RunStats run_stats(const float* p, int64_t n, double eps) {
    auto add = [](double a, double b) { return a + b; };
    const double mean = fold_run<double>(p, n, 0.0, add) / static_cast<double>(n);
    const double sq = fold_map<double>(n, 0.0, [&](int64_t i) { const double d = p[i] - mean; return d * d; }, add);
    return {static_cast<float>(mean), static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + eps))};
}

// Layer and group norm: every run of n values is normalized on its own. The affine parameters hold
// one value per `span` elements; run u uses the (u % sets)-th set of them.
struct RunNorm {
    int64_t runs, n, span, sets;
    double eps;
    int64_t params() const { return n / span; }
};

// Calls f(begin, count, g, b) over pieces of a run; g and b map an index of the piece to a parameter.
template <typename F>
void affine_pieces(const RunNorm& v, const float* gamma, const float* beta, F f) {
    if (v.span == 1 && gamma) {
        f(int64_t(0), v.n, [gamma](int64_t i) { return gamma[i]; }, [beta](int64_t i) { return beta[i]; });
    } else if (!gamma) {
        f(int64_t(0), v.n, [](int64_t) { return 1.0f; }, [](int64_t) { return 0.0f; });
    } else {
        for (int64_t q = 0; q < v.params(); ++q) {
            const float g = gamma[q], b = beta[q];
            f(q * v.span, v.span, [g](int64_t) { return g; }, [b](int64_t) { return b; });
        }
    }
}

inline void run_norm(const RunNorm& v, const float* in, const float* gamma, const float* beta, float* out) {
    std::vector<float> zeros;
    if (gamma && !beta) { zeros.assign(static_cast<size_t>(v.params() * v.sets), 0.0f); beta = zeros.data(); }
    parallel_units(v.runs, v.n, [&](int64_t begin, int64_t end) {
        for (int64_t u = begin; u < end; ++u) {
            const RunStats st = run_stats(in + u * v.n, v.n, v.eps);
            const int64_t at = (u % v.sets) * v.params();
            affine_pieces(v, gamma ? gamma + at : nullptr, gamma ? beta + at : nullptr,
                          [&](int64_t i0, int64_t count, auto g, auto b) {
                const float* p = in + u * v.n + i0;
                float* o = out + u * v.n + i0;
                PT_IVDEP_IN_LAMBDA
                for (int64_t i = 0; i < count; ++i) o[i] = (p[i] - st.mean) * st.inv_std * g(i) + b(i);
            });
        }
    });
}

// gin: input gradient; gw / gb (both or neither): parameter gradients, sets * params() values, zeroed.
inline void run_norm_backward(const RunNorm& v, const float* in, const float* go, const float* gamma,
                              float* gin, float* gw, float* gb) {
    const int64_t size = gw ? v.sets * v.params() : 0;
    std::vector<float> acc(static_cast<size_t>(2 * size), 0.0f);
    const std::vector<float> no_beta(gamma ? static_cast<size_t>(v.params()) : 0, 0.0f);
    parallel_accumulate(v.runs, v.n, acc.data(), 2 * size, [&](int64_t begin, int64_t end, float* into) {
        for (int64_t u = begin; u < end; ++u) {
            const float* p = in + u * v.n;
            const float* d = go + u * v.n;
            float* o = gin + u * v.n;
            const RunStats st = run_stats(p, v.n, v.eps);
            const int64_t at = (u % v.sets) * v.params();
            double sum_dg = 0.0, sum_dgx = 0.0;
            auto add = [](double a, double b) { return a + b; };
            const float* gp = gamma ? gamma + at : nullptr;
            affine_pieces(v, gp, no_beta.data(), [&](int64_t i0, int64_t count, auto g, auto) {
                const float* x = p + i0;
                const float* y = d + i0;
                sum_dg += fold_map<double>(count, 0.0, [&](int64_t i) { return static_cast<double>(y[i] * g(i)); }, add);
                sum_dgx += fold_map<double>(count, 0.0, [&](int64_t i) {
                    return static_cast<double>(y[i] * g(i) * ((x[i] - st.mean) * st.inv_std)); }, add);
            });
            if (size) {
                float* w = into + at;
                float* b = into + size + at;
                if (v.span == 1) {
                    PT_IVDEP_IN_LAMBDA
                    for (int64_t i = 0; i < v.n; ++i) { w[i] += d[i] * ((p[i] - st.mean) * st.inv_std); b[i] += d[i]; }
                } else {
                    for (int64_t q = 0; q < v.params(); ++q) {
                        const float* x = p + q * v.span;
                        const float* y = d + q * v.span;
                        w[q] += static_cast<float>(fold_map<double>(v.span, 0.0, [&](int64_t i) {
                            return static_cast<double>(y[i] * ((x[i] - st.mean) * st.inv_std)); }, add));
                        b[q] += static_cast<float>(fold_run<double>(y, v.span, 0.0, add));
                    }
                }
            }
            const float mean_dg = static_cast<float>(sum_dg / static_cast<double>(v.n));
            const float mean_dgx = static_cast<float>(sum_dgx / static_cast<double>(v.n));
            affine_pieces(v, gp, no_beta.data(), [&](int64_t i0, int64_t count, auto g, auto) {
                const float* x = p + i0;
                const float* y = d + i0;
                float* to = o + i0;
                PT_IVDEP_IN_LAMBDA
                for (int64_t i = 0; i < count; ++i) {
                    to[i] = st.inv_std * (y[i] * g(i) - mean_dg - (x[i] - st.mean) * st.inv_std * mean_dgx);
                }
            });
        }
    });
    for (int64_t i = 0; i < size; ++i) { gw[i] += acc[static_cast<size_t>(i)]; gb[i] += acc[static_cast<size_t>(size + i)]; }
}

// Batch statistics per channel of x = [N, C, S]: mean and biased variance.
inline void channel_stats(const float* x, int64_t N, int64_t C, int64_t S, float* mean, float* var) {
    const double count = static_cast<double>(N * S);
    auto add = [](double a, double b) { return a + b; };
    parallel_units(C, N * S, [&](int64_t begin, int64_t end) {
        for (int64_t c = begin; c < end; ++c) {
            double sum = 0.0, sq = 0.0;
            for (int64_t n = 0; n < N; ++n) sum += fold_run<double>(x + (n * C + c) * S, S, 0.0, add);
            const double m = sum / count;
            for (int64_t n = 0; n < N; ++n) {
                const float* p = x + (n * C + c) * S;
                sq += fold_map<double>(S, 0.0, [&](int64_t i) { const double d = p[i] - m; return d * d; }, add);
            }
            mean[c] = static_cast<float>(m);
            var[c] = static_cast<float>(sq / count);
        }
    });
}

}  // namespace detail
}  // namespace native
}  // namespace at
