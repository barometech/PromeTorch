#pragma once
// ============================================================================
// PlainLoops.h — single-threaded float32 kernels for compilers that schedule plain loops best
// ============================================================================
// Used where there are no AVX2/NEON kernels (E2K, NMC4, scalar). LCC software-pipelines these over
// all FPUs, but only with __restrict: `#pragma ivdep` alone leaves add at 2.3 ns/element on Elbrus
// E2S, __restrict brings it to 0.35. Output may be the very same array as an input: element i is
// read before it is written and no other element depends on it. Partial overlap is not allowed.
// ============================================================================

#include <cmath>
#include <cstdint>
#include <limits>

#include "aten/src/ATen/native/cpu/tuda/FastMath.h"

namespace at {
namespace native {
namespace tuda {
namespace plain {

template <typename Op>
inline void map1(const float* __restrict in, float* __restrict out, int64_t n, Op op) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) out[i] = op(in[i]);
}

template <typename Op>
inline void map2(const float* __restrict a, const float* __restrict b, float* __restrict out, int64_t n, Op op) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) out[i] = op(a[i], b[i]);
}

// y[i] = op(y[i], b[i])
template <typename Op>
inline void update(float* __restrict y, const float* __restrict b, int64_t n, Op op) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) y[i] = op(y[i], b[i]);
}

inline void scale(float* __restrict data, float s, int64_t n) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) data[i] = data[i] * s;
}

inline void axpy(float* __restrict y, float a, const float* __restrict x, int64_t n) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) y[i] = y[i] + a * x[i];
}

inline void add_to(float* __restrict y, const float* __restrict x, int64_t n) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) y[i] = y[i] + x[i];
}

// Eight running sums: a single one makes every element wait for the previous addition.
inline float sum(const float* __restrict a, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i];     s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3];
        s4 += a[i + 4]; s5 += a[i + 5]; s6 += a[i + 6]; s7 += a[i + 7];
    }
    for (; i < n; ++i) s0 += a[i];
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

inline float dot(const float* __restrict a, const float* __restrict b, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i] * b[i];         s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4]; s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6]; s7 += a[i + 7] * b[i + 7];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

// sum of (a[i] - mean)^2
inline float sum_sq_dev(const float* __restrict a, float mean, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float d0 = a[i] - mean, d1 = a[i + 1] - mean, d2 = a[i + 2] - mean, d3 = a[i + 3] - mean;
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
    }
    for (; i < n; ++i) { const float d = a[i] - mean; s0 += d * d; }
    return (s0 + s1) + (s2 + s3);
}

// Largest element; NaN if there is one.
inline float max(const float* __restrict a, int64_t n) {
    float m0 = a[0], m1 = m0, m2 = m0, m3 = m0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        m0 = a[i] > m0 ? a[i] : m0;         m1 = a[i + 1] > m1 ? a[i + 1] : m1;
        m2 = a[i + 2] > m2 ? a[i + 2] : m2; m3 = a[i + 3] > m3 ? a[i + 3] : m3;
    }
    for (; i < n; ++i) m0 = a[i] > m0 ? a[i] : m0;
    int bad = 0;
    for (i = 0; i < n; ++i) bad |= a[i] != a[i];
    if (bad) return std::numeric_limits<float>::quiet_NaN();
    m0 = m1 > m0 ? m1 : m0;
    m2 = m3 > m2 ? m3 : m2;
    return m2 > m0 ? m2 : m0;
}

inline void sgd_step(float* __restrict p, const float* __restrict g, int64_t n, float lr, float wd) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) p[i] = p[i] - lr * (g[i] + wd * p[i]);
}

inline void sgd_momentum_step(float* __restrict p, const float* __restrict g, float* __restrict buf, int64_t n,
                              float lr, float momentum, float dampening, float wd, bool nesterov) {
    const float cg = 1.0f - dampening;
    if (nesterov) {
        PT_IVDEP
        for (int64_t i = 0; i < n; ++i) {
            const float gi = g[i] + wd * p[i], b = momentum * buf[i] + cg * gi;
            buf[i] = b;
            p[i] = p[i] - lr * (gi + momentum * b);
        }
    } else {
        PT_IVDEP
        for (int64_t i = 0; i < n; ++i) {
            const float b = momentum * buf[i] + cg * (g[i] + wd * p[i]);
            buf[i] = b;
            p[i] = p[i] - lr * b;
        }
    }
}

// p = p * decay - step * m / (sqrt(v) * inv_sqrt_bc2 + eps), with L2 weight decay wd in the gradient
inline void adam_step(float* __restrict p, const float* __restrict g, float* __restrict m, float* __restrict v,
                      int64_t n, float step, float beta1, float beta2, float eps, float inv_sqrt_bc2, float wd, float decay) {
    const float c1 = 1.0f - beta1, c2 = 1.0f - beta2;
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) {
        const float gi = g[i] + wd * p[i];
        const float mi = beta1 * m[i] + c1 * gi;
        const float vi = beta2 * v[i] + c2 * gi * gi;
        m[i] = mi;
        v[i] = vi;
        p[i] = p[i] * decay - step * mi / (std::sqrt(vi) * inv_sqrt_bc2 + eps);
    }
}

}  // namespace plain
}  // namespace tuda
}  // namespace native
}  // namespace at
