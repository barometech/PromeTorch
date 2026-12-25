#pragma once

// Softmax and log-softmax along one dimension of a [outer, n, inner] block, float and double.

#include "aten/src/ATen/native/cpu/ReduceLoops.h"
#include "aten/src/ATen/native/cpu/VecMath.h"

namespace at {
namespace native {
namespace detail {

template <bool Log, typename T>
void softmax_dim(const T* in, T* out, const DimBlock& b) {
    auto larger = [](T a, T v) { return max_improves(v, a) ? v : a; };
    for_dim_blocks(b, [&](int64_t o, int64_t j0, int64_t j1) {
        const T* x = in + o * b.n * b.inner + j0;
        T* y = out + o * b.n * b.inner + j0;
        if (b.inner == 1) {
            const T m = fold_run<T>(x, b.n, x[0], larger);
            PT_IVDEP
            for (int64_t r = 0; r < b.n; ++r) y[r] = vmath::exp(x[r] - m);
            const T s = fold_run<T>(y, b.n, T(0), [](T a, T v) { return a + v; });
            if (Log) {
                const T shift = m + std::log(s);
                for (int64_t r = 0; r < b.n; ++r) y[r] = x[r] - shift;
            } else {
                const T scale = T(1) / s;
                for (int64_t r = 0; r < b.n; ++r) y[r] *= scale;
            }
            return;
        }
        const int64_t w = j1 - j0;
        T m[kInnerBlock], s[kInnerBlock];
        std::copy(x, x + w, m);
        for (int64_t r = 1; r < b.n; ++r) {
            const T* row = x + r * b.inner;
            PT_IVDEP
            for (int64_t j = 0; j < w; ++j) m[j] = max_improves(row[j], m[j]) ? row[j] : m[j];
        }
        std::fill(s, s + w, T(0));
        for (int64_t r = 0; r < b.n; ++r) {
            const T* row = x + r * b.inner;
            T* to = y + r * b.inner;
            PT_IVDEP
            for (int64_t j = 0; j < w; ++j) { to[j] = vmath::exp(row[j] - m[j]); s[j] += to[j]; }
        }
        for (int64_t j = 0; j < w; ++j) s[j] = Log ? m[j] + std::log(s[j]) : T(1) / s[j];
        for (int64_t r = 0; r < b.n; ++r) {
            const T* row = x + r * b.inner;
            T* to = y + r * b.inner;
            PT_IVDEP
            for (int64_t j = 0; j < w; ++j) to[j] = Log ? row[j] - s[j] : to[j] * s[j];
        }
    }, kCostlyGrain);
}

}  // namespace detail
}  // namespace native
}  // namespace at
