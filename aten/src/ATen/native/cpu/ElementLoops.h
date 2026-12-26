#pragma once

// ============================================================================
// map_elements: out[i] = fn(a[i], b[i], ...) with broadcasting, any strides, threads
// ============================================================================
// Every element-wise operator without a hand-written SIMD kernel goes through this loop.
// Broadcast dimensions get stride 0, dimensions are ordered by the output stride and merged
// where all operands allow it, and the innermost run is instantiated separately for each mix
// of dense and constant operands, so the compiler vectorizes the common cases ([N,C] + [C],
// [N,C,H,W] * [1,C,1,1], x + scalar). `out` may be one of the inputs (in-place operators);
// otherwise it must not overlap them.
//
//     map_elements<float, float, float>(result, kCheapGrain, [](float x, float y) { return x * y; }, a, b);

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/native/cpu/StridedCopy.h"
#include "c10/util/ThreadPool.h"

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <vector>
#include <utility>

#include "aten/src/ATen/native/cpu/tuda/FastMath.h"   // PT_IVDEP

namespace at {
namespace native {
namespace detail {

// Elements below which an operator stays on the calling thread.
constexpr int64_t kCheapGrain = 32768;   // arithmetic, comparisons
constexpr int64_t kCostlyGrain = 2048;   // libm calls

constexpr int kMaxLoopDims = 64;

template <int K>   // operand 0 is the output
struct LoopNest {
    int ndim = 0;
    int64_t total = 1;
    int64_t size[kMaxLoopDims];
    int64_t stride[K][kMaxLoopDims];

    LoopNest(const Tensor& out, const Tensor (&in)[K - 1]) {
        const int64_t nd = out.dim();
        PT_CHECK_MSG(nd <= kMaxLoopDims, "tensors with more than 64 dimensions are not supported");
        for (int64_t d = 0; d < nd; ++d) {
            const int64_t n = out.size(d);
            total *= n;
            if (n == 1) continue;
            size[ndim] = n;
            stride[0][ndim] = out.stride(d);
            for (int k = 1; k < K; ++k) {
                const Tensor& t = in[k - 1];
                const int64_t td = d - (nd - t.dim());
                stride[k][ndim] = td < 0 || t.size(td) == 1 ? 0 : t.stride(td);
            }
            ++ndim;
        }
        // Order by output stride (insertion sort: already ordered for a dense output).
        for (int i = 1; i < ndim; ++i) {
            for (int j = i; j > 0 && stride[0][j - 1] < stride[0][j]; --j) swap_dims(j - 1, j);
        }
        int last = 0;
        for (int d = 1; d < ndim; ++d) {
            bool merge = true;
            for (int k = 0; k < K; ++k) merge = merge && stride[k][last] == stride[k][d] * size[d];
            if (merge) {
                size[last] *= size[d];
                for (int k = 0; k < K; ++k) stride[k][last] = stride[k][d];
            } else {
                ++last;
                size[last] = size[d];
                for (int k = 0; k < K; ++k) stride[k][last] = stride[k][d];
            }
        }
        if (ndim > 0) {
            ndim = last + 1;
        } else {
            ndim = 1;
            size[0] = 1;
            for (int k = 0; k < K; ++k) stride[k][0] = 0;
        }
    }

    void swap_dims(int a, int b) {
        std::swap(size[a], size[b]);
        for (int k = 0; k < K; ++k) std::swap(stride[k][a], stride[k][b]);
    }
};

// The output may be the very same array as an input (element i is read before it is written) but
// never overlaps one partially. LCC pipelines the loop only with __restrict, not with ivdep alone.
template <bool... Constant, typename Out, typename Fn, size_t... I, typename... In>
inline void dense_loop(Out* __restrict out, int64_t n, Fn fn, std::index_sequence<I...>, const In* __restrict... in) {
    const std::tuple<In...> first(*in...);
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) {
        out[i] = static_cast<Out>(fn((Constant ? std::get<I>(first) : in[Constant ? 0 : i])...));
    }
}

template <bool... Constant, typename Out, typename Fn, typename... In, size_t... I>
inline void dense_run(Out* out, int64_t n, Fn& fn, const std::tuple<const In*...>& in, std::index_sequence<I...> seq) {
    dense_loop<Constant...>(out, n, fn, seq, std::get<I>(in)...);
}

// Picks the dense_run instantiation; returns false when an operand is neither dense nor constant.
template <bool... Constant, typename Out, typename Fn, typename... In>
inline bool select_run(Out* out, int64_t n, Fn& fn, const std::tuple<const In*...>& in, const int64_t* step) {
    constexpr size_t known = sizeof...(Constant);
    if constexpr (known == sizeof...(In)) {
        dense_run<Constant...>(out, n, fn, in, std::index_sequence_for<In...>());
        return true;
    } else {
        if (step[known] == 1) return select_run<Constant..., false>(out, n, fn, in, step);
        if (step[known] == 0) return select_run<Constant..., true>(out, n, fn, in, step);
        return false;
    }
}

template <typename Out, typename Fn, typename... In, size_t... I>
inline void element_run(Out* out, int64_t out_step, int64_t n, Fn& fn, const std::tuple<const In*...>& in,
                        const int64_t* step, std::index_sequence<I...>) {
    if (out_step == 1 && select_run<>(out, n, fn, in, step)) return;
    for (int64_t i = 0; i < n; ++i) {
        out[i * out_step] = static_cast<Out>(fn(std::get<I>(in)[i * step[I]]...));
    }
}

// A large input stored in another order than a dense output (x.t() + y) is repacked first:
// the tiled copy costs far less than a cache miss per element.
inline Tensor repack_if_scattered(const Tensor& t, const Tensor& out) {
    if (t.numel() < 4096 || t.numel() != out.numel() || t.is_contiguous() || !out.is_contiguous()) return t;
    for (int64_t d = t.dim() - 1; d >= 0; --d) {
        if (t.size(d) != 1) return t.stride(d) == 1 ? t : t.contiguous();
    }
    return t;
}

template <typename Out, typename... In, typename Fn, size_t... I>
void map_elements_impl(Tensor& out, int64_t grain, Fn& fn, const Tensor (&in)[sizeof...(In)],
                       std::index_sequence<I...> seq) {
    static constexpr int K = static_cast<int>(sizeof...(In)) + 1;   // static: MSVC needs it for the arrays in the lambda
    if (out.numel() == 0) return;
    const LoopNest<K> nest(out, in);
    Out* const out0 = static_cast<Out*>(out.data_ptr());
    const std::tuple<const In*...> in0(static_cast<const In*>(in[I].data_ptr())...);

    auto run = [&](int64_t begin, int64_t end) {
        const int inner = nest.ndim - 1;
        const int64_t inner_size = nest.size[inner];
        int64_t step[K - 1];
        for (int k = 1; k < K; ++k) step[k - 1] = nest.stride[k][inner];
        // Position of element `begin`.
        int64_t at[kMaxLoopDims];
        int64_t offset[K] = {};
        int64_t rest = begin / inner_size;
        for (int d = inner - 1; d >= 0; --d) {
            at[d] = rest % nest.size[d];
            rest /= nest.size[d];
            for (int k = 0; k < K; ++k) offset[k] += at[d] * nest.stride[k][d];
        }
        int64_t skip = begin % inner_size;
        for (int64_t pos = begin; pos < end;) {
            const int64_t n = std::min(inner_size - skip, end - pos);
            const std::tuple<const In*...> p((std::get<I>(in0) + offset[I + 1] + skip * step[I])...);
            element_run(out0 + offset[0] + skip * nest.stride[0][inner], nest.stride[0][inner], n, fn, p, step, seq);
            pos += n;
            skip = 0;
            for (int d = inner - 1; d >= 0; --d) {
                for (int k = 0; k < K; ++k) offset[k] += nest.stride[k][d];
                if (++at[d] < nest.size[d]) break;
                for (int k = 0; k < K; ++k) offset[k] -= nest.stride[k][d] * nest.size[d];
                at[d] = 0;
            }
        }
    };
    if (nest.total <= grain) {
        run(0, nest.total);
    } else {
        c10::get_thread_pool().parallel_for(0, nest.total, run, /*min_grain=*/1);
    }
}

template <typename Out, typename... In, typename Fn, typename... Tensors>
void map_elements(Tensor& out, int64_t grain, Fn fn, const Tensors&... inputs) {
    static_assert(sizeof...(In) == sizeof...(Tensors), "one element type per input");
    const Tensor held[] = {repack_if_scattered(inputs, out)...};
    map_elements_impl<Out, In...>(out, grain, fn, held, std::index_sequence_for<In...>());
}

// f(begin, end) over independent units of `work` elementary operations each.
template <typename F>
void parallel_units(int64_t units, int64_t work, F f) {
    if (units <= 0) return;
    if (units == 1 || units * work <= kCheapGrain) f(0, units);
    else c10::get_thread_pool().parallel_for(0, units, f, std::max<int64_t>(1, kCostlyGrain / std::max<int64_t>(1, work)));
}

// f(begin, end, into) adds its share of `units` to into[0, size). Shares are fixed (at most eight,
// each with a private buffer) and summed in order, so the result does not depend on the thread count.
template <typename F>
void parallel_accumulate(int64_t units, int64_t work, float* total, int64_t size, F f) {
    if (units <= 0) return;
    const int64_t shares = units * work <= kCheapGrain || size > (int64_t(1) << 21) ? 1 : std::min<int64_t>(units, 8);
    if (shares == 1) { f(int64_t(0), units, total); return; }
    std::vector<float> own(static_cast<size_t>(size * (shares - 1)), 0.0f);
    c10::get_thread_pool().parallel_for(0, shares, [&](int64_t begin, int64_t end) {
        for (int64_t s = begin; s < end; ++s) {
            f(units * s / shares, units * (s + 1) / shares, s ? own.data() + (s - 1) * size : total);
        }
    }, /*min_grain=*/1);
    for (int64_t s = 1; s < shares; ++s) {
        const float* from = own.data() + (s - 1) * size;
        PT_IVDEP
        for (int64_t i = 0; i < size; ++i) total[i] += from[i];
    }
}

}  // namespace detail
}  // namespace native
}  // namespace at
