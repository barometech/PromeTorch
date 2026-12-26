#pragma once

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/cpu/ReduceLoops.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

namespace at {
namespace native {
PT_OPS_API Tensor select(const Tensor& self, int64_t dim, int64_t index);
PT_OPS_API Tensor narrow(const Tensor& self, int64_t dim, int64_t start, int64_t length);
PT_OPS_API Tensor slice(const Tensor& self, int64_t dim, int64_t start, int64_t end, int64_t step = 1);
PT_OPS_API Tensor index(const Tensor& self, int64_t index);

// ============================================================================
// Index Select - Select specific indices along a dimension
// ============================================================================

namespace detail {

// Walks `index` in runs along its last dimension: run(pos, n, a, b) gets the position of the run in
// the (contiguous) index and the matching offsets under the strides sa / sb, `dim` excluded.
template <typename Run>
void for_index_runs(const Tensor& index, int64_t dim, c10::IntArrayRef sa, c10::IntArrayRef sb, bool parallel, Run run) {
    const int64_t last = index.dim() - 1, n = index.size(last);
    if (index.numel() == 0) return;
    const int64_t runs = index.numel() / n;
    auto walk = [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            int64_t rest = r, a = 0, b = 0;
            for (int64_t d = last - 1; d >= 0; --d) {
                const int64_t at = rest % index.size(d);
                rest /= index.size(d);
                if (d != dim) a += at * sa[d];
                b += at * sb[d];
            }
            run(r * n, n, a, b);
        }
    };
    if (!parallel || index.numel() < kCostlyGrain) walk(0, runs);
    else c10::get_thread_pool().parallel_for(0, runs, walk, /*min_grain=*/1);
}

// put(self[..., index[i], ...], src[i]) for every element of index, in order. Rows can go to
// different threads when `dim` is the last dimension (they never meet in self).
template <typename T, typename Put>
void scatter_loop(const char* op, Tensor& self, int64_t dim, const Tensor& index_c, const Tensor& src, Put put) {
    T* const dst = self.mutable_data_ptr<T>();
    const T* const from = src.data_ptr<T>();
    const int64_t* const idx = index_c.data_ptr<int64_t>();
    const int64_t last = self.dim() - 1, size = self.size(dim), along = self.stride(dim);
    const int64_t da = last == dim ? 0 : self.stride(last), db = src.stride(last);
    for_index_runs(index_c, dim, self.strides(), src.strides(), last == dim, [&](int64_t pos, int64_t n, int64_t a, int64_t b) {
        for (int64_t j = 0; j < n; ++j) {
            const int64_t i = idx[pos + j];
            PT_CHECK_MSG(i >= 0 && i < size, op, ": index out of bounds");
            put(dst[a + i * along + j * da], from[b + j * db]);
        }
    });
}

}  // namespace detail
PT_OPS_API Tensor index_select(const Tensor& self, int64_t dim, const Tensor& index);
PT_OPS_API Tensor masked_select(const Tensor& self, const Tensor& mask);
PT_OPS_API Tensor& masked_fill_(Tensor& self, const Tensor& mask, Scalar value);
PT_OPS_API Tensor masked_fill(const Tensor& self, const Tensor& mask, Scalar value);
PT_OPS_API Tensor where(const Tensor& condition, const Tensor& self, const Tensor& other);
namespace detail {
// Appends the coordinates of the nonzero elements of one innermost run; returns the new row count.
// `prefix` holds the outer coordinates. Everything is by value so that the stores into `out` do not
// force reloads.
template <typename T>
inline int64_t nonzero_run(const T* data, int64_t len, const int64_t* prefix, int64_t ndim,
                           int64_t* out, int64_t found, int64_t count) {
    if (ndim == 2) {
        const int64_t row = prefix[0];
        for (int64_t j = 0; j < len && found < count; ++j) {
            out[2 * found] = row;
            out[2 * found + 1] = j;
            found += data[j] != static_cast<T>(0);
        }
        return found;
    }
    const int64_t last = ndim - 1;
    for (int64_t j = 0; j < len && found < count; ++j) {
        int64_t* row = out + found * ndim;
        for (int64_t d = 0; d < last; ++d) row[d] = prefix[d];
        if (ndim) row[last] = j;
        found += data[j] != static_cast<T>(0);
    }
    return found;
}
}  // namespace detail
PT_OPS_API Tensor nonzero(const Tensor& self);
PT_OPS_API Tensor gather(const Tensor& self, int64_t dim, const Tensor& index);
PT_OPS_API void check_and_prepare_scatter(const char* op, const Tensor& self, int64_t dim,
                                      const Tensor& index, const Tensor& src,
                                      Tensor& index_c);
PT_OPS_API Tensor& scatter_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src);
PT_OPS_API Tensor scatter(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src);
PT_OPS_API Tensor& scatter_add_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src);
PT_OPS_API Tensor index_with_tensor(const Tensor& self, int64_t dim, const Tensor& index);
PT_OPS_API Tensor& index_put_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& values);
PT_OPS_API Tensor boolean_index(const Tensor& self, const Tensor& mask);
PT_OPS_API Tensor& boolean_index_put_(Tensor& self, const Tensor& mask, const Tensor& values);
PT_OPS_API Tensor& scatter_reduce_(Tensor& self, int64_t dim, const Tensor& index,
                                const Tensor& src, const std::string& reduce);
PT_OPS_API Tensor searchsorted(const Tensor& sorted_sequence, const Tensor& values, bool right = false);

} // namespace native
} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/IndexOps-inl.h"
#endif
