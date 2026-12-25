#pragma once

#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/VectorizedOps.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <algorithm>
#include <numeric>

// Threading via c10::ThreadPool (hot_loops.cpp handles parallelism for float)
// Non-float fallback paths run serially.

namespace at {
namespace native {

// ============================================================================
// Reduction Operations
// ============================================================================

// A02: PyTorch accumulates integral reductions (sum/prod/cumsum/cumprod) in int64 and
// returns Int64. Accumulating in the input dtype overflowed silently (300 ones in uint8 summed
// to 44; int32 sums past 2^31 were signed-overflow UB). Unsigned arithmetic gives the same
// two's-complement wrap as PyTorch for int64 overflow without UB.
namespace detail {

// max/min treat NaN as the extreme value, like PyTorch: the first NaN wins and stays.
template<typename T> inline bool max_improves(T v, T best) { return !(v <= best) && best == best; }
template<typename T> inline bool min_improves(T v, T best) { return !(v >= best) && best == best; }
inline double nan_max(double a, double b) { return max_improves(b, a) ? b : a; }
inline double nan_min(double a, double b) { return min_improves(b, a) ? b : a; }
inline c10::ScalarType reduction_out_dtype(c10::ScalarType in) {
    return c10::isIntegralType(in, /*include_bool=*/true) ? c10::ScalarType::Long : in;
}
inline int64_t wrap_add(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline int64_t wrap_mul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

// A02: NaN-aware ordering for sort/argsort/topk. Plain `<`/`>` is not a strict weak ordering
// when NaN is present, which makes std::sort / std::partial_sort undefined behaviour
// (libstdc++'s unguarded insertion step may walk outside the range; at best the order is
// arbitrary). PyTorch orders NaN as the largest value: last when ascending, first when
// descending.
template <typename T>
inline bool sort_less(T a, T b) {
    if constexpr (std::is_floating_point<T>::value) {
        if (std::isnan(a)) return false;
        if (std::isnan(b)) return true;
    }
    return a < b;
}
template <typename T>
inline bool sort_greater(T a, T b) { return sort_less(b, a); }

// The NaN-aware comparator doubles the cost of topk (partial_sort) and adds ~6% to sort, so it
// is used only for slices that actually hold a NaN. This scan is an integer max over |bits|,
// which vectorizes (a bool-OR or early-exit loop does not) — ~8 us for 150k floats.
template <typename T>
inline bool slice_has_nan(const T* p, int64_t n, int64_t stride) {
    if constexpr (std::is_same<T, float>::value) {
        uint32_t m = 0;
        for (int64_t r = 0; r < n; ++r) {
            uint32_t b;
            std::memcpy(&b, p + r * stride, sizeof(b));
            m = std::max<uint32_t>(m, b & UINT32_C(0x7FFFFFFF));
        }
        return m > UINT32_C(0x7F800000);
    } else if constexpr (std::is_same<T, double>::value) {
        uint64_t m = 0;
        for (int64_t r = 0; r < n; ++r) {
            uint64_t b;
            std::memcpy(&b, p + r * stride, sizeof(b));
            m = std::max<uint64_t>(m, b & UINT64_C(0x7FFFFFFFFFFFFFFF));
        }
        return m > UINT64_C(0x7FF0000000000000);
    } else {
        (void)p; (void)n; (void)stride;
        return false;
    }
}
} // namespace detail

// Sum all elements
inline Tensor sum(const Tensor& self) {
    PT_HOST_FALLBACK(sum, self);
    if (self.dtype() == c10::ScalarType::Bool) return sum(self.to(c10::ScalarType::Byte));
    Tensor result = zeros({}, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                  .device(self.device()));

    // Fast path for contiguous float — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        result.mutable_data_ptr<float>()[0] =
            hot::sum_loop(self.data_ptr<float>(), self.numel());
        return result;
    }

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "sum", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        int64_t n = contiguous_self.numel();

        if constexpr (std::is_integral<scalar_t>::value) {
            int64_t total = 0;
            for (int64_t i = 0; i < n; ++i) total = detail::wrap_add(total, static_cast<int64_t>(data[i]));
            result.mutable_data_ptr<int64_t>()[0] = total;
        } else {
            scalar_t total = 0;
            for (int64_t i = 0; i < n; ++i) total += data[i];
            result.mutable_data_ptr<scalar_t>()[0] = total;
        }
    });

    return result;
}

// Sum along dimension
inline Tensor sum(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(sum, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) return sum(self.to(c10::ScalarType::Byte), dim, keepdim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    std::vector<int64_t> result_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) result_shape.push_back(1);
        } else {
            result_shape.push_back(self.size(i));
        }
    }

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = zeros(result_shape, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                             .device(self.device()));

    int64_t outer_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= input.size(i);
    int64_t reduce_size = input.size(dim);
    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= input.size(i);

    // Fast path for float — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float) {
        hot::sum_dim_loop(input.data_ptr<float>(), result.mutable_data_ptr<float>(),
                          outer_size, reduce_size, inner_size);
        return result;
    }

    PT_DISPATCH_ALL_TYPES(self.dtype(), "sum_dim", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        int64_t total_work = outer_size * inner_size;
        // A02: integral inputs accumulate/return int64 (see detail::reduction_out_dtype).
        using acc_t = typename std::conditional<std::is_integral<scalar_t>::value, int64_t, scalar_t>::type;
        acc_t* out = result.mutable_data_ptr<acc_t>();

        for (int64_t idx = 0; idx < total_work; ++idx) {
            int64_t outer = idx / inner_size;
            int64_t inner = idx % inner_size;
            acc_t sum_val = 0;
            for (int64_t r = 0; r < reduce_size; ++r) {
                const acc_t v = static_cast<acc_t>(in[(outer * reduce_size + r) * inner_size + inner]);
                if constexpr (std::is_integral<scalar_t>::value) sum_val = detail::wrap_add(sum_val, v);
                else sum_val += v;
            }
            out[outer * inner_size + inner] = sum_val;
        }
    });

    return result;
}

// Mean all elements
inline Tensor mean(const Tensor& self) {
    PT_HOST_FALLBACK(mean, self);
    Tensor s = sum(self);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "mean", [&] {
        s.mutable_data_ptr<scalar_t>()[0] /= static_cast<scalar_t>(self.numel());
    });

    return s;
}

// Mean along dimension
inline Tensor mean(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(mean, self, dim, keepdim);
    Tensor s = sum(self, dim, keepdim);

    int64_t actual_dim = dim < 0 ? dim + self.dim() : dim;
    int64_t reduce_size = self.size(actual_dim);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "mean_dim", [&] {
        scalar_t* data = s.mutable_data_ptr<scalar_t>();
        int64_t n = s.numel();

        for (int64_t i = 0; i < n; ++i) {
            data[i] /= static_cast<scalar_t>(reduce_size);
        }
    });

    return s;
}

// Product all elements
inline Tensor prod(const Tensor& self) {
    PT_HOST_FALLBACK(prod, self);
    if (self.dtype() == c10::ScalarType::Bool) return prod(self.to(c10::ScalarType::Byte));
    Tensor result = ones({}, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                 .device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "prod", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        int64_t n = contiguous_self.numel();

        if constexpr (std::is_integral<scalar_t>::value) {
            // A02: integral product accumulates/returns int64 (5^4 in int8 used to wrap to 113).
            int64_t total = 1;
            for (int64_t i = 0; i < n; ++i) total = detail::wrap_mul(total, static_cast<int64_t>(data[i]));
            result.mutable_data_ptr<int64_t>()[0] = total;
        } else {
            scalar_t total = 1;
            for (int64_t i = 0; i < n; ++i) {
                total *= data[i];
            }
            result.mutable_data_ptr<scalar_t>()[0] = total;
        }
    });

    return result;
}

// Max all elements
inline Tensor max(const Tensor& self) {
    PT_HOST_FALLBACK(max, self);
    if (self.dtype() == c10::ScalarType::Bool) return max(self.to(c10::ScalarType::Byte)).to(c10::ScalarType::Bool);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(self.dtype()).device(self.device()));

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        result.mutable_data_ptr<float>()[0] =
            tuda::vec_max(self.data_ptr<float>(), self.numel());
        return result;
    }

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "max", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        scalar_t max_val = data[0];
        int64_t n = contiguous_self.numel();
        for (int64_t i = 1; i < n; ++i)
            if (detail::max_improves(data[i], max_val)) max_val = data[i];
        result.mutable_data_ptr<scalar_t>()[0] = max_val;
    });

    return result;
}

// Max along dimension (returns values and indices)
inline std::tuple<Tensor, Tensor> max(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(max, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) {
        auto [values, indices] = max(self.to(c10::ScalarType::Byte), dim, keepdim);
        return {values.to(c10::ScalarType::Bool), indices};
    }
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    std::vector<int64_t> result_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) result_shape.push_back(1);
        } else {
            result_shape.push_back(self.size(i));
        }
    }

    // A02: PyTorch semantics — an empty reduction dim is an error (the kernel read in[first_idx]
    // from the empty dim: out-of-bounds/null read); an empty *other* dim yields an empty result.
    PT_CHECK_MSG(self.size(dim) > 0,
        "max(): Expected reduction dim ", dim, " to have non-zero size.");
    // A02: the kernel indexes the buffer as a contiguous [outer, reduce, inner] block; a view
    // (transpose/select/expand) was read with the wrong layout — silently wrong values, and
    // reads past the storage for an expanded tensor. Reduce over a contiguous copy.
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    Tensor values = empty(result_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "max_dim", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out_vals = values.mutable_data_ptr<scalar_t>();
        int64_t* out_idx = indices.mutable_data_ptr<int64_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) {
            outer_size *= self.size(i);
        }

        int64_t reduce_size = self.size(dim);

        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) {
            inner_size *= self.size(i);
        }

        int64_t total_work = outer_size * inner_size;

        for (int64_t idx = 0; idx < total_work; ++idx) {
            int64_t outer = idx / inner_size;
            int64_t inner = idx % inner_size;
            int64_t first_idx = outer * reduce_size * inner_size + inner;
            scalar_t max_val = in[first_idx];
            int64_t max_idx = 0;

            for (int64_t r = 1; r < reduce_size; ++r) {
                int64_t in_idx = (outer * reduce_size + r) * inner_size + inner;
                if (detail::max_improves(in[in_idx], max_val)) {
                    max_val = in[in_idx];
                    max_idx = r;
                }
            }

            int64_t out_pos = outer * inner_size + inner;
            out_vals[out_pos] = max_val;
            out_idx[out_pos] = max_idx;
        }
    });

    return std::make_tuple(values, indices);
}

// Min all elements
inline Tensor min(const Tensor& self) {
    PT_HOST_FALLBACK(min, self);
    if (self.dtype() == c10::ScalarType::Bool) return min(self.to(c10::ScalarType::Byte)).to(c10::ScalarType::Bool);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(self.dtype()).device(self.device()));

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        result.mutable_data_ptr<float>()[0] =
            tuda::vec_min(self.data_ptr<float>(), self.numel());
        return result;
    }

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "min", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        scalar_t min_val = data[0];
        int64_t n = contiguous_self.numel();
        for (int64_t i = 1; i < n; ++i)
            if (detail::min_improves(data[i], min_val)) min_val = data[i];
        result.mutable_data_ptr<scalar_t>()[0] = min_val;
    });

    return result;
}

// Min along dimension
inline std::tuple<Tensor, Tensor> min(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(min, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) {
        auto [values, indices] = min(self.to(c10::ScalarType::Byte), dim, keepdim);
        return {values.to(c10::ScalarType::Bool), indices};
    }
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    std::vector<int64_t> result_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) result_shape.push_back(1);
        } else {
            result_shape.push_back(self.size(i));
        }
    }

    // A02: see max(dim) — empty reduction dim is an error; reduce over a contiguous copy.
    PT_CHECK_MSG(self.size(dim) > 0,
        "min(): Expected reduction dim ", dim, " to have non-zero size.");
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    Tensor values = empty(result_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "min_dim", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out_vals = values.mutable_data_ptr<scalar_t>();
        int64_t* out_idx = indices.mutable_data_ptr<int64_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) {
            outer_size *= self.size(i);
        }

        int64_t reduce_size = self.size(dim);

        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) {
            inner_size *= self.size(i);
        }

        int64_t total_work = outer_size * inner_size;

        for (int64_t idx = 0; idx < total_work; ++idx) {
            int64_t outer = idx / inner_size;
            int64_t inner = idx % inner_size;
            int64_t first_idx = outer * reduce_size * inner_size + inner;
            scalar_t min_val = in[first_idx];
            int64_t min_idx = 0;

            for (int64_t r = 1; r < reduce_size; ++r) {
                int64_t in_idx = (outer * reduce_size + r) * inner_size + inner;
                if (detail::min_improves(in[in_idx], min_val)) {
                    min_val = in[in_idx];
                    min_idx = r;
                }
            }

            int64_t out_pos = outer * inner_size + inner;
            out_vals[out_pos] = min_val;
            out_idx[out_pos] = min_idx;
        }
    });

    return std::make_tuple(values, indices);
}

// Argmax all elements
inline Tensor argmax(const Tensor& self) {
    PT_HOST_FALLBACK(argmax, self);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "argmax", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        scalar_t max_val = data[0];
        int64_t max_idx = 0;
        int64_t n = contiguous_self.numel();

        for (int64_t i = 1; i < n; ++i) {
            if (detail::max_improves(data[i], max_val)) {
                max_val = data[i];
                max_idx = i;
            }
        }

        result.mutable_data_ptr<int64_t>()[0] = max_idx;
    });

    return result;
}

// Argmin all elements
inline Tensor argmin(const Tensor& self) {
    PT_HOST_FALLBACK(argmin, self);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "argmin", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        scalar_t min_val = data[0];
        int64_t min_idx = 0;
        int64_t n = contiguous_self.numel();

        for (int64_t i = 1; i < n; ++i) {
            if (detail::min_improves(data[i], min_val)) {
                min_val = data[i];
                min_idx = i;
            }
        }

        result.mutable_data_ptr<int64_t>()[0] = min_idx;
    });

    return result;
}

// Argmax along dimension
inline Tensor argmax(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(argmax, self, dim, keepdim);
    int64_t ndim = self.dim();
    PT_CHECK(dim >= -ndim && dim < ndim);
    if (dim < 0) dim += ndim;
    // A02: PyTorch semantics — only an empty *reduction* dim is an error ([0,3].argmax(1) is a
    // valid empty result; numel>0 used to reject it). The kernel below indexes a contiguous
    // [outer, reduce, inner] block, so a view was read with the wrong layout (silently wrong,
    // e.g. logits.select(1,-1).argmax(-1) for batch>1; past the storage for expanded tensors).
    PT_CHECK_MSG(self.size(dim) > 0,
        "argmax(): Expected reduction dim ", dim, " to have non-zero size.");
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    // Get output shape
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(self.size(i));
        }
    }

    Tensor result = empty(out_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));
    int64_t dim_size = self.size(dim);

    // Calculate strides for iteration
    int64_t outer_size = 1, inner_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= self.size(i);
    for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self.size(i);

    PT_DISPATCH_ALL_TYPES(self.dtype(), "argmax_dim", [&] {
        const scalar_t* data = input.data_ptr<scalar_t>();
        int64_t* out_data = result.mutable_data_ptr<int64_t>();
        int64_t total_work = outer_size * inner_size;

        for (int64_t idx = 0; idx < total_work; ++idx) {
            int64_t outer = idx / inner_size;
            int64_t inner = idx % inner_size;
            int64_t max_idx = 0;
            scalar_t max_val = data[outer * dim_size * inner_size + inner];

            for (int64_t d = 1; d < dim_size; ++d) {
                scalar_t val = data[outer * dim_size * inner_size + d * inner_size + inner];
                if (detail::max_improves(val, max_val)) {
                    max_val = val;
                    max_idx = d;
                }
            }
            out_data[outer * inner_size + inner] = max_idx;
        }
    });

    return result;
}

// Argmin along dimension
inline Tensor argmin(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(argmin, self, dim, keepdim);
    int64_t ndim = self.dim();
    PT_CHECK(dim >= -ndim && dim < ndim);
    if (dim < 0) dim += ndim;
    // A02: see argmax(dim).
    PT_CHECK_MSG(self.size(dim) > 0,
        "argmin(): Expected reduction dim ", dim, " to have non-zero size.");
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    // Get output shape
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(self.size(i));
        }
    }

    Tensor result = empty(out_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));
    int64_t dim_size = self.size(dim);

    // Calculate strides for iteration
    int64_t outer_size = 1, inner_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= self.size(i);
    for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self.size(i);

    PT_DISPATCH_ALL_TYPES(self.dtype(), "argmin_dim", [&] {
        const scalar_t* data = input.data_ptr<scalar_t>();
        int64_t* out_data = result.mutable_data_ptr<int64_t>();
        int64_t total_work = outer_size * inner_size;

        for (int64_t idx = 0; idx < total_work; ++idx) {
            int64_t outer = idx / inner_size;
            int64_t inner = idx % inner_size;
            int64_t min_idx = 0;
            scalar_t min_val = data[outer * dim_size * inner_size + inner];

            for (int64_t d = 1; d < dim_size; ++d) {
                scalar_t val = data[outer * dim_size * inner_size + d * inner_size + inner];
                if (detail::min_improves(val, min_val)) {
                    min_val = val;
                    min_idx = d;
                }
            }
            out_data[outer * inner_size + inner] = min_idx;
        }
    });

    return result;
}

// Variance
inline Tensor var(const Tensor& self_in, bool unbiased = true) {
    PT_HOST_FALLBACK(var, self_in, unbiased);
    // A02: the generic path read self linearly (wrong for views, past the storage for
    // expanded tensors); reduce over a contiguous copy.
    const Tensor self = self_in.is_contiguous() ? self_in : self_in.contiguous();
    Tensor m = mean(self);
    // A02: PyTorch returns NaN when the degrees of freedom are <= 0 (empty input, or a single
    // element with unbiased=true); an empty input used to give -0.0.
    const int64_t dof = unbiased ? self.numel() - 1 : self.numel();
    if (dof <= 0) {
        PT_DISPATCH_FLOATING_TYPES(self.dtype(), "var_nan", [&] {
            m.mutable_data_ptr<scalar_t>()[0] = std::numeric_limits<scalar_t>::quiet_NaN();
        });
        return m;
    }

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        const float* data = self.data_ptr<float>();
        float mean_val = m.data_ptr<float>()[0];
        int64_t n = self.numel();
        constexpr int W = tuda::VecF::width;
        tuda::VecF vmean = tuda::VecF::broadcast(mean_val);
        tuda::VecF acc0 = tuda::VecF::zero(), acc1 = tuda::VecF::zero();
        int64_t i = 0;
        for (; i + 2*W <= n; i += 2*W) {
            tuda::VecF d0 = tuda::VecF::load(data + i) - vmean;
            tuda::VecF d1 = tuda::VecF::load(data + i + W) - vmean;
            acc0 = tuda::VecF::fmadd(d0, d0, acc0);
            acc1 = tuda::VecF::fmadd(d1, d1, acc1);
        }
        float sum_sq = (acc0 + acc1).hsum();
        for (; i < n; ++i) { float d = data[i] - mean_val; sum_sq += d * d; }
        int64_t divisor = unbiased ? (n - 1) : n;
        m.mutable_data_ptr<float>()[0] = sum_sq / static_cast<float>(divisor);
        return m;
    }

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "var", [&] {
        const scalar_t* data = self.data_ptr<scalar_t>();
        scalar_t mean_val = m.data_ptr<scalar_t>()[0];
        scalar_t sum_sq = 0;
        int64_t n = self.numel();

        for (int64_t i = 0; i < n; ++i) {
            scalar_t diff = data[i] - mean_val;
            sum_sq += diff * diff;
        }
        int64_t divisor = unbiased ? (n - 1) : n;
        m.mutable_data_ptr<scalar_t>()[0] = sum_sq / static_cast<scalar_t>(divisor);
    });

    return m;
}

// Standard deviation
inline Tensor std(const Tensor& self, bool unbiased = true) {
    PT_HOST_FALLBACK(std, self, unbiased);
    Tensor v = var(self, unbiased);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "std", [&] {
        v.mutable_data_ptr<scalar_t>()[0] = std::sqrt(v.data_ptr<scalar_t>()[0]);
    });

    return v;
}

// Norm
inline Tensor norm(const Tensor& self_in, Scalar p = 2) {
    PT_HOST_FALLBACK(norm, self_in, p);
    // A02: the generic path read self linearly (wrong for views, past the storage for
    // expanded tensors); reduce over a contiguous copy.
    const Tensor self = self_in.is_contiguous() ? self_in : self_in.contiguous();
    double p_val = p.toDouble();
    Tensor result = zeros({}, TensorOptions().dtype(self.dtype()).device(self.device()));

    // TUDA VecF fast path for L2 norm on float
    if (p_val == 2.0 && self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        const float* data = self.data_ptr<float>();
        int64_t n = self.numel();
        constexpr int W = tuda::VecF::width;
        tuda::VecF acc0 = tuda::VecF::zero(), acc1 = tuda::VecF::zero();
        int64_t i = 0;
        for (; i + 2*W <= n; i += 2*W) {
            tuda::VecF v0 = tuda::VecF::load(data + i);
            tuda::VecF v1 = tuda::VecF::load(data + i + W);
            acc0 = tuda::VecF::fmadd(v0, v0, acc0);
            acc1 = tuda::VecF::fmadd(v1, v1, acc1);
        }
        float sum_sq = (acc0 + acc1).hsum();
        for (; i < n; ++i) sum_sq += data[i] * data[i];
        result.mutable_data_ptr<float>()[0] = std::sqrt(sum_sq);
        return result;
    }

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "norm", [&] {
        const scalar_t* data = self.data_ptr<scalar_t>();
        double sum = 0;
        int64_t n = self.numel();

        if (p_val == 2.0) {

            for (int64_t i = 0; i < n; ++i) {
                double val = static_cast<double>(data[i]);
                sum += val * val;
            }
            result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(std::sqrt(sum));
        } else if (p_val == 1.0) {
            // L1 norm

            for (int64_t i = 0; i < n; ++i) {
                sum += std::abs(static_cast<double>(data[i]));
            }
            result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(sum);
        } else if (p_val == 0.0) {
            // A02: the "L0 norm" is the number of non-zero elements (PyTorch); the general
            // Lp branch computed pow(n, 1/0) = inf.
            for (int64_t i = 0; i < n; ++i) sum += (static_cast<double>(data[i]) != 0.0) ? 1.0 : 0.0;
            result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(sum);
        } else if (std::isinf(p_val) && p_val < 0) {
            // A02: -inf norm is min |x| (was computed as max |x|).
            double min_val = std::numeric_limits<double>::infinity();
            for (int64_t i = 0; i < n; ++i) {
                min_val = detail::nan_min(min_val, std::abs(static_cast<double>(data[i])));
            }
            result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(min_val);
        } else if (std::isinf(p_val)) {
            // L-infinity norm
            double max_val = 0;
            for (int64_t i = 0; i < n; ++i) {
                max_val = detail::nan_max(max_val, std::abs(static_cast<double>(data[i])));
            }
            result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(max_val);
        } else {
            // General Lp norm

            for (int64_t i = 0; i < n; ++i) {
                sum += std::pow(std::abs(static_cast<double>(data[i])), p_val);
            }
            result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(std::pow(sum, 1.0 / p_val));
        }
    });

    return result;
}

// Norm along dimension
inline Tensor norm(const Tensor& self, Scalar p, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(norm, self, p, dim, keepdim);
    double p_val = p.toDouble();
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;

    // Compute output shape
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(self.size(i));
        }
    }
    if (out_shape.empty()) out_shape.push_back(1);

    Tensor cont = self.contiguous();
    Tensor result = zeros(out_shape, TensorOptions().dtype(self.dtype()).device(self.device()));

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "norm_dim", [&] {
        const scalar_t* data = cont.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();

        int64_t dim_size = cont.size(dim);
        int64_t outer = 1, inner = 1;
        for (int64_t i = 0; i < dim; ++i) outer *= cont.size(i);
        for (int64_t i = dim + 1; i < ndim; ++i) inner *= cont.size(i);

        // A02: p == 0 counts non-zeros and p == -inf takes min |x| (PyTorch); previously
        // p == 0 produced inf and -inf was computed as the max.
        const bool neg_inf = std::isinf(p_val) && p_val < 0;
        for (int64_t o = 0; o < outer; ++o) {
            for (int64_t in = 0; in < inner; ++in) {
                double acc = neg_inf ? std::numeric_limits<double>::infinity() : 0.0;
                for (int64_t d = 0; d < dim_size; ++d) {
                    double val = std::abs(static_cast<double>(data[(o * dim_size + d) * inner + in]));
                    if (p_val == 2.0) acc += val * val;
                    else if (p_val == 1.0) acc += val;
                    else if (p_val == 0.0) acc += (val != 0.0) ? 1.0 : 0.0;
                    else if (neg_inf) acc = detail::nan_min(acc, val);
                    else if (std::isinf(p_val)) acc = detail::nan_max(acc, val);
                    else acc += std::pow(val, p_val);
                }
                if (p_val == 2.0) acc = std::sqrt(acc);
                else if (p_val != 1.0 && p_val != 0.0 && !std::isinf(p_val)) acc = std::pow(acc, 1.0 / p_val);
                out[o * inner + in] = static_cast<scalar_t>(acc);
            }
        }
    });

    return result;
}

// Var along dimension
inline Tensor var(const Tensor& self, int64_t dim, bool unbiased = true, bool keepdim = false) {
    PT_HOST_FALLBACK(var, self, dim, unbiased, keepdim);
    // Compute mean along dim, then (x-mean)^2 sum / (N-1 or N)
    Tensor m = mean(self, dim, /*keepdim=*/true);
    // Expand mean to match self shape for broadcasting
    Tensor centered = sub(self, m);  // broadcasting handles it if keepdim=true on mean
    Tensor sq = mul(centered, centered);
    Tensor s = sum(sq, dim, keepdim);
    int64_t actual_dim = dim < 0 ? dim + self.dim() : dim;
    double divisor = unbiased ? (double)(self.size(actual_dim) - 1) : (double)self.size(actual_dim);
    // A02: PyTorch returns NaN when the degrees of freedom are <= 0; the old code clamped the
    // divisor to 1 and returned 0 (e.g. var over a size-1 dim with unbiased=true).
    const bool dof_nonpositive = divisor <= 0;
    // Divide by divisor
    Tensor result = zeros(s.sizes(), TensorOptions().dtype(s.dtype()).device(s.device()));
    PT_DISPATCH_FLOATING_TYPES(s.dtype(), "var_dim_div", [&] {
        const scalar_t* src = s.data_ptr<scalar_t>();
        scalar_t* dst = result.mutable_data_ptr<scalar_t>();
        int64_t nn = s.numel();

        for (int64_t i = 0; i < nn; ++i) {
            dst[i] = dof_nonpositive ? std::numeric_limits<scalar_t>::quiet_NaN()
                                     : src[i] / static_cast<scalar_t>(divisor);
        }
    });
    return result;
}

// Std along dimension
inline Tensor std(const Tensor& self, int64_t dim, bool unbiased = true, bool keepdim = false) {
    return sqrt(var(self, dim, unbiased, keepdim));
}

// Product along dimension
inline Tensor prod(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(prod, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) return prod(self.to(c10::ScalarType::Byte), dim, keepdim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) { if (keepdim) out_shape.push_back(1); }
        else out_shape.push_back(self.size(i));
    }
    if (out_shape.empty()) out_shape.push_back(1);
    Tensor cont = self.contiguous();
    // A02: integral inputs are supported and accumulate/return Int64 like PyTorch (previously
    // prod(dim) rejected every integral dtype).
    Tensor result = ones(out_shape, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                        .device(self.device()));
    PT_DISPATCH_ALL_TYPES(self.dtype(), "prod_dim", [&] {
        using acc_t = typename std::conditional<std::is_integral<scalar_t>::value, int64_t, scalar_t>::type;
        const scalar_t* data = cont.data_ptr<scalar_t>();
        acc_t* out = result.mutable_data_ptr<acc_t>();
        int64_t dim_size = cont.size(dim);
        int64_t outer = 1, inner = 1;
        for (int64_t i = 0; i < dim; ++i) outer *= cont.size(i);
        for (int64_t i = dim + 1; i < ndim; ++i) inner *= cont.size(i);
        for (int64_t o = 0; o < outer; ++o) {
            for (int64_t in = 0; in < inner; ++in) {
                acc_t acc = 1;
                for (int64_t d = 0; d < dim_size; ++d) {
                    const acc_t v = static_cast<acc_t>(data[(o * dim_size + d) * inner + in]);
                    if constexpr (std::is_integral<scalar_t>::value) acc = detail::wrap_mul(acc, v);
                    else acc *= v;
                }
                out[o * inner + in] = acc;
            }
        }
    });
    return result;
}

// All (logical AND)
inline bool all(const Tensor& self) {
    PT_HOST_FALLBACK(all, self);
    bool result = true;

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES_AND_BOOL(contiguous_self.dtype(), "all", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        int64_t n = contiguous_self.numel();

        for (int64_t i = 0; i < n && result; ++i) {
            if (data[i] == static_cast<scalar_t>(0)) {
                result = false;
            }
        }
    });

    return result;
}

// Any (logical OR)
inline bool any(const Tensor& self) {
    PT_HOST_FALLBACK(any, self);
    bool result = false;

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES_AND_BOOL(contiguous_self.dtype(), "any", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        int64_t n = contiguous_self.numel();

        for (int64_t i = 0; i < n && !result; ++i) {
            if (data[i] != static_cast<scalar_t>(0)) {
                result = true;
            }
        }
    });

    return result;
}

// ============================================================================
// Sort, Argsort, Topk, Cumsum, Cumprod
// ============================================================================

// Sort along dimension
inline std::tuple<Tensor, Tensor> sort(const Tensor& self, int64_t dim = -1, bool descending = false) {
    PT_HOST_FALLBACK(sort, self, dim, descending);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor values = input.clone();
    Tensor indices = empty(self.sizes(), TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "sort", [&] {
        scalar_t* vals = values.mutable_data_ptr<scalar_t>();
        int64_t* idx = indices.mutable_data_ptr<int64_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) outer_size *= self.size(i);
        int64_t sort_size = self.size(dim);
        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self.size(i);

        // Temp buffer for sorting
        std::vector<int64_t> perm(sort_size);

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            for (int64_t inner = 0; inner < inner_size; ++inner) {
                // Initialize permutation
                std::iota(perm.begin(), perm.end(), 0);

                // Sort permutation by values
                int64_t base = outer * sort_size * inner_size + inner;
                // A02: the NaN-aware comparator only for a slice that holds a NaN.
                const bool has_nan = detail::slice_has_nan(vals + base, sort_size, inner_size);
                auto sort_by = [&](auto cmp) {
                    std::sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
                        return cmp(vals[base + a * inner_size], vals[base + b * inner_size]);
                    });
                };
                if (descending) {
                    if (has_nan) sort_by([](scalar_t x, scalar_t y) { return detail::sort_greater(x, y); });
                    else         sort_by([](scalar_t x, scalar_t y) { return x > y; });
                } else {
                    if (has_nan) sort_by([](scalar_t x, scalar_t y) { return detail::sort_less(x, y); });
                    else         sort_by([](scalar_t x, scalar_t y) { return x < y; });
                }

                // Apply permutation - need temp copy of slice
                std::vector<scalar_t> tmp(sort_size);
                for (int64_t r = 0; r < sort_size; ++r) {
                    tmp[r] = vals[base + r * inner_size];
                }
                for (int64_t r = 0; r < sort_size; ++r) {
                    vals[base + r * inner_size] = tmp[perm[r]];
                    idx[base + r * inner_size] = perm[r];
                }
            }
        }
    });

    return std::make_tuple(values, indices);
}

// Argsort
inline Tensor argsort(const Tensor& self, int64_t dim = -1, bool descending = false) {
    auto sort_result_ = sort(self, dim, descending);
    return std::get<1>(sort_result_);
}

// Topk
inline std::tuple<Tensor, Tensor> topk(const Tensor& self, int64_t k, int64_t dim = -1,
                                         bool largest = true, bool sorted = true) {
    PT_HOST_FALLBACK(topk, self, k, dim, largest, sorted);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK(k >= 0 && k <= self.size(dim));

    // Result shape: same as input but dim has size k
    std::vector<int64_t> result_shape(self.sizes().vec());
    result_shape[dim] = k;

    Tensor values = empty(result_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    Tensor input = self.is_contiguous() ? self : self.contiguous();

    PT_DISPATCH_ALL_TYPES(self.dtype(), "topk", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out_vals = values.mutable_data_ptr<scalar_t>();
        int64_t* out_idx = indices.mutable_data_ptr<int64_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) outer_size *= self.size(i);
        int64_t dim_size = self.size(dim);
        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self.size(i);

        std::vector<int64_t> perm(dim_size);

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            for (int64_t inner = 0; inner < inner_size; ++inner) {
                std::iota(perm.begin(), perm.end(), 0);
                int64_t in_base = outer * dim_size * inner_size + inner;

                // A02: the NaN-aware comparator (NaN = largest, PyTorch) only for a slice that
                // holds a NaN; it doubled the cost of partial_sort for ordinary logits.
                const bool has_nan = detail::slice_has_nan(in + in_base, dim_size, inner_size);
                if (largest && !has_nan) {
                    auto cmp = [&](int64_t a, int64_t b) {
                        return in[in_base + a * inner_size] > in[in_base + b * inner_size];
                    };
                    std::partial_sort(perm.begin(), perm.begin() + k, perm.end(), cmp);
                    if (sorted) std::sort(perm.begin(), perm.begin() + k, cmp);
                } else if (largest) {
                    auto cmp = [&](int64_t a, int64_t b) {
                        return detail::sort_greater(in[in_base + a * inner_size], in[in_base + b * inner_size]);
                    };
                    std::partial_sort(perm.begin(), perm.begin() + k, perm.end(), cmp);
                    if (sorted) std::sort(perm.begin(), perm.begin() + k, cmp);
                } else if (!has_nan) {
                    auto cmp = [&](int64_t a, int64_t b) {
                        return in[in_base + a * inner_size] < in[in_base + b * inner_size];
                    };
                    std::partial_sort(perm.begin(), perm.begin() + k, perm.end(), cmp);
                    if (sorted) std::sort(perm.begin(), perm.begin() + k, cmp);
                } else {
                    auto cmp = [&](int64_t a, int64_t b) {
                        return detail::sort_less(in[in_base + a * inner_size], in[in_base + b * inner_size]);
                    };
                    std::partial_sort(perm.begin(), perm.begin() + k, perm.end(), cmp);
                    if (sorted) std::sort(perm.begin(), perm.begin() + k, cmp);
                }

                int64_t out_base = outer * k * inner_size + inner;
                for (int64_t r = 0; r < k; ++r) {
                    out_vals[out_base + r * inner_size] = in[in_base + perm[r] * inner_size];
                    out_idx[out_base + r * inner_size] = perm[r];
                }
            }
        }
    });

    return std::make_tuple(values, indices);
}

// Cumulative sum along dimension
inline Tensor cumsum(const Tensor& self, int64_t dim) {
    PT_HOST_FALLBACK(cumsum, self, dim);
    if (self.dtype() == c10::ScalarType::Bool) return cumsum(self.to(c10::ScalarType::Byte), dim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    // A02: integral inputs accumulate/return Int64 (PyTorch); cumsum of uint8 wrapped at 256.
    Tensor result = empty(input.sizes(), TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                             .device(self.device()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "cumsum", [&] {
        using acc_t = typename std::conditional<std::is_integral<scalar_t>::value, int64_t, scalar_t>::type;
        const scalar_t* in = input.data_ptr<scalar_t>();
        acc_t* out = result.mutable_data_ptr<acc_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) outer_size *= self.size(i);
        int64_t dim_size = self.size(dim);
        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self.size(i);

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            for (int64_t inner = 0; inner < inner_size; ++inner) {
                acc_t running = 0;
                for (int64_t r = 0; r < dim_size; ++r) {
                    int64_t idx = (outer * dim_size + r) * inner_size + inner;
                    if constexpr (std::is_integral<scalar_t>::value)
                        running = detail::wrap_add(running, static_cast<int64_t>(in[idx]));
                    else
                        running += in[idx];
                    out[idx] = running;
                }
            }
        }
    });

    return result;
}

// ============================================================================
// LogSumExp — numerically stable log(sum(exp(x))) along a dim.
// Trick: lse(x) = max(x) + log(sum(exp(x - max(x)))).
// ============================================================================

inline Tensor logsumexp(const Tensor& self, int64_t dim, bool keepdim = false) {
    PT_HOST_FALLBACK(logsumexp, self, dim, keepdim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();

    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) { if (keepdim) out_shape.push_back(1); }
        else out_shape.push_back(input.size(i));
    }
    if (out_shape.empty()) out_shape.push_back(1);

    Tensor result = empty(out_shape, TensorOptions().dtype(self.dtype()).device(self.device()));

    int64_t outer_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= input.size(i);
    int64_t reduce_size = input.size(dim);
    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= input.size(i);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "logsumexp", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t total_work = outer_size * inner_size;

        for (int64_t idx = 0; idx < total_work; ++idx) {
            int64_t outer = idx / inner_size;
            int64_t inner = idx % inner_size;

            // A02: an empty reduction is log(0) = -inf (PyTorch); element 0 of the empty dim
            // used to be read (out-of-bounds / null read).
            if (reduce_size == 0) {
                out[outer * inner_size + inner] = -std::numeric_limits<scalar_t>::infinity();
                continue;
            }

            // max(x) for stability
            scalar_t max_val = in[(outer * reduce_size + 0) * inner_size + inner];
            for (int64_t r = 1; r < reduce_size; ++r) {
                scalar_t v = in[(outer * reduce_size + r) * inner_size + inner];
                if (detail::max_improves(v, max_val)) max_val = v;
            }

            // Handle -inf (all elements -inf) → result is -inf.
            if (!std::isfinite(max_val)) {
                out[outer * inner_size + inner] = max_val;
                continue;
            }

            // sum(exp(x - max))
            double sum_exp = 0.0;
            for (int64_t r = 0; r < reduce_size; ++r) {
                double v = static_cast<double>(in[(outer * reduce_size + r) * inner_size + inner]);
                sum_exp += std::exp(v - static_cast<double>(max_val));
            }
            out[outer * inner_size + inner] =
                static_cast<scalar_t>(std::log(sum_exp)) + max_val;
        }
    });

    return result;
}

// logsumexp over the entire tensor — convenience wrapper.
inline Tensor logsumexp(const Tensor& self) {
    PT_HOST_FALLBACK(logsumexp, self);
    Tensor flat = self.contiguous();
    // Fold to 1D via direct computation (avoid creating a temp via .view).
    Tensor result = empty({}, TensorOptions().dtype(self.dtype()).device(self.device()));
    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "logsumexp_all", [&] {
        const scalar_t* d = flat.data_ptr<scalar_t>();
        int64_t n = flat.numel();
        // A02: empty input -> -inf (PyTorch); d[0] of an empty tensor was a null read.
        if (n == 0) {
            result.mutable_data_ptr<scalar_t>()[0] = -std::numeric_limits<scalar_t>::infinity();
            return;
        }
        scalar_t max_val = d[0];
        for (int64_t i = 1; i < n; ++i) if (detail::max_improves(d[i], max_val)) max_val = d[i];
        if (!std::isfinite(max_val)) {
            result.mutable_data_ptr<scalar_t>()[0] = max_val;
            return;
        }
        double sum_exp = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            sum_exp += std::exp(static_cast<double>(d[i]) - static_cast<double>(max_val));
        }
        result.mutable_data_ptr<scalar_t>()[0] =
            static_cast<scalar_t>(std::log(sum_exp)) + max_val;
    });
    return result;
}

// Cumulative product along dimension
inline Tensor cumprod(const Tensor& self, int64_t dim) {
    PT_HOST_FALLBACK(cumprod, self, dim);
    if (self.dtype() == c10::ScalarType::Bool) return cumprod(self.to(c10::ScalarType::Byte), dim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    // A02: integral inputs accumulate/return Int64 (PyTorch; int32 cumprod overflowed).
    Tensor result = empty(input.sizes(), TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                             .device(self.device()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "cumprod", [&] {
        using acc_t = typename std::conditional<std::is_integral<scalar_t>::value, int64_t, scalar_t>::type;
        const scalar_t* in = input.data_ptr<scalar_t>();
        acc_t* out = result.mutable_data_ptr<acc_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) outer_size *= self.size(i);
        int64_t dim_size = self.size(dim);
        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self.size(i);

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            for (int64_t inner = 0; inner < inner_size; ++inner) {
                acc_t running = 1;
                for (int64_t r = 0; r < dim_size; ++r) {
                    int64_t idx = (outer * dim_size + r) * inner_size + inner;
                    if constexpr (std::is_integral<scalar_t>::value)
                        running = detail::wrap_mul(running, static_cast<int64_t>(in[idx]));
                    else
                        running *= in[idx];
                    out[idx] = running;
                }
            }
        }
    });

    return result;
}

} // namespace native
} // namespace at
