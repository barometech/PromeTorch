#pragma once

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include "aten/src/ATen/native/cpu/ElementLoops.h"
#include "c10/core/ScalarType.h"
#include <cmath>
#include <algorithm>
#include <optional>
#include <limits>

// Threading via c10::ThreadPool (hot_loops.cpp handles parallelism for float)
// Non-float fallback paths run serially — they are rare and small.

namespace at {
namespace native {

// ============================================================================
// Broadcasting Helper
// ============================================================================

namespace detail {

// Check if shapes are broadcastable and compute result shape
inline std::vector<int64_t> broadcast_shapes(
    c10::IntArrayRef a,
    c10::IntArrayRef b
) {
    int64_t ndim_a = static_cast<int64_t>(a.size());
    int64_t ndim_b = static_cast<int64_t>(b.size());
    int64_t ndim = std::max(ndim_a, ndim_b);

    std::vector<int64_t> result(ndim);

    for (int64_t i = ndim - 1; i >= 0; --i) {
        int64_t idx_a = i - (ndim - ndim_a);
        int64_t idx_b = i - (ndim - ndim_b);

        int64_t dim_a = (idx_a >= 0) ? a[idx_a] : 1;
        int64_t dim_b = (idx_b >= 0) ? b[idx_b] : 1;

        PT_CHECK_MSG(dim_a == dim_b || dim_a == 1 || dim_b == 1,
            "Shapes are not broadcastable: ", dim_a, " vs ", dim_b);

        result[i] = dim_a == 1 ? dim_b : dim_a;   // 1 against 0 is 0
    }

    return result;
}

// Compute linear index for broadcasting
inline int64_t broadcast_index(
    int64_t linear_idx,
    c10::IntArrayRef result_shape,
    c10::IntArrayRef tensor_shape,
    c10::IntArrayRef tensor_strides
) {
    int64_t ndim_result = static_cast<int64_t>(result_shape.size());
    int64_t ndim_tensor = static_cast<int64_t>(tensor_shape.size());

    int64_t tensor_idx = 0;
    int64_t remaining = linear_idx;

    for (int64_t i = 0; i < ndim_result; ++i) {
        int64_t idx_in_dim = remaining / 1;  // Will be computed properly

        // Compute index in this dimension
        int64_t stride = 1;
        for (int64_t j = i + 1; j < ndim_result; ++j) {
            stride *= result_shape[j];
        }
        idx_in_dim = (remaining / stride) % result_shape[i];

        // Map to tensor dimension
        int64_t tensor_dim = i - (ndim_result - ndim_tensor);
        if (tensor_dim >= 0) {
            int64_t tensor_dim_size = tensor_shape[tensor_dim];
            // If dimension is 1, broadcast (use index 0)
            int64_t tensor_dim_idx = (tensor_dim_size == 1) ? 0 : idx_in_dim;
            tensor_idx += tensor_dim_idx * tensor_strides[tensor_dim];
        }
    }

    return tensor_idx;
}
PT_OPS_API Tensor cast_to(const Tensor& t, c10::ScalarType dt);
PT_OPS_API bool reads_other_order(const Tensor& self, const Tensor& other);
PT_OPS_API c10::ScalarType scalar_op_dtype(const Tensor& t, const Scalar& s);

// Element-wise op on an integral tensor that keeps the dtype. PyTorch has no Bool version of these.
template<typename Fn>
inline Tensor unary_integral(const Tensor& self, const char* name, Fn&& fn) {
    const Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty(input.sizes(), TensorOptions().dtype(input.dtype()).device(input.device()));
    PT_CHECK_MSG(c10::isIntegralType(input.dtype(), /*include_bool=*/false),
        name, ": not supported for dtype ", c10::toString(input.dtype()));
    PT_DISPATCH_ALL_TYPES(input.dtype(), name, [&] {
        map_elements<scalar_t, scalar_t>(result, kCheapGrain, [&fn](scalar_t x) { return static_cast<scalar_t>(fn(x)); }, input);
    });
    return result;
}

// base^exp with the wrap-around of the integer type.
template<typename T>
inline T integral_pow(T base, int64_t exp) {
    uint64_t b = static_cast<uint64_t>(base), r = 1;
    for (; exp > 0; exp >>= 1, b *= b) if (exp & 1) r *= b;
    return static_cast<T>(r);
}
PT_OPS_API bool writes_in_place(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor& assign_inplace_result(Tensor& self, const Tensor& result, const char* op);

} // namespace detail

// ============================================================================
// Unary Operations — AVX2 SIMD + scalar fallback
// ============================================================================

// Scalar helper functions (templated for float/double dispatch)
namespace unary_ops {
    template<typename T> static inline T neg_val(T x) { return -x; }
    template<typename T> static inline T abs_val(T x) { return std::abs(x); }
    template<typename T> static inline T sqrt_val(T x) { return std::sqrt(x); }
    template<typename T> static inline T rsqrt_val(T x) { return T(1) / std::sqrt(x); }
    template<typename T> static inline T square_val(T x) { return x * x; }
    template<typename T> static inline T exp_val(T x) { return std::exp(x); }
    template<typename T> static inline T log_val(T x) { return std::log(x); }
    template<typename T> static inline T log2_val(T x) { return std::log2(x); }
    template<typename T> static inline T log10_val(T x) { return std::log10(x); }
    template<typename T> static inline T sin_val(T x) { return std::sin(x); }
    template<typename T> static inline T cos_val(T x) { return std::cos(x); }
    template<typename T> static inline T tan_val(T x) { return std::tan(x); }
    template<typename T> static inline T tanh_val(T x) { return std::tanh(x); }
    template<typename T> static inline T sigmoid_val(T x) { return T(1) / (T(1) + std::exp(-x)); }
    template<typename T> static inline T relu_val(T x) { return x < T(0) ? T(0) : x; }
    template<typename T> static inline T ceil_val(T x) { return std::ceil(x); }
    template<typename T> static inline T floor_val(T x) { return std::floor(x); }
    template<typename T> static inline T round_val(T x) { return std::nearbyint(x); }  // ties to even, as PyTorch
    template<typename T> static inline T sign_val(T x) { return (x > T(0)) ? T(1) : ((x < T(0)) ? T(-1) : T(0)); }
    template<typename T> static inline T reciprocal_val(T x) { return T(1) / x; }
} // namespace unary_ops
PT_OPS_API Tensor neg(const Tensor& self);
PT_OPS_API Tensor abs(const Tensor& self);
PT_OPS_API Tensor sqrt(const Tensor& self);
PT_OPS_API Tensor rsqrt(const Tensor& self);
PT_OPS_API Tensor square(const Tensor& self);
PT_OPS_API Tensor exp(const Tensor& self);
PT_OPS_API Tensor log(const Tensor& self);
PT_OPS_API Tensor log2(const Tensor& self);
PT_OPS_API Tensor log10(const Tensor& self);
PT_OPS_API Tensor sin(const Tensor& self);
PT_OPS_API Tensor cos(const Tensor& self);
PT_OPS_API Tensor tan(const Tensor& self);
PT_OPS_API Tensor tanh(const Tensor& self);
PT_OPS_API Tensor sigmoid(const Tensor& self);
PT_OPS_API Tensor relu(const Tensor& self);
PT_OPS_API Tensor ceil(const Tensor& self);
PT_OPS_API Tensor floor(const Tensor& self);
PT_OPS_API Tensor round(const Tensor& self);
PT_OPS_API Tensor sign(const Tensor& self);
PT_OPS_API Tensor reciprocal(const Tensor& self);
PT_OPS_API Tensor& neg_(Tensor& self);
PT_OPS_API Tensor& abs_(Tensor& self);
PT_OPS_API Tensor& sqrt_(Tensor& self);
PT_OPS_API Tensor& exp_(Tensor& self);
PT_OPS_API Tensor& log_(Tensor& self);
PT_OPS_API Tensor& sin_(Tensor& self);
PT_OPS_API Tensor& cos_(Tensor& self);
PT_OPS_API Tensor& tanh_(Tensor& self);
PT_OPS_API Tensor& sigmoid_(Tensor& self);
PT_OPS_API Tensor& relu_(Tensor& self);
PT_OPS_API Tensor& ceil_(Tensor& self);
PT_OPS_API Tensor& floor_(Tensor& self);
PT_OPS_API Tensor& round_(Tensor& self);
PT_OPS_API Tensor conj(const Tensor& self);
PT_OPS_API Tensor real(const Tensor& self);
PT_OPS_API Tensor imag(const Tensor& self);
PT_OPS_API Tensor& zero_(Tensor& self);
PT_OPS_API Tensor& fill_(Tensor& self, Scalar value);
PT_OPS_API Tensor clamp(const Tensor& self, Scalar min_val, Scalar max_val);
PT_OPS_API Tensor clamp(const Tensor& self, std::optional<Scalar> min_opt, std::optional<Scalar> max_opt);
PT_OPS_API Tensor& clamp_(Tensor& self, Scalar min_val, Scalar max_val);
PT_OPS_API Tensor clamp_min(const Tensor& self, Scalar min_val);
PT_OPS_API Tensor clamp_max(const Tensor& self, Scalar max_val);

// ============================================================================
// Matrix Triangle and Diagonal Operations
// ============================================================================

namespace detail {
PT_OPS_API Tensor triangle(const Tensor& self, int64_t diagonal, bool upper, const char* name);
}  // namespace detail
PT_OPS_API Tensor triu(const Tensor& self, int64_t diagonal = 0);
PT_OPS_API Tensor tril(const Tensor& self, int64_t diagonal = 0);
PT_OPS_API Tensor diag(const Tensor& self, int64_t diagonal = 0);
PT_OPS_API Tensor add(const Tensor& self, const Tensor& other, Scalar alpha = 1);
PT_OPS_API Tensor sub(const Tensor& self, const Tensor& other, Scalar alpha = 1);
PT_OPS_API Tensor mul(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor div(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor add(const Tensor& self, Scalar other, Scalar alpha = 1);
PT_OPS_API Tensor sub(const Tensor& self, Scalar other, Scalar alpha = 1);
PT_OPS_API Tensor mul(const Tensor& self, Scalar other);
PT_OPS_API Tensor div(const Tensor& self, Scalar other);
PT_OPS_API Tensor pow(const Tensor& self, Scalar exponent);
PT_OPS_API Tensor pow(const Tensor& self, const Tensor& exponent);
PT_OPS_API Tensor& add_(Tensor& self, const Tensor& other, Scalar alpha = 1);
PT_OPS_API Tensor& sub_(Tensor& self, const Tensor& other, Scalar alpha = 1);
PT_OPS_API Tensor& mul_(Tensor& self, const Tensor& other);
PT_OPS_API Tensor& div_(Tensor& self, const Tensor& other);
PT_OPS_API Tensor& add_(Tensor& self, Scalar other, Scalar alpha = 1);
PT_OPS_API Tensor& sub_(Tensor& self, Scalar other, Scalar alpha = 1);
PT_OPS_API Tensor& mul_(Tensor& self, Scalar other);
PT_OPS_API Tensor& div_(Tensor& self, Scalar other);

// ============================================================================
// Fused operations (for optimizer efficiency)
// ============================================================================

namespace detail {
PT_OPS_API void prepare_pointwise_operands(const char* op, const Tensor& self,
                                       const Tensor& tensor1, const Tensor& tensor2,
                                       Tensor& t1c, Tensor& t2c);
} // namespace detail
PT_OPS_API Tensor& addcmul_(Tensor& self, const Tensor& tensor1_in, const Tensor& tensor2_in, Scalar value);
PT_OPS_API Tensor addcmul(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2, Scalar value = 1);
PT_OPS_API Tensor& addcdiv_(Tensor& self, const Tensor& tensor1_in, const Tensor& tensor2_in, Scalar value);
PT_OPS_API Tensor addcdiv(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2, Scalar value = 1);
PT_OPS_API Tensor maximum(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor minimum(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor eq(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor eq(const Tensor& self, Scalar other);
PT_OPS_API Tensor ne(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor ne(const Tensor& self, Scalar other);
PT_OPS_API Tensor lt(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor lt(const Tensor& self, Scalar other);
PT_OPS_API Tensor le(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor le(const Tensor& self, Scalar other);
PT_OPS_API Tensor gt(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor gt(const Tensor& self, Scalar other);
PT_OPS_API Tensor ge(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor ge(const Tensor& self, Scalar other);

// ============================================================================
// Modular Arithmetic Operations
// ============================================================================

// A02: fmod / remainder broadcast and promote (PyTorch). Previously the result took self's
// shape and `other` was read linearly for self.numel() elements through self's scalar_t:
// fmod(x[4], y[1]) read 3 floats past y (heap out-of-bounds read); a different dtype was
// reinterpreted.
namespace detail {
template <typename T> T fmod_value(T x, T y) {
    if constexpr (std::is_integral<T>::value) {
        PT_CHECK_MSG(y != 0, "ZeroDivisionError");
        if constexpr (std::is_signed<T>::value) { if (y == T(-1)) return T(0); }   // MIN % -1 traps
        return static_cast<T>(x % y);
    } else {
        return std::fmod(x, y);
    }
}
// The result has the sign of the divisor (Python %).
template <typename T> T remainder_value(T x, T y) {
    const T r = fmod_value(x, y);
    return r != 0 && ((r < 0) != (y < 0)) ? static_cast<T>(r + y) : r;
}
}  // namespace detail
PT_OPS_API Tensor fmod(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor remainder(const Tensor& self, const Tensor& other);

} // namespace native
} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/MathOps-inl.h"
#include "aten/src/ATen/native/cpu/MathArithmetic-inl.h"
#include "aten/src/ATen/native/cpu/MathCompare-inl.h"
#endif
