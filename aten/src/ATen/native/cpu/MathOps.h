#pragma once

#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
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

        result[i] = std::max(dim_a, dim_b);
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

// ---------------------------------------------------------------------------------------
// A02 helpers: operand dtype handling (PyTorch 2.6 semantics, see logs/A02/torch26_reference.log)
// Binary kernels read both operands through ONE scalar_t pointer. Before these helpers an
// operand of a different dtype was reinterpreted (narrower buffer -> heap out-of-bounds read,
// same-size buffer -> garbage values). Every general path now casts operands first.
// ---------------------------------------------------------------------------------------

// `t` in dtype `dt`: a no-op when it already matches; otherwise a stride-correct converted
// (contiguous) copy. Callers that read the result through broadcast_index() stay correct.
inline Tensor cast_to(const Tensor& t, c10::ScalarType dt) {
    return t.dtype() == dt ? t : t.to(dt);
}

// Tensor (op) Scalar: PyTorch's "wrapped number" rule — an integral/bool tensor combined with a
// floating-point Scalar computes (and returns) the default float dtype; otherwise the
// tensor's own dtype is kept (e.g. Long * 2 -> Long, Long * 0.5 -> Float).
inline c10::ScalarType scalar_op_dtype(const Tensor& t, const Scalar& s) {
    if (c10::isIntegralType(t.dtype(), /*include_bool=*/true) && s.isFloatingPoint())
        return c10::ScalarType::Float;
    if (t.dtype() == c10::ScalarType::Bool) return c10::ScalarType::Long;
    return t.dtype();
}

// Element-wise op on an integral tensor that keeps the dtype. PyTorch has no Bool version of these.
template<typename Fn>
inline Tensor unary_integral(const Tensor& self, const char* name, Fn&& fn) {
    const Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty(input.sizes(), TensorOptions().dtype(input.dtype()).device(input.device()));
    PT_CHECK_MSG(c10::isIntegralType(input.dtype(), /*include_bool=*/false),
        name, ": not supported for dtype ", c10::toString(input.dtype()));
    PT_DISPATCH_ALL_TYPES(input.dtype(), name, [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        const int64_t n = input.numel();
        for (int64_t i = 0; i < n; ++i) out[i] = static_cast<scalar_t>(fn(in[i]));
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

// In-place op finishing step: `result` was computed out-of-place with broadcasting and type
// promotion; write it back into `self` if the shapes agree and the result type may be cast to
// self's dtype (PyTorch: "result type Float can't be cast to the desired output type Long").
inline Tensor& assign_inplace_result(Tensor& self, const Tensor& result, const char* op) {
    PT_CHECK_MSG(result.sizes() == self.sizes(),
        op, ": output with shape of self doesn't match the broadcast shape of the operands");
    PT_CHECK_MSG(c10::canCast(result.dtype(), self.dtype()),
        op, ": result type ", c10::toString(result.dtype()),
        " can't be cast to the desired output type ", c10::toString(self.dtype()));
    self.copy_(cast_to(result, self.dtype()));
    return self;
}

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

// Unary op: delegates to hot::name_loop() (compiled in hot_loops.cpp) for float32.
// On Elbrus, this allows LCC VLIW scheduling across the full loop body.
// On x86, reduces binary size by eliminating per-TU inline copies.
// vec_body / scalar_fn kept for non-float dispatch and in-place ops.
// FAST PATH: trusted tensors skip contiguous check & dtype dispatch entirely.
// integral_result: what an integral (or Bool) `self` gives — PyTorch either computes in Float
// or, for ops closed over the integers, keeps the dtype.
#define DEFINE_UNARY_OP(name, vec_body, scalar_fn, integral_result) \
inline Tensor name(const Tensor& self) { \
    PT_HOST_FALLBACK(name, self); \
    PT_HOST_FALLBACK(name, self); \
    if (self.is_trusted()) { \
        Tensor result = at::empty(self.sizes()); \
        hot::name##_loop(self.data_ptr<float>(), \
                         result.mutable_data_ptr<float>(), self.numel()); \
        return result; \
    } \
    if (c10::isIntegralType(self.dtype(), /*include_bool=*/true)) return integral_result; \
    Tensor input = self.is_contiguous() ? self : self.contiguous(); \
    Tensor result = empty_like(input); \
    if (input.dtype() == c10::ScalarType::Float) { \
        hot::name##_loop(input.data_ptr<float>(), \
                         result.mutable_data_ptr<float>(), input.numel()); \
        return result; \
    } \
    PT_DISPATCH_FLOATING_TYPES(input.dtype(), #name, [&] { \
        const scalar_t* in = input.data_ptr<scalar_t>(); \
        scalar_t* out = result.mutable_data_ptr<scalar_t>(); \
        int64_t n = input.numel(); \
        for (int64_t i = 0; i < n; ++i) out[i] = scalar_fn<scalar_t>(in[i]); \
    }); \
    return result; \
}

#define DEFINE_UNARY_OP_INPLACE(name, vec_body, scalar_fn) \
inline Tensor& name##_(Tensor& self) { \
    PT_HOST_FALLBACK_INPLACE(name##_, self); \
    if (c10::isIntegralType(self.dtype(), /*include_bool=*/true)) \
        return detail::assign_inplace_result(self, name(self), #name "_"); \
    if (!self.is_contiguous()) { \
        Tensor tmp = name(self); \
        self.copy_(tmp); \
        return self; \
    } \
    if (self.dtype() == c10::ScalarType::Float) { \
        float* data = self.mutable_data_ptr<float>(); \
        int64_t n = self.numel(); \
        constexpr int W = tuda::VecF::width; \
        for (int64_t i = 0; i < n - (n % W); i += W) { \
            tuda::VecF v = tuda::VecF::load(data + i); \
            (vec_body).store(data + i); \
        } \
        for (int64_t i = n - (n % W); i < n; ++i) data[i] = scalar_fn<float>(data[i]); \
        return self; \
    } \
    PT_DISPATCH_FLOATING_TYPES(self.dtype(), #name "_", [&] { \
        scalar_t* data = self.mutable_data_ptr<scalar_t>(); \
        int64_t n = self.numel(); \
        for (int64_t i = 0; i < n; ++i) data[i] = scalar_fn<scalar_t>(data[i]); \
    }); \
    return self; \
}

// neg / abs: defined manually (not via DEFINE_UNARY_OP) because they must
// also accept complex tensors. Real path matches DEFINE_UNARY_OP exactly.
inline Tensor neg(const Tensor& self) {
    PT_HOST_FALLBACK(neg, self);
    if (self.is_trusted()) {
        Tensor result = at::empty(self.sizes());
        hot::neg_loop(self.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), self.numel());
        return result;
    }
    if (c10::isIntegralType(self.dtype(), /*include_bool=*/true))
        return detail::unary_integral(self, "neg", [](auto x) { return -x; });
    if (c10::isComplexType(self.dtype())) {
        Tensor input = self.is_contiguous() ? self : self.contiguous();
        Tensor result = empty(input.sizes(), TensorOptions().dtype(input.dtype()).device(input.device()));
        PT_DISPATCH_COMPLEX_TYPES(input.dtype(), "neg_complex", [&] {
            const scalar_t* in = input.data_ptr<scalar_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();
            int64_t n = input.numel();
            for (int64_t i = 0; i < n; ++i) out[i] = -in[i];
        });
        return result;
    }
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    if (input.dtype() == c10::ScalarType::Float) {
        hot::neg_loop(input.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), input.numel());
        return result;
    }
    PT_DISPATCH_FLOATING_TYPES(input.dtype(), "neg", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = input.numel();
        for (int64_t i = 0; i < n; ++i) out[i] = unary_ops::neg_val<scalar_t>(in[i]);
    });
    return result;
}

inline Tensor abs(const Tensor& self) {
    PT_HOST_FALLBACK(abs, self);
    if (self.is_trusted()) {
        Tensor result = at::empty(self.sizes());
        hot::abs_loop(self.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), self.numel());
        return result;
    }
    if (c10::isIntegralType(self.dtype(), /*include_bool=*/true))
        return detail::unary_integral(self, "abs", [](auto x) { return x < 0 ? -x : x; });
    if (c10::isComplexType(self.dtype())) {
        Tensor input = self.is_contiguous() ? self : self.contiguous();
        c10::ScalarType out_dtype = (input.dtype() == c10::ScalarType::ComplexDouble)
                                    ? c10::ScalarType::Double : c10::ScalarType::Float;
        Tensor result = empty(input.sizes(), TensorOptions().dtype(out_dtype).device(input.device()));
        PT_DISPATCH_COMPLEX_TYPES(input.dtype(), "abs_complex", [&] {
            const scalar_t* in = input.data_ptr<scalar_t>();
            using real_t = decltype(scalar_t().re);
            real_t* out = result.mutable_data_ptr<real_t>();
            int64_t n = input.numel();
            for (int64_t i = 0; i < n; ++i) {
                real_t r = in[i].re;
                real_t im = in[i].im;
                out[i] = std::sqrt(r * r + im * im);
            }
        });
        return result;
    }
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    if (input.dtype() == c10::ScalarType::Float) {
        hot::abs_loop(input.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), input.numel());
        return result;
    }
    PT_DISPATCH_FLOATING_TYPES(input.dtype(), "abs", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = input.numel();
        for (int64_t i = 0; i < n; ++i) out[i] = unary_ops::abs_val<scalar_t>(in[i]);
    });
    return result;
}

// Unary ops with TUDA VecF (portable across AVX2/NEON/E2K/Scalar)
DEFINE_UNARY_OP(sqrt,       tuda::sqrt_vec(v),       unary_ops::sqrt_val,
    sqrt(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(rsqrt,      tuda::rsqrt_vec(v),      unary_ops::rsqrt_val,
    rsqrt(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(square,     tuda::square_vec(v),     unary_ops::square_val,
    detail::unary_integral(self, "square", [](auto x) { return x * x; }))
DEFINE_UNARY_OP(exp,        tuda::exp_vec(v),        unary_ops::exp_val,
    exp(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(log,        tuda::log_vec(v),        unary_ops::log_val,
    log(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(log2,       tuda::log2_vec(v),       unary_ops::log2_val,
    log2(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(log10,      tuda::log10_vec(v),      unary_ops::log10_val,
    log10(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(sin,        tuda::sin_vec(v),        unary_ops::sin_val,
    sin(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(cos,        tuda::cos_vec(v),        unary_ops::cos_val,
    cos(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(tan,        tuda::tan_vec(v),        unary_ops::tan_val,
    tan(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(tanh,       tuda::tanh_vec(v),       unary_ops::tanh_val,
    tanh(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(sigmoid,    tuda::sigmoid_vec(v),    unary_ops::sigmoid_val,
    sigmoid(self.to(c10::ScalarType::Float)))
DEFINE_UNARY_OP(relu,       tuda::relu_vec(v),       unary_ops::relu_val,
    detail::unary_integral(self, "relu", [](auto x) { return x > 0 ? x : 0; }))
DEFINE_UNARY_OP(ceil,       tuda::ceil_vec(v),       unary_ops::ceil_val,
    detail::unary_integral(self, "ceil", [](auto x) { return x; }))
DEFINE_UNARY_OP(floor,      tuda::floor_vec(v),      unary_ops::floor_val,
    detail::unary_integral(self, "floor", [](auto x) { return x; }))
DEFINE_UNARY_OP(round,      tuda::round_vec(v),      unary_ops::round_val,
    detail::unary_integral(self, "round", [](auto x) { return x; }))
DEFINE_UNARY_OP(sign,       tuda::sign_vec(v),       unary_ops::sign_val,
    self.dtype() == c10::ScalarType::Bool ? self.clone() : detail::unary_integral(self, "sign", [](auto x) { return (x > 0) - (x < 0); }))
DEFINE_UNARY_OP(reciprocal, tuda::reciprocal_vec(v), unary_ops::reciprocal_val,
    reciprocal(self.to(c10::ScalarType::Float)))

// In-place variants
DEFINE_UNARY_OP_INPLACE(neg,     tuda::neg_vec(v),        unary_ops::neg_val)
DEFINE_UNARY_OP_INPLACE(abs,     tuda::abs_vec(v),        unary_ops::abs_val)
DEFINE_UNARY_OP_INPLACE(sqrt,    tuda::sqrt_vec(v),       unary_ops::sqrt_val)
DEFINE_UNARY_OP_INPLACE(exp,     tuda::exp_vec(v),        unary_ops::exp_val)
DEFINE_UNARY_OP_INPLACE(log,     tuda::log_vec(v),        unary_ops::log_val)
DEFINE_UNARY_OP_INPLACE(sin,     tuda::sin_vec(v),        unary_ops::sin_val)
DEFINE_UNARY_OP_INPLACE(cos,     tuda::cos_vec(v),        unary_ops::cos_val)
DEFINE_UNARY_OP_INPLACE(tanh,    tuda::tanh_vec(v),       unary_ops::tanh_val)
DEFINE_UNARY_OP_INPLACE(sigmoid, tuda::sigmoid_vec(v),    unary_ops::sigmoid_val)
DEFINE_UNARY_OP_INPLACE(relu,    tuda::relu_vec(v),       unary_ops::relu_val)
DEFINE_UNARY_OP_INPLACE(ceil,    tuda::ceil_vec(v),       unary_ops::ceil_val)
DEFINE_UNARY_OP_INPLACE(floor,   tuda::floor_vec(v),      unary_ops::floor_val)
DEFINE_UNARY_OP_INPLACE(round,   tuda::round_vec(v),      unary_ops::round_val)

#undef DEFINE_UNARY_OP
#undef DEFINE_UNARY_OP_INPLACE

// ============================================================================
// Complex-specific unary ops: conj, real, imag
// (neg/abs already accept complex via the explicit definitions above.)
// ============================================================================

// conj(z) = (re, -im). Defined only for complex tensors.
inline Tensor conj(const Tensor& self) {
    PT_HOST_FALLBACK(conj, self);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty(input.sizes(), TensorOptions().dtype(input.dtype()).device(input.device()));
    PT_DISPATCH_COMPLEX_TYPES(input.dtype(), "conj", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = input.numel();
        for (int64_t i = 0; i < n; ++i) { out[i].re = in[i].re; out[i].im = -in[i].im; }
    });
    return result;
}

// real(z) = re. Returns Float for ComplexFloat, Double for ComplexDouble.
inline Tensor real(const Tensor& self) {
    PT_HOST_FALLBACK(real, self);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    c10::ScalarType out_dtype = (input.dtype() == c10::ScalarType::ComplexDouble)
                                ? c10::ScalarType::Double : c10::ScalarType::Float;
    Tensor result = empty(input.sizes(), TensorOptions().dtype(out_dtype).device(input.device()));
    PT_DISPATCH_COMPLEX_TYPES(input.dtype(), "real", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        using real_t = decltype(scalar_t().re);
        real_t* out = result.mutable_data_ptr<real_t>();
        int64_t n = input.numel();
        for (int64_t i = 0; i < n; ++i) out[i] = in[i].re;
    });
    return result;
}

// imag(z) = im.
inline Tensor imag(const Tensor& self) {
    PT_HOST_FALLBACK(imag, self);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    c10::ScalarType out_dtype = (input.dtype() == c10::ScalarType::ComplexDouble)
                                ? c10::ScalarType::Double : c10::ScalarType::Float;
    Tensor result = empty(input.sizes(), TensorOptions().dtype(out_dtype).device(input.device()));
    PT_DISPATCH_COMPLEX_TYPES(input.dtype(), "imag", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        using real_t = decltype(scalar_t().re);
        real_t* out = result.mutable_data_ptr<real_t>();
        int64_t n = input.numel();
        for (int64_t i = 0; i < n; ++i) out[i] = in[i].im;
    });
    return result;
}

// Zero and fill
inline Tensor& zero_(Tensor& self) {
    PT_HOST_FALLBACK_INPLACE(zero_, self);
    if (self.is_contiguous()) {
        // For large tensors, parallelize via typed zero-fill
        int64_t n = self.numel();
        {
            if (n > 0) std::memset(self.data_ptr(), 0, self.nbytes());   // A02: empty -> null data
        }
    } else {
        PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "zero_", [&] {
            scalar_t* base = self.mutable_data_ptr<scalar_t>();
            int64_t n = self.numel();
            int64_t ndim = self.dim();
            auto sz = self.sizes();
            auto st = self.strides();
            for (int64_t flat = 0; flat < n; ++flat) {
                int64_t offset = 0;
                int64_t rem = flat;
                for (int64_t d = ndim - 1; d >= 0; --d) {
                    int64_t idx = rem % sz[d];
                    rem /= sz[d];
                    offset += idx * st[d];
                }
                base[offset] = 0;
            }
        });
    }
    return self;
}

inline Tensor& fill_(Tensor& self, Scalar value) {
    PT_HOST_FALLBACK_INPLACE(fill_, self, value);
    // SIMD fast path for contiguous float
    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        float fval = static_cast<float>(value.toDouble());
        int64_t n = self.numel();
        tuda::vec_fill(data, fval, n);
        return self;
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "fill_", [&] {
        scalar_t val = value.to<scalar_t>();
        if (self.is_contiguous()) {
            scalar_t* data = self.mutable_data_ptr<scalar_t>();
            int64_t numel = self.numel();
            for (int64_t i = 0; i < numel; ++i) data[i] = val;
        } else {
            scalar_t* base = self.mutable_data_ptr<scalar_t>();
            int64_t n = self.numel();
            int64_t ndim = self.dim();
            auto sz = self.sizes();
            auto st = self.strides();
            for (int64_t flat = 0; flat < n; ++flat) {
                int64_t offset = 0;
                int64_t rem = flat;
                for (int64_t d = ndim - 1; d >= 0; --d) {
                    int64_t idx = rem % sz[d];
                    rem /= sz[d];
                    offset += idx * st[d];
                }
                base[offset] = val;
            }
        }
    });
    return self;
}

// ============================================================================
// Clamp Operations
// ============================================================================

// clamp(self, min_val, max_val) — element-wise clamp
inline Tensor clamp(const Tensor& self, Scalar min_val, Scalar max_val) {
    PT_HOST_FALLBACK(clamp, self, min_val, max_val);
    // A02: an integral tensor clamped with a floating-point bound computes in Float
    // (PyTorch: Long.clamp(0.5, 2.5) -> Float [1, 2, 2.5]); previously the bounds were
    // truncated to integers and the result stayed integral.
    if (c10::isIntegralType(self.dtype(), true) &&
        (min_val.isFloatingPoint() || max_val.isFloatingPoint())) {
        return clamp(self.to(c10::ScalarType::Float), min_val, max_val);
    }
    if (self.dtype() == c10::ScalarType::Bool) return clamp(self.to(c10::ScalarType::Long), min_val, max_val);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    PT_DISPATCH_ALL_TYPES(input.dtype(), "clamp", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        scalar_t lo = min_val.to<scalar_t>();
        scalar_t hi = max_val.to<scalar_t>();
        int64_t n = input.numel();

        for (int64_t i = 0; i < n; ++i) {
            out[i] = std::min(std::max(in[i], lo), hi);
        }
    });
    return result;
}

// clamp with optional min/max
inline Tensor clamp(const Tensor& self, std::optional<Scalar> min_opt, std::optional<Scalar> max_opt) {
    PT_HOST_FALLBACK(clamp, self, min_opt, max_opt);
    if (c10::isIntegralType(self.dtype(), true) &&
        ((min_opt && min_opt->isFloatingPoint()) || (max_opt && max_opt->isFloatingPoint()))) {
        return clamp(self.to(c10::ScalarType::Float), min_opt, max_opt);   // A02: see above
    }
    if (self.dtype() == c10::ScalarType::Bool) return clamp(self.to(c10::ScalarType::Long), min_opt, max_opt);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    PT_DISPATCH_ALL_TYPES(input.dtype(), "clamp_opt", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = input.numel();
        bool has_min = min_opt.has_value();
        bool has_max = max_opt.has_value();
        scalar_t lo = has_min ? min_opt->to<scalar_t>() : scalar_t(0);
        scalar_t hi = has_max ? max_opt->to<scalar_t>() : scalar_t(0);
        // A02: apply only the bounds that were given (an absent bound used to be a finite
        // numeric_limits value, which clipped +/-inf for floating tensors).
        for (int64_t i = 0; i < n; ++i) {
            scalar_t v = in[i];
            if (has_min) v = std::max(v, lo);
            if (has_max) v = std::min(v, hi);
            out[i] = v;
        }
    });
    return result;
}

// In-place clamp
inline Tensor& clamp_(Tensor& self, Scalar min_val, Scalar max_val) {
    PT_HOST_FALLBACK_INPLACE(clamp_, self, min_val, max_val);
    // A02: an in-place op cannot change self's dtype; for an integral self a floating bound
    // was silently truncated. PyTorch refuses (result type Float can't be cast to Long).
    PT_CHECK_MSG(!(c10::isIntegralType(self.dtype(), true) &&
                   (min_val.isFloatingPoint() || max_val.isFloatingPoint())),
        "clamp_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));
    if (!self.is_contiguous()) {
        Tensor tmp = clamp(self, min_val, max_val);
        self.copy_(tmp);
        return self;
    }
    PT_DISPATCH_ALL_TYPES(self.dtype(), "clamp_", [&] {
        scalar_t* data = self.mutable_data_ptr<scalar_t>();
        scalar_t lo = min_val.to<scalar_t>();
        scalar_t hi = max_val.to<scalar_t>();
        int64_t n = self.numel();
        for (int64_t i = 0; i < n; ++i) {
            data[i] = std::min(std::max(data[i], lo), hi);
        }
    });
    return self;
}

inline Tensor clamp_min(const Tensor& self, Scalar min_val) {
    // A02 fix: the old sentinel upper bound Scalar(DBL_MAX) went through
    // static_cast<scalar_t>(DBL_MAX) — undefined for integral types; on x86-64 it produces
    // INT64_MIN, so Long.clamp_min(0) returned INT64_MIN everywhere. Use a one-sided clamp.
    return clamp(self, std::optional<Scalar>(min_val), std::optional<Scalar>());
}

inline Tensor clamp_max(const Tensor& self, Scalar max_val) {
    return clamp(self, std::optional<Scalar>(), std::optional<Scalar>(max_val));
}

// ============================================================================
// Matrix Triangle and Diagonal Operations
// ============================================================================

// Upper triangular
inline Tensor triu(const Tensor& self, int64_t diagonal = 0) {
    PT_HOST_FALLBACK(triu, self, diagonal);
    PT_CHECK(self.dim() == 2);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = zeros_like(input);
    int64_t rows = input.size(0);
    int64_t cols = input.size(1);
    PT_DISPATCH_ALL_TYPES_AND_BOOL(input.dtype(), "triu", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = std::max((int64_t)0, i + diagonal); j < cols; ++j) {
                out[i * cols + j] = in[i * cols + j];
            }
        }
    });
    return result;
}

// Lower triangular
inline Tensor tril(const Tensor& self, int64_t diagonal = 0) {
    PT_HOST_FALLBACK(tril, self, diagonal);
    PT_CHECK(self.dim() == 2);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = zeros_like(input);
    int64_t rows = input.size(0);
    int64_t cols = input.size(1);
    PT_DISPATCH_ALL_TYPES_AND_BOOL(input.dtype(), "tril", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < rows; ++i) {
            for (int64_t j = 0; j <= std::min(i + diagonal, cols - 1); ++j) {
                if (j >= 0) out[i * cols + j] = in[i * cols + j];
            }
        }
    });
    return result;
}

// Diagonal extraction (2D->1D) or diagonal matrix creation (1D->2D)
inline Tensor diag(const Tensor& self, int64_t diagonal = 0) {
    PT_HOST_FALLBACK(diag, self, diagonal);
    if (self.dim() == 1) {
        // Create 2D diagonal matrix from 1D
        int64_t n = self.size(0) + std::abs(diagonal);
        Tensor result = zeros({n, n}, TensorOptions().dtype(self.dtype()).device(self.device()));
        Tensor input = self.is_contiguous() ? self : self.contiguous();
        PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "diag_1d", [&] {
            const scalar_t* in = input.data_ptr<scalar_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();
            for (int64_t i = 0; i < self.size(0); ++i) {
                int64_t r = (diagonal >= 0) ? i : i - diagonal;
                int64_t c = (diagonal >= 0) ? i + diagonal : i;
                out[r * n + c] = in[i];
            }
        });
        return result;
    } else if (self.dim() == 2) {
        // Extract diagonal from 2D
        int64_t rows = self.size(0);
        int64_t cols = self.size(1);
        int64_t diag_size;
        if (diagonal >= 0) {
            diag_size = std::min(rows, cols - diagonal);
        } else {
            diag_size = std::min(rows + diagonal, cols);
        }
        if (diag_size <= 0) return zeros({0}, TensorOptions().dtype(self.dtype()).device(self.device()));
        Tensor input = self.is_contiguous() ? self : self.contiguous();
        Tensor result = empty({diag_size}, TensorOptions().dtype(self.dtype()).device(self.device()));
        PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "diag_2d", [&] {
            const scalar_t* in = input.data_ptr<scalar_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();
            for (int64_t i = 0; i < diag_size; ++i) {
                int64_t r = (diagonal >= 0) ? i : i - diagonal;
                int64_t c = (diagonal >= 0) ? i + diagonal : i;
                out[i] = in[r * cols + c];
            }
        });
        return result;
    }
    PT_CHECK_MSG(false, "diag: expected 1D or 2D tensor");
    return Tensor();
}

// ============================================================================
// Binary Operations Implementation
// ============================================================================

// Tensor + Tensor with broadcasting
inline Tensor add(const Tensor& self, const Tensor& other, Scalar alpha = 1) {
    PT_HOST_FALLBACK(add, self, other, alpha);
    // FAST PATH: trusted tensors skip all dtype/contiguous/device checks
    if (self.is_trusted() && other.is_trusted() && self.sizes() == other.sizes()) {
        Tensor result = at::empty(self.sizes());
        hot::add_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel(),
                      static_cast<float>(alpha.toDouble()));
        return result;
    }

    // Ultra-fast path: float, same shape, contiguous — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float && other.dtype() == c10::ScalarType::Float &&
        self.sizes() == other.sizes() && self.is_contiguous() && other.is_contiguous()) {
        Tensor result = empty_like(self);
        hot::add_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel(),
                      static_cast<float>(alpha.toDouble()));
        return result;
    }

    // SIMD broadcast fast path: [*, N] + [N] (bias addition pattern)
    if (self.dtype() == c10::ScalarType::Float && other.dtype() == c10::ScalarType::Float &&
        self.is_contiguous() && other.is_contiguous() && other.dim() == 1 &&
        self.dim() >= 2 && self.size(-1) == other.size(0)) {
        Tensor result = empty_like(self);
        int64_t inner = other.size(0);
        int64_t outer = self.numel() / inner;
        hot::add_broadcast_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                                result.mutable_data_ptr<float>(), outer, inner,
                                static_cast<float>(alpha.toDouble()));
        return result;
    }

    // General path with broadcasting and type promotion
    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes());
    c10::ScalarType result_dtype = c10::promoteTypes(self.dtype(), other.dtype());
    // A02: a fractional alpha cannot be represented for an integral result (PyTorch rejects
    // it); previously alpha.to<int>() silently truncated it (e.g. 0.5 -> 0).
    PT_CHECK_MSG(!(c10::isIntegralType(result_dtype, true) && alpha.isFloatingPoint() &&
                   alpha.toDouble() != std::trunc(alpha.toDouble())),
        "add: for integral input tensors, alpha must be an integer, got ", alpha.toDouble());
    Tensor result = empty(result_shape, TensorOptions().dtype(result_dtype).device(self.device()));
    // A02: read both operands in the result dtype (previously the narrower one was read
    // through the wider pointer: heap out-of-bounds read + garbage).
    const Tensor self_p = detail::cast_to(self, result_dtype);
    const Tensor other_p = detail::cast_to(other, result_dtype);

    if (c10::isComplexType(result_dtype)) {
        Tensor a_c = self_p.contiguous();
        Tensor b_c = other_p.contiguous();
        double alpha_d = alpha.toDouble();
        PT_DISPATCH_COMPLEX_TYPES(result_dtype, "add_complex", [&] {
            // c10::complex has a complex(double) ctor.
            scalar_t alpha_val(alpha_d);
            const scalar_t* ap = a_c.data_ptr<scalar_t>();
            const scalar_t* bp = b_c.data_ptr<scalar_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();
            int64_t n = result.numel();
            if (a_c.sizes() == b_c.sizes()) {
                for (int64_t i = 0; i < n; ++i) out[i] = ap[i] + alpha_val * bp[i];
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    int64_t idx_a = detail::broadcast_index(i, result.sizes(), a_c.sizes(), a_c.strides());
                    int64_t idx_b = detail::broadcast_index(i, result.sizes(), b_c.sizes(), b_c.strides());
                    out[i] = ap[idx_a] + alpha_val * bp[idx_b];
                }
            }
        });
        return result;
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(result_dtype, "add", [&] {
        scalar_t alpha_val = alpha.to<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = result.numel();

        if (self_p.sizes() == other_p.sizes() && self_p.is_contiguous() && other_p.is_contiguous()) {
            const scalar_t* a = self_p.data_ptr<scalar_t>();
            const scalar_t* b = other_p.data_ptr<scalar_t>();

            for (int64_t i = 0; i < n; ++i) out[i] = a[i] + alpha_val * b[i];
        } else {
            const scalar_t* a = self_p.data_ptr<scalar_t>();
            const scalar_t* b = other_p.data_ptr<scalar_t>();

            for (int64_t i = 0; i < n; ++i) {
                int64_t idx_a = detail::broadcast_index(i, result.sizes(), self_p.sizes(), self_p.strides());
                int64_t idx_b = detail::broadcast_index(i, result.sizes(), other_p.sizes(), other_p.strides());
                out[i] = a[idx_a] + alpha_val * b[idx_b];
            }
        }
    });

    return result;
}

inline Tensor sub(const Tensor& self, const Tensor& other, Scalar alpha = 1) {
    PT_HOST_FALLBACK(sub, self, other, alpha);
    // FAST PATH: trusted tensors skip all checks
    if (self.is_trusted() && other.is_trusted() && self.sizes() == other.sizes() && alpha.toDouble() == 1.0) {
        Tensor result = at::empty(self.sizes());
        hot::sub_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel());
        return result;
    }

    // Fast path: float, same shape, contiguous — delegate to hot_loops.cpp
    if (alpha.toDouble() == 1.0 &&
        self.dtype() == c10::ScalarType::Float && other.dtype() == c10::ScalarType::Float &&
        self.sizes() == other.sizes() && self.is_contiguous() && other.is_contiguous()) {
        Tensor result = empty_like(self);
        hot::sub_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel());
        return result;
    }
    PT_CHECK_MSG(self.dtype() != c10::ScalarType::Bool || other.dtype() != c10::ScalarType::Bool,
        "sub: subtraction with two bool tensors is not supported, use logical_xor");
    return add(self, other, Scalar(-alpha.toDouble()));
}

inline Tensor mul(const Tensor& self, const Tensor& other) {
    PT_HOST_FALLBACK(mul, self, other);
    // FAST PATH: trusted tensors skip all checks
    if (self.is_trusted() && other.is_trusted() && self.sizes() == other.sizes()) {
        Tensor result = at::empty(self.sizes());
        hot::mul_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel());
        return result;
    }

    // Ultra-fast path: float, same shape, contiguous — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float && other.dtype() == c10::ScalarType::Float &&
        self.sizes() == other.sizes() && self.is_contiguous() && other.is_contiguous()) {
        Tensor result = empty_like(self);
        hot::mul_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel());
        return result;
    }

    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes());
    c10::ScalarType result_dtype = c10::promoteTypes(self.dtype(), other.dtype());
    Tensor result = empty(result_shape, TensorOptions().dtype(result_dtype).device(self.device()));
    // A02: read both operands in the result dtype (see add()).
    const Tensor self_p = detail::cast_to(self, result_dtype);
    const Tensor other_p = detail::cast_to(other, result_dtype);

    if (c10::isComplexType(result_dtype)) {
        Tensor a_c = self_p.contiguous();
        Tensor b_c = other_p.contiguous();
        PT_DISPATCH_COMPLEX_TYPES(result_dtype, "mul_complex", [&] {
            const scalar_t* ap = a_c.data_ptr<scalar_t>();
            const scalar_t* bp = b_c.data_ptr<scalar_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();
            int64_t n = result.numel();
            if (a_c.sizes() == b_c.sizes()) {
                for (int64_t i = 0; i < n; ++i) out[i] = ap[i] * bp[i];
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    int64_t idx_a = detail::broadcast_index(i, result.sizes(), a_c.sizes(), a_c.strides());
                    int64_t idx_b = detail::broadcast_index(i, result.sizes(), b_c.sizes(), b_c.strides());
                    out[i] = ap[idx_a] * bp[idx_b];
                }
            }
        });
        return result;
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(result_dtype, "mul", [&] {
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = result.numel();

        if (self_p.sizes() == other_p.sizes() && self_p.is_contiguous() && other_p.is_contiguous()) {
            const scalar_t* a = self_p.data_ptr<scalar_t>();
            const scalar_t* b = other_p.data_ptr<scalar_t>();

            for (int64_t i = 0; i < n; ++i) out[i] = a[i] * b[i];
        } else {
            const scalar_t* a = self_p.data_ptr<scalar_t>();
            const scalar_t* b = other_p.data_ptr<scalar_t>();

            for (int64_t i = 0; i < n; ++i) {
                int64_t idx_a = detail::broadcast_index(i, result.sizes(), self_p.sizes(), self_p.strides());
                int64_t idx_b = detail::broadcast_index(i, result.sizes(), other_p.sizes(), other_p.strides());
                out[i] = a[idx_a] * b[idx_b];
            }
        }
    });

    return result;
}

inline Tensor div(const Tensor& self, const Tensor& other) {
    PT_HOST_FALLBACK(div, self, other);
    // FAST PATH: trusted tensors skip all checks
    if (self.is_trusted() && other.is_trusted() && self.sizes() == other.sizes()) {
        Tensor result = at::empty(self.sizes());
        hot::div_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel());
        return result;
    }

    // Ultra-fast path: float, same shape, contiguous — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float && other.dtype() == c10::ScalarType::Float &&
        self.sizes() == other.sizes() && self.is_contiguous() && other.is_contiguous()) {
        Tensor result = empty_like(self);
        hot::div_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      result.mutable_data_ptr<float>(), result.numel());
        return result;
    }

    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes());
    c10::ScalarType result_dtype = c10::promoteTypes(self.dtype(), other.dtype());

    if (c10::isIntegralType(result_dtype, true)) {
        result_dtype = c10::ScalarType::Float;
    }

    Tensor result = empty(result_shape, TensorOptions().dtype(result_dtype).device(self.device()));
    // A02: true division of integral inputs used to read the int32/int64 buffers as float
    // (garbage; Long buffers were half-read). Convert operands to the result dtype first.
    const Tensor self_p = detail::cast_to(self, result_dtype);
    const Tensor other_p = detail::cast_to(other, result_dtype);

    if (c10::isComplexType(result_dtype)) {
        Tensor a_c = self_p.contiguous();
        Tensor b_c = other_p.contiguous();
        PT_DISPATCH_COMPLEX_TYPES(result_dtype, "div_complex", [&] {
            const scalar_t* ap = a_c.data_ptr<scalar_t>();
            const scalar_t* bp = b_c.data_ptr<scalar_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();
            int64_t n = result.numel();
            if (a_c.sizes() == b_c.sizes()) {
                for (int64_t i = 0; i < n; ++i) out[i] = ap[i] / bp[i];
            } else {
                for (int64_t i = 0; i < n; ++i) {
                    int64_t idx_a = detail::broadcast_index(i, result.sizes(), a_c.sizes(), a_c.strides());
                    int64_t idx_b = detail::broadcast_index(i, result.sizes(), b_c.sizes(), b_c.strides());
                    out[i] = ap[idx_a] / bp[idx_b];
                }
            }
        });
        return result;
    }

    PT_DISPATCH_FLOATING_TYPES(result_dtype, "div", [&] {
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        int64_t n = result.numel();

        if (self_p.sizes() == other_p.sizes() && self_p.is_contiguous() && other_p.is_contiguous()) {
            const scalar_t* a = self_p.data_ptr<scalar_t>();
            const scalar_t* b = other_p.data_ptr<scalar_t>();

            for (int64_t i = 0; i < n; ++i) out[i] = a[i] / b[i];
        } else {
            const scalar_t* a = self_p.data_ptr<scalar_t>();
            const scalar_t* b = other_p.data_ptr<scalar_t>();

            for (int64_t i = 0; i < n; ++i) {
                int64_t idx_a = detail::broadcast_index(i, result.sizes(), self_p.sizes(), self_p.strides());
                int64_t idx_b = detail::broadcast_index(i, result.sizes(), other_p.sizes(), other_p.strides());
                out[i] = a[idx_a] / b[idx_b];
            }
        }
    });

    return result;
}

// Tensor + Scalar
inline Tensor add(const Tensor& self, Scalar other, Scalar alpha = 1) {
    PT_HOST_FALLBACK(add, self, other, alpha);
    // FAST PATH: trusted tensors skip contiguous check & dtype dispatch
    if (self.is_trusted()) {
        Tensor result = at::empty(self.sizes());
        const float* in = self.data_ptr<float>();
        float* out = result.mutable_data_ptr<float>();
        float fval = static_cast<float>(other.toDouble() * alpha.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(fval);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(in+i) + vval).store(out+i);
        for (; i < n; ++i) out[i] = in[i] + fval;
        return result;
    }

    // A02: an integral tensor plus a floating-point scalar computes in Float (PyTorch:
    // Long + 2.5 -> Float [3.5, ...]); previously 2.5 was truncated to 2 and the result stayed Long.
    const c10::ScalarType dt = c10::promoteTypes(detail::scalar_op_dtype(self, other),
                                                 detail::scalar_op_dtype(self, alpha));
    if (dt != self.dtype()) return add(self.to(dt), other, alpha);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    double val = other.toDouble() * alpha.toDouble();

    if (input.dtype() == c10::ScalarType::Float) {
        const float* in = input.data_ptr<float>();
        float* out = result.mutable_data_ptr<float>();
        float fval = static_cast<float>(val);
        tuda::VecF vval = tuda::VecF::broadcast(fval);
        constexpr int W = tuda::VecF::width;
        int64_t n = input.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(in+i) + vval).store(out+i);
        for (; i < n; ++i) out[i] = in[i] + fval;
        return result;
    }

    PT_DISPATCH_ALL_TYPES(input.dtype(), "add_scalar", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        // A02: integral scalars are combined in int64 (exact beyond 2^53; an out-of-range
        // value wraps like PyTorch instead of an undefined double->uint8 conversion).
        scalar_t scalar_val = (!other.isFloatingPoint() && !alpha.isFloatingPoint())
            ? static_cast<scalar_t>(other.toLong() * alpha.toLong())
            : static_cast<scalar_t>(val);
        int64_t n = input.numel();

        for (int64_t i = 0; i < n; ++i) out[i] = in[i] + scalar_val;
    });

    return result;
}

inline Tensor sub(const Tensor& self, Scalar other, Scalar alpha = 1) {
    // A02: negate within the scalar's own category; negating through double made an integer
    // scalar floating, which (with the wrapped-number rule) would turn Long - 1 into Float.
    Scalar neg = other.isFloatingPoint() ? Scalar(-other.toDouble())
                                         : Scalar(static_cast<int64_t>(-other.toLong()));
    return add(self, neg, alpha);
}

inline Tensor mul(const Tensor& self, Scalar other) {
    PT_HOST_FALLBACK(mul, self, other);
    // FAST PATH: trusted tensors skip contiguous check & dtype dispatch
    if (self.is_trusted()) {
        Tensor result = at::empty(self.sizes());
        const float* in = self.data_ptr<float>();
        float* out = result.mutable_data_ptr<float>();
        float fval = static_cast<float>(other.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(fval);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(in+i) * vval).store(out+i);
        for (; i < n; ++i) out[i] = in[i] * fval;
        return result;
    }

    // A02: Long * 0.5 -> Float (PyTorch); previously 0.5 was truncated to 0 -> all zeros.
    if (detail::scalar_op_dtype(self, other) != self.dtype()) {
        return mul(self.to(detail::scalar_op_dtype(self, other)), other);
    }

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);

    if (input.dtype() == c10::ScalarType::Float) {
        const float* in = input.data_ptr<float>();
        float* out = result.mutable_data_ptr<float>();
        float fval = static_cast<float>(other.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(fval);
        constexpr int W = tuda::VecF::width;
        int64_t n = input.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(in+i) * vval).store(out+i);
        for (; i < n; ++i) out[i] = in[i] * fval;
        return result;
    }

    PT_DISPATCH_ALL_TYPES(input.dtype(), "mul_scalar", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        scalar_t scalar_val = other.to<scalar_t>();
        int64_t n = input.numel();

        for (int64_t i = 0; i < n; ++i) out[i] = in[i] * scalar_val;
    });

    return result;
}

inline Tensor div(const Tensor& self, Scalar other) {
    // A02: true division of an integral tensor returns Float (PyTorch: Long / 2 -> [0.5, 1, 1.5]).
    // Previously 1/2 = 0.5 was truncated to an integer multiplier 0, so x_int / 2 gave zeros.
    if (c10::isIntegralType(self.dtype(), true)) {
        return mul(self.to(c10::ScalarType::Float), Scalar(1.0 / other.toDouble()));
    }
    return mul(self, Scalar(1.0 / other.toDouble()));
}

inline Tensor pow(const Tensor& self, Scalar exponent) {
    PT_HOST_FALLBACK(pow, self, exponent);
    if (c10::isIntegralType(self.dtype(), /*include_bool=*/true)) {
        const c10::ScalarType dt = detail::scalar_op_dtype(self, exponent);
        if (dt != self.dtype()) return pow(self.to(dt), exponent);
        const int64_t e = exponent.toLong();
        PT_CHECK_MSG(e >= 0, "pow: integers to negative integer powers are not allowed");
        return detail::unary_integral(self, "pow", [e](auto x) { return detail::integral_pow(x, e); });
    }
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);

    PT_DISPATCH_FLOATING_TYPES(input.dtype(), "pow", [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        double exp_val = exponent.toDouble();
        int64_t n = input.numel();

        // Common exponents without libm: vectorizable, and 0.5 is sqrt (NaN for -inf) as in PyTorch.
        auto apply = [&](auto f) {
            for (int64_t i = 0; i < n; ++i) out[i] = static_cast<scalar_t>(f(in[i]));
        };
        if (exp_val == 2.0)       apply([](scalar_t x) { return x * x; });
        else if (exp_val == 1.0)  apply([](scalar_t x) { return x; });
        else if (exp_val == 3.0)  apply([](scalar_t x) { const double d = static_cast<double>(x); return d * d * d; });
        else if (exp_val == 0.5)  apply([](scalar_t x) { return std::sqrt(x); });
        else if (exp_val == -0.5) apply([](scalar_t x) { return 1.0 / std::sqrt(static_cast<double>(x)); });
        else if (exp_val == -1.0) apply([](scalar_t x) { return scalar_t(1) / x; });
        else if (exp_val == -2.0) apply([](scalar_t x) { const double d = static_cast<double>(x); return 1.0 / (d * d); });
        else apply([exp_val](scalar_t x) { return std::pow(static_cast<double>(x), exp_val); });
    });

    return result;
}

inline Tensor pow(const Tensor& self, const Tensor& exponent) {
    PT_HOST_FALLBACK(pow, self, exponent);
    auto result_shape = detail::broadcast_shapes(self.sizes(), exponent.sizes());
    // A02: PyTorch promotes base/exponent to a common dtype. The exponent used to be read
    // through the base's scalar_t (OOB for a narrower exponent dtype), and the same-shape
    // branch read both buffers linearly, ignoring strides (wrong values for transposed/sliced
    // views, OOB for zero-stride expanded tensors).
    c10::ScalarType result_dtype = c10::promoteTypes(self.dtype(), exponent.dtype());
    const Tensor self_p = detail::cast_to(self, result_dtype);
    const Tensor exp_p = detail::cast_to(exponent, result_dtype);
    Tensor result = empty(result_shape, TensorOptions().dtype(result_dtype).device(self.device()));

    PT_DISPATCH_FLOATING_TYPES(result_dtype, "pow_tensor", [&] {
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        const scalar_t* base = self_p.data_ptr<scalar_t>();
        const scalar_t* exp = exp_p.data_ptr<scalar_t>();
        int64_t n = result.numel();

        if (self_p.sizes() == exp_p.sizes() && self_p.is_contiguous() && exp_p.is_contiguous()) {
            for (int64_t i = 0; i < n; ++i) {
                out[i] = static_cast<scalar_t>(std::pow(
                    static_cast<double>(base[i]),
                    static_cast<double>(exp[i])
                ));
            }
        } else {
            for (int64_t i = 0; i < n; ++i) {
                int64_t idx_a = detail::broadcast_index(i, result.sizes(), self_p.sizes(), self_p.strides());
                int64_t idx_b = detail::broadcast_index(i, result.sizes(), exp_p.sizes(), exp_p.strides());
                out[i] = static_cast<scalar_t>(std::pow(
                    static_cast<double>(base[idx_a]),
                    static_cast<double>(exp[idx_b])
                ));
            }
        }
    });

    return result;
}

// In-place operations
//
// A02: an in-place binary op with a broadcast `other` or a different dtype is computed
// out-of-place (the out-of-place op promotes and broadcasts) and written back only when the
// result has self's shape and may be cast to self's dtype — PyTorch semantics
// (x.add_(bias[N]) works; Long.add_(Float) is refused). Previously:
//   * the trusted fast path ran axpy over self.numel() elements of `other` WITHOUT a shape
//     check (x[4,4].add_(b[4]) read 12 floats past b: heap out-of-bounds read);
//   * the Float fast path did not check other's dtype (a Double buffer was read as float);
//   * the generic path read `other` through self's scalar_t (narrower other -> OOB read).
// The same-shape same-dtype fast paths are unchanged.
inline Tensor& add_(Tensor& self, const Tensor& other, Scalar alpha = 1) {
    PT_HOST_FALLBACK_INPLACE(add_, self, other, alpha);
    if (self.sizes() != other.sizes() || self.dtype() != other.dtype()) {
        return detail::assign_inplace_result(self, add(self, other, alpha), "add_");
    }

    // FAST PATH: trusted tensors (float32/contiguous/CPU); shape & dtype checked above.
    if (self.is_trusted() && other.is_trusted()) {
        hot::axpy_inplace(self.mutable_data_ptr<float>(),
                          static_cast<float>(alpha.toDouble()),
                          other.data_ptr<float>(), self.numel());
        return self;
    }

    PT_CHECK_MSG(!(c10::isIntegralType(self.dtype(), true) && alpha.isFloatingPoint() &&
                   alpha.toDouble() != std::trunc(alpha.toDouble())),
        "add_: for integral input tensors, alpha must be an integer, got ", alpha.toDouble());

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous() && other.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        const float* other_data = other.data_ptr<float>();
        float alpha_val = static_cast<float>(alpha.toDouble());
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        if (alpha_val == 1.0f) {
            for (; i + W <= n; i += W)
                (tuda::VecF::load(data+i) + tuda::VecF::load(other_data+i)).store(data+i);
        } else {
            tuda::VecF va = tuda::VecF::broadcast(alpha_val);
            for (; i + W <= n; i += W)
                tuda::VecF::fmadd(va, tuda::VecF::load(other_data+i), tuda::VecF::load(data+i)).store(data+i);
        }
        for (; i < n; ++i) data[i] += alpha_val * other_data[i];
        return self;
    }

    // Generic path: ensure contiguous for sequential data[i] access
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    Tensor other_c = other.is_contiguous() ? other : other.contiguous();
    PT_DISPATCH_ALL_TYPES(self_c.dtype(), "add_", [&] {
        scalar_t* data = self_c.mutable_data_ptr<scalar_t>();
        const scalar_t* other_data = other_c.data_ptr<scalar_t>();
        scalar_t alpha_val = alpha.to<scalar_t>();
        int64_t n = self_c.numel();

        for (int64_t i = 0; i < n; ++i) data[i] += alpha_val * other_data[i];
    });
    if (!self.is_contiguous()) {
        self.copy_(self_c);
    }

    return self;
}

inline Tensor& sub_(Tensor& self, const Tensor& other, Scalar alpha = 1) {
    return add_(self, other, Scalar(-alpha.toDouble()));
}

inline Tensor& mul_(Tensor& self, const Tensor& other) {
    PT_HOST_FALLBACK_INPLACE(mul_, self, other);
    // A02: see add_ — broadcast / mixed dtype via the out-of-place op + checked write-back.
    if (self.sizes() != other.sizes() || self.dtype() != other.dtype()) {
        return detail::assign_inplace_result(self, mul(self, other), "mul_");
    }

    // FAST PATH: trusted tensors (float32/contiguous/CPU); shape & dtype checked above.
    if (self.is_trusted() && other.is_trusted()) {
        hot::mul_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      self.mutable_data_ptr<float>(), self.numel());
        return self;
    }

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous() && other.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        const float* other_data = other.data_ptr<float>();
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(data+i) * tuda::VecF::load(other_data+i)).store(data+i);
        for (; i < n; ++i) data[i] *= other_data[i];
        return self;
    }

    // Generic path: ensure contiguous for sequential data[i] access
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    Tensor other_c = other.is_contiguous() ? other : other.contiguous();
    PT_DISPATCH_ALL_TYPES(self_c.dtype(), "mul_", [&] {
        scalar_t* data = self_c.mutable_data_ptr<scalar_t>();
        const scalar_t* other_data = other_c.data_ptr<scalar_t>();
        int64_t n = self_c.numel();

        for (int64_t i = 0; i < n; ++i) data[i] *= other_data[i];
    });
    if (!self.is_contiguous()) {
        self.copy_(self_c);
    }

    return self;
}

inline Tensor& div_(Tensor& self, const Tensor& other) {
    PT_HOST_FALLBACK_INPLACE(div_, self, other);
    // A02: see add_ — broadcast / mixed dtype via the out-of-place op + checked write-back.
    if (self.sizes() != other.sizes() || self.dtype() != other.dtype()) {
        return detail::assign_inplace_result(self, div(self, other), "div_");
    }
    // True division of an integral self yields Float, which cannot be stored in place.
    PT_CHECK_MSG(!c10::isIntegralType(self.dtype(), true),
        "div_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));

    // Generic path: ensure contiguous for sequential data[i] access
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    Tensor other_c = other.is_contiguous() ? other : other.contiguous();
    PT_DISPATCH_FLOATING_TYPES(self_c.dtype(), "div_", [&] {
        scalar_t* data = self_c.mutable_data_ptr<scalar_t>();
        const scalar_t* other_data = other_c.data_ptr<scalar_t>();
        int64_t n = self_c.numel();

        for (int64_t i = 0; i < n; ++i) {
            data[i] /= other_data[i];
        }
    });
    if (!self.is_contiguous()) {
        self.copy_(self_c);
    }

    return self;
}

inline Tensor& add_(Tensor& self, Scalar other, Scalar alpha = 1) {
    PT_HOST_FALLBACK_INPLACE(add_, self, other, alpha);
    // FAST PATH: trusted tensor — skip dtype/contiguous checks
    if (self.is_trusted()) {
        float* data = self.mutable_data_ptr<float>();
        float val = static_cast<float>(other.toDouble() * alpha.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(val);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(data+i) + vval).store(data+i);
        for (; i < n; ++i) data[i] += val;
        return self;
    }

    // A02: in-place keeps self's dtype; Long += 2.5 used to add a silently truncated 2.
    PT_CHECK_MSG(detail::scalar_op_dtype(self, other) == self.dtype() &&
                 detail::scalar_op_dtype(self, alpha) == self.dtype(),
        "add_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        float val = static_cast<float>(other.toDouble() * alpha.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(val);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(data+i) + vval).store(data+i);
        for (; i < n; ++i) data[i] += val;
        return self;
    }

    // A02: a non-contiguous self was updated linearly (data[i] over numel) — wrong elements
    // for transposed/sliced views and past the storage for expanded ones. Update a contiguous
    // copy and write it back through the strides.
    if (!self.is_contiguous()) {
        Tensor tmp = add(self, other, alpha);
        self.copy_(tmp);
        return self;
    }

    PT_DISPATCH_ALL_TYPES(self.dtype(), "add_scalar_", [&] {
        scalar_t* data = self.mutable_data_ptr<scalar_t>();
        scalar_t val = (!other.isFloatingPoint() && !alpha.isFloatingPoint())
            ? static_cast<scalar_t>(other.toLong() * alpha.toLong())
            : static_cast<scalar_t>(other.toDouble() * alpha.toDouble());
        int64_t n = self.numel();

        for (int64_t i = 0; i < n; ++i) data[i] += val;
    });

    return self;
}

inline Tensor& sub_(Tensor& self, Scalar other, Scalar alpha = 1) {
    // A02: negate within the scalar's category (see sub()).
    Scalar neg = other.isFloatingPoint() ? Scalar(-other.toDouble())
                                         : Scalar(static_cast<int64_t>(-other.toLong()));
    return add_(self, neg, alpha);
}

inline Tensor& mul_(Tensor& self, Scalar other) {
    PT_HOST_FALLBACK_INPLACE(mul_, self, other);
    // FAST PATH: trusted tensor — skip dtype/contiguous checks
    if (self.is_trusted()) {
        hot::mul_scalar_inplace(self.mutable_data_ptr<float>(),
                                static_cast<float>(other.toDouble()), self.numel());
        return self;
    }

    // A02: in-place keeps self's dtype; Long *= 0.5 used to multiply by a truncated 0.
    PT_CHECK_MSG(detail::scalar_op_dtype(self, other) == self.dtype(),
        "mul_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        float val = static_cast<float>(other.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(val);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            (tuda::VecF::load(data+i) * vval).store(data+i);
        for (; i < n; ++i) data[i] *= val;
        return self;
    }

    // A02: non-contiguous self was updated linearly (see add_(Scalar)).
    if (!self.is_contiguous()) {
        Tensor tmp = mul(self, other);
        self.copy_(tmp);
        return self;
    }

    PT_DISPATCH_ALL_TYPES(self.dtype(), "mul_scalar_", [&] {
        scalar_t* data = self.mutable_data_ptr<scalar_t>();
        scalar_t val = other.to<scalar_t>();
        int64_t n = self.numel();

        for (int64_t i = 0; i < n; ++i) data[i] *= val;
    });

    return self;
}

inline Tensor& div_(Tensor& self, Scalar other) {
    // A02: true division of an integral tensor yields Float, which cannot be stored in place
    // (previously Long /= 2 multiplied by a truncated 0 and zeroed the tensor).
    PT_CHECK_MSG(!c10::isIntegralType(self.dtype(), true),
        "div_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));
    return mul_(self, Scalar(1.0 / other.toDouble()));
}

// ============================================================================
// Fused operations (for optimizer efficiency)
// ============================================================================

namespace detail {
// A02: shared operand preparation for addcmul_/addcdiv_. The generic kernels read tensor1 /
// tensor2 linearly through self's scalar_t and wrote self linearly: a non-contiguous operand
// gave wrong values (OOB for a zero-stride expanded one), an operand of a narrower dtype was
// read past its buffer, and a non-contiguous self was updated in the wrong order. Operands
// are cast to self's dtype (after PyTorch's castability rule) and made contiguous.
inline void prepare_pointwise_operands(const char* op, const Tensor& self,
                                       const Tensor& tensor1, const Tensor& tensor2,
                                       Tensor& t1c, Tensor& t2c) {
    const c10::ScalarType rt = c10::promoteTypes(self.dtype(),
                                                 c10::promoteTypes(tensor1.dtype(), tensor2.dtype()));
    PT_CHECK_MSG(c10::canCast(rt, self.dtype()),
        op, ": result type ", c10::toString(rt), " can't be cast to the desired output type ",
        c10::toString(self.dtype()));
    t1c = cast_to(tensor1, self.dtype());
    t2c = cast_to(tensor2, self.dtype());
    if (!t1c.is_contiguous()) t1c = t1c.contiguous();
    if (!t2c.is_contiguous()) t2c = t2c.contiguous();
}
} // namespace detail

// addcmul_: self += value * tensor1 * tensor2
inline Tensor& addcmul_(Tensor& self, const Tensor& tensor1_in, const Tensor& tensor2_in, Scalar value) {
    PT_HOST_FALLBACK_INPLACE(addcmul_, self, tensor1_in, tensor2_in, value);
    PT_CHECK_MSG(self.sizes() == tensor1_in.sizes() && self.sizes() == tensor2_in.sizes(),
                 "addcmul_ requires all tensors to have the same shape");
    Tensor tensor1, tensor2;
    detail::prepare_pointwise_operands("addcmul_", self, tensor1_in, tensor2_in, tensor1, tensor2);
    if (!self.is_contiguous()) {
        Tensor tmp = self.contiguous();
        addcmul_(tmp, tensor1, tensor2, value);
        self.copy_(tmp);
        return self;
    }

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous() &&
        tensor1.is_contiguous() && tensor2.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        const float* t1 = tensor1.data_ptr<float>();
        const float* t2 = tensor2.data_ptr<float>();
        float val = static_cast<float>(value.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(val);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            tuda::VecF::fmadd(vval, tuda::VecF::load(t1+i) * tuda::VecF::load(t2+i),
                              tuda::VecF::load(data+i)).store(data+i);
        for (; i < n; ++i) data[i] += val * t1[i] * t2[i];
        return self;
    }

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "addcmul_", [&] {
        scalar_t* data = self.mutable_data_ptr<scalar_t>();
        const scalar_t* t1 = tensor1.data_ptr<scalar_t>();
        const scalar_t* t2 = tensor2.data_ptr<scalar_t>();
        scalar_t val = value.to<scalar_t>();
        int64_t n = self.numel();

        for (int64_t i = 0; i < n; ++i) data[i] += val * t1[i] * t2[i];
    });

    return self;
}

// addcmul: self + value * tensor1 * tensor2 (non-inplace)
inline Tensor addcmul(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2, Scalar value = 1) {
    // A02: the out-of-place result has the promoted dtype (PyTorch: f32 + f64*f64 -> f64).
    const c10::ScalarType rt = c10::promoteTypes(self.dtype(),
                                                 c10::promoteTypes(tensor1.dtype(), tensor2.dtype()));
    Tensor result = (self.dtype() == rt) ? self.clone() : self.to(rt);
    return addcmul_(result, tensor1, tensor2, value);
}

// addcdiv_: self += value * tensor1 / tensor2 (inplace)
inline Tensor& addcdiv_(Tensor& self, const Tensor& tensor1_in, const Tensor& tensor2_in, Scalar value) {
    PT_HOST_FALLBACK_INPLACE(addcdiv_, self, tensor1_in, tensor2_in, value);
    PT_CHECK_MSG(self.sizes() == tensor1_in.sizes() && self.sizes() == tensor2_in.sizes(),
                 "addcdiv_ requires all tensors to have the same shape");
    Tensor tensor1, tensor2;
    detail::prepare_pointwise_operands("addcdiv_", self, tensor1_in, tensor2_in, tensor1, tensor2);
    if (!self.is_contiguous()) {
        Tensor tmp = self.contiguous();
        addcdiv_(tmp, tensor1, tensor2, value);
        self.copy_(tmp);
        return self;
    }

    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous() &&
        tensor1.is_contiguous() && tensor2.is_contiguous()) {
        float* data = self.mutable_data_ptr<float>();
        const float* t1 = tensor1.data_ptr<float>();
        const float* t2 = tensor2.data_ptr<float>();
        float val = static_cast<float>(value.toDouble());
        tuda::VecF vval = tuda::VecF::broadcast(val);
        constexpr int W = tuda::VecF::width;
        int64_t n = self.numel(), i = 0;
        for (; i + W <= n; i += W)
            tuda::VecF::fmadd(vval, tuda::VecF::load(t1+i) / tuda::VecF::load(t2+i),
                              tuda::VecF::load(data+i)).store(data+i);
        for (; i < n; ++i) data[i] += val * t1[i] / t2[i];
        return self;
    }

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "addcdiv_", [&] {
        scalar_t* data = self.mutable_data_ptr<scalar_t>();
        const scalar_t* t1 = tensor1.data_ptr<scalar_t>();
        const scalar_t* t2 = tensor2.data_ptr<scalar_t>();
        scalar_t val = value.to<scalar_t>();
        int64_t n = self.numel();

        for (int64_t i = 0; i < n; ++i) data[i] += val * t1[i] / t2[i];
    });

    return self;
}

// addcdiv: self + value * tensor1 / tensor2 (non-inplace)
inline Tensor addcdiv(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2, Scalar value = 1) {
    // A02: the out-of-place result has the promoted dtype (PyTorch: f32 + f64/f64 -> f64).
    const c10::ScalarType rt = c10::promoteTypes(self.dtype(),
                                                 c10::promoteTypes(tensor1.dtype(), tensor2.dtype()));
    Tensor result = (self.dtype() == rt) ? self.clone() : self.to(rt);
    return addcdiv_(result, tensor1, tensor2, value);
}

// Element-wise maximum / minimum.
// A02: PyTorch broadcasts and promotes. Previously a same-shape check was the only guard and
// both buffers were read linearly through self's scalar_t: wrong values for transposed/sliced
// views, out-of-bounds reads for zero-stride expanded tensors or a narrower-dtype `other`.
// NaN in either operand gives NaN, as in PyTorch.
#define A02_DEFINE_MINMAX(name, op)                                                            \
inline Tensor name(const Tensor& self, const Tensor& other) { \
    PT_HOST_FALLBACK(name, self, other); \
    PT_HOST_FALLBACK(name, self, other);                                   \
    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes());                  \
    c10::ScalarType rt = c10::promoteTypes(self.dtype(), other.dtype());                         \
    const Tensor a_t = detail::cast_to(self, rt);                                                \
    const Tensor b_t = detail::cast_to(other, rt);                                               \
    Tensor result = empty(result_shape, TensorOptions().dtype(rt).device(self.device()));       \
    PT_DISPATCH_ALL_TYPES_AND_BOOL(rt, #name, [&] {                                                       \
        const scalar_t* a = a_t.data_ptr<scalar_t>();                                            \
        const scalar_t* b = b_t.data_ptr<scalar_t>();                                            \
        scalar_t* out = result.mutable_data_ptr<scalar_t>();                                     \
        int64_t n = result.numel();                                                              \
        if (a_t.sizes() == b_t.sizes() && a_t.is_contiguous() && b_t.is_contiguous()) {         \
            for (int64_t i = 0; i < n; ++i) out[i] = (a[i] op b[i] || a[i] != a[i]) ? a[i] : b[i];            \
        } else {                                                                                 \
            for (int64_t i = 0; i < n; ++i) {                                                    \
                const scalar_t x = a[detail::broadcast_index(i, result.sizes(), a_t.sizes(), a_t.strides())]; \
                const scalar_t y = b[detail::broadcast_index(i, result.sizes(), b_t.sizes(), b_t.strides())]; \
                out[i] = (x op y || x != x) ? x : y;                                             \
            }                                                                                    \
        }                                                                                        \
    });                                                                                          \
    return result;                                                                               \
}

A02_DEFINE_MINMAX(maximum, >)
A02_DEFINE_MINMAX(minimum, <)
#undef A02_DEFINE_MINMAX

// ============================================================================
// Comparison Operations
// ============================================================================

// A02: both operands are compared in their promoted dtype (PyTorch); `other` used to be read
// through self's scalar_t (Int vs Float compared bit patterns; a narrower other was read past
// its buffer). A floating Scalar against an integral tensor is compared in double
// (PyTorch: Long.lt(2.5) -> [T, T, F]); it used to be truncated to 2.
#define DEFINE_COMPARISON_OP(name, op) \
inline Tensor name(const Tensor& self, const Tensor& other) { \
    PT_HOST_FALLBACK(name, self, other); \
    PT_HOST_FALLBACK(name, self, other); \
    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes()); \
    Tensor result = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Bool).device(self.device())); \
    const c10::ScalarType ct = c10::promoteTypes(self.dtype(), other.dtype()); \
    \
    /* Ensure contiguous for sequential data[i] access */ \
    Tensor self_c = detail::cast_to(self, ct); \
    Tensor other_c = detail::cast_to(other, ct); \
    if (!self_c.is_contiguous()) self_c = self_c.contiguous(); \
    if (!other_c.is_contiguous()) other_c = other_c.contiguous(); \
    PT_DISPATCH_ALL_TYPES_AND_BOOL(ct, #name, [&] { \
        bool* out = result.mutable_data_ptr<bool>(); \
        const scalar_t* a = self_c.data_ptr<scalar_t>(); \
        const scalar_t* b = other_c.data_ptr<scalar_t>(); \
        int64_t n = result.numel(); \
        \
        if (self_c.sizes() == other_c.sizes()) { \
            for (int64_t i = 0; i < n; ++i) { \
                out[i] = a[i] op b[i]; \
            } \
        } else { \
            for (int64_t i = 0; i < n; ++i) { \
                int64_t idx_a = detail::broadcast_index(i, result.sizes(), self_c.sizes(), self_c.strides()); \
                int64_t idx_b = detail::broadcast_index(i, result.sizes(), other_c.sizes(), other_c.strides()); \
                out[i] = a[idx_a] op b[idx_b]; \
            } \
        } \
    }); \
    return result; \
} \
\
inline Tensor name(const Tensor& self, Scalar other) { \
    PT_HOST_FALLBACK(name, self, other); \
    PT_HOST_FALLBACK(name, self, other); \
    Tensor result = empty(self.sizes(), TensorOptions().dtype(c10::ScalarType::Bool).device(self.device())); \
    \
    /* Ensure contiguous for sequential data[i] access */ \
    Tensor self_c = self.is_contiguous() ? self : self.contiguous(); \
    const bool compare_in_double = c10::isIntegralType(self_c.dtype(), true) && other.isFloatingPoint(); \
    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), #name "_scalar", [&] { \
        bool* out = result.mutable_data_ptr<bool>(); \
        const scalar_t* a = self_c.data_ptr<scalar_t>(); \
        int64_t n = self_c.numel(); \
        if (compare_in_double) { \
            const double dval = other.toDouble(); \
            for (int64_t i = 0; i < n; ++i) out[i] = static_cast<double>(a[i]) op dval; \
        } else { \
            scalar_t val = other.to<scalar_t>(); \
            for (int64_t i = 0; i < n; ++i) { \
                out[i] = a[i] op val; \
            } \
        } \
    }); \
    return result; \
}

DEFINE_COMPARISON_OP(eq, ==)
DEFINE_COMPARISON_OP(ne, !=)
DEFINE_COMPARISON_OP(lt, <)
DEFINE_COMPARISON_OP(le, <=)
DEFINE_COMPARISON_OP(gt, >)
DEFINE_COMPARISON_OP(ge, >=)

#undef DEFINE_COMPARISON_OP

// ============================================================================
// Modular Arithmetic Operations
// ============================================================================

// A02: fmod / remainder broadcast and promote (PyTorch). Previously the result took self's
// shape and `other` was read linearly for self.numel() elements through self's scalar_t:
// fmod(x[4], y[1]) read 3 floats past y (heap out-of-bounds read); a different dtype was
// reinterpreted.
#define A02_DEFINE_MODULO(name, expr)                                                          \
inline Tensor name(const Tensor& self, const Tensor& other) { \
    PT_HOST_FALLBACK(name, self, other); \
    PT_HOST_FALLBACK(name, self, other);                                   \
    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes());                  \
    c10::ScalarType rt = c10::promoteTypes(self.dtype(), other.dtype());                         \
    const Tensor a_t = detail::cast_to(self, rt);                                                \
    const Tensor b_t = detail::cast_to(other, rt);                                               \
    Tensor result = empty(result_shape, TensorOptions().dtype(rt).device(self.device()));       \
    PT_DISPATCH_FLOATING_TYPES(rt, #name, [&] {                                                  \
        const scalar_t* ap = a_t.data_ptr<scalar_t>();                                           \
        const scalar_t* bp = b_t.data_ptr<scalar_t>();                                           \
        scalar_t* rp = result.mutable_data_ptr<scalar_t>();                                      \
        int64_t n = result.numel();                                                              \
        for (int64_t i = 0; i < n; ++i) {                                                        \
            const scalar_t x = ap[detail::broadcast_index(i, result.sizes(), a_t.sizes(), a_t.strides())]; \
            const scalar_t y = bp[detail::broadcast_index(i, result.sizes(), b_t.sizes(), b_t.strides())]; \
            rp[i] = (expr);                                                                      \
        }                                                                                        \
    });                                                                                          \
    return result;                                                                               \
}

A02_DEFINE_MODULO(fmod, std::fmod(x, y))
A02_DEFINE_MODULO(remainder, x - std::floor(x / y) * y)
#undef A02_DEFINE_MODULO

} // namespace native
} // namespace at
