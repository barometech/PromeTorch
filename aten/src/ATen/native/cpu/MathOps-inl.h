#pragma once

// Function bodies of MathOps.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "aten/src/ATen/native/cpu/MathOps.h"

namespace at {
namespace native {
namespace detail {

// ---------------------------------------------------------------------------------------
// A02 helpers: operand dtype handling (PyTorch 2.6 semantics, see logs/A02/torch26_reference.log)
// Binary kernels read both operands through ONE scalar_t pointer. Before these helpers an
// operand of a different dtype was reinterpreted (narrower buffer -> heap out-of-bounds read,
// same-size buffer -> garbage values). Every general path now casts operands first.
// ---------------------------------------------------------------------------------------

// `t` in dtype `dt`: a no-op when it already matches; otherwise a stride-correct converted
// (contiguous) copy. Callers that read the result through broadcast_index() stay correct.
PT_OPS_API Tensor cast_to(const Tensor& t, c10::ScalarType dt) {
    return t.dtype() == dt ? t : t.to(dt);
}

// `other` shares self's storage but is not the very same view.
PT_OPS_API bool reads_other_order(const Tensor& self, const Tensor& other) {
    return self.storage().unsafeGetStorageImpl() == other.storage().unsafeGetStorageImpl() &&
           !(self.data_ptr() == other.data_ptr() && self.strides() == other.strides());
}

// Tensor (op) Scalar: PyTorch's "wrapped number" rule — an integral/bool tensor combined with a
// floating-point Scalar computes (and returns) the default float dtype; otherwise the
// tensor's own dtype is kept (e.g. Long * 2 -> Long, Long * 0.5 -> Float).
PT_OPS_API c10::ScalarType scalar_op_dtype(const Tensor& t, const Scalar& s) {
    if (c10::isIntegralType(t.dtype(), /*include_bool=*/true) && s.isFloatingPoint())
        return c10::ScalarType::Float;
    if (t.dtype() == c10::ScalarType::Bool) return c10::ScalarType::Long;
    return t.dtype();
}

// The in-place loop can write self directly: same dtype, and `other` is either of the same shape or
// broadcasts to self from another storage (its elements are read after some of self is written).
PT_OPS_API bool writes_in_place(const Tensor& self, const Tensor& other) {
    if (self.dtype() != other.dtype()) return false;
    if (self.sizes() == other.sizes()) return true;
    return other.dim() <= self.dim() && broadcast_shapes(self.sizes(), other.sizes()) == self.sizes().vec() &&
           self.storage().unsafeGetStorageImpl() != other.storage().unsafeGetStorageImpl();
}

// In-place op finishing step: `result` was computed out-of-place with broadcasting and type
// promotion; write it back into `self` if the shapes agree and the result type may be cast to
// self's dtype (PyTorch: "result type Float can't be cast to the desired output type Long").
PT_OPS_API Tensor& assign_inplace_result(Tensor& self, const Tensor& result, const char* op) {
    PT_CHECK_MSG(result.sizes() == self.sizes(),
        op, ": output with shape of self doesn't match the broadcast shape of the operands");
    PT_CHECK_MSG(c10::canCast(result.dtype(), self.dtype()),
        op, ": result type ", c10::toString(result.dtype()),
        " can't be cast to the desired output type ", c10::toString(self.dtype()));
    self.copy_(cast_to(result, self.dtype()));
    return self;
}
} // namespace detail

// Unary op: delegates to hot::name_loop() (compiled in hot_loops.cpp) for float32.
// On Elbrus, this allows LCC VLIW scheduling across the full loop body.
// On x86, reduces binary size by eliminating per-TU inline copies.
// vec_body / scalar_fn kept for non-float dispatch and in-place ops.
// FAST PATH: trusted tensors skip contiguous check & dtype dispatch entirely.
// integral_result: what an integral (or Bool) `self` gives — PyTorch either computes in Float
// or, for ops closed over the integers, keeps the dtype.
#define DEFINE_UNARY_OP(name, vec_body, scalar_fn, integral_result) \
PT_OPS_API Tensor name(const Tensor& self) { \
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
        detail::map_elements<scalar_t, scalar_t>(result, detail::kCostlyGrain, \
            [](scalar_t x) { return scalar_fn<scalar_t>(x); }, input); \
    }); \
    return result; \
}

#define DEFINE_UNARY_OP_INPLACE(name, vec_body, scalar_fn) \
PT_OPS_API Tensor& name##_(Tensor& self) { \
    PT_HOST_FALLBACK_INPLACE(name##_, self); \
    if (c10::isIntegralType(self.dtype(), /*include_bool=*/true)) \
        return detail::assign_inplace_result(self, name(self), #name "_"); \
    if (!self.is_contiguous()) { \
        Tensor tmp = name(self); \
        self.copy_(tmp); \
        return self; \
    } \
    if (self.dtype() == c10::ScalarType::Float) { \
        hot::name##_loop(self.data_ptr<float>(), self.mutable_data_ptr<float>(), self.numel()); \
        return self; \
    } \
    PT_DISPATCH_FLOATING_TYPES(self.dtype(), #name "_", [&] { \
        detail::map_elements<scalar_t, scalar_t>(self, detail::kCostlyGrain, \
            [](scalar_t x) { return scalar_fn<scalar_t>(x); }, self); \
    }); \
    return self; \
}

// neg / abs: defined manually (not via DEFINE_UNARY_OP) because they must
// also accept complex tensors. Real path matches DEFINE_UNARY_OP exactly.
PT_OPS_API Tensor neg(const Tensor& self) {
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
        c10::parallel_for_1d(n, [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) out[i] = unary_ops::neg_val<scalar_t>(in[i]); });
    });
    return result;
}

PT_OPS_API Tensor abs(const Tensor& self) {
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
        c10::parallel_for_1d(n, [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) out[i] = unary_ops::abs_val<scalar_t>(in[i]); });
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
PT_OPS_API Tensor conj(const Tensor& self) {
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
PT_OPS_API Tensor real(const Tensor& self) {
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
PT_OPS_API Tensor imag(const Tensor& self) {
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
PT_OPS_API Tensor& zero_(Tensor& self) { self.bump_version();
    PT_HOST_FALLBACK_INPLACE(zero_, self);
    if (self.is_contiguous()) {
        detail::zero_bytes(self.data_ptr(), self.nbytes());
    } else {
        PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "zero_", [&] {
            detail::map_elements<scalar_t, scalar_t>(self, detail::kCheapGrain, [](scalar_t) { return scalar_t(0); }, self);
        });
    }
    return self;
}

PT_OPS_API Tensor& fill_(Tensor& self, Scalar value) { self.bump_version();
    PT_HOST_FALLBACK_INPLACE(fill_, self, value);
    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "fill_", [&] {
        scalar_t val = value.to<scalar_t>();
        if (self.is_contiguous()) {
            detail::fill_elements(self.mutable_data_ptr<scalar_t>(), self.numel(), val);
        } else {
            detail::map_elements<scalar_t, scalar_t>(self, detail::kCheapGrain, [val](scalar_t) { return val; }, self);
        }
    });
    return self;
}

// ============================================================================
// Clamp Operations
// ============================================================================

// clamp(self, min_val, max_val) — element-wise clamp
PT_OPS_API Tensor clamp(const Tensor& self, Scalar min_val, Scalar max_val) {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(self)) return cuda_ops::clamp(self, min_val.to<float>(), max_val.to<float>());
#endif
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
        scalar_t lo = min_val.to<scalar_t>();
        scalar_t hi = max_val.to<scalar_t>();

        detail::map_elements<scalar_t, scalar_t>(result, detail::kCheapGrain,
            [lo, hi](scalar_t x) { return (x < lo ? lo : x) > hi ? hi : (x < lo ? lo : x); }, input);
    });
    return result;
}

// clamp with optional min/max
PT_OPS_API Tensor clamp(const Tensor& self, std::optional<Scalar> min_opt, std::optional<Scalar> max_opt) {
#ifdef PT_USE_CUDA
    if (min_opt && max_opt && cuda_ops::usable(self))
        return cuda_ops::clamp(self, min_opt->to<float>(), max_opt->to<float>());
#endif
    PT_HOST_FALLBACK(clamp, self, min_opt, max_opt);
    if (c10::isIntegralType(self.dtype(), true) &&
        ((min_opt && min_opt->isFloatingPoint()) || (max_opt && max_opt->isFloatingPoint()))) {
        return clamp(self.to(c10::ScalarType::Float), min_opt, max_opt);   // A02: see above
    }
    if (self.dtype() == c10::ScalarType::Bool) return clamp(self.to(c10::ScalarType::Long), min_opt, max_opt);
    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    PT_DISPATCH_ALL_TYPES(input.dtype(), "clamp_opt", [&] {
        bool has_min = min_opt.has_value();
        bool has_max = max_opt.has_value();
        scalar_t lo = has_min ? min_opt->to<scalar_t>() : scalar_t(0);
        scalar_t hi = has_max ? max_opt->to<scalar_t>() : scalar_t(0);
        // A02: apply only the bounds that were given (an absent bound used to be a finite
        // numeric_limits value, which clipped +/-inf for floating tensors).
        auto apply = [&](auto f) { detail::map_elements<scalar_t, scalar_t>(result, detail::kCheapGrain, f, input); };
        if (has_min && has_max) apply([lo, hi](scalar_t x) { return (x < lo ? lo : x) > hi ? hi : (x < lo ? lo : x); });
        else if (has_min)       apply([lo](scalar_t x) { return x < lo ? lo : x; });
        else if (has_max)       apply([hi](scalar_t x) { return x > hi ? hi : x; });
        else                    apply([](scalar_t x) { return x; });
    });
    return result;
}

// In-place clamp
PT_OPS_API Tensor& clamp_(Tensor& self, Scalar min_val, Scalar max_val) { self.bump_version();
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
        const scalar_t lo = min_val.to<scalar_t>();
        const scalar_t hi = max_val.to<scalar_t>();
        detail::map_elements<scalar_t, scalar_t>(self, detail::kCheapGrain,
            [lo, hi](scalar_t x) { return (x < lo ? lo : x) > hi ? hi : (x < lo ? lo : x); }, self);
    });
    return self;
}

PT_OPS_API Tensor clamp_min(const Tensor& self, Scalar min_val) {
    // A02 fix: the old sentinel upper bound Scalar(DBL_MAX) went through
    // static_cast<scalar_t>(DBL_MAX) — undefined for integral types; on x86-64 it produces
    // INT64_MIN, so Long.clamp_min(0) returned INT64_MIN everywhere. Use a one-sided clamp.
    return clamp(self, std::optional<Scalar>(min_val), std::optional<Scalar>());
}

PT_OPS_API Tensor clamp_max(const Tensor& self, Scalar max_val) {
    return clamp(self, std::optional<Scalar>(), std::optional<Scalar>(max_val));
}
namespace detail {
// Last two dims are the matrix, the rest is the batch. Keeps j - i >= diagonal (upper) or <= diagonal.
PT_OPS_API Tensor triangle(const Tensor& self, int64_t diagonal, bool upper, const char* name) {
    PT_CHECK_MSG(self.dim() >= 2, name, ": input tensor must have at least 2 dimensions");
    const Tensor input = self.contiguous();
    Tensor result = zeros_like(input);
    if (input.numel() == 0) return result;
    const int64_t rows = input.size(-2), cols = input.size(-1), total = input.numel() / cols;
    PT_DISPATCH_ALL_TYPES_AND_BOOL(input.dtype(), name, [&] {
        const scalar_t* in = input.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        for (int64_t r = 0; r < total; ++r, in += cols, out += cols) {
            const int64_t edge = r % rows + diagonal;
            const int64_t from = upper ? std::clamp<int64_t>(edge, 0, cols) : 0;
            const int64_t to = upper ? cols : std::clamp<int64_t>(edge + 1, 0, cols);
            std::copy(in + from, in + to, out + from);
        }
    });
    return result;
}
}  // namespace detail

PT_OPS_API Tensor triu(const Tensor& self, int64_t diagonal) {
    PT_HOST_FALLBACK(triu, self, diagonal);
    return detail::triangle(self, diagonal, true, "triu");
}

PT_OPS_API Tensor tril(const Tensor& self, int64_t diagonal) {
    PT_HOST_FALLBACK(tril, self, diagonal);
    return detail::triangle(self, diagonal, false, "tril");
}

// Diagonal extraction (2D->1D) or diagonal matrix creation (1D->2D)
PT_OPS_API Tensor diag(const Tensor& self, int64_t diagonal) {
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

} // namespace native
} // namespace at
