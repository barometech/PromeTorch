#pragma once

// Function bodies of MathOps.h: arithmetic of two tensors or a tensor and a scalar. Compiled once into the library
// (PT_PREBUILT_OPS), or included by that header in header-only builds. Separate files: every one of
// them instantiates its loops for all dtypes, and LCC needs many minutes for the sum.

#include "aten/src/ATen/native/cpu/MathOps.h"

namespace at {
namespace native {

// ============================================================================
// Binary Operations Implementation
// ============================================================================

// Tensor + Tensor with broadcasting
PT_OPS_API Tensor add(const Tensor& self, const Tensor& other, Scalar alpha) {
    PT_TRY_CUDA(try_binary, self, other, cuda::BinaryOp::Add, alpha.toDouble());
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
        PT_DISPATCH_COMPLEX_TYPES(result_dtype, "add_complex", [&] {
            const scalar_t alpha_val(alpha.toDouble());
            detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,
                [alpha_val](scalar_t x, scalar_t y) { return x + alpha_val * y; }, self_p, other_p);
        });
        return result;
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(result_dtype, "add", [&] {
        const scalar_t alpha_val = alpha.to<scalar_t>();
        detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,
            [alpha_val](scalar_t x, scalar_t y) { return static_cast<scalar_t>(x + alpha_val * y); }, self_p, other_p);
    });

    return result;
}

PT_OPS_API Tensor sub(const Tensor& self, const Tensor& other, Scalar alpha) {
    PT_TRY_CUDA(try_binary, self, other, cuda::BinaryOp::Add, -alpha.toDouble());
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

PT_OPS_API Tensor mul(const Tensor& self, const Tensor& other) {
    PT_TRY_CUDA(try_binary, self, other, cuda::BinaryOp::Mul, 1.0);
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
        PT_DISPATCH_COMPLEX_TYPES(result_dtype, "mul_complex", [&] {
            detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,
                [](scalar_t x, scalar_t y) { return x * y; }, self_p, other_p);
        });
        return result;
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(result_dtype, "mul", [&] {
        detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,
            [](scalar_t x, scalar_t y) { return static_cast<scalar_t>(x * y); }, self_p, other_p);
    });

    return result;
}

PT_OPS_API Tensor div(const Tensor& self, const Tensor& other) {
    PT_TRY_CUDA(try_binary, self, other, cuda::BinaryOp::Div, 1.0);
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
        PT_DISPATCH_COMPLEX_TYPES(result_dtype, "div_complex", [&] {
            detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,
                [](scalar_t x, scalar_t y) { return x / y; }, self_p, other_p);
        });
        return result;
    }

    PT_DISPATCH_FLOATING_TYPES(result_dtype, "div", [&] {
        detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,
            [](scalar_t x, scalar_t y) { return static_cast<scalar_t>(x / y); }, self_p, other_p);
    });

    return result;
}

// Tensor + Scalar
PT_OPS_API Tensor add(const Tensor& self, Scalar other, Scalar alpha) {
    PT_HOST_FALLBACK(add, self, other, alpha);
    // A02: an integral tensor plus a floating-point scalar computes in Float (PyTorch:
    // Long + 2.5 -> Float [3.5, ...]); previously 2.5 was truncated to 2 and the result stayed Long.
    const c10::ScalarType dt = c10::promoteTypes(detail::scalar_op_dtype(self, other),
                                                 detail::scalar_op_dtype(self, alpha));
    if (dt != self.dtype()) return add(self.to(dt), other, alpha);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);
    double val = other.toDouble() * alpha.toDouble();

    PT_DISPATCH_ALL_TYPES(input.dtype(), "add_scalar", [&] {
        // A02: integral scalars are combined in int64 (exact beyond 2^53; an out-of-range
        // value wraps like PyTorch instead of an undefined double->uint8 conversion).
        const scalar_t scalar_val = (!other.isFloatingPoint() && !alpha.isFloatingPoint())
            ? static_cast<scalar_t>(other.toLong() * alpha.toLong())
            : static_cast<scalar_t>(val);
        detail::map_elements<scalar_t, scalar_t>(result, detail::kCheapGrain,
            [scalar_val](scalar_t x) { return static_cast<scalar_t>(x + scalar_val); }, input);
    });

    return result;
}

PT_OPS_API Tensor sub(const Tensor& self, Scalar other, Scalar alpha) {
    // A02: negate within the scalar's own category; negating through double made an integer
    // scalar floating, which (with the wrapped-number rule) would turn Long - 1 into Float.
    Scalar neg = other.isFloatingPoint() ? Scalar(-other.toDouble())
                                         : Scalar(static_cast<int64_t>(-other.toLong()));
    return add(self, neg, alpha);
}

PT_OPS_API Tensor mul(const Tensor& self, Scalar other) {
    PT_HOST_FALLBACK(mul, self, other);
    // A02: Long * 0.5 -> Float (PyTorch); previously 0.5 was truncated to 0 -> all zeros.
    if (detail::scalar_op_dtype(self, other) != self.dtype()) {
        return mul(self.to(detail::scalar_op_dtype(self, other)), other);
    }

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty_like(input);

    PT_DISPATCH_ALL_TYPES(input.dtype(), "mul_scalar", [&] {
        const scalar_t scalar_val = other.to<scalar_t>();
        detail::map_elements<scalar_t, scalar_t>(result, detail::kCheapGrain,
            [scalar_val](scalar_t x) { return static_cast<scalar_t>(x * scalar_val); }, input);
    });

    return result;
}

PT_OPS_API Tensor div(const Tensor& self, Scalar other) {
    // A02: true division of an integral tensor returns Float (PyTorch: Long / 2 -> [0.5, 1, 1.5]).
    // Previously 1/2 = 0.5 was truncated to an integer multiplier 0, so x_int / 2 gave zeros.
    if (c10::isIntegralType(self.dtype(), true)) {
        return mul(self.to(c10::ScalarType::Float), Scalar(1.0 / other.toDouble()));
    }
    return mul(self, Scalar(1.0 / other.toDouble()));
}

PT_OPS_API Tensor pow(const Tensor& self, Scalar exponent) {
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
        double exp_val = exponent.toDouble();

        // Common exponents without libm: vectorizable, and 0.5 is sqrt (NaN for -inf) as in PyTorch.
        auto apply = [&](auto f) {
            detail::map_elements<scalar_t, scalar_t>(result, detail::kCheapGrain, f, input);
        };
        if (exp_val == 2.0)       apply([](scalar_t x) { return x * x; });
        else if (exp_val == 1.0)  apply([](scalar_t x) { return x; });
        else if (exp_val == 3.0)  apply([](scalar_t x) { const double d = static_cast<double>(x); return d * d * d; });
        else if (exp_val == 0.5)  apply([](scalar_t x) { return std::sqrt(x); });
        else if (exp_val == -0.5) apply([](scalar_t x) { return 1.0 / std::sqrt(static_cast<double>(x)); });
        else if (exp_val == -1.0) apply([](scalar_t x) { return scalar_t(1) / x; });
        else if (exp_val == -2.0) apply([](scalar_t x) { const double d = static_cast<double>(x); return 1.0 / (d * d); });
        else detail::map_elements<scalar_t, scalar_t>(result, detail::kCostlyGrain,
            [exp_val](scalar_t x) { return std::pow(static_cast<double>(x), exp_val); }, input);
    });

    return result;
}

PT_OPS_API Tensor pow(const Tensor& self, const Tensor& exponent) {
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
        detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCostlyGrain,
            [](scalar_t x, scalar_t y) { return std::pow(static_cast<double>(x), static_cast<double>(y)); },
            self_p, exp_p);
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
PT_OPS_API Tensor& add_(Tensor& self, const Tensor& other, Scalar alpha) { self.bump_version();
#ifdef PT_CUDA_INDEXING
    if (cuda_ops::try_binary_(self, other, cuda::BinaryOp::Add, alpha.toDouble())) return self;
#endif
    PT_HOST_FALLBACK_INPLACE(add_, self, other, alpha);
    if (!detail::writes_in_place(self, other)) {
        return detail::assign_inplace_result(self, add(self, other, alpha), "add_");
    }

    // FAST PATH: trusted tensors (float32/contiguous/CPU); shape & dtype checked above.
    if (self.is_trusted() && other.is_trusted() && self.sizes() == other.sizes()) {
        hot::axpy_inplace(self.mutable_data_ptr<float>(),
                          static_cast<float>(alpha.toDouble()),
                          other.data_ptr<float>(), self.numel());
        return self;
    }

    PT_CHECK_MSG(!(c10::isIntegralType(self.dtype(), true) && alpha.isFloatingPoint() &&
                   alpha.toDouble() != std::trunc(alpha.toDouble())),
        "add_: for integral input tensors, alpha must be an integer, got ", alpha.toDouble());

    // A view that shares self's memory in another order (x.add_(x.t())) is read before it is overwritten.
    const Tensor other_p = detail::reads_other_order(self, other) ? other.clone() : other;
    PT_DISPATCH_ALL_TYPES(self.dtype(), "add_", [&] {
        const scalar_t alpha_val = alpha.to<scalar_t>();
        detail::map_elements<scalar_t, scalar_t, scalar_t>(self, detail::kCheapGrain,
            [alpha_val](scalar_t x, scalar_t y) { return static_cast<scalar_t>(x + alpha_val * y); }, self, other_p);
    });
    return self;
}

PT_OPS_API Tensor& sub_(Tensor& self, const Tensor& other, Scalar alpha) { self.bump_version();
    return add_(self, other, Scalar(-alpha.toDouble()));
}

PT_OPS_API Tensor& mul_(Tensor& self, const Tensor& other) { self.bump_version();
#ifdef PT_CUDA_INDEXING
    if (cuda_ops::try_binary_(self, other, cuda::BinaryOp::Mul, 1.0)) return self;
#endif
    PT_HOST_FALLBACK_INPLACE(mul_, self, other);
    // A02: see add_ — broadcast / mixed dtype via the out-of-place op + checked write-back.
    if (!detail::writes_in_place(self, other)) {
        return detail::assign_inplace_result(self, mul(self, other), "mul_");
    }

    // FAST PATH: trusted tensors (float32/contiguous/CPU); shape & dtype checked above.
    if (self.is_trusted() && other.is_trusted() && self.sizes() == other.sizes()) {
        hot::mul_loop(self.data_ptr<float>(), other.data_ptr<float>(),
                      self.mutable_data_ptr<float>(), self.numel());
        return self;
    }

    // A view that shares self's memory in another order (x.add_(x.t())) is read before it is overwritten.
    const Tensor other_p = detail::reads_other_order(self, other) ? other.clone() : other;
    PT_DISPATCH_ALL_TYPES(self.dtype(), "mul_", [&] {
        detail::map_elements<scalar_t, scalar_t, scalar_t>(self, detail::kCheapGrain,
            [](scalar_t x, scalar_t y) { return static_cast<scalar_t>(x * y); }, self, other_p);
    });
    return self;
}

PT_OPS_API Tensor& div_(Tensor& self, const Tensor& other) { self.bump_version();
#ifdef PT_CUDA_INDEXING
    if (cuda_ops::try_binary_(self, other, cuda::BinaryOp::Div, 1.0)) return self;
#endif
    PT_HOST_FALLBACK_INPLACE(div_, self, other);
    // A02: see add_ — broadcast / mixed dtype via the out-of-place op + checked write-back.
    if (!detail::writes_in_place(self, other)) {
        return detail::assign_inplace_result(self, div(self, other), "div_");
    }
    // True division of an integral self yields Float, which cannot be stored in place.
    PT_CHECK_MSG(!c10::isIntegralType(self.dtype(), true),
        "div_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));

    // A view that shares self's memory in another order (x.add_(x.t())) is read before it is overwritten.
    const Tensor other_p = detail::reads_other_order(self, other) ? other.clone() : other;
    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "div_", [&] {
        detail::map_elements<scalar_t, scalar_t, scalar_t>(self, detail::kCheapGrain,
            [](scalar_t x, scalar_t y) { return static_cast<scalar_t>(x / y); }, self, other_p);
    });
    return self;
}

PT_OPS_API Tensor& add_(Tensor& self, Scalar other, Scalar alpha) { self.bump_version();
    PT_HOST_FALLBACK_INPLACE(add_, self, other, alpha);
    // A02: in-place keeps self's dtype; Long += 2.5 used to add a silently truncated 2.
    PT_CHECK_MSG(detail::scalar_op_dtype(self, other) == self.dtype() &&
                 detail::scalar_op_dtype(self, alpha) == self.dtype(),
        "add_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "add_scalar_", [&] {
        const scalar_t val = (!other.isFloatingPoint() && !alpha.isFloatingPoint())
            ? static_cast<scalar_t>(other.toLong() * alpha.toLong())
            : static_cast<scalar_t>(other.toDouble() * alpha.toDouble());
        detail::map_elements<scalar_t, scalar_t>(self, detail::kCheapGrain,
            [val](scalar_t x) { return static_cast<scalar_t>(x + val); }, self);
    });

    return self;
}

PT_OPS_API Tensor& sub_(Tensor& self, Scalar other, Scalar alpha) { self.bump_version();
    // A02: negate within the scalar's category (see sub()).
    Scalar neg = other.isFloatingPoint() ? Scalar(-other.toDouble())
                                         : Scalar(static_cast<int64_t>(-other.toLong()));
    return add_(self, neg, alpha);
}

PT_OPS_API Tensor& mul_(Tensor& self, Scalar other) { self.bump_version();
    PT_HOST_FALLBACK_INPLACE(mul_, self, other);
    // A02: in-place keeps self's dtype; Long *= 0.5 used to multiply by a truncated 0.
    PT_CHECK_MSG(detail::scalar_op_dtype(self, other) == self.dtype(),
        "mul_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "mul_scalar_", [&] {
        const scalar_t val = other.to<scalar_t>();
        detail::map_elements<scalar_t, scalar_t>(self, detail::kCheapGrain,
            [val](scalar_t x) { return static_cast<scalar_t>(x * val); }, self);
    });

    return self;
}

PT_OPS_API Tensor& div_(Tensor& self, Scalar other) { self.bump_version();
    // A02: true division of an integral tensor yields Float, which cannot be stored in place
    // (previously Long /= 2 multiplied by a truncated 0 and zeroed the tensor).
    PT_CHECK_MSG(!c10::isIntegralType(self.dtype(), true),
        "div_: result type Float can't be cast to the desired output type ",
        c10::toString(self.dtype()));
    return mul_(self, Scalar(1.0 / other.toDouble()));
}
namespace detail {
// A02: shared operand preparation for addcmul_/addcdiv_. The generic kernels read tensor1 /
// tensor2 linearly through self's scalar_t and wrote self linearly: a non-contiguous operand
// gave wrong values (OOB for a zero-stride expanded one), an operand of a narrower dtype was
// read past its buffer, and a non-contiguous self was updated in the wrong order. Operands
// are cast to self's dtype (after PyTorch's castability rule) and made contiguous.
PT_OPS_API void prepare_pointwise_operands(const char* op, const Tensor& self,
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
PT_OPS_API Tensor& addcmul_(Tensor& self, const Tensor& tensor1_in, const Tensor& tensor2_in, Scalar value) { self.bump_version();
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
PT_OPS_API Tensor addcmul(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2, Scalar value) {
    // A02: the out-of-place result has the promoted dtype (PyTorch: f32 + f64*f64 -> f64).
    const c10::ScalarType rt = c10::promoteTypes(self.dtype(),
                                                 c10::promoteTypes(tensor1.dtype(), tensor2.dtype()));
    Tensor result = (self.dtype() == rt) ? self.clone() : self.to(rt);
    return addcmul_(result, tensor1, tensor2, value);
}

// addcdiv_: self += value * tensor1 / tensor2 (inplace)
PT_OPS_API Tensor& addcdiv_(Tensor& self, const Tensor& tensor1_in, const Tensor& tensor2_in, Scalar value) { self.bump_version();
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
PT_OPS_API Tensor addcdiv(const Tensor& self, const Tensor& tensor1, const Tensor& tensor2, Scalar value) {
    // A02: the out-of-place result has the promoted dtype (PyTorch: f32 + f64/f64 -> f64).
    const c10::ScalarType rt = c10::promoteTypes(self.dtype(),
                                                 c10::promoteTypes(tensor1.dtype(), tensor2.dtype()));
    Tensor result = (self.dtype() == rt) ? self.clone() : self.to(rt);
    return addcdiv_(result, tensor1, tensor2, value);
}

} // namespace native
} // namespace at
