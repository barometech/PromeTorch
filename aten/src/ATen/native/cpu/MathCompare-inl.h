#pragma once

// Function bodies of MathOps.h: minimum, maximum, comparisons, remainders. Compiled once into the library
// (PT_PREBUILT_OPS), or included by that header in header-only builds. Separate files: every one of
// them instantiates its loops for all dtypes, and LCC needs many minutes for the sum.

#include "aten/src/ATen/native/cpu/MathOps.h"

namespace at {
namespace native {
// Element-wise maximum / minimum.
// A02: PyTorch broadcasts and promotes. Previously a same-shape check was the only guard and
// both buffers were read linearly through self's scalar_t: wrong values for transposed/sliced
// views, out-of-bounds reads for zero-stride expanded tensors or a narrower-dtype `other`.
// NaN in either operand gives NaN, as in PyTorch.
#define A02_DEFINE_MINMAX(name, op, gpu)                                                       \
PT_OPS_API Tensor name(const Tensor& self, const Tensor& other) { \
    PT_TRY_CUDA(try_binary, self, other, cuda::BinaryOp::gpu, 1.0); \
    PT_HOST_FALLBACK(name, self, other); \
    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes());                  \
    c10::ScalarType rt = c10::promoteTypes(self.dtype(), other.dtype());                         \
    const Tensor a_t = detail::cast_to(self, rt);                                                \
    const Tensor b_t = detail::cast_to(other, rt);                                               \
    Tensor result = empty(result_shape, TensorOptions().dtype(rt).device(self.device()));       \
    PT_DISPATCH_ALL_TYPES_AND_BOOL(rt, #name, [&] {                                                       \
        detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCheapGrain,          \
            [](scalar_t x, scalar_t y) { return (x op y || x != x) ? x : y; }, a_t, b_t);        \
    });                                                                                          \
    return result;                                                                               \
}

A02_DEFINE_MINMAX(maximum, >, Max)
A02_DEFINE_MINMAX(minimum, <, Min)
#undef A02_DEFINE_MINMAX

// ============================================================================
// Comparison Operations
// ============================================================================

// A02: both operands are compared in their promoted dtype (PyTorch); `other` used to be read
// through self's scalar_t (Int vs Float compared bit patterns; a narrower other was read past
// its buffer). A floating Scalar against an integral tensor is compared in double
// (PyTorch: Long.lt(2.5) -> [T, T, F]); it used to be truncated to 2.
#define DEFINE_COMPARISON_OP(name, op, gpu) \
PT_OPS_API Tensor name(const Tensor& self, const Tensor& other) { \
    PT_TRY_CUDA(try_binary, self, other, cuda::BinaryOp::gpu, 1.0); \
    PT_HOST_FALLBACK(name, self, other); \
    auto result_shape = detail::broadcast_shapes(self.sizes(), other.sizes()); \
    Tensor result = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Bool).device(self.device())); \
    const c10::ScalarType ct = c10::promoteTypes(self.dtype(), other.dtype()); \
    \
    const Tensor self_c = detail::cast_to(self, ct); \
    const Tensor other_c = detail::cast_to(other, ct); \
    PT_DISPATCH_ALL_TYPES_AND_BOOL(ct, #name, [&] { \
        detail::map_elements<bool, scalar_t, scalar_t>(result, detail::kCheapGrain, \
            [](scalar_t x, scalar_t y) { return x op y; }, self_c, other_c); \
    }); \
    return result; \
} \
\
PT_OPS_API Tensor name(const Tensor& self, Scalar other) { \
    PT_HOST_FALLBACK(name, self, other); \
    Tensor result = empty(self.sizes(), TensorOptions().dtype(c10::ScalarType::Bool).device(self.device())); \
    \
    const bool compare_in_double = c10::isIntegralType(self.dtype(), true) && other.isFloatingPoint(); \
    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), #name "_scalar", [&] { \
        if (compare_in_double) { \
            const double dval = other.toDouble(); \
            detail::map_elements<bool, scalar_t>(result, detail::kCheapGrain, \
                [dval](scalar_t x) { return static_cast<double>(x) op dval; }, self); \
        } else { \
            const scalar_t val = other.to<scalar_t>(); \
            detail::map_elements<bool, scalar_t>(result, detail::kCheapGrain, \
                [val](scalar_t x) { return x op val; }, self); \
        } \
    }); \
    return result; \
}

DEFINE_COMPARISON_OP(eq, ==, Eq)
DEFINE_COMPARISON_OP(ne, !=, Ne)
DEFINE_COMPARISON_OP(lt, <, Lt)
DEFINE_COMPARISON_OP(le, <=, Le)
DEFINE_COMPARISON_OP(gt, >, Gt)
DEFINE_COMPARISON_OP(ge, >=, Ge)

#undef DEFINE_COMPARISON_OP

#define A02_DEFINE_MODULO(name)                                                                  \
PT_OPS_API Tensor name(const Tensor& self, const Tensor& other) {                                    \
    PT_HOST_FALLBACK(name, self, other);                                                         \
    const c10::ScalarType rt = c10::promoteTypes(self.dtype(), other.dtype());                   \
    const Tensor a_t = detail::cast_to(self, rt);                                                \
    const Tensor b_t = detail::cast_to(other, rt);                                               \
    Tensor result = empty(detail::broadcast_shapes(self.sizes(), other.sizes()),                 \
                          TensorOptions().dtype(rt).device(self.device()));                      \
    PT_DISPATCH_ALL_TYPES(rt, #name, [&] {                                                       \
        detail::map_elements<scalar_t, scalar_t, scalar_t>(result, detail::kCostlyGrain,         \
            [](scalar_t x, scalar_t y) { return detail::name##_value(x, y); }, a_t, b_t);        \
    });                                                                                          \
    return result;                                                                               \
}

A02_DEFINE_MODULO(fmod)
A02_DEFINE_MODULO(remainder)
#undef A02_DEFINE_MODULO
} // namespace native
} // namespace at
