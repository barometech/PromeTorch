#pragma once

// ============================================================================
// OpsExpansion.h — Batch 2026-04-18
//
// Adds 50+ missing tensor ops to PromeTorch.
// Everything lives in at::native and is header-only.
// Focus: composite/derived ops that wrap existing primitives (safe & small),
// plus a handful of hot loops for stuff we couldn't route through existing
// native::* helpers.
//
// Naming convention: where a name would collide with an existing overload,
// we add `_dim` / `_along_dim` / `_reduce` suffixes. `_dim` aliases also let
// the Python bindings disambiguate.
// ============================================================================

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/MathOps.h"
#include "aten/src/ATen/native/cpu/ReduceOps.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"
#include "aten/src/ATen/native/cpu/IndexOps.h"
#include "aten/src/ATen/native/cpu/LinearAlgebra.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <tuple>
#include <vector>

namespace at {
namespace native {
PT_OPS_API Tensor squeeze_dim(const Tensor& self, int64_t dim);
PT_OPS_API std::vector<Tensor> unbind(const Tensor& self, int64_t dim = 0);
PT_OPS_API Tensor movedim(const Tensor& self, int64_t src, int64_t dst);
PT_OPS_API Tensor permute_dims(const Tensor& self, c10::IntArrayRef dims);
PT_OPS_API Tensor view_as(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor reshape_as(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor expand_as(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor broadcast_to(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API std::vector<Tensor> split_sizes(const Tensor& self,
                                       c10::IntArrayRef sizes,
                                       int64_t dim = 0);

// ============================================================================
// Padding — constant / reflect / replicate, last-dim 1D only (most common).
// For multi-dim pad, specify pair-per-dim in (begin, end) order starting from
// the LAST dim, matching torch.nn.functional.pad semantics.
// ============================================================================

namespace detail_pad {
PT_OPS_API std::vector<int64_t> compute_output_shape(const Tensor& self,
                                                 c10::IntArrayRef pad);
}  // namespace detail_pad
PT_OPS_API Tensor pad_constant(const Tensor& self,
                           c10::IntArrayRef pad,
                           Scalar value = Scalar(0));
PT_OPS_API Tensor pad(const Tensor& self,
                  c10::IntArrayRef pad,
                  const std::string& mode = "constant",
                  Scalar value = Scalar(0));
PT_OPS_API Tensor pad_reflect(const Tensor& self, c10::IntArrayRef p);
PT_OPS_API Tensor pad_replicate(const Tensor& self, c10::IntArrayRef p);
PT_OPS_API Tensor unfold_window(const Tensor& self,
                            int64_t dim,
                            int64_t size,
                            int64_t step);
PT_OPS_API Tensor fold_window(const Tensor& windows,
                          int64_t dim,
                          int64_t src_len,
                          int64_t step);
PT_OPS_API Tensor tile(const Tensor& self, c10::IntArrayRef reps);
PT_OPS_API Tensor stack_along_dim(const std::vector<Tensor>& ts, int64_t dim = 0);
PT_OPS_API std::vector<Tensor> meshgrid_ij(const std::vector<Tensor>& ts);
PT_OPS_API Tensor cartesian_prod(const std::vector<Tensor>& ts);
PT_OPS_API Tensor gather_dim(const Tensor& self, int64_t dim, const Tensor& index);
PT_OPS_API Tensor scatter_dim(const Tensor& self,
                          int64_t dim,
                          const Tensor& index,
                          const Tensor& src);
PT_OPS_API Tensor scatter_add_dim(const Tensor& self,
                              int64_t dim,
                              const Tensor& index,
                              const Tensor& src);
PT_OPS_API Tensor index_add(const Tensor& self,
                        int64_t dim,
                        const Tensor& index,
                        const Tensor& src);
PT_OPS_API Tensor index_copy(const Tensor& self,
                         int64_t dim,
                         const Tensor& index,
                         const Tensor& src);
PT_OPS_API Tensor masked_scatter(const Tensor& self,
                             const Tensor& mask,
                             const Tensor& source);
PT_OPS_API Tensor argmax_dim(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor argmin_dim(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API std::tuple<Tensor, Tensor> topk_along_dim(const Tensor& self,
                                                 int64_t k,
                                                 int64_t dim = -1,
                                                 bool largest = true,
                                                 bool sorted = true);
PT_OPS_API Tensor all_reduce(const Tensor& self);
PT_OPS_API Tensor any_reduce(const Tensor& self);
PT_OPS_API Tensor diagonal(const Tensor& self, int64_t offset = 0);
PT_OPS_API Tensor outer_product(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor kron(const Tensor& a, const Tensor& b);

// ============================================================================
// Logical ops
// ============================================================================

// Any nonzero value (NaN included) is true; operands broadcast; the result is Bool.
namespace detail_logical {
PT_OPS_API Tensor truth(const Tensor& t);

template <typename Fn>
Tensor bool_binary(const Tensor& a, const Tensor& b, Fn fn) {
    const Tensor x = truth(a), y = truth(b);
    Tensor out = empty(detail::broadcast_shapes(a.sizes(), b.sizes()),
                       TensorOptions().dtype(c10::ScalarType::Bool).device(a.device()));
    detail::map_elements<bool, bool, bool>(out, detail::kCheapGrain, fn, x, y);
    return out;
}

}  // namespace detail_logical
PT_OPS_API Tensor logical_and(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor logical_or(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor logical_xor(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor logical_not(const Tensor& a);
PT_OPS_API Tensor isfinite(const Tensor& self);
PT_OPS_API Tensor isinf(const Tensor& self);
PT_OPS_API Tensor isnan(const Tensor& self);
PT_OPS_API Tensor isclose(const Tensor& a, const Tensor& b,
                      double rtol = 1e-5,
                      double atol = 1e-8,
                      bool equal_nan = false);
PT_OPS_API Tensor lerp(const Tensor& start, const Tensor& end, Scalar weight);
PT_OPS_API Tensor hypot(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor atan2(const Tensor& y, const Tensor& x);
PT_OPS_API Tensor one_hot(const Tensor& indices, int64_t num_classes = -1);
PT_OPS_API bool allclose(const Tensor& a, const Tensor& b,
                     double rtol = 1e-5,
                     double atol = 1e-8,
                     bool equal_nan = false);
PT_OPS_API bool equal(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor floor_divide(const Tensor& a, const Tensor& b);

}  // namespace native
}  // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/OpsExpansion-inl.h"
#endif
