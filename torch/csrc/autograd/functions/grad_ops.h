#pragma once

// ============================================================================
// dbl:: — graph-recording ops for backward formulas (double backward)
// ============================================================================
// Under create_graph=true the engine runs Node::apply() with GradMode enabled
// and expects the returned gradients to carry a derivative graph. Most backward
// formulas are written with Tensor member ops (x.mul(Scalar), x.cos(), x.t(),
// grad.item(), ...) that do NOT record autograd, so the second derivative was
// silently lost or wrong (audit A03, E06).
//
// dbl::<op> records the graph through the *_autograd wrappers ONLY when grad
// mode is on (create_graph); otherwise it calls exactly the member op the
// formula used before, so first-order backward (including CUDA dispatch) is
// unchanged. Nodes that use these helpers for their whole formula report
// Node::DoubleBackward::kSupported; the engine guards every other node (see
// Engine::guard_double_backward).
//
// The *_autograd wrappers are defined in torch/csrc/autograd/autograd.h, which
// every translation unit that instantiates backward nodes includes; they are
// only declared here to break the header cycle.

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "torch/csrc/autograd/grad_mode.h"
#include <vector>

namespace torch {
namespace autograd {

using at::Tensor;
using at::Scalar;

PT_OPS_API Tensor neg_autograd(const Tensor& self);
PT_OPS_API Tensor exp_autograd(const Tensor& self);
PT_OPS_API Tensor log_autograd(const Tensor& self);
PT_OPS_API Tensor sin_autograd(const Tensor& self);
PT_OPS_API Tensor cos_autograd(const Tensor& self);
PT_OPS_API Tensor sqrt_autograd(const Tensor& self);
PT_OPS_API Tensor square_autograd(const Tensor& self);
PT_OPS_API Tensor add_autograd(const Tensor& self, const Tensor& other, Scalar alpha);
PT_OPS_API Tensor sub_autograd(const Tensor& self, const Tensor& other, Scalar alpha);
PT_OPS_API Tensor mul_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor div_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor add_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor mul_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor div_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor pow_autograd(const Tensor& self, Scalar exponent);
PT_OPS_API Tensor sum_autograd(const Tensor& self);
PT_OPS_API Tensor sum_autograd(const Tensor& self, int64_t dim, bool keepdim);
PT_OPS_API Tensor mm_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor mv_autograd(const Tensor& self, const Tensor& vec);
PT_OPS_API Tensor t_autograd(const Tensor& self);
PT_OPS_API Tensor transpose_autograd(const Tensor& self, int64_t dim0, int64_t dim1);
PT_OPS_API Tensor view_autograd(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor reshape_autograd(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor unsqueeze_autograd(const Tensor& self, int64_t dim);
PT_OPS_API Tensor squeeze_autograd(const Tensor& self, int64_t dim);
PT_OPS_API Tensor bmm_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor triu_autograd(const Tensor& self, int64_t diagonal);
PT_OPS_API Tensor tril_autograd(const Tensor& self, int64_t diagonal);
PT_OPS_API Tensor diag_autograd(const Tensor& self, int64_t diagonal);
PT_OPS_API Tensor flip_autograd(const Tensor& self, c10::IntArrayRef dims);
PT_OPS_API Tensor roll_autograd(const Tensor& self, c10::IntArrayRef shifts, c10::IntArrayRef dims);
PT_OPS_API Tensor narrow_autograd(const Tensor& self, int64_t dim, int64_t start, int64_t length);
PT_OPS_API Tensor cat_autograd(const std::vector<Tensor>& tensors, int64_t dim);
PT_OPS_API Tensor select_autograd(const Tensor& self, int64_t dim, int64_t index);
PT_OPS_API Tensor where_autograd(const Tensor& condition, const Tensor& x, const Tensor& y);
PT_OPS_API Tensor masked_fill_autograd(const Tensor& self, const Tensor& mask, Scalar value);
PT_OPS_API Tensor scatter_add_autograd(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src);

namespace dbl {

// true inside apply() of a create_graph=true backward
inline bool on() { return GradMode::is_enabled(); }
PT_OPS_API Tensor neg(const Tensor& a);
PT_OPS_API Tensor exp(const Tensor& a);
PT_OPS_API Tensor log(const Tensor& a);
PT_OPS_API Tensor sin(const Tensor& a);
PT_OPS_API Tensor cos(const Tensor& a);
PT_OPS_API Tensor sqrt(const Tensor& a);
PT_OPS_API Tensor square(const Tensor& a);
PT_OPS_API Tensor add(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor sub(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor mul(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor div(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor add(const Tensor& a, Scalar s);
PT_OPS_API Tensor mul(const Tensor& a, Scalar s);
PT_OPS_API Tensor div(const Tensor& a, Scalar s);
PT_OPS_API Tensor pow(const Tensor& a, Scalar e);
PT_OPS_API Tensor sum(const Tensor& a);
PT_OPS_API Tensor sum(const Tensor& a, int64_t dim, bool keepdim);
PT_OPS_API Tensor mm(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor mv(const Tensor& a, const Tensor& v);
PT_OPS_API Tensor t(const Tensor& a);
PT_OPS_API Tensor transpose(const Tensor& a, int64_t d0, int64_t d1);
PT_OPS_API Tensor view(const Tensor& a, c10::IntArrayRef s);
PT_OPS_API Tensor reshape(const Tensor& a, c10::IntArrayRef s);
PT_OPS_API Tensor unsqueeze(const Tensor& a, int64_t d);
PT_OPS_API Tensor squeeze(const Tensor& a, int64_t d);
PT_OPS_API Tensor bmm(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor reduce_to(const Tensor& grad, const std::vector<int64_t>& shape);
PT_OPS_API Tensor expand_like(const Tensor& g, const std::vector<int64_t>& shape);
PT_OPS_API Tensor pad_along(const Tensor& g, int64_t dim, int64_t before, int64_t after);

} // namespace dbl
} // namespace autograd
} // namespace torch

#if !defined(PT_PREBUILT_OPS)
#include "torch/csrc/autograd/functions/grad_ops-inl.h"
#endif
