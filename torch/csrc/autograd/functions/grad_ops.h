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

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "torch/csrc/autograd/grad_mode.h"
#include <vector>

namespace torch {
namespace autograd {

using at::Tensor;
using at::Scalar;

inline Tensor neg_autograd(const Tensor& self);
inline Tensor exp_autograd(const Tensor& self);
inline Tensor log_autograd(const Tensor& self);
inline Tensor sin_autograd(const Tensor& self);
inline Tensor cos_autograd(const Tensor& self);
inline Tensor sqrt_autograd(const Tensor& self);
inline Tensor square_autograd(const Tensor& self);
inline Tensor add_autograd(const Tensor& self, const Tensor& other, Scalar alpha);
inline Tensor sub_autograd(const Tensor& self, const Tensor& other, Scalar alpha);
inline Tensor mul_autograd(const Tensor& self, const Tensor& other);
inline Tensor div_autograd(const Tensor& self, const Tensor& other);
inline Tensor add_scalar_autograd(const Tensor& self, Scalar other);
inline Tensor mul_scalar_autograd(const Tensor& self, Scalar other);
inline Tensor div_scalar_autograd(const Tensor& self, Scalar other);
inline Tensor pow_autograd(const Tensor& self, Scalar exponent);
inline Tensor sum_autograd(const Tensor& self);
inline Tensor sum_autograd(const Tensor& self, int64_t dim, bool keepdim);
inline Tensor mm_autograd(const Tensor& self, const Tensor& other);
inline Tensor mv_autograd(const Tensor& self, const Tensor& vec);
inline Tensor t_autograd(const Tensor& self);
inline Tensor transpose_autograd(const Tensor& self, int64_t dim0, int64_t dim1);
inline Tensor view_autograd(const Tensor& self, c10::IntArrayRef sizes);
inline Tensor reshape_autograd(const Tensor& self, c10::IntArrayRef sizes);
inline Tensor unsqueeze_autograd(const Tensor& self, int64_t dim);
inline Tensor squeeze_autograd(const Tensor& self, int64_t dim);
inline Tensor bmm_autograd(const Tensor& self, const Tensor& other);
inline Tensor triu_autograd(const Tensor& self, int64_t diagonal);
inline Tensor tril_autograd(const Tensor& self, int64_t diagonal);
inline Tensor diag_autograd(const Tensor& self, int64_t diagonal);
inline Tensor flip_autograd(const Tensor& self, c10::IntArrayRef dims);
inline Tensor roll_autograd(const Tensor& self, c10::IntArrayRef shifts, c10::IntArrayRef dims);
inline Tensor narrow_autograd(const Tensor& self, int64_t dim, int64_t start, int64_t length);
inline Tensor cat_autograd(const std::vector<Tensor>& tensors, int64_t dim);
inline Tensor select_autograd(const Tensor& self, int64_t dim, int64_t index);
inline Tensor where_autograd(const Tensor& condition, const Tensor& x, const Tensor& y);
inline Tensor masked_fill_autograd(const Tensor& self, const Tensor& mask, Scalar value);
inline Tensor scatter_add_autograd(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src);

namespace dbl {

// true inside apply() of a create_graph=true backward
inline bool on() { return GradMode::is_enabled(); }

inline Tensor neg(const Tensor& a) { return on() ? neg_autograd(a) : a.neg(); }
inline Tensor exp(const Tensor& a) { return on() ? exp_autograd(a) : a.exp(); }
inline Tensor log(const Tensor& a) { return on() ? log_autograd(a) : a.log(); }
inline Tensor sin(const Tensor& a) { return on() ? sin_autograd(a) : a.sin(); }
inline Tensor cos(const Tensor& a) { return on() ? cos_autograd(a) : a.cos(); }
inline Tensor sqrt(const Tensor& a) { return on() ? sqrt_autograd(a) : a.sqrt(); }
inline Tensor square(const Tensor& a) { return on() ? square_autograd(a) : a.square(); }
inline Tensor add(const Tensor& a, const Tensor& b) { return on() ? add_autograd(a, b, Scalar(1)) : a.add(b); }
inline Tensor sub(const Tensor& a, const Tensor& b) { return on() ? sub_autograd(a, b, Scalar(1)) : a.sub(b); }
inline Tensor mul(const Tensor& a, const Tensor& b) { return on() ? mul_autograd(a, b) : a.mul(b); }
inline Tensor div(const Tensor& a, const Tensor& b) { return on() ? div_autograd(a, b) : a.div(b); }
inline Tensor add(const Tensor& a, Scalar s) { return on() ? add_scalar_autograd(a, s) : a.add(s); }
inline Tensor mul(const Tensor& a, Scalar s) { return on() ? mul_scalar_autograd(a, s) : a.mul(s); }
inline Tensor div(const Tensor& a, Scalar s) { return on() ? div_scalar_autograd(a, s) : a.div(s); }
inline Tensor pow(const Tensor& a, Scalar e) { return on() ? pow_autograd(a, e) : a.pow(e); }
inline Tensor sum(const Tensor& a) { return on() ? sum_autograd(a) : a.sum(); }
inline Tensor sum(const Tensor& a, int64_t dim, bool keepdim) {
    return on() ? sum_autograd(a, dim, keepdim) : a.sum(dim, keepdim);
}
inline Tensor mm(const Tensor& a, const Tensor& b) { return on() ? mm_autograd(a, b) : a.mm(b); }
inline Tensor mv(const Tensor& a, const Tensor& v) { return on() ? mv_autograd(a, v) : a.mv(v); }
inline Tensor t(const Tensor& a) { return on() ? t_autograd(a) : a.t(); }
inline Tensor transpose(const Tensor& a, int64_t d0, int64_t d1) {
    return on() ? transpose_autograd(a, d0, d1) : a.transpose(d0, d1);
}
inline Tensor view(const Tensor& a, c10::IntArrayRef s) { return on() ? view_autograd(a, s) : a.view(s); }
inline Tensor reshape(const Tensor& a, c10::IntArrayRef s) { return on() ? reshape_autograd(a, s) : a.reshape(s); }
inline Tensor unsqueeze(const Tensor& a, int64_t d) { return on() ? unsqueeze_autograd(a, d) : a.unsqueeze(d); }
inline Tensor squeeze(const Tensor& a, int64_t d) { return on() ? squeeze_autograd(a, d) : a.squeeze(d); }
inline Tensor bmm(const Tensor& a, const Tensor& b) { return on() ? bmm_autograd(a, b) : a.bmm(b); }

// Sum `grad` down to `shape` over broadcast dimensions (same algorithm as the
// maybe_reduce() helpers of the binary backward nodes), graph-recording under
// create_graph.
inline Tensor reduce_to(const Tensor& grad, const std::vector<int64_t>& shape) {
    if (grad.sizes().vec() == shape) return grad;
    Tensor result = grad;
    const int64_t orig_dim = static_cast<int64_t>(shape.size());
    while (result.dim() > orig_dim) result = sum(result, 0, false);
    for (int64_t i = 0; i < orig_dim; ++i) {
        if (shape[i] == 1 && result.size(i) != 1) result = sum(result, i, true);
    }
    return result;
}

// Broadcast a (scalar or keepdim-shaped) gradient to `shape`, graph-recording:
// ones(shape) * g. Used only under create_graph.
inline Tensor expand_like(const Tensor& g, const std::vector<int64_t>& shape) {
    Tensor ones = at::ones(shape, at::TensorOptions().dtype(g.dtype()));
    return mul_autograd(ones, g);
}

// Embed g into zeros along `dim` ([before zeros | g | after zeros]),
// graph-recording (cat of constant zeros and g). Used only under create_graph.
inline Tensor pad_along(const Tensor& g, int64_t dim, int64_t before, int64_t after) {
    if (before == 0 && after == 0) return g;
    std::vector<Tensor> parts;
    std::vector<int64_t> shape = g.sizes().vec();
    auto opts = at::TensorOptions().dtype(g.dtype());
    if (before > 0) { shape[dim] = before; parts.push_back(at::zeros(shape, opts)); }
    parts.push_back(g);
    if (after > 0) { shape[dim] = after; parts.push_back(at::zeros(shape, opts)); }
    return cat_autograd(parts, dim);
}

} // namespace dbl
} // namespace autograd
} // namespace torch
