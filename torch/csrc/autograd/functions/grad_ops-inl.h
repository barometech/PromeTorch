#pragma once

// Function bodies of grad_ops.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "torch/csrc/autograd/functions/grad_ops.h"

namespace torch {
namespace autograd {
namespace dbl {

PT_OPS_API Tensor neg(const Tensor& a) { return on() ? neg_autograd(a) : a.neg(); }
PT_OPS_API Tensor exp(const Tensor& a) { return on() ? exp_autograd(a) : a.exp(); }
PT_OPS_API Tensor log(const Tensor& a) { return on() ? log_autograd(a) : a.log(); }
PT_OPS_API Tensor sin(const Tensor& a) { return on() ? sin_autograd(a) : a.sin(); }
PT_OPS_API Tensor cos(const Tensor& a) { return on() ? cos_autograd(a) : a.cos(); }
PT_OPS_API Tensor sqrt(const Tensor& a) { return on() ? sqrt_autograd(a) : a.sqrt(); }
PT_OPS_API Tensor square(const Tensor& a) { return on() ? square_autograd(a) : a.square(); }
PT_OPS_API Tensor add(const Tensor& a, const Tensor& b) { return on() ? add_autograd(a, b, Scalar(1)) : a.add(b); }
PT_OPS_API Tensor sub(const Tensor& a, const Tensor& b) { return on() ? sub_autograd(a, b, Scalar(1)) : a.sub(b); }
PT_OPS_API Tensor mul(const Tensor& a, const Tensor& b) { return on() ? mul_autograd(a, b) : a.mul(b); }
PT_OPS_API Tensor div(const Tensor& a, const Tensor& b) { return on() ? div_autograd(a, b) : a.div(b); }
PT_OPS_API Tensor add(const Tensor& a, Scalar s) { return on() ? add_scalar_autograd(a, s) : a.add(s); }
PT_OPS_API Tensor mul(const Tensor& a, Scalar s) { return on() ? mul_scalar_autograd(a, s) : a.mul(s); }
PT_OPS_API Tensor div(const Tensor& a, Scalar s) { return on() ? div_scalar_autograd(a, s) : a.div(s); }
PT_OPS_API Tensor pow(const Tensor& a, Scalar e) { return on() ? pow_autograd(a, e) : a.pow(e); }
PT_OPS_API Tensor sum(const Tensor& a) { return on() ? sum_autograd(a) : a.sum(); }
PT_OPS_API Tensor sum(const Tensor& a, int64_t dim, bool keepdim) {
    return on() ? sum_autograd(a, dim, keepdim) : a.sum(dim, keepdim);
}
PT_OPS_API Tensor mm(const Tensor& a, const Tensor& b) { return on() ? mm_autograd(a, b) : a.mm(b); }
PT_OPS_API Tensor mv(const Tensor& a, const Tensor& v) { return on() ? mv_autograd(a, v) : a.mv(v); }
PT_OPS_API Tensor t(const Tensor& a) { return on() ? t_autograd(a) : a.t(); }
PT_OPS_API Tensor transpose(const Tensor& a, int64_t d0, int64_t d1) {
    return on() ? transpose_autograd(a, d0, d1) : a.transpose(d0, d1);
}
PT_OPS_API Tensor view(const Tensor& a, c10::IntArrayRef s) { return on() ? view_autograd(a, s) : a.view(s); }
PT_OPS_API Tensor reshape(const Tensor& a, c10::IntArrayRef s) { return on() ? reshape_autograd(a, s) : a.reshape(s); }
PT_OPS_API Tensor unsqueeze(const Tensor& a, int64_t d) { return on() ? unsqueeze_autograd(a, d) : a.unsqueeze(d); }
PT_OPS_API Tensor squeeze(const Tensor& a, int64_t d) { return on() ? squeeze_autograd(a, d) : a.squeeze(d); }
PT_OPS_API Tensor bmm(const Tensor& a, const Tensor& b) { return on() ? bmm_autograd(a, b) : a.bmm(b); }

// Sum `grad` down to `shape` over broadcast dimensions (same algorithm as the
// maybe_reduce() helpers of the binary backward nodes), graph-recording under
// create_graph.
PT_OPS_API Tensor reduce_to(const Tensor& grad, const std::vector<int64_t>& shape) {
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
PT_OPS_API Tensor expand_like(const Tensor& g, const std::vector<int64_t>& shape) {
    Tensor ones = at::ones(shape, at::TensorOptions().dtype(g.dtype()));
    return mul_autograd(ones, g);
}

// Embed g into zeros along `dim` ([before zeros | g | after zeros]),
// graph-recording (cat of constant zeros and g). Used only under create_graph.
PT_OPS_API Tensor pad_along(const Tensor& g, int64_t dim, int64_t before, int64_t after) {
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
