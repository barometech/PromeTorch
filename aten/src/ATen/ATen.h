#pragma once

// ============================================================================
// ATen - A Tensor Library for PromeTorch
// ============================================================================

// Core
#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

// Native CPU Operations
#include "aten/src/ATen/native/cpu/MathOps.h"

// CUDA Operations (when enabled)
#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#endif

// NMCard Operations (when enabled)
#ifdef PT_USE_NMCARD
#include "aten/src/ATen/nmcard/NMCardDispatch.h"
#endif

// LinQ Operations (when enabled)
#ifdef PT_USE_LINQ
#include "aten/src/ATen/linq/LinQDispatch.h"
#endif
#include "aten/src/ATen/native/cpu/ReduceOps.h"
#include "aten/src/ATen/native/cpu/LinearAlgebra.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"
#include "aten/src/ATen/native/cpu/IndexOps.h"
#include "aten/src/ATen/native/cpu/FFTOps.h"
#include "aten/src/ATen/native/cpu/Einsum.h"
#include "aten/src/ATen/native/cpu/OpsExpansion.h"

// Autograd support for Tensor binary ops (add/sub/mul/div)
#include "torch/csrc/autograd/grad_mode.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/node_pool.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/autograd.h"  // for Node::add_input_metadata definition
#include "torch/csrc/autograd/functions/grad_ops.h"

// ---------------------------------------------------------------------------
// Lightweight backward nodes for Tensor::add/sub/mul/div
// Defined here (not in MathBackward.h) to avoid circular includes.
// These use native:: functions for the backward compute, avoiding dependency
// on Tensor inline methods that are defined later in this file.
// ---------------------------------------------------------------------------
namespace torch {
namespace autograd {

struct TensorAddBackward : public Node {
    at::Scalar alpha_;
    std::vector<int64_t> self_sizes_;
    std::vector<int64_t> other_sizes_;

    TensorAddBackward(at::Scalar alpha, c10::IntArrayRef self_sizes, c10::IntArrayRef other_sizes)
        : alpha_(alpha), self_sizes_(self_sizes.vec()), other_sizes_(other_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            return {dbl::reduce_to(grad, self_sizes_),
                    dbl::reduce_to(dbl::mul(grad, alpha_), other_sizes_)};
        }
        at::Tensor grad_self = grad;
        at::Tensor grad_other = at::native::mul(grad, alpha_);
        grad_self = reduce_grad(grad_self, self_sizes_);
        grad_other = reduce_grad(grad_other, other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorAddBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

struct TensorSubBackward : public Node {
    at::Scalar alpha_;
    std::vector<int64_t> self_sizes_;
    std::vector<int64_t> other_sizes_;

    TensorSubBackward(at::Scalar alpha, c10::IntArrayRef self_sizes, c10::IntArrayRef other_sizes)
        : alpha_(alpha), self_sizes_(self_sizes.vec()), other_sizes_(other_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            return {dbl::reduce_to(grad, self_sizes_),
                    dbl::reduce_to(dbl::mul(grad, at::Scalar(-alpha_.toDouble())), other_sizes_)};
        }
        at::Tensor grad_self = grad;
        at::Tensor neg_alpha = at::native::mul(grad, at::Scalar(-alpha_.toDouble()));
        at::Tensor grad_other = neg_alpha;
        grad_self = reduce_grad(grad_self, self_sizes_);
        grad_other = reduce_grad(grad_other, other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorSubBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

struct TensorMulBackward : public Node {
    at::Tensor saved_self_;
    at::Tensor saved_other_;
    std::vector<int64_t> self_sizes_, other_sizes_;

    TensorMulBackward(const at::Tensor& self, const at::Tensor& other)
        : saved_self_(self), saved_other_(other),
          self_sizes_(self.sizes().vec()), other_sizes_(other.sizes().vec()) {}

    void release_saved_tensors() override {
        saved_self_ = at::Tensor();
        saved_other_ = at::Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            return {dbl::reduce_to(dbl::mul(grad, saved_other_), self_sizes_),
                    dbl::reduce_to(dbl::mul(grad, saved_self_), other_sizes_)};
        }
        at::Tensor grad_self = reduce_grad(at::native::mul(grad, saved_other_), self_sizes_);
        at::Tensor grad_other = reduce_grad(at::native::mul(grad, saved_self_), other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorMulBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

struct TensorDivBackward : public Node {
    at::Tensor saved_self_;
    at::Tensor saved_other_;
    std::vector<int64_t> self_sizes_, other_sizes_;

    TensorDivBackward(const at::Tensor& self, const at::Tensor& other)
        : saved_self_(self), saved_other_(other),
          self_sizes_(self.sizes().vec()), other_sizes_(other.sizes().vec()) {}

    void release_saved_tensors() override {
        saved_self_ = at::Tensor();
        saved_other_ = at::Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            at::Tensor gs = dbl::div(grad, saved_other_);
            at::Tensor go = dbl::neg(dbl::div(dbl::mul(grad, saved_self_), dbl::square(saved_other_)));
            return {dbl::reduce_to(gs, self_sizes_), dbl::reduce_to(go, other_sizes_)};
        }
        at::Tensor grad_self = reduce_grad(at::native::div(grad, saved_other_), self_sizes_);
        at::Tensor other_sq = at::native::mul(saved_other_, saved_other_);
        at::Tensor grad_other = reduce_grad(at::native::mul(
            at::native::div(at::native::mul(grad, saved_self_), other_sq),
            at::Scalar(-1.0)), other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorDivBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

} // namespace autograd
} // namespace torch

namespace at {
PT_OPS_API Tensor maximum(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor minimum(const Tensor& a, const Tensor& b);

// Type conversion
namespace detail_to {
inline bool is_reduced_float(c10::ScalarType t) {
    return t == c10::ScalarType::Half || t == c10::ScalarType::BFloat16;
}

// Visit the elements of `t` in logical row-major order: f(i, off), where i is the logical index
// and off the element offset from t.data_ptr() through t's strides.
template <typename F>
inline void for_each_strided_offset(const Tensor& t, F&& f) {
    const int64_t n = t.numel();
    if (n == 0) return;
    if (t.is_contiguous()) {
        for (int64_t i = 0; i < n; ++i) f(i, i);
        return;
    }
    const int64_t nd = t.dim();
    std::vector<int64_t> idx(static_cast<size_t>(nd), 0);
    int64_t off = 0;
    for (int64_t i = 0; i < n; ++i) {
        f(i, off);
        for (int64_t d = nd - 1; d >= 0; --d) {
            if (++idx[static_cast<size_t>(d)] < t.size(d)) { off += t.stride(d); break; }
            off -= (t.size(d) - 1) * t.stride(d);
            idx[static_cast<size_t>(d)] = 0;
        }
    }
}
PT_OPS_API void convert_reduced_float(const Tensor& src, Tensor& dst);
} // namespace detail_to
PT_OPS_API Tensor cat(const std::vector<Tensor>& tensors, int64_t dim = 0);
PT_OPS_API Tensor stack(const std::vector<Tensor>& tensors, int64_t dim = 0);

} // namespace at

// ============================================================================
// Functional API (torch namespace)
// ============================================================================

namespace torch {

// Import factory functions
using at::empty;
using at::zeros;
using at::ones;
using at::full;
using at::rand;
using at::randn;
using at::randint;
using at::arange;
using at::linspace;
using at::eye;
using at::tensor;
PT_OPS_API Tensor add(const Tensor& a, const Tensor& b, Scalar alpha = 1);
PT_OPS_API Tensor sub(const Tensor& a, const Tensor& b, Scalar alpha = 1);
PT_OPS_API Tensor mul(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor div(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor relu(const Tensor& input);
PT_OPS_API Tensor sigmoid(const Tensor& input);
PT_OPS_API Tensor tanh(const Tensor& input);
PT_OPS_API Tensor silu(const Tensor& input);
PT_OPS_API Tensor gelu(const Tensor& input);
PT_OPS_API Tensor matmul(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor mm(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor bmm(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor sum(const Tensor& t);
PT_OPS_API Tensor mean(const Tensor& t);
PT_OPS_API Tensor max(const Tensor& t);
PT_OPS_API Tensor min(const Tensor& t);
PT_OPS_API Tensor cat(const std::vector<Tensor>& tensors, int64_t dim = 0);
PT_OPS_API Tensor stack(const std::vector<Tensor>& tensors, int64_t dim = 0);
PT_OPS_API Tensor squeeze(const Tensor& t);
PT_OPS_API Tensor unsqueeze(const Tensor& t, int64_t dim);
PT_OPS_API Tensor transpose(const Tensor& t, int64_t dim0, int64_t dim1);
PT_OPS_API Tensor where(const Tensor& condition, const Tensor& x, const Tensor& y);
PT_OPS_API Tensor nonzero(const Tensor& t);
PT_OPS_API std::tuple<Tensor, Tensor> sort(const Tensor& t, int64_t dim = -1, bool descending = false);
PT_OPS_API Tensor argsort(const Tensor& t, int64_t dim = -1, bool descending = false);
PT_OPS_API std::tuple<Tensor, Tensor> topk(const Tensor& t, int64_t k, int64_t dim = -1, bool largest = true, bool sorted = true);
PT_OPS_API Tensor cumsum(const Tensor& t, int64_t dim);
PT_OPS_API Tensor cumprod(const Tensor& t, int64_t dim);
PT_OPS_API Tensor clamp(const Tensor& t, Scalar min_val, Scalar max_val);
PT_OPS_API Tensor triu(const Tensor& t, int64_t diagonal = 0);
PT_OPS_API Tensor tril(const Tensor& t, int64_t diagonal = 0);
PT_OPS_API Tensor diag(const Tensor& t, int64_t diagonal = 0);
PT_OPS_API Tensor einsum(const std::string& equation, const std::vector<Tensor>& tensors);
PT_OPS_API Tensor inverse(const Tensor& t);
PT_OPS_API Tensor det(const Tensor& t);
PT_OPS_API Tensor trace(const Tensor& t);
PT_OPS_API Tensor cholesky(const Tensor& t, bool upper = false);
PT_OPS_API Tensor solve(const Tensor& A, const Tensor& b);
PT_OPS_API Tensor cross(const Tensor& a, const Tensor& b, int64_t dim = -1);
PT_OPS_API Tensor matrix_norm(const Tensor& t, double ord = 2.0);
PT_OPS_API Tensor lstsq(const Tensor& A, const Tensor& b);
PT_OPS_API at::native::SVDResult svd(const Tensor& t, bool full = true);
PT_OPS_API Tensor pinverse(const Tensor& t, double rcond = 1e-15);
PT_OPS_API at::native::EigResult eig(const Tensor& t);
PT_OPS_API Tensor& scatter_reduce_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src, const std::string& reduce);
PT_OPS_API Tensor searchsorted(const Tensor& sorted, const Tensor& values, bool right = false);

namespace linalg {
PT_OPS_API at::native::LUResult lu(const Tensor& t);
PT_OPS_API Tensor inv(const Tensor& t);
PT_OPS_API Tensor solve(const Tensor& A, const Tensor& b);
PT_OPS_API Tensor det(const Tensor& t);
PT_OPS_API Tensor cholesky(const Tensor& t, bool upper = false);
PT_OPS_API at::native::QRResult qr(const Tensor& t);
PT_OPS_API at::native::SVDResult svd(const Tensor& t, bool full = true);
PT_OPS_API at::native::EigResult eig(const Tensor& t);
PT_OPS_API Tensor lstsq(const Tensor& A, const Tensor& b);
PT_OPS_API Tensor pinverse(const Tensor& t, double rcond = 1e-15);
PT_OPS_API Tensor matrix_norm(const Tensor& t, double ord = 2.0);
PT_OPS_API Tensor cross(const Tensor& a, const Tensor& b, int64_t dim = -1);
}
PT_OPS_API Tensor flip(const Tensor& t, c10::IntArrayRef dims);
PT_OPS_API Tensor roll(const Tensor& t, c10::IntArrayRef shifts, c10::IntArrayRef dims);
PT_OPS_API std::vector<Tensor> meshgrid(const std::vector<Tensor>& tensors, const std::string& indexing = "ij");
PT_OPS_API Tensor repeat_interleave(const Tensor& t, int64_t repeats, int64_t dim = 0);
PT_OPS_API std::tuple<Tensor, Tensor, Tensor> unique(const Tensor& t, bool sorted = true, bool return_inverse = false, bool return_counts = false);
PT_OPS_API Tensor tril_indices(int64_t row, int64_t col, int64_t offset = 0);
PT_OPS_API Tensor triu_indices(int64_t row, int64_t col, int64_t offset = 0);

// FFT namespace
namespace fft {
PT_OPS_API Tensor fft(const Tensor& t, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor ifft(const Tensor& t, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor rfft(const Tensor& t, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor irfft(const Tensor& t, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor fft2(const Tensor& t);
PT_OPS_API Tensor ifft2(const Tensor& t);
PT_OPS_API Tensor fftfreq(int64_t n, double d = 1.0);
PT_OPS_API Tensor rfftfreq(int64_t n, double d = 1.0);
PT_OPS_API Tensor fftshift(const Tensor& t, c10::IntArrayRef dims = {});
PT_OPS_API Tensor ifftshift(const Tensor& t, c10::IntArrayRef dims = {});
}

// ============================================================================
// OpsExpansion aliases — user-facing (torch::op_name)
// ============================================================================

// Shape / view
using at::native::squeeze_dim;
using at::native::unbind;
using at::native::movedim;
using at::native::permute_dims;
using at::native::view_as;
using at::native::reshape_as;
using at::native::expand_as;
using at::native::broadcast_to;
using at::native::split_sizes;
using at::native::pad;
using at::native::pad_constant;
using at::native::pad_reflect;
using at::native::pad_replicate;
using at::native::unfold_window;
using at::native::fold_window;
using at::native::tile;
using at::native::stack_along_dim;
using at::native::meshgrid_ij;
using at::native::cartesian_prod;

// Index
using at::native::gather_dim;
using at::native::scatter_dim;
using at::native::scatter_add_dim;
using at::native::index_add;
using at::native::index_copy;
using at::native::masked_scatter;

// Reduce
using at::native::argmax_dim;
using at::native::argmin_dim;
using at::native::topk_along_dim;
using at::native::all_reduce;
using at::native::any_reduce;

// Linalg
using at::native::diagonal;
using at::native::outer_product;
using at::native::kron;

// Logical
using at::native::logical_and;
using at::native::logical_or;
using at::native::logical_not;
using at::native::logical_xor;

// Float classification
using at::native::isfinite;
using at::native::isinf;
using at::native::isnan;
using at::native::isclose;

// Misc elementwise
using at::native::lerp;
using at::native::hypot;
using at::native::atan2;

// New ops (2026-04-18)
using at::native::logsumexp;
using at::native::one_hot;
using at::native::allclose;
using at::native::equal;
using at::native::floor_divide;

} // namespace torch

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/ATen-inl.h"
#endif
