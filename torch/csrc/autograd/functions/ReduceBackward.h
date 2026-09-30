#pragma once

#include "torch/csrc/autograd/node.h"
#include "aten/src/ATen/ATen.h"
#include "torch/csrc/autograd/functions/grad_ops.h"

namespace torch {
namespace autograd {

using at::Tensor;
using at::Scalar;

// ============================================================================
// Sum Backward Functions
// ============================================================================

// Sum all elements: d/dx[sum(x)] = 1 (expanded to input shape)
struct SumBackward : public Node {
    std::vector<int64_t> input_sizes_;

    explicit SumBackward(c10::IntArrayRef input_sizes)
        : input_sizes_(input_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        // create_graph: keep the graph of grad (item() would cut it)
        if (dbl::on()) return {dbl::expand_like(grad, input_sizes_)};
        // Expand scalar gradient to input shape, in the gradient's dtype
        // (at::full defaulted to Float: a Float64 graph got a Float gradient
        // that later ops read as double — garbage, audit A05-018 / A03)
        Tensor result = at::full(input_sizes_, grad.item(), at::TensorOptions().dtype(grad.dtype()));
#ifdef PT_USE_CUDA
        if (grad.is_cuda()) {
            result = at::to_cuda(result);
        }
#endif
        return {result};
    }

    std::string name() const override { return "SumBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Sum along dimension: gradient is broadcast along reduced dimension
struct SumDimBackward : public Node {
    std::vector<int64_t> input_sizes_;
    int64_t dim_;
    bool keepdim_;

    SumDimBackward(c10::IntArrayRef input_sizes, int64_t dim, bool keepdim)
        : input_sizes_(input_sizes.vec()), dim_(dim), keepdim_(keepdim) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        if (dbl::on()) {
            Tensor r = keepdim_ ? grad : dbl::unsqueeze(grad, dim_);
            return {dbl::expand_like(r, input_sizes_)};
        }
        Tensor result = grad;

        // If keepdim was false, unsqueeze to add the dimension back
        if (!keepdim_) {
            result = result.unsqueeze(dim_);
        }

        // Expand to original shape
        return {result.expand(input_sizes_)};
    }

    std::string name() const override { return "SumDimBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Mean Backward Functions
// ============================================================================

// Mean all elements: d/dx[mean(x)] = 1/numel
struct MeanBackward : public Node {
    std::vector<int64_t> input_sizes_;
    int64_t numel_;

    explicit MeanBackward(c10::IntArrayRef input_sizes)
        : input_sizes_(input_sizes.vec()) {
        numel_ = 1;
        for (auto s : input_sizes_) {
            numel_ *= s;
        }
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        if (dbl::on()) {
            return {dbl::div(dbl::expand_like(grad, input_sizes_), Scalar(static_cast<double>(numel_)))};
        }
        // Gradient is 1/numel at each position
        double scale = 1.0 / static_cast<double>(numel_);
        Tensor result = at::full(input_sizes_, Scalar(grad.item().toDouble() * scale),
                                 at::TensorOptions().dtype(grad.dtype()));
#ifdef PT_USE_CUDA
        if (grad.is_cuda()) {
            result = at::to_cuda(result);
        }
#endif
        return {result};
    }

    std::string name() const override { return "MeanBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Mean along dimension
struct MeanDimBackward : public Node {
    std::vector<int64_t> input_sizes_;
    int64_t dim_;
    bool keepdim_;
    int64_t dim_size_;

    MeanDimBackward(c10::IntArrayRef input_sizes, int64_t dim, bool keepdim)
        : input_sizes_(input_sizes.vec()), dim_(dim), keepdim_(keepdim) {
        // Normalize negative dim
        if (dim_ < 0) {
            dim_ = dim_ + static_cast<int64_t>(input_sizes_.size());
        }
        dim_size_ = input_sizes_[dim_];
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        if (dbl::on()) {
            Tensor r = keepdim_ ? grad : dbl::unsqueeze(grad, dim_);
            return {dbl::div(dbl::expand_like(r, input_sizes_), Scalar(static_cast<double>(dim_size_)))};
        }
        Tensor result = grad;

        // If keepdim was false, unsqueeze to add the dimension back
        if (!keepdim_) {
            result = result.unsqueeze(dim_);
        }

        // Expand and scale by 1/dim_size
        result = result.expand(input_sizes_);
        return {result.div(Scalar(static_cast<double>(dim_size_)))};
    }

    std::string name() const override { return "MeanDimBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Max/Min Backward Functions
// ============================================================================

// Max all elements: gradient flows only to the maximum element
struct MaxBackward : public Node {
    Tensor self_;
    Tensor result_;

    MaxBackward(const Tensor& self, const Tensor& result)
        : self_(self), result_(result) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        // Create mask where input equals max value
        Tensor max_val = result_;
        Tensor mask = self_.eq(max_val.expand(self_.sizes()));

        // Distribute gradient among max elements
        // If multiple maxes, divide gradient equally
        Tensor count = mask.to(c10::ScalarType::Float).sum();
        double num_maxes = count.item().toDouble();
        if (num_maxes == 0) num_maxes = 1;

        Tensor result = at::zeros(self_.sizes());
        auto grad_result = at::native::where(mask, at::full(self_.sizes(), Scalar(grad.item().toDouble() / num_maxes)), result);


        return {grad_result};
    }

    std::string name() const override { return "MaxBackward"; }
};

// Max along dimension
struct MaxDimBackward : public Node {
    Tensor self_;
    Tensor indices_;
    int64_t dim_;
    bool keepdim_;

    MaxDimBackward(const Tensor& self, const Tensor& indices, int64_t dim, bool keepdim)
        : self_(self), indices_(indices), dim_(dim), keepdim_(keepdim) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        indices_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        Tensor grad_expanded = grad;
        Tensor indices_expanded = indices_;

        // If keepdim was false, unsqueeze
        if (!keepdim_) {
            grad_expanded = grad_expanded.unsqueeze(dim_);
            indices_expanded = indices_expanded.unsqueeze(dim_);
        }

        // Scatter gradient to max positions
        Tensor result = at::zeros(self_.sizes());
        auto grad_result = at::native::scatter(result, dim_, indices_expanded, grad_expanded);


        return {grad_result};
    }

    std::string name() const override { return "MaxDimBackward"; }
};

// Min all elements
struct MinBackward : public Node {
    Tensor self_;
    Tensor result_;

    MinBackward(const Tensor& self, const Tensor& result)
        : self_(self), result_(result) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        Tensor min_val = result_;
        Tensor mask = self_.eq(min_val.expand(self_.sizes()));

        Tensor count = mask.to(c10::ScalarType::Float).sum();
        double num_mins = count.item().toDouble();
        if (num_mins == 0) num_mins = 1;

        Tensor result = at::zeros(self_.sizes());
        auto grad_result = at::native::where(mask, at::full(self_.sizes(), Scalar(grad.item().toDouble() / num_mins)), result);


        return {grad_result};
    }

    std::string name() const override { return "MinBackward"; }
};

// Min along dimension
struct MinDimBackward : public Node {
    Tensor self_;
    Tensor indices_;
    int64_t dim_;
    bool keepdim_;

    MinDimBackward(const Tensor& self, const Tensor& indices, int64_t dim, bool keepdim)
        : self_(self), indices_(indices), dim_(dim), keepdim_(keepdim) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        indices_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        Tensor grad_expanded = grad;
        Tensor indices_expanded = indices_;

        if (!keepdim_) {
            grad_expanded = grad_expanded.unsqueeze(dim_);
            indices_expanded = indices_expanded.unsqueeze(dim_);
        }

        Tensor result = at::zeros(self_.sizes());
        auto grad_result = at::native::scatter(result, dim_, indices_expanded, grad_expanded);


        return {grad_result};
    }

    std::string name() const override { return "MinDimBackward"; }
};

// ============================================================================
// Prod Backward
// ============================================================================

// Prod all elements: d/dx_i[prod(x)] = prod(x) / x_i
struct ProdBackward : public Node {
    Tensor self_;
    Tensor result_;

    ProdBackward(const Tensor& self, const Tensor& result)
        : self_(self), result_(result) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        // Safe approach: for each element, compute product of all OTHER elements
        // Avoids div-by-zero when input has zeros
        Tensor grad_input = at::zeros(self_.sizes());
        const float* self_data = self_.data_ptr<float>();
        float* grad_data = grad_input.mutable_data_ptr<float>();
        float grad_scalar = grad.item().toFloat();
        int64_t n = self_.numel();

        for (int64_t i = 0; i < n; ++i) {
            float prod_others = 1.0f;
            for (int64_t j = 0; j < n; ++j) {
                if (j != i) prod_others *= self_data[j];
            }
            grad_data[i] = grad_scalar * prod_others;
        }


        return {grad_input};
    }

    std::string name() const override { return "ProdBackward"; }
};

// ============================================================================
// Var/Std Backward
// ============================================================================

// Var: d/dx[var(x)] = 2 * (x - mean(x)) / (n - 1) for unbiased
struct VarBackward : public Node {
    Tensor self_;
    bool unbiased_;

    VarBackward(const Tensor& self, bool unbiased)
        : self_(self), unbiased_(unbiased) {}

    void release_saved_tensors() override {
        self_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        int64_t n = self_.numel();
        double denom = unbiased_ ? (n - 1) : n;
        if (denom == 0) denom = 1;

        Tensor mean = self_.mean();
        Tensor diff = self_.sub(mean.expand(self_.sizes()));

        // d/dx = 2 * (x - mean) / denom * grad
        Tensor grad_input = diff.mul(Scalar(2.0 / denom * grad.item().toDouble()));


        return {grad_input};
    }

    std::string name() const override { return "VarBackward"; }
};

// Std: d/dx[std(x)] = d/dx[sqrt(var(x))] = d_var / (2 * std)
struct StdBackward : public Node {
    Tensor self_;
    Tensor result_;
    bool unbiased_;

    StdBackward(const Tensor& self, const Tensor& result, bool unbiased)
        : self_(self), result_(result), unbiased_(unbiased) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        int64_t n = self_.numel();
        double denom = unbiased_ ? (n - 1) : n;
        if (denom == 0) denom = 1;

        double std_val = result_.item().toDouble();
        if (std_val == 0) std_val = 1e-12;  // Avoid division by zero

        Tensor mean = self_.mean();
        Tensor diff = self_.sub(mean.expand(self_.sizes()));

        // d/dx = (x - mean) / (denom * std) * grad
        Tensor grad_input = diff.mul(Scalar(grad.item().toDouble() / (denom * std_val)));


        return {grad_input};
    }

    std::string name() const override { return "StdBackward"; }
};

// ============================================================================
// Norm Backward
// ============================================================================

// L2 Norm: d/dx[||x||_2] = x / ||x||_2
struct NormBackward : public Node {
    Tensor self_;
    Tensor result_;
    double p_;

    NormBackward(const Tensor& self, const Tensor& result, double p)
        : self_(self), result_(result), p_(p) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        double norm_val = result_.item().toDouble();
        if (norm_val == 0) norm_val = 1e-12;

        Tensor grad_input;
        if (p_ == 2.0) {
            // L2: grad_input = grad * x / ||x||
            grad_input = self_.mul(Scalar(grad.item().toDouble() / norm_val));
        } else if (p_ == 1.0) {
            // L1: grad_input = grad * sign(x)
            grad_input = self_.sign().mul(Scalar(grad.item()));
        } else {
            // General p-norm: grad_input = grad * sign(x) * |x|^(p-1) / ||x||^(p-1)
            Tensor abs_x = self_.abs();
            Tensor sign_x = self_.sign();
            double norm_pow = std::pow(norm_val, p_ - 1);
            if (norm_pow == 0) norm_pow = 1e-12;

            grad_input = sign_x.mul(abs_x.pow(Scalar(p_ - 1)))
                               .mul(Scalar(grad.item().toDouble() / norm_pow));
        }


        return {grad_input};
    }

    std::string name() const override { return "NormBackward"; }
};

// ============================================================================
// NormDimBackward - Norm along a single dimension
// Forward:
//   out = norm(input, p, dim, keepdim)
// Backward (per outer/inner slice, along the reduced dim):
//   p == 2:  grad_in = grad_out * input / out               (broadcast over dim)
//   p == 1:  grad_in = grad_out * sign(input)
//   p == inf: grad_in only at argmax |input|
//   general: grad_in = grad_out * sign(input) * |input|^(p-1) / out^(p-1)
// Shapes handled in raw pointer domain to match ReduceOps norm(p, dim).
// ============================================================================
struct NormDimBackward : public Node {
    Tensor self_;      // saved input
    Tensor result_;    // saved norm output
    double p_;
    int64_t dim_;
    bool keepdim_;
    std::vector<int64_t> input_sizes_;

    NormDimBackward(const Tensor& self, const Tensor& result,
                    double p, int64_t dim, bool keepdim)
        : self_(self), result_(result), p_(p), dim_(dim), keepdim_(keepdim),
          input_sizes_(self.sizes().vec()) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) {
            return {Tensor()};
        }

        int64_t ndim = static_cast<int64_t>(input_sizes_.size());
        int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

        Tensor self_c = self_.contiguous();
        Tensor grad_c = grad.contiguous();
        Tensor result_c = result_.contiguous();
        Tensor grad_in = at::empty(input_sizes_,
            at::TensorOptions().dtype(self_.dtype()).device(self_.device()));

        PT_DISPATCH_FLOATING_TYPES(self_.dtype(), "norm_dim_backward", [&] {
            const scalar_t* in = self_c.data_ptr<scalar_t>();
            const scalar_t* g  = grad_c.data_ptr<scalar_t>();
            const scalar_t* r  = result_c.data_ptr<scalar_t>();
            scalar_t* out = grad_in.mutable_data_ptr<scalar_t>();

            int64_t dim_size = input_sizes_[actual_dim];
            int64_t outer = 1, inner = 1;
            for (int64_t i = 0; i < actual_dim; ++i) outer *= input_sizes_[i];
            for (int64_t i = actual_dim + 1; i < ndim; ++i) inner *= input_sizes_[i];

            // grad/result share "reduced" layout: outer * inner elements
            // regardless of keepdim (keepdim only affects shape metadata).

            if (p_ == 2.0) {
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t in_i = 0; in_i < inner; ++in_i) {
                        double rv = static_cast<double>(r[o * inner + in_i]);
                        double gv = static_cast<double>(g[o * inner + in_i]);
                        double inv = rv == 0 ? 0.0 : 1.0 / rv;
                        for (int64_t d = 0; d < dim_size; ++d) {
                            int64_t idx = (o * dim_size + d) * inner + in_i;
                            out[idx] = static_cast<scalar_t>(gv * static_cast<double>(in[idx]) * inv);
                        }
                    }
                }
            } else if (p_ == 1.0) {
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t in_i = 0; in_i < inner; ++in_i) {
                        double gv = static_cast<double>(g[o * inner + in_i]);
                        for (int64_t d = 0; d < dim_size; ++d) {
                            int64_t idx = (o * dim_size + d) * inner + in_i;
                            double v = static_cast<double>(in[idx]);
                            double s = (v > 0) - (v < 0);
                            out[idx] = static_cast<scalar_t>(gv * s);
                        }
                    }
                }
            } else if (std::isinf(p_)) {
                // grad only flows to argmax |x| along the reduced dim
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t in_i = 0; in_i < inner; ++in_i) {
                        double max_abs = -1.0;
                        int64_t max_d = 0;
                        for (int64_t d = 0; d < dim_size; ++d) {
                            int64_t idx = (o * dim_size + d) * inner + in_i;
                            double v = std::abs(static_cast<double>(in[idx]));
                            if (v > max_abs) { max_abs = v; max_d = d; }
                        }
                        double gv = static_cast<double>(g[o * inner + in_i]);
                        for (int64_t d = 0; d < dim_size; ++d) {
                            int64_t idx = (o * dim_size + d) * inner + in_i;
                            if (d == max_d) {
                                double v = static_cast<double>(in[idx]);
                                double s = (v > 0) - (v < 0);
                                out[idx] = static_cast<scalar_t>(gv * s);
                            } else {
                                out[idx] = 0;
                            }
                        }
                    }
                }
            } else {
                // grad = g * sign(x) * |x|^(p-1) / out^(p-1)
                for (int64_t o = 0; o < outer; ++o) {
                    for (int64_t in_i = 0; in_i < inner; ++in_i) {
                        double rv = static_cast<double>(r[o * inner + in_i]);
                        double gv = static_cast<double>(g[o * inner + in_i]);
                        double denom = std::pow(rv, p_ - 1.0);
                        double inv = denom == 0 ? 0.0 : 1.0 / denom;
                        for (int64_t d = 0; d < dim_size; ++d) {
                            int64_t idx = (o * dim_size + d) * inner + in_i;
                            double v = static_cast<double>(in[idx]);
                            double s = (v > 0) - (v < 0);
                            out[idx] = static_cast<scalar_t>(
                                gv * s * std::pow(std::abs(v), p_ - 1.0) * inv);
                        }
                    }
                }
            }
        });

        return {grad_in};
    }

    std::string name() const override { return "NormDimBackward"; }
};

// ============================================================================
// Cumsum Backward: reverse cumsum
// backward of cumsum(x, dim) = flip(cumsum(flip(grad, dim), dim), dim)
// ============================================================================
struct CumsumBackward : public Node {
    int64_t dim_;
    std::vector<int64_t> input_sizes_;

    CumsumBackward(int64_t dim, c10::IntArrayRef input_sizes)
        : dim_(dim), input_sizes_(input_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // Reverse cumsum: for each position i, sum of grad[i..end]
        // = cumsum of reversed grad, then reverse back
        // Implement directly without flip (flip not yet available)
        Tensor input_grad = at::empty(input_sizes_, at::TensorOptions().dtype(grad.dtype()).device(grad.device()));
        Tensor g = grad.contiguous();

        PT_DISPATCH_FLOATING_TYPES(grad.dtype(), "cumsum_backward", [&] {
            const scalar_t* g_data = g.data_ptr<scalar_t>();
            scalar_t* out = input_grad.mutable_data_ptr<scalar_t>();

            int64_t ndim = grad.dim();
            int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

            int64_t outer_size = 1;
            for (int64_t i = 0; i < actual_dim; ++i) outer_size *= grad.size(i);
            int64_t dim_size = grad.size(actual_dim);
            int64_t inner_size = 1;
            for (int64_t i = actual_dim + 1; i < ndim; ++i) inner_size *= grad.size(i);

            for (int64_t outer = 0; outer < outer_size; ++outer) {
                for (int64_t inner = 0; inner < inner_size; ++inner) {
                    // Reverse cumulative sum
                    scalar_t running = 0;
                    for (int64_t r = dim_size - 1; r >= 0; --r) {
                        int64_t idx = (outer * dim_size + r) * inner_size + inner;
                        running += g_data[idx];
                        out[idx] = running;
                    }
                }
            }
        });

        return {input_grad};
    }
    std::string name() const override { return "CumsumBackward"; }
};

// ============================================================================
// Cumprod Backward
// d/dx[cumprod(x, dim)] involves cumprod(x) and cumsum of ratios
// ============================================================================
struct CumprodBackward : public Node {
    int64_t dim_;
    Tensor self_;     // saved input
    Tensor result_;   // saved cumprod output

    CumprodBackward(int64_t dim, const Tensor& self, const Tensor& result)
        : dim_(dim), self_(self), result_(result) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) {
            return {Tensor()};
        }

        // cumprod backward:
        // grad_input[i] = sum_{j>=i} grad_output[j] * cumprod_output[j] / input[i]
        // = (1/input[i]) * reverse_cumsum(grad * cumprod_output)[i]
        // But need to handle zeros carefully. For simplicity:
        // grad_input = reverse_cumsum(grad * result) / self
        // where division by zero gives 0

        Tensor grad_times_output = grad.mul(result_);

        // Reverse cumsum
        Tensor rev_cumsum = at::empty_like(grad_times_output);
        Tensor gto = grad_times_output.contiguous();

        PT_DISPATCH_FLOATING_TYPES(grad.dtype(), "cumprod_backward", [&] {
            const scalar_t* g_data = gto.data_ptr<scalar_t>();
            scalar_t* out = rev_cumsum.mutable_data_ptr<scalar_t>();

            int64_t ndim = grad.dim();
            int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

            int64_t outer_size = 1;
            for (int64_t i = 0; i < actual_dim; ++i) outer_size *= grad.size(i);
            int64_t dim_size = grad.size(actual_dim);
            int64_t inner_size = 1;
            for (int64_t i = actual_dim + 1; i < ndim; ++i) inner_size *= grad.size(i);

            for (int64_t outer = 0; outer < outer_size; ++outer) {
                for (int64_t inner = 0; inner < inner_size; ++inner) {
                    scalar_t running = 0;
                    for (int64_t r = dim_size - 1; r >= 0; --r) {
                        int64_t idx = (outer * dim_size + r) * inner_size + inner;
                        running += g_data[idx];
                        out[idx] = running;
                    }
                }
            }
        });

        // Divide by self (with safe division for zeros)
        Tensor self_safe = self_.clone();
        PT_DISPATCH_FLOATING_TYPES(self_safe.dtype(), "cumprod_bwd_safe", [&] {
            scalar_t* data = self_safe.mutable_data_ptr<scalar_t>();
            int64_t n = self_safe.numel();
            for (int64_t i = 0; i < n; ++i) {
                if (data[i] == 0) data[i] = 1;  // Avoid division by zero
            }
        });

        Tensor result = rev_cumsum.div(self_safe);
        return {result};
    }
    std::string name() const override { return "CumprodBackward"; }
};

// ============================================================================
// Sort Backward: scatter gradient back using indices
// ============================================================================
struct SortBackward : public Node {
    Tensor indices_;
    int64_t dim_;
    std::vector<int64_t> input_sizes_;

    SortBackward(const Tensor& indices, int64_t dim, c10::IntArrayRef input_sizes)
        : indices_(indices), dim_(dim), input_sizes_(input_sizes.vec()) {}

    void release_saved_tensors() override { indices_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) {
            return {Tensor()};
        }

        // Scatter gradient back to original positions
        int64_t ndim = grad.dim();
        int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

        Tensor result = at::zeros(input_sizes_, at::TensorOptions().dtype(grad.dtype()).device(grad.device()));
        Tensor g = grad.contiguous();
        Tensor idx = indices_.contiguous();

        PT_DISPATCH_FLOATING_TYPES(grad.dtype(), "sort_backward", [&] {
            const scalar_t* g_data = g.data_ptr<scalar_t>();
            const int64_t* idx_data = idx.data_ptr<int64_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();

            int64_t outer_size = 1;
            for (int64_t i = 0; i < actual_dim; ++i) outer_size *= grad.size(i);
            int64_t dim_size = grad.size(actual_dim);
            int64_t inner_size = 1;
            for (int64_t i = actual_dim + 1; i < ndim; ++i) inner_size *= grad.size(i);
            int64_t orig_dim_size = input_sizes_[actual_dim];

            for (int64_t outer = 0; outer < outer_size; ++outer) {
                for (int64_t inner = 0; inner < inner_size; ++inner) {
                    for (int64_t r = 0; r < dim_size; ++r) {
                        int64_t grad_idx = (outer * dim_size + r) * inner_size + inner;
                        int64_t orig_pos = idx_data[grad_idx];
                        int64_t out_idx = (outer * orig_dim_size + orig_pos) * inner_size + inner;
                        out[out_idx] += g_data[grad_idx];
                    }
                }
            }
        });

        return {result};
    }
    std::string name() const override { return "SortBackward"; }
};

// ============================================================================
// Topk Backward: scatter gradient back using indices
// ============================================================================
struct TopkBackward : public Node {
    Tensor indices_;
    int64_t dim_;
    std::vector<int64_t> input_sizes_;

    TopkBackward(const Tensor& indices, int64_t dim, c10::IntArrayRef input_sizes)
        : indices_(indices), dim_(dim), input_sizes_(input_sizes.vec()) {}

    void release_saved_tensors() override { indices_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) {
            return {Tensor()};
        }

        // Same as sort backward: scatter gradient back
        int64_t ndim = grad.dim();
        int64_t actual_dim = dim_ < 0 ? dim_ + ndim : dim_;

        Tensor result = at::zeros(input_sizes_, at::TensorOptions().dtype(grad.dtype()).device(grad.device()));
        Tensor g = grad.contiguous();
        Tensor idx = indices_.contiguous();

        PT_DISPATCH_FLOATING_TYPES(grad.dtype(), "topk_backward", [&] {
            const scalar_t* g_data = g.data_ptr<scalar_t>();
            const int64_t* idx_data = idx.data_ptr<int64_t>();
            scalar_t* out = result.mutable_data_ptr<scalar_t>();

            int64_t outer_size = 1;
            for (int64_t i = 0; i < actual_dim; ++i) outer_size *= grad.size(i);
            int64_t k = grad.size(actual_dim);
            int64_t inner_size = 1;
            for (int64_t i = actual_dim + 1; i < ndim; ++i) inner_size *= grad.size(i);
            int64_t orig_dim_size = input_sizes_[actual_dim];

            for (int64_t outer = 0; outer < outer_size; ++outer) {
                for (int64_t inner = 0; inner < inner_size; ++inner) {
                    for (int64_t r = 0; r < k; ++r) {
                        int64_t grad_idx = (outer * k + r) * inner_size + inner;
                        int64_t orig_pos = idx_data[grad_idx];
                        int64_t out_idx = (outer * orig_dim_size + orig_pos) * inner_size + inner;
                        out[out_idx] += g_data[grad_idx];
                    }
                }
            }
        });

        return {result};
    }
    std::string name() const override { return "TopkBackward"; }
};

// ============================================================================
// LogSumExp Backward: d lse(x)/dx = softmax(x) along reduced dim.
// grad_input = exp(x - lse_result) * grad_output, broadcast along reduced dim.
// ============================================================================

struct LogSumExpBackward : public Node {
    Tensor self_;
    Tensor result_;
    int64_t dim_;
    bool keepdim_;

    LogSumExpBackward(const Tensor& self, const Tensor& result,
                       int64_t dim, bool keepdim)
        : self_(self), result_(result), dim_(dim), keepdim_(keepdim) {
        if (dim_ < 0) dim_ += self_.dim();
    }

    void release_saved_tensors() override {
        self_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        // Make the reduced dim available for broadcasting.
        Tensor lse = result_;
        Tensor g = grad;
        if (!keepdim_) {
            lse = lse.unsqueeze(dim_);
            g = g.unsqueeze(dim_);
        }

        // softmax(x) = exp(x - lse).
        Tensor expanded_lse = lse.expand(self_.sizes());
        Tensor sm = at::native::exp(at::native::sub(self_, expanded_lse));
        Tensor gi = at::native::mul(sm, g.expand(self_.sizes()));
        return {gi};
    }

    std::string name() const override { return "LogSumExpBackward"; }
};

} // namespace autograd
} // namespace torch
