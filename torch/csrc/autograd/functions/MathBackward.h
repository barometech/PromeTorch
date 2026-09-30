#pragma once

#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "aten/src/ATen/ATen.h"
#include "torch/csrc/autograd/functions/grad_ops.h"
#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDAOps.h"
#include "aten/src/ATen/cuda/CUDADispatch.h"
#endif
#include <cmath>

namespace torch {
namespace autograd {

using at::Tensor;
using at::Scalar;

// ============================================================================
// Unary Operation Backward Functions
// ============================================================================

// Neg: d/dx[-x] = -1
struct NegBackward : public Node {
    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        return {grad.defined() ? dbl::neg(grad) : Tensor()};
    }
    std::string name() const override { return "NegBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Abs: d/dx[|x|] = sign(x)
struct AbsBackward : public Node {
    Tensor self_;  // Save input for backward

    explicit AbsBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::mul(grad, self_.sign());  // sign(x): zero derivative a.e.
        return {result};
    }
    std::string name() const override { return "AbsBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Sqrt: d/dx[sqrt(x)] = 1 / (2 * sqrt(x))
struct SqrtBackward : public Node {
    Tensor result_;  // Save sqrt(x) for backward

    explicit SqrtBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // grad / (2 * sqrt(x)) = grad / (2 * result)
        auto result = dbl::div(grad, dbl::mul(result_, Scalar(2.0)));
        return {result};
    }
    std::string name() const override { return "SqrtBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Rsqrt: d/dx[1/sqrt(x)] = -1 / (2 * x^(3/2)) = -0.5 * rsqrt(x)^3
struct RsqrtBackward : public Node {
    Tensor result_;  // Save rsqrt(x) for backward

    explicit RsqrtBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // -0.5 * grad * result^3
        auto result_cubed = dbl::mul(dbl::mul(result_, result_), result_);
        auto result = dbl::mul(dbl::mul(grad, result_cubed), Scalar(-0.5));
        return {result};
    }
    std::string name() const override { return "RsqrtBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Square: d/dx[x^2] = 2x
struct SquareBackward : public Node {
    Tensor self_;

    explicit SquareBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::mul(dbl::mul(grad, self_), Scalar(2.0));
        return {result};
    }
    std::string name() const override { return "SquareBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Exp: d/dx[exp(x)] = exp(x)
struct ExpBackward : public Node {
    Tensor result_;  // Save exp(x) for backward

    explicit ExpBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::mul(grad, result_);
        return {result};
    }
    std::string name() const override { return "ExpBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Log: d/dx[log(x)] = 1/x
struct LogBackward : public Node {
    Tensor self_;

    explicit LogBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::div(grad, self_);
        return {result};
    }
    std::string name() const override { return "LogBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Log2: d/dx[log2(x)] = 1/(x * ln(2))
struct Log2Backward : public Node {
    Tensor self_;
    static constexpr double LN2 = 0.6931471805599453;

    explicit Log2Backward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::div(grad, dbl::mul(self_, Scalar(LN2)));
        return {result};
    }
    std::string name() const override { return "Log2Backward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Log10: d/dx[log10(x)] = 1/(x * ln(10))
struct Log10Backward : public Node {
    Tensor self_;
    static constexpr double LN10 = 2.302585092994046;

    explicit Log10Backward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::div(grad, dbl::mul(self_, Scalar(LN10)));
        return {result};
    }
    std::string name() const override { return "Log10Backward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Sin: d/dx[sin(x)] = cos(x)
struct SinBackward : public Node {
    Tensor self_;

    explicit SinBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::mul(grad, dbl::cos(self_));
        return {result};
    }
    std::string name() const override { return "SinBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Cos: d/dx[cos(x)] = -sin(x)
struct CosBackward : public Node {
    Tensor self_;

    explicit CosBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        auto result = dbl::mul(grad, dbl::neg(dbl::sin(self_)));
        return {result};
    }
    std::string name() const override { return "CosBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Tan: d/dx[tan(x)] = sec^2(x) = 1 + tan^2(x)
struct TanBackward : public Node {
    Tensor result_;  // tan(x)

    explicit TanBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // 1 + tan^2(x)
        auto sec_squared = dbl::add(dbl::square(result_), Scalar(1.0));
        auto result = dbl::mul(grad, sec_squared);
        return {result};
    }
    std::string name() const override { return "TanBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Tanh: d/dx[tanh(x)] = 1 - tanh^2(x)
struct TanhBackward : public Node {
    Tensor result_;  // tanh(x)

    explicit TanhBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // 1 - tanh^2(x) = -(tanh^2(x)) + 1
        // Use tensor ops that auto-dispatch to CUDA
        auto one_minus_tanh_sq = dbl::add(dbl::neg(dbl::square(result_)), Scalar(1.0));
        auto result = dbl::mul(grad, one_minus_tanh_sq);
        return {result};
    }
    std::string name() const override { return "TanhBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Sigmoid: d/dx[sigmoid(x)] = sigmoid(x) * (1 - sigmoid(x))
struct SigmoidBackward : public Node {
    Tensor result_;  // sigmoid(x)

    explicit SigmoidBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // sigmoid(x) * (1 - sigmoid(x))
        // Use tensor ops: (1 - result_) = -result_ + 1
        auto one_minus = dbl::add(dbl::neg(result_), Scalar(1.0));
        auto result = dbl::mul(dbl::mul(grad, result_), one_minus);
        return {result};
    }
    std::string name() const override { return "SigmoidBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ReLU: d/dx[relu(x)] = x > 0 ? 1 : 0
struct ReluBackward : public Node {
    Tensor self_;

    explicit ReluBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        if (dbl::on() && !self_.is_cuda() && self_.dtype() == c10::ScalarType::Float) {
            // create_graph: grad * mask keeps the derivative w.r.t. grad;
            // d/dx of the step function is zero a.e.
            Tensor self_c = self_.contiguous();
            Tensor mask = at::empty(self_c.sizes(), self_c.dtype());
            const float* s = self_c.data_ptr<float>();
            float* m = mask.mutable_data_ptr<float>();
            for (int64_t i = 0; i < mask.numel(); ++i) m[i] = s[i] > 0.0f ? 1.0f : 0.0f;
            return {dbl::mul(grad, mask)};
        }
        // grad * (self > 0)
        // Work on CPU for safety, then move back if needed
        bool was_cuda = false;
#ifdef PT_USE_CUDA
        was_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (was_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        // grad * (self > 0)
        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();

        for (int64_t i = 0; i < result.numel(); ++i) {
            result_data[i] = (self_data[i] > 0.0f) ? grad_data[i] : 0.0f;
        }

#ifdef PT_USE_CUDA
        if (was_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "ReluBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Reciprocal: d/dx[1/x] = -1/x^2
struct ReciprocalBackward : public Node {
    Tensor result_;  // 1/x

    explicit ReciprocalBackward(const Tensor& result) : result_(result) {}

    void release_saved_tensors() override { result_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // -grad * result^2
        auto result = dbl::neg(dbl::mul(grad, dbl::square(result_)));
        return {result};
    }
    std::string name() const override { return "ReciprocalBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Activation Function Backward Classes
// ============================================================================

// LeakyReLU: d/dx[leaky_relu(x)] = x > 0 ? 1 : negative_slope
struct LeakyReluBackward : public Node {
    Tensor self_;
    double negative_slope_;

    LeakyReluBackward(const Tensor& self, double negative_slope)
        : self_(self), negative_slope_(negative_slope) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();
        float slope = static_cast<float>(negative_slope_);

        for (int64_t i = 0; i < result.numel(); ++i) {
            result_data[i] = grad_data[i] * (self_data[i] > 0.0f ? 1.0f : slope);
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "LeakyReluBackward"; }
};

// ELU: d/dx[elu(x)] = x > 0 ? 1 : alpha * exp(x)
struct ELUBackward : public Node {
    Tensor self_;
    double alpha_;

    ELUBackward(const Tensor& self, double alpha)
        : self_(self), alpha_(alpha) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();
        float a = static_cast<float>(alpha_);

        for (int64_t i = 0; i < result.numel(); ++i) {
            if (self_data[i] > 0.0f) {
                result_data[i] = grad_data[i];
            } else {
                result_data[i] = grad_data[i] * a * std::exp(self_data[i]);
            }
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "ELUBackward"; }
};

// SELU: d/dx[selu(x)] = scale * (x > 0 ? 1 : alpha * exp(x))
struct SELUBackward : public Node {
    Tensor self_;
    static constexpr float SELU_ALPHA = 1.6732632423543772848170429916717f;
    static constexpr float SELU_SCALE = 1.0507009873554804934193349852946f;

    explicit SELUBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();

        for (int64_t i = 0; i < result.numel(); ++i) {
            if (self_data[i] > 0.0f) {
                result_data[i] = grad_data[i] * SELU_SCALE;
            } else {
                result_data[i] = grad_data[i] * SELU_SCALE * SELU_ALPHA * std::exp(self_data[i]);
            }
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "SELUBackward"; }
};

// Mish: d/dx[mish(x)] = tanh(softplus(x)) + x * sigmoid(x) * (1 - tanh^2(softplus(x)))
// where softplus(x) = ln(1 + exp(x))
struct MishBackward : public Node {
    Tensor self_;

    explicit MishBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();

        for (int64_t i = 0; i < result.numel(); ++i) {
            float x = self_data[i];
            float sp = std::log(1.0f + std::exp(x));  // softplus(x)
            float tanh_sp = std::tanh(sp);
            float sig = 1.0f / (1.0f + std::exp(-x));  // sigmoid(x)
            // d/dx = tanh(sp) + x * sig * (1 - tanh^2(sp))
            float dmish = tanh_sp + x * sig * (1.0f - tanh_sp * tanh_sp);
            result_data[i] = grad_data[i] * dmish;
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "MishBackward"; }
};

// Hardtanh: d/dx[hardtanh(x)] = (min_val < x < max_val) ? 1 : 0
struct HardtanhBackward : public Node {
    Tensor self_;
    double min_val_;
    double max_val_;

    HardtanhBackward(const Tensor& self, double min_val, double max_val)
        : self_(self), min_val_(min_val), max_val_(max_val) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();
        float min_v = static_cast<float>(min_val_);
        float max_v = static_cast<float>(max_val_);

        for (int64_t i = 0; i < result.numel(); ++i) {
            result_data[i] = (self_data[i] >= min_v && self_data[i] <= max_v)
                ? grad_data[i] : 0.0f;
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "HardtanhBackward"; }
};

// Hardsigmoid: d/dx[hardsigmoid(x)] = (-3 < x < 3) ? 1/6 : 0
struct HardsigmoidBackward : public Node {
    Tensor self_;

    explicit HardsigmoidBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();

        for (int64_t i = 0; i < result.numel(); ++i) {
            float x = self_data[i];
            result_data[i] = (x > -3.0f && x < 3.0f) ? grad_data[i] / 6.0f : 0.0f;
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "HardsigmoidBackward"; }
};

// Hardswish: d/dx[hardswish(x)] = 0 if x <= -3, 1 if x >= 3, (2x+3)/6 otherwise
struct HardswishBackward : public Node {
    Tensor self_;

    explicit HardswishBackward(const Tensor& self) : self_(self) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = false;
#ifdef PT_USE_CUDA
        is_cuda = self_.is_cuda();
#endif

        Tensor self_cpu = self_;
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            self_cpu = at::to_cpu(self_);
            grad_cpu = at::to_cpu(grad);
        }
#endif

        Tensor result = at::empty(grad_cpu.sizes(), grad_cpu.dtype());
        const float* self_data = self_cpu.data_ptr<float>();
        const float* grad_data = grad_cpu.data_ptr<float>();
        float* result_data = result.mutable_data_ptr<float>();

        for (int64_t i = 0; i < result.numel(); ++i) {
            float x = self_data[i];
            if (x <= -3.0f) {
                result_data[i] = 0.0f;
            } else if (x >= 3.0f) {
                result_data[i] = grad_data[i];
            } else {
                result_data[i] = grad_data[i] * (2.0f * x + 3.0f) / 6.0f;
            }
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            result = at::to_cuda(result);
        }
#endif

        return {result};
    }
    std::string name() const override { return "HardswishBackward"; }
};

// ============================================================================
// GELU Backward
// ============================================================================
// GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
// d/dx GELU(x) = 0.5 * (1 + erf(x/sqrt(2))) + x * exp(-x^2/2) / sqrt(2*pi)

struct GeluBackward : public Node {
    Tensor self_;
    bool approximate_;  // true = tanh approximation, false = exact erf

    GeluBackward(const Tensor& self, bool approximate)
        : self_(self), approximate_(approximate) {}

    void release_saved_tensors() override {
        self_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        Tensor self_contig = self_.is_contiguous() ? self_ : self_.contiguous();
        Tensor grad_contig = grad.is_contiguous() ? grad : grad.contiguous();
        Tensor grad_input = at::empty(self_contig.sizes());

        const float* g = grad_contig.data_ptr<float>();
        const float* x = self_contig.data_ptr<float>();
        float* out = grad_input.mutable_data_ptr<float>();
        int64_t n = self_contig.numel();

        if (approximate_) {
            // Tanh approximation: GELU(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
            // d/dx = 0.5*(1+t) + 0.5*x*(1-t^2) * sqrt(2/pi) * (1 + 3*0.044715*x^2)
            // where t = tanh(sqrt(2/pi)*(x + 0.044715*x^3))
            constexpr float sqrt_2_over_pi = 0.7978845608028654f;
            for (int64_t i = 0; i < n; ++i) {
                float xi = x[i];
                float inner = sqrt_2_over_pi * (xi + 0.044715f * xi * xi * xi);
                float t = std::tanh(inner);
                float dtanh = 1.0f - t * t;
                float dinner = sqrt_2_over_pi * (1.0f + 3.0f * 0.044715f * xi * xi);
                out[i] = g[i] * (0.5f * (1.0f + t) + 0.5f * xi * dtanh * dinner);
            }
        } else {
            // Exact: d/dx = 0.5*(1 + erf(x/sqrt(2))) + x * exp(-x^2/2) / sqrt(2*pi)
            constexpr float sqrt_half = 0.7071067811865476f;
            constexpr float inv_sqrt_2pi = 0.3989422804014327f;
            for (int64_t i = 0; i < n; ++i) {
                float xi = x[i];
                float cdf = 0.5f * (1.0f + std::erf(xi * sqrt_half));
                float pdf = inv_sqrt_2pi * std::exp(-0.5f * xi * xi);
                out[i] = g[i] * (cdf + xi * pdf);
            }
        }

        return {grad_input};
    }
    std::string name() const override { return "GeluBackward"; }
};

// ============================================================================
// Softplus Backward
// ============================================================================
// Softplus(x) = (1/beta) * ln(1 + exp(beta*x))
// d/dx = sigmoid(beta * x) = 1 / (1 + exp(-beta*x))

struct SoftplusBackward : public Node {
    Tensor self_;
    double beta_;
    double threshold_;

    SoftplusBackward(const Tensor& self, double beta, double threshold)
        : self_(self), beta_(beta), threshold_(threshold) {}

    void release_saved_tensors() override {
        self_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        Tensor self_contig = self_.is_contiguous() ? self_ : self_.contiguous();
        Tensor grad_contig = grad.is_contiguous() ? grad : grad.contiguous();
        Tensor grad_input = at::empty(self_contig.sizes());

        const float* g = grad_contig.data_ptr<float>();
        const float* x = self_contig.data_ptr<float>();
        float* out = grad_input.mutable_data_ptr<float>();
        int64_t n = self_contig.numel();
        float beta = static_cast<float>(beta_);
        float threshold = static_cast<float>(threshold_);

        for (int64_t i = 0; i < n; ++i) {
            if (x[i] * beta > threshold) {
                out[i] = g[i];  // Linear region: gradient = 1
            } else {
                float sig = 1.0f / (1.0f + std::exp(-beta * x[i]));
                out[i] = g[i] * sig;
            }
        }

        return {grad_input};
    }
    std::string name() const override { return "SoftplusBackward"; }
};

// ============================================================================
// Binary Operation Backward Functions
// ============================================================================

// Add: d/da[a + alpha*b] = 1, d/db[a + alpha*b] = alpha
struct AddBackward : public Node {
    Scalar alpha_;
    std::vector<int64_t> self_sizes_;
    std::vector<int64_t> other_sizes_;

    AddBackward(Scalar alpha, c10::IntArrayRef self_sizes, c10::IntArrayRef other_sizes)
        : alpha_(alpha), self_sizes_(self_sizes.vec()), other_sizes_(other_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor(), Tensor()};

        Tensor grad_self = grad;
        Tensor grad_other = dbl::mul(grad, alpha_);

        // Handle broadcasting: sum over broadcasted dimensions
        if (dbl::on()) {
            return {dbl::reduce_to(grad_self, self_sizes_), dbl::reduce_to(grad_other, other_sizes_)};
        }
        grad_self = maybe_reduce(grad_self, self_sizes_);
        grad_other = maybe_reduce(grad_other, other_sizes_);

        return {grad_self, grad_other};
    }

    std::string name() const override { return "AddBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    // Reduce gradient if input was broadcast
    Tensor maybe_reduce(const Tensor& grad, const std::vector<int64_t>& original_shape) {
        if (grad.sizes().vec() == original_shape) {
            return grad;
        }

        // Sum over dimensions that were broadcast
        Tensor result = grad;
        int64_t grad_dim = grad.dim();
        int64_t orig_dim = static_cast<int64_t>(original_shape.size());

        // Handle leading dimensions that were added
        while (result.dim() > orig_dim) {
            result = result.sum(0);
        }

        // Handle dimensions that were expanded
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (original_shape[i] == 1 && result.size(i) != 1) {
                result = result.sum(i, true);
            }
        }

        return result;
    }
};

// Sub: d/da[a - alpha*b] = 1, d/db[a - alpha*b] = -alpha
struct SubBackward : public Node {
    Scalar alpha_;
    std::vector<int64_t> self_sizes_;
    std::vector<int64_t> other_sizes_;

    SubBackward(Scalar alpha, c10::IntArrayRef self_sizes, c10::IntArrayRef other_sizes)
        : alpha_(alpha), self_sizes_(self_sizes.vec()), other_sizes_(other_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor(), Tensor()};

        Tensor grad_self = grad;
        Tensor grad_other = dbl::mul(grad, Scalar(-alpha_.toDouble()));

        if (dbl::on()) {
            return {dbl::reduce_to(grad_self, self_sizes_), dbl::reduce_to(grad_other, other_sizes_)};
        }
        grad_self = maybe_reduce(grad_self, self_sizes_);
        grad_other = maybe_reduce(grad_other, other_sizes_);

        return {grad_self, grad_other};
    }

    std::string name() const override { return "SubBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    Tensor maybe_reduce(const Tensor& grad, const std::vector<int64_t>& original_shape) {
        if (grad.sizes().vec() == original_shape) {
            return grad;
        }
        Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(original_shape.size());
        while (result.dim() > orig_dim) {
            result = result.sum(0);
        }
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (original_shape[i] == 1 && result.size(i) != 1) {
                result = result.sum(i, true);
            }
        }
        return result;
    }
};

// Mul: d/da[a * b] = b, d/db[a * b] = a
struct MulBackward : public Node {
    Tensor self_;
    Tensor other_;

    MulBackward(const Tensor& self, const Tensor& other)
        : self_(self), other_(other) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        other_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor(), Tensor()};

        if (dbl::on()) {
            return {dbl::reduce_to(dbl::mul(grad, other_), self_.sizes().vec()),
                    dbl::reduce_to(dbl::mul(grad, self_), other_.sizes().vec())};
        }
        Tensor grad_self = grad.mul(other_);
        Tensor grad_other = grad.mul(self_);

        // Handle broadcasting
        grad_self = maybe_reduce(grad_self, self_.sizes().vec());
        grad_other = maybe_reduce(grad_other, other_.sizes().vec());


        return {grad_self, grad_other};
    }

    std::string name() const override { return "MulBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    Tensor maybe_reduce(const Tensor& grad, const std::vector<int64_t>& original_shape) {
        if (grad.sizes().vec() == original_shape) {
            return grad;
        }
        Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(original_shape.size());
        while (result.dim() > orig_dim) {
            result = result.sum(0);
        }
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (original_shape[i] == 1 && result.size(i) != 1) {
                result = result.sum(i, true);
            }
        }
        return result;
    }
};

// Div: d/da[a / b] = 1/b, d/db[a / b] = -a / b^2
struct DivBackward : public Node {
    Tensor self_;
    Tensor other_;

    DivBackward(const Tensor& self, const Tensor& other)
        : self_(self), other_(other) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        other_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor(), Tensor()};

        if (dbl::on()) {
            Tensor gs = dbl::div(grad, other_);
            Tensor go = dbl::neg(dbl::div(dbl::mul(grad, self_), dbl::square(other_)));
            return {dbl::reduce_to(gs, self_.sizes().vec()), dbl::reduce_to(go, other_.sizes().vec())};
        }
        Tensor grad_self = grad.div(other_);
        Tensor grad_other = grad.mul(self_).div(other_.square()).neg();

        grad_self = maybe_reduce(grad_self, self_.sizes().vec());
        grad_other = maybe_reduce(grad_other, other_.sizes().vec());


        return {grad_self, grad_other};
    }

    std::string name() const override { return "DivBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    Tensor maybe_reduce(const Tensor& grad, const std::vector<int64_t>& original_shape) {
        if (grad.sizes().vec() == original_shape) {
            return grad;
        }
        Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(original_shape.size());
        while (result.dim() > orig_dim) {
            result = result.sum(0);
        }
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (original_shape[i] == 1 && result.size(i) != 1) {
                result = result.sum(i, true);
            }
        }
        return result;
    }
};

// Pow (tensor ^ tensor): d/da[a^b] = b * a^(b-1), d/db[a^b] = a^b * log(a)
struct PowBackward : public Node {
    Tensor self_;
    Tensor exponent_;
    Tensor result_;

    PowBackward(const Tensor& self, const Tensor& exponent, const Tensor& result)
        : self_(self), exponent_(exponent), result_(result) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        exponent_ = Tensor();
        result_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor(), Tensor()};

        if (dbl::on()) {
            Tensor gs = dbl::div(dbl::mul(dbl::mul(grad, exponent_), result_), self_);
            Tensor ge = dbl::mul(dbl::mul(grad, result_), dbl::log(self_));
            return {dbl::reduce_to(gs, self_.sizes().vec()), dbl::reduce_to(ge, exponent_.sizes().vec())};
        }
        // d/da = b * a^(b-1) = b * result / a
        Tensor grad_self = grad.mul(exponent_).mul(result_).div(self_);

        // d/db = a^b * log(a) = result * log(a)
        Tensor grad_exponent = grad.mul(result_).mul(self_.log());

        grad_self = maybe_reduce(grad_self, self_.sizes().vec());
        grad_exponent = maybe_reduce(grad_exponent, exponent_.sizes().vec());


        return {grad_self, grad_exponent};
    }

    std::string name() const override { return "PowBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    Tensor maybe_reduce(const Tensor& grad, const std::vector<int64_t>& original_shape) {
        if (grad.sizes().vec() == original_shape) {
            return grad;
        }
        Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(original_shape.size());
        while (result.dim() > orig_dim) {
            result = result.sum(0);
        }
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (original_shape[i] == 1 && result.size(i) != 1) {
                result = result.sum(i, true);
            }
        }
        return result;
    }
};

// Pow (tensor ^ scalar): d/da[a^n] = n * a^(n-1)
struct PowScalarBackward : public Node {
    Tensor self_;
    Scalar exponent_;

    PowScalarBackward(const Tensor& self, Scalar exponent)
        : self_(self), exponent_(exponent) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        double exp_val = exponent_.toDouble();
        // n * a^(n-1)
        Tensor grad_self = dbl::mul(dbl::mul(grad, Scalar(exp_val)),
                                    dbl::pow(self_, Scalar(exp_val - 1.0)));


        return {grad_self};
    }

    std::string name() const override { return "PowScalarBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Scalar Operation Backward Functions
// ============================================================================

// Add scalar: d/da[a + s] = 1
struct AddScalarBackward : public Node {
    variable_list apply(variable_list&& grads) override {
        return {grads[0]};
    }
    std::string name() const override { return "AddScalarBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Mul scalar: d/da[a * s] = s
struct MulScalarBackward : public Node {
    Scalar scalar_;

    explicit MulScalarBackward(Scalar scalar) : scalar_(scalar) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        return {dbl::mul(grad, scalar_)};
    }
    std::string name() const override { return "MulScalarBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// Div scalar: d/da[a / s] = 1/s
struct DivScalarBackward : public Node {
    Scalar scalar_;

    explicit DivScalarBackward(Scalar scalar) : scalar_(scalar) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        return {dbl::div(grad, scalar_)};
    }
    std::string name() const override { return "DivScalarBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Clone/Copy Backward
// ============================================================================

struct CloneBackward : public Node {
    variable_list apply(variable_list&& grads) override {
        return {grads[0]};
    }
    std::string name() const override { return "CloneBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// LogSoftmax Backward
// ============================================================================
// d(log_softmax(x))/dx = I - softmax(x)
// For loss backprop: grad_input = grad_output - softmax * sum(grad_output)

struct LogSoftmaxBackward : public Node {
    Tensor softmax_;  // Cached softmax output
    int64_t dim_;

    LogSoftmaxBackward(const Tensor& softmax, int64_t dim)
        : softmax_(softmax), dim_(dim) {}

    void release_saved_tensors() override {
        softmax_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        // grad_input = grad_output - softmax * sum(grad_output, dim, keepdim=true)
        // But sum reduces, so we need to broadcast back
        auto sizes = softmax_.sizes().vec();

        // Compute sum of grad_output along dim
        Tensor sum_grad = grad.sum(dim_, true);  // keepdim

        // grad_input = grad - softmax * sum_grad
        Tensor grad_input = grad.sub(softmax_.mul(sum_grad));


        return {grad_input};
    }
    std::string name() const override { return "LogSoftmaxBackward"; }
};

// ============================================================================
// Cross-Entropy Backward (for hard labels)
// ============================================================================
// L = -sum(one_hot(target) * log_softmax(x)) / N
// dL/dx = (softmax(x) - one_hot(target)) / N

struct CrossEntropyBackward : public Node {
    Tensor softmax_;      // Cached softmax output (on CPU)
    Tensor targets_;      // Target class indices (on CPU)
    int64_t ignore_index_;
    int64_t num_classes_;
    int64_t num_valid_;   // Number of valid (non-ignored) samples
    bool output_cuda_;    // Whether output should be on CUDA

    CrossEntropyBackward(
        const Tensor& softmax,
        const Tensor& targets,
        int64_t ignore_index,
        int64_t num_classes,
        int64_t num_valid,
        bool output_cuda = false
    ) : softmax_(softmax), targets_(targets),
        ignore_index_(ignore_index), num_classes_(num_classes),
        num_valid_(num_valid), output_cuda_(output_cuda) {}

    void release_saved_tensors() override {
        softmax_ = Tensor();
        targets_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];

        // Use saved flag for output device (softmax_ is always on CPU for computation)
        bool output_cuda = output_cuda_;

#ifdef PT_USE_CUDA
        // Device-side fast path: softmax saved on GPU (CUDA CE forward) —
        // grad = (softmax - onehot) * scale entirely on device.
        if (softmax_.is_cuda()) {
            int64_t total_cu = softmax_.numel() / num_classes_;
            Tensor tgt_cu = targets_.is_cuda() ? targets_ : at::to_cuda(targets_);
            float scale_cu = 1.0f;
            if (grad.defined() && grad.numel() == 1) {
                Tensor g_cpu = grad.is_cuda() ? at::to_cpu(grad) : grad;
                scale_cu = g_cpu.data_ptr<float>()[0];
            }
            scale_cu /= static_cast<float>(num_valid_ > 0 ? num_valid_ : 1);
            Tensor grad_input_cu = at::empty_cuda(softmax_.sizes().vec());
            at::cuda::launch_cross_entropy_backward(
                softmax_.data_ptr<float>(), tgt_cu.data_ptr<float>(),
                grad_input_cu.mutable_data_ptr<float>(),
                scale_cu, total_cu, num_classes_, ignore_index_, nullptr);
            return {grad_input_cu};
        }
#endif

        // Move saved tensors to CPU for computation
        Tensor softmax_cpu = softmax_;
        Tensor targets_cpu = targets_;
#ifdef PT_USE_CUDA
        if (softmax_.is_cuda()) {
            softmax_cpu = at::to_cpu(softmax_);
        }
        if (targets_.is_cuda()) {
            targets_cpu = at::to_cpu(targets_);
        }
#endif

        // Move grad to CPU if needed
        Tensor grad_cpu = grad;
#ifdef PT_USE_CUDA
        if (grad.defined() && grad.is_cuda()) {
            grad_cpu = at::to_cpu(grad);
        }
#endif

        auto sizes = softmax_cpu.sizes().vec();
        int64_t total = softmax_cpu.numel() / num_classes_;

        // grad_input = softmax - one_hot(target)
        Tensor grad_input = softmax_cpu.clone();
        float* grad_data = grad_input.mutable_data_ptr<float>();
        const float* target_data = targets_cpu.data_ptr<float>();

        // Scale by grad_output (usually 1.0 for scalar loss)
        float scale = 1.0f;
        if (grad_cpu.defined() && grad_cpu.numel() == 1) {
            scale = grad_cpu.data_ptr<float>()[0];
        }

        // Subtract 1 from correct class position
        for (int64_t i = 0; i < total; ++i) {
            int64_t target_idx = static_cast<int64_t>(target_data[i]);
            if (target_idx == ignore_index_ || target_idx < 0 || target_idx >= num_classes_) {
                // Zero out gradient for ignored samples
                for (int64_t c = 0; c < num_classes_; ++c) {
                    grad_data[i * num_classes_ + c] = 0.0f;
                }
            } else {
                grad_data[i * num_classes_ + target_idx] -= 1.0f;
            }
        }

        // Scale by 1/N and grad_output
        float final_scale = scale / static_cast<float>(num_valid_ > 0 ? num_valid_ : 1);
        for (int64_t i = 0; i < grad_input.numel(); ++i) {
            grad_data[i] *= final_scale;
        }

        // Move result back to CUDA if saved tensors were on CUDA
#ifdef PT_USE_CUDA
        if (output_cuda) {
            grad_input = at::to_cuda(grad_input);
        }
#endif


        return {grad_input};
    }
    std::string name() const override { return "CrossEntropyBackward"; }
};

// ============================================================================
// PrecomputedGradBackward — returns a pre-computed gradient (no computation)
// ============================================================================
// Used by fused cross-entropy: gradient is computed during forward pass,
// so backward just returns it (scaled by upstream gradient if needed).
// This saves one full pass over the logits tensor during backward.

struct PrecomputedGradBackward : public Node {
    Tensor grad_;

    explicit PrecomputedGradBackward(const Tensor& grad) : grad_(grad) {}

    void release_saved_tensors() override { grad_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& upstream = grads[0];

        Tensor result;
        if (!upstream.defined() || (upstream.numel() == 1 && upstream.data_ptr<float>()[0] == 1.0f)) {
            // Common case: upstream is 1.0 (scalar loss), just return pre-computed grad
            result = std::move(grad_);
        } else if (upstream.numel() == 1) {
            // Scalar upstream: scale the pre-computed gradient
            float scale = upstream.data_ptr<float>()[0];
            int64_t n = grad_.numel();
            result = at::empty(grad_.sizes());
            const float* src = grad_.data_ptr<float>();
            float* dst = result.mutable_data_ptr<float>();
            for (int64_t i = 0; i < n; ++i) {
                dst[i] = src[i] * scale;
            }
        } else {
            // Element-wise upstream (Reduction::None case — not used in fused path)
            result = grad_.mul(upstream);
        }

        return {result};
    }

    std::string name() const override { return "PrecomputedGradBackward"; }
};

// ============================================================================
// SiLU (Swish) Backward
// ============================================================================
// y = x * sigmoid(x)
// dy/dx = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
//       = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
//       = y/x + sigmoid(x) * (1 - sigmoid(x)) * x  [when x != 0]

struct SiLUBackward : public Node {
    Tensor input_;   // Original input
    Tensor sigmoid_; // Cached sigmoid(input)

    SiLUBackward(const Tensor& input, const Tensor& sigmoid)
        : input_(input), sigmoid_(sigmoid) {}

    void release_saved_tensors() override {
        input_ = Tensor();
        sigmoid_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        bool is_cuda = grad.is_cuda();

#ifdef PT_USE_CUDA
        // Device-side fast path: elementwise SiLU backward on GPU.
        if (is_cuda && input_.is_cuda() && sigmoid_.is_cuda()) {
            Tensor gi = at::empty_cuda(input_.sizes().vec());
            at::cuda::launch_silu_backward(
                grad.data_ptr<float>(), input_.data_ptr<float>(),
                sigmoid_.data_ptr<float>(), gi.mutable_data_ptr<float>(),
                input_.numel(), nullptr);
            return {gi};
        }
#endif

        // Move all tensors to CPU for computation
        Tensor grad_cpu = grad;
        Tensor input_cpu = input_;
        Tensor sigmoid_cpu = sigmoid_;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            grad_cpu = at::to_cpu(grad);
            if (input_.is_cuda()) input_cpu = at::to_cpu(input_);
            if (sigmoid_.is_cuda()) sigmoid_cpu = at::to_cpu(sigmoid_);
        }
#endif

        Tensor grad_input = at::empty(input_cpu.sizes());
        const float* grad_data = grad_cpu.data_ptr<float>();
        const float* in_data = input_cpu.data_ptr<float>();
        const float* sig_data = sigmoid_cpu.data_ptr<float>();
        float* result_data = grad_input.mutable_data_ptr<float>();

        int64_t numel = input_cpu.numel();
        for (int64_t i = 0; i < numel; ++i) {
            float sig = sig_data[i];
            float x = in_data[i];
            // dy/dx = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
            result_data[i] = grad_data[i] * sig * (1.0f + x * (1.0f - sig));
        }

#ifdef PT_USE_CUDA
        if (is_cuda) {
            grad_input = at::to_cuda(grad_input);
        }
#endif


        return {grad_input};
    }
    std::string name() const override { return "SiLUBackward"; }
};

// ============================================================================
// RMSNorm Backward
// ============================================================================
// y = x * rsqrt(mean(x^2) + eps) * weight
// Gradient is complex - we need to track input, weight, and rms

struct RMSNormBackward : public Node {
    Tensor input_;
    Tensor weight_;
    Tensor inv_rms_;  // 1/rms for each position
    int64_t dim_;
    double eps_;

    RMSNormBackward(const Tensor& input, const Tensor& weight,
                    const Tensor& inv_rms, int64_t dim, double eps)
        : input_(input), weight_(weight), inv_rms_(inv_rms), dim_(dim), eps_(eps) {}

    void release_saved_tensors() override {
        input_ = Tensor();
        weight_ = Tensor();
        inv_rms_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];
        if (!grad_output.defined()) return {Tensor()};

        bool is_cuda = grad_output.is_cuda();

#ifdef PT_USE_CUDA
        // Device-side fast path: dx + dw kernels on GPU, dw accumulates in place.
        if (is_cuda && input_.is_cuda() && weight_.is_cuda() && inv_rms_.is_cuda()) {
            auto szs = input_.sizes().vec();
            int64_t Dn = szs.back();
            int64_t outer = input_.numel() / Dn;
            Tensor grad_input_cu = at::empty_cuda(szs);
            auto* meta_cu = ensure_autograd_meta_impl(const_cast<Tensor&>(weight_));
            Tensor grad_w_cu;
            if (meta_cu->grad_) {
                grad_w_cu = Tensor(meta_cu->grad_);
                if (!grad_w_cu.is_cuda()) grad_w_cu = at::to_cuda(grad_w_cu);
            } else {
                grad_w_cu = at::empty_cuda({Dn});
                at::cuda::launch_fill(grad_w_cu.mutable_data_ptr<float>(), 0.0f, Dn, nullptr);
            }
            at::cuda::launch_rmsnorm_backward(
                grad_output.data_ptr<float>(), input_.data_ptr<float>(),
                weight_.data_ptr<float>(), inv_rms_.data_ptr<float>(),
                grad_input_cu.mutable_data_ptr<float>(),
                grad_w_cu.mutable_data_ptr<float>(), outer, Dn, nullptr);
            meta_cu->grad_ = grad_w_cu.getIntrusivePtr();
            return {grad_input_cu};
        }
#endif

        // Move all tensors to CPU for computation
        Tensor grad_out_cpu = grad_output;
        Tensor input_cpu = input_;
        Tensor weight_cpu = weight_;
        Tensor inv_rms_cpu = inv_rms_;
#ifdef PT_USE_CUDA
        if (is_cuda) {
            grad_out_cpu = at::to_cpu(grad_output);
            if (input_.is_cuda()) input_cpu = at::to_cpu(input_);
            if (weight_.is_cuda()) weight_cpu = at::to_cpu(weight_);
            if (inv_rms_.is_cuda()) inv_rms_cpu = at::to_cpu(inv_rms_);
        }
#endif

        auto sizes = input_cpu.sizes().vec();
        int64_t last_dim = sizes.back();
        int64_t outer_size = input_cpu.numel() / last_dim;

        Tensor grad_input = at::empty(sizes);

        const float* grad_out_data = grad_out_cpu.data_ptr<float>();
        const float* in_data = input_cpu.data_ptr<float>();
        const float* weight_data = weight_cpu.data_ptr<float>();
        const float* inv_rms_data = inv_rms_cpu.data_ptr<float>();
        float* grad_in_data = grad_input.mutable_data_ptr<float>();

        // Get or create gradient for weight via autograd metadata
        auto* meta = ensure_autograd_meta_impl(const_cast<Tensor&>(weight_));
        Tensor grad_weight;
        if (meta->grad_) {
            grad_weight = Tensor(meta->grad_);
#ifdef PT_USE_CUDA
            if (grad_weight.is_cuda()) grad_weight = at::to_cpu(grad_weight);
#endif
        } else {
            grad_weight = at::zeros({last_dim});
        }
        float* grad_w_data = grad_weight.mutable_data_ptr<float>();

        for (int64_t i = 0; i < outer_size; ++i) {
            int64_t offset = i * last_dim;
            float inv_rms = inv_rms_data[i];

            // Compute grad_weight contribution
            for (int64_t j = 0; j < last_dim; ++j) {
                grad_w_data[j] += grad_out_data[offset + j] * in_data[offset + j] * inv_rms;
            }

            // Compute terms for grad_input
            // grad_input = inv_rms * weight * grad_output
            //            - inv_rms^3 * x * mean(x * weight * grad_output)
            float sum_xwg = 0.0f;
            for (int64_t j = 0; j < last_dim; ++j) {
                sum_xwg += in_data[offset + j] * weight_data[j] * grad_out_data[offset + j];
            }
            float mean_xwg = sum_xwg / static_cast<float>(last_dim);

            for (int64_t j = 0; j < last_dim; ++j) {
                float term1 = inv_rms * weight_data[j] * grad_out_data[offset + j];
                float term2 = inv_rms * inv_rms * inv_rms * in_data[offset + j] * mean_xwg;
                grad_in_data[offset + j] = term1 - term2;
            }
        }

        // Store weight gradient (move to CUDA if needed)
#ifdef PT_USE_CUDA
        if (is_cuda) {
            grad_weight = at::to_cuda(grad_weight);
            grad_input = at::to_cuda(grad_input);
        }
#endif
        meta->grad_ = grad_weight.getIntrusivePtr();


        return {grad_input};
    }
    std::string name() const override { return "RMSNormBackward"; }
};

// ============================================================================
// Parallel Scan Backward
// ============================================================================
// Forward: h[t] = gate[t] * h[t-1] + x[t]
// Backward requires reverse scan

struct ParallelScanBackward : public Node {
    Tensor input_;       // x (or RAW values in fused mode)
    Tensor gates_;       // gate values (after modulation)
    Tensor gate_logits_; // Original gate logits
    Tensor base_decay_;
    Tensor hidden_;      // h (scan output)
    bool input_requires_grad_;
    bool gate_logits_requires_grad_;
    bool fused_;         // fused v*sigmoid(gl) gating (CUDA only)

    ParallelScanBackward(
        const Tensor& input,
        const Tensor& gates,
        const Tensor& gate_logits,
        const Tensor& base_decay,
        const Tensor& hidden,
        bool input_rg,
        bool gate_logits_rg,
        bool fused = false
    ) : input_(input), gates_(gates), gate_logits_(gate_logits),
        base_decay_(base_decay), hidden_(hidden),
        input_requires_grad_(input_rg), gate_logits_requires_grad_(gate_logits_rg),
        fused_(fused) {}

    void release_saved_tensors() override {
        input_ = Tensor();
        gates_ = Tensor();
        gate_logits_ = Tensor();
        base_decay_ = Tensor();
        hidden_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];

        variable_list result;
        if (!grad_output.defined()) {
            if (input_requires_grad_) result.push_back(Tensor());
            if (gate_logits_requires_grad_) result.push_back(Tensor());
            return result;
        }

        bool is_cuda = grad_output.is_cuda();

#ifdef PT_USE_CUDA
        // Device-side fast path: reverse scan entirely on GPU (no PCIe round-trip).
        // Kernel mirrors the CPU loop below 1:1.
        if (is_cuda && gates_.is_cuda() && gate_logits_.is_cuda() && hidden_.is_cuda()) {
            auto szs = gates_.sizes().vec();
            int64_t Bc = szs[0], Tc = szs[1], Dc = szs[2];
            Tensor bd_cuda = base_decay_.is_cuda() ? base_decay_ : at::to_cuda(base_decay_);
            Tensor grad_x_cu = at::empty_cuda(szs);
            Tensor grad_gl_cu = at::empty_cuda(szs);
            if (fused_) {
                // input_ holds RAW values; emits d_values + full d_gate_logits
                at::cuda::launch_parallel_scan_backward_fused(
                    grad_output.data_ptr<float>(), gates_.data_ptr<float>(),
                    gate_logits_.data_ptr<float>(), bd_cuda.data_ptr<float>(),
                    hidden_.data_ptr<float>(), input_.data_ptr<float>(),
                    grad_x_cu.mutable_data_ptr<float>(),
                    grad_gl_cu.mutable_data_ptr<float>(),
                    Bc, Tc, Dc, nullptr);
            } else {
                at::cuda::launch_parallel_scan_backward(
                    grad_output.data_ptr<float>(), gates_.data_ptr<float>(),
                    gate_logits_.data_ptr<float>(), bd_cuda.data_ptr<float>(),
                    hidden_.data_ptr<float>(),
                    grad_x_cu.mutable_data_ptr<float>(),
                    grad_gl_cu.mutable_data_ptr<float>(),
                    Bc, Tc, Dc, nullptr);
            }
            if (input_requires_grad_) result.push_back(grad_x_cu);
            if (gate_logits_requires_grad_) result.push_back(grad_gl_cu);
            return result;
        }
        if (fused_) {
            throw std::runtime_error("fused ParallelScanBackward requires CUDA tensors");
        }
#endif

        // Move all tensors to CPU for computation
        Tensor grad_out_cpu = grad_output;
        Tensor input_cpu = input_;
        Tensor gates_cpu = gates_;
        Tensor gate_logits_cpu = gate_logits_;
        Tensor base_decay_cpu = base_decay_;
        Tensor hidden_cpu = hidden_;

#ifdef PT_USE_CUDA
        if (is_cuda) {
            grad_out_cpu = at::to_cpu(grad_output);
            if (input_.is_cuda()) input_cpu = at::to_cpu(input_);
            if (gates_.is_cuda()) gates_cpu = at::to_cpu(gates_);
            if (gate_logits_.is_cuda()) gate_logits_cpu = at::to_cpu(gate_logits_);
            if (base_decay_.is_cuda()) base_decay_cpu = at::to_cpu(base_decay_);
            if (hidden_.is_cuda()) hidden_cpu = at::to_cpu(hidden_);
        }
#endif

        auto sizes = input_cpu.sizes().vec();
        int64_t B = sizes[0];
        int64_t T = sizes[1];
        int64_t D = sizes[2];

        Tensor grad_x = at::zeros(sizes);
        Tensor grad_gate_logits = at::zeros(sizes);

        float* grad_x_data = grad_x.mutable_data_ptr<float>();
        float* grad_gate_data = grad_gate_logits.mutable_data_ptr<float>();
        const float* grad_out_data = grad_out_cpu.data_ptr<float>();
        const float* gates_data = gates_cpu.data_ptr<float>();
        const float* gate_logits_data = gate_logits_cpu.data_ptr<float>();
        const float* hidden_data = hidden_cpu.data_ptr<float>();
        const float* base_decay_data = base_decay_cpu.data_ptr<float>();

        // Backward scan: accumulate gradients from end to start
        for (int64_t b = 0; b < B; ++b) {
            std::vector<float> grad_h(D, 0.0f);

            for (int64_t t = T - 1; t >= 0; --t) {
                int64_t offset = (b * T + t) * D;

                for (int64_t d = 0; d < D; ++d) {
                    // Add current gradient
                    grad_h[d] += grad_out_data[offset + d];

                    // Gradient w.r.t. x: grad_x[t] = grad_h[t]
                    grad_x_data[offset + d] = grad_h[d];

                    // Gradient w.r.t. gate
                    if (t > 0) {
                        int64_t prev_offset = (b * T + t - 1) * D;
                        float h_prev = hidden_data[prev_offset + d];

                        // gate = base_decay * (1 + tanh(gate_logit) * 0.1)
                        // d_gate/d_gate_logit = base_decay * 0.1 * (1 - tanh^2(gate_logit))
                        float gate_logit = gate_logits_data[offset + d];
                        float tanh_val = std::tanh(gate_logit);
                        float d_gate_d_logit = base_decay_data[d] * 0.1f * (1.0f - tanh_val * tanh_val);

                        grad_gate_data[offset + d] = grad_h[d] * h_prev * d_gate_d_logit;

                        // Propagate gradient: grad_h[t-1] += grad_h[t] * gate[t]
                        grad_h[d] = grad_h[d] * gates_data[offset + d];
                    } else {
                        grad_gate_data[offset + d] = 0.0f;
                    }
                }
            }
        }

        // Move results back to CUDA if needed
#ifdef PT_USE_CUDA
        if (is_cuda) {
            grad_x = at::to_cuda(grad_x);
            grad_gate_logits = at::to_cuda(grad_gate_logits);
        }
#endif

        // Return gradients in the same order edges were added
        if (input_requires_grad_) result.push_back(grad_x);
        if (gate_logits_requires_grad_) result.push_back(grad_gate_logits);


        return result;
    }
    std::string name() const override { return "ParallelScanBackward"; }
};

// ============================================================================
// Rotary Embedding Backward
// ============================================================================
// RoPE is just rotation, so backward is inverse rotation

struct RotaryEmbeddingBackward : public Node {
    Tensor cos_cache_;
    Tensor sin_cache_;
    int64_t seq_len_;
    int64_t dim_;
    bool batch_first_;

    RotaryEmbeddingBackward(
        const Tensor& cos_cache,
        const Tensor& sin_cache,
        int64_t seq_len,
        int64_t dim,
        bool batch_first
    ) : cos_cache_(cos_cache), sin_cache_(sin_cache),
        seq_len_(seq_len), dim_(dim), batch_first_(batch_first) {}

    void release_saved_tensors() override {
        cos_cache_ = Tensor();
        sin_cache_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};

        // Track if output should be CUDA
        bool output_cuda = grad.is_cuda();

#ifdef PT_USE_CUDA
        // Device-side fast path (batch_first layout, matches PIR usage).
        if (output_cuda && batch_first_) {
            auto szs = grad.sizes().vec();
            int64_t Bc = szs[0];
            int64_t Dc = szs.back();
            Tensor cos_cu = cos_cache_.is_cuda() ? cos_cache_ : at::to_cuda(cos_cache_);
            Tensor sin_cu = sin_cache_.is_cuda() ? sin_cache_ : at::to_cuda(sin_cache_);
            Tensor gi_cu = at::empty_cuda(szs);
            at::cuda::launch_rotary_backward(
                grad.data_ptr<float>(), cos_cu.data_ptr<float>(),
                sin_cu.data_ptr<float>(), gi_cu.mutable_data_ptr<float>(),
                Bc, seq_len_, Dc, dim_, nullptr);
            return {gi_cu};
        }
#endif

        // Move to CPU for computation
        Tensor grad_cpu = grad;
        Tensor cos_cpu = cos_cache_;
        Tensor sin_cpu = sin_cache_;
#ifdef PT_USE_CUDA
        if (grad.is_cuda()) grad_cpu = at::to_cpu(grad);
        if (cos_cache_.is_cuda()) cos_cpu = at::to_cpu(cos_cache_);
        if (sin_cache_.is_cuda()) sin_cpu = at::to_cpu(sin_cache_);
#endif

        auto sizes = grad_cpu.sizes().vec();
        int64_t batch_size = batch_first_ ? sizes[0] : sizes[1];
        int64_t dim = sizes.back();
        int64_t half_dim = dim / 2;

        Tensor grad_input = at::empty(sizes);
        float* grad_in_data = grad_input.mutable_data_ptr<float>();
        const float* grad_out_data = grad_cpu.data_ptr<float>();
        const float* cos_data = cos_cpu.data_ptr<float>();
        const float* sin_data = sin_cpu.data_ptr<float>();

        // Apply inverse rotation (negate sin)
        for (int64_t b = 0; b < batch_size; ++b) {
            for (int64_t s = 0; s < seq_len_; ++s) {
                int64_t offset = batch_first_ ?
                    (b * seq_len_ + s) * dim :
                    (s * batch_size + b) * dim;

                for (int64_t i = 0; i < half_dim; ++i) {
                    float g1 = grad_out_data[offset + i];
                    float g2 = grad_out_data[offset + half_dim + i];
                    float cos_val = cos_data[s * dim_ + i];
                    float sin_val = sin_data[s * dim_ + i];

                    // Inverse rotation: transpose rotation matrix
                    grad_in_data[offset + i] = g1 * cos_val + g2 * sin_val;
                    grad_in_data[offset + half_dim + i] = -g1 * sin_val + g2 * cos_val;
                }
            }
        }

        // Move result back to CUDA if needed
#ifdef PT_USE_CUDA
        if (output_cuda) {
            grad_input = at::to_cuda(grad_input);
        }
#endif


        return {grad_input};
    }
    std::string name() const override { return "RotaryEmbeddingBackward"; }
};

// ============================================================================
// Element-wise Multiply Backward (for autograd mul)
// ============================================================================

struct MulTensorBackward : public Node {
    Tensor self_;
    Tensor other_;
    bool self_requires_grad_;
    bool other_requires_grad_;

    MulTensorBackward(const Tensor& self, const Tensor& other,
                      bool self_rg, bool other_rg)
        : self_(self), other_(other),
          self_requires_grad_(self_rg), other_requires_grad_(other_rg) {}

    void release_saved_tensors() override {
        self_ = Tensor();
        other_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        variable_list result;

        if (!grad.defined()) {
            // Return empty tensors matching the number of edges
            if (self_requires_grad_) result.push_back(Tensor());
            if (other_requires_grad_) result.push_back(Tensor());
            return result;
        }

        // Return gradients in the same order edges were added
        if (self_requires_grad_) {
            result.push_back(grad.mul(other_));
        }
        if (other_requires_grad_) {
            result.push_back(grad.mul(self_));
        }


        return result;
    }
    std::string name() const override { return "MulTensorBackward"; }
};

// ============================================================================
// Embedding Backward
// ============================================================================
// Forward: output[i] = weight[indices[i]]
// Backward: grad_weight[indices[i]] += grad_output[i] (scatter-add)
//
// Note: Embedding is a sparse operation, so we directly accumulate into
// the weight's gradient rather than returning it through the normal flow.

struct EmbeddingBackward : public Node {
    Tensor indices_;      // The lookup indices
    Tensor weight_;       // Reference to weight tensor for gradient accumulation
    int64_t num_embeddings_;
    int64_t embedding_dim_;
    int64_t padding_idx_;
    bool has_padding_idx_;

    EmbeddingBackward(
        const Tensor& indices,
        const Tensor& weight,
        int64_t num_embeddings,
        int64_t embedding_dim,
        int64_t padding_idx,
        bool has_padding_idx
    ) : indices_(indices), weight_(weight), num_embeddings_(num_embeddings),
        embedding_dim_(embedding_dim), padding_idx_(padding_idx),
        has_padding_idx_(has_padding_idx) {}

    void release_saved_tensors() override {
        indices_ = Tensor();
        weight_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];
        if (!grad_output.defined()) return {};

        // Track if weight is on CUDA
        bool weight_cuda = weight_.is_cuda();

#ifdef PT_USE_CUDA
        // Device-side fast path: atomicAdd scatter into GPU grad_weight.
        if (grad_output.is_cuda() && weight_cuda) {
            Tensor idx_cu = indices_.is_cuda() ? indices_ : at::to_cuda(indices_);
            int64_t N_cu = idx_cu.numel();
            auto* meta_cu = ensure_autograd_meta_impl(const_cast<Tensor&>(weight_));
            Tensor gw_cu;
            if (meta_cu->grad_) {
                gw_cu = Tensor(meta_cu->grad_);
                if (!gw_cu.is_cuda()) gw_cu = at::to_cuda(gw_cu);
            } else {
                gw_cu = at::empty_cuda({num_embeddings_, embedding_dim_});
                at::cuda::launch_fill(gw_cu.mutable_data_ptr<float>(), 0.0f,
                                      num_embeddings_ * embedding_dim_, nullptr);
            }
            at::cuda::launch_embedding_backward(
                grad_output.data_ptr<float>(), idx_cu.data_ptr<float>(),
                gw_cu.mutable_data_ptr<float>(), N_cu, embedding_dim_,
                num_embeddings_, padding_idx_, has_padding_idx_ ? 1 : 0, nullptr);
            meta_cu->grad_ = gw_cu.getIntrusivePtr();
            return {};
        }
#endif

        // Move tensors to CPU for computation
        Tensor grad_out_cpu = grad_output;
        Tensor indices_cpu = indices_;
#ifdef PT_USE_CUDA
        if (grad_output.is_cuda()) grad_out_cpu = at::to_cpu(grad_output);
        if (indices_.is_cuda()) indices_cpu = at::to_cpu(indices_);
#endif

        const float* grad_out_data = grad_out_cpu.data_ptr<float>();
        const float* indices_data = indices_cpu.data_ptr<float>();
        int64_t num_indices = indices_cpu.numel();

        // Get or create gradient for weight via autograd metadata
        auto* meta = ensure_autograd_meta_impl(const_cast<Tensor&>(weight_));
        Tensor grad_weight;
        if (meta->grad_) {
            grad_weight = Tensor(meta->grad_);
#ifdef PT_USE_CUDA
            // Move existing grad to CPU for accumulation
            if (grad_weight.is_cuda()) {
                grad_weight = at::to_cpu(grad_weight);
            }
#endif
        } else {
            grad_weight = at::zeros({num_embeddings_, embedding_dim_});
        }
        float* grad_weight_data = grad_weight.mutable_data_ptr<float>();

        // Scatter-add: grad_weight[idx] += grad_output[i]
        for (int64_t i = 0; i < num_indices; ++i) {
            int64_t idx = static_cast<int64_t>(indices_data[i]);

            // Skip padding index
            if (has_padding_idx_ && idx == padding_idx_) {
                continue;
            }

            if (idx >= 0 && idx < num_embeddings_) {
                for (int64_t j = 0; j < embedding_dim_; ++j) {
                    grad_weight_data[idx * embedding_dim_ + j] +=
                        grad_out_data[i * embedding_dim_ + j];
                }
            }
        }

        // Move grad_weight back to CUDA if weight is on CUDA
#ifdef PT_USE_CUDA
        if (weight_cuda) {
            grad_weight = at::to_cuda(grad_weight);
        }
#endif

        // Set the gradient back to the weight tensor via metadata
        meta->grad_ = grad_weight.getIntrusivePtr();


        // Return empty - we've accumulated directly into weight.grad()
        return {};
    }
    std::string name() const override { return "EmbeddingBackward"; }
};

// ============================================================================
// Clamp Backward: grad * (min <= self <= max) — zero grad where clamped
// ============================================================================
struct ClampBackward : public Node {
    Tensor self_;
    double min_val_, max_val_;

    ClampBackward(const Tensor& self, double min_val, double max_val)
        : self_(self), min_val_(min_val), max_val_(max_val) {}

    void release_saved_tensors() override { self_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // Gradient passes through where input was NOT clamped.
        // The comparisons return Bool tensors; neither Bool*Bool mul nor
        // Bool->float to() is dispatched ("Unsupported dtype: Bool"), so the
        // float mask is built with where(cond, 1, 0).
        auto opts = at::TensorOptions().dtype(self_.dtype()).device(self_.device());
        Tensor one = at::ones(self_.sizes().vec(), opts);
        Tensor zero = at::zeros(self_.sizes().vec(), opts);
        Tensor lo = at::native::where(self_.ge(Scalar(min_val_)), one, zero);
        Tensor hi = at::native::where(self_.le(Scalar(max_val_)), one, zero);
        Tensor mask_float = lo.mul(hi);
        auto result = dbl::mul(grad, mask_float);  // mask: zero derivative a.e.
        return {result};
    }
    std::string name() const override { return "ClampBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Triu Backward: triu(grad)
// ============================================================================
struct TriuBackward : public Node {
    int64_t diagonal_;

    explicit TriuBackward(int64_t diagonal) : diagonal_(diagonal) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        if (dbl::on()) return {triu_autograd(grad, diagonal_)};
        return {at::native::triu(grad, diagonal_)};
    }
    std::string name() const override { return "TriuBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Tril Backward: tril(grad)
// ============================================================================
struct TrilBackward : public Node {
    int64_t diagonal_;

    explicit TrilBackward(int64_t diagonal) : diagonal_(diagonal) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        if (dbl::on()) return {tril_autograd(grad, diagonal_)};
        return {at::native::tril(grad, diagonal_)};
    }
    std::string name() const override { return "TrilBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Diag Backward
// ============================================================================
struct DiagBackward : public Node {
    int64_t diagonal_;
    std::vector<int64_t> input_sizes_;
    int64_t input_dim_;

    DiagBackward(int64_t diagonal, c10::IntArrayRef input_sizes, int64_t input_dim)
        : diagonal_(diagonal), input_sizes_(input_sizes.vec()), input_dim_(input_dim) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {Tensor()};
        // If input was 2D, backward is diag() (1D -> 2D would give wrong shape)
        // If input was 1D, backward is diag() of grad
        // diag is its own adjoint: diag(diag(x)) extracts and embeds
        if (dbl::on()) return {diag_autograd(grad, diagonal_)};
        return {at::native::diag(grad, diagonal_)};
    }
    std::string name() const override { return "DiagBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

} // namespace autograd
} // namespace torch
