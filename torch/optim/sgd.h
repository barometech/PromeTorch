#pragma once

#include "torch/optim/optimizer.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"

namespace torch {
namespace optim {

// ============================================================================
// SGDOptions - Options for SGD optimizer
// ============================================================================

struct SGDOptions {
    double lr = 0.01;           // Learning rate
    double momentum = 0.0;       // Momentum factor
    double dampening = 0.0;      // Dampening for momentum
    double weight_decay = 0.0;   // Weight decay (L2 penalty)
    bool nesterov = false;       // Enables Nesterov momentum

    SGDOptions(double lr_ = 0.01) : lr(lr_) {}

    SGDOptions& learning_rate(double lr_) { lr = lr_; return *this; }
    SGDOptions& momentum_(double m) { momentum = m; return *this; }
    SGDOptions& dampening_(double d) { dampening = d; return *this; }
    SGDOptions& weight_decay_(double wd) { weight_decay = wd; return *this; }
    SGDOptions& nesterov_(bool n) { nesterov = n; return *this; }
};

// ============================================================================
// SGDState - Per-parameter state for SGD
// ============================================================================

struct SGDParamState : public OptimizerParamState {
    Tensor momentum_buffer;  // Momentum buffer (velocity)

    std::unordered_map<std::string, Tensor> save() const override {
        std::unordered_map<std::string, Tensor> m;
        if (momentum_buffer.defined()) m["momentum_buffer"] = momentum_buffer;
        return m;
    }

    void load(const std::unordered_map<std::string, Tensor>& m) override {
        auto it = m.find("momentum_buffer");
        if (it != m.end()) momentum_buffer = it->second.clone();
    }
};

// ============================================================================
// SGD - Stochastic Gradient Descent Optimizer
// ============================================================================
// Implements SGD with optional momentum, weight decay, and Nesterov momentum.
//
// Algorithm:
//   v_t = momentum * v_{t-1} + (1 - dampening) * g_t
//   if nesterov:
//       p_t = p_{t-1} - lr * (g_t + momentum * v_t)
//   else:
//       p_t = p_{t-1} - lr * v_t
//
// Where:
//   - g_t is the gradient (with optional weight decay: g_t = grad + wd * param)
//   - v_t is the velocity (momentum buffer)
//   - p_t is the parameter

class SGD : public Optimizer {
public:
    SGD(std::vector<Parameter*> params, SGDOptions options = SGDOptions())
        : Optimizer(std::move(params), options.lr), options_(options) {}

    SGD(std::vector<Parameter*> params, double lr)
        : SGD(std::move(params), SGDOptions(lr)) {}

    SGD(std::vector<ParamGroup> param_groups, SGDOptions options = SGDOptions())
        : Optimizer(std::move(param_groups)), options_(options) {}

    void step() override {
        mark_parameters_modified();
        for (auto& group : param_groups_) {
            double lr = group.resolve_lr(options_.lr);
            double wd = group.resolve_weight_decay(options_.weight_decay);
            double momentum = group.resolve_momentum(options_.momentum);
            double dampening = options_.dampening;
            bool nesterov = options_.nesterov;

            // ================================================================
            // Phase 1: Collect CPU float params, handle others per-parameter
            // ================================================================
            std::vector<at::native::hot::SGDParamPack> cpu_packs;
            std::vector<Tensor> grad_holders;  // Keep contiguous grads alive

            for (auto* param : group.params) {
                if (!param->defined()) continue;

                Tensor grad = param->grad();
                if (!grad.defined()) continue;
                // Parameter / state checks run only when the parameter's layout changed
                // (detail::ParamSignature); this step's gradient is checked every step.
                auto* st = get_state<SGDParamState>(param);
                const bool validated = detail::validated(st, *param);
                if (!validated) {
                    detail::check_param(*param, "SGD", /*supports_double=*/true, /*supports_cuda=*/true);
                }
                detail::check_grad(*param, grad, "SGD");
                const bool is_cuda = param->data().is_cuda();

                // The first momentum step of a parameter initializes the buffer
                // with the gradient itself (v_1 = g_1: no dampening, no decay of an
                // empty buffer) and applies it; the fused CPU kernels implement only
                // the recurrence v_t = momentum * v_{t-1} + (1 - dampening) * g_t,
                // so that first step goes through the per-parameter path below.
                bool first_momentum_step = false;
                if (momentum != 0.0) {
                    first_momentum_step = (st == nullptr) || !st->momentum_buffer.defined();
                    // A (possibly loaded) buffer must match its parameter before use.
                    if (!first_momentum_step && !is_cuda && !validated) {
                        detail::check_state_buffer(st->momentum_buffer, *param, "SGD", "momentum_buffer");
                        st->validated_for.capture(*param);
                    }
                }

                // Non-float, CUDA, non-contiguous or first momentum step:
                // general per-parameter path
                if (param->data().dtype() != c10::ScalarType::Float || is_cuda ||
                    !param->data().is_contiguous() || first_momentum_step) {
                    // CPU: contiguous working tensors (written back for views)
                    std::unique_ptr<detail::ContiguousParam> pw;
                    if (!is_cuda) {
                        pw.reset(new detail::ContiguousParam(*param));
                        grad = grad.contiguous();
                    }
                    Tensor pdata = pw ? pw->get() : param->data();
                    // Apply weight decay
                    if (wd != 0.0) {
                        grad = grad.add(pdata, at::Scalar(wd));
                    }
                    if (momentum != 0.0) {
                        auto* state = get_or_create_state<SGDParamState>(param);
                        if (!state->momentum_buffer.defined()) {
                            state->momentum_buffer = grad.clone();
                        } else {
                            state->momentum_buffer.mul_(at::Scalar(momentum));
                            state->momentum_buffer.add_(grad, at::Scalar(1.0 - dampening));
                        }
                        if (nesterov) {
                            grad = grad.add(state->momentum_buffer, at::Scalar(momentum));
                        } else {
                            grad = state->momentum_buffer;
                        }
                    }
                    pdata.sub_(grad, at::Scalar(lr));
                    if (pw) pw->commit();
                    continue;
                }

                // CPU float path: collect for fused multi-param step
                // Avoid contiguous() copy if grad is already contiguous
                Tensor grad_c = grad.is_contiguous() ? grad : grad.contiguous();
                if (!grad.is_contiguous()) grad_holders.push_back(grad_c);

                at::native::hot::SGDParamPack pack;
                pack.param = param->data().mutable_data_ptr<float>();
                pack.grad = grad_c.data_ptr<float>();
                pack.numel = param->numel();

                if (momentum != 0.0) {
                    // The buffer exists: the first step was taken by the path above.
                    pack.momentum_buf = st->momentum_buffer.mutable_data_ptr<float>();
                } else {
                    pack.momentum_buf = nullptr;
                }

                cpu_packs.push_back(pack);
            }

            // ================================================================
            // Phase 2: Fused multi-parameter SGD step (ONE call for all CPU params)
            // ================================================================
            if (!cpu_packs.empty()) {
                at::native::hot::fused_sgd_multi(
                    cpu_packs.data(), static_cast<int>(cpu_packs.size()),
                    static_cast<float>(lr), static_cast<float>(momentum),
                    static_cast<float>(dampening), static_cast<float>(wd),
                    nesterov);
            }
        }
    }

    // Get options
    SGDOptions& options() { return options_; }
    const SGDOptions& options() const { return options_; }

protected:
    std::unique_ptr<OptimizerParamState> create_param_state() const override {
        return std::make_unique<SGDParamState>();
    }

private:
    SGDOptions options_;
};

} // namespace optim
} // namespace torch
