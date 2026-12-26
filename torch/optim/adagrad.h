#pragma once

#include "torch/optim/optimizer.h"
#include <cmath>

namespace torch {
namespace optim {

// ============================================================================
// AdagradOptions
// ============================================================================

struct AdagradOptions {
    double lr = 0.01;
    double lr_decay = 0.0;
    double weight_decay = 0.0;
    double eps = 1e-10;
    double initial_accumulator_value = 0.0;

    AdagradOptions(double lr_ = 0.01) : lr(lr_) {}

    AdagradOptions& learning_rate(double lr_) { lr = lr_; return *this; }
    AdagradOptions& lr_decay_(double d) { lr_decay = d; return *this; }
    AdagradOptions& weight_decay_(double wd) { weight_decay = wd; return *this; }
    AdagradOptions& eps_(double e) { eps = e; return *this; }
    AdagradOptions& initial_accumulator_value_(double v) { initial_accumulator_value = v; return *this; }
};

// ============================================================================
// AdagradParamState
// ============================================================================

struct AdagradParamState : public OptimizerParamState {
    int64_t step = 0;
    Tensor sum;  // Accumulated squared gradients

    std::unordered_map<std::string, Tensor> save() const override {
        std::unordered_map<std::string, Tensor> m;
        m["step"] = detail::step_tensor(step);  // 0-dim int64 (exact)
        if (sum.defined()) m["sum"] = sum;
        return m;
    }

    void load(const std::unordered_map<std::string, Tensor>& m) override {
        auto it = m.find("step");
        if (it != m.end()) step = detail::step_from_tensor(it->second);
        it = m.find("sum");
        if (it != m.end()) sum = it->second.clone();
    }
};

// ============================================================================
// Adagrad - Adaptive Gradient Algorithm
// ============================================================================
// Duchi, Hazan, Singer (2011). Adapts learning rate per parameter based on
// historical gradient magnitudes. Good for sparse gradients.

class Adagrad : public Optimizer {
public:
    Adagrad(std::vector<Parameter*> params, AdagradOptions options = AdagradOptions())
        : Optimizer(std::move(params), options.lr), options_(options) {}

    Adagrad(std::vector<Parameter*> params, double lr)
        : Adagrad(std::move(params), AdagradOptions(lr)) {}

    Adagrad(std::vector<ParamGroup> param_groups, AdagradOptions options = AdagradOptions())
        : Optimizer(std::move(param_groups)), options_(options) {}

    void step() override {
        mark_parameters_modified();
        for (auto& group : param_groups_) {
            double lr = group.resolve_lr(options_.lr);
            double wd = group.resolve_weight_decay(options_.weight_decay);

            for (auto* param : group.params) {
                if (!param->defined()) continue;
                Tensor grad = param->grad();
                if (!grad.defined()) continue;
                auto* known_state = get_state<AdagradParamState>(param);
                const bool validated = detail::validated(known_state, *param);
                if (!validated) detail::check_param(*param, "Adagrad", /*supports_double=*/true, /*supports_cuda=*/true);
                detail::check_grad(*param, grad, "Adagrad");
                grad = grad.contiguous();
                detail::ContiguousParam pw(*param);
                Tensor& pdata = pw.get();

                auto* state = known_state != nullptr ? known_state : get_or_create_state<AdagradParamState>(param);
                state->step++;

                // Initialize accumulator (parameter dtype)
                if (!state->sum.defined()) {
                    state->sum = at::full(param->sizes(), at::Scalar(options_.initial_accumulator_value),
                                          at::TensorOptions().dtype(param->data().dtype()));
                }
                if (!validated) {
                    detail::check_state_buffer(state->sum, *param, "Adagrad", "sum");
                    state->validated_for.capture(*param);
                }

                // Weight decay (L2 regularization added to gradient)
                if (wd != 0.0) {
                    grad = grad.add(pdata, at::Scalar(wd));
                }

                // Learning rate with decay: clr = lr / (1 + (step-1) * lr_decay)
                double clr = lr / (1.0 + (state->step - 1) * options_.lr_decay);

                // sum += grad^2
                state->sum.addcmul_(grad, grad, at::Scalar(1.0));

                // param -= clr * grad / (sqrt(sum) + eps)
                Tensor denom = state->sum.sqrt().add(at::Scalar(options_.eps));
                pdata.addcdiv_(grad, denom, at::Scalar(-clr));
                pw.commit();
            }
        }
    }

    AdagradOptions& options() { return options_; }
    const AdagradOptions& options() const { return options_; }

protected:
    std::unique_ptr<OptimizerParamState> create_param_state() const override {
        return std::make_unique<AdagradParamState>();
    }

private:
    AdagradOptions options_;
};

} // namespace optim
} // namespace torch
