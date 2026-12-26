#pragma once

#include "torch/optim/optimizer.h"
#include <cmath>

namespace torch {
namespace optim {

// ============================================================================
// AdamaxOptions
// ============================================================================

struct AdamaxOptions {
    double lr = 0.002;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double weight_decay = 0.0;

    AdamaxOptions(double lr_ = 0.002) : lr(lr_) {}

    AdamaxOptions& learning_rate(double lr_) { lr = lr_; return *this; }
    AdamaxOptions& betas(double b1, double b2) { beta1 = b1; beta2 = b2; return *this; }
    AdamaxOptions& eps_(double e) { eps = e; return *this; }
    AdamaxOptions& weight_decay_(double wd) { weight_decay = wd; return *this; }
};

// ============================================================================
// AdamaxParamState
// ============================================================================

struct AdamaxParamState : public OptimizerParamState {
    int64_t step = 0;
    Tensor exp_avg;  // First moment (m)
    Tensor exp_inf;  // Infinity norm (u)

    std::unordered_map<std::string, Tensor> save() const override {
        std::unordered_map<std::string, Tensor> m;
        m["step"] = detail::step_tensor(step);  // 0-dim int64 (exact)
        if (exp_avg.defined()) m["exp_avg"] = exp_avg;
        if (exp_inf.defined()) m["exp_inf"] = exp_inf;
        return m;
    }

    void load(const std::unordered_map<std::string, Tensor>& m) override {
        auto it = m.find("step");
        if (it != m.end()) step = detail::step_from_tensor(it->second);
        it = m.find("exp_avg");
        if (it != m.end()) exp_avg = it->second.clone();
        it = m.find("exp_inf");
        if (it != m.end()) exp_inf = it->second.clone();
    }
};

// ============================================================================
// Adamax - Adam variant using infinity norm
// ============================================================================
// Kingma and Ba (2014), Section 7. Generalizes Adam to the L-infinity norm,
// replacing the v_t update with an exponentially weighted infinity norm.

class Adamax : public Optimizer {
public:
    Adamax(std::vector<Parameter*> params, AdamaxOptions options = AdamaxOptions())
        : Optimizer(std::move(params), options.lr), options_(options) {}

    Adamax(std::vector<Parameter*> params, double lr)
        : Adamax(std::move(params), AdamaxOptions(lr)) {}

    Adamax(std::vector<ParamGroup> param_groups, AdamaxOptions options = AdamaxOptions())
        : Optimizer(std::move(param_groups)), options_(options) {}

    void step() override {
        mark_parameters_modified();
        double beta1 = options_.beta1;
        double beta2 = options_.beta2;
        double eps = options_.eps;

        for (auto& group : param_groups_) {
            double lr = group.resolve_lr(options_.lr);
            double wd = group.resolve_weight_decay(options_.weight_decay);

            for (auto* param : group.params) {
                if (!param->defined()) continue;
                Tensor grad = param->grad();
                if (!grad.defined()) continue;
                auto* known_state = get_state<AdamaxParamState>(param);
                const bool validated = detail::validated(known_state, *param);
                if (!validated) detail::check_param(*param, "Adamax", /*supports_double=*/true, /*supports_cuda=*/true);
                detail::check_grad(*param, grad, "Adamax");
                grad = grad.contiguous();
                detail::ContiguousParam pw(*param);
                Tensor& pdata = pw.get();

                auto* state = known_state != nullptr ? known_state : get_or_create_state<AdamaxParamState>(param);
                state->step++;

                // Initialize state (parameter dtype)
                if (!state->exp_avg.defined()) {
                    state->exp_avg = detail::zeros_state(*param);
                    state->exp_inf = detail::zeros_state(*param);
                }
                if (!validated) {
                    detail::check_state_buffer(state->exp_avg, *param, "Adamax", "exp_avg");
                    detail::check_state_buffer(state->exp_inf, *param, "Adamax", "exp_inf");
                    state->validated_for.capture(*param);
                }

                // Weight decay (L2)
                if (wd != 0.0) {
                    grad = grad.add(pdata, at::Scalar(wd));
                }

                // m = beta1 * m + (1-beta1) * g
                state->exp_avg.mul_(at::Scalar(beta1));
                state->exp_avg.add_(grad, at::Scalar(1.0 - beta1));

                // u = max(beta2 * u, |g|)  -- element-wise, dtype-dispatched
                state->exp_inf = at::maximum(state->exp_inf.mul(at::Scalar(beta2)), grad.abs());

                // Bias-corrected first moment: m_hat = m / (1 - beta1^t)
                double bias_correction1 = 1.0 - std::pow(beta1, state->step);
                double step_size = lr / bias_correction1;

                // param -= step_size * m / (u + eps)
                // Using m directly (step_size includes bias correction)
                Tensor denom = state->exp_inf.add(at::Scalar(eps));
                pdata.addcdiv_(state->exp_avg, denom, at::Scalar(-step_size));
                pw.commit();
            }
        }
    }

    AdamaxOptions& options() { return options_; }
    const AdamaxOptions& options() const { return options_; }

protected:
    std::unique_ptr<OptimizerParamState> create_param_state() const override {
        return std::make_unique<AdamaxParamState>();
    }

private:
    AdamaxOptions options_;
};

} // namespace optim
} // namespace torch
