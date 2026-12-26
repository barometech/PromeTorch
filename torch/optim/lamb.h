#pragma once

#include "torch/optim/optimizer.h"
#include <cmath>

namespace torch {
namespace optim {

// ============================================================================
// LAMBOptions
// ============================================================================

struct LAMBOptions {
    double lr = 1e-3;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-6;
    double weight_decay = 0.01;
    bool bias_correction = true;

    LAMBOptions(double lr_ = 1e-3) : lr(lr_) {}

    LAMBOptions& learning_rate(double lr_) { lr = lr_; return *this; }
    LAMBOptions& betas(double b1, double b2) { beta1 = b1; beta2 = b2; return *this; }
    LAMBOptions& eps_(double e) { eps = e; return *this; }
    LAMBOptions& weight_decay_(double wd) { weight_decay = wd; return *this; }
    LAMBOptions& bias_correction_(bool b) { bias_correction = b; return *this; }
};

// ============================================================================
// LAMBParamState
// ============================================================================

struct LAMBParamState : public OptimizerParamState {
    int64_t step = 0;
    Tensor exp_avg;     // m
    Tensor exp_avg_sq;  // v

    std::unordered_map<std::string, Tensor> save() const override {
        std::unordered_map<std::string, Tensor> m;
        m["step"] = detail::step_tensor(step);  // 0-dim int64 (exact)
        if (exp_avg.defined()) m["exp_avg"] = exp_avg;
        if (exp_avg_sq.defined()) m["exp_avg_sq"] = exp_avg_sq;
        return m;
    }

    void load(const std::unordered_map<std::string, Tensor>& m) override {
        auto it = m.find("step");
        if (it != m.end()) step = detail::step_from_tensor(it->second);
        it = m.find("exp_avg");
        if (it != m.end()) exp_avg = it->second.clone();
        it = m.find("exp_avg_sq");
        if (it != m.end()) exp_avg_sq = it->second.clone();
    }
};

// ============================================================================
// LAMB - You et al 2019, layer-wise adaptive scaling
// ============================================================================
// m_t = beta1 * m + (1-beta1) * g
// v_t = beta2 * v + (1-beta2) * g^2
// r   = m_hat / (sqrt(v_hat) + eps) + wd * p
// trust = ||p|| / ||r||  (1.0 when either norm is 0)
// p   = p - lr * trust * r

class LAMB : public Optimizer {
public:
    LAMB(std::vector<Parameter*> params, LAMBOptions options = LAMBOptions())
        : Optimizer(std::move(params), options.lr), options_(options) {}

    LAMB(std::vector<Parameter*> params, double lr)
        : LAMB(std::move(params), LAMBOptions(lr)) {}

    LAMB(std::vector<ParamGroup> param_groups, LAMBOptions options = LAMBOptions())
        : Optimizer(std::move(param_groups)), options_(options) {}

    void step() override {
        mark_parameters_modified();
        double beta1 = options_.beta1;
        double beta2 = options_.beta2;
        double eps = options_.eps;
        bool bc = options_.bias_correction;

        for (auto& group : param_groups_) {
            double lr = group.resolve_lr(options_.lr);
            double wd = group.resolve_weight_decay(options_.weight_decay);

            for (auto* param : group.params) {
                if (!param->defined()) continue;
                Tensor grad = param->grad();
                if (!grad.defined()) continue;
                auto* known_state = get_state<LAMBParamState>(param);
                const bool validated = detail::validated(known_state, *param);
                if (!validated) detail::check_param(*param, "LAMB", /*supports_double=*/true, /*supports_cuda=*/true);
                detail::check_grad(*param, grad, "LAMB");
                grad = grad.contiguous();
                detail::ContiguousParam pw(*param);
                Tensor& pdata = pw.get();

                auto* state = known_state != nullptr ? known_state : get_or_create_state<LAMBParamState>(param);
                state->step++;

                if (!state->exp_avg.defined()) {
                    state->exp_avg = detail::zeros_state(*param);
                    state->exp_avg_sq = detail::zeros_state(*param);
                }
                if (!validated) {
                    detail::check_state_buffer(state->exp_avg, *param, "LAMB", "exp_avg");
                    detail::check_state_buffer(state->exp_avg_sq, *param, "LAMB", "exp_avg_sq");
                    state->validated_for.capture(*param);
                }

                int64_t t = state->step;

                // m = beta1 * m + (1 - beta1) * g
                state->exp_avg.mul_(at::Scalar(beta1));
                state->exp_avg.add_(grad, at::Scalar(1.0 - beta1));

                // v = beta2 * v + (1 - beta2) * g^2
                state->exp_avg_sq.mul_(at::Scalar(beta2));
                state->exp_avg_sq.addcmul_(grad, grad, at::Scalar(1.0 - beta2));

                double bc1 = bc ? (1.0 - std::pow(beta1, t)) : 1.0;
                double bc2 = bc ? (1.0 - std::pow(beta2, t)) : 1.0;

                // adam_step = (m / bc1) / (sqrt(v / bc2) + eps)
                Tensor m_hat = state->exp_avg.div(at::Scalar(bc1));
                Tensor denom = state->exp_avg_sq.div(at::Scalar(bc2)).sqrt().add(at::Scalar(eps));
                Tensor r = m_hat.div(denom);

                // Decoupled weight decay (added inside r so trust ratio uses combined update)
                if (wd != 0.0) {
                    r.add_(pdata, at::Scalar(wd));
                }

                // Trust ratio: ||p|| / ||r||  (dtype-independent scalar read)
                const double w_norm = detail::scalar_value(pdata.norm(at::Scalar(2)));
                const double r_norm = detail::scalar_value(r.norm(at::Scalar(2)));
                double trust = 1.0;
                if (w_norm > 0.0 && r_norm > 0.0) {
                    trust = w_norm / r_norm;
                }

                // p = p - lr * trust * r
                pdata.sub_(r, at::Scalar(lr * trust));
                pw.commit();
            }
        }
    }

    LAMBOptions& options() { return options_; }
    const LAMBOptions& options() const { return options_; }

protected:
    std::unique_ptr<OptimizerParamState> create_param_state() const override {
        return std::make_unique<LAMBParamState>();
    }

private:
    LAMBOptions options_;
};

} // namespace optim
} // namespace torch
