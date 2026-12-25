#pragma once

#include "torch/nn/parameter.h"
#include "aten/src/ATen/ATen.h"
#include <cmath>
#include <memory>
#include <vector>

namespace torch {
namespace nn {
namespace utils {

using at::Tensor;

namespace detail {
inline std::vector<Parameter*> raw_parameters(const std::vector<std::shared_ptr<Parameter>>& params) {
    std::vector<Parameter*> raw;
    raw.reserve(params.size());
    for (const auto& p : params) raw.push_back(p.get());
    return raw;
}
}  // namespace detail

// Norm of all gradients taken as one vector; the gradients are scaled in place by
// max_norm / (norm + 1e-6) when that is below 1 (torch.nn.utils.clip_grad_norm_).
// A NaN/Inf norm reaches the gradients instead of being silently dropped.
inline double clip_grad_norm_(const std::vector<Parameter*>& params, double max_norm, double norm_type = 2.0) {
    const bool inf_norm = std::isinf(norm_type);
    double total = 0.0;
#ifdef PT_USE_CUDA
    // Device-side accumulation for CUDA grads: only a 4-byte scalar crosses
    // PCIe instead of every gradient tensor (~params-size per step).
    Tensor sumsq_dev;
#endif
    for (auto* param : params) {
        if (!param || !param->defined()) continue;
        Tensor grad = param->grad();
        if (!grad.defined()) continue;
#ifdef PT_USE_CUDA
        if (norm_type == 2.0 && at::cuda_ops::usable(grad) &&
            (!sumsq_dev.defined() || sumsq_dev.device() == grad.device())) {
            grad = grad.contiguous();
            const c10::cuda::CUDAGuard guard(grad.device().index());
            if (!sumsq_dev.defined()) {
                sumsq_dev = at::empty_cuda_like({1}, grad);
                at::cuda::launch_fill(sumsq_dev.mutable_data_ptr<float>(), 0.0f, 1, nullptr);
            }
            at::cuda::launch_sumsq_accumulate(
                grad.data_ptr<float>(), sumsq_dev.mutable_data_ptr<float>(), grad.numel(), nullptr);
            continue;
        }
        if (grad.is_cuda()) grad = at::to_cpu(grad);
#endif
        grad = grad.contiguous();
        const int64_t numel = grad.numel();
        PT_DISPATCH_FLOATING_TYPES(grad.dtype(), "clip_grad_norm_", [&] {
            const scalar_t* g = grad.data_ptr<scalar_t>();
            for (int64_t i = 0; i < numel; ++i) {
                const double a = std::abs(static_cast<double>(g[i]));
                if (inf_norm) {
                    if (a > total || std::isnan(a)) total = a;   // a > NaN is false: NaN stays
                } else {
                    total += norm_type == 2.0 ? a * a : std::pow(a, norm_type);
                }
            }
        });
    }
#ifdef PT_USE_CUDA
    if (sumsq_dev.defined()) total += static_cast<double>(at::to_cpu(sumsq_dev).data_ptr<float>()[0]);
#endif
    if (!inf_norm) total = norm_type == 2.0 ? std::sqrt(total) : std::pow(total, 1.0 / norm_type);

    const double clip_coef = max_norm / (total + 1e-6);
    if (!(clip_coef >= 1.0)) {
        for (auto* param : params) {
            if (param && param->defined() && param->grad().defined()) param->grad().mul_(at::Scalar(clip_coef));
        }
    }
    return total;
}

inline double clip_grad_norm_(const std::vector<std::shared_ptr<Parameter>>& params, double max_norm,
                              double norm_type = 2.0) {
    return clip_grad_norm_(detail::raw_parameters(params), max_norm, norm_type);
}

// Element-wise clamp of each gradient to [-clip_value, clip_value].
inline void clip_grad_value_(const std::vector<Parameter*>& params, double clip_value) {
    const double bound = std::abs(clip_value);
    for (auto* param : params) {
        if (!param || !param->defined()) continue;
        Tensor grad = param->grad();
        if (grad.defined()) grad.copy_(grad.clamp(at::Scalar(-bound), at::Scalar(bound)));
    }
}

inline void clip_grad_value_(const std::vector<std::shared_ptr<Parameter>>& params, double clip_value) {
    clip_grad_value_(detail::raw_parameters(params), clip_value);
}

} // namespace utils
} // namespace nn
} // namespace torch
