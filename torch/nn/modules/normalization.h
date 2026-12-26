#pragma once

#include "torch/csrc/autograd/functions/CuDNNBackward.h"
#include "torch/nn/module.h"
#include "torch/nn/modules/autograd_helpers.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/functions/ConvBackward.h"
#include <cmath>

#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#ifdef PT_USE_CUDNN
#include "aten/src/ATen/cudnn/CuDNN.h"
#endif
#endif

namespace torch {
namespace nn {

// ============================================================================
// Shared normalization kernels (CPU, float32) with autograd wiring.
// Audit A04: every normalization module used to read raw data_ptr of the input
// assuming a contiguous layout, and several wired no backward at all
// (BatchNorm1d, InstanceNorm2d, BatchNorm2d in eval mode, LayerNorm on CUDA).
// All modules now route through the functions below; CUDA inputs are computed
// on the host with graph-preserving device copies (detail::to_device_autograd).
// ============================================================================
namespace detail {

inline bool norm_needs_grad(const Tensor& input, const Tensor& w, const Tensor& b) {
    return torch::autograd::GradMode::is_enabled() &&
           (input.requires_grad() || (w.defined() && w.requires_grad()) ||
            (b.defined() && b.requires_grad()));
}

// Batch norm over x viewed as [N, C, S] (S = product of trailing dims).
// training_stats: use batch statistics (and update running stats if rm/rv given)
// otherwise normalise with running statistics.
inline Tensor batch_norm_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias,
                             Tensor* running_mean, Tensor* running_var,
                             bool training_stats, double momentum, double eps) {
    PT_CHECK_MSG(input.dim() >= 2, "BatchNorm: expected at least 2D input");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "BatchNorm: float32 input expected");
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    const int64_t S = N * C > 0 ? input.numel() / (N * C) : 0;
    PT_CHECK_MSG(!weight.defined() || weight.numel() == C, "BatchNorm: weight size mismatch");

    // 4D [N, C, S, 1] view for the shared backward node; reshape_autograd makes a
    // contiguous copy of a strided input and keeps the edge to `input`.
    Tensor x4 = torch::autograd::reshape_autograd(input, {N, C, S, 1});
    const float* xd = x4.data_ptr<float>();

    std::vector<float> mean(C, 0.0f), var(C, 0.0f);
    const int64_t count = N * S;
    if (training_stats) {
        at::native::detail::channel_stats(xd, N, C, S, mean.data(), var.data());
        if (running_mean && running_var && running_mean->defined() && running_var->defined()) {
            Tensor rm = running_mean->is_contiguous() ? *running_mean : running_mean->contiguous();
            Tensor rv = running_var->is_contiguous() ? *running_var : running_var->contiguous();
            float* rmd = rm.mutable_data_ptr<float>();
            float* rvd = rv.mutable_data_ptr<float>();
            const float mom = static_cast<float>(momentum);
            for (int64_t c = 0; c < C; ++c) {
                rmd[c] = (1.0f - mom) * rmd[c] + mom * mean[c];
                // PyTorch stores the UNbiased variance in running_var
                const float vu = count > 1 ? var[c] * static_cast<float>(count) / static_cast<float>(count - 1)
                                           : var[c];
                rvd[c] = (1.0f - mom) * rvd[c] + mom * vu;
            }
            if (!running_mean->is_contiguous()) running_mean->copy_(rm);
            if (!running_var->is_contiguous()) running_var->copy_(rv);
        }
    } else {
        PT_CHECK_MSG(running_mean && running_var && running_mean->defined() && running_var->defined(),
                     "BatchNorm: running statistics are required in eval mode");
        Tensor rm = running_mean->is_contiguous() ? *running_mean : running_mean->contiguous();
        Tensor rv = running_var->is_contiguous() ? *running_var : running_var->contiguous();
        for (int64_t c = 0; c < C; ++c) { mean[c] = rm.data_ptr<float>()[c]; var[c] = rv.data_ptr<float>()[c]; }
    }

    const bool need_grad = norm_needs_grad(input, weight, bias);

    if (!training_stats && need_grad) {
        // Eval mode is an affine map with constant statistics: compose it from
        // autograd ops so input / weight / bias gradients are exact.
        Tensor m4 = at::empty({1, C, 1, 1});
        Tensor is4 = at::empty({1, C, 1, 1});
        for (int64_t c = 0; c < C; ++c) {
            m4.mutable_data_ptr<float>()[c] = mean[c];
            is4.mutable_data_ptr<float>()[c] = 1.0f / std::sqrt(var[c] + static_cast<float>(eps));
        }
        namespace ag = torch::autograd;
        Tensor y = ag::mul_autograd(ag::sub_autograd(x4, m4), is4);
        if (weight.defined()) y = ag::mul_autograd(y, ag::reshape_autograd(weight, {1, C, 1, 1}));
        if (bias.defined()) y = ag::add_autograd(y, ag::reshape_autograd(bias, {1, C, 1, 1}));
        return ag::reshape_autograd(y, input.sizes());
    }

    Tensor out4 = at::empty({N, C, S, 1});
    float* od = out4.mutable_data_ptr<float>();
    Tensor wc = weight.defined() ? (weight.is_contiguous() ? weight : weight.contiguous()) : Tensor();
    Tensor bc = bias.defined() ? (bias.is_contiguous() ? bias : bias.contiguous()) : Tensor();
    const float* g = wc.defined() ? wc.data_ptr<float>() : nullptr;
    const float* be = bc.defined() ? bc.data_ptr<float>() : nullptr;
    at::native::detail::parallel_units(N * C, S, [&](int64_t begin, int64_t end) {
        for (int64_t u = begin; u < end; ++u) {
            const int64_t c = u % C;
            const float inv_std = 1.0f / std::sqrt(var[c] + static_cast<float>(eps));
            const float gg = g ? g[c] : 1.0f;
            const float bb = be ? be[c] : 0.0f;
            const float mm = mean[c];
            const float* p = xd + u * S;
            float* o = od + u * S;
            PT_IVDEP
            for (int64_t s = 0; s < S; ++s) o[s] = (p[s] - mm) * inv_std * gg + bb;
        }
    });

    if (need_grad) {
        auto grad_fn = std::make_shared<torch::autograd::BatchNorm2dBackward>(
            x4.detach(), weight.defined() ? weight.detach() : Tensor(), mean, var, eps, weight.defined());
        grad_fn->add_input_metadata(x4);
        if (weight.defined()) {
            grad_fn->add_input_metadata(weight);
            grad_fn->add_input_metadata(bias);
        }
        torch::autograd::set_grad_fn(out4, grad_fn);
        out4.set_requires_grad(true);
    }
    return torch::autograd::reshape_autograd(out4, input.sizes());
}

// Group norm over x viewed as [N, G, (C/G)*S]; affine per channel.
inline Tensor group_norm_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias,
                             int64_t num_groups, double eps) {
    PT_CHECK_MSG(input.dim() >= 2, "GroupNorm: expected at least 2D input");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "GroupNorm: float32 input expected");
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    PT_CHECK_MSG(num_groups > 0 && C % num_groups == 0, "GroupNorm: channels not divisible by groups");
    PT_CHECK_MSG(!weight.defined() || weight.numel() == C, "GroupNorm: weight size mismatch");
    const int64_t spatial = N * C > 0 ? input.numel() / (N * C) : 0;
    const int64_t cpg = C / num_groups;

    Tensor x = input.is_contiguous() ? input : input.contiguous();
    const float* in_data = x.data_ptr<float>();
    Tensor output = at::empty(x.sizes().vec());
    float* out_data = output.mutable_data_ptr<float>();
    Tensor wc = weight.defined() ? (weight.is_contiguous() ? weight : weight.contiguous()) : Tensor();
    Tensor bc = bias.defined() ? (bias.is_contiguous() ? bias : bias.contiguous()) : Tensor();
    const float* gamma = wc.defined() ? wc.data_ptr<float>() : nullptr;
    const float* beta = bc.defined() ? bc.data_ptr<float>() : nullptr;

    if (x.numel() > 0) {
        at::native::detail::run_norm({N * num_groups, cpg * spatial, /*span=*/spatial, /*sets=*/num_groups, eps},
                                     in_data, gamma, beta, out_data);
    }

    if (norm_needs_grad(input, weight, bias)) {
        auto grad_fn = std::make_shared<::torch::autograd::GroupNormBackward>(
            x.detach(), weight.defined() ? weight.detach() : Tensor(), num_groups, eps, weight.defined());
        grad_fn->add_input_metadata(input);
        if (weight.defined()) {
            grad_fn->add_input_metadata(weight);
            grad_fn->add_input_metadata(bias);
        }
        torch::autograd::set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }
    return output;
}

// Layer norm over the trailing `normalized_shape` dims.
inline Tensor layer_norm_cpu(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                             const Tensor& weight, const Tensor& bias, double eps) {
    const int64_t norm_dims = static_cast<int64_t>(normalized_shape.size());
    PT_CHECK_MSG(input.dim() >= norm_dims,
        "LayerNorm: input dim (", input.dim(), ") < normalized_shape dims (", norm_dims, ")");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "LayerNorm: float32 input expected");
    const int64_t batch_dims = input.dim() - norm_dims;
    int64_t norm_size = 1;
    for (int64_t i = 0; i < norm_dims; ++i) {
        PT_CHECK_MSG(input.size(batch_dims + i) == normalized_shape[i],
                     "LayerNorm: input trailing shape does not match normalized_shape");
        norm_size *= normalized_shape[i];
    }
    const int64_t batch_size = norm_size > 0 ? input.numel() / norm_size : 0;

    Tensor x = input.is_contiguous() ? input : input.contiguous();
    const float* in_data = x.data_ptr<float>();
    Tensor output = at::empty(x.sizes().vec());
    float* out_data = output.mutable_data_ptr<float>();
    Tensor wc = weight.defined() ? (weight.is_contiguous() ? weight : weight.contiguous()) : Tensor();
    Tensor bc = bias.defined() ? (bias.is_contiguous() ? bias : bias.contiguous()) : Tensor();
    const float* gamma = wc.defined() ? wc.data_ptr<float>() : nullptr;
    const float* beta = bc.defined() ? bc.data_ptr<float>() : nullptr;

    if (x.numel() > 0) {
        at::native::detail::run_norm({batch_size, norm_size, /*span=*/1, /*sets=*/1, eps}, in_data, gamma, beta, out_data);
    }

    if (norm_needs_grad(input, weight, bias)) {
        auto grad_fn = std::make_shared<::torch::autograd::LayerNormBackward>(
            x.detach(), weight.defined() ? weight.detach() : Tensor(), norm_size, eps,
            weight.defined(), normalized_shape);
        grad_fn->add_input_metadata(input);
        if (weight.defined()) {
            grad_fn->add_input_metadata(weight);
            grad_fn->add_input_metadata(bias);
        }
        torch::autograd::set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }
    return output;
}

#ifdef PT_CUDA_INDEXING
struct LayerNormCudaBackward : public torch::autograd::Node {
    LayerNormCudaBackward(const Tensor& x, const Tensor& w, const Tensor& mean, const Tensor& rstd, int64_t len)
        : x_(x), w_(w), mean_(mean), rstd_(rstd), len_(len) {}

    void release_saved_tensors() override { x_ = w_ = mean_ = rstd_ = Tensor(); }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        if (!grads[0].defined()) return {Tensor(), Tensor(), Tensor()};
        const Tensor g = at::to_cuda_like(grads[0], x_).contiguous();
        const c10::cuda::CUDAGuard guard(x_.device().index());
        const int64_t lines = x_.numel() / len_;
        const bool affine = w_.defined(), want_w = affine && should_compute_output(1);
        Tensor gx = at::empty_cuda_like(x_.sizes(), x_), g_hat = want_w ? at::empty_cuda_like(x_.sizes(), x_) : Tensor(), gw, gb;
        at::cuda::launch_layer_norm_backward(g.data_ptr<float>(), x_.data_ptr<float>(), affine ? w_.data_ptr<float>() : nullptr,
                                             mean_.data_ptr<float>(), rstd_.data_ptr<float>(), gx.mutable_data_ptr<float>(),
                                             want_w ? g_hat.mutable_data_ptr<float>() : nullptr, lines, len_, nullptr);
        if (want_w) gw = g_hat.view({lines, len_}).sum(0).view(w_.sizes().vec());
        if (affine && should_compute_output(2)) gb = g.view({lines, len_}).sum(0).view(w_.sizes().vec());
        return {gx, gw, gb};
    }

    std::string name() const override { return "LayerNormBackward"; }

private:
    Tensor x_, w_, mean_, rstd_;
    int64_t len_;
};

// False when no kernel fits; the caller then takes the host path, which also reports wrong shapes.
inline bool layer_norm_cuda(const Tensor& input, const std::vector<int64_t>& shape, const Tensor& w, const Tensor& b,
                            double eps, Tensor& out) {
    if (!at::cuda_ops::usable(input) || input.dim() < static_cast<int64_t>(shape.size())) return false;
    int64_t len = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (input.size(input.dim() - static_cast<int64_t>(shape.size() - i)) != shape[i]) return false;
        len *= shape[i];
    }
    if (w.defined() != b.defined() || (w.defined() && !at::cuda_ops::usable_any_shape(input, w, b))) return false;
    const c10::cuda::CUDAGuard guard(input.device().index());
    const Tensor x = input.contiguous().detach(), wc = w.defined() ? w.contiguous().detach() : Tensor();
    const Tensor bc = b.defined() ? b.contiguous().detach() : Tensor();
    const int64_t lines = x.numel() / len;
    Tensor y = at::empty_cuda_like(x.sizes(), x), mean = at::empty_cuda_like({lines}, x), rstd = at::empty_cuda_like({lines}, x);
    at::cuda::launch_layer_norm(x.data_ptr<float>(), wc.defined() ? wc.data_ptr<float>() : nullptr,
                                bc.defined() ? bc.data_ptr<float>() : nullptr, y.mutable_data_ptr<float>(),
                                mean.mutable_data_ptr<float>(), rstd.mutable_data_ptr<float>(), lines, len,
                                static_cast<float>(eps), nullptr);
    if (norm_needs_grad(input, w, b)) {
        auto grad_fn = std::make_shared<LayerNormCudaBackward>(x, wc, mean, rstd, len);
        grad_fn->add_input_metadata(input);
        if (w.defined()) {
            grad_fn->add_input_metadata(w);
            grad_fn->add_input_metadata(b);
        }
        torch::autograd::set_grad_fn(y, grad_fn);
        y.set_requires_grad(true);
    }
    out = y;
    return true;
}
#endif

#ifdef PT_USE_CUDA
inline Tensor host_copy(const Tensor& t) {
    return to_device_autograd(t, c10::Device(c10::DeviceType::CPU));
}
#endif

} // namespace detail

// ============================================================================
// BatchNorm1d
// ============================================================================
// Applies Batch Normalization over a 2D or 3D input
// Input: (N, C) or (N, C, L)
// y = (x - E[x]) / sqrt(Var[x] + eps) * gamma + beta

class BatchNorm1d : public Module {
public:
    explicit BatchNorm1d(
        int64_t num_features,
        double eps = 1e-5,
        double momentum = 0.1,
        bool affine = true,
        bool track_running_stats = true
    )
        : Module("BatchNorm1d")
        , num_features_(num_features)
        , eps_(eps)
        , momentum_(momentum)
        , affine_(affine)
        , track_running_stats_(track_running_stats)
    {
        if (affine_) {
            register_parameter("weight", Parameter(at::ones({num_features})));
            register_parameter("bias", Parameter(at::zeros({num_features})));
        }

        if (track_running_stats_) {
            register_buffer("running_mean", Buffer(at::zeros({num_features})));
            register_buffer("running_var", Buffer(at::ones({num_features})));
            register_buffer("num_batches_tracked", Buffer(at::zeros({})));
        }
    }

    Tensor forward(const Tensor& input) override {
        PT_CHECK_MSG(input.dim() == 2 || input.dim() == 3,
                     "BatchNorm1d: expected 2D or 3D input (N, C) / (N, C, L)");
        PT_CHECK_MSG(input.size(1) == num_features_, "BatchNorm1d: channel dimension mismatch");
        Tensor w = affine_ ? get_parameter("weight")->data() : Tensor();
        Tensor b = affine_ ? get_parameter("bias")->data() : Tensor();
        const bool use_batch_stats = is_training() || !track_running_stats_;
        Buffer* rm = track_running_stats_ ? get_buffer("running_mean") : nullptr;
        Buffer* rv = track_running_stats_ ? get_buffer("running_var") : nullptr;
        if (track_running_stats_ && is_training()) {
            Buffer* nb = get_buffer("num_batches_tracked");
            if (nb && nb->defined()) {
                Tensor t = nb->data().is_cpu() ? nb->data() : detail::copy_to_device(nb->data(), c10::Device(c10::DeviceType::CPU));
                t.mutable_data_ptr<float>()[0] += 1.0f;
                if (!nb->data().is_cpu()) nb->set_data(detail::copy_to_device(t, nb->data().device()));
            }
        }
        return run(input, w, b, rm, rv, use_batch_stats);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << num_features_ << ", eps=" << eps_ << ", momentum=" << momentum_;
        if (!affine_) ss << ", affine=False";
        if (!track_running_stats_) ss << ", track_running_stats=False";
        return ss.str();
    }

    double eps() const { return eps_; }
    int64_t num_features() const { return num_features_; }

private:
    Tensor run(const Tensor& input, const Tensor& w, const Tensor& b,
               Buffer* rm_buf, Buffer* rv_buf, bool use_batch_stats) {
        const bool update = use_batch_stats && is_training() && rm_buf && rv_buf;
#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            const c10::Device host(c10::DeviceType::CPU);
            Tensor rm = rm_buf ? detail::copy_to_device(rm_buf->data(), host) : Tensor();
            Tensor rv = rv_buf ? detail::copy_to_device(rv_buf->data(), host) : Tensor();
            Tensor y = detail::batch_norm_cpu(detail::host_copy(input), detail::host_copy(w), detail::host_copy(b),
                                              rm_buf ? &rm : nullptr, rv_buf ? &rv : nullptr,
                                              use_batch_stats, momentum_, eps_);
            if (update) {
                rm_buf->set_data(detail::copy_to_device(rm, rm_buf->data().device()));
                rv_buf->set_data(detail::copy_to_device(rv, rv_buf->data().device()));
            }
            return detail::to_device_autograd(y, input.device());
        }
#endif
        Tensor* rm = (rm_buf && (update || !use_batch_stats)) ? &rm_buf->data() : nullptr;
        Tensor* rv = (rv_buf && (update || !use_batch_stats)) ? &rv_buf->data() : nullptr;
        return detail::batch_norm_cpu(input, w, b, rm, rv, use_batch_stats, momentum_, eps_);
    }

    int64_t num_features_;
    double eps_;
    double momentum_;
    bool affine_;
    bool track_running_stats_;
};

// ============================================================================
// BatchNorm2d
// ============================================================================

class BatchNorm2d : public Module {
public:
    explicit BatchNorm2d(
        int64_t num_features,
        double eps = 1e-5,
        double momentum = 0.1,
        bool affine = true,
        bool track_running_stats = true
    )
        : Module("BatchNorm2d")
        , num_features_(num_features)
        , eps_(eps)
        , momentum_(momentum)
        , affine_(affine)
        , track_running_stats_(track_running_stats)
    {
        if (affine_) {
            register_parameter("weight", Parameter(at::ones({num_features})));
            register_parameter("bias", Parameter(at::zeros({num_features})));
        }

        if (track_running_stats_) {
            register_buffer("running_mean", Buffer(at::zeros({num_features})));
            register_buffer("running_var", Buffer(at::ones({num_features})));
        }
    }

    Tensor forward(const Tensor& input) override {
        PT_CHECK_MSG(input.dim() == 4, "BatchNorm2d: expected 4D input (N, C, H, W)");
        PT_CHECK_MSG(input.size(1) == num_features_, "BatchNorm2d: channel dimension mismatch");
        Tensor w = affine_ ? get_parameter("weight")->data() : Tensor();
        Tensor b = affine_ ? get_parameter("bias")->data() : Tensor();
        const bool use_batch_stats = is_training() || !track_running_stats_;
        Buffer* rm_buf = track_running_stats_ ? get_buffer("running_mean") : nullptr;
        Buffer* rv_buf = track_running_stats_ ? get_buffer("running_var") : nullptr;
        const bool update = use_batch_stats && is_training() && rm_buf && rv_buf;
#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            // Native CUDA / cuDNN kernels are forward-only here (their backward is not
            // wired): use them only when no gradient is required.
            if (!detail::norm_needs_grad(input, w, b) && track_running_stats_) {
                Tensor gamma = affine_ ? w : at::ones({num_features_});
                Tensor beta = affine_ ? b : at::zeros({num_features_});
                gamma = at::to_cuda_like(gamma, input);
                beta = at::to_cuda_like(beta, input);
                Tensor rm = at::to_cuda_like(rm_buf->data(), input);
                Tensor rv = at::to_cuda_like(rv_buf->data(), input);
#ifdef PT_USE_CUDNN
                if (input.dtype() == c10::ScalarType::Float) {
                    if (is_training()) {
                        auto [out, save_mean, save_var] = at::cudnn::cudnn_batch_norm_forward_training(
                            input, gamma, beta, rm, rv, momentum_, eps_);
                        return out;
                    } else {
                        return at::cudnn::cudnn_batch_norm_forward_inference(
                            input, gamma, beta, rm, rv, eps_);
                    }
                }
#endif
                if (!is_training() && at::cuda_ops::usable(input)) {
                    return at::cuda_ops::batch_norm2d_forward(
                        input, gamma, beta, rm, rv, static_cast<float>(eps_));
                }
            }
#ifdef PT_USE_CUDNN
            const auto here = [&](const Tensor& t) {
                return t.is_cuda() && t.device() == input.device() && t.dtype() == c10::ScalarType::Float;
            };
            if (update && here(input) && input.dim() == 4 && input.size(1) == num_features_ && input.numel() > num_features_ &&
                eps_ >= 1e-5 && here(rm_buf->data()) && here(rv_buf->data()) && (!affine_ || (here(w) && here(b)))) {
                const Tensor x = input.contiguous().detach();
                const Tensor gamma = affine_ ? w.contiguous().detach() : at::to_cuda_like(at::ones({num_features_}), input);
                const Tensor beta = affine_ ? b.contiguous().detach() : at::to_cuda_like(at::zeros({num_features_}), input);
                const c10::cuda::CUDAGuard guard(input.device().index());
                Tensor rm = rm_buf->data(), rv = rv_buf->data();
                auto [y, mean, inv_var] = at::cudnn::cudnn_batch_norm_forward_training(x, gamma, beta, rm, rv, momentum_, eps_);
                return torch::autograd::attach_cudnn_node(
                    y, std::make_shared<torch::autograd::CudnnBatchNorm2dBackward>(x, gamma, mean, inv_var, eps_, affine_),
                    {input, affine_ ? w : Tensor(), affine_ ? b : Tensor()});
            }
#endif
            // Other dtypes, or no cuDNN: host computation with a
            // graph-preserving bounce; running statistics are written back.
            const c10::Device host(c10::DeviceType::CPU);
            Tensor rm = rm_buf ? detail::copy_to_device(rm_buf->data(), host) : Tensor();
            Tensor rv = rv_buf ? detail::copy_to_device(rv_buf->data(), host) : Tensor();
            Tensor y = detail::batch_norm_cpu(detail::host_copy(input), detail::host_copy(w), detail::host_copy(b),
                                              rm_buf ? &rm : nullptr, rv_buf ? &rv : nullptr,
                                              use_batch_stats, momentum_, eps_);
            if (update) {
                rm_buf->set_data(detail::copy_to_device(rm, rm_buf->data().device()));
                rv_buf->set_data(detail::copy_to_device(rv, rv_buf->data().device()));
            }
            return detail::to_device_autograd(y, input.device());
        }
#endif
        Tensor* rm = (rm_buf && (update || !use_batch_stats)) ? &rm_buf->data() : nullptr;
        Tensor* rv = (rv_buf && (update || !use_batch_stats)) ? &rv_buf->data() : nullptr;
        return detail::batch_norm_cpu(input, w, b, rm, rv, use_batch_stats, momentum_, eps_);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << num_features_ << ", eps=" << eps_ << ", momentum=" << momentum_;
        return ss.str();
    }

    // Accessors (ONNX export)
    int64_t num_features() const { return num_features_; }
    double eps() const { return eps_; }
    double momentum() const { return momentum_; }
    bool affine() const { return affine_; }
    bool track_running_stats() const { return track_running_stats_; }

private:
    int64_t num_features_;
    double eps_;
    double momentum_;
    bool affine_;
    bool track_running_stats_;
};

// ============================================================================
// LayerNorm
// ============================================================================
// Applies Layer Normalization
// y = (x - E[x]) / sqrt(Var[x] + eps) * gamma + beta
// Normalization is applied across the last D dimensions

class LayerNorm : public Module {
public:
    LayerNorm(
        std::vector<int64_t> normalized_shape,
        double eps = 1e-5,
        bool elementwise_affine = true
    )
        : Module("LayerNorm")
        , normalized_shape_(std::move(normalized_shape))
        , eps_(eps)
        , elementwise_affine_(elementwise_affine)
    {
        if (elementwise_affine_) {
            register_parameter("weight", Parameter(at::ones(normalized_shape_)));
            register_parameter("bias", Parameter(at::zeros(normalized_shape_)));
        }
    }

    Tensor forward(const Tensor& input) override {
        Tensor w = elementwise_affine_ ? get_parameter("weight")->data() : Tensor();
        Tensor b = elementwise_affine_ ? get_parameter("bias")->data() : Tensor();
#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
#ifdef PT_CUDA_INDEXING
            if (Tensor y; detail::layer_norm_cuda(input, normalized_shape_, w, b, eps_, y)) return y;
#endif
            // R04: other dtypes go through the host. The host bounce used to return
            // at::to_cuda(output) BEFORE any autograd wiring, so input / weight /
            // bias never received gradients on CUDA. The copies are now
            // differentiable and the CPU kernel wires LayerNormBackward.
            Tensor y = detail::layer_norm_cpu(detail::host_copy(input), normalized_shape_,
                                              detail::host_copy(w), detail::host_copy(b), eps_);
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return detail::layer_norm_cpu(input, normalized_shape_, w, b, eps_);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << "[";
        for (size_t i = 0; i < normalized_shape_.size(); ++i) {
            if (i > 0) ss << ", ";
            ss << normalized_shape_[i];
        }
        ss << "], eps=" << eps_;
        if (!elementwise_affine_) ss << ", elementwise_affine=False";
        return ss.str();
    }

    const std::vector<int64_t>& normalized_shape() const { return normalized_shape_; }
    double eps() const { return eps_; }

private:
    std::vector<int64_t> normalized_shape_;
    double eps_;
    bool elementwise_affine_;
};

// ============================================================================
// GroupNorm
// ============================================================================
// Applies Group Normalization
// Divides channels into groups and normalizes within each group

class GroupNorm : public Module {
public:
    GroupNorm(
        int64_t num_groups,
        int64_t num_channels,
        double eps = 1e-5,
        bool affine = true
    )
        : Module("GroupNorm")
        , num_groups_(num_groups)
        , num_channels_(num_channels)
        , eps_(eps)
        , affine_(affine)
    {
        if (num_channels % num_groups != 0) {
            throw std::runtime_error("num_channels must be divisible by num_groups");
        }

        if (affine_) {
            register_parameter("weight", Parameter(at::ones({num_channels})));
            register_parameter("bias", Parameter(at::zeros({num_channels})));
        }
    }

    Tensor forward(const Tensor& input) override {
        PT_CHECK_MSG(input.dim() >= 2 && input.size(1) == num_channels_,
                     "GroupNorm: expected input (N, C, *) with C == num_channels");
        Tensor w = affine_ ? get_parameter("weight")->data() : Tensor();
        Tensor b = affine_ ? get_parameter("bias")->data() : Tensor();
#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            Tensor y = detail::group_norm_cpu(detail::host_copy(input), detail::host_copy(w),
                                              detail::host_copy(b), num_groups_, eps_);
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return detail::group_norm_cpu(input, w, b, num_groups_, eps_);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << num_groups_ << ", " << num_channels_ << ", eps=" << eps_;
        if (!affine_) ss << ", affine=False";
        return ss.str();
    }

private:
    int64_t num_groups_;
    int64_t num_channels_;
    double eps_;
    bool affine_;
};

// ============================================================================
// InstanceNorm2d
// ============================================================================
// Instance Normalization - normalizes each channel of each sample independently
// (= GroupNorm with one group per channel). Running statistics are not
// implemented: track_running_stats=true is refused instead of being ignored.

class InstanceNorm2d : public Module {
public:
    explicit InstanceNorm2d(
        int64_t num_features,
        double eps = 1e-5,
        double momentum = 0.1,
        bool affine = false,
        bool track_running_stats = false
    )
        : Module("InstanceNorm2d")
        , num_features_(num_features)
        , eps_(eps)
        , affine_(affine)
    {
        (void)momentum;
        PT_CHECK_MSG(!track_running_stats,
                     "InstanceNorm2d: track_running_stats=true is not supported");
        if (affine_) {
            register_parameter("weight", Parameter(at::ones({num_features})));
            register_parameter("bias", Parameter(at::zeros({num_features})));
        }
    }

    Tensor forward(const Tensor& input) override {
        PT_CHECK_MSG(input.dim() == 4 && input.size(1) == num_features_,
                     "InstanceNorm2d: expected input (N, C, H, W) with C == num_features");
        Tensor w = affine_ ? get_parameter("weight")->data() : Tensor();
        Tensor b = affine_ ? get_parameter("bias")->data() : Tensor();
#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            Tensor y = detail::group_norm_cpu(detail::host_copy(input), detail::host_copy(w),
                                              detail::host_copy(b), num_features_, eps_);
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return detail::group_norm_cpu(input, w, b, num_features_, eps_);
    }

private:
    int64_t num_features_;
    double eps_;
    bool affine_;
};

} // namespace nn
} // namespace torch
