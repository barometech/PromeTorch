#pragma once

#include "torch/csrc/autograd/functions/CuDNNBackward.h"
#include "torch/nn/module.h"
#include "torch/nn/init.h"
#include "torch/amp/autocast.h"
#include "torch/amp/autocast_policy.h"
#include "aten/src/ATen/native/cpu/PromeBLAS.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/functions/ConvBackward.h"
#include "torch/nn/modules/autograd_helpers.h"
#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#ifdef PT_USE_CUDNN
#include "aten/src/ATen/cudnn/CuDNN.h"
#endif
#endif
#include <array>
#include <iostream>
#include <cmath>
#include <tuple>
#include <vector>

namespace torch {
namespace nn {

// ============================================================================
// Convolution Utilities
// ============================================================================

// Helper to expand single value to tuple
template<size_t N>
std::array<int64_t, N> expand_to_tuple(int64_t value) {
    std::array<int64_t, N> result;
    result.fill(value);
    return result;
}

template<size_t N>
std::array<int64_t, N> expand_to_tuple(const std::vector<int64_t>& values) {
    std::array<int64_t, N> result;
    if (values.size() == 1) {
        result.fill(values[0]);
    } else {
        for (size_t i = 0; i < N && i < values.size(); ++i) {
            result[i] = values[i];
        }
    }
    return result;
}

// Padding mode
enum class PaddingMode {
    Zeros,
    Reflect,
    Replicate,
    Circular
};

namespace detail {

inline bool conv_needs_grad(const Tensor& x, const Tensor& w, const Tensor& b) {
    return torch::autograd::GradMode::is_enabled() &&
           (x.requires_grad() || w.requires_grad() || (b.defined() && b.requires_grad()));
}

// Convolution of a batch on the CPU, any number (1..3) of trailing dimensions. Shared by Conv1d,
// Conv2d and Conv3d; attaches ConvBackward to input / weight / bias.
template <size_t D>
inline Tensor conv_cpu(const char* op, const Tensor& input, const Tensor& weight, const Tensor& bias,
                       int64_t in_channels, int64_t out_channels, int64_t groups,
                       const std::array<int64_t, D>& k, const std::array<int64_t, D>& st,
                       const std::array<int64_t, D>& pad, const std::array<int64_t, D>& dil) {
    PT_CHECK_MSG(input.dim() == static_cast<int64_t>(D) + 2 && input.size(1) == in_channels, op, ": expected input [N, ",
                 in_channels, ", ...] with ", D, " spatial dimensions");
    PT_CHECK_MSG(input.dtype() == weight.dtype() && (!bias.defined() || bias.dtype() == weight.dtype()),
                 op, ": input type (", c10::toString(input.dtype()), ") and weight type (",
                 c10::toString(weight.dtype()), ") should be the same");
    if (at::detail::ReducedScan::is_reduced(weight)) {   // computed in Float, rounded once
        auto wide = [](const Tensor& t) {
            return t.defined() ? torch::autograd::to_autograd(t, c10::ScalarType::Float) : t;
        };
        return torch::autograd::to_autograd(
            conv_cpu<D>(op, wide(input), wide(weight), wide(bias), in_channels, out_channels, groups, k, st, pad, dil),
            weight.dtype());
    }
    PT_CHECK_MSG(weight.dtype() == c10::ScalarType::Float, op, " (CPU): floating-point weight up to float32 expected, got ",
                 c10::toString(weight.dtype()));
    Tensor inp = input.is_contiguous() ? input : input.contiguous();
    Tensor w = weight.is_contiguous() ? weight : weight.contiguous();
    at::native::detail::ConvShape shape;
    shape.n = inp.size(0);
    shape.groups = groups;
    shape.xc = in_channels;
    shape.yc = out_channels;
    std::vector<int64_t> out_size{shape.n, out_channels};
    for (size_t i = 0; i < D; ++i) {
        const size_t at = 3 - D + i;
        shape.x[at] = inp.size(static_cast<int64_t>(i) + 2);
        shape.k[at] = k[i]; shape.s[at] = st[i]; shape.p[at] = pad[i]; shape.d[at] = dil[i];
        const int64_t room = shape.x[at] + 2 * pad[i] - dil[i] * (k[i] - 1) - 1;
        PT_CHECK_MSG(room >= 0, op, ": output size is not positive (input too small for the kernel)");
        shape.y[at] = room / st[i] + 1;
        out_size.push_back(shape.y[at]);
    }

    Tensor output = at::empty(out_size);
    const Tensor b = bias.defined() ? bias.contiguous() : Tensor();
    at::native::detail::conv_forward(shape, inp.data_ptr<float>(), w.data_ptr<float>(),
                                     b.defined() ? b.data_ptr<float>() : nullptr, output.mutable_data_ptr<float>());
    // Preserve the input memory format (channels_last in -> channels_last out).
    if (D == 2 && input.is_contiguous(c10::MemoryFormat::ChannelsLast) && !input.is_contiguous()) {
        output = at::native::contiguous(output, c10::MemoryFormat::ChannelsLast);
    }
    // Wire autograd on the tensor that is actually returned.
    if (conv_needs_grad(input, weight, bias)) {
        auto grad_fn = std::make_shared<torch::autograd::ConvBackward>(
            D == 1 ? "Conv1dBackward" : D == 2 ? "Conv2dBackward" : "Conv3dBackward",
            inp.detach(), w.detach(), bias.defined(), shape, /*transposed=*/false);
        grad_fn->add_input_metadata(input);
        grad_fn->add_input_metadata(weight);
        if (bias.defined()) grad_fn->add_input_metadata(bias);
        torch::autograd::set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }
    return output;
}

#ifdef PT_USE_CUDA
inline Tensor conv_host(const Tensor& t) {
    return to_device_autograd(t, c10::Device(c10::DeviceType::CPU));
}
#endif

} // namespace detail

// ============================================================================
// Conv1d
// ============================================================================
// Applies a 1D convolution over an input signal.
// Input: (N, C_in, L)
// Output: (N, C_out, L_out)
// where L_out = floor((L + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1)

class Conv1d : public Module {
public:
    Conv1d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t dilation = 1,
        int64_t groups = 1,
        bool bias = true,
        PaddingMode padding_mode = PaddingMode::Zeros
    )
        : Module("Conv1d")
        , in_channels_(in_channels)
        , out_channels_(out_channels)
        , kernel_size_(kernel_size)
        , stride_(stride)
        , padding_(padding)
        , dilation_(dilation)
        , groups_(groups)
        , has_bias_(bias)
        , padding_mode_(padding_mode)
    {
        if (in_channels % groups != 0) {
            throw std::runtime_error("in_channels must be divisible by groups");
        }
        if (out_channels % groups != 0) {
            throw std::runtime_error("out_channels must be divisible by groups");
        }

        // Weight shape: [out_channels, in_channels/groups, kernel_size]
        Tensor weight = at::empty({out_channels, in_channels / groups, kernel_size});
        register_parameter("weight", Parameter(weight));

        if (has_bias_) {
            Tensor bias_tensor = at::empty({out_channels});
            register_parameter("bias", Parameter(bias_tensor));
        }

        reset_parameters();
    }

    void reset_parameters() override {
        auto* weight = get_parameter("weight");
        if (weight && weight->defined()) {
            init::kaiming_uniform_(weight->data(), std::sqrt(5.0));
        }

        if (has_bias_) {
            auto* bias = get_parameter("bias");
            if (bias && bias->defined()) {
                auto [fan_in, _] = init::calculate_fan_in_and_fan_out(get_parameter("weight")->data());
                double bound = 1.0 / std::sqrt(static_cast<double>(fan_in));
                init::uniform_(bias->data(), -bound, bound);
            }
        }
    }

    Tensor forward(const Tensor& input) override {
        // Input: [N, C_in, L]  Weight: [C_out, C_in/groups, K]
        PT_CHECK_MSG(input.dim() == 3 && input.size(1) == in_channels_,
                     "Conv1d: expected input [N, ", in_channels_, ", L]");
        PT_CHECK_MSG(padding_mode_ == PaddingMode::Zeros,
                     "Conv1d: only padding_mode=Zeros is implemented");
        Tensor W = get_parameter("weight")->data();
        Tensor b = has_bias_ ? get_parameter("bias")->data() : Tensor();
#ifdef PT_USE_CUDA
        if (input.is_cuda() || W.is_cuda()) {
            Tensor y = forward_cpu(detail::conv_host(input), detail::conv_host(W), detail::conv_host(b));
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return forward_cpu(input, W, b);
    }

private:
    Tensor forward_cpu(const Tensor& input, const Tensor& W, const Tensor& b) {
        using Dims = std::array<int64_t, 1>;
        return detail::conv_cpu("conv1d", input, W, b, in_channels_, out_channels_, groups_, Dims{kernel_size_},
                                Dims{stride_}, Dims{padding_}, Dims{dilation_});
    }

public:
    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << in_channels_ << ", " << out_channels_
           << ", kernel_size=" << kernel_size_
           << ", stride=" << stride_;
        if (padding_ != 0) ss << ", padding=" << padding_;
        if (dilation_ != 1) ss << ", dilation=" << dilation_;
        if (groups_ != 1) ss << ", groups=" << groups_;
        if (!has_bias_) ss << ", bias=False";
        return ss.str();
    }

private:
    int64_t in_channels_;
    int64_t out_channels_;
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
    int64_t groups_;
    bool has_bias_;
    PaddingMode padding_mode_;
};

// ============================================================================
// Conv2d
// ============================================================================
// Applies a 2D convolution over an input signal.
// Input: (N, C_in, H, W)
// Output: (N, C_out, H_out, W_out)

class Conv2d : public Module {
public:
    Conv2d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t dilation = 1,
        int64_t groups = 1,
        bool bias = true,
        PaddingMode padding_mode = PaddingMode::Zeros
    )
        : Conv2d(in_channels, out_channels,
                 {kernel_size, kernel_size},
                 {stride, stride},
                 {padding, padding},
                 {dilation, dilation},
                 groups, bias, padding_mode) {}

    Conv2d(
        int64_t in_channels,
        int64_t out_channels,
        std::array<int64_t, 2> kernel_size,
        std::array<int64_t, 2> stride = {1, 1},
        std::array<int64_t, 2> padding = {0, 0},
        std::array<int64_t, 2> dilation = {1, 1},
        int64_t groups = 1,
        bool bias = true,
        PaddingMode padding_mode = PaddingMode::Zeros
    )
        : Module("Conv2d")
        , in_channels_(in_channels)
        , out_channels_(out_channels)
        , kernel_size_(kernel_size)
        , stride_(stride)
        , padding_(padding)
        , dilation_(dilation)
        , groups_(groups)
        , has_bias_(bias)
        , padding_mode_(padding_mode)
    {
        if (in_channels % groups != 0) {
            throw std::runtime_error("in_channels must be divisible by groups");
        }
        if (out_channels % groups != 0) {
            throw std::runtime_error("out_channels must be divisible by groups");
        }

        // Weight shape: [out_channels, in_channels/groups, kH, kW]
        Tensor weight = at::empty({out_channels, in_channels / groups, kernel_size[0], kernel_size[1]});
        register_parameter("weight", Parameter(weight));

        if (has_bias_) {
            Tensor bias_tensor = at::empty({out_channels});
            register_parameter("bias", Parameter(bias_tensor));
        }

        reset_parameters();
    }

    void reset_parameters() override {
        auto* weight = get_parameter("weight");
        if (weight && weight->defined()) {
            init::kaiming_uniform_(weight->data(), std::sqrt(5.0));
        }

        if (has_bias_) {
            auto* bias = get_parameter("bias");
            if (bias && bias->defined()) {
                auto [fan_in, _] = init::calculate_fan_in_and_fan_out(get_parameter("weight")->data());
                double bound = 1.0 / std::sqrt(static_cast<double>(fan_in));
                init::uniform_(bias->data(), -bound, bound);
            }
        }
    }

    Tensor forward(const Tensor& input_orig) override {
        // Input: [N, C_in, H, W]
        auto* weight_param = get_parameter("weight");
        Tensor W_orig = weight_param->data();

        // ================================================================
        // Autocast preamble: AMP dispatch boundary
        // ================================================================
        // If an AutocastGuard is active on this device AND the policy table
        // maps "conv2d" -> FP16, cast input + weight + bias to the autocast
        // dtype before entering the forward body.  Uses `to_autograd` so
        // backward flows through ToBackward nodes to the FP32 master weights.
        //
        // When autocast is off or policy is Unchanged, the original tensors
        // pass through by reference — zero overhead on the hot path.
        Tensor input_cast;
        Tensor W_cast;
        Tensor bias_cast;
        const Tensor* input_p = &input_orig;
        const Tensor* W_p = &W_orig;
        // bias tensor obtained lazily per-branch below; track the effective
        // one here so CUDA / CPU paths can share the cast result.
        bool bias_overridden = false;

        if (torch::amp::is_autocast_enabled(input_orig.device().type()) &&
            torch::amp::policy_for("conv2d") == torch::amp::CastPolicy::FP16)
        {
            auto target = torch::amp::get_autocast_dtype(input_orig.device().type());
            // Every floating-point argument is cast on its own (PyTorch autocast
            // semantics) — see Linear::forward.
            if (c10::isFloatingType(input_orig.dtype()) &&
                input_orig.dtype() != target)
            {
                input_cast = torch::autograd::to_autograd(input_orig, target);
                input_p = &input_cast;
            }
            if (c10::isFloatingType(W_orig.dtype()) && W_orig.dtype() != target) {
                W_cast = torch::autograd::to_autograd(W_orig, target);
                W_p    = &W_cast;
            }
            if (has_bias_) {
                auto* bias_param = get_parameter("bias");
                if (c10::isFloatingType(bias_param->data().dtype()) &&
                    bias_param->data().dtype() != target) {
                    bias_cast = torch::autograd::to_autograd(
                        bias_param->data(), target);
                    bias_overridden = true;
                }
            }
        }

        const Tensor& input = *input_p;
        const Tensor& W     = *W_p;
        PT_CHECK_MSG(input.dim() == 4 && input.size(1) == in_channels_,
                     "Conv2d: expected input [N, ", in_channels_, ", H, W]");
        PT_CHECK_MSG(padding_mode_ == PaddingMode::Zeros,
                     "Conv2d: only padding_mode=Zeros is implemented");
        Tensor bias_tensor;
        if (has_bias_) {
            bias_tensor = bias_overridden ? bias_cast : get_parameter("bias")->data();
        }

#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            if (!detail::conv_needs_grad(input, W, bias_tensor)) {
                // Inference: native CUDA / cuDNN forward (bias added post-hoc).
#ifdef PT_USE_CUDNN
                if (input.dtype() == c10::ScalarType::Float) {
                    Tensor out = at::cudnn::cudnn_convolution_forward(
                        input, W,
                        padding_[0], padding_[1],
                        stride_[0], stride_[1],
                        dilation_[0], dilation_[1],
                        groups_);
                    if (has_bias_ && bias_tensor.defined()) {
                        Tensor bias_reshaped = bias_tensor.view({1, bias_tensor.size(0), 1, 1});
                        out = out.add(bias_reshaped);
                    }
                    return out;
                }
#endif
                if (at::cuda_ops::usable(input)) return at::cuda_ops::conv2d_forward(
                    input, W, bias_tensor,
                    static_cast<int>(stride_[0]), static_cast<int>(stride_[1]),
                    static_cast<int>(padding_[0]), static_cast<int>(padding_[1]),
                    static_cast<int>(dilation_[0]), static_cast<int>(dilation_[1]),
                    static_cast<int>(groups_)
                );
            }
#ifdef PT_USE_CUDNN
            const auto room = [&](int i) {
                return input.size(i + 2) + 2 * padding_[i] - dilation_[i] * (kernel_size_[i] - 1) - 1;
            };
            if (input.dtype() == c10::ScalarType::Float && W.dtype() == input.dtype() && W.device() == input.device() &&
                input.numel() > 0 && room(0) >= 0 && room(1) >= 0) {
                const Tensor x = input.contiguous().detach(), w = W.contiguous().detach();
                const c10::cuda::CUDAGuard guard(input.device().index());
                Tensor y = at::cudnn::cudnn_convolution_forward(x, w, padding_[0], padding_[1], stride_[0], stride_[1],
                                                                dilation_[0], dilation_[1], groups_);
                if (bias_tensor.defined()) y = y.add(bias_tensor.detach().view({1, out_channels_, 1, 1}));
                return torch::autograd::attach_cudnn_node(
                    y.detach(), std::make_shared<torch::autograd::CudnnConv2dBackward>(x, w, stride_, padding_, dilation_, groups_),
                    {input, W, bias_tensor});
            }
#endif
            // Other dtypes, or no cuDNN: compute on the host with graph-preserving copies.
            Tensor y = detail::conv_cpu("conv2d", detail::conv_host(input), detail::conv_host(W),
                                        detail::conv_host(bias_tensor), in_channels_, out_channels_,
                                        groups_, kernel_size_, stride_, padding_, dilation_);
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return detail::conv_cpu("conv2d", input, W, bias_tensor, in_channels_, out_channels_, groups_,
                                kernel_size_, stride_, padding_, dilation_);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << in_channels_ << ", " << out_channels_
           << ", kernel_size=(" << kernel_size_[0] << ", " << kernel_size_[1] << ")"
           << ", stride=(" << stride_[0] << ", " << stride_[1] << ")";
        if (padding_[0] != 0 || padding_[1] != 0) {
            ss << ", padding=(" << padding_[0] << ", " << padding_[1] << ")";
        }
        if (dilation_[0] != 1 || dilation_[1] != 1) {
            ss << ", dilation=(" << dilation_[0] << ", " << dilation_[1] << ")";
        }
        if (groups_ != 1) ss << ", groups=" << groups_;
        if (!has_bias_) ss << ", bias=False";
        return ss.str();
    }

    // Accessors (used by ONNX export and other introspection tools)
    int64_t in_channels() const { return in_channels_; }
    int64_t out_channels() const { return out_channels_; }
    const std::array<int64_t, 2>& kernel_size() const { return kernel_size_; }
    const std::array<int64_t, 2>& stride() const { return stride_; }
    const std::array<int64_t, 2>& padding() const { return padding_; }
    const std::array<int64_t, 2>& dilation() const { return dilation_; }
    int64_t groups() const { return groups_; }
    bool has_bias() const { return has_bias_; }

private:
    int64_t in_channels_;
    int64_t out_channels_;
    std::array<int64_t, 2> kernel_size_;
    std::array<int64_t, 2> stride_;
    std::array<int64_t, 2> padding_;
    std::array<int64_t, 2> dilation_;
    int64_t groups_;
    bool has_bias_;
    PaddingMode padding_mode_;
};

// ============================================================================
// Conv3d
// ============================================================================
// Applies a 3D convolution over an input signal.
// Input: (N, C_in, D, H, W)
// Output: (N, C_out, D_out, H_out, W_out)

class Conv3d : public Module {
public:
    Conv3d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t dilation = 1,
        int64_t groups = 1,
        bool bias = true
    )
        : Module("Conv3d")
        , in_channels_(in_channels)
        , out_channels_(out_channels)
        , kernel_size_({kernel_size, kernel_size, kernel_size})
        , stride_({stride, stride, stride})
        , padding_({padding, padding, padding})
        , dilation_({dilation, dilation, dilation})
        , groups_(groups)
        , has_bias_(bias)
    {
        if (groups <= 0 || in_channels % groups != 0 || out_channels % groups != 0) {
            throw std::runtime_error("Conv3d: in_channels and out_channels must be divisible by groups");
        }
        // Weight shape: [out_channels, in_channels/groups, kD, kH, kW]
        Tensor weight = at::empty({out_channels, in_channels / groups, kernel_size, kernel_size, kernel_size});
        register_parameter("weight", Parameter(weight));

        if (has_bias_) {
            Tensor bias_tensor = at::empty({out_channels});
            register_parameter("bias", Parameter(bias_tensor));
        }

        reset_parameters();
    }

    void reset_parameters() override {
        auto* weight = get_parameter("weight");
        if (weight && weight->defined()) {
            init::kaiming_uniform_(weight->data(), std::sqrt(5.0));
        }

        if (has_bias_) {
            auto* bias = get_parameter("bias");
            if (bias && bias->defined()) {
                auto [fan_in, _] = init::calculate_fan_in_and_fan_out(get_parameter("weight")->data());
                double bound = 1.0 / std::sqrt(static_cast<double>(fan_in));
                init::uniform_(bias->data(), -bound, bound);
            }
        }
    }

    Tensor forward(const Tensor& input) override {
        PT_CHECK_MSG(input.dim() == 5, "Conv3d: input must be 5D [N, C, D, H, W]");
        PT_CHECK_MSG(input.size(1) == in_channels_, "Conv3d: channel dimension mismatch");
        Tensor W = get_parameter("weight")->data();
        auto* bias_ref = get_parameter("bias");
        Tensor b = (has_bias_ && bias_ref && bias_ref->defined()) ? bias_ref->data() : Tensor();
#ifdef PT_USE_CUDA
        if (input.is_cuda() || W.is_cuda()) {
            Tensor y = forward_cpu(detail::conv_host(input), detail::conv_host(W), detail::conv_host(b));
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return forward_cpu(input, W, b);
    }

private:
    // Direct 3D convolution (groups supported) + Conv3dBackward. Before audit A04:
    // no backward, `groups` ignored in the loops (weight read out of bounds for
    // groups > 1) and pointers into temporaries of input.contiguous() (use after
    // free for non-contiguous inputs).
    Tensor forward_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias) {
        return detail::conv_cpu("conv3d", input, weight, bias, in_channels_, out_channels_, groups_, kernel_size_,
                                stride_, padding_, dilation_);
    }

public:
    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << in_channels_ << ", " << out_channels_
           << ", kernel_size=(" << kernel_size_[0] << ", " << kernel_size_[1] << ", " << kernel_size_[2] << ")";
        return ss.str();
    }

private:
    int64_t in_channels_;
    int64_t out_channels_;
    std::array<int64_t, 3> kernel_size_;
    std::array<int64_t, 3> stride_;
    std::array<int64_t, 3> padding_;
    std::array<int64_t, 3> dilation_;
    int64_t groups_;
    bool has_bias_;
};

// ============================================================================
// ConvTranspose2d (Deconvolution / Transposed Convolution)
// ============================================================================

class ConvTranspose2d : public Module {
public:
    ConvTranspose2d(
        int64_t in_channels,
        int64_t out_channels,
        int64_t kernel_size,
        int64_t stride = 1,
        int64_t padding = 0,
        int64_t output_padding = 0,
        int64_t groups = 1,
        bool bias = true,
        int64_t dilation = 1
    )
        : Module("ConvTranspose2d")
        , in_channels_(in_channels)
        , out_channels_(out_channels)
        , kernel_size_({kernel_size, kernel_size})
        , stride_({stride, stride})
        , padding_({padding, padding})
        , output_padding_({output_padding, output_padding})
        , dilation_({dilation, dilation})
        , groups_(groups)
        , has_bias_(bias)
    {
        // Weight shape: [in_channels, out_channels/groups, kH, kW]
        // Note: different from Conv2d
        Tensor weight = at::empty({in_channels, out_channels / groups, kernel_size, kernel_size});
        register_parameter("weight", Parameter(weight));

        if (has_bias_) {
            Tensor bias_tensor = at::empty({out_channels});
            register_parameter("bias", Parameter(bias_tensor));
        }

        reset_parameters();
    }

    void reset_parameters() override {
        auto* weight = get_parameter("weight");
        if (weight && weight->defined()) {
            init::kaiming_uniform_(weight->data(), std::sqrt(5.0));
        }

        if (has_bias_) {
            auto* bias = get_parameter("bias");
            if (bias && bias->defined()) {
                auto [fan_in, _] = init::calculate_fan_in_and_fan_out(get_parameter("weight")->data());
                double bound = 1.0 / std::sqrt(static_cast<double>(fan_in));
                init::uniform_(bias->data(), -bound, bound);
            }
        }
    }

    Tensor forward(const Tensor& input) override {
        // Transposed convolution (deconvolution), CPU compute.
        PT_CHECK_MSG(input.dim() == 4 && input.size(1) == in_channels_,
                     "ConvTranspose2d: expected input [N, ", in_channels_, ", H, W]");
        auto* weight_param = get_parameter("weight");
        PT_CHECK_MSG(weight_param && weight_param->defined(), "ConvTranspose2d: weight not initialized");
        Tensor W = weight_param->data();
        Tensor b = has_bias_ ? get_parameter("bias")->data() : Tensor();
#ifdef PT_USE_CUDA
        if (input.is_cuda() || W.is_cuda()) {
            // Host compute with graph-preserving copies. Before audit A04 the CUDA
            // output was produced by at::to_cuda() AFTER set_grad_fn (graph lost) and
            // a CUDA bias was dereferenced on the host.
            Tensor y = forward_cpu(detail::conv_host(input), detail::conv_host(W), detail::conv_host(b));
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return forward_cpu(input, W, b);
    }

private:
    Tensor forward_cpu(const Tensor& input, const Tensor& weight_in, const Tensor& bias) {
        PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "ConvTranspose2d: float32 input expected");
        int64_t batch_size = input.size(0);
        int64_t in_channels = input.size(1);
        int64_t in_height = input.size(2);
        int64_t in_width = input.size(3);

        // Output size calculation for transposed conv
        int64_t out_height = (in_height - 1) * stride_[0] - 2 * padding_[0] +
                            dilation_[0] * (kernel_size_[0] - 1) + output_padding_[0] + 1;
        int64_t out_width = (in_width - 1) * stride_[1] - 2 * padding_[1] +
                           dilation_[1] * (kernel_size_[1] - 1) + output_padding_[1] + 1;
        PT_CHECK_MSG(out_height > 0 && out_width > 0, "ConvTranspose2d: output size is not positive");

        Tensor weight = weight_in.is_contiguous() ? weight_in : weight_in.contiguous();

        // The output is the image and the input the patches of a convolution with this weight.
        at::native::detail::ConvShape shape;
        shape.n = batch_size;
        shape.groups = groups_;
        shape.xc = out_channels_;
        shape.yc = in_channels;
        const int64_t in_size[2] = {in_height, in_width}, out_size[2] = {out_height, out_width};
        for (size_t i = 0; i < 2; ++i) {
            shape.x[i + 1] = out_size[i];
            shape.y[i + 1] = in_size[i];
            shape.k[i + 1] = kernel_size_[i]; shape.s[i + 1] = stride_[i];
            shape.p[i + 1] = padding_[i]; shape.d[i + 1] = dilation_[i];
        }
        Tensor output = at::zeros({batch_size, out_channels_, out_height, out_width});
        Tensor inp = input.is_contiguous() ? input : input.contiguous();
        at::native::detail::conv_grad_x(shape, inp.data_ptr<float>(), weight.data_ptr<float>(),
                                        output.mutable_data_ptr<float>());
        if (bias.defined()) output.add_(bias.detach().reshape({1, out_channels_, 1, 1}));

        if (detail::conv_needs_grad(input, weight_in, bias)) {
            auto grad_fn = std::make_shared<autograd::ConvBackward>(
                "ConvTranspose2dBackward", inp.detach(), weight.detach(), bias.defined(), shape, /*transposed=*/true);
            grad_fn->add_input_metadata(input);
            grad_fn->add_input_metadata(weight_in);
            if (bias.defined()) {
                grad_fn->add_input_metadata(bias);
            }
            autograd::set_grad_fn(output, grad_fn);
            output.set_requires_grad(true);
        }
        return output;
    }

public:

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << in_channels_ << ", " << out_channels_
           << ", kernel_size=(" << kernel_size_[0] << ", " << kernel_size_[1] << ")"
           << ", stride=(" << stride_[0] << ", " << stride_[1] << ")";
        return ss.str();
    }

private:
    int64_t in_channels_;
    int64_t out_channels_;
    std::array<int64_t, 2> kernel_size_;
    std::array<int64_t, 2> stride_;
    std::array<int64_t, 2> padding_;
    std::array<int64_t, 2> output_padding_;
    std::array<int64_t, 2> dilation_;
    int64_t groups_;
    bool has_bias_;
};

} // namespace nn
} // namespace torch
