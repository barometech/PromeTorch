#pragma once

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

// 2D convolution on CPU (im2col + GEMM) with Conv2dBackward wired to
// input / weight / bias. Shared by Conv2d and Conv1d (audit A04: Conv1d had no
// backward at all; Conv2d lost its grad_fn for channels_last inputs because the
// memory-format conversion created a new tensor after the wiring).
inline Tensor conv2d_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias,
                         int64_t in_channels, int64_t out_channels, int64_t groups,
                         std::array<int64_t, 2> k, std::array<int64_t, 2> st,
                         std::array<int64_t, 2> pad, std::array<int64_t, 2> dil) {
    PT_CHECK_MSG(input.dim() == 4 && input.size(1) == in_channels,
                 "conv2d: expected input [N, ", in_channels, ", H, W]");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float && weight.dtype() == c10::ScalarType::Float,
                 "conv2d (CPU): float32 input and weight expected");
    Tensor inp = input.is_contiguous() ? input : input.contiguous();
    Tensor w = weight.is_contiguous() ? weight : weight.contiguous();

    const int64_t N = inp.size(0), H = inp.size(2), W = inp.size(3);
    const int64_t kH = k[0], kW = k[1];
    const int64_t OH = (H + 2 * pad[0] - dil[0] * (kH - 1) - 1) / st[0] + 1;
    const int64_t OW = (W + 2 * pad[1] - dil[1] * (kW - 1) - 1) / st[1] + 1;
    PT_CHECK_MSG(OH > 0 && OW > 0, "conv2d: output size is not positive (input too small for the kernel)");
    const int64_t gic = in_channels / groups, goc = out_channels / groups;
    const int64_t col_h = gic * kH * kW, col_w = OH * OW;

    Tensor output = at::empty({N, out_channels, OH, OW});
    const float* xd = inp.data_ptr<float>();
    const float* wd = w.data_ptr<float>();
    float* od = output.mutable_data_ptr<float>();
    std::vector<float> col(static_cast<size_t>(col_h * col_w));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < groups; ++g) {
            const float* in_ptr = xd + n * in_channels * H * W + g * gic * H * W;
            torch::autograd::Conv2dBackward::im2col(in_ptr, col.data(), gic, H, W, kH, kW,
                                                    pad[0], pad[1], st[0], st[1], dil[0], dil[1], OH, OW);
            at::native::hot::sgemm(goc, col_h, col_w, 1.0f, wd + g * goc * col_h, col_h,
                                   col.data(), col_w, 0.0f,
                                   od + n * out_channels * col_w + g * goc * col_w, col_w);
        }
    }
    if (bias.defined()) {
        Tensor bc = bias.is_contiguous() ? bias : bias.contiguous();
        const float* bd = bc.data_ptr<float>();
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t c = 0; c < out_channels; ++c) {
                float* oc = od + n * out_channels * col_w + c * col_w;
                constexpr int VW = at::native::tuda::VecF::width;
                auto vb = at::native::tuda::VecF::broadcast(bd[c]);
                int64_t j = 0;
                for (; j + VW <= col_w; j += VW) (at::native::tuda::VecF::load(oc + j) + vb).store(oc + j);
                for (; j < col_w; ++j) oc[j] += bd[c];
            }
        }
    }
    // Preserve the input memory format (channels_last in -> channels_last out).
    if (input.is_contiguous(c10::MemoryFormat::ChannelsLast) && !input.is_contiguous()) {
        output = at::native::contiguous(output, c10::MemoryFormat::ChannelsLast);
    }
    // Wire autograd on the tensor that is actually returned.
    if (conv_needs_grad(input, weight, bias)) {
        auto grad_fn = std::make_shared<torch::autograd::Conv2dBackward>(
            inp.detach(), w.detach(), bias.defined(), in_channels, out_channels, groups, k, st, pad, dil);
        grad_fn->add_input_metadata(input);
        grad_fn->add_input_metadata(weight);
        if (bias.defined()) grad_fn->add_input_metadata(bias);
        torch::autograd::set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }
    return output;
}

// Conv3d backward (direct loops, groups supported).
struct Conv3dBackward : public torch::autograd::Node {
    Tensor x_, w_;
    bool has_bias_;
    int64_t groups_;
    std::array<int64_t, 3> k_, s_, p_, d_;
    Conv3dBackward(const Tensor& x, const Tensor& w, bool has_bias, int64_t groups,
                   std::array<int64_t, 3> k, std::array<int64_t, 3> s,
                   std::array<int64_t, 3> p, std::array<int64_t, 3> d)
        : x_(x), w_(w), has_bias_(has_bias), groups_(groups), k_(k), s_(s), p_(p), d_(d) {}
    void release_saved_tensors() override { x_ = Tensor(); w_ = Tensor(); }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g0 = grads[0];
        if (!g0.defined()) return {Tensor(), Tensor(), Tensor()};
        Tensor dy = g0.is_contiguous() ? g0 : g0.contiguous();
        const int64_t N = x_.size(0), C = x_.size(1), Di = x_.size(2), Hi = x_.size(3), Wi = x_.size(4);
        const int64_t OC = w_.size(0), ICG = w_.size(1), OCG = OC / groups_;
        const int64_t Do = dy.size(2), Ho = dy.size(3), Wo = dy.size(4);
        const int64_t kD = k_[0], kH = k_[1], kW = k_[2];
        const float* x = x_.data_ptr<float>();
        const float* w = w_.data_ptr<float>();
        const float* g = dy.data_ptr<float>();
        const bool need_x = should_compute_output(0), need_w = should_compute_output(1);
        Tensor dx = need_x ? at::zeros(x_.sizes().vec()) : Tensor();
        Tensor dw = need_w ? at::zeros(w_.sizes().vec()) : Tensor();
        Tensor db = (has_bias_ && should_compute_output(2)) ? at::zeros({OC}) : Tensor();
        float* dxd = need_x ? dx.mutable_data_ptr<float>() : nullptr;
        float* dwd = need_w ? dw.mutable_data_ptr<float>() : nullptr;
        float* dbd = db.defined() ? db.mutable_data_ptr<float>() : nullptr;
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t oc = 0; oc < OC; ++oc) {
                const int64_t grp = oc / OCG;
                for (int64_t od = 0; od < Do; ++od)
                for (int64_t oh = 0; oh < Ho; ++oh)
                for (int64_t ow = 0; ow < Wo; ++ow) {
                    const float gv = g[(((n * OC + oc) * Do + od) * Ho + oh) * Wo + ow];
                    if (dbd) dbd[oc] += gv;
                    if (gv == 0.0f) continue;
                    for (int64_t ic = 0; ic < ICG; ++ic) {
                        const int64_t c = grp * ICG + ic;
                        for (int64_t a = 0; a < kD; ++a) {
                            const int64_t id = od * s_[0] - p_[0] + a * d_[0];
                            if (id < 0 || id >= Di) continue;
                            for (int64_t b = 0; b < kH; ++b) {
                                const int64_t ih = oh * s_[1] - p_[1] + b * d_[1];
                                if (ih < 0 || ih >= Hi) continue;
                                for (int64_t e = 0; e < kW; ++e) {
                                    const int64_t iw = ow * s_[2] - p_[2] + e * d_[2];
                                    if (iw < 0 || iw >= Wi) continue;
                                    const int64_t xi = (((n * C + c) * Di + id) * Hi + ih) * Wi + iw;
                                    const int64_t wi = (((oc * ICG + ic) * kD + a) * kH + b) * kW + e;
                                    if (dwd) dwd[wi] += gv * x[xi];
                                    if (dxd) dxd[xi] += gv * w[wi];
                                }
                            }
                        }
                    }
                }
            }
        }
        release_saved_tensors();
        return {dx, dw, db};
    }
    std::string name() const override { return "Conv3dBackward"; }
};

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

    // im2col for 1D: unfold patches into column matrix [IC/g * K, OL]
    static void im2col_1d(
        const float* __restrict input,   // [C_per_group, L]
        float* __restrict col,           // [C_per_group * K, OL]
        int64_t channels_per_group,
        int64_t in_length,
        int64_t kernel_size,
        int64_t pad, int64_t stride, int64_t dilation,
        int64_t out_length)
    {
        for (int64_t c = 0; c < channels_per_group; ++c) {
            for (int64_t k = 0; k < kernel_size; ++k) {
                int64_t col_row = c * kernel_size + k;
                float* col_ptr = col + col_row * out_length;
                const float* in_c = input + c * in_length;

                for (int64_t ol = 0; ol < out_length; ++ol) {
                    int64_t il = ol * stride - pad + k * dilation;
                    col_ptr[ol] = (il >= 0 && il < in_length) ? in_c[il] : 0.0f;
                }
            }
        }
    }

    Tensor forward(const Tensor& input) override {
        // Input: [N, C_in, L]  Weight: [C_out, C_in/groups, K]
        // Computed as a 2D convolution over [N, C, 1, L] (reshape_autograd keeps the
        // graph): Conv1d used to return a result with no grad_fn at all (audit A04).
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
        namespace ag = torch::autograd;
        const int64_t N = input.size(0), L = input.size(2);
        Tensor x4 = ag::reshape_autograd(input, {N, in_channels_, 1, L});
        Tensor w4 = ag::reshape_autograd(W, {out_channels_, in_channels_ / groups_, 1, kernel_size_});
        Tensor y4 = detail::conv2d_cpu(x4, w4, b, in_channels_, out_channels_, groups_,
                                       {1, kernel_size_}, {1, stride_}, {0, padding_}, {1, dilation_});
        return ag::reshape_autograd(y4, {N, out_channels_, y4.size(3)});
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

    // im2col: unfold input patches into column matrix for GEMM-based convolution
    // Output: col_buf[IC/groups * KH * KW, OH * OW]
    static void im2col(
        const float* __restrict input,   // [C_in, H, W] for single sample
        float* __restrict col,           // [IC/g * KH * KW, OH * OW]
        int64_t channels_per_group,
        int64_t in_height, int64_t in_width,
        int64_t kH, int64_t kW,
        int64_t padH, int64_t padW,
        int64_t strH, int64_t strW,
        int64_t dilH, int64_t dilW,
        int64_t out_height, int64_t out_width)
    {
        const int64_t col_width = out_height * out_width;
        for (int64_t c = 0; c < channels_per_group; ++c) {
            for (int64_t kh = 0; kh < kH; ++kh) {
                for (int64_t kw = 0; kw < kW; ++kw) {
                    int64_t col_row = (c * kH + kh) * kW + kw;
                    float* col_ptr = col + col_row * col_width;
                    const float* in_channel = input + c * in_height * in_width;

                    for (int64_t oh = 0; oh < out_height; ++oh) {
                        int64_t ih = oh * strH - padH + kh * dilH;
                        if (ih < 0 || ih >= in_height) {
                            // Entire row is padding — zero fill
                            int64_t col_offset = oh * out_width;
                            std::memset(col_ptr + col_offset, 0, out_width * sizeof(float));
                        } else {
                            for (int64_t ow = 0; ow < out_width; ++ow) {
                                int64_t iw = ow * strW - padW + kw * dilW;
                                int64_t col_idx = oh * out_width + ow;
                                if (iw >= 0 && iw < in_width) {
                                    col_ptr[col_idx] = in_channel[ih * in_width + iw];
                                } else {
                                    col_ptr[col_idx] = 0.0f;
                                }
                            }
                        }
                    }
                }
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
            // Training: the CUDA/cuDNN kernels above have no backward wired here
            // (input/weight gradients were lost). Compute on the host with
            // graph-preserving copies until the cuDNN backward is connected.
            Tensor y = detail::conv2d_cpu(detail::conv_host(input), detail::conv_host(W),
                                          detail::conv_host(bias_tensor), in_channels_, out_channels_,
                                          groups_, kernel_size_, stride_, padding_, dilation_);
            return detail::to_device_autograd(y, input.device());
        }
#endif
        return detail::conv2d_cpu(input, W, bias_tensor, in_channels_, out_channels_, groups_,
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
        PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "Conv3d: float32 input expected");
        Tensor xc = input.is_contiguous() ? input : input.contiguous();
        Tensor wc = weight.is_contiguous() ? weight : weight.contiguous();
        Tensor bc = bias.defined() ? (bias.is_contiguous() ? bias : bias.contiguous()) : Tensor();
        const int64_t N = xc.size(0), C_in = xc.size(1), Di = xc.size(2), Hi = xc.size(3), Wi = xc.size(4);
        const int64_t kD = kernel_size_[0], kH = kernel_size_[1], kW = kernel_size_[2];
        const int64_t sD = stride_[0], sH = stride_[1], sW = stride_[2];
        const int64_t pD = padding_[0], pH = padding_[1], pW = padding_[2];
        const int64_t dD = dilation_[0], dH = dilation_[1], dW = dilation_[2];
        const int64_t Do = (Di + 2 * pD - dD * (kD - 1) - 1) / sD + 1;
        const int64_t Ho = (Hi + 2 * pH - dH * (kH - 1) - 1) / sH + 1;
        const int64_t Wo = (Wi + 2 * pW - dW * (kW - 1) - 1) / sW + 1;
        PT_CHECK_MSG(Do > 0 && Ho > 0 && Wo > 0, "Conv3d: output size is not positive");
        const int64_t ICG = C_in / groups_, OCG = out_channels_ / groups_;

        Tensor output = at::empty({N, out_channels_, Do, Ho, Wo});
        const float* x = xc.data_ptr<float>();
        const float* w = wc.data_ptr<float>();
        const float* b = bc.defined() ? bc.data_ptr<float>() : nullptr;
        float* y = output.mutable_data_ptr<float>();

        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t oc = 0; oc < out_channels_; ++oc) {
                const int64_t grp = oc / OCG;
                const float bias_v = b ? b[oc] : 0.0f;
                for (int64_t od = 0; od < Do; ++od)
                for (int64_t oh = 0; oh < Ho; ++oh)
                for (int64_t ow = 0; ow < Wo; ++ow) {
                    float sum = bias_v;
                    for (int64_t ic = 0; ic < ICG; ++ic) {
                        const int64_t c = grp * ICG + ic;
                        for (int64_t a = 0; a < kD; ++a) {
                            const int64_t id = od * sD - pD + a * dD;
                            if (id < 0 || id >= Di) continue;
                            for (int64_t bb = 0; bb < kH; ++bb) {
                                const int64_t ih = oh * sH - pH + bb * dH;
                                if (ih < 0 || ih >= Hi) continue;
                                for (int64_t e = 0; e < kW; ++e) {
                                    const int64_t iw = ow * sW - pW + e * dW;
                                    if (iw < 0 || iw >= Wi) continue;
                                    sum += x[(((n * C_in + c) * Di + id) * Hi + ih) * Wi + iw] *
                                           w[(((oc * ICG + ic) * kD + a) * kH + bb) * kW + e];
                                }
                            }
                        }
                    }
                    y[(((n * out_channels_ + oc) * Do + od) * Ho + oh) * Wo + ow] = sum;
                }
            }
        }

        if (detail::conv_needs_grad(input, weight, bias)) {
            auto grad_fn = std::make_shared<detail::Conv3dBackward>(
                xc.detach(), wc.detach(), bias.defined(), groups_, kernel_size_, stride_, padding_, dilation_);
            grad_fn->add_input_metadata(input);
            grad_fn->add_input_metadata(weight);
            if (bias.defined()) grad_fn->add_input_metadata(bias);
            torch::autograd::set_grad_fn(output, grad_fn);
            output.set_requires_grad(true);
        }
        return output;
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
        int64_t out_channels_per_group = out_channels_ / groups_;
        int64_t in_channels_per_group = in_channels_ / groups_;

        Tensor output = at::zeros({batch_size, out_channels_, out_height, out_width});
        Tensor inp = input.is_contiguous() ? input : input.contiguous();

        const float* in_data = inp.data_ptr<float>();
        const float* w_data = weight.data_ptr<float>();
        float* out_data = output.mutable_data_ptr<float>();

        int64_t kH = kernel_size_[0];
        int64_t kW = kernel_size_[1];

        for (int64_t n = 0; n < batch_size; ++n) {
            for (int64_t g = 0; g < groups_; ++g) {
                for (int64_t ic = 0; ic < in_channels_per_group; ++ic) {
                    int64_t c_in = g * in_channels_per_group + ic;
                    for (int64_t oc = 0; oc < out_channels_per_group; ++oc) {
                        int64_t c_out = g * out_channels_per_group + oc;
                        for (int64_t ih = 0; ih < in_height; ++ih) {
                            for (int64_t iw = 0; iw < in_width; ++iw) {
                                float val = in_data[((n * in_channels + c_in) * in_height + ih) * in_width + iw];
                                for (int64_t kh = 0; kh < kH; ++kh) {
                                    for (int64_t kw = 0; kw < kW; ++kw) {
                                        int64_t oh = ih * stride_[0] - padding_[0] + kh * dilation_[0];
                                        int64_t ow = iw * stride_[1] - padding_[1] + kw * dilation_[1];
                                        if (oh >= 0 && oh < out_height && ow >= 0 && ow < out_width) {
                                            // weight layout: [in_channels, out_channels/groups, kH, kW]
                                            int64_t w_idx = ((c_in * out_channels_per_group + oc) * kH + kh) * kW + kw;
                                            out_data[((n * out_channels_ + c_out) * out_height + oh) * out_width + ow] += val * w_data[w_idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Add bias
        if (bias.defined()) {
            Tensor bc = bias.is_contiguous() ? bias : bias.contiguous();
            const float* b_data = bc.data_ptr<float>();
            for (int64_t n = 0; n < batch_size; ++n) {
                for (int64_t c = 0; c < out_channels_; ++c) {
                    for (int64_t h = 0; h < out_height; ++h) {
                        for (int64_t w = 0; w < out_width; ++w) {
                            out_data[((n * out_channels_ + c) * out_height + h) * out_width + w] += b_data[c];
                        }
                    }
                }
            }
        }

        if (detail::conv_needs_grad(input, weight_in, bias)) {
            auto grad_fn = std::make_shared<autograd::ConvTranspose2dBackward>(
                inp.detach(), weight.detach(), bias.defined(),
                in_channels_, out_channels_, groups_,
                kernel_size_, stride_, padding_, dilation_,
                out_height, out_width
            );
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
