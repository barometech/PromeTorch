#pragma once

#include "torch/csrc/autograd/functions/CuDNNBackward.h"
#include "aten/src/ATen/native/cpu/ReduceLoops.h"
#include "torch/nn/module.h"
#include "torch/nn/modules/autograd_helpers.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/functions/ConvBackward.h"
#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#ifdef PT_USE_CUDNN
#include "aten/src/ATen/cudnn/CuDNN.h"
#endif
#endif
#include <array>
#include <cmath>
#include <limits>

namespace torch {
namespace nn {

// ============================================================================
// Pooling kernels (CPU, float32) with autograd — audit A04.
// Before: MaxPool1d / AvgPool1d / AdaptiveAvgPool1d/2d / AdaptiveMaxPool2d had
// no backward; ceil_mode was ignored by MaxPool2d / AvgPool1d / AvgPool2d;
// adaptive windows used floor for the end index (PyTorch: ceil); inputs were
// read through raw pointers assuming a contiguous layout.
// ============================================================================
namespace detail {

// PyTorch pooling output size (pooling_output_shape).
inline int64_t pool_out_size(int64_t in, int64_t k, int64_t s, int64_t p, int64_t d, bool ceil_mode) {
    PT_CHECK_MSG(k > 0 && s > 0 && d > 0 && p >= 0, "pooling: invalid kernel/stride/padding/dilation");
    PT_CHECK_MSG(p <= (d * (k - 1) + 1) / 2, "pooling: pad should be at most half of the effective kernel size");
    const int64_t num = in + 2 * p - d * (k - 1) - 1 + (ceil_mode ? s - 1 : 0);
    int64_t out = (num >= 0 ? num / s : -((-num + s - 1) / s)) + 1;
    // The last window must start inside the input or the left padding.
    if (ceil_mode && (out - 1) * s >= in + p) --out;
    PT_CHECK_MSG(out > 0, "pooling: output size is not positive");
    return out;
}

inline bool pool_needs_grad(const Tensor& x) {
    return torch::autograd::GradMode::is_enabled() && x.requires_grad();
}

// Max pool over [N, C, H, W]; indices = flat spatial argmax (PyTorch tie rule:
// first maximum in scan order; NaN propagates).
inline Tensor max_pool2d_cpu(const Tensor& input, std::array<int64_t, 2> k, std::array<int64_t, 2> s,
                             std::array<int64_t, 2> p, std::array<int64_t, 2> d, bool ceil_mode) {
    PT_CHECK_MSG(input.dim() == 4, "max_pool2d: expected 4D input");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "max_pool2d: float32 input expected");
    Tensor x = input.is_contiguous() ? input : input.contiguous();
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t OH = pool_out_size(H, k[0], s[0], p[0], d[0], ceil_mode);
    const int64_t OW = pool_out_size(W, k[1], s[1], p[1], d[1], ceil_mode);
    PT_CHECK_MSG(H * W < (int64_t(1) << 24), "max_pool2d: spatial size too large for float indices");
    const bool need_grad = pool_needs_grad(input);
    Tensor out = at::empty({N, C, OH, OW});
    Tensor idx = need_grad ? at::empty({N, C, OH, OW}) : Tensor();
    const float* xd = x.data_ptr<float>();
    float* od = out.mutable_data_ptr<float>();
    float* id = need_grad ? idx.mutable_data_ptr<float>() : nullptr;
    at::native::detail::parallel_units(N * C, OH * OW * k[0] * k[1], [&](int64_t begin, int64_t end) {
    for (int64_t nc = begin; nc < end; ++nc) {
        const float* plane = xd + nc * H * W;
        for (int64_t oh = 0; oh < OH; ++oh) {
            const int64_t h0 = oh * s[0] - p[0];
            // First and last window rows / columns inside the image.
            const int64_t kh0 = h0 < 0 ? (-h0 + d[0] - 1) / d[0] : 0;
            const int64_t kh1 = h0 >= H ? 0 : std::min(k[0], (H - 1 - h0) / d[0] + 1);
            for (int64_t ow = 0; ow < OW; ++ow) {
                const int64_t w0 = ow * s[1] - p[1];
                const int64_t kw0 = w0 < 0 ? (-w0 + d[1] - 1) / d[1] : 0;
                const int64_t kw1 = w0 >= W ? 0 : std::min(k[1], (W - 1 - w0) / d[1] + 1);
                const int64_t o = nc * OH * OW + oh * OW + ow;
                if (kh0 >= kh1 || kw0 >= kw1) {   // the window misses the image
                    od[o] = -std::numeric_limits<float>::infinity();
                    if (id) id[o] = 0.0f;
                    continue;
                }
                int64_t best_i = (h0 + kh0 * d[0]) * W + w0 + kw0 * d[1];
                float best = plane[best_i];
                for (int64_t kh = kh0; kh < kh1; ++kh) {
                    const int64_t row = (h0 + kh * d[0]) * W + w0;
                    for (int64_t kw = kw0; kw < kw1; ++kw) {
                        const int64_t i = row + kw * d[1];
                        const bool take = at::native::detail::max_improves(plane[i], best);
                        best = take ? plane[i] : best;
                        best_i = take ? i : best_i;
                    }
                }
                od[o] = best;
                if (id) id[o] = static_cast<float>(best_i);
            }
        }
    }
    });
    if (need_grad) {
        auto grad_fn = std::make_shared<torch::autograd::MaxPool2dBackward>(idx, N, C, H, W);
        grad_fn->add_input_metadata(input);
        torch::autograd::set_grad_fn(out, grad_fn);
        out.set_requires_grad(true);
    }
    return out;
}

// Average pool over [N, C, H, W] (PyTorch divisor rule, ceil_mode aware).
inline Tensor avg_pool2d_cpu(const Tensor& input, std::array<int64_t, 2> k, std::array<int64_t, 2> s,
                             std::array<int64_t, 2> p, bool ceil_mode, bool count_include_pad) {
    PT_CHECK_MSG(input.dim() == 4, "avg_pool2d: expected 4D input");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "avg_pool2d: float32 input expected");
    Tensor x = input.is_contiguous() ? input : input.contiguous();
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t OH = pool_out_size(H, k[0], s[0], p[0], 1, ceil_mode);
    const int64_t OW = pool_out_size(W, k[1], s[1], p[1], 1, ceil_mode);
    Tensor out = at::empty({N, C, OH, OW});
    const float* xd = x.data_ptr<float>();
    float* od = out.mutable_data_ptr<float>();
    at::native::detail::parallel_units(N * C, OH * OW * k[0] * k[1], [&](int64_t begin, int64_t end) {
    for (int64_t nc = begin; nc < end; ++nc) {
        const float* plane = xd + nc * H * W;
        for (int64_t oh = 0; oh < OH; ++oh) {
            int64_t hs = oh * s[0] - p[0];
            int64_t he = std::min(hs + k[0], H + p[0]);
            const int64_t pool_h = he - hs;
            hs = std::max<int64_t>(hs, 0);
            he = std::min(he, H);
            for (int64_t ow = 0; ow < OW; ++ow) {
                int64_t ws = ow * s[1] - p[1];
                int64_t we = std::min(ws + k[1], W + p[1]);
                const int64_t pool_size = pool_h * (we - ws);
                ws = std::max<int64_t>(ws, 0);
                we = std::min(we, W);
                float sum = 0.0f;
                for (int64_t ih = hs; ih < he; ++ih)
                    for (int64_t iw = ws; iw < we; ++iw) sum += plane[ih * W + iw];
                const int64_t div = count_include_pad ? pool_size : (he - hs) * (we - ws);
                od[nc * OH * OW + oh * OW + ow] = div > 0 ? sum / static_cast<float>(div) : 0.0f;
            }
        }
    }
    });
    if (pool_needs_grad(input)) {
        auto grad_fn = std::make_shared<torch::autograd::AvgPool2dBackward>(
            N, C, H, W, k, s, p, count_include_pad);
        grad_fn->add_input_metadata(input);
        torch::autograd::set_grad_fn(out, grad_fn);
        out.set_requires_grad(true);
    }
    return out;
}

// Adaptive average pool backward: spread each output gradient over its window.
struct AdaptiveAvgPool2dBackward : public torch::autograd::Node {
    int64_t N_, C_, H_, W_, OH_, OW_;
    AdaptiveAvgPool2dBackward(int64_t N, int64_t C, int64_t H, int64_t W, int64_t OH, int64_t OW)
        : N_(N), C_(C), H_(H), W_(W), OH_(OH), OW_(OW) {}
    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g0 = grads[0];
        if (!g0.defined()) return {Tensor()};
        Tensor g = g0.is_contiguous() ? g0 : g0.contiguous();
        Tensor gi = at::zeros({N_, C_, H_, W_});
        const float* gd = g.data_ptr<float>();
        float* gid = gi.mutable_data_ptr<float>();
        for (int64_t nc = 0; nc < N_ * C_; ++nc) {
            for (int64_t oh = 0; oh < OH_; ++oh) {
                const int64_t hs = (oh * H_) / OH_, he = ((oh + 1) * H_ + OH_ - 1) / OH_;
                for (int64_t ow = 0; ow < OW_; ++ow) {
                    const int64_t ws = (ow * W_) / OW_, we = ((ow + 1) * W_ + OW_ - 1) / OW_;
                    const float v = gd[nc * OH_ * OW_ + oh * OW_ + ow] /
                                    static_cast<float>((he - hs) * (we - ws));
                    for (int64_t ih = hs; ih < he; ++ih)
                        for (int64_t iw = ws; iw < we; ++iw) gid[nc * H_ * W_ + ih * W_ + iw] += v;
                }
            }
        }
        return {gi};
    }
    std::string name() const override { return "AdaptiveAvgPool2dBackward"; }
};

inline Tensor adaptive_avg_pool2d_cpu(const Tensor& input, int64_t OH, int64_t OW) {
    PT_CHECK_MSG(input.dim() == 4, "adaptive_avg_pool2d: expected 4D input");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "adaptive_avg_pool2d: float32 input expected");
    PT_CHECK_MSG(OH > 0 && OW > 0, "adaptive_avg_pool2d: output size must be positive");
    Tensor x = input.is_contiguous() ? input : input.contiguous();
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    Tensor out = at::empty({N, C, OH, OW});
    const float* xd = x.data_ptr<float>();
    float* od = out.mutable_data_ptr<float>();
    at::native::detail::parallel_units(N * C, H * W, [&](int64_t begin, int64_t end) {
    for (int64_t nc = begin; nc < end; ++nc) {
        const float* plane = xd + nc * H * W;
        for (int64_t oh = 0; oh < OH; ++oh) {
            const int64_t hs = (oh * H) / OH, he = ((oh + 1) * H + OH - 1) / OH;   // floor / ceil
            for (int64_t ow = 0; ow < OW; ++ow) {
                const int64_t ws = (ow * W) / OW, we = ((ow + 1) * W + OW - 1) / OW;
                float sum = 0.0f;
                for (int64_t ih = hs; ih < he; ++ih)
                    for (int64_t iw = ws; iw < we; ++iw) sum += plane[ih * W + iw];
                od[nc * OH * OW + oh * OW + ow] = sum / static_cast<float>((he - hs) * (we - ws));
            }
        }
    }
    });
    if (pool_needs_grad(input)) {
        auto grad_fn = std::make_shared<AdaptiveAvgPool2dBackward>(N, C, H, W, OH, OW);
        grad_fn->add_input_metadata(input);
        torch::autograd::set_grad_fn(out, grad_fn);
        out.set_requires_grad(true);
    }
    return out;
}

inline Tensor adaptive_max_pool2d_cpu(const Tensor& input, int64_t OH, int64_t OW) {
    PT_CHECK_MSG(input.dim() == 4, "adaptive_max_pool2d: expected 4D input");
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float, "adaptive_max_pool2d: float32 input expected");
    PT_CHECK_MSG(OH > 0 && OW > 0, "adaptive_max_pool2d: output size must be positive");
    Tensor x = input.is_contiguous() ? input : input.contiguous();
    const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const bool need_grad = pool_needs_grad(input);
    Tensor out = at::empty({N, C, OH, OW});
    Tensor idx = need_grad ? at::empty({N, C, OH, OW}) : Tensor();
    const float* xd = x.data_ptr<float>();
    float* od = out.mutable_data_ptr<float>();
    float* id = need_grad ? idx.mutable_data_ptr<float>() : nullptr;
    at::native::detail::parallel_units(N * C, H * W, [&](int64_t begin, int64_t end) {
    for (int64_t nc = begin; nc < end; ++nc) {
        const float* plane = xd + nc * H * W;
        for (int64_t oh = 0; oh < OH; ++oh) {
            const int64_t hs = (oh * H) / OH, he = ((oh + 1) * H + OH - 1) / OH;
            for (int64_t ow = 0; ow < OW; ++ow) {
                const int64_t ws = (ow * W) / OW, we = ((ow + 1) * W + OW - 1) / OW;
                float best = -std::numeric_limits<float>::infinity();
                int64_t bi = -1;
                for (int64_t ih = hs; ih < he && !(bi >= 0 && std::isnan(best)); ++ih)
                    for (int64_t iw = ws; iw < we; ++iw) {
                        const float v = plane[ih * W + iw];
                        if (bi < 0 || v > best || std::isnan(v)) { best = v; bi = ih * W + iw; if (std::isnan(v)) break; }
                    }
                const int64_t o = nc * OH * OW + oh * OW + ow;
                od[o] = best;
                if (id) id[o] = static_cast<float>(bi < 0 ? 0 : bi);
            }
        }
    }
    });
    if (need_grad) {
        auto grad_fn = std::make_shared<torch::autograd::MaxPool2dBackward>(idx, N, C, H, W);
        grad_fn->add_input_metadata(input);
        torch::autograd::set_grad_fn(out, grad_fn);
        out.set_requires_grad(true);
    }
    return out;
}

// 1D pools reuse the 2D kernels on [N, C, 1, L] (reshape_autograd keeps the graph).
inline Tensor as_2d(const Tensor& x3) {
    PT_CHECK_MSG(x3.dim() == 3, "1D pooling: expected input [N, C, L]");
    return torch::autograd::reshape_autograd(x3, {x3.size(0), x3.size(1), 1, x3.size(2)});
}
inline Tensor from_2d(const Tensor& y4) {
    return torch::autograd::reshape_autograd(y4, {y4.size(0), y4.size(1), y4.size(3)});
}

#ifdef PT_USE_CUDA
// Host computation with graph-preserving copies for CUDA inputs.
template <typename F>
inline Tensor pool_on_host(const Tensor& input, F&& f) {
    Tensor y = f(to_device_autograd(input, c10::Device(c10::DeviceType::CPU)));
    return to_device_autograd(y, input.device());
}
#endif

} // namespace detail

// ============================================================================
// MaxPool1d
// ============================================================================

class MaxPool1d : public Module {
public:
    MaxPool1d(
        int64_t kernel_size,
        int64_t stride = 0,
        int64_t padding = 0,
        int64_t dilation = 1,
        bool ceil_mode = false
    )
        : Module("MaxPool1d")
        , kernel_size_(kernel_size)
        , stride_(stride == 0 ? kernel_size : stride)
        , padding_(padding)
        , dilation_(dilation)
        , ceil_mode_(ceil_mode)
    {}

    Tensor forward(const Tensor& input) override {
        // Input: [N, C, L]
        auto f = [&](const Tensor& x) {
            return detail::from_2d(detail::max_pool2d_cpu(detail::as_2d(x), {1, kernel_size_}, {1, stride_},
                                                          {0, padding_}, {1, dilation_}, ceil_mode_));
        };
#ifdef PT_USE_CUDA
        if (input.is_cuda()) return detail::pool_on_host(input, f);
#endif
        return f(input);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << "kernel_size=" << kernel_size_ << ", stride=" << stride_;
        if (padding_ != 0) ss << ", padding=" << padding_;
        return ss.str();
    }

private:
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    int64_t dilation_;
    bool ceil_mode_;
};

// ============================================================================
// MaxPool2d
// ============================================================================

class MaxPool2d : public Module {
public:
    MaxPool2d(std::array<int64_t, 2> kernel_size, std::array<int64_t, 2> stride,
              std::array<int64_t, 2> padding, std::array<int64_t, 2> dilation,
              bool ceil_mode = false)
        : Module("MaxPool2d"), kernel_size_(kernel_size), stride_(stride), padding_(padding),
          dilation_(dilation), ceil_mode_(ceil_mode) {}

    MaxPool2d(
        int64_t kernel_size,
        int64_t stride = 0,
        int64_t padding = 0,
        int64_t dilation = 1,
        bool ceil_mode = false
    )
        : Module("MaxPool2d")
        , kernel_size_({kernel_size, kernel_size})
        , stride_({stride == 0 ? kernel_size : stride, stride == 0 ? kernel_size : stride})
        , padding_({padding, padding})
        , dilation_({dilation, dilation})
        , ceil_mode_(ceil_mode)
    {}

    Tensor forward(const Tensor& input) override {
        // Input: [N, C, H, W]
#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            // Native CUDA / cuDNN forward only when no gradient is required (its
            // backward is not wired) and when it computes the same shape.
            if (!detail::pool_needs_grad(input) && !ceil_mode_ &&
                dilation_[0] == 1 && dilation_[1] == 1) {
#ifdef PT_USE_CUDNN
                if (input.dtype() == c10::ScalarType::Float) {
                    return at::cudnn::cudnn_max_pool2d_forward(
                        input,
                        kernel_size_[0], kernel_size_[1],
                        stride_[0], stride_[1],
                        padding_[0], padding_[1]);
                }
#endif
                if (at::cuda_ops::usable(input)) return at::cuda_ops::max_pool2d_forward(
                    input,
                    static_cast<int>(kernel_size_[0]), static_cast<int>(kernel_size_[1]),
                    static_cast<int>(stride_[0]), static_cast<int>(stride_[1]),
                    static_cast<int>(padding_[0]), static_cast<int>(padding_[1])
                );
            }
#ifdef PT_USE_CUDNN
            if (detail::pool_needs_grad(input) && !ceil_mode_ && dilation_[0] == 1 && dilation_[1] == 1 &&
                input.dtype() == c10::ScalarType::Float && input.dim() == 4 && input.numel() > 0 &&
                input.size(2) + 2 * padding_[0] >= kernel_size_[0] && input.size(3) + 2 * padding_[1] >= kernel_size_[1] &&
                2 * padding_[0] <= kernel_size_[0] && 2 * padding_[1] <= kernel_size_[1]) {
                const Tensor x = input.contiguous().detach();
                const c10::cuda::CUDAGuard guard(input.device().index());
                Tensor y = at::cudnn::cudnn_max_pool2d_forward(x, kernel_size_[0], kernel_size_[1], stride_[0], stride_[1],
                                                               padding_[0], padding_[1]);
                return torch::autograd::attach_cudnn_node(
                    y, std::make_shared<torch::autograd::CudnnMaxPool2dBackward>(x, y.detach(), kernel_size_, stride_, padding_),
                    {input});
            }
#endif
            return detail::pool_on_host(input, [&](const Tensor& x) {
                return detail::max_pool2d_cpu(x, kernel_size_, stride_, padding_, dilation_, ceil_mode_);
            });
        }
#endif
        return detail::max_pool2d_cpu(input, kernel_size_, stride_, padding_, dilation_, ceil_mode_);
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << "kernel_size=(" << kernel_size_[0] << ", " << kernel_size_[1] << ")"
           << ", stride=(" << stride_[0] << ", " << stride_[1] << ")";
        return ss.str();
    }

    // Accessors (ONNX export)
    const std::array<int64_t, 2>& kernel_size() const { return kernel_size_; }
    const std::array<int64_t, 2>& stride() const { return stride_; }
    const std::array<int64_t, 2>& padding() const { return padding_; }
    const std::array<int64_t, 2>& dilation() const { return dilation_; }
    bool ceil_mode() const { return ceil_mode_; }

private:
    std::array<int64_t, 2> kernel_size_;
    std::array<int64_t, 2> stride_;
    std::array<int64_t, 2> padding_;
    std::array<int64_t, 2> dilation_;
    bool ceil_mode_;
};

// ============================================================================
// AvgPool1d
// ============================================================================

class AvgPool1d : public Module {
public:
    AvgPool1d(
        int64_t kernel_size,
        int64_t stride = 0,
        int64_t padding = 0,
        bool ceil_mode = false,
        bool count_include_pad = true
    )
        : Module("AvgPool1d")
        , kernel_size_(kernel_size)
        , stride_(stride == 0 ? kernel_size : stride)
        , padding_(padding)
        , ceil_mode_(ceil_mode)
        , count_include_pad_(count_include_pad)
    {}

    Tensor forward(const Tensor& input) override {
        auto f = [&](const Tensor& x) {
            return detail::from_2d(detail::avg_pool2d_cpu(detail::as_2d(x), {1, kernel_size_}, {1, stride_},
                                                          {0, padding_}, ceil_mode_, count_include_pad_));
        };
#ifdef PT_USE_CUDA
        if (input.is_cuda()) return detail::pool_on_host(input, f);
#endif
        return f(input);
    }

private:
    int64_t kernel_size_;
    int64_t stride_;
    int64_t padding_;
    bool ceil_mode_;
    bool count_include_pad_;
};

// ============================================================================
// AvgPool2d
// ============================================================================

class AvgPool2d : public Module {
public:
    AvgPool2d(
        int64_t kernel_size,
        int64_t stride = 0,
        int64_t padding = 0,
        bool ceil_mode = false,
        bool count_include_pad = true
    )
        : Module("AvgPool2d")
        , kernel_size_({kernel_size, kernel_size})
        , stride_({stride == 0 ? kernel_size : stride, stride == 0 ? kernel_size : stride})
        , padding_({padding, padding})
        , ceil_mode_(ceil_mode)
        , count_include_pad_(count_include_pad)
    {}

    Tensor forward(const Tensor& input) override {
        auto f = [&](const Tensor& x) {
            return detail::avg_pool2d_cpu(x, kernel_size_, stride_, padding_, ceil_mode_, count_include_pad_);
        };
#ifdef PT_USE_CUDA
        if (input.is_cuda()) return detail::pool_on_host(input, f);
#endif
        return f(input);
    }

    // Accessors (ONNX export)
    const std::array<int64_t, 2>& kernel_size() const { return kernel_size_; }
    const std::array<int64_t, 2>& stride() const { return stride_; }
    const std::array<int64_t, 2>& padding() const { return padding_; }
    bool ceil_mode() const { return ceil_mode_; }
    bool count_include_pad() const { return count_include_pad_; }

private:
    std::array<int64_t, 2> kernel_size_;
    std::array<int64_t, 2> stride_;
    std::array<int64_t, 2> padding_;
    bool ceil_mode_;
    bool count_include_pad_;
};

// ============================================================================
// AdaptiveAvgPool1d
// ============================================================================

class AdaptiveAvgPool1d : public Module {
public:
    explicit AdaptiveAvgPool1d(int64_t output_size)
        : Module("AdaptiveAvgPool1d"), output_size_(output_size) {}

    Tensor forward(const Tensor& input) override {
        auto f = [&](const Tensor& x) {
            return detail::from_2d(detail::adaptive_avg_pool2d_cpu(detail::as_2d(x), 1, output_size_));
        };
#ifdef PT_USE_CUDA
        if (input.is_cuda()) return detail::pool_on_host(input, f);
#endif
        return f(input);
    }

private:
    int64_t output_size_;
};

// ============================================================================
// AdaptiveAvgPool2d
// ============================================================================

class AdaptiveAvgPool2d : public Module {
public:
    AdaptiveAvgPool2d(int64_t output_size)
        : Module("AdaptiveAvgPool2d")
        , output_size_({output_size, output_size}) {}

    AdaptiveAvgPool2d(std::array<int64_t, 2> output_size)
        : Module("AdaptiveAvgPool2d")
        , output_size_(output_size) {}

    Tensor forward(const Tensor& input) override {
        auto f = [&](const Tensor& x) {
            return detail::adaptive_avg_pool2d_cpu(x, output_size_[0], output_size_[1]);
        };
#ifdef PT_USE_CUDA
        // No native kernel: host computation (graph kept across the copies; the
        // previous bounce re-uploaded a detached result).
        if (input.is_cuda()) return detail::pool_on_host(input, f);
#endif
        return f(input);
    }

private:
    std::array<int64_t, 2> output_size_;
};

// ============================================================================
// AdaptiveMaxPool2d
// ============================================================================

class AdaptiveMaxPool2d : public Module {
public:
    AdaptiveMaxPool2d(int64_t output_size)
        : Module("AdaptiveMaxPool2d")
        , output_size_({output_size, output_size}) {}

    Tensor forward(const Tensor& input) override {
        auto f = [&](const Tensor& x) {
            return detail::adaptive_max_pool2d_cpu(x, output_size_[0], output_size_[1]);
        };
#ifdef PT_USE_CUDA
        if (input.is_cuda()) return detail::pool_on_host(input, f);
#endif
        return f(input);
    }

private:
    std::array<int64_t, 2> output_size_;
};

// ============================================================================
// GlobalAvgPool (convenience alias)
// ============================================================================

using GlobalAvgPool1d = AdaptiveAvgPool1d;

class GlobalAvgPool2d : public AdaptiveAvgPool2d {
public:
    GlobalAvgPool2d() : AdaptiveAvgPool2d(1) {}
};

} // namespace nn
} // namespace torch
