#pragma once

#include "torch/csrc/autograd/node.h"
#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/native/cpu/ConvLoops.h"
#include "aten/src/ATen/native/cpu/NormLoops.h"
#include <array>
#include <vector>
#include <cstring>

namespace torch {
namespace autograd {

using at::Tensor;

// ============================================================================
// Convolution backward (1D/2D/3D, plain and transposed)
// ============================================================================
// The kernels are in aten/src/ATen/native/cpu/ConvLoops.h. `shape` describes the convolution from
// the image to the patches; for a transposed convolution the module's input is the patch side.
struct ConvBackward : public Node {
    using Shape = at::native::detail::ConvShape;

    ConvBackward(const char* name, const Tensor& input, const Tensor& weight, bool has_bias,
                 const Shape& shape, bool transposed)
        : name_(name), input_(input), weight_(weight), has_bias_(has_bias), shape_(shape), transposed_(transposed) {}

    void release_saved_tensors() override { input_ = Tensor(); weight_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        if (!grads[0].defined()) return {Tensor(), Tensor(), Tensor()};
        namespace nd = at::native::detail;
        const Tensor go = grads[0].contiguous(), x = input_.contiguous(), w = weight_.contiguous();
        const float* gd = go.data_ptr<float>();
        const float* xd = x.data_ptr<float>();
        const float* wd = w.data_ptr<float>();
        Tensor gx, gw, gb;
        if (should_compute_output(0)) {
            gx = transposed_ ? at::empty(x.sizes()) : at::zeros(x.sizes());
            if (transposed_) nd::conv_forward(shape_, gd, wd, nullptr, gx.mutable_data_ptr<float>());
            else nd::conv_grad_x(shape_, gd, wd, gx.mutable_data_ptr<float>());
        }
        if (should_compute_output(1)) {
            gw = at::zeros(w.sizes());
            nd::conv_grad_w(shape_, transposed_ ? gd : xd, transposed_ ? xd : gd, gw.mutable_data_ptr<float>());
        }
        if (has_bias_ && should_compute_output(2)) {
            const int64_t C = go.size(1), S = go.size(0) * C > 0 ? go.numel() / (go.size(0) * C) : 0;
            gb = at::zeros({C});
            for (int64_t n = 0; n < go.size(0); ++n)
                for (int64_t c = 0; c < C; ++c) gb.mutable_data_ptr<float>()[c] += at::native::hot::sum_loop(gd + (n * C + c) * S, S);
        }
        return {gx, gw, gb};
    }

    std::string name() const override { return name_; }

private:
    const char* name_;
    Tensor input_, weight_;
    bool has_bias_;
    Shape shape_;
    bool transposed_;
};

// ============================================================================
// BatchNorm2d Backward
// ============================================================================
// Forward: y = gamma * (x - mean) / sqrt(var + eps) + beta
// Backward (training mode with batch stats):
//   dx = (1/sqrt(var+eps)) * gamma * (dout - mean(dout) - x_hat * mean(dout * x_hat))
//   dgamma = sum(dout * x_hat, dims={0,2,3})
//   dbeta  = sum(dout, dims={0,2,3})
//   where x_hat = (x - mean) / sqrt(var + eps)
// ============================================================================

struct BatchNorm2dBackward : public Node {
    Tensor saved_input_;
    Tensor saved_weight_;  // gamma
    std::vector<float> saved_mean_;
    std::vector<float> saved_var_;
    double eps_;
    bool affine_;

    BatchNorm2dBackward(const Tensor& input, const Tensor& weight,
                        std::vector<float> mean, std::vector<float> var,
                        double eps, bool affine)
        : saved_input_(input), saved_weight_(weight)
        , saved_mean_(std::move(mean)), saved_var_(std::move(var))
        , eps_(eps), affine_(affine)
    {}

    void release_saved_tensors() override {
        saved_input_ = Tensor();
        saved_weight_ = Tensor();
        saved_mean_.clear();
        saved_var_.clear();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];  // [N, C, H, W]
        if (!grad_output.defined()) {
            return {Tensor(), Tensor(), Tensor()};
        }

        Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
        Tensor input = saved_input_.is_contiguous() ? saved_input_ : saved_input_.contiguous();

#ifdef PT_USE_CUDA
        // Bounce to CPU for the reference implementation below.
        const bool was_cuda = go.is_cuda() || input.is_cuda();
        if (go.is_cuda())    go    = at::to_cpu(go);
        if (input.is_cuda()) input = at::to_cpu(input);
        Tensor weight_cpu;
        if (affine_ && saved_weight_.defined()) {
            weight_cpu = saved_weight_.is_cuda() ? at::to_cpu(saved_weight_) : saved_weight_;
        }
#endif

        int64_t N = input.size(0);
        int64_t C = input.size(1);
        int64_t H = input.size(2);
        int64_t W = input.size(3);
        int64_t spatial = H * W;
        int64_t count = N * spatial;

        const float* go_data = go.data_ptr<float>();
        const float* in_data = input.data_ptr<float>();

        const float* gamma = nullptr;
        if (affine_ && saved_weight_.defined()) {
#ifdef PT_USE_CUDA
            gamma = weight_cpu.data_ptr<float>();
#else
            gamma = saved_weight_.data_ptr<float>();
#endif
        }

        // --- grad_input ---
        Tensor grad_input = at::zeros({N, C, H, W});
        float* gi_data = grad_input.mutable_data_ptr<float>();

        // --- grad_weight (gamma) and grad_bias (beta) ---
        Tensor grad_weight, grad_bias;
        float* gw_data = nullptr;
        float* gb_data = nullptr;
        if (affine_) {
            grad_weight = at::zeros({C});
            grad_bias = at::zeros({C});
            gw_data = grad_weight.mutable_data_ptr<float>();
            gb_data = grad_bias.mutable_data_ptr<float>();
        }

        at::native::detail::parallel_units(C, 2 * count, [&](int64_t begin, int64_t end) {
            auto add = [](double a, double b) { return a + b; };
            for (int64_t c = begin; c < end; ++c) {
                const float mean_c = saved_mean_[c];
                const float inv_std = 1.0f / std::sqrt(saved_var_[c] + static_cast<float>(eps_));
                const float g = (affine_ && gamma) ? gamma[c] : 1.0f;
                double sum_dout = 0.0, sum_dout_xhat = 0.0;
                for (int64_t n = 0; n < N; ++n) {
                    const float* d = go_data + (n * C + c) * spatial;
                    const float* x = in_data + (n * C + c) * spatial;
                    sum_dout += at::native::detail::fold_run<double>(d, spatial, 0.0, add);
                    sum_dout_xhat += at::native::detail::fold_map<double>(spatial, 0.0, [&](int64_t i) {
                        return static_cast<double>(d[i] * ((x[i] - mean_c) * inv_std)); }, add);
                }
                if (affine_) {
                    gw_data[c] = static_cast<float>(sum_dout_xhat);
                    gb_data[c] = static_cast<float>(sum_dout);
                }
                // grad_input = gamma * inv_std * (dout - mean(dout) - x_hat * mean(dout * x_hat))
                const float mean_dout = static_cast<float>(sum_dout / static_cast<double>(count));
                const float mean_dout_xhat = static_cast<float>(sum_dout_xhat / static_cast<double>(count));
                for (int64_t n = 0; n < N; ++n) {
                    const float* d = go_data + (n * C + c) * spatial;
                    const float* x = in_data + (n * C + c) * spatial;
                    float* o = gi_data + (n * C + c) * spatial;
                    PT_IVDEP
                    for (int64_t i = 0; i < spatial; ++i) {
                        o[i] = g * inv_std * (d[i] - mean_dout - (x[i] - mean_c) * inv_std * mean_dout_xhat);
                    }
                }
            }
        });

        saved_mean_.clear();
        saved_var_.clear();

#ifdef PT_USE_CUDA
        if (was_cuda) {
            const Tensor& on = grads[0].is_cuda() ? grads[0] : saved_input_;
            grad_input = at::to_cuda_like(grad_input, on);
            if (grad_weight.defined()) grad_weight = at::to_cuda_like(grad_weight, on);
            if (grad_bias.defined())   grad_bias   = at::to_cuda_like(grad_bias, on);
        }
#endif
        return {grad_input, grad_weight, grad_bias};
    }

    std::string name() const override { return "BatchNorm2dBackward"; }
};

// ============================================================================
// MaxPool2d Backward
// ============================================================================
// Forward saved argmax indices. Backward scatters gradient to max positions.
// ============================================================================

struct MaxPool2dBackward : public Node {
    Tensor saved_indices_;  // [N, C, OH, OW] — flattened index into input spatial
    int64_t in_height_, in_width_;
    int64_t channels_;
    int64_t batch_size_;

    MaxPool2dBackward(const Tensor& indices, int64_t batch_size, int64_t channels,
                      int64_t in_height, int64_t in_width)
        : saved_indices_(indices), batch_size_(batch_size), channels_(channels)
        , in_height_(in_height), in_width_(in_width)
    {}

    void release_saved_tensors() override {
        saved_indices_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];  // [N, C, OH, OW]
        if (!grad_output.defined()) return {Tensor()};

        Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
        Tensor indices = saved_indices_.is_contiguous() ? saved_indices_ : saved_indices_.contiguous();

        int64_t N = batch_size_;
        int64_t C = channels_;
        int64_t out_H = go.size(2), out_W = go.size(3);
        int64_t out_spatial = out_H * out_W;
        int64_t in_spatial = in_height_ * in_width_;

        Tensor grad_input = at::zeros({N, C, in_height_, in_width_});
        float* gi_data = grad_input.mutable_data_ptr<float>();
        const float* go_data = go.data_ptr<float>();
        const float* idx_data = indices.data_ptr<float>();  // stored as float for compatibility

        at::native::detail::parallel_units(N * C, out_spatial, [&](int64_t begin, int64_t end) {
            for (int64_t u = begin; u < end; ++u) {
                float* plane = gi_data + u * in_spatial;
                for (int64_t j = u * out_spatial; j < (u + 1) * out_spatial; ++j) {
                    plane[static_cast<int64_t>(idx_data[j])] += go_data[j];
                }
            }
        });

        return {grad_input};
    }

    std::string name() const override { return "MaxPool2dBackward"; }
};

// ============================================================================
// AvgPool2d Backward
// ============================================================================
// Backward: distribute gradient evenly across the pooling window
// ============================================================================

struct AvgPool2dBackward : public Node {
    int64_t batch_size_, channels_;
    int64_t in_height_, in_width_;
    std::array<int64_t, 2> kernel_size_, stride_, padding_;
    bool count_include_pad_;

    AvgPool2dBackward(int64_t batch_size, int64_t channels,
                      int64_t in_height, int64_t in_width,
                      std::array<int64_t, 2> kernel_size,
                      std::array<int64_t, 2> stride,
                      std::array<int64_t, 2> padding,
                      bool count_include_pad)
        : batch_size_(batch_size), channels_(channels)
        , in_height_(in_height), in_width_(in_width)
        , kernel_size_(kernel_size), stride_(stride), padding_(padding)
        , count_include_pad_(count_include_pad)
    {}

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];  // [N, C, OH, OW]
        if (!grad_output.defined()) return {Tensor()};

        Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();

        int64_t out_H = go.size(2), out_W = go.size(3);
        int64_t pool_size = kernel_size_[0] * kernel_size_[1];

        Tensor grad_input = at::zeros({batch_size_, channels_, in_height_, in_width_});
        float* gi_data = grad_input.mutable_data_ptr<float>();
        const float* go_data = go.data_ptr<float>();

        at::native::detail::parallel_units(batch_size_ * channels_, out_H * out_W * pool_size, [&](int64_t begin, int64_t end) {
            for (int64_t u = begin; u < end; ++u) {
                for (int64_t oh = 0; oh < out_H; ++oh) {
                    for (int64_t ow = 0; ow < out_W; ++ow) {
                        float grad_val = go_data[(u * out_H + oh) * out_W + ow];

                        // PyTorch divisor rule (avg_pool2d): the window is clipped
                        // to the padded input [.., H + pad) for count_include_pad and to
                        // the input for the exclusive count. Identical to the plain
                        // kernel size unless the window runs past the padding
                        // (ceil_mode=true, supported since audit A04).
                        int64_t hs = oh * stride_[0] - padding_[0];
                        int64_t ws = ow * stride_[1] - padding_[1];
                        int64_t he = std::min(hs + kernel_size_[0], in_height_ + padding_[0]);
                        int64_t we = std::min(ws + kernel_size_[1], in_width_ + padding_[1]);
                        const int64_t padded_count = (he - hs) * (we - ws);
                        hs = std::max<int64_t>(hs, 0);
                        ws = std::max<int64_t>(ws, 0);
                        he = std::min(he, in_height_);
                        we = std::min(we, in_width_);
                        const int64_t count = std::max<int64_t>((he - hs) * (we - ws), 0);
                        int64_t divisor = count_include_pad_ ? padded_count : std::max(count, int64_t(1));
                        float distributed = grad_val / static_cast<float>(divisor);

                        // Distribute gradient
                        for (int64_t ih = hs; ih < he; ++ih) {
                            float* row = gi_data + (u * in_height_ + ih) * in_width_;
                            for (int64_t iw = ws; iw < we; ++iw) row[iw] += distributed;
                        }
                    }
                }
            }
        });

        return {grad_input};
    }

    std::string name() const override { return "AvgPool2dBackward"; }
};

// ============================================================================
// LayerNorm Backward
// ============================================================================
// y = (x - mean) / sqrt(var + eps) * gamma + beta
// grad_input, grad_weight, grad_bias

struct LayerNormBackward : public Node {
    Tensor saved_input_;
    Tensor saved_weight_;  // gamma, may be empty if !elementwise_affine
    int64_t norm_size_;
    double eps_;
    bool elementwise_affine_;
    // Shape of weight/bias (= normalized_shape). Gradients are returned with this
    // shape; before audit A04 they were flat [norm_size] even for a
    // multi-dimensional normalized_shape (param.grad had the wrong shape).
    std::vector<int64_t> weight_shape_;

    LayerNormBackward(const Tensor& input, const Tensor& weight,
                      int64_t norm_size, double eps, bool elementwise_affine,
                      std::vector<int64_t> weight_shape = {})
        : saved_input_(input), saved_weight_(weight)
        , norm_size_(norm_size), eps_(eps)
        , elementwise_affine_(elementwise_affine)
        , weight_shape_(std::move(weight_shape))
    {}

    void release_saved_tensors() override {
        saved_input_ = Tensor();
        saved_weight_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];
        if (!grad_output.defined()) {
            return {Tensor(), Tensor(), Tensor()};
        }

        Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
        Tensor input = saved_input_.is_contiguous() ? saved_input_ : saved_input_.contiguous();

        int64_t total = input.numel();
        int64_t batch_size = total / norm_size_;

        const float* go_data = go.data_ptr<float>();
        const float* in_data = input.data_ptr<float>();
        const float* gamma = nullptr;
        if (elementwise_affine_ && saved_weight_.defined()) {
            gamma = saved_weight_.data_ptr<float>();
        }

        Tensor grad_input = at::zeros(input.sizes().vec());
        float* gi_data = grad_input.mutable_data_ptr<float>();

        Tensor grad_weight, grad_bias;
        float* gw_data = nullptr;
        float* gb_data = nullptr;
        if (elementwise_affine_) {
            std::vector<int64_t> wshape = weight_shape_.empty()
                ? std::vector<int64_t>{norm_size_} : weight_shape_;
            grad_weight = at::zeros(wshape);
            grad_bias = at::zeros(wshape);
            gw_data = grad_weight.mutable_data_ptr<float>();
            gb_data = grad_bias.mutable_data_ptr<float>();
        }

        at::native::detail::run_norm_backward({batch_size, norm_size_, /*span=*/1, /*sets=*/1, eps_},
                                              in_data, go_data, gamma, gi_data, gw_data, gb_data);
        return {grad_input, grad_weight, grad_bias};
    }

    std::string name() const override { return "LayerNormBackward"; }
};

// ============================================================================
// GroupNorm Backward
// ============================================================================
// y = (x - mean_g) / sqrt(var_g + eps) * gamma + beta
// where mean_g, var_g are computed per (N, group)

struct GroupNormBackward : public Node {
    Tensor saved_input_;
    Tensor saved_weight_;  // gamma [C], may be empty
    int64_t num_groups_;
    double eps_;
    bool affine_;

    GroupNormBackward(const Tensor& input, const Tensor& weight,
                     int64_t num_groups, double eps, bool affine)
        : saved_input_(input), saved_weight_(weight)
        , num_groups_(num_groups), eps_(eps), affine_(affine)
    {}

    void release_saved_tensors() override {
        saved_input_ = Tensor();
        saved_weight_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];
        if (!grad_output.defined()) {
            return {Tensor(), Tensor(), Tensor()};
        }

        Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
        Tensor input = saved_input_.is_contiguous() ? saved_input_ : saved_input_.contiguous();

        int64_t N = input.size(0);
        int64_t C = input.size(1);
        int64_t spatial = input.numel() / (N * C);
        int64_t channels_per_group = C / num_groups_;
        int64_t group_size = channels_per_group * spatial;

        const float* go_data = go.data_ptr<float>();
        const float* in_data = input.data_ptr<float>();
        const float* gamma = nullptr;
        if (affine_ && saved_weight_.defined()) {
            gamma = saved_weight_.data_ptr<float>();
        }

        Tensor grad_input = at::zeros(input.sizes().vec());
        float* gi_data = grad_input.mutable_data_ptr<float>();

        Tensor grad_weight, grad_bias;
        float* gw_data = nullptr;
        float* gb_data = nullptr;
        if (affine_) {
            grad_weight = at::zeros({C});
            grad_bias = at::zeros({C});
            gw_data = grad_weight.mutable_data_ptr<float>();
            gb_data = grad_bias.mutable_data_ptr<float>();
        }

        at::native::detail::run_norm_backward({N * num_groups_, group_size, /*span=*/spatial, /*sets=*/num_groups_, eps_},
                                              in_data, go_data, gamma, gi_data, gw_data, gb_data);
        return {grad_input, grad_weight, grad_bias};
    }

    std::string name() const override { return "GroupNormBackward"; }
};

} // namespace autograd
} // namespace torch
