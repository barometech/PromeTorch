#pragma once

#include "../module.h"
#include "torch/csrc/autograd/autograd.h"
#include <mutex>
#include <random>

namespace torch {
namespace nn {

// ============================================================================
// Dropout - Randomly zeroes elements during training
// ============================================================================
// During training, randomly zeroes some of the elements of the input tensor
// with probability p using samples from a Bernoulli distribution.
// The outputs are scaled by a factor of 1/(1-p) during training.
// This means that during evaluation the module simply computes an identity function.
//
// AUTOGRAD: Uses mul_autograd with a mask tensor so gradients flow through.

class Dropout : public Module {
private:
    double p_;
    bool inplace_;

public:
    explicit Dropout(double p = 0.5, bool inplace = false)
        : p_(p), inplace_(inplace) {
        if (p_ < 0.0 || p_ > 1.0) {
            throw std::invalid_argument(
                "dropout probability has to be between 0 and 1, but got " + std::to_string(p_)
            );
        }
    }

    Tensor forward(const Tensor& input) override {
        if (!is_training() || p_ == 0.0) {
            return input;
        }

        if (p_ == 1.0) {
            return torch::autograd::mul_scalar_autograd(input, at::Scalar(0.0));   // keeps the graph
        }

        // Generate mask on CPU (random number generation)
        Tensor mask = at::empty(input.sizes());
        float* mask_data = mask.mutable_data_ptr<float>();
        int64_t numel = input.numel();

        std::bernoulli_distribution dist(1.0 - p_);
        float scale = static_cast<float>(1.0 / (1.0 - p_));

        {
            // default generator: controlled by at::manual_seed / get_rng_state
            auto& rng = at::Generator::getDefault();
            std::lock_guard<std::mutex> rng_lock(rng.mutex());
            for (int64_t i = 0; i < numel; ++i) {
                mask_data[i] = dist(rng.engine()) ? scale : 0.0f;
            }
        }

#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            mask = at::to_cuda_like(mask, input);
        }
#endif

        // Use mul_autograd so gradients flow through dropout
        return torch::autograd::mul_autograd(input, mask);
    }

    std::string name() const override { return "Dropout"; }

    double p() const { return p_; }
    bool inplace() const { return inplace_; }
};

// ============================================================================
// Dropout1d - Randomly zeroes entire channels (for 3D input: NCL)
// ============================================================================
// Randomly zero out entire channels (a channel is a 1D feature map).
// Each channel will be zeroed out independently on every forward call
// with probability p using samples from a Bernoulli distribution.

class Dropout1d : public Module {
private:
    double p_;
    bool inplace_;

public:
    explicit Dropout1d(double p = 0.5, bool inplace = false)
        : p_(p), inplace_(inplace) {
        if (p_ < 0.0 || p_ > 1.0) {
            throw std::invalid_argument(
                "dropout probability has to be between 0 and 1, but got " + std::to_string(p_)
            );
        }
    }

    Tensor forward(const Tensor& input) override {
        if (input.dim() != 2 && input.dim() != 3) {
            throw std::runtime_error(
                "Dropout1d: Expected 2D or 3D input (NC or NCL), got " +
                std::to_string(input.dim()) + "D"
            );
        }

        if (!is_training() || p_ == 0.0) {
            return input;
        }

        if (p_ == 1.0) {
            return torch::autograd::mul_scalar_autograd(input, at::Scalar(0.0));   // keeps the graph
        }

        // Create channel-wise mask: drop entire channels
        int64_t batch_size = input.size(0);
        int64_t channels = input.size(1);
        int64_t length = input.dim() == 3 ? input.size(2) : 1;

        // Build mask tensor with same shape as input
        Tensor mask = at::empty(input.sizes());
        float* mask_data = mask.mutable_data_ptr<float>();

        std::bernoulli_distribution dist(1.0 - p_);
        float scale = static_cast<float>(1.0 / (1.0 - p_));

        {
            // default generator: controlled by at::manual_seed / get_rng_state
            auto& rng = at::Generator::getDefault();
            std::lock_guard<std::mutex> rng_lock(rng.mutex());
            for (int64_t b = 0; b < batch_size; ++b) {
                for (int64_t c = 0; c < channels; ++c) {
                    float val = dist(rng.engine()) ? scale : 0.0f;
                    int64_t channel_offset = (b * channels + c) * length;
                    for (int64_t l = 0; l < length; ++l) {
                        mask_data[channel_offset + l] = val;
                    }
                }
            }
        }

#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            mask = at::to_cuda_like(mask, input);
        }
#endif

        // Use mul_autograd so gradients flow through dropout
        return torch::autograd::mul_autograd(input, mask);
    }

    std::string name() const override { return "Dropout1d"; }

    double p() const { return p_; }
    bool inplace() const { return inplace_; }
};

// ============================================================================
// Dropout2d - Randomly zeroes entire channels (for 4D input: NCHW)
// ============================================================================
// Randomly zero out entire channels (a channel is a 2D feature map).
// Each channel will be zeroed out independently on every forward call
// with probability p using samples from a Bernoulli distribution.
// Usually the input comes from Conv2d modules.

class Dropout2d : public Module {
private:
    double p_;
    bool inplace_;

public:
    explicit Dropout2d(double p = 0.5, bool inplace = false)
        : p_(p), inplace_(inplace) {
        if (p_ < 0.0 || p_ > 1.0) {
            throw std::invalid_argument(
                "dropout probability has to be between 0 and 1, but got " + std::to_string(p_)
            );
        }
    }

    Tensor forward(const Tensor& input) override {
        if (input.dim() != 3 && input.dim() != 4) {
            throw std::runtime_error(
                "Dropout2d: Expected 3D or 4D input (NCH or NCHW), got " +
                std::to_string(input.dim()) + "D"
            );
        }

        if (!is_training() || p_ == 0.0) {
            return input;
        }

        if (p_ == 1.0) {
            return torch::autograd::mul_scalar_autograd(input, at::Scalar(0.0));   // keeps the graph
        }

        // Create channel-wise mask: drop entire channels
        int64_t batch_size = input.size(0);
        int64_t channels = input.size(1);
        int64_t height = input.size(2);
        int64_t width = input.dim() == 4 ? input.size(3) : 1;
        int64_t spatial_size = height * width;

        // Build mask tensor with same shape as input
        Tensor mask = at::empty(input.sizes());
        float* mask_data = mask.mutable_data_ptr<float>();

        std::bernoulli_distribution dist(1.0 - p_);
        float scale = static_cast<float>(1.0 / (1.0 - p_));

        {
            // default generator: controlled by at::manual_seed / get_rng_state
            auto& rng = at::Generator::getDefault();
            std::lock_guard<std::mutex> rng_lock(rng.mutex());
            for (int64_t b = 0; b < batch_size; ++b) {
                for (int64_t c = 0; c < channels; ++c) {
                    float val = dist(rng.engine()) ? scale : 0.0f;
                    int64_t channel_offset = (b * channels + c) * spatial_size;
                    for (int64_t s = 0; s < spatial_size; ++s) {
                        mask_data[channel_offset + s] = val;
                    }
                }
            }
        }

#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            mask = at::to_cuda_like(mask, input);
        }
#endif

        // Use mul_autograd so gradients flow through dropout
        return torch::autograd::mul_autograd(input, mask);
    }

    std::string name() const override { return "Dropout2d"; }

    double p() const { return p_; }
    bool inplace() const { return inplace_; }
};

// ============================================================================
// Dropout3d - Randomly zeroes entire channels (for 5D input: NCDHW)
// ============================================================================
// Randomly zero out entire channels (a channel is a 3D feature map).
// Each channel will be zeroed out independently on every forward call
// with probability p using samples from a Bernoulli distribution.
// Usually the input comes from Conv3d modules.

class Dropout3d : public Module {
private:
    double p_;
    bool inplace_;

public:
    explicit Dropout3d(double p = 0.5, bool inplace = false)
        : p_(p), inplace_(inplace) {
        if (p_ < 0.0 || p_ > 1.0) {
            throw std::invalid_argument(
                "dropout probability has to be between 0 and 1, but got " + std::to_string(p_)
            );
        }
    }

    Tensor forward(const Tensor& input) override {
        if (input.dim() != 4 && input.dim() != 5) {
            throw std::runtime_error(
                "Dropout3d: Expected 4D or 5D input (NCDH or NCDHW), got " +
                std::to_string(input.dim()) + "D"
            );
        }

        if (!is_training() || p_ == 0.0) {
            return input;
        }

        if (p_ == 1.0) {
            return torch::autograd::mul_scalar_autograd(input, at::Scalar(0.0));   // keeps the graph
        }

        // Create channel-wise mask: drop entire channels
        int64_t batch_size = input.size(0);
        int64_t channels = input.size(1);
        int64_t depth = input.size(2);
        int64_t height = input.size(3);
        int64_t width = input.dim() == 5 ? input.size(4) : 1;
        int64_t spatial_size = depth * height * width;

        // Build mask tensor with same shape as input
        Tensor mask = at::empty(input.sizes());
        float* mask_data = mask.mutable_data_ptr<float>();

        std::bernoulli_distribution dist(1.0 - p_);
        float scale = static_cast<float>(1.0 / (1.0 - p_));

        {
            // default generator: controlled by at::manual_seed / get_rng_state
            auto& rng = at::Generator::getDefault();
            std::lock_guard<std::mutex> rng_lock(rng.mutex());
            for (int64_t b = 0; b < batch_size; ++b) {
                for (int64_t c = 0; c < channels; ++c) {
                    float val = dist(rng.engine()) ? scale : 0.0f;
                    int64_t channel_offset = (b * channels + c) * spatial_size;
                    for (int64_t s = 0; s < spatial_size; ++s) {
                        mask_data[channel_offset + s] = val;
                    }
                }
            }
        }

#ifdef PT_USE_CUDA
        if (input.is_cuda()) {
            mask = at::to_cuda_like(mask, input);
        }
#endif

        // Use mul_autograd so gradients flow through dropout
        return torch::autograd::mul_autograd(input, mask);
    }

    std::string name() const override { return "Dropout3d"; }

    double p() const { return p_; }
    bool inplace() const { return inplace_; }
};

namespace detail {

// out = a * (x * keep + alpha' * (1 - keep)) + b, one Bernoulli draw per `block`
// consecutive elements. Built from autograd ops: dropped elements get a zero gradient.
inline Tensor alpha_dropout(const Tensor& input, double p, int64_t block) {
    constexpr double kAlphaPrime = -1.6732632423543772848170429916717 * 1.0507009873554804934193349852946;
    if (input.numel() == 0) return input;
    if (p == 1.0) return torch::autograd::mul_scalar_autograd(input, at::Scalar(0.0));
    const double a = 1.0 / std::sqrt((1.0 - p) * (1.0 + p * kAlphaPrime * kAlphaPrime));
    const double b = -a * p * kAlphaPrime;
    Tensor scale = at::empty(input.sizes());
    Tensor shift = at::empty(input.sizes());
    float* s = scale.mutable_data_ptr<float>();
    float* t = shift.mutable_data_ptr<float>();
    const float kept_scale = static_cast<float>(a), kept_shift = static_cast<float>(b);
    const float dropped = static_cast<float>(a * kAlphaPrime + b);
    std::bernoulli_distribution dist(1.0 - p);
    {
        // default generator: controlled by at::manual_seed / get_rng_state
        auto& rng = at::Generator::getDefault();
        std::lock_guard<std::mutex> rng_lock(rng.mutex());
        for (int64_t i = 0; i < input.numel(); i += block) {
            const bool keep = dist(rng.engine());
            std::fill(s + i, s + i + block, keep ? kept_scale : 0.0f);
            std::fill(t + i, t + i + block, keep ? kept_shift : dropped);
        }
    }
    scale = at::detail::on_device_of(scale.to(input.dtype()), input);
    shift = at::detail::on_device_of(shift.to(input.dtype()), input);
    return torch::autograd::add_autograd(torch::autograd::mul_autograd(input, scale), shift);
}

}  // namespace detail

// ============================================================================
// AlphaDropout - Alpha Dropout for SELU activations
// ============================================================================
// Applies Alpha Dropout over the input.
// Alpha Dropout is a type of Dropout that maintains the self-normalizing property.
// For an input with zero mean and unit standard deviation, the output of
// Alpha Dropout maintains the original mean and standard deviation of the input.
// Alpha Dropout goes hand-in-hand with SELU activation function.
//
// During training, it randomly sets some elements to the negative saturation value
// -lambda * alpha where:
//   lambda ≈ 1.0507
//   alpha ≈ 1.6733

class AlphaDropout : public Module {
private:
    double p_;
    bool inplace_;


public:
    explicit AlphaDropout(double p = 0.5, bool inplace = false)
        : p_(p), inplace_(inplace) {
        if (p_ < 0.0 || p_ > 1.0) {
            throw std::invalid_argument(
                "dropout probability has to be between 0 and 1, but got " + std::to_string(p_)
            );
        }
    }

    Tensor forward(const Tensor& input) override {
        if (!is_training() || p_ == 0.0) {
            return input;
        }

        return detail::alpha_dropout(input, p_, /*block=*/1);
    }

    std::string name() const override { return "AlphaDropout"; }

    double p() const { return p_; }
    bool inplace() const { return inplace_; }
};

// ============================================================================
// FeatureAlphaDropout - Alpha Dropout that drops entire channels
// ============================================================================
// Randomly masks out entire channels (feature maps) using Alpha Dropout.
// Each channel will be masked independently on every forward call
// with probability p.

class FeatureAlphaDropout : public Module {
private:
    double p_;
    bool inplace_;


public:
    explicit FeatureAlphaDropout(double p = 0.5, bool inplace = false)
        : p_(p), inplace_(inplace) {
        if (p_ < 0.0 || p_ > 1.0) {
            throw std::invalid_argument(
                "dropout probability has to be between 0 and 1, but got " + std::to_string(p_)
            );
        }
    }

    Tensor forward(const Tensor& input) override {
        if (input.dim() < 2) {
            throw std::runtime_error(
                "FeatureAlphaDropout: Expected at least 2D input, got " +
                std::to_string(input.dim()) + "D"
            );
        }

        if (!is_training() || p_ == 0.0) {
            return input;
        }

        // One draw per (sample, channel).
        return detail::alpha_dropout(input, p_, input.numel() / (input.size(0) * input.size(1)));
    }

    std::string name() const override { return "FeatureAlphaDropout"; }

    double p() const { return p_; }
    bool inplace() const { return inplace_; }
};

} // namespace nn
} // namespace torch
