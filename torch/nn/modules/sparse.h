#pragma once

#include "../module.h"
#include "../init.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/functions/MathBackward.h"
#include "torch/nn/modules/autograd_helpers.h"
#include <cmath>
#include <cstring>
#include <algorithm>

namespace torch {
namespace nn {
namespace detail {

// EmbeddingBag backward: gradient w.r.t. the weight only.
// Sum / Mean: grad_w[idx] += g[bag] * factor (factor = per-sample weight or 1/count)
// Max:        grad_w[argmax_row[bag, j], j] += g[bag, j]
struct EmbeddingBagBackward : public torch::autograd::Node {
    struct Contrib { int64_t bag; int64_t row; float factor; };
    std::vector<Contrib> contribs_;
    std::vector<int64_t> argmax_;      // [num_bags * dim], -1 = empty bag (max mode)
    bool max_mode_;
    int64_t num_embeddings_, dim_;
    c10::Device device_;
    EmbeddingBagBackward(std::vector<Contrib> c, std::vector<int64_t> am, bool max_mode,
                         int64_t num_embeddings, int64_t dim, const c10::Device& dev)
        : contribs_(std::move(c)), argmax_(std::move(am)), max_mode_(max_mode),
          num_embeddings_(num_embeddings), dim_(dim), device_(dev) {}

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g0 = grads[0];
        if (!g0.defined()) return {Tensor()};
        Tensor g = copy_to_device(g0, c10::Device(c10::DeviceType::CPU));
        g = g.is_contiguous() ? g : g.contiguous();
        const float* gd = g.data_ptr<float>();
        Tensor gw = at::zeros({num_embeddings_, dim_});
        float* gwd = gw.mutable_data_ptr<float>();
        if (max_mode_) {
            const int64_t n = static_cast<int64_t>(argmax_.size());
            for (int64_t i = 0; i < n; ++i) {
                const int64_t r = argmax_[static_cast<size_t>(i)];
                if (r >= 0) gwd[r * dim_ + (i % dim_)] += gd[i];
            }
        } else {
            for (const auto& c : contribs_) {
                const float* gb = gd + c.bag * dim_;
                float* row = gwd + c.row * dim_;
                for (int64_t j = 0; j < dim_; ++j) row[j] += gb[j] * c.factor;
            }
        }
        contribs_.clear();
        argmax_.clear();
        return {copy_to_device(gw, device_)};
    }
    std::string name() const override { return "EmbeddingBagBackward"; }
};

} // namespace detail
} // namespace nn
} // namespace torch

namespace torch {
namespace nn {

namespace detail {

// Rows of `weight` selected by `input` (PyTorch semantics): output input.shape + [D].
// The gradient of `weight` goes through the graph (leaf or not).
inline Tensor embedding_lookup(const Tensor& input, const Tensor& weight, int64_t padding_idx,
                               double max_norm, double norm_type) {
    PT_CHECK_MSG(weight.dim() == 2, "embedding: 'weight' must be 2-D");
    PT_CHECK_MSG(weight.dtype() == c10::ScalarType::Float, "embedding: float32 weight expected");
    const int64_t V = weight.size(0), D = weight.size(1);
    const c10::Device host(c10::DeviceType::CPU);

#ifdef PT_CUDA_INDEXING
    if (weight.is_cuda() && max_norm <= 0 && input.numel() > 0) {
        const Tensor index = at::to_cuda_like(input, weight).to(c10::ScalarType::Long).reshape({-1});
        if (!at::cuda_ops::values_in_range(index, 0, V)) {
            throw std::out_of_range("index out of range: num_embeddings is " + std::to_string(V));
        }
        if (Tensor out; at::cuda_ops::try_index_select(weight, 0, index, out)) {
            std::vector<int64_t> shape = input.sizes().vec();
            shape.push_back(D);
            out = out.reshape(shape);
            if (torch::autograd::compute_requires_grad(weight)) {
                auto fn = std::make_shared<torch::autograd::EmbeddingBackward>(
                    index.to(c10::ScalarType::Float), V, D, padding_idx, padding_idx >= 0, weight.device());
                fn->add_input_metadata(weight);
                torch::autograd::set_grad_fn(out, fn);
                out.set_requires_grad(true);
            }
            return out;
        }
    }
#endif

    // Indices: int64 (PyTorch convention), int32, or the framework's legacy float32
    // encoding (index_tensor_cpu); checked before anything is written.
    Tensor idx_t = index_tensor_cpu(input);
    const int64_t n = idx_t.numel();
    for (int64_t i = 0; i < n; ++i) {
        const int64_t idx = index_at(idx_t, i);
        if (idx < 0 || idx >= V) {
            throw std::out_of_range("index out of range: got " + std::to_string(idx) +
                                    " but num_embeddings is " + std::to_string(V));
        }
    }

    Tensor wh = copy_to_device(weight, host);
    if (!wh.is_contiguous()) {
        PT_CHECK_MSG(max_norm <= 0, "embedding: max_norm requires a contiguous weight");
        wh = wh.contiguous();
    }
    if (max_norm > 0) {
        // PyTorch renormalises the looked-up rows of the weight itself, in place
        // (the module used to scale only its output). A CUDA weight keeps its values:
        // the host copy is renormalised, the output is the same.
        float* wd = wh.mutable_data_ptr<float>();
        std::vector<char> seen(static_cast<size_t>(V), 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t idx = index_at(idx_t, i);
            if (seen[static_cast<size_t>(idx)]) continue;
            seen[static_cast<size_t>(idx)] = 1;
            float* row = wd + idx * D;
            double norm = 0.0;
            for (int64_t j = 0; j < D; ++j) {
                const double v = std::fabs(static_cast<double>(row[j]));
                norm += norm_type == 2.0 ? v * v : std::pow(v, norm_type);
            }
            norm = std::pow(norm, 1.0 / norm_type);
            if (norm > max_norm) {
                const float s = static_cast<float>(max_norm / (norm + 1e-7));
                for (int64_t j = 0; j < D; ++j) row[j] *= s;
            }
        }
    }

    std::vector<int64_t> out_sizes = input.sizes().vec();
    out_sizes.push_back(D);
    Tensor output = at::empty(out_sizes);
    const float* wd = wh.data_ptr<float>();
    float* od = output.mutable_data_ptr<float>();
    for (int64_t i = 0; i < n; ++i) {
        std::memcpy(od + i * D, wd + index_at(idx_t, i) * D, static_cast<size_t>(D) * sizeof(float));
    }
    output = copy_to_device(output, weight.device());

    if (torch::autograd::compute_requires_grad(weight)) {
        auto fn = std::make_shared<torch::autograd::EmbeddingBackward>(
            to_index_float(input), V, D, padding_idx, padding_idx >= 0, weight.device());
        fn->add_input_metadata(weight);
        torch::autograd::set_grad_fn(output, fn);
        output.set_requires_grad(true);
    }
    return output;
}

} // namespace detail

// ============================================================================
// Embedding - A simple lookup table that stores embeddings of a fixed dictionary
// ============================================================================
// This module is often used to store word embeddings and retrieve them using indices.
// The input to the module is a list of indices, and the output is the corresponding
// word embeddings.
//
// Shape:
//   Input: (*) where * means any number of dimensions
//   Output: (*, H) where H = embedding_dim
//
// Attributes:
//   weight (Tensor): the learnable weights of the module of shape (num_embeddings, embedding_dim)

class Embedding : public Module {
private:
    int64_t num_embeddings_;
    int64_t embedding_dim_;
    int64_t padding_idx_;
    bool has_padding_idx_;
    double max_norm_;
    bool has_max_norm_;
    double norm_type_;
    bool scale_grad_by_freq_;
    bool sparse_;

public:
    Embedding(
        int64_t num_embeddings,
        int64_t embedding_dim,
        int64_t padding_idx = -1,          // -1 means no padding
        double max_norm = -1.0,             // -1 means no max_norm
        double norm_type = 2.0,
        bool scale_grad_by_freq = false,
        bool sparse = false
    ) : num_embeddings_(num_embeddings),
        embedding_dim_(embedding_dim),
        padding_idx_(padding_idx),
        has_padding_idx_(padding_idx >= 0),
        max_norm_(max_norm),
        has_max_norm_(max_norm > 0),
        norm_type_(norm_type),
        scale_grad_by_freq_(scale_grad_by_freq),
        sparse_(sparse) {

        if (num_embeddings <= 0) {
            throw std::invalid_argument("num_embeddings must be positive");
        }
        if (embedding_dim <= 0) {
            throw std::invalid_argument("embedding_dim must be positive");
        }
        if (has_padding_idx_ && (padding_idx_ < 0 || padding_idx_ >= num_embeddings_)) {
            throw std::invalid_argument(
                "padding_idx must be within num_embeddings, got " + std::to_string(padding_idx_)
            );
        }
        // Previously accepted and silently ignored (it changes gradient values).
        if (scale_grad_by_freq_) {
            throw std::invalid_argument("Embedding: scale_grad_by_freq=true is not supported");
        }

        // Initialize weight
        Tensor weight = at::empty({num_embeddings, embedding_dim});
        init::normal_(weight, 0.0, 1.0);

        // Zero out padding index if specified
        if (has_padding_idx_) {
            float* data = weight.mutable_data_ptr<float>();
            for (int64_t i = 0; i < embedding_dim_; ++i) {
                data[padding_idx_ * embedding_dim_ + i] = 0.0f;
            }
        }

        register_parameter("weight", Parameter(weight));
    }

    // Create from pretrained embeddings
    static std::shared_ptr<Embedding> from_pretrained(
        const Tensor& embeddings,
        bool freeze = true,
        int64_t padding_idx = -1,
        double max_norm = -1.0,
        double norm_type = 2.0,
        bool scale_grad_by_freq = false,
        bool sparse = false
    ) {
        if (embeddings.dim() != 2) {
            throw std::invalid_argument("Embeddings must be 2D");
        }

        int64_t num_embeddings = embeddings.size(0);
        int64_t embedding_dim = embeddings.size(1);

        auto embedding = std::make_shared<Embedding>(
            num_embeddings, embedding_dim, padding_idx,
            max_norm, norm_type, scale_grad_by_freq, sparse
        );

        // Copy pretrained weights
        embedding->get_parameter("weight")->data().copy_(embeddings);

        // Optionally freeze
        if (freeze) {
            embedding->get_parameter("weight")->set_requires_grad(false);
        }

        return embedding;
    }

    // Input (*) of indices -> output (*, embedding_dim)
    Tensor forward(const Tensor& input) override {
        return detail::embedding_lookup(input, get_parameter("weight")->data(),
                                        has_padding_idx_ ? padding_idx_ : -1,
                                        has_max_norm_ ? max_norm_ : -1.0, norm_type_);
    }

    std::string name() const override { return "Embedding"; }

    int64_t num_embeddings() const { return num_embeddings_; }
    int64_t embedding_dim() const { return embedding_dim_; }
    int64_t padding_idx() const { return padding_idx_; }
    bool has_padding_idx() const { return has_padding_idx_; }
};

// ============================================================================
// EmbeddingBag Mode
// ============================================================================

enum class EmbeddingBagMode {
    Sum,
    Mean,
    Max
};

// ============================================================================
// EmbeddingBag - Computes sums/means of bags of embeddings
// ============================================================================
// Computes sums or means of "bags" of embeddings, without instantiating
// the intermediate embeddings. For bags of constant length and no per_sample_weights,
// this is more efficient than creating an embedding and then reducing.
//
// Shape:
//   Input: (B, sequence_length) or 1D tensor of indices with offsets
//   Output: (B, embedding_dim)

class EmbeddingBag : public Module {
private:
    int64_t num_embeddings_;
    int64_t embedding_dim_;
    double max_norm_;
    bool has_max_norm_;
    double norm_type_;
    bool scale_grad_by_freq_;
    EmbeddingBagMode mode_;
    bool sparse_;
    bool include_last_offset_;
    int64_t padding_idx_;
    bool has_padding_idx_;

public:
    EmbeddingBag(
        int64_t num_embeddings,
        int64_t embedding_dim,
        double max_norm = -1.0,
        double norm_type = 2.0,
        bool scale_grad_by_freq = false,
        EmbeddingBagMode mode = EmbeddingBagMode::Mean,
        bool sparse = false,
        bool include_last_offset = false,
        int64_t padding_idx = -1
    ) : num_embeddings_(num_embeddings),
        embedding_dim_(embedding_dim),
        max_norm_(max_norm),
        has_max_norm_(max_norm > 0),
        norm_type_(norm_type),
        scale_grad_by_freq_(scale_grad_by_freq),
        mode_(mode),
        sparse_(sparse),
        include_last_offset_(include_last_offset),
        padding_idx_(padding_idx),
        has_padding_idx_(padding_idx >= 0) {

        if (num_embeddings <= 0) {
            throw std::invalid_argument("num_embeddings must be positive");
        }
        if (embedding_dim <= 0) {
            throw std::invalid_argument("embedding_dim must be positive");
        }

        // Initialize weight
        Tensor weight = at::empty({num_embeddings, embedding_dim});
        init::normal_(weight, 0.0, 1.0);

        // Zero out padding index if specified
        if (has_padding_idx_) {
            float* data = weight.mutable_data_ptr<float>();
            for (int64_t i = 0; i < embedding_dim_; ++i) {
                data[padding_idx_ * embedding_dim_ + i] = 0.0f;
            }
        }

        register_parameter("weight", Parameter(weight));
    }

    // Forward with 2D input (batch of sequences with same length)
    Tensor forward(const Tensor& input) override {
        if (input.dim() == 1) {
            throw std::runtime_error(
                "EmbeddingBag with 1D input requires offsets tensor. "
                "Use forward_with_offsets() instead."
            );
        }

        if (input.dim() != 2) {
            throw std::runtime_error(
                "EmbeddingBag: Expected 1D or 2D input, got " +
                std::to_string(input.dim()) + "D"
            );
        }

        int64_t batch_size = input.size(0);
        int64_t seq_length = input.size(1);

        return forward_impl(input, batch_size, seq_length, nullptr);
    }

    // Forward with 1D input and offsets
    Tensor forward_with_offsets(
        const Tensor& input,
        const Tensor& offsets,
        const Tensor* per_sample_weights = nullptr
    ) {
        if (input.dim() != 1) {
            throw std::runtime_error("With offsets, input must be 1D");
        }
        if (offsets.dim() != 1) {
            throw std::runtime_error("offsets must be 1D");
        }

        Tensor idx = detail::index_tensor_cpu(input);
        Tensor offs = detail::index_tensor_cpu(offsets);
        const int64_t num_indices = idx.numel();
        int64_t num_bags = offs.numel();
        if (include_last_offset_) num_bags -= 1;
        PT_CHECK_MSG(num_bags >= 0, "EmbeddingBag: offsets is empty");
        std::vector<std::pair<int64_t, int64_t>> bags(static_cast<size_t>(num_bags));
        for (int64_t bag = 0; bag < num_bags; ++bag) {
            const int64_t start = detail::index_at(offs, bag);
            const int64_t end = (bag + 1 < offs.numel()) ? detail::index_at(offs, bag + 1) : num_indices;
            PT_CHECK_MSG(start >= 0 && start <= end && end <= num_indices,
                         "EmbeddingBag: offsets must be non-decreasing and within the input");
            bags[static_cast<size_t>(bag)] = {start, end};
        }
        return forward_bags(idx, bags, per_sample_weights);
    }

    std::string name() const override { return "EmbeddingBag"; }

    int64_t num_embeddings() const { return num_embeddings_; }
    int64_t embedding_dim() const { return embedding_dim_; }
    EmbeddingBagMode mode() const { return mode_; }

private:
    Tensor forward_impl(
        const Tensor& input,
        int64_t batch_size,
        int64_t seq_length,
        const float* per_sample_weights
    ) {
        PT_CHECK_MSG(per_sample_weights == nullptr, "EmbeddingBag: per_sample_weights via forward_impl is unsupported");
        Tensor idx = detail::index_tensor_cpu(input);
        std::vector<std::pair<int64_t, int64_t>> bags(static_cast<size_t>(batch_size));
        for (int64_t b = 0; b < batch_size; ++b) bags[static_cast<size_t>(b)] = {b * seq_length, (b + 1) * seq_length};
        return forward_bags(idx, bags, nullptr);
    }

    // Shared bag reduction with autograd (EmbeddingBagBackward). Before audit A04
    // EmbeddingBag had no backward (weight frozen), read Long indices as float
    // bits, counted padding entries in the Mean divisor for offsets input, left
    // -inf in empty Max bags and applied per_sample_weights in every mode.
    Tensor forward_bags(const Tensor& idx, const std::vector<std::pair<int64_t, int64_t>>& bags,
                        const Tensor* per_sample_weights) {
        const Tensor& weight = get_parameter("weight")->data();
        Tensor w_cpu = detail::copy_to_device(weight, c10::Device(c10::DeviceType::CPU));
        w_cpu = w_cpu.is_contiguous() ? w_cpu : w_cpu.contiguous();
        const float* weight_data = w_cpu.data_ptr<float>();
        Tensor psw;
        if (per_sample_weights) {
            PT_CHECK_MSG(mode_ == EmbeddingBagMode::Sum,
                         "EmbeddingBag: per_sample_weights is only supported for mode=Sum");
            PT_CHECK_MSG(per_sample_weights->numel() == idx.numel(),
                         "EmbeddingBag: per_sample_weights must have the same number of elements as input");
            psw = detail::copy_to_device(*per_sample_weights, c10::Device(c10::DeviceType::CPU)).contiguous();
        }
        const float* sw = psw.defined() ? psw.data_ptr<float>() : nullptr;
        const int64_t num_bags = static_cast<int64_t>(bags.size());
        const int64_t D = embedding_dim_;
        Tensor output = at::zeros({num_bags, D});
        float* out = output.mutable_data_ptr<float>();
        const bool need_grad = torch::autograd::GradMode::is_enabled() && weight.requires_grad();
        std::vector<detail::EmbeddingBagBackward::Contrib> contribs;
        std::vector<int64_t> argmax;
        if (need_grad && mode_ == EmbeddingBagMode::Max) argmax.assign(static_cast<size_t>(num_bags * D), -1);

        for (int64_t bag = 0; bag < num_bags; ++bag) {
            const int64_t start = bags[static_cast<size_t>(bag)].first;
            const int64_t end = bags[static_cast<size_t>(bag)].second;
            float* ob = out + bag * D;
            int64_t valid = 0;
            for (int64_t i = start; i < end; ++i) {
                const int64_t r = detail::index_at(idx, i);
                if (has_padding_idx_ && r == padding_idx_) continue;
                if (r < 0 || r >= num_embeddings_) throw std::out_of_range("EmbeddingBag: index out of range");
                const float f = sw ? sw[i] : 1.0f;
                const float* wr = weight_data + r * D;
                if (mode_ == EmbeddingBagMode::Max) {
                    for (int64_t j = 0; j < D; ++j) {
                        if (valid == 0 || wr[j] > ob[j]) {
                            ob[j] = wr[j];
                            if (need_grad) argmax[static_cast<size_t>(bag * D + j)] = r;
                        }
                    }
                } else {
                    for (int64_t j = 0; j < D; ++j) ob[j] += wr[j] * f;
                    if (need_grad) contribs.push_back({bag, r, f});
                }
                ++valid;
            }
            if (mode_ == EmbeddingBagMode::Mean && valid > 0) {
                const float inv = 1.0f / static_cast<float>(valid);
                for (int64_t j = 0; j < D; ++j) ob[j] *= inv;
                if (need_grad) {
                    for (auto it = contribs.rbegin(); it != contribs.rend() && it->bag == bag; ++it) it->factor *= inv;
                }
            }
        }
        if (need_grad) {
            auto fn = std::make_shared<detail::EmbeddingBagBackward>(
                std::move(contribs), std::move(argmax), mode_ == EmbeddingBagMode::Max,
                num_embeddings_, D, weight.device());
            fn->add_input_metadata(weight);
            torch::autograd::set_grad_fn(output, fn);
            output.set_requires_grad(true);
        }
        return detail::to_device_autograd(output, weight.device());   // graph kept for CUDA weights
    }
};

// ============================================================================
// One-Hot Encoding (utility function, not a module)
// ============================================================================

inline Tensor one_hot(const Tensor& indices, int64_t num_classes = -1) {
    // Find max index if num_classes not specified
    Tensor idx = detail::index_tensor_cpu(indices);
    if (num_classes < 0) {
        int64_t max_idx = 0;
        for (int64_t i = 0; i < idx.numel(); ++i) {
            max_idx = std::max(max_idx, detail::index_at(idx, i));
        }
        num_classes = max_idx + 1;
    }

    // Create output shape: indices_shape + [num_classes]
    std::vector<int64_t> output_sizes = indices.sizes().vec();
    output_sizes.push_back(num_classes);

    Tensor output = at::zeros(output_sizes);
    float* output_data = output.mutable_data_ptr<float>();

    int64_t num_indices = idx.numel();

    for (int64_t i = 0; i < num_indices; ++i) {
        int64_t k = detail::index_at(idx, i);
        PT_CHECK_MSG(k >= 0 && k < num_classes,
                     "one_hot: class values must be non-negative and smaller than num_classes");
        output_data[i * num_classes + k] = 1.0f;
    }

    return output;
}

} // namespace nn
} // namespace torch
