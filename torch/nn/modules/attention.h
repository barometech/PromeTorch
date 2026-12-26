#pragma once

#include "torch/nn/module.h"
#include "torch/nn/modules/linear.h"
#include "torch/nn/modules/autograd_helpers.h"
#include "torch/nn/functional.h"
#include "torch/csrc/autograd/autograd.h"
#include <cmath>
#include <limits>
#include <random>

#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#endif

namespace torch {
namespace nn {

// ============================================================================
// MultiheadAttention - Multi-Head Attention mechanism
// ============================================================================
// Allows the model to jointly attend to information from different
// representation subspaces.
//
// MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O
// where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
//
// Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
//
// Autograd: the whole forward is composed of autograd-aware ops (mm / bmm /
// narrow / reshape / transpose / softmax / masked_fill / dropout-mul), so
// in_proj_weight, in_proj_bias, out_proj.weight, out_proj.bias, query, key and
// value all receive gradients. (Before audit A04 the forward used raw loops and
// plain Tensor::mm/reshape: no parameter of the module was trainable.)
//
// CUDA: there is no native attention kernel on this path; CUDA inputs are
// computed on the host. The device copies go through to_device_autograd, so the
// graph (including CUDA parameters) is preserved across the bounce (R04).
//
// Masks (PyTorch conventions):
//   attn_mask        [L, S] or [N*num_heads, L, S]; float = additive,
//                    bool = True means "not allowed to attend".
//   key_padding_mask [N, S]; bool True / float > 0.5 means "padding".
//   Masked (bool / padding) positions are filled with -1e9 rather than -inf:
//   a row whose keys are ALL masked yields a uniform distribution instead of
//   PyTorch's NaN (framework convention, kept from the previous implementation).

class MultiheadAttention : public Module {
public:
    MultiheadAttention(
        int64_t embed_dim,
        int64_t num_heads,
        double dropout = 0.0,
        bool bias = true,
        bool add_bias_kv = false,
        bool add_zero_attn = false,
        int64_t kdim = 0,
        int64_t vdim = 0,
        bool batch_first = false
    )
        : Module("MultiheadAttention")
        , embed_dim_(embed_dim)
        , num_heads_(num_heads)
        , dropout_(dropout)
        , bias_(bias)
        , add_zero_attn_(add_zero_attn)
        , batch_first_(batch_first)
        , kdim_(kdim == 0 ? embed_dim : kdim)
        , vdim_(vdim == 0 ? embed_dim : vdim)
        , head_dim_(num_heads > 0 ? embed_dim / num_heads : 0)
    {
        if (num_heads <= 0 || embed_dim % num_heads != 0) {
            throw std::runtime_error(
                "embed_dim must be divisible by num_heads"
            );
        }
        // These options were previously accepted and silently ignored (the module
        // computed plain attention). Refuse explicitly instead of computing
        // something other than what was requested.
        PT_CHECK_MSG(!add_bias_kv, "MultiheadAttention: add_bias_kv=true is not supported");
        PT_CHECK_MSG(!add_zero_attn, "MultiheadAttention: add_zero_attn=true is not supported");
        PT_CHECK_MSG(kdim_ == embed_dim && vdim_ == embed_dim,
                     "MultiheadAttention: kdim/vdim different from embed_dim are not supported "
                     "(no separate q/k/v projection weights)");
        PT_CHECK_MSG(dropout >= 0.0 && dropout < 1.0,
                     "MultiheadAttention: dropout must be in [0, 1)");

        // In-projection weights (combined for efficiency)
        // W_q, W_k, W_v each of size [embed_dim, *dim]
        Tensor in_proj_weight = at::empty({3 * embed_dim, embed_dim});
        register_parameter("in_proj_weight", Parameter(in_proj_weight));

        if (bias) {
            Tensor in_proj_bias = at::empty({3 * embed_dim});
            register_parameter("in_proj_bias", Parameter(in_proj_bias));
        }

        // Out-projection
        Tensor out_proj_weight = at::empty({embed_dim, embed_dim});
        register_parameter("out_proj.weight", Parameter(out_proj_weight));

        if (bias) {
            Tensor out_proj_bias = at::empty({embed_dim});
            register_parameter("out_proj.bias", Parameter(out_proj_bias));
        }

        reset_parameters();
    }

    void reset_parameters() override {
        // Xavier uniform initialization
        double fan_in = static_cast<double>(embed_dim_);
        double std = std::sqrt(2.0 / (fan_in + embed_dim_));
        double bound = std::sqrt(3.0) * std;

        auto* in_proj_weight = get_parameter("in_proj_weight");
        if (in_proj_weight && in_proj_weight->defined()) {
            Tensor w = in_proj_weight->data();
            float* data = w.mutable_data_ptr<float>();
            init::detail::uniform_fill(data, w.numel(), -bound, bound);
        }

        auto* out_proj_weight = get_parameter("out_proj.weight");
        if (out_proj_weight && out_proj_weight->defined()) {
            Tensor w = out_proj_weight->data();
            float* data = w.mutable_data_ptr<float>();
            init::detail::uniform_fill(data, w.numel(), -bound, bound);
        }

        if (bias_) {
            auto* in_proj_bias = get_parameter("in_proj_bias");
            if (in_proj_bias && in_proj_bias->defined()) {
                in_proj_bias->data().zero_();
            }
            auto* out_proj_bias = get_parameter("out_proj.bias");
            if (out_proj_bias && out_proj_bias->defined()) {
                out_proj_bias->data().zero_();
            }
        }
    }

    // Forward with query, key, value
    // Input shapes (when batch_first=False):
    //   query: [L, N, E], key: [S, N, E], value: [S, N, E]
    // Input shapes (when batch_first=True):
    //   query: [N, L, E], key: [N, S, E], value: [N, S, E]
    // Returns: ([L, N, E] or [N, L, E], weights [N, L, S] (averaged) or
    //           [N, num_heads, L, S]; undefined when need_weights=false)
    std::pair<Tensor, Tensor> forward_attention(
        const Tensor& query,
        const Tensor& key,
        const Tensor& value,
        const Tensor& attn_mask = Tensor(),
        const Tensor& key_padding_mask = Tensor(),
        bool need_weights = true,
        bool average_attn_weights = true
    ) {
        const Tensor& W  = get_parameter("in_proj_weight")->data();
        const Tensor& Wo = get_parameter("out_proj.weight")->data();
        Tensor b, bo;
        if (bias_) {
            b  = get_parameter("in_proj_bias")->data();
            bo = get_parameter("out_proj.bias")->data();
        }
#ifdef PT_USE_CUDA
#ifdef PT_CUDA_INDEXING
        const auto here = [&](const Tensor& t) {
            return !t.defined() || (t.is_cuda() && t.device() == query.device() && t.dtype() == c10::ScalarType::Float);
        };
        if (query.is_cuda() && query.numel() > 0 && key.numel() > 0 && here(query) && here(key) && here(value) && here(W) &&
            here(b) && here(Wo) && here(bo)) {
            const c10::Device mask_device = attn_mask.defined() && attn_mask.dtype() == c10::ScalarType::Float
                                                ? query.device() : c10::Device(c10::DeviceType::CPU);   // bool masks are merged on the host
            return forward_attention_impl(query, key, value, detail::copy_to_device(attn_mask, mask_device),
                                          detail::copy_to_device(key_padding_mask, c10::Device(c10::DeviceType::CPU)),
                                          W, b, Wo, bo, need_weights, average_attn_weights);
        }
#endif
        if (query.is_cuda() || key.is_cuda() || value.is_cuda() || W.is_cuda()) {
            // R04: other dtypes and mixed devices. Compute on the host,
            // but move inputs AND parameters through differentiable copies so
            // gradients reach the CUDA leaves (previously: parameter data was
            // swapped for detached CPU copies and the result re-uploaded with
            // at::to_cuda -> the graph ended at the CUDA output).
            const c10::Device host(c10::DeviceType::CPU);
            const c10::Device dev = query.is_cuda() ? query.device() : W.device();
            auto h = [&](const Tensor& t) { return detail::to_device_autograd(t, host); };
            auto r = forward_attention_impl(
                h(query), h(key), h(value),
                detail::copy_to_device(attn_mask, host),
                detail::copy_to_device(key_padding_mask, host),
                h(W), h(b), h(Wo), h(bo),
                need_weights, average_attn_weights);
            Tensor out = detail::to_device_autograd(r.first, dev);
            Tensor w = r.second.defined() ? detail::to_device_autograd(r.second, dev) : Tensor();
            return {out, w};
        }
#endif
        return forward_attention_impl(
            query, key, value, attn_mask, key_padding_mask,
            W, b, Wo, bo, need_weights, average_attn_weights);
    }

private:
    // Build a [N*H, L, S] bool "masked" tensor from a bool attn_mask and/or a
    // key padding mask; returns undefined when neither is present.
    Tensor build_bool_mask(const Tensor& attn_mask_bool, const Tensor& key_padding_mask,
                           int64_t N, int64_t H, int64_t L, int64_t S) const {
        if (!attn_mask_bool.defined() && !key_padding_mask.defined()) return Tensor();
        Tensor m = at::zeros({N * H, L, S}, at::TensorOptions().dtype(c10::ScalarType::Bool));
        bool* md = m.mutable_data_ptr<bool>();
        if (attn_mask_bool.defined()) {
            Tensor am = attn_mask_bool.is_contiguous() ? attn_mask_bool : attn_mask_bool.contiguous();
            const bool* a = am.data_ptr<bool>();
            if (am.dim() == 2) {
                for (int64_t bh = 0; bh < N * H; ++bh)
                    for (int64_t i = 0; i < L * S; ++i)
                        md[bh * L * S + i] = md[bh * L * S + i] || a[i];
            } else {
                for (int64_t i = 0; i < N * H * L * S; ++i) md[i] = md[i] || a[i];
            }
        }
        if (key_padding_mask.defined()) {
            Tensor kpm = key_padding_mask.is_contiguous() ? key_padding_mask : key_padding_mask.contiguous();
            const auto kd = kpm.dtype();
            auto is_pad = [&](int64_t i) -> bool {
                if (kd == c10::ScalarType::Bool) return kpm.data_ptr<bool>()[i];
                if (kd == c10::ScalarType::Float) return kpm.data_ptr<float>()[i] > 0.5f;  // legacy float mask
                return detail::index_at(kpm, i) != 0;                                       // Long / Int
            };
            for (int64_t n = 0; n < N; ++n) {
                for (int64_t s = 0; s < S; ++s) {
                    if (!is_pad(n * S + s)) continue;
                    for (int64_t h = 0; h < H; ++h)
                        for (int64_t l = 0; l < L; ++l)
                            md[((n * H + h) * L + l) * S + s] = true;
                }
            }
        }
        return m;
    }

    std::pair<Tensor, Tensor> forward_attention_impl(
        const Tensor& query,
        const Tensor& key,
        const Tensor& value,
        const Tensor& attn_mask,
        const Tensor& key_padding_mask,
        const Tensor& W,      // [3E, E]
        const Tensor& b,      // [3E] or undefined
        const Tensor& Wo,     // [E, E]
        const Tensor& bo,     // [E] or undefined
        bool need_weights,
        bool average_attn_weights
    ) {
        namespace ag = torch::autograd;
        const int64_t E = embed_dim_, H = num_heads_, D = head_dim_;

        Tensor q = query, k = key, v = value;
        PT_CHECK_MSG(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
                     "MultiheadAttention: query/key/value must be 3D");
        // Convert to [L, N, E] format if batch_first
        if (batch_first_) {
            q = ag::transpose_autograd(q, 0, 1);
            k = ag::transpose_autograd(k, 0, 1);
            v = ag::transpose_autograd(v, 0, 1);
        }
        const int64_t L = q.size(0), N = q.size(1), S = k.size(0);
        PT_CHECK_MSG(q.size(2) == E && k.size(2) == E && v.size(2) == E,
                     "MultiheadAttention: last dim of query/key/value must equal embed_dim");
        PT_CHECK_MSG(k.size(1) == N && v.size(1) == N && v.size(0) == S,
                     "MultiheadAttention: key/value batch or length mismatch");

        // ---- input projections: x [T, N, E] -> [T*N, E] @ W_chunk^T + b_chunk
        auto project = [&](const Tensor& x, int64_t T, int64_t chunk) -> Tensor {
            Tensor x2 = ag::reshape_autograd(x, {T * N, E});
            Tensor Wc = ag::narrow_autograd(W, 0, chunk * E, E);
            Tensor y = ag::mm_autograd(x2, ag::t_autograd(Wc));
            if (b.defined()) y = ag::add_autograd(y, ag::narrow_autograd(b, 0, chunk * E, E));
            return y;
        };
        // [T*N, E] -> [T, N*H, D] -> [N*H, T, D]
        auto heads = [&](const Tensor& x, int64_t T) -> Tensor {
            return ag::transpose_autograd(ag::reshape_autograd(x, {T, N * H, D}), 0, 1);
        };
        Tensor Q = heads(project(q, L, 0), L);
        Tensor K = heads(project(k, S, 1), S);
        Tensor V = heads(project(v, S, 2), S);

        Q = ag::mul_scalar_autograd(Q, at::Scalar(1.0 / std::sqrt(static_cast<double>(D))));
        Tensor scores = ag::bmm_autograd(Q, ag::transpose_autograd(K, 1, 2));   // [N*H, L, S]

        // ---- masks
        Tensor attn_mask_bool;
        if (attn_mask.defined()) {
            PT_CHECK_MSG((attn_mask.dim() == 2 && attn_mask.size(0) == L && attn_mask.size(1) == S) ||
                         (attn_mask.dim() == 3 && attn_mask.size(0) == N * H &&
                          attn_mask.size(1) == L && attn_mask.size(2) == S),
                         "MultiheadAttention: attn_mask must be [L, S] or [N*num_heads, L, S]");
            if (attn_mask.dtype() == c10::ScalarType::Bool) {
                attn_mask_bool = attn_mask;
            } else {
                PT_CHECK_MSG(attn_mask.dtype() == c10::ScalarType::Float,
                             "MultiheadAttention: float attn_mask must be float32");
                scores = ag::add_autograd(scores, attn_mask);     // additive, broadcast over N*H
            }
        }
        if (key_padding_mask.defined()) {
            PT_CHECK_MSG(key_padding_mask.dim() == 2 && key_padding_mask.size(0) == N &&
                         key_padding_mask.size(1) == S,
                         "MultiheadAttention: key_padding_mask must be [N, S]");
        }
        Tensor masked = build_bool_mask(attn_mask_bool, key_padding_mask, N, H, L, S);
        if (masked.defined()) {
            if (scores.is_cuda()) masked = detail::copy_to_device(masked, scores.device());
            scores = ag::masked_fill_autograd(scores, masked, at::Scalar(-1e9));
        }

        // ---- softmax over keys (+ dropout on the attention weights)
        Tensor attn = functional::softmax(scores, -1);                           // [N*H, L, S]
        if (is_training() && dropout_ > 0.0 && attn.is_cuda()) {
            attn = functional::dropout(attn, dropout_, true);
        } else if (is_training() && dropout_ > 0.0) {
            // default generator: reproducible with at::manual_seed
            auto& rng = at::Generator::getDefault();
            std::lock_guard<std::mutex> rng_lock(rng.mutex());
            attn = detail::dropout_autograd(attn, dropout_, rng.engine());
        }

        // ---- attention output and out-projection
        Tensor ctx = ag::bmm_autograd(attn, V);                                   // [N*H, L, D]
        ctx = ag::reshape_autograd(ag::transpose_autograd(ctx, 0, 1), {L * N, E}); // [L*N, E]
        Tensor output = ag::mm_autograd(ctx, ag::t_autograd(Wo));
        if (bo.defined()) output = ag::add_autograd(output, bo);
        output = ag::reshape_autograd(output, {L, N, E});
        if (batch_first_) output = ag::transpose_autograd(output, 0, 1);

        Tensor weights_out;
        if (need_weights) {
            Tensor w4 = ag::reshape_autograd(attn, {N, H, L, S});
            weights_out = average_attn_weights ? ag::mean_autograd(w4, 1, false) : w4;
        }
        return {output, weights_out};
    }

public:
    // Single input forward (self-attention)
    Tensor forward(const Tensor& input) override {
        return forward_attention(input, input, input).first;
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << "embed_dim=" << embed_dim_
           << ", num_heads=" << num_heads_
           << ", dropout=" << dropout_;
        if (batch_first_) ss << ", batch_first=True";
        return ss.str();
    }

    int64_t embed_dim() const { return embed_dim_; }
    int64_t num_heads() const { return num_heads_; }

private:
    int64_t embed_dim_;
    int64_t num_heads_;
    double dropout_;
    bool bias_;
    bool add_zero_attn_;
    bool batch_first_;
    int64_t kdim_;
    int64_t vdim_;
    int64_t head_dim_;
};

// ============================================================================
// Utility: Generate causal mask for autoregressive models
// ============================================================================

inline Tensor generate_square_subsequent_mask(int64_t sz) {
    // Creates an upper-triangular mask of -inf
    // Used for causal (autoregressive) attention
    Tensor mask = at::zeros({sz, sz});
    float* data = mask.mutable_data_ptr<float>();
    constexpr float NEG_INF = -1e9f;

    for (int64_t i = 0; i < sz; ++i) {
        for (int64_t j = i + 1; j < sz; ++j) {
            data[i * sz + j] = NEG_INF;
        }
    }

    return mask;
}

} // namespace nn
} // namespace torch
