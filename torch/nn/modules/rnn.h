#pragma once

#include "torch/nn/module.h"
#include "torch/nn/modules/linear.h"
#include "torch/nn/modules/autograd_helpers.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "aten/src/ATen/native/cpu/PromeBLAS.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

// Этот include обязан оставаться под старым условием: именно CuDNNRNN.h
// определяет PT_CUDNN_RNN_UNAVAILABLE (cuDNN 9 удалил legacy RNN API),
// на который опираются четыре блока ниже.
#if defined(PT_USE_CUDA) && defined(PT_USE_CUDNN)
#include "aten/src/ATen/cudnn/CuDNNRNN.h"
#include <cuda_runtime.h>
#endif

namespace torch {
namespace nn {

using at::Tensor;
// Note: Do NOT use 'using' for autograd functions here — pir.h defines
// duplicate names in torch::nn, which causes ambiguity. Use fully qualified calls.

#if defined(PT_USE_CUDA) && defined(PT_USE_CUDNN) && !defined(PT_CUDNN_RNN_UNAVAILABLE)
namespace detail {

// Copy a host-side (or CUDA-side) weight tensor into a cuDNN flat-params slot.
// `src` is assumed contiguous with exactly `slot.nelem` elements.
inline void _copy_into_rnn_slot(const at::cudnn::RNNLinLayerSlot& slot,
                                const Tensor& src)
{
    if (!src.defined() || slot.ptr == nullptr || slot.nelem == 0) return;
    cudaMemcpyKind kind = src.is_cuda() ? cudaMemcpyDeviceToDevice
                                        : cudaMemcpyHostToDevice;
    cudaMemcpy(slot.ptr, src.data_ptr<float>(),
               slot.nelem * sizeof(float), kind);
}

// Build a flat cuDNN params blob out of per-layer {W_ih, W_hh, b_ih, b_hh}
// tuples. `gates_per_layer` is 1 (RNN), 3 (GRU), or 4 (LSTM); must match
// cfg.type. For each layer/direction we expect 4 tensors ordered:
//   W_ih [gates*H, in_size], W_hh [gates*H, H], b_ih [gates*H], b_hh [gates*H]
// The W_ih/W_hh rows are concatenated [gate0 ; gate1 ; ...] in PyTorch order,
// which matches cuDNN linear-layer indexing for LSTM (i,f,g,o) and GRU (r,z,n).
inline Tensor _pack_cudnn_rnn_params(
    const at::cudnn::CuDNNRNNConfig& cfg,
    int gates_per_layer,
    const std::vector<Tensor>& W_ih_list,  // size = num_layers * dirs
    const std::vector<Tensor>& W_hh_list,
    const std::vector<Tensor>& b_ih_list,  // may contain undefined Tensors
    const std::vector<Tensor>& b_hh_list)
{
    size_t bytes = at::cudnn::cudnn_rnn_flat_params_size(cfg);
    int64_t nelem = static_cast<int64_t>(bytes / sizeof(float));
    Tensor flat = at::empty({nelem},
        at::TensorOptions().dtype(c10::ScalarType::Float).device(W_ih_list.at(0).device()));
    cudaMemset(flat.mutable_data_ptr<void>(), 0, bytes);

    int dirs = cfg.num_directions();
    int64_t H = cfg.hidden_size;

    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        for (int dir = 0; dir < dirs; ++dir) {
            int ld = layer * dirs + dir;
            for (int g = 0; g < gates_per_layer; ++g) {
                // Slice W_ih row range [g*H : (g+1)*H] from the full matrix.
                // We copy the entire gate block by pointer arithmetic on the
                // contiguous matrix — so require contiguous tensors.
                const Tensor& W_ih = W_ih_list[ld];
                const Tensor& W_hh = W_hh_list[ld];
                Tensor W_ih_c = W_ih.contiguous();
                Tensor W_hh_c = W_hh.contiguous();

                int64_t in_size  = W_ih_c.size(1);
                int64_t hid_size = W_hh_c.size(1);

                auto slot_ih = at::cudnn::cudnn_rnn_get_lin_layer_matrix(
                    flat, cfg, layer, dir, g);
                auto slot_hh = at::cudnn::cudnn_rnn_get_lin_layer_matrix(
                    flat, cfg, layer, dir, g + gates_per_layer);

                // W_ih gate block: rows [g*H .. (g+1)*H) → H * in_size floats
                cudaMemcpyKind kind_ih = W_ih_c.is_cuda() ? cudaMemcpyDeviceToDevice
                                                         : cudaMemcpyHostToDevice;
                cudaMemcpy(slot_ih.ptr,
                           W_ih_c.data_ptr<float>() + g * H * in_size,
                           H * in_size * sizeof(float), kind_ih);

                cudaMemcpyKind kind_hh = W_hh_c.is_cuda() ? cudaMemcpyDeviceToDevice
                                                         : cudaMemcpyHostToDevice;
                cudaMemcpy(slot_hh.ptr,
                           W_hh_c.data_ptr<float>() + g * H * hid_size,
                           H * hid_size * sizeof(float), kind_hh);

                // Biases (if present): single gate block of H floats.
                if (b_ih_list[ld].defined()) {
                    Tensor b_ih_c = b_ih_list[ld].contiguous();
                    auto slot_b_ih = at::cudnn::cudnn_rnn_get_lin_layer_bias(
                        flat, cfg, layer, dir, g);
                    cudaMemcpyKind k = b_ih_c.is_cuda() ? cudaMemcpyDeviceToDevice
                                                       : cudaMemcpyHostToDevice;
                    cudaMemcpy(slot_b_ih.ptr,
                               b_ih_c.data_ptr<float>() + g * H,
                               H * sizeof(float), k);
                }
                if (b_hh_list[ld].defined()) {
                    Tensor b_hh_c = b_hh_list[ld].contiguous();
                    auto slot_b_hh = at::cudnn::cudnn_rnn_get_lin_layer_bias(
                        flat, cfg, layer, dir, g + gates_per_layer);
                    cudaMemcpyKind k = b_hh_c.is_cuda() ? cudaMemcpyDeviceToDevice
                                                       : cudaMemcpyHostToDevice;
                    cudaMemcpy(slot_b_hh.ptr,
                               b_hh_c.data_ptr<float>() + g * H,
                               H * sizeof(float), k);
                }
            }
        }
    }
    return flat;
}

} // namespace detail
#endif // PT_USE_CUDA && PT_USE_CUDNN

namespace detail {

// [N, T, F] (batch_first) or [T, N, F] -> contiguous time-major [T, N, F], graph kept.
inline Tensor rnn_time_major(const Tensor& input, bool batch_first) {
    PT_CHECK_MSG(input.dim() == 3, "RNN: expected a 3D input");
    if (!batch_first) return input;
    Tensor t = torch::autograd::transpose_autograd(input, 0, 1);
    return torch::autograd::reshape_autograd(t, t.sizes().vec());
}

inline Tensor rnn_batch_major(const Tensor& out, bool batch_first) {
    if (!batch_first) return out;
    Tensor t = torch::autograd::transpose_autograd(out, 0, 1);
    return torch::autograd::reshape_autograd(t, t.sizes().vec());
}

// Multi-layer, optionally bidirectional recurrence built from autograd ops.
// init[idx] is the initial state (h) or (h, c) of cell idx = layer*dirs + dir;
// step(idx, x_t, state) returns the new state; state[0] is the emitted h.
// Returns (top-layer output [T, N, dirs*H], final states per cell).
// (Before audit A04 the sequence was split/stacked with at::native::select /
//  Tensor::unsqueeze / at::native::cat — no graph: output and h_n were detached.)
template <typename StepFn>
inline std::pair<Tensor, std::vector<std::vector<Tensor>>> run_recurrence(
        const Tensor& x, std::vector<std::vector<Tensor>> init,
        int64_t num_layers, int64_t num_dirs, double dropout, bool training,
        StepFn step) {
    namespace ag = torch::autograd;
    Tensor layer_input = x;
    std::vector<std::vector<Tensor>> final_states(static_cast<size_t>(num_layers * num_dirs));
    for (int64_t layer = 0; layer < num_layers; ++layer) {
        std::vector<Tensor> steps = unbind_autograd(layer_input, 0);
        const int64_t T = static_cast<int64_t>(steps.size());
        PT_CHECK_MSG(T > 0, "RNN: empty sequence");
        std::vector<Tensor> outs_f(T), outs_b(T);
        for (int64_t dir = 0; dir < num_dirs; ++dir) {
            const int64_t idx = layer * num_dirs + dir;
            std::vector<Tensor> state = init[static_cast<size_t>(idx)];
            if (dir == 0) {
                for (int64_t t = 0; t < T; ++t) {
                    state = step(idx, steps[t], state);
                    outs_f[t] = ag::unsqueeze_autograd(state[0], 0);
                }
            } else {
                for (int64_t t = T - 1; t >= 0; --t) {
                    state = step(idx, steps[t], state);
                    outs_b[t] = ag::unsqueeze_autograd(state[0], 0);
                }
            }
            final_states[static_cast<size_t>(idx)] = state;
        }
        std::vector<Tensor> per_t(T);
        for (int64_t t = 0; t < T; ++t) {
            per_t[t] = num_dirs == 2 ? ag::cat_autograd({outs_f[t], outs_b[t]}, 2) : outs_f[t];
        }
        layer_input = ag::cat_autograd(per_t, 0);
        // Dropout on the outputs of every layer except the last (PyTorch semantics;
        // the option used to be stored and ignored).
        if (training && dropout > 0.0 && layer + 1 < num_layers) {
            // default generator: reproducible with at::manual_seed
            auto& gen = at::Generator::getDefault();
            std::lock_guard<std::mutex> rng_lock(gen.mutex());
            layer_input = dropout_autograd(layer_input, dropout, gen.engine());
        }
    }
    return {layer_input, final_states};
}

// Stack component k of the final states into [num_layers*dirs, N, H].
inline Tensor rnn_stack_states(const std::vector<std::vector<Tensor>>& st, size_t k) {
    std::vector<Tensor> v;
    v.reserve(st.size());
    for (const auto& s : st) v.push_back(torch::autograd::unsqueeze_autograd(s[k], 0));
    return torch::autograd::cat_autograd(v, 0);
}

} // namespace detail

// ============================================================================
// RNNCellImpl — h' = tanh(W_ih @ x + b_ih + W_hh @ h + b_hh)
// ============================================================================

class RNNCellImpl : public Module {
public:
    RNNCellImpl(int64_t input_size, int64_t hidden_size, bool bias = true)
        : Module("RNNCell")
        , input_size_(input_size)
        , hidden_size_(hidden_size)
    {
        ih_ = std::make_shared<Linear>(input_size, hidden_size, bias);
        hh_ = std::make_shared<Linear>(hidden_size, hidden_size, bias);
        register_module("ih", ih_);
        register_module("hh", hh_);
    }

    // Forward: x [batch, input_size], h [batch, hidden_size] -> h' [batch, hidden_size]
    Tensor forward(const Tensor& input, const Tensor& hx) {
        Tensor gates = torch::autograd::add_autograd((*ih_)(input), (*hh_)(hx));
        return torch::autograd::tanh_autograd(gates);
    }

    // Convenience: forward with zero hidden state
    Tensor forward(const Tensor& input) override {
        Tensor hx = at::zeros({input.size(0), hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        return forward(input, hx);
    }

    int64_t input_size() const { return input_size_; }
    int64_t hidden_size() const { return hidden_size_; }

private:
    int64_t input_size_, hidden_size_;
    std::shared_ptr<Linear> ih_, hh_;
};

// ============================================================================
// LSTMCellImpl — 4 gates: i, f, g, o
// ============================================================================

class LSTMCellImpl : public Module {
public:
    LSTMCellImpl(int64_t input_size, int64_t hidden_size, bool bias = true)
        : Module("LSTMCell")
        , input_size_(input_size)
        , hidden_size_(hidden_size)
    {
        // Combined gates: [4*hidden, input] and [4*hidden, hidden]
        ih_ = std::make_shared<Linear>(input_size, 4 * hidden_size, bias);
        hh_ = std::make_shared<Linear>(hidden_size, 4 * hidden_size, bias);
        register_module("ih", ih_);
        register_module("hh", hh_);
    }

    // Forward: x [batch, input], (h, c) -> (h', c')
    std::pair<Tensor, Tensor> forward_lstm(const Tensor& input, const Tensor& hx, const Tensor& cx) {
        // ================================================================
        // Fast path: no autograd needed (inference / NoGradGuard)
        // Direct sgemm_nt + fused AVX2 gate activations
        // ================================================================
        // Parameters count too: with data inputs and a zero initial state (the
        // usual training setup) the fast path used to be taken and the cell
        // weights never received gradients (audit A04).
        bool need_grad = torch::autograd::GradMode::is_enabled() &&
                         (input.requires_grad() || hx.requires_grad() || cx.requires_grad() ||
                          params_require_grad());
        if (!need_grad && input.dtype() == c10::ScalarType::Float &&
            input.is_cpu() && ih_->get_parameter("weight")->data().is_cpu()) {
            return forward_lstm_fast(input, hx, cx);
        }

        // ================================================================
        // Autograd path: full gradient tracking
        // ================================================================
        // gates = x @ W_ih^T + h @ W_hh^T  [batch, 4*hidden]
        Tensor gates = torch::autograd::add_autograd((*ih_)(input), (*hh_)(hx));

        // Split into 4 gates along last dim (use narrow_autograd for gradient flow!)
        int64_t H = hidden_size_;
        Tensor gates_c = gates.contiguous();

        Tensor i_gate = torch::autograd::sigmoid_autograd(torch::autograd::narrow_autograd(gates_c, 1, 0, H));
        Tensor f_gate = torch::autograd::sigmoid_autograd(torch::autograd::narrow_autograd(gates_c, 1, H, H));
        Tensor g_gate = torch::autograd::tanh_autograd(torch::autograd::narrow_autograd(gates_c, 1, 2 * H, H));
        Tensor o_gate = torch::autograd::sigmoid_autograd(torch::autograd::narrow_autograd(gates_c, 1, 3 * H, H));

        // c' = f * c + i * g
        Tensor c_new = torch::autograd::add_autograd(
            torch::autograd::mul_autograd(f_gate, cx),
            torch::autograd::mul_autograd(i_gate, g_gate));
        // h' = o * tanh(c')
        Tensor h_new = torch::autograd::mul_autograd(o_gate, torch::autograd::tanh_autograd(c_new));

        return {h_new, c_new};
    }

private:
    bool params_require_grad() {
        for (auto* p : parameters()) {
            if (p && p->defined() && p->data().requires_grad()) return true;
        }
        return false;
    }

    // Fast LSTM cell: direct GEMM + fused AVX2 gate activations
    std::pair<Tensor, Tensor> forward_lstm_fast(const Tensor& input, const Tensor& hx, const Tensor& cx) {
        int64_t H = hidden_size_;
        int64_t batch = input.size(0);
        int64_t gates_size = 4 * H;

        // Get weight/bias from Linear submodules
        auto* w_ih = ih_->get_parameter("weight");
        auto* w_hh = hh_->get_parameter("weight");
        const float* W_ih = w_ih->data().data_ptr<float>(); // [4H, input_size]
        const float* W_hh = w_hh->data().data_ptr<float>(); // [4H, hidden_size]

        Tensor x = input.contiguous();
        Tensor h = hx.contiguous();
        Tensor c = cx.contiguous();

        // gates[batch, 4H] = x @ W_ih^T + h @ W_hh^T
        Tensor gates = at::empty({batch, gates_size});
        float* g = gates.mutable_data_ptr<float>();

        // gates = x @ W_ih^T
        at::native::hot::sgemm_nt(batch, input_size_, gates_size, 1.0f,
                                    x.data_ptr<float>(), input_size_,
                                    W_ih, input_size_, 0.0f, g, gates_size);
        // gates += h @ W_hh^T
        at::native::hot::sgemm_nt(batch, hidden_size_, gates_size, 1.0f,
                                    h.data_ptr<float>(), hidden_size_,
                                    W_hh, hidden_size_, 1.0f, g, gates_size);

        // Add biases (fused ih + hh)
        auto* b_ih = ih_->get_parameter("bias");
        auto* b_hh = hh_->get_parameter("bias");
        if (b_ih && b_ih->defined() && b_hh && b_hh->defined()) {
            const float* B_ih = b_ih->data().data_ptr<float>();
            const float* B_hh = b_hh->data().data_ptr<float>();
            for (int64_t i = 0; i < batch; ++i) {
                float* row = g + i * gates_size;
                int64_t j = 0;
                constexpr int W = at::native::tuda::VecF::width;
                for (; j + W <= gates_size; j += W) {
                    auto val = at::native::tuda::VecF::load(row + j);
                    val = val + at::native::tuda::VecF::load(B_ih + j);
                    val = val + at::native::tuda::VecF::load(B_hh + j);
                    val.store(row + j);
                }
                for (; j < gates_size; ++j) row[j] += B_ih[j] + B_hh[j];
            }
        }

        // Fused gate activations: sigmoid(i,f,o) + tanh(g) + cell/hidden update
        Tensor c_new = at::empty({batch, H});
        Tensor h_new = at::empty({batch, H});
        float* c_out = c_new.mutable_data_ptr<float>();
        float* h_out = h_new.mutable_data_ptr<float>();
        const float* c_in = c.data_ptr<float>();

        for (int64_t i = 0; i < batch; ++i) {
            const float* gate_row = g + i * gates_size;
            const float* c_row = c_in + i * H;
            float* cn_row = c_out + i * H;
            float* hn_row = h_out + i * H;
            int64_t j = 0;
            constexpr int W = at::native::tuda::VecF::width;
            for (; j + W <= H; j += W) {
                auto ig = at::native::tuda::sigmoid_vec(at::native::tuda::VecF::load(gate_row + j));
                auto fg = at::native::tuda::sigmoid_vec(at::native::tuda::VecF::load(gate_row + H + j));
                auto gg = at::native::tuda::tanh_vec(at::native::tuda::VecF::load(gate_row + 2*H + j));
                auto og = at::native::tuda::sigmoid_vec(at::native::tuda::VecF::load(gate_row + 3*H + j));
                auto c_old = at::native::tuda::VecF::load(c_row + j);
                auto c_val = at::native::tuda::VecF::fmadd(fg, c_old, ig * gg);
                c_val.store(cn_row + j);
                auto h_val = og * at::native::tuda::tanh_vec(c_val);
                h_val.store(hn_row + j);
            }
            for (; j < H; ++j) {
                float ig = 1.0f / (1.0f + std::exp(-gate_row[j]));
                float fg = 1.0f / (1.0f + std::exp(-gate_row[H + j]));
                float gg = std::tanh(gate_row[2*H + j]);
                float og = 1.0f / (1.0f + std::exp(-gate_row[3*H + j]));
                cn_row[j] = fg * c_row[j] + ig * gg;
                hn_row[j] = og * std::tanh(cn_row[j]);
            }
        }
        return {h_new, c_new};
    }

public:

    // Convenience: single input forward
    Tensor forward(const Tensor& input) override {
        Tensor hx = at::zeros({input.size(0), hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        Tensor cx = at::zeros({input.size(0), hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        auto [h, c] = forward_lstm(input, hx, cx);
        return h;
    }

    int64_t input_size() const { return input_size_; }
    int64_t hidden_size() const { return hidden_size_; }

private:
    int64_t input_size_, hidden_size_;
    std::shared_ptr<Linear> ih_, hh_;
};

// ============================================================================
// GRUCellImpl — reset, update, new gates
// ============================================================================

class GRUCellImpl : public Module {
public:
    GRUCellImpl(int64_t input_size, int64_t hidden_size, bool bias = true)
        : Module("GRUCell")
        , input_size_(input_size)
        , hidden_size_(hidden_size)
    {
        ih_ = std::make_shared<Linear>(input_size, 3 * hidden_size, bias);
        hh_ = std::make_shared<Linear>(hidden_size, 3 * hidden_size, bias);
        register_module("ih", ih_);
        register_module("hh", hh_);
    }

    // Forward: x [batch, input], h [batch, hidden] -> h' [batch, hidden]
    Tensor forward(const Tensor& input, const Tensor& hx) {
        int64_t H = hidden_size_;

        Tensor gi = (*ih_)(input);   // [batch, 3*H]
        Tensor gh = (*hh_)(hx);      // [batch, 3*H]

        Tensor gi_c = gi.contiguous();
        Tensor gh_c = gh.contiguous();

        // r = sigmoid(gi[:, 0:H] + gh[:, 0:H])
        Tensor r = torch::autograd::sigmoid_autograd(torch::autograd::add_autograd(
            torch::autograd::narrow_autograd(gi_c, 1, 0, H),
            torch::autograd::narrow_autograd(gh_c, 1, 0, H)));
        // z = sigmoid(gi[:, H:2H] + gh[:, H:2H])
        Tensor z = torch::autograd::sigmoid_autograd(torch::autograd::add_autograd(
            torch::autograd::narrow_autograd(gi_c, 1, H, H),
            torch::autograd::narrow_autograd(gh_c, 1, H, H)));
        // n = tanh(gi[:, 2H:3H] + r * gh[:, 2H:3H])
        Tensor n = torch::autograd::tanh_autograd(torch::autograd::add_autograd(
            torch::autograd::narrow_autograd(gi_c, 1, 2 * H, H),
            torch::autograd::mul_autograd(r, torch::autograd::narrow_autograd(gh_c, 1, 2 * H, H))));

        // h' = (1 - z) * n + z * h
        Tensor ones = at::ones(z.sizes(), at::TensorOptions().dtype(z.dtype()).device(z.device()));
        Tensor one_minus_z = torch::autograd::sub_autograd(ones, z);
        Tensor h_new = torch::autograd::add_autograd(
            torch::autograd::mul_autograd(one_minus_z, n),
            torch::autograd::mul_autograd(z, hx));

        return h_new;
    }

    Tensor forward(const Tensor& input) override {
        Tensor hx = at::zeros({input.size(0), hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        return forward(input, hx);
    }

    int64_t input_size() const { return input_size_; }
    int64_t hidden_size() const { return hidden_size_; }

private:
    int64_t input_size_, hidden_size_;
    std::shared_ptr<Linear> ih_, hh_;
};

// ============================================================================
// RNN — Multi-layer RNN with optional bidirectional
// ============================================================================
// Input: [seq_len, batch, input_size] (or [batch, seq_len, input_size] if batch_first)
// Output: (output, h_n)
//   output: [seq_len, batch, num_directions * hidden_size]
//   h_n:    [num_layers * num_directions, batch, hidden_size]

class RNN : public Module {
public:
    RNN(int64_t input_size, int64_t hidden_size,
        int64_t num_layers = 1, bool bias = true,
        bool batch_first = false, double dropout = 0.0,
        bool bidirectional = false)
        : Module("RNN")
        , input_size_(input_size)
        , hidden_size_(hidden_size)
        , num_layers_(num_layers)
        , batch_first_(batch_first)
        , dropout_(dropout)
        , bidirectional_(bidirectional)
    {
        int64_t num_directions = bidirectional ? 2 : 1;
        for (int64_t layer = 0; layer < num_layers; ++layer) {
            int64_t in_size = (layer == 0) ? input_size : hidden_size * num_directions;
            for (int64_t dir = 0; dir < num_directions; ++dir) {
                auto cell = std::make_shared<RNNCellImpl>(in_size, hidden_size, bias);
                std::string name = "cell_" + std::to_string(layer) + "_" + std::to_string(dir);
                register_module(name, cell);
                cells_.push_back(cell);
            }
        }
    }

    // Returns (output, h_n)
    std::pair<Tensor, Tensor> forward_rnn(const Tensor& input, const Tensor& h0 = Tensor()) {
        int64_t num_directions = bidirectional_ ? 2 : 1;

        // Handle batch_first (graph-preserving: the gradient reaches `input`)
        Tensor x = detail::rnn_time_major(input, batch_first_);
        // x: [seq_len, batch, features]
        int64_t batch = x.size(1);

        // Initialize hidden states
        Tensor hx;
        if (h0.defined()) {
            hx = h0;
        } else {
            hx = at::zeros({num_layers_ * num_directions, batch, hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        }
        PT_CHECK_MSG(hx.dim() == 3 && hx.size(0) == num_layers_ * num_directions,
                     "RNN: h0 must be [num_layers*num_directions, batch, hidden_size]");

#if defined(PT_USE_CUDA) && defined(PT_USE_CUDNN) && !defined(PT_CUDNN_RNN_UNAVAILABLE)
        if (x.is_cuda() && !torch::autograd::GradMode::is_enabled()
            && x.dtype() == c10::ScalarType::Float) {
            at::cudnn::CuDNNRNNConfig cfg;
            cfg.type          = at::cudnn::CuDNNRNNConfig::RNNType::RNN_TANH;
            cfg.input_size    = input_size_;
            cfg.hidden_size   = hidden_size_;
            cfg.num_layers    = num_layers_;
            cfg.bidirectional = bidirectional_;
            cfg.dropout       = static_cast<float>(dropout_);

            std::vector<Tensor> W_ih_list, W_hh_list, b_ih_list, b_hh_list;
            for (int64_t layer = 0; layer < num_layers_; ++layer) {
                for (int64_t dir = 0; dir < num_directions; ++dir) {
                    auto cell = cells_[layer * num_directions + dir];
                    auto ih_mod = cell->get_submodule("ih");
                    auto hh_mod = cell->get_submodule("hh");
                    auto* w_ih_p = ih_mod->get_parameter("weight");
                    auto* w_hh_p = hh_mod->get_parameter("weight");
                    auto* b_ih_p = ih_mod->get_parameter("bias");
                    auto* b_hh_p = hh_mod->get_parameter("bias");
                    W_ih_list.push_back(w_ih_p ? w_ih_p->data() : Tensor());
                    W_hh_list.push_back(w_hh_p ? w_hh_p->data() : Tensor());
                    b_ih_list.push_back((b_ih_p && b_ih_p->data().defined()) ? b_ih_p->data() : Tensor());
                    b_hh_list.push_back((b_hh_p && b_hh_p->data().defined()) ? b_hh_p->data() : Tensor());
                }
            }
            Tensor flat = detail::_pack_cudnn_rnn_params(
                cfg, /*gates_per_layer=*/1, W_ih_list, W_hh_list, b_ih_list, b_hh_list);

            Tensor cx_empty;
            auto res = at::cudnn::cudnn_rnn_forward(
                x.contiguous(), hx.contiguous(), cx_empty, flat, cfg, /*train=*/false);
            Tensor out = std::get<0>(res);
            Tensor hy  = std::get<1>(res);
            if (batch_first_) out = out.transpose(0, 1).contiguous();
            return {out, hy};
        }
#endif

        std::vector<Tensor> hx_cells = detail::unbind_autograd(hx, 0);
        std::vector<std::vector<Tensor>> init;
        for (auto& h : hx_cells) init.push_back({h});
        auto res = detail::run_recurrence(x, init, num_layers_, num_directions, dropout_, is_training(),
            [&](int64_t idx, const Tensor& xt, const std::vector<Tensor>& st) {
                auto cell = std::dynamic_pointer_cast<RNNCellImpl>(cells_[idx]);
                return std::vector<Tensor>{cell->forward(xt, st[0])};
            });
        Tensor h_n = detail::rnn_stack_states(res.second, 0);
        Tensor output = detail::rnn_batch_major(res.first, batch_first_);
        return {output, h_n};
    }

    Tensor forward(const Tensor& input) override {
        auto [output, h_n] = forward_rnn(input);
        return output;
    }

    int64_t input_size() const { return input_size_; }
    int64_t hidden_size() const { return hidden_size_; }
    int64_t num_layers() const { return num_layers_; }

private:
    int64_t input_size_, hidden_size_, num_layers_;
    bool batch_first_, bidirectional_;
    double dropout_;
    std::vector<ModulePtr> cells_;
};

// ============================================================================
// LSTM — Multi-layer LSTM
// ============================================================================
// Returns (output, (h_n, c_n))

class LSTM : public Module {
public:
    LSTM(int64_t input_size, int64_t hidden_size,
         int64_t num_layers = 1, bool bias = true,
         bool batch_first = false, double dropout = 0.0,
         bool bidirectional = false)
        : Module("LSTM")
        , input_size_(input_size)
        , hidden_size_(hidden_size)
        , num_layers_(num_layers)
        , batch_first_(batch_first)
        , dropout_(dropout)
        , bidirectional_(bidirectional)
    {
        int64_t num_directions = bidirectional ? 2 : 1;
        for (int64_t layer = 0; layer < num_layers; ++layer) {
            int64_t in_size = (layer == 0) ? input_size : hidden_size * num_directions;
            for (int64_t dir = 0; dir < num_directions; ++dir) {
                auto cell = std::make_shared<LSTMCellImpl>(in_size, hidden_size, bias);
                std::string name = "cell_" + std::to_string(layer) + "_" + std::to_string(dir);
                register_module(name, cell);
                cells_.push_back(cell);
            }
        }
    }

    // Returns (output, h_n, c_n)
    struct LSTMOutput {
        Tensor output;
        Tensor h_n;
        Tensor c_n;
    };

    LSTMOutput forward_lstm(const Tensor& input,
                            const Tensor& h0 = Tensor(),
                            const Tensor& c0 = Tensor()) {
        int64_t num_directions = bidirectional_ ? 2 : 1;

        Tensor x = detail::rnn_time_major(input, batch_first_);
        int64_t seq_len = x.size(0);
        int64_t batch = x.size(1);

        Tensor hx = h0.defined() ? h0 : at::zeros({num_layers_ * num_directions, batch, hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        Tensor cx = c0.defined() ? c0 : at::zeros({num_layers_ * num_directions, batch, hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        PT_CHECK_MSG(hx.dim() == 3 && hx.size(0) == num_layers_ * num_directions &&
                     cx.dim() == 3 && cx.size(0) == num_layers_ * num_directions,
                     "LSTM: h0/c0 must be [num_layers*num_directions, batch, hidden_size]");

#if defined(PT_USE_CUDA) && defined(PT_USE_CUDNN) && !defined(PT_CUDNN_RNN_UNAVAILABLE)
        // ================================================================
        // CUDA + cuDNN fast path (inference only for now; no grad_fn wired).
        // ================================================================
        if (x.is_cuda() && !torch::autograd::GradMode::is_enabled()
            && x.dtype() == c10::ScalarType::Float) {
            at::cudnn::CuDNNRNNConfig cfg;
            cfg.type          = at::cudnn::CuDNNRNNConfig::RNNType::LSTM;
            cfg.input_size    = input_size_;
            cfg.hidden_size   = hidden_size_;
            cfg.num_layers    = num_layers_;
            cfg.bidirectional = bidirectional_;
            cfg.dropout       = static_cast<float>(dropout_);

            std::vector<Tensor> W_ih_list, W_hh_list, b_ih_list, b_hh_list;
            for (int layer = 0; layer < num_layers_; ++layer) {
                for (int dir = 0; dir < num_directions; ++dir) {
                    auto cell = std::dynamic_pointer_cast<LSTMCellImpl>(
                        cells_[layer * num_directions + dir]);
                    auto ih_mod = cell->get_submodule("ih");
                    auto hh_mod = cell->get_submodule("hh");
                    auto* w_ih_p = ih_mod->get_parameter("weight");
                    auto* w_hh_p = hh_mod->get_parameter("weight");
                    auto* b_ih_p = ih_mod->get_parameter("bias");
                    auto* b_hh_p = hh_mod->get_parameter("bias");
                    W_ih_list.push_back(w_ih_p ? w_ih_p->data() : Tensor());
                    W_hh_list.push_back(w_hh_p ? w_hh_p->data() : Tensor());
                    b_ih_list.push_back((b_ih_p && b_ih_p->data().defined()) ? b_ih_p->data() : Tensor());
                    b_hh_list.push_back((b_hh_p && b_hh_p->data().defined()) ? b_hh_p->data() : Tensor());
                }
            }
            Tensor flat = detail::_pack_cudnn_rnn_params(
                cfg, /*gates_per_layer=*/4,
                W_ih_list, W_hh_list, b_ih_list, b_hh_list);

            auto res = at::cudnn::cudnn_rnn_forward(
                x.contiguous(), hx.contiguous(), cx.contiguous(),
                flat, cfg, /*train=*/false);
            Tensor out = std::get<0>(res);
            Tensor hy  = std::get<1>(res);
            Tensor cy  = std::get<2>(res);
            if (batch_first_) out = out.transpose(0, 1).contiguous();
            return {out, hy, cy};
        }
#endif

        // ================================================================
        // Fast path: non-bidirectional, no autograd — pre-allocate output
        // ================================================================
        bool need_grad = torch::autograd::GradMode::is_enabled();
        if (!bidirectional_ && !need_grad && x.dtype() == c10::ScalarType::Float && x.is_cpu()) {
            int64_t out_size = hidden_size_;
            // Pre-allocate output: [seq_len, batch, hidden_size]
            Tensor output = at::empty({seq_len, batch, out_size});
            float* out_ptr = output.mutable_data_ptr<float>();
            int64_t slice_bytes = batch * out_size * sizeof(float);

            Tensor h_fwd = at::native::select(hx, 0, 0).contiguous();
            Tensor c_fwd = at::native::select(cx, 0, 0).contiguous();

            auto fwd_cell = std::dynamic_pointer_cast<LSTMCellImpl>(cells_[0]);
            Tensor layer_input_t = x;
            std::vector<Tensor> h_last, c_last;   // final state of EVERY layer

            for (int64_t layer = 0; layer < num_layers_; ++layer) {
                if (layer > 0) {
                    h_last.push_back(h_fwd.unsqueeze(0));
                    c_last.push_back(c_fwd.unsqueeze(0));
                    fwd_cell = std::dynamic_pointer_cast<LSTMCellImpl>(cells_[layer]);
                    h_fwd = at::native::select(hx, 0, layer).contiguous();
                    c_fwd = at::native::select(cx, 0, layer).contiguous();
                    layer_input_t = output.clone(); // use previous layer's output
                }

                for (int64_t t = 0; t < seq_len; ++t) {
                    Tensor xt = at::native::select(layer_input_t, 0, t);
                    auto [h_new, c_new] = fwd_cell->forward_lstm(xt, h_fwd, c_fwd);
                    h_fwd = h_new;
                    c_fwd = c_new;
                    // Copy h_fwd directly into output[t]
                    std::memcpy(out_ptr + t * batch * out_size,
                                h_fwd.data_ptr<float>(), slice_bytes);
                }
            }

            h_last.push_back(h_fwd.unsqueeze(0));
            c_last.push_back(c_fwd.unsqueeze(0));
            Tensor h_n = at::native::cat(h_last, 0);
            Tensor c_n = at::native::cat(c_last, 0);
            if (batch_first_) {
                output = output.transpose(0, 1).contiguous();
            }
            return {output, h_n, c_n};
        }

        // ================================================================
        // General path: supports bidirectional, autograd
        // ================================================================
        std::vector<Tensor> h_cells = detail::unbind_autograd(hx, 0);
        std::vector<Tensor> c_cells = detail::unbind_autograd(cx, 0);
        std::vector<std::vector<Tensor>> init;
        for (size_t i = 0; i < h_cells.size(); ++i) init.push_back({h_cells[i], c_cells[i]});
        auto res = detail::run_recurrence(x, init, num_layers_, num_directions, dropout_, is_training(),
            [&](int64_t idx, const Tensor& xt, const std::vector<Tensor>& st) {
                auto cell = std::dynamic_pointer_cast<LSTMCellImpl>(cells_[idx]);
                auto hc = cell->forward_lstm(xt, st[0], st[1]);
                return std::vector<Tensor>{hc.first, hc.second};
            });
        Tensor h_n = detail::rnn_stack_states(res.second, 0);
        Tensor c_n = detail::rnn_stack_states(res.second, 1);
        Tensor output = detail::rnn_batch_major(res.first, batch_first_);
        return {output, h_n, c_n};
    }

    Tensor forward(const Tensor& input) override {
        auto result = forward_lstm(input);
        return result.output;
    }

    int64_t input_size() const { return input_size_; }
    int64_t hidden_size() const { return hidden_size_; }
    int64_t num_layers() const { return num_layers_; }

private:
    int64_t input_size_, hidden_size_, num_layers_;
    bool batch_first_, bidirectional_;
    double dropout_;
    std::vector<ModulePtr> cells_;
};

// ============================================================================
// GRU — Multi-layer GRU
// ============================================================================

class GRU : public Module {
public:
    GRU(int64_t input_size, int64_t hidden_size,
        int64_t num_layers = 1, bool bias = true,
        bool batch_first = false, double dropout = 0.0,
        bool bidirectional = false)
        : Module("GRU")
        , input_size_(input_size)
        , hidden_size_(hidden_size)
        , num_layers_(num_layers)
        , batch_first_(batch_first)
        , dropout_(dropout)
        , bidirectional_(bidirectional)
    {
        int64_t num_directions = bidirectional ? 2 : 1;
        for (int64_t layer = 0; layer < num_layers; ++layer) {
            int64_t in_size = (layer == 0) ? input_size : hidden_size * num_directions;
            for (int64_t dir = 0; dir < num_directions; ++dir) {
                auto cell = std::make_shared<GRUCellImpl>(in_size, hidden_size, bias);
                std::string name = "cell_" + std::to_string(layer) + "_" + std::to_string(dir);
                register_module(name, cell);
                cells_.push_back(cell);
            }
        }
    }

    std::pair<Tensor, Tensor> forward_gru(const Tensor& input, const Tensor& h0 = Tensor()) {
        int64_t num_directions = bidirectional_ ? 2 : 1;

        Tensor x = detail::rnn_time_major(input, batch_first_);
        int64_t batch = x.size(1);

        Tensor hx = h0.defined() ? h0 : at::zeros({num_layers_ * num_directions, batch, hidden_size_}, at::TensorOptions().dtype(input.dtype()).device(input.device()));
        PT_CHECK_MSG(hx.dim() == 3 && hx.size(0) == num_layers_ * num_directions,
                     "GRU: h0 must be [num_layers*num_directions, batch, hidden_size]");

#if defined(PT_USE_CUDA) && defined(PT_USE_CUDNN) && !defined(PT_CUDNN_RNN_UNAVAILABLE)
        if (x.is_cuda() && !torch::autograd::GradMode::is_enabled()
            && x.dtype() == c10::ScalarType::Float) {
            at::cudnn::CuDNNRNNConfig cfg;
            cfg.type          = at::cudnn::CuDNNRNNConfig::RNNType::GRU;
            cfg.input_size    = input_size_;
            cfg.hidden_size   = hidden_size_;
            cfg.num_layers    = num_layers_;
            cfg.bidirectional = bidirectional_;
            cfg.dropout       = static_cast<float>(dropout_);

            std::vector<Tensor> W_ih_list, W_hh_list, b_ih_list, b_hh_list;
            for (int64_t layer = 0; layer < num_layers_; ++layer) {
                for (int64_t dir = 0; dir < num_directions; ++dir) {
                    auto cell = cells_[layer * num_directions + dir];
                    auto ih_mod = cell->get_submodule("ih");
                    auto hh_mod = cell->get_submodule("hh");
                    auto* w_ih_p = ih_mod->get_parameter("weight");
                    auto* w_hh_p = hh_mod->get_parameter("weight");
                    auto* b_ih_p = ih_mod->get_parameter("bias");
                    auto* b_hh_p = hh_mod->get_parameter("bias");
                    W_ih_list.push_back(w_ih_p ? w_ih_p->data() : Tensor());
                    W_hh_list.push_back(w_hh_p ? w_hh_p->data() : Tensor());
                    b_ih_list.push_back((b_ih_p && b_ih_p->data().defined()) ? b_ih_p->data() : Tensor());
                    b_hh_list.push_back((b_hh_p && b_hh_p->data().defined()) ? b_hh_p->data() : Tensor());
                }
            }
            Tensor flat = detail::_pack_cudnn_rnn_params(
                cfg, /*gates_per_layer=*/3, W_ih_list, W_hh_list, b_ih_list, b_hh_list);

            Tensor cx_empty;
            auto res = at::cudnn::cudnn_rnn_forward(
                x.contiguous(), hx.contiguous(), cx_empty, flat, cfg, /*train=*/false);
            Tensor out = std::get<0>(res);
            Tensor hy  = std::get<1>(res);
            if (batch_first_) out = out.transpose(0, 1).contiguous();
            return {out, hy};
        }
#endif

        std::vector<Tensor> hx_cells = detail::unbind_autograd(hx, 0);
        std::vector<std::vector<Tensor>> init;
        for (auto& h : hx_cells) init.push_back({h});
        auto res = detail::run_recurrence(x, init, num_layers_, num_directions, dropout_, is_training(),
            [&](int64_t idx, const Tensor& xt, const std::vector<Tensor>& st) {
                auto cell = std::dynamic_pointer_cast<GRUCellImpl>(cells_[idx]);
                return std::vector<Tensor>{cell->forward(xt, st[0])};
            });
        Tensor h_n = detail::rnn_stack_states(res.second, 0);
        Tensor output = detail::rnn_batch_major(res.first, batch_first_);
        return {output, h_n};
    }

    Tensor forward(const Tensor& input) override {
        auto [output, h_n] = forward_gru(input);
        return output;
    }

    int64_t input_size() const { return input_size_; }
    int64_t hidden_size() const { return hidden_size_; }
    int64_t num_layers() const { return num_layers_; }

private:
    int64_t input_size_, hidden_size_, num_layers_;
    bool batch_first_, bidirectional_;
    double dropout_;
    std::vector<ModulePtr> cells_;
};

} // namespace nn
} // namespace torch
