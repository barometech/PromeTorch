#pragma once

#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "torch/csrc/autograd/engine.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>

namespace torch {
namespace utils {

using at::Tensor;
using autograd::Node;
using autograd::variable_list;

namespace detail {

// Default-generator state snapshot (PyTorch checkpoint preserve_rng_state=True).
// The recomputation in backward must draw the same random numbers as the
// original forward (at::rand / randn / randint / randperm / dropout masks
// drawn from at::Generator::getDefault()), otherwise the gradient belongs to
// a different forward than the one that produced the output (audit A03, E08).
// NOTE: modules with a private std::mt19937 (torch::nn::Dropout*) are not
// covered — their generator is invisible to checkpoint (see A08).
//
// The default generator is process-global and has no lock of its own (A08).
// Checkpoint's snapshot (forward, any thread) and replay window (backward:
// set state -> recompute -> restore) are serialized by this mutex, so one
// thread's snapshot never reads a torn engine or another backward's replayed
// state (TSan data race, audit A03). Recursive: nested checkpoints snapshot and
// replay on the same thread. RNG calls outside checkpoint remain unsynchronized
// (A08).
inline std::recursive_mutex& rng_mutex() {
    static std::recursive_mutex m;
    return m;
}

inline std::mt19937_64 snapshot_default_rng() {
    std::lock_guard<std::recursive_mutex> lock(rng_mutex());
    return at::Generator::getDefault().engine();
}

struct RngReplayGuard {
    std::unique_lock<std::recursive_mutex> lock;
    std::mt19937_64& engine;
    std::mt19937_64 resume_state;
    RngReplayGuard(const std::mt19937_64& replay_from)
        : lock(rng_mutex()),
          engine(at::Generator::getDefault().engine()),
          resume_state(at::Generator::getDefault().engine()) {
        engine = replay_from;
    }
    ~RngReplayGuard() { engine = resume_state; }
    RngReplayGuard(const RngReplayGuard&) = delete;
    RngReplayGuard& operator=(const RngReplayGuard&) = delete;
};

inline void check_not_capture_mode(const char* who) {
    if (autograd::Engine::in_capture_mode()) {
        throw std::runtime_error(
            std::string(who) + ": checkpoint is not compatible with "
            "torch::autograd::grad() (its recomputation runs a nested backward "
            "that writes .grad of the parameters used inside the checkpointed "
            "function); use backward() instead");
    }
}

} // namespace detail

// ============================================================================
// CheckpointBackward - Recomputes forward during backward
// ============================================================================
// Instead of saving intermediate activations, saves the function and input.
// During backward, re-runs forward to reconstruct the graph, then backprops.
// Parameters used inside fn receive their gradient from the nested backward
// (reentrant checkpoint), also when the input itself does not require grad.

struct CheckpointBackward : public Node {
    using ForwardFn = std::function<Tensor(const Tensor&)>;

    ForwardFn fn_;
    Tensor input_;  // detached copy of input
    bool input_requires_grad_;
    std::mt19937_64 rng_state_;  // default generator state before the forward

    CheckpointBackward(ForwardFn fn, const Tensor& input, const std::mt19937_64& rng_state)
        : fn_(std::move(fn)), input_(input.detach().clone()),
          input_requires_grad_(input.requires_grad()), rng_state_(rng_state) {}

    void release_saved_tensors() override {
        input_ = Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];
        if (!grad_output.defined()) return {Tensor()};
        detail::check_not_capture_mode("CheckpointBackward");

        // Re-run forward with grad enabled to build the graph
        Tensor input_with_grad = input_.detach();
        if (input_requires_grad_) input_with_grad.set_requires_grad(true);

        Tensor output;
        {
            detail::RngReplayGuard rng(rng_state_);
            autograd::EnableGradGuard enable;
            output = fn_(input_with_grad);
        }

        // Backprop through the recomputed graph (nothing to do if neither the
        // input nor any parameter inside fn requires grad).
        if (output.requires_grad()) {
            autograd::backward({output}, {grad_output}, /*retain_graph=*/false);
        }

        // Get gradient of input
        Tensor grad_input = input_requires_grad_ ? input_with_grad.grad() : Tensor();
        return {grad_input.defined() ? grad_input : Tensor()};
    }

    std::string name() const override { return "CheckpointBackward"; }
};

// ============================================================================
// checkpoint - Memory-efficient forward that recomputes during backward
// ============================================================================
// Usage:
//   auto output = torch::utils::checkpoint(
//       [&](const Tensor& x) { return expensive_fn(x); },
//       input
//   );

inline Tensor checkpoint(
    std::function<Tensor(const Tensor&)> fn,
    const Tensor& input
) {
    const std::mt19937_64 rng_state = detail::snapshot_default_rng();

    // Run forward WITHOUT recording the graph (saves memory)
    Tensor output;
    {
        autograd::NoGradGuard no_grad;
        output = fn(input);
    }

    // No graph at all under no_grad. Otherwise a backward node is attached even
    // when the input does not require grad: trainable parameters used inside
    // fn (the usual case for the first segment, whose input is the data batch)
    // must still get gradients. Returning early here left them silently frozen
    // (audit A03, E08).
    if (!autograd::GradMode::is_enabled() || !output.defined()) {
        return output;
    }
    // fn may return its argument (or another caller-owned tensor) unchanged:
    // attach the node to a fresh alias, never to the caller's tensor.
    if (output.unsafeGetTensorImpl() == input.unsafeGetTensorImpl() || output.requires_grad()) {
        output = output.detach();
    }

    // Create a backward node that will recompute forward during backward
    auto grad_fn = std::make_shared<CheckpointBackward>(fn, input, rng_state);
    grad_fn->add_input_metadata(input);

    autograd::set_grad_fn(output, grad_fn);
    output.set_requires_grad(true);

    return output;
}

// Multi-input version
struct CheckpointMultiBackward : public Node {
    using ForwardFn = std::function<Tensor(const std::vector<Tensor>&)>;

    ForwardFn fn_;
    std::vector<Tensor> inputs_;
    std::vector<bool> inputs_require_grad_;
    std::mt19937_64 rng_state_;

    CheckpointMultiBackward(ForwardFn fn, const std::vector<Tensor>& inputs,
                            const std::mt19937_64& rng_state)
        : fn_(std::move(fn)), rng_state_(rng_state) {
        inputs_.reserve(inputs.size());
        for (const auto& inp : inputs) {
            inputs_.push_back(inp.detach().clone());
            inputs_require_grad_.push_back(inp.requires_grad());
        }
    }

    void release_saved_tensors() override {
        inputs_.clear();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad_output = grads[0];
        if (!grad_output.defined()) {
            return variable_list(inputs_require_grad_.size(), Tensor());
        }
        detail::check_not_capture_mode("CheckpointMultiBackward");

        // Prepare inputs with grad
        std::vector<Tensor> inputs_with_grad;
        inputs_with_grad.reserve(inputs_.size());
        for (size_t i = 0; i < inputs_.size(); ++i) {
            Tensor t = inputs_[i].detach();
            if (inputs_require_grad_[i]) t.set_requires_grad(true);
            inputs_with_grad.push_back(t);
        }

        // Recompute forward
        Tensor output;
        {
            detail::RngReplayGuard rng(rng_state_);
            autograd::EnableGradGuard enable;
            output = fn_(inputs_with_grad);
        }

        // Backprop
        if (output.requires_grad()) {
            autograd::backward({output}, {grad_output}, /*retain_graph=*/false);
        }

        // Collect gradients
        variable_list grad_inputs;
        for (size_t i = 0; i < inputs_with_grad.size(); ++i) {
            grad_inputs.push_back(inputs_require_grad_[i] ? inputs_with_grad[i].grad() : Tensor());
        }
        return grad_inputs;
    }

    std::string name() const override { return "CheckpointMultiBackward"; }
};

inline Tensor checkpoint(
    std::function<Tensor(const std::vector<Tensor>&)> fn,
    const std::vector<Tensor>& inputs
) {
    const std::mt19937_64 rng_state = detail::snapshot_default_rng();

    Tensor output;
    {
        autograd::NoGradGuard no_grad;
        output = fn(inputs);
    }

    // See single-input checkpoint(): parameters inside fn need the node even
    // when no input requires grad.
    if (!autograd::GradMode::is_enabled() || !output.defined()) return output;
    bool aliases_input = output.requires_grad();
    for (const auto& inp : inputs) {
        if (inp.defined() && inp.unsafeGetTensorImpl() == output.unsafeGetTensorImpl()) aliases_input = true;
    }
    if (aliases_input) output = output.detach();

    auto grad_fn = std::make_shared<CheckpointMultiBackward>(fn, inputs, rng_state);
    for (const auto& inp : inputs) {
        grad_fn->add_input_metadata(inp);
    }

    autograd::set_grad_fn(output, grad_fn);
    output.set_requires_grad(true);

    return output;
}

// ============================================================================
// checkpoint_sequential - Split a Sequential into `segments`, checkpoint each
// ============================================================================
// Divides the submodules of `model` into `segments` contiguous chunks and wraps
// each chunk in a checkpoint() call. During backward, each segment re-runs its
// forward instead of holding intermediate activations.
//
// NOTE: Declared here as a forward-declared template to avoid a hard dependency
// on the full nn::Sequential header from utils/checkpoint.h. Callers include
// "torch/nn/modules/container.h" before using this overload.

template <typename SequentialT>
inline Tensor checkpoint_sequential(
    SequentialT& model,
    const Tensor& input,
    int segments
) {
    const int n = static_cast<int>(model.size());
    if (segments <= 0) {
        throw std::runtime_error("checkpoint_sequential: segments must be > 0");
    }
    if (n == 0) return input;
    if (segments > n) segments = n;

    // Compute segment boundaries (inclusive start, exclusive end).
    const int seg_size = n / segments;
    int extras = n % segments;

    Tensor out = input;
    int idx = 0;
    for (int s = 0; s < segments; ++s) {
        int end = idx + seg_size + (s < extras ? 1 : 0);
        // Capture the slice [idx, end) of submodules by index.
        int start_i = idx;
        int end_i = end;
        auto fn = [&model, start_i, end_i](const Tensor& x) -> Tensor {
            Tensor t = x;
            for (int k = start_i; k < end_i; ++k) {
                t = model[k]->forward(t);
            }
            return t;
        };
        out = checkpoint(std::function<Tensor(const Tensor&)>(fn), out);
        idx = end;
    }
    return out;
}

} // namespace utils
} // namespace torch
