#pragma once

// ============================================================================
// Gradient Hooks — tensor-level, called before gradient accumulation.
// ============================================================================
// Usage:
//   auto h = torch::autograd::register_hook(param, [](const at::Tensor& g) {
//       return g.mul(at::scalar_tensor(2.0f));   // double the gradient
//   });
//   ... loss.backward() ...
//   torch::autograd::remove_hook(h);             // optional
//
// Semantics (PyTorch-compatible):
//   * Registered on a tensor that requires_grad (leaf or non-leaf).
//   * Called during backward() with the incoming gradient BEFORE it is
//     accumulated into tensor.grad_ (leaf) / before the producing node's
//     backward runs (non-leaf).
//   * Return value replaces the gradient (an UNDEFINED Tensor means "no
//     change", i.e. keep original gradient).
//   * Multiple hooks fire in registration order, each seeing the output of
//     the previous hook.
//
// Leaf hooks live on AutogradMetaImpl.grad_hooks_; hooks of a non-leaf tensor
// live on its grad_fn (Node::tensor_pre_hooks_, slot = output_nr). Before the
// A03 fix a non-leaf hook was stored in grad_hooks_, which only AccumulateGrad
// reads, and silently never ran.

#include "aten/src/ATen/core/Tensor.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/node.h"
#include <algorithm>
#include <functional>
#include <memory>
#include <stdexcept>

namespace torch {
namespace autograd {

using GradHookFn = std::function<at::Tensor(const at::Tensor&)>;

// Shared handle — users hold this to remove the hook.
// Internally we keep a shared_ptr to the function object; removal sets the
// shared pointer's target to null, so stored copies on the tensor also
// short-circuit.
using GradHookHandle = std::shared_ptr<GradHookFn>;

// Register a hook that runs before the gradient is accumulated into `tensor`.
// Throws if `tensor` does not require grad. Upgrades metadata as needed.
inline GradHookHandle register_hook(at::Tensor& tensor, GradHookFn fn) {
    if (!tensor.defined()) {
        throw std::runtime_error("register_hook: tensor is undefined");
    }
    if (!tensor.requires_grad()) {
        throw std::runtime_error(
            "register_hook: tensor does not require grad — cannot hook");
    }
    auto* meta = ensure_autograd_meta_impl(tensor);
    auto handle = std::make_shared<GradHookFn>(std::move(fn));
    if (meta->grad_fn) {
        meta->grad_fn->tensor_pre_hooks_.emplace_back(meta->output_nr_, handle);
    } else {
        meta->grad_hooks_.push_back(handle);
    }
    return handle;
}

// Keep the gradient of a NON-leaf tensor in tensor.grad() after backward()
// (PyTorch Tensor.retain_grad()). No-op for leaves (they always keep .grad).
// The gradient is copied (first backward) and then accumulated across
// backward calls like a leaf's; it sees the output of register_hook hooks.
inline void retain_grad(at::Tensor& tensor) {
    if (!tensor.defined()) {
        throw std::runtime_error("retain_grad: tensor is undefined");
    }
    if (!tensor.requires_grad()) {
        throw std::runtime_error(
            "can't retain_grad on Tensor that has requires_grad=False");
    }
    auto* meta = ensure_autograd_meta_impl(tensor);
    meta->retains_grad_ = true;
    if (!meta->grad_fn) return;  // leaf
    auto& targets = meta->grad_fn->retain_grad_targets_;
    const c10::TensorImpl* self = tensor.unsafeGetTensorImpl();
    for (auto& t : targets) {
        auto p = t.second.lock();
        if (p && p.get() == self) return;  // already registered
    }
    targets.emplace_back(meta->output_nr_, std::weak_ptr<c10::TensorImpl>(tensor.getIntrusivePtr()));
}

// Remove a previously registered hook. Safe to call more than once.
// Implemented by clearing the function target; the engine checks for null.
inline void remove_hook(GradHookHandle h) {
    if (h) {
        *h = GradHookFn();  // target() now returns nullptr; hook is a no-op
    }
}

// Apply all registered hooks on `tensor` to `grad`, returning the
// (possibly modified) gradient. Called from the engine / AccumulateGrad.
// If there are no hooks, returns `grad` unchanged (zero-copy).
inline at::Tensor run_grad_hooks(
    const AutogradMetaImpl* meta,
    const at::Tensor& grad)
{
    if (!meta || meta->grad_hooks_.empty() || !grad.defined()) return grad;
    at::Tensor cur = grad;
    for (auto& h : meta->grad_hooks_) {
        if (!h) continue;
        auto& fn = *h;
        if (!fn) continue;                // removed hook
        at::Tensor next = fn(cur);
        if (next.defined()) cur = next;   // undefined => keep previous grad
    }
    return cur;
}

} // namespace autograd
} // namespace torch
