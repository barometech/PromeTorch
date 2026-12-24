#pragma once

// ============================================================================
// vmap — Vectorized function map over a batch dimension
// ============================================================================
//
// Loops f over slices of input(s) along in_dim and stacks the results along
// out_dim. Simplest correct implementation: slice -> apply -> stack.
//
// Example:
//   auto y = torch::autograd::vmap([](at::Tensor x){ return x.mul(2); }, x);
//
// Semantics (torch.vmap-compatible for the loop-able subset):
//   * f receives x.select(in_dim, i): the batch axis is MOVED (movedim), the
//     order of every other axis is preserved. The previous implementation
//     swapped axes (transpose(0, in_dim)), which reversed the non-batch axes
//     for rank >= 3 / in_dim >= 2 and silently fed f transposed slices
//     (audit A03, R18).
//   * the batch axis of the result is placed at out_dim by movedim as well.
//   * f is called serially, in batch order 0..B-1, on the calling thread
//     (f may capture state, use autograd, throw; the Python binding holds the
//     GIL). Exceptions from f propagate to the caller. The former automatic
//     OpenMP parallel loop contradicted this contract: an exception escaping
//     the parallel region called std::terminate, stateful f raced, and grad
//     mode (thread-local) differed on worker threads.
//   * autograd: slicing, stacking and axis moves are recorded, so gradients
//     flow from the vmap result back to the inputs (grad-of-vmap).
//   * a zero-length batch axis is rejected (output shape cannot be inferred).
//
// Notes:
//   * CPU-only path (Elbrus-friendly), no CUDA dependency.
// ============================================================================

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"
#include "torch/csrc/autograd/autograd.h"
#include "c10/macros/Macros.h"

#include <functional>
#include <vector>

namespace torch {
namespace autograd {

namespace detail {

inline int64_t vmap_normalize_dim(int64_t dim, int64_t ndim, const char* what) {
    int64_t d = dim < 0 ? dim + ndim : dim;
    PT_CHECK_MSG(d >= 0 && d < ndim,
        "vmap: ", what, " dim ", dim,
        " out of range for tensor with ", ndim, " dims");
    return d;
}

// torch.movedim(t, from, to) for a single axis: adjacent transposes keep the
// relative order of all other axes. Every step is an autograd-recorded view.
inline at::Tensor vmap_movedim(const at::Tensor& t, int64_t from, int64_t to) {
    at::Tensor r = t;
    if (from < to) {
        for (int64_t d = from; d < to; ++d) r = transpose_autograd(r, d, d + 1);
    } else {
        for (int64_t d = from; d > to; --d) r = transpose_autograd(r, d, d - 1);
    }
    return r;
}

// Move `from` axis to position 0 (movedim semantics).
inline at::Tensor move_dim_to_front(const at::Tensor& t, int64_t from) {
    if (from == 0) return t;
    return vmap_movedim(t, from, 0);
}

// Move axis 0 of `t` to position `to` (in the output's coordinate system,
// negative values count from the end of the output).
inline at::Tensor move_front_to_dim(const at::Tensor& t, int64_t to) {
    int64_t ndim = t.dim();
    int64_t d = to < 0 ? to + ndim : to;
    PT_CHECK_MSG(d >= 0 && d < ndim,
        "vmap: out_dim ", to, " out of range for output with ", ndim, " dims");
    if (d == 0) return t;
    return vmap_movedim(t, 0, d);
}

// Stack along a new leading axis; records autograd when any slice needs it.
inline at::Tensor vmap_stack_front(const std::vector<at::Tensor>& outs) {
    bool needs_grad = false;
    for (const auto& o : outs) needs_grad = needs_grad || compute_requires_grad(o);
    if (!needs_grad) return at::native::stack(outs, /*dim=*/0);
    std::vector<at::Tensor> parts;
    parts.reserve(outs.size());
    for (const auto& o : outs) parts.push_back(unsqueeze_autograd(o, 0));
    return cat_autograd(parts, 0);
}

} // namespace detail

// ----------------------------------------------------------------------------
// Single-input vmap
// ----------------------------------------------------------------------------
inline at::Tensor vmap(std::function<at::Tensor(at::Tensor)> f,
                       const at::Tensor& input,
                       int64_t in_dim = 0,
                       int64_t out_dim = 0) {
    PT_CHECK_MSG(input.defined(), "vmap: input tensor is undefined");
    PT_CHECK_MSG(input.dim() >= 1,
        "vmap: input must have at least 1 dimension, got ", input.dim());

    int64_t ndim = input.dim();
    int64_t in_d = detail::vmap_normalize_dim(in_dim, ndim, "in_dim");
    int64_t batch = input.size(in_d);
    PT_CHECK_MSG(batch > 0,
        "vmap: input had zero-length batch dim, cannot infer output shape");

    // Move batch dim to front for uniform slicing.
    at::Tensor x = detail::move_dim_to_front(input, in_d);

    std::vector<at::Tensor> outs(static_cast<size_t>(batch));
    for (int64_t i = 0; i < batch; ++i) {
        at::Tensor slice = select_autograd(x, 0, i);
        outs[static_cast<size_t>(i)] = f(slice);
    }

    for (size_t i = 0; i < outs.size(); ++i) {
        PT_CHECK_MSG(outs[i].defined(),
            "vmap: f returned undefined tensor at batch index ", i);
        PT_CHECK_MSG(outs[i].sizes() == outs[0].sizes(),
            "vmap: f returned tensors with mismatched shapes at index ", i);
    }

    // Stack along axis 0, then move that axis to out_dim.
    at::Tensor stacked = detail::vmap_stack_front(outs);
    return detail::move_front_to_dim(stacked, out_dim);
}

// ----------------------------------------------------------------------------
// Multi-input vmap
// ----------------------------------------------------------------------------
inline at::Tensor vmap(std::function<at::Tensor(std::vector<at::Tensor>)> f,
                       const std::vector<at::Tensor>& inputs,
                       const std::vector<int64_t>& in_dims,
                       int64_t out_dim = 0) {
    PT_CHECK_MSG(!inputs.empty(), "vmap: inputs vector is empty");
    PT_CHECK_MSG(inputs.size() == in_dims.size(),
        "vmap: inputs.size()=", inputs.size(),
        " != in_dims.size()=", in_dims.size());

    // Normalize each in_dim, move batch axis to front, validate batch sizes.
    std::vector<at::Tensor> fronted;
    fronted.reserve(inputs.size());
    int64_t batch = -1;

    for (size_t k = 0; k < inputs.size(); ++k) {
        const at::Tensor& t = inputs[k];
        PT_CHECK_MSG(t.defined(), "vmap: input ", k, " is undefined");
        PT_CHECK_MSG(t.dim() >= 1,
            "vmap: input ", k, " must have at least 1 dim, got ", t.dim());

        int64_t d = detail::vmap_normalize_dim(in_dims[k], t.dim(), "in_dims");
        int64_t b = t.size(d);

        if (batch < 0) {
            batch = b;
        } else {
            PT_CHECK_MSG(b == batch,
                "vmap: input ", k, " has batch size ", b,
                " along in_dim ", in_dims[k],
                " but expected ", batch);
        }
        fronted.push_back(detail::move_dim_to_front(t, d));
    }

    PT_CHECK_MSG(batch > 0,
        "vmap: inputs had zero-length batch dim, cannot infer output shape");

    std::vector<at::Tensor> outs(static_cast<size_t>(batch));
    for (int64_t i = 0; i < batch; ++i) {
        std::vector<at::Tensor> slices;
        slices.reserve(fronted.size());
        for (const auto& tf : fronted) {
            slices.push_back(select_autograd(tf, 0, i));
        }
        outs[static_cast<size_t>(i)] = f(std::move(slices));
    }

    for (size_t i = 0; i < outs.size(); ++i) {
        PT_CHECK_MSG(outs[i].defined(),
            "vmap: f returned undefined tensor at batch index ", i);
        PT_CHECK_MSG(outs[i].sizes() == outs[0].sizes(),
            "vmap: f returned tensors with mismatched shapes at index ", i);
    }

    at::Tensor stacked = detail::vmap_stack_front(outs);
    return detail::move_front_to_dim(stacked, out_dim);
}

} // namespace autograd
} // namespace torch
