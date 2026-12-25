#pragma once
// ============================================================================
// Autograd helpers shared by torch::nn modules (audit A04, 2026-09-30).
//
// Every helper here exists because a module used to compute its forward with
// raw loops / plain Tensor member ops (no graph edge), which silently froze
// parameters and inputs during training. Modules now either compose the
// autograd-aware ops of torch/csrc/autograd/autograd.h or attach one of the
// nodes below.
//
//   to_device_autograd       — device copy that keeps the graph (CPU<->CUDA
//                              bounce of LayerNorm / MultiheadAttention etc.)
//   attach_softmax_backward  — SoftmaxBackward for an already computed softmax
//   attach_log_softmax_backward
//   attach_precomputed_grads — loss nodes whose dLoss/dInput is computed in
//                              the forward loop (scaled by the upstream grad,
//                              scalar or elementwise for reduction='none')
//   index_at / to_index_float — read Long / Int / Float index tensors
// ============================================================================

#include "aten/src/ATen/native/cpu/ElementLoops.h"
#include "aten/src/ATen/ATen.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "torch/csrc/autograd/node.h"
#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#endif
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace torch {
namespace nn {
namespace detail {

using at::Tensor;

// ----------------------------------------------------------------------------
// Device helpers
// ----------------------------------------------------------------------------
inline bool same_device(const c10::Device& a, const c10::Device& b) {
    if (a.type() != b.type()) return false;
    if (a.is_cpu()) return true;
    const int ia = a.index() < 0 ? 0 : a.index();
    const int ib = b.index() < 0 ? 0 : b.index();
    return ia == ib;
}

// Plain (non-autograd) contiguous copy of `t` on device `d`.
inline Tensor copy_to_device(const Tensor& t, const c10::Device& d) {
    if (!t.defined() || same_device(t.device(), d)) return t;
    Tensor c = t.is_contiguous() ? t : t.contiguous();
#ifdef PT_USE_CUDA
    Tensor out;
    if (d.is_cpu()) {
        out = at::to_cpu(c);
    } else if (d.is_cuda()) {
        out = at::to_cuda(c, d.index() >= 0 ? d.index() : 0);
    } else {
        PT_CHECK_MSG(false, "to_device_autograd: unsupported target device ", d.str());
    }
    // at::to_cuda copies requires_grad / is_leaf flags of the source; the copy is
    // a plain tensor — autograd wiring (if any) is done by the caller.
    if (out.defined() && out.requires_grad()) out.set_requires_grad(false);
    return out;
#else
    PT_CHECK_MSG(false, "to_device_autograd: device transfer ", t.device().str(), " -> ",
                 d.str(), " requires a CUDA build");
    return Tensor();
#endif
}

// Backward of a device copy: the gradient goes back to the source device.
struct DeviceTransferBackward : public torch::autograd::Node {
    c10::Device src_device_;
    explicit DeviceTransferBackward(const c10::Device& src) : src_device_(src) {}

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g = grads[0];
        if (!g.defined()) return {Tensor()};
        return {copy_to_device(g, src_device_)};
    }
    std::string name() const override { return "DeviceTransferBackward"; }
};

// Differentiable device copy. Same device -> `t` itself (graph untouched).
inline Tensor to_device_autograd(const Tensor& t, const c10::Device& d) {
    if (!t.defined() || same_device(t.device(), d)) return t;
    Tensor out;
    {
        torch::autograd::NoGradGuard ng;
        out = copy_to_device(t, d);
    }
    if (torch::autograd::compute_requires_grad(t)) {
        auto fn = std::make_shared<DeviceTransferBackward>(t.device());
        fn->add_input_metadata(t);
        torch::autograd::set_grad_fn(out, fn);
        out.set_requires_grad(true);
    }
    return out;
}

// ----------------------------------------------------------------------------
// Softmax / LogSoftmax backward (dim-generic, uses Tensor ops -> CPU and CUDA)
// ----------------------------------------------------------------------------
// y = softmax(x, dim):      dx = y * (g - sum(g * y, dim))
struct SoftmaxBackward : public torch::autograd::Node {
    Tensor y_;
    int64_t dim_;
    SoftmaxBackward(const Tensor& y, int64_t dim) : y_(y), dim_(dim) {}
    void release_saved_tensors() override { y_ = Tensor(); }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g = grads[0];
        if (!g.defined()) return {Tensor()};
        Tensor gc = g.is_contiguous() ? g : g.contiguous();
        Tensor gy = gc.mul(y_);
        Tensor s = gy.sum(dim_, /*keepdim=*/true);   // broadcast along dim_
        Tensor dx = gy.sub(y_.mul(s));
        y_ = Tensor();
        return {dx};
    }
    std::string name() const override { return "SoftmaxBackward"; }
};

// z = log_softmax(x, dim):  dx = g - softmax(x) * sum(g, dim)
struct LogSoftmaxDimBackward : public torch::autograd::Node {
    Tensor z_;   // log_softmax output
    int64_t dim_;
    LogSoftmaxDimBackward(const Tensor& z, int64_t dim) : z_(z), dim_(dim) {}
    void release_saved_tensors() override { z_ = Tensor(); }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g = grads[0];
        if (!g.defined()) return {Tensor()};
        Tensor gc = g.is_contiguous() ? g : g.contiguous();
        Tensor s = gc.sum(dim_, /*keepdim=*/true);   // broadcast along dim_
        Tensor p = z_.exp();
        Tensor dx = gc.sub(p.mul(s));
        z_ = Tensor();
        return {dx};
    }
    std::string name() const override { return "LogSoftmaxDimBackward"; }
};

inline int64_t wrap_dim(int64_t dim, int64_t ndim) {
    if (dim < 0) dim += ndim;
    PT_CHECK_MSG(dim >= 0 && dim < (ndim > 0 ? ndim : 1), "dimension out of range");
    return dim;
}

// `y` is softmax(x, dim) computed without autograd; wires the graph to x.
// The node keeps a detached alias of y (same storage, no autograd meta) so the
// output does not own its own grad_fn through the saved tensor (no ref cycle).
inline Tensor attach_softmax_backward(Tensor y, const Tensor& x, int64_t dim) {
    if (!torch::autograd::compute_requires_grad(x)) return y;
    auto fn = std::make_shared<SoftmaxBackward>(y.detach(), wrap_dim(dim, x.dim()));
    fn->add_input_metadata(x);
    torch::autograd::set_grad_fn(y, fn);
    y.set_requires_grad(true);
    return y;
}

inline Tensor attach_log_softmax_backward(Tensor z, const Tensor& x, int64_t dim) {
    if (!torch::autograd::compute_requires_grad(x)) return z;
    auto fn = std::make_shared<LogSoftmaxDimBackward>(z.detach(), wrap_dim(dim, x.dim()));
    fn->add_input_metadata(x);
    torch::autograd::set_grad_fn(z, fn);
    z.set_requires_grad(true);
    return z;
}

// ----------------------------------------------------------------------------
// unbind with ONE backward node (multi-output: slice t has output_nr t).
// select_autograd per time step would allocate a full-size zero gradient per
// step in backward (O(T^2) for a sequence of length T).
// ----------------------------------------------------------------------------
struct UnbindBackward : public torch::autograd::Node {
    std::vector<int64_t> sizes_;
    int64_t dim_;
    c10::Device device_;
    UnbindBackward(std::vector<int64_t> sizes, int64_t dim, const c10::Device& dev)
        : sizes_(std::move(sizes)), dim_(dim), device_(dev) {}

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        bool any = false;
        for (const auto& g : grads) any = any || g.defined();
        if (!any) return {Tensor()};
        Tensor result = at::zeros(sizes_);
        const c10::Device host(c10::DeviceType::CPU);
        for (size_t t = 0; t < grads.size(); ++t) {
            if (!grads[t].defined()) continue;
            Tensor g = copy_to_device(grads[t], host);
            result.narrow(dim_, static_cast<int64_t>(t), 1).copy_(g.unsqueeze(dim_));
        }
        return {copy_to_device(result, device_)};
    }
    std::string name() const override { return "UnbindBackward"; }
};

inline std::vector<Tensor> unbind_autograd(const Tensor& x, int64_t dim) {
    dim = wrap_dim(dim, x.dim());
    const int64_t n = x.size(dim);
    std::vector<Tensor> out(static_cast<size_t>(n));
    std::shared_ptr<UnbindBackward> fn;
    if (torch::autograd::compute_requires_grad(x)) {
        fn = std::make_shared<UnbindBackward>(x.sizes().vec(), dim, x.device());
        fn->add_input_metadata(x);
    }
    // shared_ptr<Node> (not <UnbindBackward>): the friend template
    // set_grad_fn<T1,T2,T3> declared in Tensor.h would otherwise be the exact
    // match for a 3-argument call and it has no definition.
    std::shared_ptr<torch::autograd::Node> node = fn;
    for (int64_t t = 0; t < n; ++t) {
        Tensor s = at::native::select(x, dim, t);
        if (node) {
            torch::autograd::set_grad_fn(s, node, static_cast<uint32_t>(t));
            s.set_requires_grad(true);
        }
        out[static_cast<size_t>(t)] = s;
    }
    return out;
}

// ----------------------------------------------------------------------------
// Sparse linear map out[o] += w * in[i] (gathers: pad, nearest/bilinear
// interpolation, im2col/col2im, row lookup). Backward: grad_in[i] += w * g[o].
// ----------------------------------------------------------------------------
struct LinearMapBackward : public torch::autograd::Node {
    std::vector<int64_t> in_sizes_;
    std::vector<int64_t> out_idx_, in_idx_;
    std::vector<float> w_;   // empty -> all weights are 1
    c10::Device device_;
    LinearMapBackward(std::vector<int64_t> in_sizes, std::vector<int64_t> out_idx,
                      std::vector<int64_t> in_idx, std::vector<float> w, const c10::Device& dev)
        : in_sizes_(std::move(in_sizes)), out_idx_(std::move(out_idx)), in_idx_(std::move(in_idx)),
          w_(std::move(w)), device_(dev) {}
    void release_saved_tensors() override { out_idx_.clear(); in_idx_.clear(); w_.clear(); }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& g0 = grads[0];
        if (!g0.defined()) return {Tensor()};
        Tensor g = copy_to_device(g0, c10::Device(c10::DeviceType::CPU));
        g = g.is_contiguous() ? g : g.contiguous();
        const float* gd = g.data_ptr<float>();
        Tensor gi = at::zeros(in_sizes_);
        float* gid = gi.mutable_data_ptr<float>();
        const size_t n = out_idx_.size();
        if (w_.empty()) {
            for (size_t k = 0; k < n; ++k) gid[in_idx_[k]] += gd[out_idx_[k]];
        } else {
            for (size_t k = 0; k < n; ++k) gid[in_idx_[k]] += w_[k] * gd[out_idx_[k]];
        }
        release_saved_tensors();
        return {copy_to_device(gi, device_)};
    }
    std::string name() const override { return "LinearMapBackward"; }
};

inline Tensor attach_linear_map(Tensor out, const Tensor& input, std::vector<int64_t> out_idx,
                                std::vector<int64_t> in_idx, std::vector<float> w = {}) {
    if (!torch::autograd::compute_requires_grad(input)) return out;
    PT_CHECK_MSG(input.dtype() == c10::ScalarType::Float,
                 "backward of this op is implemented for float32 inputs only");
    auto fn = std::make_shared<LinearMapBackward>(input.sizes().vec(), std::move(out_idx),
                                                  std::move(in_idx), std::move(w), input.device());
    fn->add_input_metadata(input);
    torch::autograd::set_grad_fn(out, fn);
    out.set_requires_grad(true);
    return out;
}

// Inverted dropout with an explicit mask (gradient = upstream * mask).
template <typename Gen>
inline Tensor dropout_autograd(const Tensor& x, double p, Gen& gen) {
    if (p <= 0.0) return x;
    Tensor mask = at::empty(x.sizes().vec());
    float* m = mask.mutable_data_ptr<float>();
    const float scale = p >= 1.0 ? 0.0f : static_cast<float>(1.0 / (1.0 - p));
    // One draw from the generator keys a counter-based hash, so the mask is reproducible from the
    // seed, does not depend on the number of threads and is filled in parallel.
    const uint64_t key = (static_cast<uint64_t>(gen()) << 32) ^ static_cast<uint64_t>(gen());
    const uint32_t limit = static_cast<uint32_t>(std::min(4294967295.0, (1.0 - std::min(p, 1.0)) * 4294967296.0));
    constexpr int64_t kBlock = 4096;
    const int64_t n = mask.numel();
    at::native::detail::parallel_units((n + kBlock - 1) / kBlock, kBlock, [&](int64_t begin, int64_t end) {
        for (int64_t b = begin; b < end; ++b) {
            uint64_t k = key + static_cast<uint64_t>(b + 1) * 0x9E3779B97F4A7C15ull;   // SplitMix64
            k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
            k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
            k ^= k >> 31;
            const uint32_t k0 = static_cast<uint32_t>(k), k1 = static_cast<uint32_t>(k >> 32);
            const int32_t count = static_cast<int32_t>(std::min(kBlock, n - b * kBlock));
            float* to = m + b * kBlock;
            for (int32_t i = 0; i < count; ++i) {
                uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B9u + k0;                // MurmurHash3 mixing
                h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
                h = (h ^ (h >> 13)) * 0xC2B2AE35u;
                h = ((h ^ (h >> 16)) + k1) * 0x85EBCA6Bu;
                h ^= h >> 13;
                to[i] = h < limit ? scale : 0.0f;
            }
        }
    });
    return torch::autograd::mul_autograd(x, copy_to_device(mask, x.device()));
}

// ----------------------------------------------------------------------------
// Precomputed gradients (losses): out = f(inputs...), dOut/dInput_k given.
// Upstream grad: scalar (reduced loss) -> scale; same shape as the
// precomputed grad (reduction='none') -> elementwise product.
// ----------------------------------------------------------------------------
struct PrecomputedGradsBackward : public torch::autograd::Node {
    std::vector<Tensor> grads_;
    // Optional per-input map: element i of input k depends on upstream element
    // maps_[k][i] (reduction='none' where output and input shapes differ, e.g.
    // NLL/CE with spatial dims). Empty -> same-shape or row-major block mapping.
    std::vector<std::vector<int64_t>> maps_;
    explicit PrecomputedGradsBackward(std::vector<Tensor> g,
                                      std::vector<std::vector<int64_t>> maps = {})
        : grads_(std::move(g)), maps_(std::move(maps)) {}
    void release_saved_tensors() override { grads_.clear(); maps_.clear(); }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        const Tensor& up = grads[0];
        torch::autograd::variable_list out(grads_.size());
        if (!up.defined()) { grads_.clear(); return out; }
        Tensor upc = copy_to_device(up, c10::Device(c10::DeviceType::CPU));
        upc = upc.is_contiguous() ? upc : upc.contiguous();
        for (size_t k = 0; k < grads_.size(); ++k) {
            const Tensor& d = grads_[k];
            if (!d.defined() || !should_compute_output(k)) continue;
            Tensor r = at::empty(d.sizes());
            float* rp = r.mutable_data_ptr<float>();
            const float* dp = d.data_ptr<float>();
            const int64_t n = d.numel();
            const std::vector<int64_t>* map = (k < maps_.size() && !maps_[k].empty()) ? &maps_[k] : nullptr;
            if (upc.numel() == 1) {
                const float s = upc.data_ptr<float>()[0];
                for (int64_t i = 0; i < n; ++i) rp[i] = dp[i] * s;
            } else if (map) {
                const float* u = upc.data_ptr<float>();
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t o = (*map)[static_cast<size_t>(i)];
                    rp[i] = o >= 0 ? dp[i] * u[o] : 0.0f;
                }
            } else if (upc.numel() == n) {
                const float* u = upc.data_ptr<float>();
                for (int64_t i = 0; i < n; ++i) rp[i] = dp[i] * u[i];
            } else {
                // reduction='none' with a per-row loss: dOut[j]/dIn is stored with the
                // input's shape; rows of the input map onto the upstream elements.
                const int64_t m = upc.numel();
                PT_CHECK_MSG(m > 0 && n % m == 0, "PrecomputedGradsBackward: upstream shape mismatch");
                const int64_t per = n / m;
                const float* u = upc.data_ptr<float>();
                for (int64_t i = 0; i < n; ++i) rp[i] = dp[i] * u[i / per];
            }
            out[k] = r;
        }
        grads_.clear();
        return out;
    }
    std::string name() const override { return "PrecomputedGradsBackward"; }
};

// Attach dOut/dInput_k for the inputs that require grad. `pairs` holds
// (input tensor, dOut/dInput with the input's shape).
inline Tensor attach_precomputed_grads(Tensor out,
        const std::vector<std::pair<Tensor, Tensor>>& pairs,
        std::vector<std::vector<int64_t>> maps = {}) {
    bool any = false;
    for (const auto& p : pairs) any = any || torch::autograd::compute_requires_grad(p.first);
    if (!any) return out;
    std::vector<Tensor> g;
    g.reserve(pairs.size());
    for (const auto& p : pairs) g.push_back(p.second);
    auto fn = std::make_shared<PrecomputedGradsBackward>(std::move(g), std::move(maps));
    for (const auto& p : pairs) fn->add_input_metadata(p.first);
    torch::autograd::set_grad_fn(out, fn);
    out.set_requires_grad(true);
    return out;
}

// ----------------------------------------------------------------------------
// Index tensors: PyTorch convention is int64; the framework historically
// stores indices / class targets in float32. Read all three exactly.
// ----------------------------------------------------------------------------
inline bool is_index_dtype(const Tensor& t) {
    const auto d = t.dtype();
    return d == c10::ScalarType::Long || d == c10::ScalarType::Int ||
           d == c10::ScalarType::Float || d == c10::ScalarType::Double;
}

// Contiguous CPU view of an index tensor (Long/Int/Float/Double).
inline Tensor index_tensor_cpu(const Tensor& t) {
    PT_CHECK_MSG(t.defined(), "index tensor is undefined");
    PT_CHECK_MSG(is_index_dtype(t), "index/target tensor must be Long, Int, Float or Double");
    Tensor c = t;
#ifdef PT_USE_CUDA
    if (c.is_cuda()) c = copy_to_device(c, c10::Device(c10::DeviceType::CPU));
#endif
    return c.is_contiguous() ? c : c.contiguous();
}

inline int64_t index_at(const Tensor& contiguous_cpu_idx, int64_t i) {
    switch (contiguous_cpu_idx.dtype()) {
        case c10::ScalarType::Long:   return contiguous_cpu_idx.data_ptr<int64_t>()[i];
        case c10::ScalarType::Int:    return contiguous_cpu_idx.data_ptr<int32_t>()[i];
        case c10::ScalarType::Double: return static_cast<int64_t>(contiguous_cpu_idx.data_ptr<double>()[i]);
        default:                      return static_cast<int64_t>(contiguous_cpu_idx.data_ptr<float>()[i]);
    }
}

// Float copy of an index tensor (legacy backward nodes / CUDA kernels read
// float indices). Exact for |index| < 2^24.
inline Tensor to_index_float(const Tensor& idx) {
    if (idx.dtype() == c10::ScalarType::Float) return idx;
    Tensor c = index_tensor_cpu(idx);
    Tensor f = at::empty(c.sizes().vec());
    float* fp = f.mutable_data_ptr<float>();
    const int64_t n = c.numel();
    for (int64_t i = 0; i < n; ++i) {
        const int64_t v = index_at(c, i);
        PT_CHECK_MSG(v > -(int64_t(1) << 24) && v < (int64_t(1) << 24),
                     "index ", v, " is not exactly representable as float32 (|index| >= 2^24)");
        fp[i] = static_cast<float>(v);
    }
#ifdef PT_USE_CUDA
    if (idx.is_cuda()) f = copy_to_device(f, idx.device());
#endif
    return f;
}

} // namespace detail
} // namespace nn
} // namespace torch
