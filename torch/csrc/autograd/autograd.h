#pragma once

// ============================================================================
// Autograd - Automatic Differentiation System
// ============================================================================
// This is the main header for the autograd system. It provides:
// - Computational graph (Node, Edge)
// - Gradient metadata (AutogradMeta)
// - Backward engine (Engine)
// - Backward functions for all differentiable operations

// Core components
#include "torch/csrc/autograd/edge.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/node_pool.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/engine.h"
#include "torch/csrc/autograd/hooks.h"
#include "torch/csrc/autograd/anomaly_mode.h"

// Compiled inner loops for LTO on Elbrus
#include "aten/src/ATen/native/cpu/hot_loops.h"

// Zero-overhead float32 fast paths (skip dispatch for Elbrus E8C2)
#include "aten/src/ATen/native/cpu/FastOps.h"

// For graph cleanup
#include <queue>
#include <unordered_set>

// Backward functions
#include "torch/csrc/autograd/functions/MathBackward.h"
#include "torch/csrc/autograd/functions/ReduceBackward.h"
#include "torch/csrc/autograd/functions/LinearAlgebraBackward.h"
#include "torch/csrc/autograd/functions/ShapeBackward.h"
#include "torch/csrc/autograd/functions/IndexBackward.h"
#include "torch/csrc/autograd/functions/FusedBackward.h"
#include "torch/csrc/autograd/functions/ConvBackward.h"
#include "torch/csrc/autograd/functions/AttentionBackward.h"
#include "torch/csrc/autograd/functions/ToBackward.h"
#include "aten/src/ATen/native/Attention.h"

namespace torch {
namespace autograd {

using at::Tensor;
using at::Scalar;

// GradMode, NoGradGuard, EnableGradGuard are defined in grad_mode.h
// and included via node.h

// Helper function to check if grad tracking should be enabled for an operation
// (convenience wrappers that mirror compute_requires_grad)
inline bool should_compute_grad(const Tensor& t) {
    return compute_requires_grad(t);
}

inline bool should_compute_grad(const Tensor& a, const Tensor& b) {
    return compute_requires_grad(a, b);
}

// ============================================================================
// Implementations deferred from headers (to avoid circular dependencies)
// ============================================================================

// Implementation of Node::add_input_metadata
inline void Node::add_input_metadata(const Tensor& tensor) {
    if (tensor.defined() && tensor.requires_grad()) {
        add_next_edge(gradient_edge(tensor));
    } else {
        add_next_edge(Edge());
    }
}

namespace detail {
// How a node saves its OWN output: a detached alias (same storage and
// geometry, no autograd meta), see Node::saved_output.
inline Tensor saved_output_alias(const Tensor& out) {
    return out.defined() ? out.detach() : out;
}
} // namespace detail

// Implementation of Node::saved_output
inline Tensor Node::saved_output(const Tensor& alias, uint32_t output_nr) const {
    if (!alias.defined() || !GradMode::is_enabled()) return alias;
    std::shared_ptr<Node> self = std::const_pointer_cast<Node>(weak_from_this().lock());
    if (!self) return alias;  // node not owned by a shared_ptr: no graph to attach
    Tensor r = alias.detach();
    set_grad_fn(r, self, output_nr);
    return r;
}

// Implementation of AccumulateGrad::apply
inline variable_list AccumulateGrad::apply(variable_list&& grads) {
    auto impl_ptr = weak_impl_.lock();
    if (!impl_ptr) {
        return {};
    }

    if (grads.empty() || !grads[0].defined()) {
        return {};
    }

    // Get autograd meta (base class c10::AutogradMeta)
    auto* raw_meta = impl_ptr->autograd_meta();
    if (!raw_meta) {
        return {};
    }

    // Take the engine's (only) reference: the engine moves the gradient
    // buffer into apply(), so a use_count > 1 below means somebody else —
    // another gradient slot, another leaf's .grad, the caller's grad_output —
    // still observes this tensor.
    Tensor new_grad = std::move(grads[0]);

    // Run pre-accumulate grad_hooks_ (PyTorch tensor.register_hook() semantics):
    // hooks see the incoming gradient and may return a replacement gradient
    // that is then accumulated into tensor.grad. Undefined return = no change.
    {
        auto* maybe_impl = raw_meta->is_autograd_meta_impl_
                            ? static_cast<AutogradMetaImpl*>(raw_meta) : nullptr;
        if (maybe_impl && !maybe_impl->grad_hooks_.empty()) {
            Tensor hooked = run_grad_hooks(maybe_impl, new_grad);
            if (hooked.defined()) {
                new_grad = std::move(hooked);
            }
        }
    }

    // create_graph=true runs apply() with GradMode enabled: .grad must keep
    // the derivative graph and must never be updated in place.
    const bool grad_mode = GradMode::is_enabled();

    // Accumulate gradient (using base class grad_ field)
    if (!raw_meta->grad_) {
        // CRITICAL: store a contiguous gradient.
        // Backward ops like TBackward return transposed views (non-contiguous).
        // CUDA element-wise ops (add, sub, mul_scalar) read data_ptr sequentially
        // and ignore strides, so non-contiguous gradients produce wrong results
        // in gradient accumulation and SGD updates.
        //
        // Steal the buffer (zero-copy) only when nobody else can observe it;
        // later backward calls accumulate into .grad IN PLACE, so storing a
        // shared buffer made those updates leak into the other owner (audit
        // A03, E07: caller's grad_output tensor and sibling gradients mutated).
        if (grad_mode && new_grad.requires_grad()) {
            // create_graph: keep the derivative graph. Sharing the buffer is
            // safe: a .grad that requires grad is never updated in place
            // (see the branches below).
            raw_meta->grad_ = new_grad.getIntrusivePtr();
        } else if (new_grad.is_contiguous() && detail::exclusively_owned(new_grad)) {
            raw_meta->grad_ = new_grad.getIntrusivePtr();
        } else {
            Tensor copy = new_grad.is_contiguous() ? new_grad.clone() : new_grad.contiguous();
            if (!detail::exclusively_owned(copy)) copy = copy.clone();
            raw_meta->grad_ = copy.getIntrusivePtr();
        }
    } else if (grad_mode) {
        // Double backward: out-of-place, graph-recording sum (TensorAddBackward).
        // hot::add_inplace here kept only the first contribution's graph and
        // silently dropped the others' second derivatives (audit A03, E06).
        Tensor existing_grad(raw_meta->grad_);
        raw_meta->grad_ = existing_grad.add(new_grad).getIntrusivePtr();
    } else if (Tensor(raw_meta->grad_).requires_grad()) {
        // .grad still carries a derivative graph from an earlier
        // create_graph=true backward: do not mutate a graph tensor in place.
        Tensor existing_grad(raw_meta->grad_);
        Tensor summed = existing_grad.detach().add(new_grad);
        raw_meta->grad_ = summed.getIntrusivePtr();
    } else {
        Tensor grad_contig = new_grad.is_contiguous() ? new_grad : new_grad.contiguous();
        // In-place accumulate using hot::add_inplace — bypasses Tensor dispatch.
        // Eliminates: operator overload resolution, type checking, temporary creation.
        // On Elbrus E2K, each avoided Tensor op = ~3 malloc syscalls saved.
        Tensor existing_grad(raw_meta->grad_);
        const int64_t n = existing_grad.numel();
        if (n == grad_contig.numel() && existing_grad.is_contiguous()
            && existing_grad.dtype() == c10::ScalarType::Float
            && grad_contig.dtype() == c10::ScalarType::Float
            && existing_grad.is_cpu() && grad_contig.is_cpu()) {
            // FIX Bug3: only use float fast-path when both are float32
            // FIX (CUDA): host-only raw-pointer path — device tensors dispatch to add_()
            at::native::hot::add_inplace(
                existing_grad.mutable_data_ptr<float>(),
                grad_contig.data_ptr<float>(), n);
        } else {
            // Fallback for shape mismatch (shouldn't happen in normal training)
            existing_grad.add_(grad_contig);
        }
    }

    // Call hooks only if we have AutogradMetaImpl (hooks_ is not in base class)
    // Use type tag instead of dynamic_cast (saves ~20ns per call on x86 MSVC)
    auto* meta_impl = raw_meta->is_autograd_meta_impl_
                       ? static_cast<AutogradMetaImpl*>(raw_meta) : nullptr;
    if (meta_impl && !meta_impl->hooks_.empty()) {
        Tensor grad_tensor(raw_meta->grad_);
        for (auto& hook : meta_impl->hooks_) {
            hook(grad_tensor);
        }
    }

    return {};
}

// Debug counter for weak_ptr failures
inline std::atomic<int64_t> g_weak_ptr_hit{0};
inline std::atomic<int64_t> g_weak_ptr_miss{0};
inline std::atomic<int64_t> g_weak_ptr_upgrade{0};

inline void print_weak_ptr_stats() {
    std::cout << "[WEAK PTR] hit=" << g_weak_ptr_hit.load()
              << " miss=" << g_weak_ptr_miss.load()
              << " upgrade=" << g_weak_ptr_upgrade.load()
              << std::endl;
}

// Implementation of get_grad_accumulator
inline std::shared_ptr<Node> get_grad_accumulator(const Tensor& tensor) {
    if (!tensor.requires_grad() || !tensor.is_leaf()) {
        return nullptr;
    }

    // We need AutogradMetaImpl to store the grad_accumulator
    // Use const_cast since we're only upgrading internal metadata
    Tensor& mutable_tensor = const_cast<Tensor&>(tensor);

    // Check if we need to upgrade metadata (type tag avoids dynamic_cast)
    auto* raw_meta = tensor.autograd_meta();
    bool was_base = raw_meta && !raw_meta->is_autograd_meta_impl_;

    auto* meta = ensure_autograd_meta_impl(mutable_tensor);

    if (was_base) {
        g_weak_ptr_upgrade++;
    }

    // Check if we already have an accumulator
    auto accumulator = meta->grad_accumulator_.lock();
    if (accumulator) {
        g_weak_ptr_hit++;
        return accumulator;
    }

    g_weak_ptr_miss++;

    // Create a new accumulator
    accumulator = std::make_shared<AccumulateGrad>(tensor);
    meta->grad_accumulator_ = accumulator;
    return accumulator;
}

// ============================================================================
// Autograd Context for Forward Operations
// ============================================================================
// This macro makes it easy to create autograd-aware forward operations

#define AUTOGRAD_UNARY_OP(name, backward_class, save_input, save_result)      \
    inline Tensor name##_autograd(const Tensor& self) {                       \
        Tensor result = at::native::name(self);                               \
        if (compute_requires_grad(self)) {                                    \
            auto grad_fn = NodePool<backward_class>::make_shared(             \
                save_input ? self : Tensor(),                                 \
                save_result ? result : Tensor()                               \
            );                                                                \
            grad_fn->add_input_metadata(self);                                \
            set_grad_fn(result, grad_fn);                                     \
            result.set_requires_grad(true);                                   \
        }                                                                     \
        return result;                                                        \
    }

// ============================================================================
// Autograd-Aware Operations
// ============================================================================
// These wrap the native operations and set up the computational graph

namespace {

// Helper to create result with grad_fn
// Uses NodePool to recycle backward node objects (avoids malloc on Elbrus E2K)
template<typename BackwardT, typename... SavedArgs>
Tensor make_result_with_grad(
    Tensor result,
    const Tensor& input,
    SavedArgs&&... saved
) {
    if (compute_requires_grad(input)) {
        auto grad_fn = NodePool<BackwardT>::make_shared(std::forward<SavedArgs>(saved)...);
        grad_fn->add_input_metadata(input);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

template<typename BackwardT, typename... SavedArgs>
Tensor make_result_with_grad2(
    Tensor result,
    const Tensor& input1,
    const Tensor& input2,
    SavedArgs&&... saved
) {
    if (compute_requires_grad(input1, input2)) {
        auto grad_fn = NodePool<BackwardT>::make_shared(std::forward<SavedArgs>(saved)...);
        grad_fn->add_input_metadata(input1);
        grad_fn->add_input_metadata(input2);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

} // anonymous namespace

// ============================================================================
// Unary Operations with Autograd
// ============================================================================

// Unary ops use Tensor methods which have CUDA dispatch
inline Tensor neg_autograd(const Tensor& self) {
    Tensor result = self.neg();  // Has CUDA dispatch
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<NegBackward>::make_shared();
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor abs_autograd(const Tensor& self) {
    Tensor result = self.abs();  // Has CUDA dispatch
    return make_result_with_grad<AbsBackward>(result, self, self);
}

inline Tensor sqrt_autograd(const Tensor& self) {
    Tensor result = self.sqrt();  // Has CUDA dispatch
    return make_result_with_grad<SqrtBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor exp_autograd(const Tensor& self) {
    Tensor result = self.exp();  // Has CUDA dispatch
    return make_result_with_grad<ExpBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor log_autograd(const Tensor& self) {
    Tensor result = self.log();  // Has CUDA dispatch
    return make_result_with_grad<LogBackward>(result, self, self);
}

inline Tensor sin_autograd(const Tensor& self) {
    Tensor result = at::native::sin(self);  // No CUDA dispatch yet
    return make_result_with_grad<SinBackward>(result, self, self);
}

inline Tensor cos_autograd(const Tensor& self) {
    Tensor result = at::native::cos(self);  // No CUDA dispatch yet
    return make_result_with_grad<CosBackward>(result, self, self);
}

inline Tensor tanh_autograd(const Tensor& self) {
    Tensor result = self.tanh();  // Has CUDA dispatch
    return make_result_with_grad<TanhBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor sigmoid_autograd(const Tensor& self) {
    Tensor result = self.sigmoid();  // Has CUDA dispatch
    return make_result_with_grad<SigmoidBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor relu_autograd(const Tensor& self) {
    Tensor result = self.relu();  // Has CUDA dispatch
    return make_result_with_grad<ReluBackward>(result, self, self);
}

inline Tensor tan_autograd(const Tensor& self) {
    Tensor result = self.tan();
    return make_result_with_grad<TanBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor rsqrt_autograd(const Tensor& self) {
    Tensor result = self.rsqrt();  // Has CUDA dispatch
    return make_result_with_grad<RsqrtBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor square_autograd(const Tensor& self) {
    Tensor result = self.square();  // Has CUDA dispatch
    return make_result_with_grad<SquareBackward>(result, self, self);
}

inline Tensor reciprocal_autograd(const Tensor& self) {
    Tensor result = self.reciprocal();
    return make_result_with_grad<ReciprocalBackward>(result, self, detail::saved_output_alias(result));
}

inline Tensor log2_autograd(const Tensor& self) {
    Tensor result = self.log2();
    return make_result_with_grad<Log2Backward>(result, self, self);
}

inline Tensor log10_autograd(const Tensor& self) {
    Tensor result = self.log10();
    return make_result_with_grad<Log10Backward>(result, self, self);
}

// ============================================================================
// Activation Operations with Autograd
// ============================================================================

inline Tensor leaky_relu_autograd(const Tensor& self, double negative_slope = 0.01) {
    // Forward: compute leaky_relu
    Tensor result;
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable(self)) {
        result = at::cuda_ops::leaky_relu(self, static_cast<float>(negative_slope));
    } else
#endif
    {
        // float/double kernels (detail::pointwise_forward, MathBackward.h):
        // other dtypes used to be reinterpreted as float (audit A03 / A05-018)
        result = detail::pointwise_forward(self, "leaky_relu", [negative_slope](auto x) {
            using T = decltype(x);
            return x > T(0) ? x : x * static_cast<T>(negative_slope);
        });
    }

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<LeakyReluBackward>::make_shared(self, negative_slope);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor elu_autograd(const Tensor& self, double alpha = 1.0) {
    // Forward: compute ELU
    Tensor result = detail::pointwise_forward(self, "elu", [alpha](auto x) {
        using T = decltype(x);
        return x > T(0) ? x : static_cast<T>(alpha) * (std::exp(x) - T(1));
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<ELUBackward>::make_shared(self, alpha);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor selu_autograd(const Tensor& self) {
    // Forward: compute SELU
    Tensor result = detail::pointwise_forward(self, "selu", [](auto x) {
        using T = decltype(x);
        const T alpha = detail::pick<T>(1.6732632423543772848170429916717f, 1.6732632423543772848170429916717);
        const T scale = detail::pick<T>(1.0507009873554804934193349852946f, 1.0507009873554804934193349852946);
        return x > T(0) ? scale * x : scale * alpha * (std::exp(x) - T(1));
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<SELUBackward>::make_shared(self);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor mish_autograd(const Tensor& self) {
    // Forward: compute Mish = x * tanh(softplus(x))
    Tensor result = detail::pointwise_forward(self, "mish", [](auto x) {
        using T = decltype(x);
        T sp = std::log1p(std::exp(x));  // softplus
        return x * std::tanh(sp);
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<MishBackward>::make_shared(self);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor hardtanh_autograd(const Tensor& self, double min_val = -1.0, double max_val = 1.0) {
    // Forward: hardtanh = clamp(x, min_val, max_val)
    Tensor result = self.clamp(Scalar(min_val), Scalar(max_val));

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<HardtanhBackward>::make_shared(self, min_val, max_val);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor hardsigmoid_autograd(const Tensor& self) {
    // Forward: hardsigmoid(x) = 0 if x <= -3, 1 if x >= 3, x/6 + 0.5 otherwise
    Tensor result = detail::pointwise_forward(self, "hardsigmoid", [](auto x) {
        using T = decltype(x);
        if (x <= T(-3)) return T(0);
        if (x >= T(3)) return T(1);
        return x / T(6) + T(0.5);
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<HardsigmoidBackward>::make_shared(self);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor hardswish_autograd(const Tensor& self) {
    // Forward: hardswish(x) = x * hardsigmoid(x)
    Tensor result = detail::pointwise_forward(self, "hardswish", [](auto x) {
        using T = decltype(x);
        T hs;
        if (x <= T(-3)) {
            hs = T(0);
        } else if (x >= T(3)) {
            hs = T(1);
        } else {
            hs = x / T(6) + T(0.5);
        }
        return x * hs;
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<HardswishBackward>::make_shared(self);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor silu_autograd(const Tensor& self) {
    // Forward: SiLU(x) = x * sigmoid(x)
    Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
    Tensor sigmoid_x;
#ifdef PT_USE_CUDA
    if (self.is_cuda()) {
        sigmoid_x = self_contig.sigmoid();
        Tensor result = self_contig.mul(sigmoid_x);
        if (compute_requires_grad(self)) {
            auto grad_fn = std::make_shared<SiLUBackward>(self_contig, sigmoid_x);
            grad_fn->add_input_metadata(self);
            set_grad_fn(result, grad_fn);
            result.set_requires_grad(true);
        }
        return result;
    }
#endif
    // CPU fast path (float/double; other dtypes raise — they used to be
    // reinterpreted as float, audit A03 / A05-018)
    Tensor result = at::empty(self_contig.sizes(), at::TensorOptions().dtype(self_contig.dtype()));
    sigmoid_x = at::empty(self_contig.sizes(), at::TensorOptions().dtype(self_contig.dtype()));
    PT_DISPATCH_FLOATING_TYPES(self_contig.dtype(), "silu", [&] {
        const scalar_t* in_data = self_contig.data_ptr<scalar_t>();
        scalar_t* out_data = result.mutable_data_ptr<scalar_t>();
        scalar_t* sig_data = sigmoid_x.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < self_contig.numel(); ++i) {
            scalar_t sig = scalar_t(1) / (scalar_t(1) + std::exp(-in_data[i]));
            sig_data[i] = sig;
            out_data[i] = in_data[i] * sig;
        }
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = std::make_shared<SiLUBackward>(self_contig, sigmoid_x);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor gelu_autograd(const Tensor& self, bool approximate = false) {
    // Forward: GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
    Tensor result;

#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable</*Half=*/true>(self) &&
        !(approximate && self.dtype() == c10::ScalarType::Half)) {   // fp16 kernel: exact GELU only
        result = at::cuda_ops::gelu(self_contig, approximate);
        if (compute_requires_grad(self)) {
            auto grad_fn = std::make_shared<GeluBackward>(self_contig, approximate);
            grad_fn->add_input_metadata(self);
            set_grad_fn(result, grad_fn);
            result.set_requires_grad(true);
        }
        return result;
    }
#endif

    if (approximate && self_contig.dtype() == c10::ScalarType::Float) {
        result = at::empty(self_contig.sizes(), self_contig.dtype());
        at::native::hot::fused_gelu(self_contig.data_ptr<float>(), result.mutable_data_ptr<float>(),
                                    self_contig.numel());
    } else if (approximate) {
        // non-float (double): the same tanh formula (fused_gelu is float-only)
        result = detail::pointwise_forward(self_contig, "gelu_tanh", [](auto x) {
            using T = decltype(x);
            const T k = T(0.7978845608028654);
            return T(0.5) * x * (T(1) + std::tanh(k * (x + T(0.044715) * x * x * x)));
        });
    } else {
        // float/double (other dtypes used to be reinterpreted as float)
        result = detail::pointwise_forward(self_contig, "gelu", [](auto x) {
            using T = decltype(x);
            const T sqrt_half = detail::pick<T>(0.7071067811865476f, 0.7071067811865476);
            return T(0.5) * x * (T(1) + std::erf(x * sqrt_half));
        });
    }

    if (compute_requires_grad(self)) {
        auto grad_fn = std::make_shared<GeluBackward>(self_contig, approximate);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor softplus_autograd(const Tensor& self, double beta = 1.0, double threshold = 20.0) {
    // Forward: Softplus(x) = (1/beta) * ln(1 + exp(beta*x))
    Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
    Tensor result = detail::pointwise_forward(self_contig, "softplus", [beta, threshold](auto x) {
        using T = decltype(x);
        const T b = static_cast<T>(beta);
        const T inv_b = T(1) / b;
        if (x * b > static_cast<T>(threshold)) return x;
        return inv_b * std::log1p(std::exp(b * x));
    });

    if (compute_requires_grad(self)) {
        auto grad_fn = std::make_shared<SoftplusBackward>(self_contig, beta, threshold);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// Binary Operations with Autograd
// ============================================================================

// Binary ops — now Tensor::add/sub/mul/div have built-in autograd, so these
// wrappers use NoGradGuard to avoid double-wiring backward nodes and then
// attach their own backward. Kept for backward compatibility with existing
// call sites (tests, benchmarks).
inline Tensor add_autograd(const Tensor& self, const Tensor& other, Scalar alpha = 1) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.add(other, alpha);  // raw compute, no autograd
    }
    if (compute_requires_grad(self, other)) {
        auto grad_fn = NodePool<AddBackward>::make_shared(alpha, self.sizes(), other.sizes());
        grad_fn->add_input_metadata(self);
        grad_fn->add_input_metadata(other);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor sub_autograd(const Tensor& self, const Tensor& other, Scalar alpha = 1) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.sub(other, alpha);  // raw compute, no autograd
    }
    if (compute_requires_grad(self, other)) {
        auto grad_fn = NodePool<SubBackward>::make_shared(alpha, self.sizes(), other.sizes());
        grad_fn->add_input_metadata(self);
        grad_fn->add_input_metadata(other);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor mul_autograd(const Tensor& self, const Tensor& other) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.mul(other);  // raw compute, no autograd
    }
    return make_result_with_grad2<MulBackward>(result, self, other, self, other);
}

inline Tensor div_autograd(const Tensor& self, const Tensor& other) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.div(other);  // raw compute, no autograd
    }
    return make_result_with_grad2<DivBackward>(result, self, other, self, other);
}

inline Tensor pow_autograd(const Tensor& self, const Tensor& exponent) {
    Tensor result = self.pow(exponent);  // No CUDA dispatch yet
    return make_result_with_grad2<PowBackward>(result, self, exponent, self, exponent, detail::saved_output_alias(result));
}

// ============================================================================
// Scalar arithmetic with autograd (tensor op scalar → tensor)
// ============================================================================
// Python-op-bindings use these: `t + 2.0` / `2.0 * t` / `t / 3.0` need the
// gradient to keep flowing to `t`. The raw `Tensor::add(Scalar)` etc. skip
// autograd. These wrappers compute inside NoGradGuard then attach the
// matching {Add,Mul,Div}ScalarBackward node. SubScalar is expressed as
// AddScalar(-s) because d/dt[t - s] = 1 (same as add).

inline Tensor add_scalar_autograd(const Tensor& self, Scalar other) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.add(other);
    }
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<AddScalarBackward>::make_shared();
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor sub_scalar_autograd(const Tensor& self, Scalar other) {
    // t - s has the same gradient as t + s (both pass through grad unchanged).
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.sub(other);
    }
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<AddScalarBackward>::make_shared();
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor mul_scalar_autograd(const Tensor& self, Scalar other) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.mul(other);
    }
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<MulScalarBackward>::make_shared(other);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor div_scalar_autograd(const Tensor& self, Scalar other) {
    Tensor result;
    {
        NoGradGuard no_grad;
        result = self.div(other);
    }
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<DivScalarBackward>::make_shared(other);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// Right-side scalar variants for `s - t` and `s / t` (addition and multiplication
// commute, so `s + t` and `s * t` just forward to the left-side variants above).
//
// For s - t: d/dt[s - t] = -1, so the grad flowing back to t is -upstream.
// We compute via neg then add_scalar so both pieces are autograd-wired.
inline Tensor rsub_scalar_autograd(Scalar scalar, const Tensor& self) {
    return add_scalar_autograd(neg_autograd(self), scalar);
}

// For s / t: d/dt[s / t] = -s / t^2. Express as s * t.reciprocal() and defer
// to mul_scalar_autograd + ReciprocalBackward (already exists). Used rarely;
// if a future caller needs higher numerical stability, add a dedicated
// RDivScalarBackward node.
inline Tensor rdiv_scalar_autograd(Scalar scalar, const Tensor& self) {
    Tensor inv;
    {
        NoGradGuard no_grad;
        inv = self.reciprocal();
    }
    if (compute_requires_grad(self)) {
        // ReciprocalBackward(result) uses result=1/x to compute -grad*result^2.
        auto grad_fn = NodePool<ReciprocalBackward>::make_shared(detail::saved_output_alias(inv));
        grad_fn->add_input_metadata(self);
        set_grad_fn(inv, grad_fn);
        inv.set_requires_grad(true);
    }
    return mul_scalar_autograd(inv, scalar);
}

inline Tensor pow_autograd(const Tensor& self, Scalar exponent) {
    Tensor result = self.pow(exponent);  // No CUDA dispatch yet
    return make_result_with_grad<PowScalarBackward>(result, self, self, exponent);
}

// ============================================================================
// Reduction Operations with Autograd
// ============================================================================

// Reduction ops use Tensor methods which have CUDA dispatch
inline Tensor sum_autograd(const Tensor& self) {
    Tensor result = self.sum();  // Has CUDA dispatch
    return make_result_with_grad<SumBackward>(result, self, self.sizes());
}

inline Tensor sum_autograd(const Tensor& self, int64_t dim, bool keepdim = false) {
    Tensor result = self.sum(dim, keepdim);  // Has CUDA dispatch
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<SumDimBackward>::make_shared(self.sizes(), dim, keepdim);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor mean_autograd(const Tensor& self) {
    Tensor result = self.mean();  // No CUDA dispatch yet
    return make_result_with_grad<MeanBackward>(result, self, self.sizes());
}

inline Tensor mean_autograd(const Tensor& self, int64_t dim, bool keepdim = false) {
    Tensor result = self.mean(dim, keepdim);  // No CUDA dispatch yet
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<MeanDimBackward>::make_shared(self.sizes(), dim, keepdim);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// New Operations with Autograd
// ============================================================================

inline Tensor clamp_autograd(const Tensor& self, Scalar min_val, Scalar max_val) {
    Tensor result = self.clamp(min_val, max_val);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<ClampBackward>::make_shared(self, min_val.toDouble(), max_val.toDouble());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor triu_autograd(const Tensor& self, int64_t diagonal = 0) {
    Tensor result = at::native::triu(self, diagonal);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<TriuBackward>::make_shared(diagonal);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor tril_autograd(const Tensor& self, int64_t diagonal = 0) {
    Tensor result = at::native::tril(self, diagonal);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<TrilBackward>::make_shared(diagonal);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor diag_autograd(const Tensor& self, int64_t diagonal = 0) {
    Tensor result = at::native::diag(self, diagonal);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<DiagBackward>::make_shared(diagonal, self.sizes(), self.dim());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor cumsum_autograd(const Tensor& self, int64_t dim) {
    Tensor result = at::native::cumsum(self, dim);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<CumsumBackward>::make_shared(dim, self.sizes());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor cumprod_autograd(const Tensor& self, int64_t dim) {
    Tensor result = at::native::cumprod(self, dim);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<CumprodBackward>::make_shared(dim, self, detail::saved_output_alias(result));
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline std::tuple<Tensor, Tensor> sort_autograd(const Tensor& self, int64_t dim = -1, bool descending = false) {
    auto [values, indices] = at::native::sort(self, dim, descending);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<SortBackward>::make_shared(indices, dim, self.sizes());
        grad_fn->add_input_metadata(self);
        set_grad_fn(values, grad_fn);
        values.set_requires_grad(true);
    }
    return std::make_tuple(values, indices);
}

inline std::tuple<Tensor, Tensor> topk_autograd(const Tensor& self, int64_t k, int64_t dim = -1, bool largest = true, bool sorted = true) {
    auto [values, indices] = at::native::topk(self, k, dim, largest, sorted);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<TopkBackward>::make_shared(indices, dim, self.sizes());
        grad_fn->add_input_metadata(self);
        set_grad_fn(values, grad_fn);
        values.set_requires_grad(true);
    }
    return std::make_tuple(values, indices);
}

// ============================================================================
// Linear Algebra Operations with Autograd
// ============================================================================

// Linear algebra ops - use CUDA dispatched versions from torch:: namespace
inline Tensor mm_autograd(const Tensor& self, const Tensor& other) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable_any_shape(self, other)) {
        Tensor result = at::cuda_ops::mm(self, other);
        return make_result_with_grad2<MmBackward>(result, self, other, self, other);
    }
#endif
    Tensor result = at::native::mm(self, other);
    return make_result_with_grad2<MmBackward>(result, self, other, self, other);
}

inline Tensor mv_autograd(const Tensor& self, const Tensor& vec) {
    // mv: no CUDA dispatch yet, fallback to CPU
    Tensor result = at::native::mv(self, vec);
    return make_result_with_grad2<MvBackward>(result, self, vec, self, vec);
}

inline Tensor bmm_autograd(const Tensor& self, const Tensor& other) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable_any_shape(self, other)) {
        Tensor result = at::cuda_ops::bmm(self, other);
        return make_result_with_grad2<BmmBackward>(result, self, other, self, other);
    }
#endif
    Tensor result = at::native::bmm(self, other);
    return make_result_with_grad2<BmmBackward>(result, self, other, self, other);
}

inline Tensor matmul_autograd(const Tensor& self, const Tensor& other) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable_any_shape(self, other)) {
        // matmul dispatches to mm for 2D, bmm for 3D
        if (self.dim() == 2 && other.dim() == 2) {
            Tensor result = at::cuda_ops::mm(self, other);
            return make_result_with_grad2<MatmulBackward>(result, self, other, self, other);
        } else if (self.dim() == 3 && other.dim() == 3) {
            Tensor result = at::cuda_ops::bmm(self, other);
            return make_result_with_grad2<MatmulBackward>(result, self, other, self, other);
        }
    }
#endif
    Tensor result = at::native::matmul(self, other);
    return make_result_with_grad2<MatmulBackward>(result, self, other, self, other);
}

inline Tensor dot_autograd(const Tensor& self, const Tensor& other) {
    // dot: no CUDA dispatch yet, fallback to CPU
    Tensor result = at::native::dot(self, other);
    return make_result_with_grad2<DotBackward>(result, self, other, self, other);
}

inline Tensor einsum_autograd(const std::string& equation, const std::vector<Tensor>& tensors) {
    Tensor result = at::native::einsum(equation, tensors);

    bool any_requires_grad = false;
    for (const auto& t : tensors) {
        if (compute_requires_grad(t)) {
            any_requires_grad = true;
            break;
        }
    }

    if (any_requires_grad) {
        auto grad_fn = NodePool<EinsumBackward>::make_shared(equation, tensors);
        for (const auto& t : tensors) {
            grad_fn->add_input_metadata(t);
        }
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }

    return result;
}

// ============================================================================
// Shape Operations with Autograd
// ============================================================================

inline Tensor view_autograd(const Tensor& self, c10::IntArrayRef sizes) {
    Tensor result = at::native::view(self, sizes);
    return make_result_with_grad<ViewBackward>(result, self, self.sizes());
}

inline Tensor reshape_autograd(const Tensor& self, c10::IntArrayRef sizes) {
    Tensor result = at::native::reshape(self, sizes);
    return make_result_with_grad<ReshapeBackward>(result, self, self.sizes());
}

inline Tensor squeeze_autograd(const Tensor& self) {
    Tensor result = at::native::squeeze(self);
    return make_result_with_grad<SqueezeBackward>(result, self, self.sizes());
}

inline Tensor squeeze_autograd(const Tensor& self, int64_t dim) {
    Tensor result = at::native::squeeze(self, dim);
    return make_result_with_grad<SqueezeDimBackward>(result, self, dim);
}

inline Tensor unsqueeze_autograd(const Tensor& self, int64_t dim) {
    Tensor result = at::native::unsqueeze(self, dim);
    return make_result_with_grad<UnsqueezeBackward>(result, self, dim);
}

inline Tensor transpose_autograd(const Tensor& self, int64_t dim0, int64_t dim1) {
    Tensor result = at::native::transpose(self, dim0, dim1);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<TransposeBackward>::make_shared(dim0, dim1);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor t_autograd(const Tensor& self) {
    Tensor result = at::native::t(self);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<TBackward>::make_shared();
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor narrow_autograd(const Tensor& self, int64_t dim, int64_t start, int64_t length) {
    Tensor result = at::native::narrow(self, dim, start, length);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<NarrowBackward>::make_shared(self.sizes(), dim, start);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// Chunk with Autograd - uses narrow_autograd internally to preserve gradient chain
// chunk(x, N, dim) = [narrow(x, dim, 0, sz), narrow(x, dim, sz, sz), ...]
// ============================================================================
inline std::vector<Tensor> chunk_autograd(const Tensor& self, int64_t chunks, int64_t dim = 0) {
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK(chunks > 0);

    int64_t dim_size = self.size(dim);
    int64_t split_size = (dim_size + chunks - 1) / chunks;

    std::vector<Tensor> result;
    result.reserve(chunks);

    int64_t start = 0;
    while (start < dim_size) {
        int64_t length = std::min(split_size, dim_size - start);
        result.push_back(narrow_autograd(self, dim, start, length));
        start += length;
    }

    return result;
}

inline Tensor select_autograd(const Tensor& self, int64_t dim, int64_t index) {
    Tensor result = at::native::select(self, dim, index);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<SelectBackward>::make_shared(self.sizes(), dim, index);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// Index Operations with Autograd
// ============================================================================

inline Tensor index_with_tensor_autograd(const Tensor& self, int64_t dim, const Tensor& index) {
    Tensor result = at::native::index_with_tensor(self, dim, index);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<IndexWithTensorBackward>::make_shared(
            self.sizes().vec(), index, dim, self.dtype());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor boolean_index_autograd(const Tensor& self, const Tensor& mask) {
    Tensor result = at::native::boolean_index(self, mask);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<BooleanIndexBackward>::make_shared(
            self.sizes().vec(), mask, self.dtype());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ----------------------------------------------------------------------------
// where(condition, x, y) — gradients flow to x and y only (cond is bool).
// ----------------------------------------------------------------------------
inline Tensor where_autograd(const Tensor& condition,
                             const Tensor& x, const Tensor& y) {
    Tensor result = at::native::where(condition, x, y);
    if (compute_requires_grad(x, y)) {
        auto grad_fn = NodePool<WhereBackward>::make_shared(
            condition, x.sizes().vec(), y.sizes().vec(), result.dtype());
        grad_fn->add_input_metadata(x);
        grad_fn->add_input_metadata(y);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ----------------------------------------------------------------------------
// masked_fill(input, mask, scalar_value) — out-of-place variant with grad.
// ----------------------------------------------------------------------------
inline Tensor masked_fill_autograd(const Tensor& self,
                                   const Tensor& mask, Scalar value) {
    Tensor result = at::native::masked_fill(self, mask, value);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<MaskedFillBackward>::make_shared(mask);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ----------------------------------------------------------------------------
// gather(self, dim, index) — grad_input = zeros.scatter_add_(dim, idx, grad).
// ----------------------------------------------------------------------------
inline Tensor gather_autograd(const Tensor& self, int64_t dim,
                              const Tensor& index) {
    Tensor result = at::native::gather(self, dim, index);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<GatherBackward>::make_shared(
            self.sizes().vec(), index, dim, self.dtype());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ----------------------------------------------------------------------------
// scatter_add(self, dim, index, src) — out-of-place variant with grad.
// Grad flows to self (identity) and src (gather of grad_out at idx).
// ----------------------------------------------------------------------------
inline Tensor scatter_add_autograd(const Tensor& self, int64_t dim,
                                   const Tensor& index, const Tensor& src) {
    Tensor result = self.clone();
    at::native::scatter_add_(result, dim, index, src);
    bool self_grad = compute_requires_grad(self);
    bool src_grad = compute_requires_grad(src);
    if (self_grad || src_grad) {
        auto grad_fn = NodePool<ScatterAddBackward>::make_shared(
            index, dim, self_grad, src_grad);
        grad_fn->add_input_metadata(self);
        grad_fn->add_input_metadata(src);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ----------------------------------------------------------------------------
// norm(input, p, dim, keepdim) — per-dim p-norm with grad.
// ----------------------------------------------------------------------------
inline Tensor norm_autograd(const Tensor& self, Scalar p,
                            int64_t dim, bool keepdim = false) {
    Tensor result = at::native::norm(self, p, dim, keepdim);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<NormDimBackward>::make_shared(
            self, detail::saved_output_alias(result), p.toDouble(), dim, keepdim);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// Fused Linear Operations with Autograd
// ============================================================================
// These fuse multiple ops into a single forward computation and a single
// backward node, reducing tensor allocations by ~40% for MLP training.

// Fused: output = input @ weight^T + bias
// Creates 1 output tensor and 1 backward node (instead of 2+2 from mm+add)
namespace detail {
// The fused kernels and their backward nodes read raw float pointers of a
// dense weight/bias on the host. Anything else (Float64, CUDA, a transposed or
// strided weight) used to be reinterpreted — e.g. Float64 inputs gave a Float
// output of garbage (audit A03 / A05-018) — and now takes the unfused path.
inline bool fused_linear_supported(const Tensor& input, const Tensor& weight,
                                   const Tensor& bias, bool has_bias) {
    auto host_float = [](const Tensor& t) {
        return t.is_cpu() && t.dtype() == c10::ScalarType::Float;
    };
    if (input.dim() != 2 || weight.dim() != 2) return false;
    if (!host_float(input) || !host_float(weight) || !weight.is_contiguous()) return false;
    if (has_bias && bias.defined() && (!host_float(bias) || !bias.is_contiguous())) return false;
    return true;
}
inline Tensor unfused_linear(const Tensor& input, const Tensor& weight,
                             const Tensor& bias, bool has_bias) {
    Tensor out = mm_autograd(input, t_autograd(weight));
    if (has_bias && bias.defined()) out = add_autograd(out, bias, Scalar(1));
    return out;
}
} // namespace detail

inline Tensor fused_linear_autograd(const Tensor& input, const Tensor& weight,
                                     const Tensor& bias, bool has_bias) {
    if (!detail::fused_linear_supported(input, weight, bias, has_bias)) {
        return detail::unfused_linear(input, weight, bias, has_bias);
    }
    // input [M, K], weight [N, K] -> output [M, N]
    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    const int64_t M = input_contig.size(0);
    const int64_t K = input_contig.size(1);
    const int64_t N = weight.size(0);

    Tensor output = at::empty({M, N});
    float* out_data = output.mutable_data_ptr<float>();
    const float* x_data = input_contig.data_ptr<float>();
    const float* w_data = weight.data_ptr<float>();

    // output = input @ weight^T  (weight is [N, K])
    at::native::hot::sgemm_nt(M, K, N, 1.0f, x_data, K, w_data, K, 0.0f, out_data, N);

    // Fused bias add
    if (has_bias && bias.defined()) {
        const float* b_data = bias.data_ptr<float>();
        constexpr int VW = at::native::tuda::VecF::width;
        for (int64_t i = 0; i < M; ++i) {
            float* row = out_data + i * N;
            int64_t j = 0;
            for (; j + VW <= N; j += VW) {
                (at::native::tuda::VecF::load(row + j) +
                 at::native::tuda::VecF::load(b_data + j)).store(row + j);
            }
            for (; j < N; ++j) row[j] += b_data[j];
        }
    }

    // Output is float32, contiguous, CPU — mark trusted for downstream ops
    output.set_trusted(true);

    // Set up autograd graph: single backward node for input, weight, bias.
    // bias counts too (frozen weight + trainable bias received no gradient
    // before audit A04).
    if (compute_requires_grad(input, weight) ||
        (has_bias && bias.defined() && compute_requires_grad(bias))) {
        auto grad_fn = NodePool<FusedLinearBackward>::make_shared(
            input_contig, weight, has_bias);
        grad_fn->add_input_metadata(input);
        grad_fn->add_input_metadata(weight);
        if (has_bias && bias.defined()) {
            grad_fn->add_input_metadata(bias);
        }
        set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }

    return output;
}

// Fused: output = relu(input @ weight^T + bias)
// Creates 1 output tensor and 1 backward node (instead of 3+3 from mm+add+relu)
inline Tensor fused_linear_relu_autograd(const Tensor& input, const Tensor& weight,
                                          const Tensor& bias, bool has_bias) {
    if (!detail::fused_linear_supported(input, weight, bias, has_bias)) {
        return relu_autograd(detail::unfused_linear(input, weight, bias, has_bias));
    }
    // input [M, K], weight [N, K] -> output [M, N]
    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    const int64_t M = input_contig.size(0);
    const int64_t K = input_contig.size(1);
    const int64_t N = weight.size(0);

    Tensor output = at::empty({M, N});
    float* out_data = output.mutable_data_ptr<float>();
    const float* x_data = input_contig.data_ptr<float>();
    const float* w_data = weight.data_ptr<float>();

    // output = input @ weight^T
    at::native::hot::sgemm_nt(M, K, N, 1.0f, x_data, K, w_data, K, 0.0f, out_data, N);

    // Fused bias add + relu in single pass
    const int64_t total = M * N;
    if (has_bias && bias.defined()) {
        const float* b_data = bias.data_ptr<float>();
        for (int64_t i = 0; i < M; ++i) {
            float* row = out_data + i * N;
            for (int64_t j = 0; j < N; ++j) {
                float val = row[j] + b_data[j];
                row[j] = val > 0.0f ? val : 0.0f;
            }
        }
    } else {
        for (int64_t i = 0; i < total; ++i) {
            out_data[i] = out_data[i] > 0.0f ? out_data[i] : 0.0f;
        }
    }

    // Output is float32, contiguous, CPU — mark trusted for downstream ops
    output.set_trusted(true);

    // Set up autograd graph: single backward node
    if (compute_requires_grad(input, weight) ||
        (has_bias && bias.defined() && compute_requires_grad(bias))) {
        auto grad_fn = NodePool<FusedLinearReluBackward>::make_shared(
            input_contig, weight, detail::saved_output_alias(output), has_bias);
        grad_fn->add_input_metadata(input);
        grad_fn->add_input_metadata(weight);
        if (has_bias && bias.defined()) {
            grad_fn->add_input_metadata(bias);
        }
        set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }

    return output;
}

// ============================================================================
// Low-rank linear: output = input @ B^T @ A^T + bias
// ============================================================================
// A [N, rank], B [rank, K] — factored weight W ≈ A @ B [N, K]
// Forward: temp = input @ B^T [M, rank], output = temp @ A^T [M, N] + bias

inline Tensor low_rank_linear_autograd(const Tensor& input, const Tensor& A,
                                        const Tensor& B, const Tensor& bias,
                                        bool has_bias) {
    // input [M, K], A [N, rank], B [rank, K]
    Tensor input_contig = input.is_contiguous() ? input : input.contiguous();
    const int64_t M = input_contig.size(0);
    const int64_t K = input_contig.size(1);
    const int64_t rank = B.size(0);
    const int64_t N = A.size(0);

    // Step 1: temp = input @ B^T  [M, K] @ [K, rank] = [M, rank]
    Tensor temp = at::empty({M, rank});
    {
        const float* x_data = input_contig.data_ptr<float>();
        const float* b_data = B.data_ptr<float>();
        float* t_data = temp.mutable_data_ptr<float>();
        // B is [rank, K], we want input @ B^T = sgemm_nt(M, K, rank, ...)
        at::native::hot::sgemm_nt(M, K, rank, 1.0f, x_data, K, b_data, K, 0.0f, t_data, rank);
    }

    // Step 2: output = temp @ A^T  [M, rank] @ [rank, N] = [M, N]
    Tensor output = at::empty({M, N});
    {
        const float* t_data = temp.data_ptr<float>();
        const float* a_data = A.data_ptr<float>();
        float* o_data = output.mutable_data_ptr<float>();
        // A is [N, rank], we want temp @ A^T = sgemm_nt(M, rank, N, ...)
        at::native::hot::sgemm_nt(M, rank, N, 1.0f, t_data, rank, a_data, rank, 0.0f, o_data, N);
    }

    // Fused bias add
    if (has_bias && bias.defined()) {
        float* out_data = output.mutable_data_ptr<float>();
        const float* b_data = bias.data_ptr<float>();
        for (int64_t i = 0; i < M; ++i) {
            float* row = out_data + i * N;
            for (int64_t j = 0; j < N; ++j) row[j] += b_data[j];
        }
    }

    // Set up autograd graph
    if (compute_requires_grad(input, A) || compute_requires_grad(B) ||
        (has_bias && bias.defined() && compute_requires_grad(bias))) {
        auto grad_fn = NodePool<LowRankLinearBackward>::make_shared(
            input_contig, A, B, temp, has_bias);
        grad_fn->add_input_metadata(input);
        grad_fn->add_input_metadata(A);
        grad_fn->add_input_metadata(B);
        if (has_bias && bias.defined()) {
            grad_fn->add_input_metadata(bias);
        }
        set_grad_fn(output, grad_fn);
        output.set_requires_grad(true);
    }

    return output;
}

// ============================================================================
// Dtype Cast with Autograd
// ============================================================================
// `to_autograd(t, dtype)` is the autograd-aware counterpart to `Tensor::to(dtype)`.
// Forward: `result = t.to(dtype)` (bare cast).
// Backward: `grad_input = grad_output.to(source_dtype)`.
//
// Behaviour:
//   - If `t.dtype() == dtype` we return `t` unchanged (true no-op — preserves the
//     existing grad_fn, exactly like `Tensor::to(dtype)` does for the same case).
//   - We only attach a ToBackward node when both source and target dtypes are
//     floating-point. Casting an integer tensor cannot meaningfully participate
//     in autograd (gradients are not defined for int -> int), so we silently
//     return the bare cast without any grad_fn — matching PyTorch semantics.
//   - Respects `GradMode::is_enabled()` and `t.requires_grad()` via the existing
//     `compute_requires_grad(t)` helper.
inline Tensor to_autograd(const Tensor& t, c10::ScalarType dtype) {
    // No-op fast path: dtype already matches. Returning `t` unchanged is
    // intentional — it preserves any existing grad_fn on `t`.
    if (t.dtype() == dtype) {
        return t;
    }

    // Tensor::to(dtype) copies the buffer linearly (ignores strides/offset):
    // cast a contiguous copy so transposed/sliced/expanded views keep their values.
    Tensor result = (t.is_contiguous() ? t : t.contiguous()).to(dtype);

    // Only wire backward for floating-point <-> floating-point casts.
    // Integer casts are non-differentiable (no real-valued Jacobian), and
    // mixing them into the autograd graph would silently produce nonsense
    // gradients on the upstream FP path.
    const bool both_floating = c10::isFloatingType(t.dtype())
                            && c10::isFloatingType(dtype);

    if (both_floating && compute_requires_grad(t)) {
        auto grad_fn = NodePool<ToBackward>::make_shared(t.dtype());
        grad_fn->add_input_metadata(t);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// Tensor.backward() implementation
// ============================================================================

inline void tensor_backward(const Tensor& self, const Tensor& gradient = Tensor(),
                             bool retain_graph = false, bool create_graph = false) {
    Tensor grad = gradient;
    if (!grad.defined()) {
        // Default gradient is ones for scalar, error for non-scalar.
        // ones_like(self) — seed наследует dtype И форму self. at::ones({})
        // давал 0-dim Float32 seed: при self=Float64 граф читал буфер не тем
        // типом → тихо неверный градиент (аудит P0-2).
        if (self.numel() == 1) {
            grad = at::ones_like(self);
        } else {
            throw std::runtime_error(
                "grad can be implicitly created only for scalar outputs"
            );
        }
    }

    backward({self}, {grad}, retain_graph, create_graph);
}

// ============================================================================
// Graph Cleanup Functions
// ============================================================================
// These are critical for preventing memory leaks after backward()

// Clear the entire autograd graph starting from a tensor's grad_fn
// This recursively releases all nodes and breaks reference cycles
inline void clear_autograd_graph(Tensor& tensor) {
    auto* meta = get_autograd_meta(tensor);
    if (!meta || !meta->grad_fn) {
        return;
    }

    // Use a queue to traverse the graph (BFS)
    std::queue<std::shared_ptr<Node>> to_release;
    std::unordered_set<Node*> visited;

    to_release.push(meta->grad_fn);
    visited.insert(meta->grad_fn.get());

    while (!to_release.empty()) {
        auto node = to_release.front();
        to_release.pop();

        // Add children to queue before releasing
        for (const auto& edge : node->next_edges()) {
            if (edge.function && visited.find(edge.function.get()) == visited.end()) {
                visited.insert(edge.function.get());
                to_release.push(edge.function);
            }
        }

        // Release this node (clears next_edges and saved tensors)
        node->release();
    }

    // Finally clear the root grad_fn
    meta->grad_fn.reset();
    meta->is_leaf_ = true;
}

// Clear grad_fn from all tensors in a list
inline void clear_autograd_graph(std::vector<Tensor>& tensors) {
    for (auto& t : tensors) {
        clear_autograd_graph(t);
    }
}

// Clear the grad_fn from a gradient tensor (param.grad_)
// This is critical to break reference cycles from old backward passes
inline void clear_gradient_graph(Tensor& grad) {
    if (!grad.defined()) return;

    auto* meta = get_autograd_meta(grad);
    if (meta && meta->grad_fn) {
        // Just reset, don't traverse - gradients shouldn't have deep graphs
        meta->grad_fn.reset();
        meta->is_leaf_ = true;
    }
}

// Note: clear_param_gradients moved to nn.h to avoid circular dependency
// Use torch::nn::clear_param_gradients() instead

// ============================================================================
// Linalg Operations with Autograd
// ============================================================================

inline Tensor inverse_autograd(const Tensor& self) {
    Tensor result = at::native::inverse(self);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<InverseBackward>::make_shared(detail::saved_output_alias(result));
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor det_autograd(const Tensor& self) {
    Tensor result = at::native::det(self);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<DetBackward>::make_shared(self, detail::saved_output_alias(result));
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor cholesky_autograd(const Tensor& self, bool upper = false) {
    Tensor result = at::native::cholesky(self, upper);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<CholeskyBackward>::make_shared(detail::saved_output_alias(result));
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor trace_autograd(const Tensor& self) {
    Tensor result = at::native::trace(self);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<TraceBackward>::make_shared(self.size(0), self.size(1));
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// Flip/Roll/RepeatInterleave with Autograd
// ============================================================================

inline Tensor flip_autograd(const Tensor& self, c10::IntArrayRef dims) {
    Tensor result = at::native::flip(self, dims);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<FlipBackward>::make_shared(dims);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor roll_autograd(const Tensor& self, c10::IntArrayRef shifts, c10::IntArrayRef dims) {
    Tensor result = at::native::roll(self, shifts, dims);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<RollBackward>::make_shared(shifts, dims);
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

inline Tensor repeat_interleave_autograd(const Tensor& self, int64_t repeats, int64_t dim = 0) {
    Tensor result = at::native::repeat_interleave(self, repeats, dim);
    if (compute_requires_grad(self)) {
        auto grad_fn = NodePool<RepeatInterleaveBackward>::make_shared(repeats, dim, self.sizes());
        grad_fn->add_input_metadata(self);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// cat_autograd: concatenate tensors with gradient tracking
inline Tensor cat_autograd(const std::vector<Tensor>& tensors, int64_t dim) {
    Tensor result = at::native::cat(tensors, dim);

    bool any_requires_grad = false;
    for (auto& t : tensors) {
        if (t.requires_grad()) { any_requires_grad = true; break; }
    }

    if (any_requires_grad) {
        std::vector<int64_t> split_sizes;
        for (auto& t : tensors) {
            split_sizes.push_back(t.size(dim < 0 ? t.dim() + dim : dim));
        }
        auto grad_fn = std::make_shared<CatBackward>(split_sizes, dim < 0 ? result.dim() + dim : dim);
        for (auto& t : tensors) {
            grad_fn->add_input_metadata(t);
        }
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

// ============================================================================
// scaled_dot_product_attention (autograd wrapper)
// ----------------------------------------------------------------------------
// Mirrors the shape rules of at::native::scaled_dot_product_attention and
// attaches SdpaBackward so grad flows to Q, K, V. attn_mask does NOT receive
// gradient (matches PyTorch: mask is treated as non-differentiable).
// ============================================================================
inline Tensor scaled_dot_product_attention_autograd(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& attn_mask = Tensor(),
    float dropout_p = 0.0f,
    bool is_causal = false,
    float scale = -1.0f)
{
    // Fast path: no grad tracking → call native directly.
    const bool needs_grad = compute_requires_grad(query) ||
                            compute_requires_grad(key)   ||
                            compute_requires_grad(value);

    if (!needs_grad) {
        return at::native::scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal, scale);
    }

    PT_CHECK_MSG(query.dim() >= 2 && key.dim() == query.dim() && value.dim() == query.dim(),
                 "scaled_dot_product_attention: Q/K/V must share rank and be >= 2D");
    PT_CHECK_MSG(!(is_causal && attn_mask.defined()),
                 "scaled_dot_product_attention: is_causal and attn_mask are mutually exclusive");
    PT_CHECK_MSG(query.dtype() == c10::ScalarType::Float,
                 "scaled_dot_product_attention autograd path requires float32 on CPU");

    const int64_t nd = query.dim();
    const int64_t D = query.size(nd - 1);
    const float softmax_scale = (scale < 0.0f) ? (1.0f / std::sqrt((float)D)) : scale;

    // Canonicalize to [B, N, H, D] (detached copies — the grad-tracked inputs are the
    // caller's tensors; SdpaBackward holds pure-data snapshots for recomputation).
    // Canonical layout: [B, N, H, D]. 4D input is assumed to be [B, N, H, D]
    // (matching the FlashAttention CUDA kernel). For >=5D we flatten leading
    // batch dims, assuming shape [..., N, H, D].
    auto to_canonical = [](const Tensor& t) -> Tensor {
        const int64_t nd = t.dim();
        if (nd == 2)       return t.unsqueeze(0).unsqueeze(2);  // [N, D] → [1, N, 1, D]
        else if (nd == 3)  return t.unsqueeze(2);               // [B, N, D] → [B, N, 1, D]
        else if (nd == 4)  return t;                            // [B, N, H, D]
        else {
            int64_t D_loc = t.size(nd - 1);
            int64_t H_loc = t.size(nd - 2);
            int64_t N_loc = t.size(nd - 3);
            int64_t Bp = 1;
            for (int64_t i = 0; i < nd - 3; ++i) Bp *= t.size(i);
            return t.reshape({Bp, N_loc, H_loc, D_loc});
        }
    };

    Tensor qc = at::detail::host_dense(to_canonical(query));
    Tensor kc = at::detail::host_dense(to_canonical(key));
    Tensor vc = at::detail::host_dense(to_canonical(value));

    const int64_t B   = qc.size(0);
    const int64_t N_q = qc.size(1);
    const int64_t H   = qc.size(2);
    const int64_t N_k = kc.size(1);

    // Allocate buffers for backward: probs and (optional) dropout mask.
    Tensor probs = at::empty({B, H, N_q, N_k},
                             at::TensorOptions().dtype(c10::ScalarType::Float));
    Tensor drop_mask;
    // Always allocate dropout_mask for simplicity — we fill with 1.0 when p=0.
    drop_mask = at::empty({B, H, N_q, N_k},
                          at::TensorOptions().dtype(c10::ScalarType::Float));

    // Per-call dropout seed drawn from the default generator (at::manual_seed
    // controls it); the mask itself is saved for backward.
    uint64_t seed = at::Generator::getDefault().random_u64();

    Tensor out_canonical = at::native::sdpa_forward_cpu_impl(
        qc, kc, vc, at::detail::host_dense(attn_mask), dropout_p, is_causal, softmax_scale,
        /*training=*/(dropout_p > 0.0f), seed, &probs, &drop_mask);
    out_canonical = at::detail::on_device_of(out_canonical, query);

    // Un-canonicalize output to caller's layout.
    Tensor result;
    if (nd == 2) {
        result = out_canonical.squeeze(2).squeeze(0);
    } else if (nd == 3) {
        result = out_canonical.squeeze(2);
    } else if (nd == 4) {
        result = out_canonical;              // already [B, N, H, D]
    } else {
        std::vector<int64_t> final_shape = query.sizes().vec();
        final_shape[nd - 3] = out_canonical.size(1);  // N
        final_shape[nd - 2] = out_canonical.size(2);  // H
        final_shape[nd - 1] = out_canonical.size(3);  // D
        result = out_canonical.reshape(final_shape);
    }

    // Attach SdpaBackward — keeps canonical Q/K/V/probs/drop_mask alive.
    auto grad_fn = std::make_shared<SdpaBackward>(
        qc, kc, vc, probs, drop_mask, softmax_scale, (int)nd);
    grad_fn->add_input_metadata(query);
    grad_fn->add_input_metadata(key);
    grad_fn->add_input_metadata(value);
    set_grad_fn(result, grad_fn);
    result.set_requires_grad(true);
    return result;
}

} // namespace autograd
} // namespace torch
