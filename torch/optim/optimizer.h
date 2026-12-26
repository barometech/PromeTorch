#pragma once

#include "torch/nn/parameter.h"
#include "aten/src/ATen/ATen.h"
#include "torch/serialization.h"
#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <string>
#include <sstream>
#include <cmath>
#include <limits>
#include <optional>

namespace torch {
namespace optim {

using at::Tensor;
using nn::Parameter;

// ============================================================================
// ParamGroup - Groups parameters with shared optimizer options
// ============================================================================
// Allows different learning rates and other hyperparameters per group.
// Used for fine-tuning workflows like discriminative learning rates
// (e.g. lower LR for backbone, higher LR for classifier head).
//
// Inheritance semantics:
//   - `lr` is always concrete and is honored as-is by every optimizer,
//     including lr = 0 (the group is frozen). The single-vector optimizer
//     constructors copy options.lr into their default group.
//   - `weight_decay`, `momentum`, `betas`, `eps` are std::optional: an empty
//     optional (the default, or after reset()) means "inherit" — the optimizer
//     falls back to its own options_. `amsgrad` is a tri-state (-1 = inherit).
//     Any assigned value, including 0.0 (e.g. the usual "no weight decay for
//     biases / norms" group), is honored as given.
//   - "Not set" is never encoded as NaN: under -ffinite-math-only /
//     -ffast-math (every TU on E2K is compiled with LCC -ffast, see
//     CMakeLists.txt) a compiler may fold std::isnan() to false.
//
// Usage:
//   std::vector<ParamGroup> groups;
//   groups.push_back(ParamGroup(backbone_params, /*lr=*/1e-5));
//   groups.push_back(ParamGroup(head_params,     /*lr=*/1e-3));
//   AdamW opt(groups);
//   // or build incrementally:
//   AdamW opt({});
//   opt.add_param_group(ParamGroup(backbone_params, 1e-5));
//   opt.add_param_group(ParamGroup(head_params,     1e-3));

struct ParamGroup {
    std::vector<Parameter*> params;

    // Concrete learning rate — always honored by optimizers (0 = frozen group).
    double lr = 0.01;

    // Per-group overrides for optimizer hyperparameters.
    // Empty = "inherit from optimizer's default options"; any assigned value,
    // including 0.0, is honored.
    std::optional<double> weight_decay;
    std::optional<double> momentum;
    std::optional<double> betas[2];
    std::optional<double> eps;

    // Tri-state: -1 = inherit, 0 = false, 1 = true.
    int8_t amsgrad = -1;

    // Optional human-readable label (for logging / debugging).
    std::string name;

    ParamGroup() = default;

    explicit ParamGroup(std::vector<Parameter*> params_, double lr_ = 0.01)
        : params(std::move(params_)), lr(lr_) {}

    ParamGroup(std::vector<Parameter*> params_, double lr_, std::string name_)
        : params(std::move(params_)), lr(lr_), name(std::move(name_)) {}

    // Helpers for resolving "inherit" (empty) overrides against an optimizer default.
    static inline bool is_set(const std::optional<double>& v) { return v.has_value(); }
    // lr is always concrete; the fallback is accepted for symmetry with the others.
    inline double resolve_lr(double /*fallback*/) const {
        return lr;
    }
    inline double resolve_weight_decay(double fallback) const {
        return weight_decay.value_or(fallback);
    }
    inline double resolve_momentum(double fallback) const {
        return momentum.value_or(fallback);
    }
    inline double resolve_beta1(double fallback) const {
        return betas[0].value_or(fallback);
    }
    inline double resolve_beta2(double fallback) const {
        return betas[1].value_or(fallback);
    }
    inline double resolve_eps(double fallback) const {
        return eps.value_or(fallback);
    }
    inline bool resolve_amsgrad(bool fallback) const {
        return amsgrad < 0 ? fallback : (amsgrad != 0);
    }
};

// ============================================================================
// Per-parameter guards shared by the optimizers
// ============================================================================
// The fused CPU kernels and several ATen in-place ops used by the optimizers
// read parameter / gradient / state buffers as raw contiguous arrays of the
// parameter's numel. These helpers make every step either operate on buffers
// that satisfy that contract or fail with an explicit error, instead of
// reinterpreting other dtypes as float or indexing past a smaller buffer.
namespace detail {

// dtype / device of the parameter.
//   supports_double: the update runs through dtype-dispatched tensor ops;
//   supports_cuda:   the optimizer has a CUDA code path.
inline void check_param(const Parameter& p, const char* opt, bool supports_double = true,
                        bool supports_cuda = false) {
    const c10::ScalarType dt = p.data().dtype();
    PT_CHECK_MSG(dt == c10::ScalarType::Float || (supports_double && dt == c10::ScalarType::Double),
                 opt, ": unsupported parameter dtype ", c10::toString(dt),
                 supports_double ? " (supported: Float, Double)" : " (supported: Float)");
    PT_CHECK_MSG(supports_cuda || !p.data().is_cuda(), opt,
                 ": CUDA parameters are not supported by this optimizer");
}

// dtype / shape of this step's gradient (a new tensor after every backward, so it is
// checked on every step). Fields stored in the TensorImpl itself are compared first;
// the size values are read only for tensors with more than one dimension (a 0-/1-D
// tensor's sizes are determined by its numel).
inline void check_grad(const Parameter& p, const Tensor& grad, const char* opt) {
    const c10::TensorImpl* g = grad.unsafeGetTensorImpl();
    const c10::TensorImpl* w = p.data().unsafeGetTensorImpl();
    if (g->dtype() == w->dtype() && g->numel() == w->numel()) {
        const c10::IntArrayRef gs = g->sizes();
        const c10::IntArrayRef ws = w->sizes();
        if (gs.size() == ws.size() && (gs.size() <= 1 || gs.equals(ws))) return;
    }
    PT_CHECK_MSG(g->dtype() == w->dtype(), opt, ": gradient dtype ", c10::toString(g->dtype()),
                 " does not match parameter dtype ", c10::toString(w->dtype()));
    PT_CHECK_MSG(false, opt, ": gradient shape does not match parameter shape");
}

// Both (optimizers without per-parameter state, e.g. LBFGS).
inline void check_param_grad(const Parameter& p, const Tensor& grad, const char* opt,
                             bool supports_double = true, bool supports_cuda = false) {
    check_param(p, opt, supports_double, supports_cuda);
    check_grad(p, grad, opt);
}

// Layout of the parameter an optimizer state was last validated against: identity
// of the parameter tensor, dtype, device, sizes and strides. The parameter and
// state-buffer checks (check_param / check_state_buffer) run only when the
// parameter no longer matches it — first step, parameter tensor replaced or
// resized, state loaded from a checkpoint (load_state_dict() resets it); on every
// other step the optimizers compare this signature and check the gradient.
// `fused` caches "contiguous float32 CPU parameter" (fused kernel eligibility).
struct ParamSignature {
    const c10::TensorImpl* impl = nullptr;
    int64_t numel = -1;
    c10::ScalarType dtype = c10::ScalarType::Undefined;
    c10::DeviceType device_type = c10::DeviceType::CPU;
    int device_index = -1;
    bool contiguous = false;
    bool fused = false;
    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;

    // Fields stored in the TensorImpl itself are compared first. The size values are
    // read only for tensors with more than one dimension (0-/1-D: sizes follow from
    // numel), the stride values only for non-contiguous tensors (contiguous: strides
    // follow from the sizes).
    bool matches(const Parameter& p) const {
        const c10::TensorImpl* t = p.data().unsafeGetTensorImpl();
        if (impl == nullptr || t != impl || t->numel() != numel || t->dtype() != dtype ||
            t->is_contiguous() != contiguous) {
            return false;
        }
        const c10::Device d = t->device();
        if (d.type() != device_type || static_cast<int>(d.index()) != device_index) return false;
        const c10::IntArrayRef s = t->sizes();
        if (s.size() != sizes.size()) return false;
        if (s.size() > 1) {
            for (size_t i = 0; i < sizes.size(); ++i) {
                if (s[i] != sizes[i]) return false;
            }
        }
        if (contiguous) return true;
        const c10::IntArrayRef st = t->strides();
        for (size_t i = 0; i < strides.size(); ++i) {
            if (st[i] != strides[i]) return false;
        }
        return true;
    }

    void capture(const Parameter& p) {
        const c10::TensorImpl* t = p.data().unsafeGetTensorImpl();
        const c10::Device d = t->device();
        const c10::IntArrayRef s = t->sizes();
        const c10::IntArrayRef st = t->strides();
        impl = t;
        numel = t->numel();
        dtype = t->dtype();
        device_type = d.type();
        device_index = static_cast<int>(d.index());
        contiguous = t->is_contiguous();
        sizes.assign(s.data(), s.data() + s.size());
        strides.assign(st.data(), st.data() + st.size());
        fused = dtype == c10::ScalarType::Float && device_type == c10::DeviceType::CPU && contiguous;
    }

    void reset() { impl = nullptr; }
};

// Zero-initialized state buffer with the parameter's shape, dtype and (CPU / CUDA) device.
inline Tensor zeros_state(const Parameter& p) {
    at::TensorOptions options = at::TensorOptions().dtype(p.data().dtype());
    if (p.data().is_cuda()) options = options.device(p.data().device());
    return at::zeros(p.sizes(), options);
}

// An element-wise state buffer must match its parameter in shape and dtype and
// be contiguous (e.g. after load_optimizer_state of another model's checkpoint).
// A state loaded from a checkpoint is moved to the parameter's device first.
inline void check_state_buffer(Tensor& t, const Parameter& p, const char* opt, const char* name) {
#ifdef PT_USE_CUDA
    if (t.defined() && t.device() != p.data().device()) {
        t = p.data().is_cuda() ? at::to_cuda_like(t, p.data()) : at::to_cpu(t);
    }
#endif
    PT_CHECK_MSG(t.defined() && t.sizes() == p.data().sizes() && t.dtype() == p.data().dtype() &&
                     t.is_contiguous(),
                 opt, ": optimizer state '", name,
                 "' does not match its parameter (shape/dtype/layout); was it loaded from a different model?");
}

// Value of a one-element tensor of any dtype (Tensor::item() dispatches on dtype).
inline double scalar_value(const Tensor& t) {
    return t.item().toDouble();
}

// Step counters are checkpointed as 0-dim int64 tensors (exact for every count).
// Checkpoints written before stored them as 0-dim float32, exact only up to
// 2^24; step_from_tensor() reads both (and int32 / float64).
inline Tensor step_tensor(int64_t step) {
    Tensor t = at::zeros({}, at::TensorOptions().dtype(c10::ScalarType::Long));
    t.mutable_data_ptr<int64_t>()[0] = step;
    return t;
}

inline int64_t step_from_tensor(const Tensor& t) {
    PT_CHECK_MSG(t.defined() && t.numel() == 1, "optimizer state: 'step' must hold one value");
    Tensor c = t.contiguous();
    switch (c.dtype()) {
        case c10::ScalarType::Long: return c.data_ptr<int64_t>()[0];
        case c10::ScalarType::Int: return c.data_ptr<int32_t>()[0];
        case c10::ScalarType::Float: return static_cast<int64_t>(c.data_ptr<float>()[0]);
        case c10::ScalarType::Double: return static_cast<int64_t>(c.data_ptr<double>()[0]);
        default:
            PT_CHECK_MSG(false, "optimizer state: unsupported dtype of 'step': ", c10::toString(c.dtype()));
    }
    return 0;
}

// Contiguous working tensor for one parameter update. A non-contiguous parameter
// (e.g. a transposed view) is updated on a contiguous copy which commit() writes
// back with the stride-aware copy_; contiguous parameters are used in place.
class ContiguousParam {
public:
    explicit ContiguousParam(Parameter& p)
        : p_(p), in_place_(p.data().is_contiguous()),
          work_(in_place_ ? p.data() : p.data().contiguous()) {}
    Tensor& get() { return work_; }
    void commit() {
        if (!in_place_) p_.data().copy_(work_);
    }
private:
    Parameter& p_;
    bool in_place_;
    Tensor work_;
};

}  // namespace detail

// ============================================================================
// OptimizerState - Per-parameter state storage
// ============================================================================

struct OptimizerParamState {
    virtual ~OptimizerParamState() = default;

    // Serialize this state into a map of named tensors + scalar metadata.
    // Scalars are stored as 0-dim tensors.
    virtual std::unordered_map<std::string, Tensor> save() const {
        return {};
    }

    // Restore state from a map of named tensors.
    virtual void load(const std::unordered_map<std::string, Tensor>& /*m*/) {}

    // Parameter layout this state was last validated against (not serialized; see
    // detail::ParamSignature). Optimizer::load_state_dict() resets it.
    detail::ParamSignature validated_for;
};

namespace detail {
// True when the state exists and was validated for the parameter's current layout.
inline bool validated(const OptimizerParamState* state, const Parameter& p) {
    return state != nullptr && state->validated_for.matches(p);
}
}  // namespace detail

// ============================================================================
// OptimizerStateDict — serializable optimizer checkpoint
// ============================================================================
// Format:
//   param_states: map from param index (as string) to per-param state tensors
//   Step counts are stored as 0-dim int64 tensors (older checkpoints: 0-dim
//   float32, still readable); other scalar values as 0-dim float tensors.

struct OptimizerStateDict {
    // Per-parameter states: key = param index "0", "1", ...
    // Value = map of named tensors (e.g. "exp_avg", "exp_avg_sq", "step")
    std::unordered_map<std::string, std::unordered_map<std::string, Tensor>> param_states;

    // Flatten to a single StateDict for binary serialization
    StateDict flatten() const {
        StateDict flat;
        for (const auto& [idx, state_map] : param_states) {
            for (const auto& [key, tensor] : state_map) {
                flat["state." + idx + "." + key] = tensor;
            }
        }
        return flat;
    }

    // Unflatten from a single StateDict
    static OptimizerStateDict unflatten(const StateDict& flat) {
        OptimizerStateDict osd;
        const std::string prefix = "state.";
        for (const auto& [full_key, tensor] : flat) {
            if (full_key.substr(0, prefix.size()) != prefix) continue;
            // Parse "state.<idx>.<key>"
            auto rest = full_key.substr(prefix.size());
            auto dot = rest.find('.');
            if (dot == std::string::npos) continue;
            std::string idx = rest.substr(0, dot);
            std::string key = rest.substr(dot + 1);
            osd.param_states[idx][key] = tensor;
        }
        return osd;
    }
};

// ============================================================================
// Optimizer - Base class for all optimizers
// ============================================================================
// Optimizers update model parameters based on computed gradients.
// All optimizers inherit from this base class and implement step().
//
// Usage:
//   auto optimizer = SGD(model.parameters(), /*lr=*/0.01);
//   for (auto& batch : dataloader) {
//       optimizer.zero_grad();
//       auto loss = model.forward(batch);
//       loss.backward();
//       optimizer.step();
//   }

class Optimizer {
public:
    Optimizer() = default;

    // Every parameter is updated at most once per step(): a parameter listed
    // twice inside one group is kept once, a parameter present in two groups is
    // rejected (conflicting hyperparameters; torch.optim raises ValueError too).
    // Two Parameter handles wrapping the same tensor count as the same parameter.
    explicit Optimizer(std::vector<Parameter*> params, double lr = 0.01)
        : param_groups_{ParamGroup(std::move(params), lr)} {
        validate_param_groups();
    }

    explicit Optimizer(std::vector<ParamGroup> param_groups)
        : param_groups_(std::move(param_groups)) {
        validate_param_groups();
    }

    virtual ~Optimizer() = default;

    // ========================================================================
    // Core Interface
    // ========================================================================

    // Perform a single optimization step
    virtual void step() = 0;

    // Zero out all parameter gradients
    virtual void zero_grad(bool set_to_none = false) {
        for (auto& group : param_groups_) {
            for (auto* param : group.params) {
                if (param->defined()) {
                    if (set_to_none) {
                        // Set gradient to undefined
                        param->set_grad(Tensor());
                    } else {
                        // Zero the gradient
                        param->zero_grad();
                    }
                }
            }
        }
    }

    // ========================================================================
    // Parameter Groups
    // ========================================================================

    // Kernels write the parameters through raw pointers: tells autograd that they have changed.
    void mark_parameters_modified() {
        for (auto& group : param_groups_) {
            for (auto* p : group.params) {
                if (p && p->defined() && p->grad().defined()) p->data().bump_version();
            }
        }
    }

    void add_param_group(ParamGroup group) {
        dedup_group(group);
        for (auto* p : group.params) {
            const void* key = param_key(p);
            for (const auto& existing : param_groups_) {
                for (auto* q : existing.params) {
                    PT_CHECK_MSG(param_key(q) != key,
                                 "add_param_group: a parameter already belongs to another parameter group");
                }
            }
        }
        param_groups_.push_back(std::move(group));
    }

    std::vector<ParamGroup>& param_groups() {
        return param_groups_;
    }

    const std::vector<ParamGroup>& param_groups() const {
        return param_groups_;
    }

    // ========================================================================
    // State Management
    // ========================================================================

    // Get state for a specific parameter
    template<typename StateT>
    StateT* get_state(Parameter* param) {
        auto it = state_.find(param);
        if (it == state_.end()) {
            return nullptr;
        }
        return static_cast<StateT*>(it->second.get());
    }

    // Set state for a specific parameter
    template<typename StateT>
    void set_state(Parameter* param, std::unique_ptr<StateT> state) {
        state_[param] = std::move(state);
    }

    // Get or create state for a parameter
    template<typename StateT>
    StateT* get_or_create_state(Parameter* param) {
        auto* existing = get_state<StateT>(param);
        if (existing) {
            return existing;
        }
        auto state = std::make_unique<StateT>();
        auto* ptr = state.get();
        set_state(param, std::move(state));
        return ptr;
    }

    // ========================================================================
    // Learning Rate
    // ========================================================================

    // Get the learning rate of the first parameter group
    double get_lr() const {
        if (param_groups_.empty()) return 0.0;
        return param_groups_[0].lr;
    }

    // Set learning rate for all parameter groups
    void set_lr(double lr) {
        for (auto& group : param_groups_) {
            group.lr = lr;
        }
    }

    // ========================================================================
    // State Dict — save/load optimizer state for checkpoint resume
    // ========================================================================

    // Build a linear list of all parameters across all param groups (stable ordering).
    std::vector<Parameter*> all_params() const {
        std::vector<Parameter*> result;
        for (const auto& group : param_groups_) {
            for (auto* p : group.params) {
                result.push_back(p);
            }
        }
        return result;
    }

    // Save optimizer state to an OptimizerStateDict.
    // Each parameter that has state gets an entry keyed by its linear index.
    virtual OptimizerStateDict state_dict() const {
        OptimizerStateDict osd;
        auto params = all_params();
        for (size_t i = 0; i < params.size(); ++i) {
            auto it = state_.find(params[i]);
            if (it != state_.end() && it->second) {
                auto saved = it->second->save();
                if (!saved.empty()) {
                    osd.param_states[std::to_string(i)] = std::move(saved);
                }
            }
        }
        return osd;
    }

    // Restore optimizer state from an OptimizerStateDict.
    // Subclasses must override create_state_from_map() to produce the right
    // state type from the saved tensor map.
    virtual void load_state_dict(const OptimizerStateDict& osd) {
        auto params = all_params();
        for (const auto& [idx_str, state_map] : osd.param_states) {
            size_t idx = std::stoull(idx_str);
            if (idx >= params.size()) continue;
            Parameter* param = params[idx];
            // Get or create state, then load
            auto it = state_.find(param);
            if (it != state_.end() && it->second) {
                it->second->load(state_map);
                it->second->validated_for.reset();  // loaded buffers are checked on the next step
            } else {
                // Create new state via virtual factory
                auto new_state = create_param_state();
                if (new_state) {
                    new_state->load(state_map);
                    state_[param] = std::move(new_state);
                }
            }
        }
    }

    // Save optimizer state to a binary file (PTOR format).
    void save_optimizer_state(const std::string& path) const {
        auto osd = state_dict();
        auto flat = osd.flatten();
        torch::save_state_dict(flat, path);
    }

    // Load optimizer state from a binary file (PTOR format).
    void load_optimizer_state(const std::string& path) {
        auto flat = torch::load_state_dict(path);
        auto osd = OptimizerStateDict::unflatten(flat);
        load_state_dict(osd);
    }

protected:
    // Factory for creating the correct OptimizerParamState subclass.
    // Subclasses override this to return their specific state type.
    virtual std::unique_ptr<OptimizerParamState> create_param_state() const {
        return nullptr;
    }

    std::vector<ParamGroup> param_groups_;
    std::unordered_map<Parameter*, std::unique_ptr<OptimizerParamState>> state_;

private:
    // Identity of a trainable tensor: Parameter handles that wrap the same
    // TensorImpl (tied weights) share storage and gradient, so they are one
    // parameter for the optimizer.
    static const void* param_key(const Parameter* p) {
        if (p != nullptr && p->defined()) {
            return static_cast<const void*>(p->data().unsafeGetTensorImpl());
        }
        return static_cast<const void*>(p);
    }

    // Keep the first occurrence of every parameter of a group.
    static void dedup_group(ParamGroup& group) {
        std::unordered_set<const void*> seen;
        std::vector<Parameter*> kept;
        kept.reserve(group.params.size());
        for (auto* p : group.params) {
            if (seen.insert(param_key(p)).second) kept.push_back(p);
        }
        group.params.swap(kept);
    }

    void validate_param_groups() {
        std::unordered_set<const void*> all;
        for (auto& group : param_groups_) {
            dedup_group(group);
            for (auto* p : group.params) {
                PT_CHECK_MSG(all.insert(param_key(p)).second,
                             "optimizer: a parameter appears in more than one parameter group");
            }
        }
    }
};

} // namespace optim
} // namespace torch
