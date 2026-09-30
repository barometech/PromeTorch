#pragma once

// ============================================================================
// GradScaler for Mixed Precision Training
// ============================================================================
// Loss scaling to prevent gradient underflow in FP16/BF16 training.
//
// Usage:
//   GradScaler scaler;
//   for (auto& batch : dataloader) {
//       optimizer.zero_grad();
//
//       // Forward pass with autocast (FP16)
//       auto loss = model(input);
//
//       // Scale loss and backward
//       scaler.scale(loss).backward();
//
//       // Unscale, clip, and step
//       scaler.unscale(optimizer);
//       clip_grad_norm_(model.parameters(), 1.0);
//       scaler.step(optimizer);
//
//       // Update scale factor
//       scaler.update();
//   }
//
// Contract (mirrors torch.amp.GradScaler, PyTorch 2.x):
//   * unscale(opt) divides every defined gradient of `opt` by the current scale
//     and writes the result back into the Parameter (Parameter::set_grad), so a
//     following clip_grad_norm_ / optimizer.step() sees unscaled values. It also
//     records, per optimizer, whether any of those gradients was inf/nan.
//     Calling it again for the same optimizer before update() is a no-op.
//   * step(opt) unscales (if not done yet) and runs opt.step() unless THIS
//     optimizer's gradients contained inf/nan; returns whether it stepped.
//     Calling step() twice for the same optimizer before update() throws.
//   * update() backs the scale off if ANY optimizer seen since the previous
//     update() had inf/nan, otherwise counts a finite iteration (growth after
//     growth_interval of them), and resets the per-optimizer bookkeeping.
//   * inf/nan detection is bit-exact (IEEE exponent all-ones) and therefore
//     independent of -ffast-math / -ffinite-math-only (E2K builds use -ffast).
//   * Supported gradient dtypes: Float32/Float64/Half/BFloat16 on CPU,
//     Float32 on CUDA. Anything else is an explicit error, never a silent skip.

#include "aten/src/ATen/ATen.h"
#include "torch/optim/optimizer.h"
#include "torch/csrc/autograd/grad_mode.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <unordered_set>

#ifdef PT_USE_CUDA
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "aten/src/ATen/cuda/CUDAOps.h"
#include "c10/cuda/CUDAAllocator.h"   // c10::cuda::CUDAGuard
#endif

namespace torch {
namespace amp {

// ============================================================================
// GradScaler Configuration
// ============================================================================

struct GradScalerOptions {
    // Initial loss scale
    double init_scale = 65536.0;  // 2^16

    // Factor to multiply scale when increasing
    double growth_factor = 2.0;

    // Factor to multiply scale when decreasing
    double backoff_factor = 0.5;

    // Number of consecutive non-inf/nan iterations before increasing scale
    int growth_interval = 2000;

    // Enable scaler (set to false to disable scaling)
    bool enabled = true;
};

namespace detail {

// ----------------------------------------------------------------------------
// Bit-exact non-finite checks. A value is inf or nan iff all exponent bits are
// set. Deliberately NOT std::isinf/std::isnan: under -ffinite-math-only (part of
// -ffast-math, and of LCC's -ffast used for every E2K TU) the compiler may fold
// those to `false`, which silently disables overflow skipping.
// Also no narrowing: a finite double above FLT_MAX is finite.
// ----------------------------------------------------------------------------
inline bool is_nonfinite_bits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x7f800000u) == 0x7f800000u;
}
inline bool is_nonfinite_bits(double v) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof(u));
    return (u & 0x7ff0000000000000ull) == 0x7ff0000000000000ull;
}
inline bool is_nonfinite_bits(c10::Half v) {
    return (v.x & 0x7c00u) == 0x7c00u;
}
inline bool is_nonfinite_bits(c10::BFloat16 v) {
    return (v.x & 0x7f80u) == 0x7f80u;
}

// dst[i] = src[i] * inv, computed in `Acc` precision (float for FP32/FP16/BF16,
// double for FP64). Returns true if any INPUT element was inf/nan.
template <typename T, typename Acc>
inline bool unscale_cpu_kernel(const T* src, T* dst, int64_t n, Acc inv) {
    bool found = false;
    for (int64_t i = 0; i < n; ++i) {
        const T v = src[i];
        found = found || is_nonfinite_bits(v);
        dst[i] = static_cast<T>(static_cast<Acc>(v) * inv);
    }
    return found;
}

// Throws (before anything is modified) if `grad` cannot be unscaled.
inline void check_grad_supported(const at::Tensor& grad) {
    const auto dt = grad.dtype();
    if (grad.is_cpu()) {
        PT_CHECK_MSG(dt == c10::ScalarType::Float || dt == c10::ScalarType::Double ||
                     dt == c10::ScalarType::Half || dt == c10::ScalarType::BFloat16,
                     "GradScaler: unsupported gradient dtype ", c10::toString(dt),
                     " (supported on CPU: Float, Double, Half, BFloat16)");
        return;
    }
#ifdef PT_USE_CUDA
    if (grad.is_cuda()) {
        PT_CHECK_MSG(dt == c10::ScalarType::Float,
                     "GradScaler: unscaling ", c10::toString(dt),
                     " gradients on CUDA is not supported (Float32 only)");
        return;
    }
#endif
    PT_CHECK_MSG(false, "GradScaler: gradients on device ", grad.device().str(),
                 " are not supported");
}

// Unscale one CPU gradient out-of-place. Out-of-place on purpose: the engine may
// store the incoming gradient tensor itself as .grad (zero-copy AccumulateGrad),
// so the same TensorImpl can alias a user tensor or another parameter's grad —
// an in-place multiply would unscale those as well.
inline bool unscale_grad_cpu(const at::Tensor& grad, double inv_scale, at::Tensor& out) {
    const at::Tensor src = grad.is_contiguous() ? grad : grad.contiguous();
    out = at::empty(src.sizes(),
                    at::TensorOptions().dtype(src.dtype()).device(src.device()));
    const int64_t n = src.numel();
    switch (src.dtype()) {
        case c10::ScalarType::Float:
            return unscale_cpu_kernel<float, float>(
                src.data_ptr<float>(), out.mutable_data_ptr<float>(), n,
                static_cast<float>(inv_scale));
        case c10::ScalarType::Double:
            return unscale_cpu_kernel<double, double>(
                src.data_ptr<double>(), out.mutable_data_ptr<double>(), n, inv_scale);
        case c10::ScalarType::Half:
            return unscale_cpu_kernel<c10::Half, float>(
                src.data_ptr<c10::Half>(), out.mutable_data_ptr<c10::Half>(), n,
                static_cast<float>(inv_scale));
        case c10::ScalarType::BFloat16:
            return unscale_cpu_kernel<c10::BFloat16, float>(
                src.data_ptr<c10::BFloat16>(), out.mutable_data_ptr<c10::BFloat16>(), n,
                static_cast<float>(inv_scale));
        default:
            PT_CHECK_MSG(false, "GradScaler: unsupported gradient dtype ",
                         c10::toString(src.dtype()),
                         " (supported on CPU: Float, Double, Half, BFloat16)");
    }
    return false;  // unreachable
}

#ifdef PT_USE_CUDA
// Device-side inf/nan check for a contiguous Float32 CUDA tensor. Every CUDA
// status is checked: a failed allocation/launch/copy must never be reported as
// "all finite" (that would silently apply an overflowed step).
inline bool cuda_has_nonfinite_fp32(const at::Tensor& t) {
    const int64_t n = t.numel();
    if (n == 0) return false;
    int* d_found = nullptr;
    cudaError_t err = cudaMalloc(&d_found, sizeof(int));
    PT_CHECK_MSG(err == cudaSuccess && d_found != nullptr,
                 "GradScaler: cudaMalloc for the inf/nan flag failed: ",
                 cudaGetErrorString(err));
    struct FlagFree {
        int* p;
        ~FlagFree() { if (p) cudaFree(p); }
    } flag_guard{d_found};
    err = cudaMemset(d_found, 0, sizeof(int));
    PT_CHECK_MSG(err == cudaSuccess, "GradScaler: cudaMemset failed: ",
                 cudaGetErrorString(err));
    at::cuda::launch_check_inf_nan_fp32(t.data_ptr<float>(), n, d_found, nullptr);
    err = cudaGetLastError();
    PT_CHECK_MSG(err == cudaSuccess, "GradScaler: inf/nan check kernel launch failed: ",
                 cudaGetErrorString(err));
    int h_found = 0;
    err = cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost);
    PT_CHECK_MSG(err == cudaSuccess, "GradScaler: reading the inf/nan flag failed: ",
                 cudaGetErrorString(err));
    return h_found != 0;
}
#endif

} // namespace detail

// ============================================================================
// GradScaler Class
// ============================================================================

class GradScaler {
public:
    explicit GradScaler(const GradScalerOptions& options = GradScalerOptions())
        : scale_(options.init_scale),
          growth_factor_(options.growth_factor),
          backoff_factor_(options.backoff_factor),
          growth_interval_(options.growth_interval),
          enabled_(options.enabled),
          growth_tracker_(0) {
        if (enabled_) {
            check_scale(scale_, "init_scale");
            check_growth_factor(growth_factor_);
            check_backoff_factor(backoff_factor_);
            check_growth_interval(growth_interval_);
        }
    }

    // Get current scale factor
    double get_scale() const {
        return scale_;
    }

    // Check if scaler is enabled
    bool is_enabled() const {
        return enabled_;
    }

    double get_growth_factor() const { return growth_factor_; }
    double get_backoff_factor() const { return backoff_factor_; }
    int get_growth_interval() const { return growth_interval_; }
    int get_growth_tracker() const { return growth_tracker_; }

    // Scale a loss tensor for backward pass
    // Returns: scaled_loss = loss * scale_factor (autograd graph preserved).
    at::Tensor scale(const at::Tensor& loss) {
        if (!enabled_) {
            return loss;
        }
        PT_CHECK_MSG(loss.defined(), "GradScaler::scale: loss is undefined");
        const auto dt = loss.dtype();
        PT_CHECK_MSG(dt == c10::ScalarType::Float || dt == c10::ScalarType::Double,
                     "GradScaler::scale: loss dtype ", c10::toString(dt),
                     " is not supported; compute the loss in Float32 (or Float64)");

        // Build the 0-dim scale on the host, then move it: at::full() fills
        // through a host pointer and must not be asked for device memory.
        at::Tensor scale_tensor = at::full({}, scale_, at::TensorOptions().dtype(dt));
        if (!loss.is_cpu()) {
            scale_tensor = scale_tensor.to(loss.device());
        }
        return loss * scale_tensor;  // Tensor::mul records MulBackward
    }

    // Unscale gradients of all parameters in optimizer
    // Must be called before gradient clipping
    void unscale(optim::Optimizer& optimizer) {
        if (!enabled_) {
            return;
        }

        {
            auto it = per_optimizer_.find(&optimizer);
            if (it != per_optimizer_.end() && it->second.stage != Stage::Ready) {
                return;  // already unscaled (or stepped) since the last update()
            }
        }

        // Pass 1: validate every gradient, so an unsupported dtype/device throws
        // before a single gradient has been modified (no partial unscale).
        for (auto& group : optimizer.param_groups()) {
            for (auto* param_ptr : group.params) {
                if (param_ptr == nullptr) continue;
                at::Tensor grad = param_ptr->grad();
                if (grad.defined()) detail::check_grad_supported(grad);
            }
        }

        const double inv_scale = 1.0 / scale_;
        bool found_inf = false;

        // Unscaling is bookkeeping on leaf gradients, never part of a graph.
        torch::autograd::NoGradGuard no_grad;

        // A parameter listed twice (or two Parameter handles of one tied tensor)
        // shares a single .grad: unscale it once.
        std::unordered_set<const void*> seen;

        // Pass 2: unscale + write back.
        for (auto& group : optimizer.param_groups()) {
            for (auto* param_ptr : group.params) {
                if (param_ptr == nullptr || !param_ptr->defined()) continue;
                if (!seen.insert(param_ptr->data().getIntrusivePtr().get()).second) continue;
                at::Tensor grad = param_ptr->grad();
                if (!grad.defined()) {
                    continue;
                }

                at::Tensor unscaled;
                if (grad.is_cpu()) {
                    found_inf = detail::unscale_grad_cpu(grad, inv_scale, unscaled) || found_inf;
                }
#ifdef PT_USE_CUDA
                else {  // CUDA Float32 (validated in pass 1)
                    c10::cuda::CUDAGuard device_guard(grad.device().index());
                    at::Tensor src = grad.is_contiguous() ? grad : grad.contiguous();
                    found_inf = detail::cuda_has_nonfinite_fp32(src) || found_inf;
                    unscaled = src.mul(at::Scalar(static_cast<double>(static_cast<float>(inv_scale))));
                }
#endif

                // Write the unscaled gradient back into the Parameter.
                param_ptr->set_grad(unscaled);
            }
        }

        OptimizerState& st = per_optimizer_[&optimizer];
        st.found_inf = found_inf;
        st.stage = Stage::Unscaled;
    }

    // Step optimizer if its gradients are valid (no inf/nan)
    // Returns true if step was taken
    bool step(optim::Optimizer& optimizer) {
        if (!enabled_) {
            optimizer.step();
            return true;
        }

        {
            auto it = per_optimizer_.find(&optimizer);
            PT_CHECK_MSG(it == per_optimizer_.end() || it->second.stage != Stage::Stepped,
                         "GradScaler::step() has already been called for this optimizer "
                         "since the last update()");
        }

        // Ensure gradients are unscaled
        unscale(optimizer);

        OptimizerState& st = per_optimizer_[&optimizer];
        st.stage = Stage::Stepped;
        if (st.found_inf) {
            // Skip this step: this optimizer's gradients contain inf/nan
            return false;
        }

        optimizer.step();
        return true;
    }

    // Update scale factor based on gradient validity of every optimizer seen
    // since the previous update().
    void update() {
        if (!enabled_) {
            return;
        }

        const bool any_inf = found_inf();
        per_optimizer_.clear();

        if (any_inf) {
            // Found inf/nan: decrease scale
            scale_ *= backoff_factor_;
            growth_tracker_ = 0;
        } else {
            // No inf/nan: potentially increase scale
            growth_tracker_++;
            if (growth_tracker_ >= growth_interval_) {
                scale_ *= growth_factor_;
                growth_tracker_ = 0;

                // Cap scale to prevent overflow
                if (scale_ > max_scale_) {
                    scale_ = max_scale_;
                }
            }
        }
    }

    // Set the scale explicitly (torch.amp.GradScaler.update(new_scale)).
    // Resets the per-optimizer bookkeeping; the growth tracker is kept.
    void update(double new_scale) {
        if (!enabled_) {
            return;
        }
        check_scale(new_scale, "new_scale");
        per_optimizer_.clear();
        scale_ = new_scale;
    }

    // ========================================================================
    // State Dict for Checkpointing
    // ========================================================================

    struct State {
        double scale;
        int growth_tracker;

        State() : scale(65536.0), growth_tracker(0) {}
        State(double s, int g) : scale(s), growth_tracker(g) {}
    };

    State state_dict() const {
        return State(scale_, growth_tracker_);
    }

    void load_state_dict(const State& state) {
        check_scale(state.scale, "state.scale");
        PT_CHECK_MSG(state.growth_tracker >= 0,
                     "GradScaler::load_state_dict: growth_tracker must be >= 0, got ",
                     state.growth_tracker);
        scale_ = state.scale;
        growth_tracker_ = state.growth_tracker;
    }

    // ========================================================================
    // Advanced Configuration
    // ========================================================================

    void set_growth_factor(double factor) {
        check_growth_factor(factor);
        growth_factor_ = factor;
    }

    void set_backoff_factor(double factor) {
        check_backoff_factor(factor);
        backoff_factor_ = factor;
    }

    void set_growth_interval(int interval) {
        check_growth_interval(interval);
        growth_interval_ = interval;
    }

    // inf/nan found by any optimizer unscaled since the last update()?
    bool found_inf() const {
        for (const auto& kv : per_optimizer_) {
            if (kv.second.found_inf) return true;
        }
        return false;
    }

    // inf/nan found in this optimizer's gradients since the last update()?
    bool found_inf(const optim::Optimizer& optimizer) const {
        auto it = per_optimizer_.find(&optimizer);
        return it != per_optimizer_.end() && it->second.found_inf;
    }

private:
    enum class Stage { Ready, Unscaled, Stepped };
    struct OptimizerState {
        Stage stage = Stage::Ready;
        bool found_inf = false;
    };

    // Bit-exact finiteness (see detail::is_nonfinite_bits) so validation also
    // holds under -ffinite-math-only.
    static void check_scale(double s, const char* what) {
        PT_CHECK_MSG(!detail::is_nonfinite_bits(s) && s > 0.0,
                     "GradScaler: ", what, " must be a finite positive number, got ", s);
    }
    static void check_growth_factor(double f) {
        PT_CHECK_MSG(!detail::is_nonfinite_bits(f) && f > 1.0,
                     "GradScaler: growth_factor must be > 1.0, got ", f);
    }
    static void check_backoff_factor(double f) {
        PT_CHECK_MSG(!detail::is_nonfinite_bits(f) && f > 0.0 && f < 1.0,
                     "GradScaler: backoff_factor must be in (0, 1), got ", f);
    }
    static void check_growth_interval(int i) {
        PT_CHECK_MSG(i >= 1, "GradScaler: growth_interval must be >= 1, got ", i);
    }

    double scale_;
    double growth_factor_;
    double backoff_factor_;
    int growth_interval_;
    bool enabled_;
    int growth_tracker_;

    // Per-optimizer state for the current iteration (cleared by update()).
    std::unordered_map<const optim::Optimizer*, OptimizerState> per_optimizer_;

    // Maximum scale to prevent overflow
    static constexpr double max_scale_ = 65536.0 * 65536.0;  // 2^32
};

} // namespace amp
} // namespace torch
