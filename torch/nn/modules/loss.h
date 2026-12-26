#pragma once

#include "../module.h"
#include "torch/nn/modules/autograd_helpers.h"
#include "torch/csrc/autograd/autograd.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include <cmath>
#include <algorithm>
#include <limits>

#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#endif

namespace torch {
namespace nn {

// ============================================================================
// Reduction Mode for Loss Functions
// ============================================================================

enum class Reduction {
    None,   // No reduction, return loss per element
    Mean,   // Mean of all losses
    Sum     // Sum of all losses
};

// ============================================================================
// Loss machinery (audit A04).
// Before: every loss except CrossEntropyLoss computed its value with raw loops
// and returned a tensor WITHOUT grad_fn — loss.backward() silently did nothing
// (L1, MSE, SmoothL1, Huber, BCE, BCEWithLogits, NLL, KLDiv, CosineEmbedding,
// MarginRanking, TripletMargin, MultiMargin, PoissonNLL, GaussianNLL, CTC, Focal,
// Dice), CrossEntropyLoss had wrong gradients for reduction=Sum, class weights,
// label smoothing, soft labels, spatial inputs and no graph for reduction=None;
// Long targets were read as float bits.
// Now each loss computes, in one CPU pass over host copies of its inputs, the
// value and dLoss/dInput; the gradient is attached with PrecomputedGradsBackward
// (scaled by the upstream gradient, elementwise for reduction=None). CUDA
// inputs are bounced to the host through graph-preserving copies.
// ============================================================================
namespace detail {

inline Tensor host_const(const Tensor& t) {
    if (!t.defined()) return t;
    Tensor c = copy_to_device(t, c10::Device(c10::DeviceType::CPU));
    return c.is_contiguous() ? c : c.contiguous();
}

inline const float* fdata(const Tensor& t, const char* what) {
    PT_CHECK_MSG(t.defined() && t.dtype() == c10::ScalarType::Float, what, " must be a float32 tensor");
    return t.data_ptr<float>();
}

// Runs `body` on host copies (graph kept) of the differentiable inputs and moves
// the result back to the device of the first input.
template <typename Body>
inline Tensor run_loss(const std::vector<Tensor>& diff, Body&& body) {
    PT_CHECK_MSG(!diff.empty() && diff[0].defined(), "loss: undefined input");
    const c10::Device dev = diff[0].device();
    std::vector<Tensor> h;
    h.reserve(diff.size());
    for (const auto& t : diff) {
        Tensor x = to_device_autograd(t, c10::Device(c10::DeviceType::CPU));
        if (x.defined() && !x.is_contiguous()) x = torch::autograd::reshape_autograd(x, x.sizes().vec());
        h.push_back(x);
    }
    Tensor out = body(h);
    return to_device_autograd(out, dev);
}

struct LossGrad {
    Tensor input;             // host tensor the gradient belongs to
    std::vector<float> d;     // dLoss_elem/dInput (input.numel() entries), before reduction scaling
    std::vector<int64_t> map; // reduction=None: upstream element of each input element (optional)
};

// Build the loss output for `red`. `l` holds the unreduced losses (shape
// out_shape_none); `mean_div` is the Mean denominator (<= 0 -> the mean is 0,
// framework convention for e.g. all-ignored targets).
inline Tensor finish_loss(Reduction red, const std::vector<int64_t>& out_shape_none,
                          const std::vector<double>& l, double mean_div,
                          std::vector<LossGrad> grads) {
    Tensor out;
    double scale = 1.0;
    if (red == Reduction::None) {
        out = at::empty(out_shape_none);
        float* o = out.mutable_data_ptr<float>();
        for (size_t i = 0; i < l.size(); ++i) o[i] = static_cast<float>(l[i]);
    } else {
        double s = 0.0;
        for (double v : l) s += v;
        if (red == Reduction::Mean) {
            if (mean_div > 0.0) { s /= mean_div; scale = 1.0 / mean_div; }
            else { s = 0.0; scale = 0.0; }
        }
        out = at::empty({});
        out.mutable_data_ptr<float>()[0] = static_cast<float>(s);
    }
    std::vector<std::pair<Tensor, Tensor>> pairs;
    std::vector<std::vector<int64_t>> maps;
    bool any = false;
    for (auto& g : grads) any = any || torch::autograd::compute_requires_grad(g.input);
    if (!any) return out;
    for (auto& g : grads) {
        Tensor gt;
        if (torch::autograd::compute_requires_grad(g.input)) {
            gt = at::empty(g.input.sizes().vec());
            float* gp = gt.mutable_data_ptr<float>();
            const float sc = static_cast<float>(scale);
            for (size_t i = 0; i < g.d.size(); ++i) gp[i] = g.d[i] * sc;
        }
        pairs.push_back({g.input, gt});
        maps.push_back(red == Reduction::None ? std::move(g.map) : std::vector<int64_t>{});
    }
    return attach_precomputed_grads(out, pairs, std::move(maps));
}

inline void check_same_numel(const Tensor& a, const Tensor& b, const char* what) {
    PT_CHECK_MSG(a.sizes() == b.sizes(), what, ": input and target must have the same shape");
}

// Shared by L1 / MSE / SmoothL1 / Huber: per-element loss(z) and dloss/dz, z = x - y.
template <typename F>
inline Tensor pointwise_xy_loss(const Tensor& input, const Tensor& target, Reduction red,
                                const char* name, F&& f) {
    check_same_numel(input, target, name);
    Tensor tgt = host_const(target);
    return run_loss({input}, [&](std::vector<Tensor>& h) {
        const Tensor& x = h[0];
        const float* xd = fdata(x, name);
        const float* yd = fdata(tgt, name);
        const int64_t n = x.numel();
        std::vector<double> l(static_cast<size_t>(n));
        LossGrad g{x, std::vector<float>(static_cast<size_t>(n)), {}};
        for (int64_t i = 0; i < n; ++i) {
            double li; float di;
            f(static_cast<double>(xd[i]) - static_cast<double>(yd[i]), li, di);
            l[static_cast<size_t>(i)] = li;
            g.d[static_cast<size_t>(i)] = di;
        }
        return finish_loss(red, x.sizes().vec(), l, static_cast<double>(n), {std::move(g)});
    });
}

inline float sgn(double z) { return z > 0 ? 1.0f : (z < 0 ? -1.0f : 0.0f); }

inline double log1pexp_neg_abs(double x) { return std::log1p(std::exp(-std::fabs(x))); }
inline double sigmoid_d(double x) {
    return x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
}

} // namespace detail

// ============================================================================
// L1Loss - Mean Absolute Error          L = |x - y|
// ============================================================================

class L1Loss : public Module {
private:
    Reduction reduction_;

public:
    explicit L1Loss(Reduction reduction = Reduction::Mean)
        : reduction_(reduction) {}

    Tensor forward(const Tensor& input, const Tensor& target) {
        return detail::pointwise_xy_loss(input, target, reduction_, "L1Loss",
            [](double z, double& l, float& d) { l = std::fabs(z); d = detail::sgn(z); });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("L1Loss requires both input and target tensors");
    }

    std::string name() const override { return "L1Loss"; }
    Reduction reduction() const { return reduction_; }
};

// ============================================================================
// MSELoss - Mean Squared Error           L = (x - y)^2
// ============================================================================

class MSELoss : public Module {
private:
    Reduction reduction_;

public:
    explicit MSELoss(Reduction reduction = Reduction::Mean)
        : reduction_(reduction) {}

    Tensor forward(const Tensor& input, const Tensor& target) {
        return detail::pointwise_xy_loss(input, target, reduction_, "MSELoss",
            [](double z, double& l, float& d) { l = z * z; d = static_cast<float>(2.0 * z); });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("MSELoss requires both input and target tensors");
    }

    std::string name() const override { return "MSELoss"; }
    Reduction reduction() const { return reduction_; }
};

// ============================================================================
// SmoothL1Loss
// L = 0.5 * (x - y)^2 / beta  if |x - y| < beta ;  |x - y| - 0.5 * beta otherwise
// ============================================================================

class SmoothL1Loss : public Module {
private:
    Reduction reduction_;
    double beta_;

public:
    explicit SmoothL1Loss(Reduction reduction = Reduction::Mean, double beta = 1.0)
        : reduction_(reduction), beta_(beta) {
        if (beta_ <= 0) {
            throw std::invalid_argument("beta must be positive");
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        const double beta = beta_;
        return detail::pointwise_xy_loss(input, target, reduction_, "SmoothL1Loss",
            [beta](double z, double& l, float& d) {
                const double a = std::fabs(z);
                if (a < beta) { l = 0.5 * z * z / beta; d = static_cast<float>(z / beta); }
                else { l = a - 0.5 * beta; d = detail::sgn(z); }
            });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("SmoothL1Loss requires both input and target tensors");
    }

    std::string name() const override { return "SmoothL1Loss"; }
    Reduction reduction() const { return reduction_; }
    double beta() const { return beta_; }
};

// ============================================================================
// HuberLoss
// L = 0.5 * (x - y)^2  if |x - y| <= delta ;  delta * (|x - y| - 0.5 * delta) otherwise
// ============================================================================

class HuberLoss : public Module {
private:
    Reduction reduction_;
    double delta_;

public:
    explicit HuberLoss(Reduction reduction = Reduction::Mean, double delta = 1.0)
        : reduction_(reduction), delta_(delta) {
        if (delta_ <= 0) {
            throw std::invalid_argument("delta must be positive");
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        const double delta = delta_;
        return detail::pointwise_xy_loss(input, target, reduction_, "HuberLoss",
            [delta](double z, double& l, float& d) {
                const double a = std::fabs(z);
                if (a <= delta) { l = 0.5 * z * z; d = static_cast<float>(z); }
                else { l = delta * (a - 0.5 * delta); d = static_cast<float>(delta) * detail::sgn(z); }
            });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("HuberLoss requires both input and target tensors");
    }

    std::string name() const override { return "HuberLoss"; }
    Reduction reduction() const { return reduction_; }
    double delta() const { return delta_; }
};

// ============================================================================
// BCELoss - Binary Cross Entropy          L = -w (y log x + (1 - y) log(1 - x))
// PyTorch semantics: log clamped at -100; mean = sum / numel (the weight does
// NOT normalise the mean — before audit A04 the mean was divided by sum(w)).
// Input must lie in [0, 1].
// ============================================================================

class BCELoss : public Module {
private:
    Reduction reduction_;
    bool has_weight_;
    Tensor weight_;

public:
    explicit BCELoss(Reduction reduction = Reduction::Mean, const Tensor* weight = nullptr)
        : reduction_(reduction), has_weight_(weight != nullptr) {
        if (weight) {
            weight_ = *weight;
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        detail::check_same_numel(input, target, "BCELoss");
        Tensor tgt = detail::host_const(target);
        Tensor w = has_weight_ ? detail::host_const(weight_) : Tensor();
        if (w.defined()) {
            PT_CHECK_MSG(w.numel() > 0 && input.numel() % w.numel() == 0,
                         "BCELoss: weight must broadcast over the trailing dims of the input");
        }
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const Tensor& x = h[0];
            const float* xd = detail::fdata(x, "BCELoss input");
            const float* yd = detail::fdata(tgt, "BCELoss target");
            const float* wd = w.defined() ? detail::fdata(w, "BCELoss weight") : nullptr;
            const int64_t n = x.numel();
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad g{x, std::vector<float>(static_cast<size_t>(n)), {}};
            for (int64_t i = 0; i < n; ++i) {
                const double xi = xd[i], yi = yd[i];
                PT_CHECK_MSG(xi >= 0.0 && xi <= 1.0, "BCELoss: all elements of input should be between 0 and 1");
                const double wi = wd ? wd[i % w.numel()] : 1.0;
                const double lx = std::max(std::log(xi), -100.0);
                const double l1x = std::max(std::log1p(-xi), -100.0);
                l[static_cast<size_t>(i)] = -wi * (yi * lx + (1.0 - yi) * l1x);
                g.d[static_cast<size_t>(i)] = static_cast<float>(wi * (xi - yi) / std::max(xi * (1.0 - xi), 1e-12));
            }
            return detail::finish_loss(red, x.sizes().vec(), l, static_cast<double>(n), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("BCELoss requires both input and target tensors");
    }

    std::string name() const override { return "BCELoss"; }
    Reduction reduction() const { return reduction_; }
};

// ============================================================================
// BCEWithLogitsLoss
// L = w * [ (1 - y) x + (1 + (p - 1) y) * (log(1 + exp(-|x|)) + max(-x, 0)) ]
// dL/dx = w * [ (1 - y) - (1 + (p - 1) y) * sigmoid(-x) ]
// pos_weight p broadcasts over the last dim, weight w over the trailing dims.
// Before audit A04: pos_weight was indexed by i % numel(input) (out of bounds
// for a per-class pos_weight), the pos_weight formula dropped the max(-x, 0)
// term (wrong for x < 0), the mean was divided by sum(w) and there was no graph.
// ============================================================================

class BCEWithLogitsLoss : public Module {
private:
    Reduction reduction_;
    bool has_weight_;
    Tensor weight_;
    bool has_pos_weight_;
    Tensor pos_weight_;

public:
    explicit BCEWithLogitsLoss(
        Reduction reduction = Reduction::Mean,
        const Tensor* weight = nullptr,
        const Tensor* pos_weight = nullptr
    ) : reduction_(reduction),
        has_weight_(weight != nullptr),
        has_pos_weight_(pos_weight != nullptr) {
        if (weight) {
            weight_ = *weight;
        }
        if (pos_weight) {
            pos_weight_ = *pos_weight;
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        detail::check_same_numel(input, target, "BCEWithLogitsLoss");
        Tensor tgt = detail::host_const(target);
        Tensor w = has_weight_ ? detail::host_const(weight_) : Tensor();
        Tensor pw = has_pos_weight_ ? detail::host_const(pos_weight_) : Tensor();
        if (w.defined()) {
            PT_CHECK_MSG(w.numel() > 0 && input.numel() % w.numel() == 0,
                         "BCEWithLogitsLoss: weight must broadcast over the trailing dims of the input");
        }
        if (pw.defined()) {
            PT_CHECK_MSG(pw.numel() == 1 || (input.dim() > 0 && pw.numel() == input.size(-1)),
                         "BCEWithLogitsLoss: pos_weight must have one element per class (last dim)");
        }
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const Tensor& x = h[0];
            const float* xd = detail::fdata(x, "BCEWithLogitsLoss input");
            const float* yd = detail::fdata(tgt, "BCEWithLogitsLoss target");
            const float* wd = w.defined() ? detail::fdata(w, "BCEWithLogitsLoss weight") : nullptr;
            const float* pd = pw.defined() ? detail::fdata(pw, "BCEWithLogitsLoss pos_weight") : nullptr;
            const int64_t n = x.numel();
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad g{x, std::vector<float>(static_cast<size_t>(n)), {}};
            for (int64_t i = 0; i < n; ++i) {
                const double xi = xd[i], yi = yd[i];
                const double wi = wd ? wd[i % w.numel()] : 1.0;
                const double pi = pd ? pd[i % pw.numel()] : 1.0;
                const double lw = 1.0 + (pi - 1.0) * yi;
                const double soft = detail::log1pexp_neg_abs(xi) + std::max(-xi, 0.0);   // -log(sigmoid(x))
                l[static_cast<size_t>(i)] = wi * ((1.0 - yi) * xi + lw * soft);
                g.d[static_cast<size_t>(i)] = static_cast<float>(wi * ((1.0 - yi) - lw * detail::sigmoid_d(-xi)));
            }
            return detail::finish_loss(red, x.sizes().vec(), l, static_cast<double>(n), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("BCEWithLogitsLoss requires both input and target tensors");
    }

    std::string name() const override { return "BCEWithLogitsLoss"; }
    Reduction reduction() const { return reduction_; }
};

// ============================================================================
// NLLLoss / CrossEntropyLoss shared kernel
// input [N, C, *]; hard targets [N, *] (Long / Int / legacy Float) or soft
// targets with the input's shape (CE only).  PyTorch semantics incl. class
// weights, ignore_index and label smoothing (weights inside the smoothing term,
// mean normalised by sum of target weights / number of valid targets).
// ============================================================================
namespace detail {

inline Tensor class_loss(const Tensor& input, const Tensor& target, const Tensor& weight_in,
                         int64_t ignore_index, double label_smoothing, Reduction red,
                         bool log_softmax_input, const char* name) {
    PT_CHECK_MSG(input.dim() >= 2, name, " expects input [N, C, *]");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t S = N * C > 0 ? input.numel() / (N * C) : 0;
    const bool soft = log_softmax_input && target.dim() == input.dim() &&
                      target.sizes() == input.sizes() && c10::isFloatingType(target.dtype());
    Tensor tgt = soft ? host_const(target) : index_tensor_cpu(target);
    if (!soft) {
        PT_CHECK_MSG(tgt.numel() == N * S, name, ": target must have shape [N, *] matching the input");
    }
    Tensor w = host_const(weight_in);
    if (w.defined()) PT_CHECK_MSG(w.numel() == C, name, ": weight must have C elements");
    const float* wd = w.defined() ? fdata(w, "loss weight") : nullptr;
    double wsum_all = 0.0;
    for (int64_t c = 0; c < C; ++c) wsum_all += wd ? wd[c] : 1.0;

    return run_loss({input}, [&](std::vector<Tensor>& h) {
        const Tensor& x = h[0];
        const float* xd = fdata(x, name);
        const int64_t M = N * S;   // number of (sample, position) rows
        std::vector<double> l(static_cast<size_t>(M), 0.0);
        LossGrad g{x, std::vector<float>(static_cast<size_t>(x.numel()), 0.0f), {}};
        if (red == Reduction::None) g.map.assign(static_cast<size_t>(x.numel()), -1);
        double denom = 0.0;
        std::vector<double> logp(static_cast<size_t>(C)), p(static_cast<size_t>(C));
        const double eps = label_smoothing;

        for (int64_t row = 0; row < M; ++row) {
            const int64_t b = row / S, s = row % S;
            auto at = [&](int64_t c) { return b * C * S + c * S + s; };
            if (log_softmax_input) {
                double mx = -std::numeric_limits<double>::infinity();
                for (int64_t c = 0; c < C; ++c) mx = std::max(mx, static_cast<double>(xd[at(c)]));
                double se = 0.0;
                for (int64_t c = 0; c < C; ++c) se += std::exp(xd[at(c)] - mx);
                const double lse = mx + std::log(se);
                for (int64_t c = 0; c < C; ++c) {
                    logp[c] = xd[at(c)] - lse;
                    p[c] = std::exp(logp[c]);
                }
            } else {
                for (int64_t c = 0; c < C; ++c) logp[c] = xd[at(c)];
            }

            if (soft) {
                const float* td = tgt.data_ptr<float>();
                double loss = 0.0, sum_wq = 0.0;
                for (int64_t c = 0; c < C; ++c) {
                    double q = td[at(c)];
                    if (eps > 0.0) q = q * (1.0 - eps) + eps / static_cast<double>(C);
                    const double wq = (wd ? wd[c] : 1.0) * q;
                    loss -= wq * logp[c];
                    sum_wq += wq;
                }
                l[static_cast<size_t>(row)] = loss;
                for (int64_t c = 0; c < C; ++c) {
                    double q = td[at(c)];
                    if (eps > 0.0) q = q * (1.0 - eps) + eps / static_cast<double>(C);
                    g.d[static_cast<size_t>(at(c))] = static_cast<float>(p[c] * sum_wq - (wd ? wd[c] : 1.0) * q);
                    if (!g.map.empty()) g.map[static_cast<size_t>(at(c))] = row;
                }
                denom += 1.0;   // soft labels: mean over N * spatial (PyTorch)
                continue;
            }

            const int64_t t = index_at(tgt, row);
            if (t == ignore_index) continue;
            PT_CHECK_MSG(t >= 0 && t < C, name, ": target ", t, " out of range [0, ", C, ")");
            const double wt = wd ? wd[t] : 1.0;
            denom += wt;
            if (!log_softmax_input) {                 // NLLLoss
                l[static_cast<size_t>(row)] = -wt * logp[t];
                g.d[static_cast<size_t>(at(t))] = static_cast<float>(-wt);
                if (!g.map.empty()) g.map[static_cast<size_t>(at(t))] = row;
                continue;
            }
            double smooth = 0.0;
            if (eps > 0.0) {
                for (int64_t c = 0; c < C; ++c) smooth -= (wd ? wd[c] : 1.0) * logp[c];
            }
            l[static_cast<size_t>(row)] = (1.0 - eps) * (-wt * logp[t]) + (eps / C) * smooth;
            for (int64_t c = 0; c < C; ++c) {
                const double wc = wd ? wd[c] : 1.0;
                double d = (1.0 - eps) * wt * (p[c] - (c == t ? 1.0 : 0.0));
                if (eps > 0.0) d += (eps / C) * (p[c] * wsum_all - wc);
                g.d[static_cast<size_t>(at(c))] = static_cast<float>(d);
                if (!g.map.empty()) g.map[static_cast<size_t>(at(c))] = row;
            }
        }
        std::vector<int64_t> none_shape;
        none_shape.push_back(N);
        for (int64_t d = 2; d < x.dim(); ++d) none_shape.push_back(x.size(d));
        return finish_loss(red, none_shape, l, denom, {std::move(g)});
    });
}

} // namespace detail

// ============================================================================
// NLLLoss - Negative Log Likelihood Loss
// Input: (N, C) or (N, C, d1, ...) log-probabilities; Target: (N) or (N, d1, ...)
// L = -weight[class] * input[class]
// ============================================================================

class NLLLoss : public Module {
private:
    Reduction reduction_;
    int64_t ignore_index_;
    bool has_weight_;
    Tensor weight_;

public:
    explicit NLLLoss(
        Reduction reduction = Reduction::Mean,
        int64_t ignore_index = -100,
        const Tensor* weight = nullptr
    ) : reduction_(reduction),
        ignore_index_(ignore_index),
        has_weight_(weight != nullptr) {
        if (weight) {
            weight_ = *weight;
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        return detail::class_loss(input, target, has_weight_ ? weight_ : Tensor(), ignore_index_,
                                  0.0, reduction_, /*log_softmax_input=*/false, "NLLLoss");
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("NLLLoss requires both input and target tensors");
    }

    std::string name() const override { return "NLLLoss"; }
    Reduction reduction() const { return reduction_; }
    int64_t ignore_index() const { return ignore_index_; }
};

// ============================================================================
// CrossEntropyLoss - Combines LogSoftmax and NLLLoss
// Input: (N, C, *) logits; Target: class indices (N, *) or probabilities (N, C, *)
// ============================================================================

class CrossEntropyLoss : public Module {
private:
    Reduction reduction_;
    int64_t ignore_index_;
    double label_smoothing_;
    bool has_weight_;
    Tensor weight_;

public:
    explicit CrossEntropyLoss(
        Reduction reduction = Reduction::Mean,
        int64_t ignore_index = -100,
        double label_smoothing = 0.0,
        const Tensor* weight = nullptr
    ) : reduction_(reduction),
        ignore_index_(ignore_index),
        label_smoothing_(label_smoothing),
        has_weight_(weight != nullptr) {
        if (label_smoothing < 0.0 || label_smoothing > 1.0) {
            throw std::invalid_argument("label_smoothing must be in [0, 1]");
        }
        if (weight) {
            weight_ = *weight;
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        if (input.dim() < 2) {
            throw std::runtime_error("CrossEntropyLoss expects at least 2D input");
        }
        // Plain configuration: float32 2D logits, hard labels [N], no weights /
        // smoothing, Mean reduction.
        const bool plain = input.dtype() == c10::ScalarType::Float && input.dim() == 2 &&
                           label_smoothing_ == 0.0 && !has_weight_ &&
                           reduction_ == Reduction::Mean && target.dim() == 1;

#ifdef PT_USE_CUDA
        // Native CUDA kernel only for the configuration it implements (hard labels,
        // no weights / smoothing, mean over ALL rows): any ignored or out-of-range
        // target, other reductions, weights or smoothing go to the exact host path.
        if (at::cuda_ops::usable(input) && plain) {
            Tensor tf;                                             // kernel reads float targets
            bool all_valid = target.numel() == input.size(0);
#ifdef PT_CUDA_INDEXING
            const bool ignores = ignore_index_ >= 0 && ignore_index_ < input.size(1);
            if (!ignores && target.is_cuda() && target.device() == input.device() &&
                c10::isIntegralType(target.dtype(), /*include_bool=*/false)) {
                all_valid = all_valid && at::cuda_ops::values_in_range(target, 0, input.size(1));
                if (all_valid) tf = target.to(c10::ScalarType::Float);
            } else
#endif
            {
                tf = detail::to_index_float(target);
                const Tensor th = detail::host_const(tf);
                for (int64_t i = 0; i < th.numel(); ++i) {
                    const int64_t t = static_cast<int64_t>(th.data_ptr<float>()[i]);
                    if (t == ignore_index_ || t < 0 || t >= input.size(1)) { all_valid = false; break; }
                }
            }
            if (all_valid) {
                Tensor target_cuda = tf.is_cuda() ? tf : at::to_cuda(tf, input.device().index() >= 0 ? input.device().index() : 0);
                const c10::cuda::CUDAGuard guard(input.device().index());
                const Tensor logits = input.contiguous();
                const int64_t rows = input.size(0);
                target_cuda = target_cuda.contiguous();
                Tensor softmax_cuda = at::empty_cuda_like(input.sizes(), logits), losses = at::empty_cuda_like({rows}, logits);
                Tensor valid = at::empty_cuda_like({rows}, logits);
                at::cuda::launch_cross_entropy_forward(logits.data_ptr<float>(), target_cuda.data_ptr<float>(),
                    softmax_cuda.mutable_data_ptr<float>(), losses.mutable_data_ptr<float>(), valid.mutable_data_ptr<float>(),
                    rows, input.size(1), nullptr);
                Tensor loss = losses.detach().mean();
                if (torch::autograd::compute_requires_grad(input)) {
                    auto grad_fn = torch::autograd::NodePool<torch::autograd::CrossEntropyBackward>::make_shared(
                        softmax_cuda, target_cuda, ignore_index_, input.size(1), input.size(0), /*output_cuda=*/true);
                    grad_fn->add_input_metadata(input);
                    torch::autograd::set_grad_fn(loss, grad_fn);
                    loss.set_requires_grad(true);
                }
                return loss;
            }
        }
#endif

        // ================================================================
        // FUSED FAST PATH (CPU): float32 2D logits, hard labels, no smoothing,
        // no weights, Mean — single pass, gradient precomputed.
        // ================================================================
        if (plain && input.is_cpu()) {
            Tensor input_c = input.contiguous();
            int64_t batch_size = input_c.size(0);
            int64_t num_classes = input_c.size(1);
            Tensor tidx = detail::index_tensor_cpu(target);
            PT_CHECK_MSG(tidx.numel() == batch_size, "CrossEntropyLoss: target must be [N]");
            std::vector<int64_t> targets_i64(batch_size);
            bool targets_valid = true;
            for (int64_t i = 0; i < batch_size; ++i) {
                targets_i64[i] = detail::index_at(tidx, i);
                if (targets_i64[i] == ignore_index_ || targets_i64[i] < 0 || targets_i64[i] >= num_classes) {
                    targets_valid = false;
                    break;
                }
            }

            if (targets_valid) {
                Tensor output = at::empty({});
                const bool need_grad = torch::autograd::compute_requires_grad(input);
                Tensor grad_buf = need_grad ? at::empty({batch_size, num_classes}) : Tensor();

                at::native::hot::cross_entropy_fused(
                    input_c.data_ptr<float>(), targets_i64.data(),
                    output.mutable_data_ptr<float>(), need_grad ? grad_buf.mutable_data_ptr<float>() : nullptr,
                    batch_size, num_classes);

                // Wire autograd: backward just returns the pre-computed gradient
                if (need_grad) {
                    auto grad_fn = torch::autograd::NodePool<torch::autograd::PrecomputedGradBackward>::make_shared(grad_buf);
                    grad_fn->add_input_metadata(input);
                    torch::autograd::set_grad_fn(output, grad_fn);
                    output.set_requires_grad(true);
                }

                return output;
            }
            // Fall through to the generic path (ignored / invalid targets)
        }

        return detail::class_loss(input, target, has_weight_ ? weight_ : Tensor(), ignore_index_,
                                  label_smoothing_, reduction_, /*log_softmax_input=*/true, "CrossEntropyLoss");
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("CrossEntropyLoss requires both input and target tensors");
    }

    std::string name() const override { return "CrossEntropyLoss"; }
    Reduction reduction() const { return reduction_; }
    int64_t ignore_index() const { return ignore_index_; }
    double label_smoothing() const { return label_smoothing_; }
};

// ============================================================================
// KLDivLoss   L = p * (log p - x)  (log_target: exp(t) * (t - x)); input = log q
// Mean divides by numel (PyTorch 'mean').
// ============================================================================

class KLDivLoss : public Module {
private:
    Reduction reduction_;
    bool log_target_;

public:
    explicit KLDivLoss(Reduction reduction = Reduction::Mean, bool log_target = false)
        : reduction_(reduction), log_target_(log_target) {}

    Tensor forward(const Tensor& input, const Tensor& target) {
        detail::check_same_numel(input, target, "KLDivLoss");
        Tensor tgt = detail::host_const(target);
        const bool log_t = log_target_;
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const Tensor& x = h[0];
            const float* xd = detail::fdata(x, "KLDivLoss input");
            const float* td = detail::fdata(tgt, "KLDivLoss target");
            const int64_t n = x.numel();
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad g{x, std::vector<float>(static_cast<size_t>(n)), {}};
            for (int64_t i = 0; i < n; ++i) {
                if (log_t) {
                    const double p = std::exp(static_cast<double>(td[i]));
                    l[static_cast<size_t>(i)] = p * (td[i] - xd[i]);
                    g.d[static_cast<size_t>(i)] = static_cast<float>(-p);
                } else {
                    const double p = td[i];
                    l[static_cast<size_t>(i)] = p > 0 ? p * (std::log(p) - xd[i]) : 0.0;
                    g.d[static_cast<size_t>(i)] = static_cast<float>(-p);
                }
            }
            return detail::finish_loss(red, x.sizes().vec(), l, static_cast<double>(n), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("KLDivLoss requires both input and target tensors");
    }

    std::string name() const override { return "KLDivLoss"; }
    Reduction reduction() const { return reduction_; }
    bool log_target() const { return log_target_; }
};

// ============================================================================
// CosineEmbeddingLoss   y = 1: 1 - cos(x1, x2);  y = -1: max(0, cos - margin)
// cos uses PyTorch's EPSILON = 1e-12 inside the squared magnitudes.
// ============================================================================

class CosineEmbeddingLoss : public Module {
private:
    Reduction reduction_;
    double margin_;

public:
    explicit CosineEmbeddingLoss(Reduction reduction = Reduction::Mean, double margin = 0.0)
        : reduction_(reduction), margin_(margin) {
        if (margin_ < -1.0 || margin_ > 1.0) {
            throw std::invalid_argument("margin should be in range [-1, 1]");
        }
    }

    Tensor forward(const Tensor& input1, const Tensor& input2, const Tensor& target) {
        if (input1.sizes() != input2.sizes()) {
            throw std::runtime_error("input1 and input2 must have the same shape");
        }
        PT_CHECK_MSG(input1.dim() >= 1, "CosineEmbeddingLoss: expected input (N, D)");
        const int64_t N = input1.dim() == 1 ? 1 : input1.size(0);
        const int64_t D = N > 0 ? input1.numel() / N : 0;
        PT_CHECK_MSG(target.numel() == N, "CosineEmbeddingLoss: target must have N elements");
        Tensor tgt = detail::host_const(target);
        const double margin = margin_;
        const Reduction red = reduction_;
        return detail::run_loss({input1, input2}, [&](std::vector<Tensor>& h) {
            const float* a = detail::fdata(h[0], "CosineEmbeddingLoss input1");
            const float* b = detail::fdata(h[1], "CosineEmbeddingLoss input2");
            const float* y = detail::fdata(tgt, "CosineEmbeddingLoss target");
            std::vector<double> l(static_cast<size_t>(N));
            detail::LossGrad g1{h[0], std::vector<float>(static_cast<size_t>(N * D)), {}};
            detail::LossGrad g2{h[1], std::vector<float>(static_cast<size_t>(N * D)), {}};
            for (int64_t i = 0; i < N; ++i) {
                const float* ai = a + i * D;
                const float* bi = b + i * D;
                double dot = 0.0, m1 = 1e-12, m2 = 1e-12;
                for (int64_t j = 0; j < D; ++j) { dot += ai[j] * bi[j]; m1 += ai[j] * ai[j]; m2 += bi[j] * bi[j]; }
                const double den = std::sqrt(m1 * m2);
                const double cs = dot / den;
                double coef = 0.0;   // dL/dcos
                if (y[i] > 0) { l[static_cast<size_t>(i)] = 1.0 - cs; coef = -1.0; }
                else {
                    const double v = cs - margin;
                    l[static_cast<size_t>(i)] = v > 0 ? v : 0.0;
                    coef = v > 0 ? 1.0 : 0.0;
                }
                for (int64_t j = 0; j < D; ++j) {
                    g1.d[static_cast<size_t>(i * D + j)] = static_cast<float>(coef * (bi[j] / den - cs * ai[j] / m1));
                    g2.d[static_cast<size_t>(i * D + j)] = static_cast<float>(coef * (ai[j] / den - cs * bi[j] / m2));
                }
            }
            return detail::finish_loss(red, {N}, l, static_cast<double>(N), {std::move(g1), std::move(g2)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("CosineEmbeddingLoss requires input1, input2, and target tensors");
    }

    std::string name() const override { return "CosineEmbeddingLoss"; }
    Reduction reduction() const { return reduction_; }
    double margin() const { return margin_; }
};

// ============================================================================
// MarginRankingLoss   L = max(0, -y * (x1 - x2) + margin)
// ============================================================================

class MarginRankingLoss : public Module {
private:
    Reduction reduction_;
    double margin_;

public:
    explicit MarginRankingLoss(Reduction reduction = Reduction::Mean, double margin = 0.0)
        : reduction_(reduction), margin_(margin) {}

    Tensor forward(const Tensor& input1, const Tensor& input2, const Tensor& target) {
        if (input1.sizes() != input2.sizes() || input1.sizes() != target.sizes()) {
            throw std::runtime_error("input1, input2, and target must have the same shape");
        }
        Tensor tgt = detail::host_const(target);
        const double margin = margin_;
        const Reduction red = reduction_;
        return detail::run_loss({input1, input2}, [&](std::vector<Tensor>& h) {
            const float* a = detail::fdata(h[0], "MarginRankingLoss input1");
            const float* b = detail::fdata(h[1], "MarginRankingLoss input2");
            const float* y = detail::fdata(tgt, "MarginRankingLoss target");
            const int64_t n = h[0].numel();
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad g1{h[0], std::vector<float>(static_cast<size_t>(n)), {}};
            detail::LossGrad g2{h[1], std::vector<float>(static_cast<size_t>(n)), {}};
            for (int64_t i = 0; i < n; ++i) {
                const double v = -static_cast<double>(y[i]) * (a[i] - b[i]) + margin;
                l[static_cast<size_t>(i)] = v > 0 ? v : 0.0;
                g1.d[static_cast<size_t>(i)] = v > 0 ? -y[i] : 0.0f;
                g2.d[static_cast<size_t>(i)] = v > 0 ? y[i] : 0.0f;
            }
            return detail::finish_loss(red, h[0].sizes().vec(), l, static_cast<double>(n), {std::move(g1), std::move(g2)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("MarginRankingLoss requires input1, input2, and target tensors");
    }

    std::string name() const override { return "MarginRankingLoss"; }
    Reduction reduction() const { return reduction_; }
    double margin() const { return margin_; }
};

// ============================================================================
// TripletMarginLoss   L = max(d(a, p) - d(a, n) + margin, 0),
// d(x, y) = (sum |x - y|^p + eps)^(1/p)  (framework definition)
// ============================================================================

class TripletMarginLoss : public Module {
private:
    Reduction reduction_;
    double margin_;
    double p_;
    double eps_;
    bool swap_;

public:
    explicit TripletMarginLoss(
        Reduction reduction = Reduction::Mean,
        double margin = 1.0,
        double p = 2.0,
        double eps = 1e-6,
        bool swap = false
    ) : reduction_(reduction), margin_(margin), p_(p), eps_(eps), swap_(swap) {}

    Tensor forward(const Tensor& anchor, const Tensor& positive, const Tensor& negative) {
        if (anchor.sizes() != positive.sizes() || anchor.sizes() != negative.sizes()) {
            throw std::runtime_error("anchor, positive, and negative must have the same shape");
        }
        PT_CHECK_MSG(anchor.dim() >= 1, "TripletMarginLoss: expected input (N, D)");
        PT_CHECK_MSG(p_ > 0.0, "TripletMarginLoss: p must be positive");
        const int64_t N = anchor.dim() == 1 ? 1 : anchor.size(0);
        const int64_t D = N > 0 ? anchor.numel() / N : 0;
        const double pp = p_, eps = eps_, margin = margin_;
        const bool swap = swap_;
        const Reduction red = reduction_;
        return detail::run_loss({anchor, positive, negative}, [&](std::vector<Tensor>& h) {
            const float* A = detail::fdata(h[0], "TripletMarginLoss anchor");
            const float* P = detail::fdata(h[1], "TripletMarginLoss positive");
            const float* Q = detail::fdata(h[2], "TripletMarginLoss negative");
            std::vector<double> l(static_cast<size_t>(N));
            detail::LossGrad ga{h[0], std::vector<float>(static_cast<size_t>(N * D), 0.0f), {}};
            detail::LossGrad gp{h[1], std::vector<float>(static_cast<size_t>(N * D), 0.0f), {}};
            detail::LossGrad gn{h[2], std::vector<float>(static_cast<size_t>(N * D), 0.0f), {}};
            auto dist = [&](const float* x, const float* y) {
                double s = 0.0;
                for (int64_t j = 0; j < D; ++j) s += std::pow(std::fabs(static_cast<double>(x[j]) - y[j]), pp);
                return std::pow(s + eps, 1.0 / pp);
            };
            // d dist(x, y) / dx_j  (dy = -dx)
            auto ddist = [&](const float* x, const float* y, double d, int64_t j) {
                const double u = static_cast<double>(x[j]) - y[j];
                if (u == 0.0) return 0.0;
                return (u > 0 ? 1.0 : -1.0) * std::pow(std::fabs(u), pp - 1.0) / std::pow(d, pp - 1.0);
            };
            for (int64_t i = 0; i < N; ++i) {
                const float* a = A + i * D; const float* p = P + i * D; const float* q = Q + i * D;
                const double dap = dist(a, p);
                double dan = dist(a, q);
                bool use_pn = false;
                if (swap) {
                    const double dpn = dist(p, q);
                    if (dpn < dan) { dan = dpn; use_pn = true; }
                }
                const double v = dap - dan + margin;
                l[static_cast<size_t>(i)] = v > 0 ? v : 0.0;
                if (v <= 0) continue;
                for (int64_t j = 0; j < D; ++j) {
                    const size_t k = static_cast<size_t>(i * D + j);
                    const double g_ap = ddist(a, p, dap, j);          // d dap / da_j = -d dap / dp_j
                    ga.d[k] += static_cast<float>(g_ap);
                    gp.d[k] -= static_cast<float>(g_ap);
                    if (use_pn) {
                        const double g_pn = ddist(p, q, dan, j);      // d dpn / dp_j
                        gp.d[k] -= static_cast<float>(g_pn);
                        gn.d[k] += static_cast<float>(g_pn);
                    } else {
                        const double g_an = ddist(a, q, dan, j);
                        ga.d[k] -= static_cast<float>(g_an);
                        gn.d[k] += static_cast<float>(g_an);
                    }
                }
            }
            return detail::finish_loss(red, {N}, l, static_cast<double>(N),
                                       {std::move(ga), std::move(gp), std::move(gn)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("TripletMarginLoss requires anchor, positive, and negative tensors");
    }

    std::string name() const override { return "TripletMarginLoss"; }
    Reduction reduction() const { return reduction_; }
    double margin() const { return margin_; }
    double p() const { return p_; }
};

// ============================================================================
// MultiMarginLoss   L = 1/C * sum_{j != y} w[y] * max(0, margin - x[y] + x[j])^p
// ============================================================================

class MultiMarginLoss : public Module {
private:
    Reduction reduction_;
    double margin_;
    int64_t p_;
    bool has_weight_;
    Tensor weight_;

public:
    explicit MultiMarginLoss(
        Reduction reduction = Reduction::Mean,
        double margin = 1.0,
        int64_t p = 1,
        const Tensor* weight = nullptr
    ) : reduction_(reduction), margin_(margin), p_(p), has_weight_(weight != nullptr) {
        if (p != 1 && p != 2) {
            throw std::invalid_argument("p must be 1 or 2");
        }
        if (weight) {
            weight_ = *weight;
        }
    }

    Tensor forward(const Tensor& input, const Tensor& target) {
        if (input.dim() != 2) {
            throw std::runtime_error("MultiMarginLoss expects 2D input");
        }
        const int64_t N = input.size(0), C = input.size(1);
        Tensor tgt = detail::index_tensor_cpu(target);
        PT_CHECK_MSG(tgt.numel() == N, "MultiMarginLoss: target must be [N]");
        Tensor w = has_weight_ ? detail::host_const(weight_) : Tensor();
        if (w.defined()) PT_CHECK_MSG(w.numel() == C, "MultiMarginLoss: weight must have C elements");
        const double margin = margin_;
        const int64_t p = p_;
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const float* x = detail::fdata(h[0], "MultiMarginLoss input");
            const float* wd = w.defined() ? detail::fdata(w, "MultiMarginLoss weight") : nullptr;
            std::vector<double> l(static_cast<size_t>(N));
            detail::LossGrad g{h[0], std::vector<float>(static_cast<size_t>(N * C), 0.0f), {}};
            for (int64_t i = 0; i < N; ++i) {
                const int64_t y = detail::index_at(tgt, i);
                PT_CHECK_MSG(y >= 0 && y < C, "MultiMarginLoss: target out of range");
                const double wy = wd ? wd[y] : 1.0;
                double loss = 0.0;
                for (int64_t j = 0; j < C; ++j) {
                    if (j == y) continue;
                    const double z = margin - x[i * C + y] + x[i * C + j];
                    if (z <= 0) continue;
                    loss += wy * (p == 1 ? z : z * z);
                    const double dz = wy * (p == 1 ? 1.0 : 2.0 * z) / static_cast<double>(C);
                    g.d[static_cast<size_t>(i * C + j)] += static_cast<float>(dz);
                    g.d[static_cast<size_t>(i * C + y)] -= static_cast<float>(dz);
                }
                l[static_cast<size_t>(i)] = loss / static_cast<double>(C);
            }
            return detail::finish_loss(red, {N}, l, static_cast<double>(N), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("MultiMarginLoss requires both input and target tensors");
    }

    std::string name() const override { return "MultiMarginLoss"; }
    Reduction reduction() const { return reduction_; }
    double margin() const { return margin_; }
    int64_t p() const { return p_; }
};

// ============================================================================
// PoissonNLLLoss   log_input: exp(x) - t*x ; else x - t*log(x + eps)
// full: + Stirling term for t > 1
// ============================================================================

class PoissonNLLLoss : public Module {
private:
    Reduction reduction_;
    bool log_input_;
    bool full_;
    double eps_;

public:
    explicit PoissonNLLLoss(
        Reduction reduction = Reduction::Mean,
        bool log_input = true,
        bool full = false,
        double eps = 1e-8
    ) : reduction_(reduction), log_input_(log_input), full_(full), eps_(eps) {}

    Tensor forward(const Tensor& input, const Tensor& target) {
        detail::check_same_numel(input, target, "PoissonNLLLoss");
        Tensor tgt = detail::host_const(target);
        const bool log_in = log_input_, full = full_;
        const double eps = eps_;
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const float* x = detail::fdata(h[0], "PoissonNLLLoss input");
            const float* t = detail::fdata(tgt, "PoissonNLLLoss target");
            const int64_t n = h[0].numel();
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad g{h[0], std::vector<float>(static_cast<size_t>(n)), {}};
            for (int64_t i = 0; i < n; ++i) {
                const double xi = x[i], ti = t[i];
                double li, di;
                if (log_in) { li = std::exp(xi) - ti * xi; di = std::exp(xi) - ti; }
                else { li = xi - ti * std::log(xi + eps); di = 1.0 - ti / (xi + eps); }
                if (full && ti > 1) li += ti * std::log(ti) - ti + 0.5 * std::log(2.0 * 3.14159265358979323846 * ti);
                l[static_cast<size_t>(i)] = li;
                g.d[static_cast<size_t>(i)] = static_cast<float>(di);
            }
            return detail::finish_loss(red, h[0].sizes().vec(), l, static_cast<double>(n), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("PoissonNLLLoss requires both input and target tensors");
    }

    std::string name() const override { return "PoissonNLLLoss"; }
    Reduction reduction() const { return reduction_; }
    bool log_input() const { return log_input_; }
};

// ============================================================================
// GaussianNLLLoss   L = 0.5 * (log(max(var, eps)) + (input - target)^2 / max(var, eps))
// var: same shape as input, one value per row (input.numel()/input.size(-1)
// elements) or a single value. As in PyTorch the eps clamp is not
// differentiated (the gradient is evaluated at the clamped variance); target
// receives a gradient when it requires one.
// ============================================================================

class GaussianNLLLoss : public Module {
private:
    Reduction reduction_;
    bool full_;
    double eps_;

public:
    explicit GaussianNLLLoss(
        Reduction reduction = Reduction::Mean,
        bool full = false,
        double eps = 1e-6
    ) : reduction_(reduction), full_(full), eps_(eps) {}

    Tensor forward(const Tensor& input, const Tensor& target, const Tensor& var) {
        detail::check_same_numel(input, target, "GaussianNLLLoss");
        const int64_t n = input.numel();
        const int64_t vn = var.numel();
        const int64_t row = input.dim() > 0 ? input.size(-1) : 1;
        PT_CHECK_MSG(vn == n || vn == 1 || (row > 0 && vn == n / row),
                     "GaussianNLLLoss: var must match the input shape, one value per row, or a scalar");
        const bool full = full_;
        const double eps = eps_;
        const Reduction red = reduction_;
        return detail::run_loss({input, target, var}, [&](std::vector<Tensor>& h) {
            const float* x = detail::fdata(h[0], "GaussianNLLLoss input");
            const float* t = detail::fdata(h[1], "GaussianNLLLoss target");
            const float* v = detail::fdata(h[2], "GaussianNLLLoss var");
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad gx{h[0], std::vector<float>(static_cast<size_t>(n)), {}};
            detail::LossGrad gt{h[1], std::vector<float>(static_cast<size_t>(n)), {}};
            detail::LossGrad gv{h[2], std::vector<float>(static_cast<size_t>(vn), 0.0f), {}};
            for (int64_t i = 0; i < n; ++i) {
                const int64_t vi = vn == n ? i : (vn == 1 ? 0 : i / row);
                const double var_c = std::max(static_cast<double>(v[vi]), eps);
                const double z = static_cast<double>(x[i]) - t[i];
                double li = 0.5 * (std::log(var_c) + z * z / var_c);
                if (full) li += 0.5 * std::log(2.0 * 3.14159265358979323846);
                l[static_cast<size_t>(i)] = li;
                gx.d[static_cast<size_t>(i)] = static_cast<float>(z / var_c);
                gt.d[static_cast<size_t>(i)] = static_cast<float>(-z / var_c);
                gv.d[static_cast<size_t>(vi)] += static_cast<float>(0.5 * (1.0 / var_c - z * z / (var_c * var_c)));
            }
            if (red == Reduction::None && vn != n) {
                // A broadcast var cannot be expressed with a per-element map.
                PT_CHECK_MSG(!torch::autograd::compute_requires_grad(h[2]),
                             "GaussianNLLLoss: reduction=None with a broadcast var that requires grad is not supported");
            }
            return detail::finish_loss(red, h[0].sizes().vec(), l, static_cast<double>(n),
                                       {std::move(gx), std::move(gt), std::move(gv)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("GaussianNLLLoss requires input, target, and var tensors");
    }

    std::string name() const override { return "GaussianNLLLoss"; }
    Reduction reduction() const { return reduction_; }
    bool full() const { return full_; }
};

// ============================================================================
// CTCLoss - Connectionist Temporal Classification (Graves 2006), with the
// alpha-beta backward (PyTorch gradient convention w.r.t. log_probs:
// grad = exp(lp) - exp(log(sum alpha*beta) + nll - lp)). Before audit A04 the
// loss was forward-only (the backward pass did not exist).
// log_probs: [T, N, C] (log-softmaxed), targets: flat Long, lengths: Long [N].
// ============================================================================

class CTCLoss : public Module {
private:
    Reduction reduction_;
    int64_t blank_;
    bool zero_infinity_;

public:
    explicit CTCLoss(
        int64_t blank = 0,
        Reduction reduction = Reduction::Mean,
        bool zero_infinity = false
    ) : reduction_(reduction), blank_(blank), zero_infinity_(zero_infinity) {}

    Tensor forward(
        const Tensor& log_probs,
        const Tensor& targets,
        const Tensor& input_lengths,
        const Tensor& target_lengths
    ) {
        PT_CHECK_MSG(log_probs.dim() == 3, "CTCLoss: log_probs must be [T,N,C]");
        PT_CHECK_MSG(log_probs.dtype() == c10::ScalarType::Float, "CTCLoss: log_probs must be float32");
        PT_CHECK_MSG(targets.dtype() == c10::ScalarType::Long, "CTCLoss: targets must be LongTensor");
        PT_CHECK_MSG(input_lengths.dtype() == c10::ScalarType::Long, "CTCLoss: input_lengths must be LongTensor");
        PT_CHECK_MSG(target_lengths.dtype() == c10::ScalarType::Long, "CTCLoss: target_lengths must be LongTensor");

        const int64_t T = log_probs.size(0);
        const int64_t N = log_probs.size(1);
        const int64_t C = log_probs.size(2);
        Tensor tg = detail::host_const(targets);
        Tensor il = detail::host_const(input_lengths);
        Tensor tl = detail::host_const(target_lengths);
        PT_CHECK_MSG(il.numel() == N && tl.numel() == N, "CTCLoss: lengths must have N elements");
        const int64_t* tgt = tg.data_ptr<int64_t>();
        const int64_t* in_len = il.data_ptr<int64_t>();
        const int64_t* t_len = tl.data_ptr<int64_t>();
        std::vector<int64_t> tgt_offset(static_cast<size_t>(N), 0);
        {
            int64_t acc = 0;
            for (int64_t n = 0; n < N; ++n) {
                PT_CHECK_MSG(in_len[n] >= 1 && in_len[n] <= T, "CTCLoss: input_lengths must be in [1, T]");
                PT_CHECK_MSG(t_len[n] >= 0, "CTCLoss: negative target length");
                tgt_offset[static_cast<size_t>(n)] = acc;
                acc += t_len[n];
            }
            PT_CHECK_MSG(acc <= tg.numel(), "CTCLoss: targets shorter than sum(target_lengths)");
        }
        const int64_t blank = blank_;
        const bool zero_inf = zero_infinity_;
        const Reduction red = reduction_;

        return detail::run_loss({log_probs}, [&](std::vector<Tensor>& h) {
            const float* lp = h[0].data_ptr<float>();
            const double NEG_INF = -std::numeric_limits<double>::infinity();
            auto lae = [NEG_INF](double a, double b) {
                if (a == NEG_INF) return b;
                if (b == NEG_INF) return a;
                const double m = std::max(a, b);
                return m + std::log1p(std::exp(-std::fabs(a - b)));
            };
            std::vector<double> l(static_cast<size_t>(N));
            detail::LossGrad g{h[0], std::vector<float>(static_cast<size_t>(T * N * C), 0.0f), {}};
            if (red == Reduction::None) g.map.assign(static_cast<size_t>(T * N * C), -1);
            std::vector<double> row_scale(static_cast<size_t>(N), 1.0);   // Mean: 1/target_len

            for (int64_t n = 0; n < N; ++n) {
                const int64_t U = t_len[n], Ti = in_len[n], S = 2 * U + 1;
                std::vector<int64_t> ext(static_cast<size_t>(S));
                for (int64_t i = 0; i < U; ++i) {
                    ext[static_cast<size_t>(2 * i)] = blank;
                    ext[static_cast<size_t>(2 * i + 1)] = tgt[tgt_offset[static_cast<size_t>(n)] + i];
                    PT_CHECK_MSG(ext[static_cast<size_t>(2 * i + 1)] >= 0 && ext[static_cast<size_t>(2 * i + 1)] < C,
                                 "CTCLoss: target class out of range");
                }
                ext[static_cast<size_t>(2 * U)] = blank;
                auto LP = [&](int64_t t, int64_t c) { return static_cast<double>(lp[(t * N + n) * C + c]); };
                auto skip_ok = [&](int64_t s) {
                    return s >= 2 && ext[static_cast<size_t>(s)] != blank &&
                           ext[static_cast<size_t>(s)] != ext[static_cast<size_t>(s - 2)];
                };
                std::vector<double> alpha(static_cast<size_t>(Ti * S), NEG_INF), beta(static_cast<size_t>(Ti * S), NEG_INF);
                alpha[0] = LP(0, ext[0]);
                if (S > 1) alpha[1] = LP(0, ext[1]);
                for (int64_t t = 1; t < Ti; ++t) {
                    for (int64_t s = 0; s < S; ++s) {
                        double a = alpha[static_cast<size_t>((t - 1) * S + s)];
                        if (s > 0) a = lae(a, alpha[static_cast<size_t>((t - 1) * S + s - 1)]);
                        if (skip_ok(s)) a = lae(a, alpha[static_cast<size_t>((t - 1) * S + s - 2)]);
                        alpha[static_cast<size_t>(t * S + s)] = a + LP(t, ext[static_cast<size_t>(s)]);
                    }
                }
                double log_p = alpha[static_cast<size_t>((Ti - 1) * S + S - 1)];
                if (S >= 2) log_p = lae(log_p, alpha[static_cast<size_t>((Ti - 1) * S + S - 2)]);
                double nll = -log_p;
                const bool inf = std::isinf(nll);
                l[static_cast<size_t>(n)] = (zero_inf && inf) ? 0.0 : nll;
                row_scale[static_cast<size_t>(n)] = 1.0 / static_cast<double>(std::max<int64_t>(U, 1));
                if (inf) continue;   // zero_infinity -> zero grad; otherwise the loss is inf (grad undefined -> 0)

                beta[static_cast<size_t>((Ti - 1) * S + S - 1)] = LP(Ti - 1, ext[static_cast<size_t>(S - 1)]);
                if (S >= 2) beta[static_cast<size_t>((Ti - 1) * S + S - 2)] = LP(Ti - 1, ext[static_cast<size_t>(S - 2)]);
                for (int64_t t = Ti - 2; t >= 0; --t) {
                    for (int64_t s = 0; s < S; ++s) {
                        double b = beta[static_cast<size_t>((t + 1) * S + s)];
                        if (s + 1 < S) b = lae(b, beta[static_cast<size_t>((t + 1) * S + s + 1)]);
                        if (s + 2 < S && skip_ok(s + 2)) b = lae(b, beta[static_cast<size_t>((t + 1) * S + s + 2)]);
                        beta[static_cast<size_t>(t * S + s)] = b + LP(t, ext[static_cast<size_t>(s)]);
                    }
                }
                std::vector<double> lcab(static_cast<size_t>(C));
                for (int64_t t = 0; t < Ti; ++t) {
                    std::fill(lcab.begin(), lcab.end(), NEG_INF);
                    for (int64_t s = 0; s < S; ++s) {
                        const int64_t c = ext[static_cast<size_t>(s)];
                        lcab[static_cast<size_t>(c)] = lae(lcab[static_cast<size_t>(c)],
                            alpha[static_cast<size_t>(t * S + s)] + beta[static_cast<size_t>(t * S + s)]);
                    }
                    for (int64_t c = 0; c < C; ++c) {
                        const double lpv = LP(t, c);
                        const double gv = std::exp(lpv) - std::exp(lcab[static_cast<size_t>(c)] + nll - lpv);
                        g.d[static_cast<size_t>((t * N + n) * C + c)] = static_cast<float>(gv);
                    }
                }
            }
            if (!g.map.empty()) {
                for (int64_t t = 0; t < T; ++t)
                    for (int64_t n = 0; n < N; ++n)
                        for (int64_t c = 0; c < C; ++c) g.map[static_cast<size_t>((t * N + n) * C + c)] = n;
            }
            if (red == Reduction::Mean) {
                // PyTorch: mean over the batch of loss_n / target_length_n.
                for (int64_t n = 0; n < N; ++n) {
                    l[static_cast<size_t>(n)] *= row_scale[static_cast<size_t>(n)];
                    for (int64_t t = 0; t < T; ++t)
                        for (int64_t c = 0; c < C; ++c)
                            g.d[static_cast<size_t>((t * N + n) * C + c)] *= static_cast<float>(row_scale[static_cast<size_t>(n)]);
                }
            }
            return detail::finish_loss(red, {N}, l, static_cast<double>(N), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("CTCLoss requires log_probs, targets, input_lengths, and target_lengths");
    }

    std::string name() const override { return "CTCLoss"; }
    Reduction reduction() const { return reduction_; }
    int64_t blank() const { return blank_; }
};

// ============================================================================
// FocalLoss - For handling class imbalance (framework loss, input = probability)
// L = -alpha_t * (1 - p_t)^gamma * log(p_t),  p_t = p if y = 1, else 1 - p
// ============================================================================

class FocalLoss : public Module {
private:
    Reduction reduction_;
    double alpha_;
    double gamma_;

public:
    explicit FocalLoss(
        Reduction reduction = Reduction::Mean,
        double alpha = 0.25,
        double gamma = 2.0
    ) : reduction_(reduction), alpha_(alpha), gamma_(gamma) {}

    Tensor forward(const Tensor& input, const Tensor& target) {
        detail::check_same_numel(input, target, "FocalLoss");
        Tensor tgt = detail::host_const(target);
        const double alpha = alpha_, gamma = gamma_;
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const float* x = detail::fdata(h[0], "FocalLoss input");
            const float* y = detail::fdata(tgt, "FocalLoss target");
            const int64_t n = h[0].numel();
            constexpr double eps = 1e-7;
            std::vector<double> l(static_cast<size_t>(n));
            detail::LossGrad g{h[0], std::vector<float>(static_cast<size_t>(n)), {}};
            for (int64_t i = 0; i < n; ++i) {
                const double p = x[i], yi = y[i];
                const bool clamped = p < eps || p > 1.0 - eps;
                const double pc = std::max(eps, std::min(1.0 - eps, p));
                const double pt = yi * pc + (1.0 - yi) * (1.0 - pc);
                const double at = yi * alpha + (1.0 - yi) * (1.0 - alpha);
                l[static_cast<size_t>(i)] = -at * std::pow(1.0 - pt, gamma) * std::log(pt);
                // dL/dp_t = at * (gamma (1-p_t)^(gamma-1) log p_t - (1-p_t)^gamma / p_t); dp_t/dp = 2y - 1
                double d = 0.0;
                if (!clamped) {
                    const double dpt = at * (gamma * std::pow(1.0 - pt, gamma - 1.0) * std::log(pt) -
                                             std::pow(1.0 - pt, gamma) / pt);
                    d = dpt * (2.0 * yi - 1.0);
                }
                g.d[static_cast<size_t>(i)] = static_cast<float>(d);
            }
            return detail::finish_loss(red, h[0].sizes().vec(), l, static_cast<double>(n), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("FocalLoss requires both input and target tensors");
    }

    std::string name() const override { return "FocalLoss"; }
    Reduction reduction() const { return reduction_; }
    double alpha() const { return alpha_; }
    double gamma() const { return gamma_; }
};

// ============================================================================
// DiceLoss - For segmentation tasks (per sample)
// L = 1 - (2 * |X ∩ Y| + smooth) / (|X| + |Y| + smooth)
// ============================================================================

class DiceLoss : public Module {
private:
    Reduction reduction_;
    double smooth_;

public:
    explicit DiceLoss(Reduction reduction = Reduction::Mean, double smooth = 1.0)
        : reduction_(reduction), smooth_(smooth) {}

    Tensor forward(const Tensor& input, const Tensor& target) {
        detail::check_same_numel(input, target, "DiceLoss");
        PT_CHECK_MSG(input.dim() >= 1, "DiceLoss: expected input (N, *)");
        const int64_t N = input.size(0);
        const int64_t S = N > 0 ? input.numel() / N : 0;
        Tensor tgt = detail::host_const(target);
        const double smooth = smooth_;
        const Reduction red = reduction_;
        return detail::run_loss({input}, [&](std::vector<Tensor>& h) {
            const float* x = detail::fdata(h[0], "DiceLoss input");
            const float* y = detail::fdata(tgt, "DiceLoss target");
            std::vector<double> l(static_cast<size_t>(N));
            detail::LossGrad g{h[0], std::vector<float>(static_cast<size_t>(N * S)), {}};
            for (int64_t b = 0; b < N; ++b) {
                double inter = 0.0, sx = 0.0, sy = 0.0;
                for (int64_t i = 0; i < S; ++i) {
                    const int64_t k = b * S + i;
                    inter += static_cast<double>(x[k]) * y[k]; sx += x[k]; sy += y[k];
                }
                const double num = 2.0 * inter + smooth, den = sx + sy + smooth;
                l[static_cast<size_t>(b)] = 1.0 - num / den;
                for (int64_t i = 0; i < S; ++i) {
                    const int64_t k = b * S + i;
                    g.d[static_cast<size_t>(k)] = static_cast<float>(-(2.0 * y[k] * den - num) / (den * den));
                }
            }
            return detail::finish_loss(red, {N}, l, static_cast<double>(N), {std::move(g)});
        });
    }

    Tensor forward(const Tensor& input) override {
        throw std::runtime_error("DiceLoss requires both input and target tensors");
    }

    std::string name() const override { return "DiceLoss"; }
    Reduction reduction() const { return reduction_; }
    double smooth() const { return smooth_; }
};

} // namespace nn
} // namespace torch
