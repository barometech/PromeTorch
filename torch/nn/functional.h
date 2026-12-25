#pragma once

#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include "aten/src/ATen/native/Attention.h"
#include "torch/nn/modules/autograd_helpers.h"
#include "torch/nn/modules/loss.h"
#include "torch/nn/modules/normalization.h"
#include "torch/nn/modules/pooling.h"
#include "torch/nn/modules/sparse.h"
#include <array>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>

namespace torch {
namespace nn {
namespace functional {

// ============================================================================
// Shared machinery of the functional API.
// The functions below used to carry their own raw-pointer kernels: they ignored
// strides and dtypes of the inputs and returned tensors without grad_fn, so
// loss.backward() silently left the parameters frozen. They now share the kernels
// (and backward nodes) of the corresponding modules.
// ============================================================================

// Runs f on a host copy of `input` (graph kept) and returns the result on its device.
template <typename Fn>
inline Tensor on_host(const Tensor& input, Fn&& f) {
    if (input.is_cpu()) return f(input);
    return nn::detail::to_device_autograd(
        f(nn::detail::to_device_autograd(input, c10::Device(c10::DeviceType::CPU))), input.device());
}

inline bool same_storage_device(const Tensor& a, const Tensor& b) {
    return nn::detail::same_device(a.device(), b.device());
}

inline nn::Reduction parse_reduction(const std::string& r) {
    if (r == "mean") return nn::Reduction::Mean;
    if (r == "sum") return nn::Reduction::Sum;
    if (r == "none") return nn::Reduction::None;
    throw std::invalid_argument("'" + r + "' is not a valid value for reduction (none, mean, sum)");
}

// Flat index pairs (column entry, image entry) of im2col over an [N, C, H, W] image.
inline void im2col_index(int64_t N, int64_t C, int64_t H, int64_t W, int64_t L,
                         const std::array<int64_t, 2>& k, const std::array<int64_t, 2>& dil,
                         const std::array<int64_t, 2>& pad, const std::array<int64_t, 2>& str,
                         std::vector<int64_t>& cols, std::vector<int64_t>& img) {
    const int64_t LW = (W + 2 * pad[1] - dil[1] * (k[1] - 1) - 1) / str[1] + 1;
    const int64_t CC = C * k[0] * k[1];
    for (int64_t n = 0; n < N; ++n)
        for (int64_t c = 0; c < C; ++c)
            for (int64_t kh = 0; kh < k[0]; ++kh)
                for (int64_t kw = 0; kw < k[1]; ++kw)
                    for (int64_t l = 0; l < L; ++l) {
                        const int64_t ih = (l / LW) * str[0] - pad[0] + kh * dil[0];
                        const int64_t iw = (l % LW) * str[1] - pad[1] + kw * dil[1];
                        if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                        cols.push_back((n * CC + (c * k[0] + kh) * k[1] + kw) * L + l);
                        img.push_back(((n * C + c) * H + ih) * W + iw);
                    }
}

// grid_sample: one sampler for the forward pass and for both gradients.
struct GridSampleBackward : public torch::autograd::Node {
    Tensor input_, grid_;      // detached, contiguous, host
    bool bilinear_ = true;
    int pad_ = 0;              // 0 zeros, 1 border, 2 reflection
    bool align_corners_ = false;

    void release_saved_tensors() override { input_ = Tensor(); grid_ = Tensor(); }

    // Normalised coordinate g -> pixel coordinate; d = d(pixel)/d(g).
    template <typename T>
    T locate(T g, int64_t size, T& d) const {
        const T sz = static_cast<T>(size);
        T x = align_corners_ ? (g + 1) * (sz - 1) / 2 : ((g + 1) * sz - 1) / 2;
        d = align_corners_ ? (sz - 1) / 2 : sz / 2;
        if (pad_ == 2) {
            const T lo = align_corners_ ? T(0) : T(-0.5);
            const T span = align_corners_ ? sz - 1 : sz;
            if (span <= 0) { d = 0; return 0; }
            const T a = std::fabs(x - lo);
            const T extra = std::fmod(a, span);
            const bool odd = std::fmod(std::floor(a / span), T(2)) != T(0);
            if (x < lo) d = -d;
            if (odd) d = -d;
            x = (odd ? span - extra : extra) + lo;
        }
        if (pad_ != 0) {
            if (!(x > 0)) { x = 0; d = 0; }
            else if (!(x < sz - 1)) { x = sz - 1; d = 0; }
        } else {
            // keep the later integer conversion defined for NaN / huge coordinates
            if (!(x > T(-2))) { x = T(-2); }
            else if (x > sz + 1) { x = sz + 1; }
        }
        return x;
    }

    // out: accumulates samples; gout -> gin / ggrid: accumulates gradients.
    void run(Tensor* out, const Tensor* gout, Tensor* gin, Tensor* ggrid) const {
        const int64_t N = input_.size(0), C = input_.size(1), H = input_.size(2), W = input_.size(3);
        const int64_t OH = grid_.size(1), OW = grid_.size(2);
        PT_DISPATCH_FLOATING_TYPES(input_.dtype(), "grid_sample", [&] {
            const scalar_t* in = input_.data_ptr<scalar_t>();
            const scalar_t* gr = grid_.data_ptr<scalar_t>();
            scalar_t* od = out ? out->mutable_data_ptr<scalar_t>() : nullptr;
            const scalar_t* gd = gout ? gout->data_ptr<scalar_t>() : nullptr;
            scalar_t* gi = gin ? gin->mutable_data_ptr<scalar_t>() : nullptr;
            scalar_t* gg = ggrid ? ggrid->mutable_data_ptr<scalar_t>() : nullptr;
            for (int64_t n = 0; n < N; ++n)
                for (int64_t p = 0; p < OH * OW; ++p) {
                    const int64_t gp = (n * OH * OW + p) * 2;
                    scalar_t ddx, ddy;
                    const scalar_t x = locate<scalar_t>(gr[gp], W, ddx);
                    const scalar_t y = locate<scalar_t>(gr[gp + 1], H, ddy);
                    int64_t px[4], py[4];
                    scalar_t w[4], wx[4], wy[4];   // weight and its x / y derivatives
                    int cnt;
                    if (bilinear_) {
                        const scalar_t fx = std::floor(x), fy = std::floor(y);
                        const scalar_t dx = x - fx, dy = y - fy;
                        const int64_t x0 = static_cast<int64_t>(fx), y0 = static_cast<int64_t>(fy);
                        const scalar_t ax[2] = {1 - dx, dx}, ay[2] = {1 - dy, dy};
                        cnt = 4;
                        for (int k = 0; k < 4; ++k) {
                            const int i = k & 1, j = k >> 1;
                            px[k] = x0 + i; py[k] = y0 + j;
                            w[k] = ax[i] * ay[j];
                            wx[k] = (i ? scalar_t(1) : scalar_t(-1)) * ay[j];
                            wy[k] = (j ? scalar_t(1) : scalar_t(-1)) * ax[i];
                        }
                    } else {
                        cnt = 1;
                        px[0] = static_cast<int64_t>(std::nearbyint(x));
                        py[0] = static_cast<int64_t>(std::nearbyint(y));
                        w[0] = 1; wx[0] = 0; wy[0] = 0;
                    }
                    for (int k = 0; k < cnt; ++k) {
                        if (px[k] < 0 || px[k] >= W || py[k] < 0 || py[k] >= H) continue;
                        for (int64_t c = 0; c < C; ++c) {
                            const int64_t ii = ((n * C + c) * H + py[k]) * W + px[k];
                            const int64_t oi = (n * C + c) * OH * OW + p;
                            if (od) od[oi] += w[k] * in[ii];
                            if (gi) gi[ii] += w[k] * gd[oi];
                            if (gg) {
                                gg[gp] += gd[oi] * in[ii] * wx[k] * ddx;
                                gg[gp + 1] += gd[oi] * in[ii] * wy[k] * ddy;
                            }
                        }
                    }
                }
        });
    }

    torch::autograd::variable_list apply(torch::autograd::variable_list&& grads) override {
        if (!grads[0].defined()) return {Tensor(), Tensor()};
        Tensor g = grads[0].is_contiguous() ? grads[0] : grads[0].contiguous();
        const auto opt = at::TensorOptions().dtype(input_.dtype());
        Tensor gi = should_compute_output(0) ? at::zeros(input_.sizes().vec(), opt) : Tensor();
        Tensor gg = should_compute_output(1) ? at::zeros(grid_.sizes().vec(), opt) : Tensor();
        run(nullptr, &g, gi.defined() ? &gi : nullptr, gg.defined() ? &gg : nullptr);
        release_saved_tensors();
        return {gi, gg};
    }
    std::string name() const override { return "GridSampleBackward"; }
};


using at::Tensor;

// ============================================================================
// Activation Functions
// ============================================================================

// All of them build the graph and accept any memory layout (they used to loop
// over raw pointers and return tensors without grad_fn).

// inplace=true writes the result into the input when no graph is recorded;
// a tracked input is left alone (its values are needed for backward).
inline Tensor finish_activation(const Tensor& input, Tensor out, bool inplace) {
    if (!inplace || torch::autograd::compute_requires_grad(input)) return out;
    Tensor self = input;
    self.copy_(out);
    return self;
}

inline Tensor relu(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::relu_autograd(input), inplace);
}

inline Tensor relu6(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::hardtanh_autograd(input, 0.0, 6.0), inplace);
}

inline Tensor leaky_relu(const Tensor& input, double negative_slope = 0.01, bool inplace = false) {
    return finish_activation(input, torch::autograd::leaky_relu_autograd(input, negative_slope), inplace);
}

inline Tensor elu(const Tensor& input, double alpha = 1.0, bool inplace = false) {
    return finish_activation(input, torch::autograd::elu_autograd(input, alpha), inplace);
}

inline Tensor selu(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::selu_autograd(input), inplace);
}

inline Tensor gelu(const Tensor& input, const std::string& approximate = "none") {
    PT_CHECK_MSG(approximate == "none" || approximate == "tanh",
                 "gelu: approximate argument must be either none or tanh");
    return torch::autograd::gelu_autograd(input, approximate == "tanh");
}

inline Tensor sigmoid(const Tensor& input) { return torch::autograd::sigmoid_autograd(input); }

inline Tensor tanh(const Tensor& input) { return torch::autograd::tanh_autograd(input); }

inline Tensor silu(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::silu_autograd(input), inplace);
}

inline Tensor mish(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::mish_autograd(input), inplace);
}

inline Tensor hardswish(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::hardswish_autograd(input), inplace);
}

inline Tensor hardsigmoid(const Tensor& input, bool inplace = false) {
    return finish_activation(input, torch::autograd::hardsigmoid_autograd(input), inplace);
}

inline Tensor softplus(const Tensor& input, double beta = 1.0, double threshold = 20.0) {
    return torch::autograd::softplus_autograd(input, beta, threshold);
}

inline Tensor softsign(const Tensor& input) {
    namespace ag = torch::autograd;
    return ag::div_autograd(input, ag::add_scalar_autograd(ag::abs_autograd(input), at::Scalar(1.0)));
}

// ============================================================================
// Softmax and LogSoftmax
// ============================================================================

// softmax / log_softmax are differentiable: the forward below is computed
// without autograd and SoftmaxBackward / LogSoftmaxDimBackward is attached when
// the input requires grad (before audit A04 both returned a detached tensor).
inline Tensor softmax_raw(const Tensor& input, int64_t dim);
inline Tensor log_softmax_raw(const Tensor& input, int64_t dim);

inline Tensor softmax(const Tensor& input, int64_t dim = -1) {
    if (dim < 0) dim = input.dim() + dim;
    return torch::nn::detail::attach_softmax_backward(softmax_raw(input, dim), input, dim);
}

inline Tensor log_softmax(const Tensor& input, int64_t dim = -1) {
    if (dim < 0) dim = input.dim() + dim;
    return torch::nn::detail::attach_log_softmax_backward(log_softmax_raw(input, dim), input, dim);
}

inline Tensor softmax_raw(const Tensor& input, int64_t dim) {
    if (dim < 0) dim = input.dim() + dim;

#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable</*Half=*/true>(input)) {
        return at::cuda_ops::softmax(input, static_cast<int>(dim));
    }
#endif

    Tensor inp = input.is_contiguous() ? input : input.contiguous();
    std::vector<int64_t> sizes = inp.sizes().vec();
    int64_t dim_size = sizes[dim];

    int64_t outer_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= sizes[i];
    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < static_cast<int64_t>(sizes.size()); ++i) inner_size *= sizes[i];

    Tensor output = at::empty(inp.sizes());
    const float* in_data = inp.data_ptr<float>();
    float* out_data = output.mutable_data_ptr<float>();

    if (inner_size == 1) {
        // Fused vectorized softmax for contiguous rows (most common: softmax over last dim)
        namespace tuda = at::native::tuda;  // namespace alias (LCC-strict syntax)
        constexpr int W = tuda::VecF::width;
        for (int64_t o = 0; o < outer_size; ++o) {
            const float* row_in = in_data + o * dim_size;
            float* row_out = out_data + o * dim_size;

            // Pass 1: vectorized max
            float max_val = tuda::vec_max(row_in, dim_size);
            tuda::VecF vmax = tuda::VecF::broadcast(max_val);

            // Pass 2: fused exp(x - max) + sum
            tuda::VecF vsum0 = tuda::VecF::zero(), vsum1 = tuda::VecF::zero();
            int64_t d = 0;
            for (; d + 2*W <= dim_size; d += 2*W) {
                tuda::VecF e0 = tuda::exp_vec(tuda::VecF::load(row_in + d) - vmax);
                tuda::VecF e1 = tuda::exp_vec(tuda::VecF::load(row_in + d + W) - vmax);
                e0.store(row_out + d);
                e1.store(row_out + d + W);
                vsum0 = vsum0 + e0;
                vsum1 = vsum1 + e1;
            }
            for (; d + W <= dim_size; d += W) {
                tuda::VecF e = tuda::exp_vec(tuda::VecF::load(row_in + d) - vmax);
                e.store(row_out + d);
                vsum0 = vsum0 + e;
            }
            float sum = (vsum0 + vsum1).hsum();
            for (; d < dim_size; ++d) {
                float e = std::exp(row_in[d] - max_val);
                row_out[d] = e;
                sum += e;
            }

            // Pass 3: vectorized normalize
            tuda::VecF vinv = tuda::VecF::broadcast(1.0f / sum);
            d = 0;
            for (; d + W <= dim_size; d += W) {
                (tuda::VecF::load(row_out + d) * vinv).store(row_out + d);
            }
            for (; d < dim_size; ++d) row_out[d] /= sum;
        }
    } else {
        // General case: non-contiguous softmax dimension
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t i = 0; i < inner_size; ++i) {
                float max_val = -std::numeric_limits<float>::infinity();
                for (int64_t d = 0; d < dim_size; ++d) {
                    int64_t idx = o * dim_size * inner_size + d * inner_size + i;
                    max_val = std::max(max_val, in_data[idx]);
                }
                float sum = 0.0f;
                for (int64_t d = 0; d < dim_size; ++d) {
                    int64_t idx = o * dim_size * inner_size + d * inner_size + i;
                    float exp_val = std::exp(in_data[idx] - max_val);
                    out_data[idx] = exp_val;
                    sum += exp_val;
                }
                float inv_sum = 1.0f / sum;
                for (int64_t d = 0; d < dim_size; ++d) {
                    int64_t idx = o * dim_size * inner_size + d * inner_size + i;
                    out_data[idx] *= inv_sum;
                }
            }
        }
    }

    return output;
}

inline Tensor log_softmax_raw(const Tensor& input, int64_t dim) {
    if (dim < 0) dim = input.dim() + dim;

#ifdef PT_USE_CUDA
    if (input.is_cuda()) {
        // No native CUDA log_softmax kernel: compute on the host (plain copies;
        // the caller attaches the backward to the CUDA input).
        Tensor h = torch::nn::detail::copy_to_device(input, c10::Device(c10::DeviceType::CPU));
        return torch::nn::detail::copy_to_device(log_softmax_raw(h, dim), input.device());
    }
#endif

    Tensor inp = input.is_contiguous() ? input : input.contiguous();
    std::vector<int64_t> sizes = inp.sizes().vec();
    int64_t dim_size = sizes[dim];

    int64_t outer_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= sizes[i];
    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < static_cast<int64_t>(sizes.size()); ++i) inner_size *= sizes[i];

    Tensor output = at::empty(inp.sizes());
    const float* in_data = inp.data_ptr<float>();
    float* out_data = output.mutable_data_ptr<float>();

    if (inner_size == 1) {
        // Fused vectorized log_softmax for contiguous rows
        namespace tuda = at::native::tuda;  // namespace alias (LCC-strict syntax)
        constexpr int W = tuda::VecF::width;
        for (int64_t o = 0; o < outer_size; ++o) {
            const float* row_in = in_data + o * dim_size;
            float* row_out = out_data + o * dim_size;

            // Pass 1: vectorized max
            float max_val = tuda::vec_max(row_in, dim_size);
            tuda::VecF vmax = tuda::VecF::broadcast(max_val);

            // Pass 2: fused exp(x - max) + sum
            tuda::VecF vsum0 = tuda::VecF::zero(), vsum1 = tuda::VecF::zero();
            int64_t d = 0;
            for (; d + 2*W <= dim_size; d += 2*W) {
                tuda::VecF e0 = tuda::exp_vec(tuda::VecF::load(row_in + d) - vmax);
                tuda::VecF e1 = tuda::exp_vec(tuda::VecF::load(row_in + d + W) - vmax);
                vsum0 = vsum0 + e0;
                vsum1 = vsum1 + e1;
            }
            for (; d + W <= dim_size; d += W) {
                tuda::VecF e = tuda::exp_vec(tuda::VecF::load(row_in + d) - vmax);
                vsum0 = vsum0 + e;
            }
            float sum = (vsum0 + vsum1).hsum();
            for (; d < dim_size; ++d) sum += std::exp(row_in[d] - max_val);

            float log_sum = max_val + std::log(sum);
            tuda::VecF vlog_sum = tuda::VecF::broadcast(log_sum);

            // Pass 3: log_softmax = x - log_sum_exp
            d = 0;
            for (; d + W <= dim_size; d += W) {
                (tuda::VecF::load(row_in + d) - vlog_sum).store(row_out + d);
            }
            for (; d < dim_size; ++d) row_out[d] = row_in[d] - log_sum;
        }
    } else {
        // General case
        for (int64_t o = 0; o < outer_size; ++o) {
            for (int64_t i = 0; i < inner_size; ++i) {
                float max_val = -std::numeric_limits<float>::infinity();
                for (int64_t d = 0; d < dim_size; ++d) {
                    int64_t idx = o * dim_size * inner_size + d * inner_size + i;
                    max_val = std::max(max_val, in_data[idx]);
                }
                float sum = 0.0f;
                for (int64_t d = 0; d < dim_size; ++d) {
                    int64_t idx = o * dim_size * inner_size + d * inner_size + i;
                    sum += std::exp(in_data[idx] - max_val);
                }
                float log_sum = max_val + std::log(sum);
                for (int64_t d = 0; d < dim_size; ++d) {
                    int64_t idx = o * dim_size * inner_size + d * inner_size + i;
                    out_data[idx] = in_data[idx] - log_sum;
                }
            }
        }
    }

    return output;
}

// ============================================================================
// Dropout
// ============================================================================

inline Tensor dropout(const Tensor& input, double p = 0.5, bool training = true, bool inplace = false) {
    PT_CHECK_MSG(p >= 0.0 && p <= 1.0, "dropout probability has to be between 0 and 1");
    if (!training || p == 0.0) {
        return input;
    }

    // default generator: controlled by at::manual_seed / get_rng_state
    auto& gen = at::Generator::getDefault();
    std::lock_guard<std::mutex> rng_lock(gen.mutex());
    Tensor output = nn::detail::dropout_autograd(input, p, gen.engine());

    // In-place write only when no graph is recorded: overwriting a tracked input
    // would corrupt the values saved for backward.
    if (inplace && !torch::autograd::compute_requires_grad(input)) {
        Tensor self = input;
        self.copy_(output);
        return self;
    }
    return output;
}

// ============================================================================
// Linear
// ============================================================================

inline Tensor linear(const Tensor& input, const Tensor& weight, const Tensor* bias = nullptr) {
    // input: (*, in_features), weight: (out_features, in_features), output: (*, out_features)
    namespace ag = torch::autograd;
    PT_CHECK_MSG(weight.dim() == 2, "linear: weight must be 2D [out_features, in_features]");
    PT_CHECK_MSG(input.dim() >= 1 && input.size(input.dim() - 1) == weight.size(1),
                 "linear: last dimension of the input must be equal to in_features");
    const bool has_bias = bias != nullptr && bias->defined();
    const Tensor b = has_bias ? *bias : Tensor();
    if (input.dim() == 2) return ag::fused_linear_autograd(input, weight, b, has_bias);

    std::vector<int64_t> output_shape = input.sizes().vec();
    output_shape.back() = weight.size(0);
    int64_t rows = 1;
    for (int64_t d = 0; d + 1 < input.dim(); ++d) rows *= input.size(d);
    Tensor flat = ag::reshape_autograd(input, {rows, weight.size(1)});
    return ag::reshape_autograd(ag::fused_linear_autograd(flat, weight, b, has_bias), output_shape);
}

// ============================================================================
// Batch Normalization
// ============================================================================

inline Tensor batch_norm(
    const Tensor& input,
    const Tensor& running_mean,
    const Tensor& running_var,
    const Tensor* weight = nullptr,
    const Tensor* bias = nullptr,
    bool training = false,
    double momentum = 0.1,
    double eps = 1e-5
) {
    // training=true: batch statistics, running stats (when defined) are updated in place.
    PT_CHECK_MSG(training || (running_mean.defined() && running_var.defined()),
                 "batch_norm: running_mean and running_var must be defined in evaluation mode");
    const c10::Device host(c10::DeviceType::CPU);
    Tensor w = weight ? nn::detail::to_device_autograd(*weight, host) : Tensor();
    Tensor b = bias ? nn::detail::to_device_autograd(*bias, host) : Tensor();
    Tensor rm = nn::detail::copy_to_device(running_mean, host);
    Tensor rv = nn::detail::copy_to_device(running_var, host);
    if (training) {
        PT_CHECK_MSG(!(rm.defined() && !same_storage_device(rm, running_mean)) &&
                     !(rv.defined() && !same_storage_device(rv, running_var)),
                     "batch_norm(training=true) with running statistics on an accelerator is not "
                     "supported by the functional API; use nn::BatchNorm1d / nn::BatchNorm2d");
    }
    Tensor y = nn::detail::batch_norm_cpu(nn::detail::to_device_autograd(input, host), w, b,
                                          rm.defined() ? &rm : nullptr, rv.defined() ? &rv : nullptr,
                                          training, momentum, eps);
    return nn::detail::to_device_autograd(y, input.device());
}

// ============================================================================
// Layer Normalization
// ============================================================================

inline Tensor layer_norm(
    const Tensor& input,
    const std::vector<int64_t>& normalized_shape,
    const Tensor* weight = nullptr,
    const Tensor* bias = nullptr,
    double eps = 1e-5
) {
    const c10::Device host(c10::DeviceType::CPU);
    Tensor w = weight ? nn::detail::to_device_autograd(*weight, host) : Tensor();
    Tensor b = bias ? nn::detail::to_device_autograd(*bias, host) : Tensor();
    Tensor y = nn::detail::layer_norm_cpu(nn::detail::to_device_autograd(input, host),
                                          normalized_shape, w, b, eps);
    return nn::detail::to_device_autograd(y, input.device());
}

// ============================================================================
// Pooling Functions
// ============================================================================

inline Tensor max_pool2d(
    const Tensor& input,
    const std::array<int64_t, 2>& kernel_size,
    const std::array<int64_t, 2>& stride,
    const std::array<int64_t, 2>& padding = {0, 0}
) {
    return on_host(input, [&](const Tensor& x) {
        return nn::detail::max_pool2d_cpu(x, kernel_size, stride, padding, {1, 1}, /*ceil_mode=*/false);
    });
}

inline Tensor avg_pool2d(
    const Tensor& input,
    const std::array<int64_t, 2>& kernel_size,
    const std::array<int64_t, 2>& stride,
    const std::array<int64_t, 2>& padding = {0, 0},
    bool count_include_pad = true
) {
    return on_host(input, [&](const Tensor& x) {
        return nn::detail::avg_pool2d_cpu(x, kernel_size, stride, padding, /*ceil_mode=*/false,
                                          count_include_pad);
    });
}

inline Tensor adaptive_avg_pool2d(const Tensor& input, const std::array<int64_t, 2>& output_size) {
    return on_host(input, [&](const Tensor& x) {
        return nn::detail::adaptive_avg_pool2d_cpu(x, output_size[0], output_size[1]);
    });
}

// ============================================================================
// Padding Functions
// ============================================================================

inline Tensor pad(
    const Tensor& input,
    const std::vector<int64_t>& padding,
    const std::string& mode = "constant",
    double value = 0.0
) {
    // Padding format: pairs from last dim to first: (left, right, top, bottom, ...)
    const int64_t ndim = input.dim();
    if (ndim < 1) {
        throw std::runtime_error("pad requires at least 1D input");
    }
    PT_CHECK_MSG(padding.size() % 2 == 0, "pad: padding length must be divisible by 2");
    PT_CHECK_MSG(static_cast<int64_t>(padding.size() / 2) <= ndim,
                 "pad: padding length is too large for the input rank");
    if (mode != "constant" && mode != "reflect" && mode != "replicate" && mode != "circular") {
        throw std::runtime_error("pad: unsupported mode '" + mode +
                                 "'. Use constant, reflect, replicate, or circular.");
    }

    return on_host(input, [&](const Tensor& x) {
        Tensor inp = x.is_contiguous() ? x : x.contiguous();
        const std::vector<int64_t> in_sizes = inp.sizes().vec();
        std::vector<int64_t> new_shape = in_sizes;
        // src[d][o]: input coordinate feeding output coordinate o of dim d (-1: fill value)
        std::vector<std::vector<int64_t>> src(static_cast<size_t>(ndim));
        for (int64_t d = 0; d < ndim; ++d) {
            const size_t k = static_cast<size_t>(ndim - 1 - d);
            const int64_t before = 2 * k < padding.size() ? padding[2 * k] : 0;
            const int64_t after = 2 * k < padding.size() ? padding[2 * k + 1] : 0;
            const int64_t s = in_sizes[d];
            const int64_t n = s + before + after;
            PT_CHECK_MSG(n >= 0, "pad: resulting dimension size is negative");
            if (mode == "reflect") {
                PT_CHECK_MSG((before == 0 && after == 0) || (before < s && after < s),
                    "pad(reflect): padding size should be less than the corresponding input dimension");
            } else if (mode == "circular") {
                PT_CHECK_MSG(before <= s && after <= s,
                    "pad(circular): padding value causes wrapping around more than once");
            }
            PT_CHECK_MSG(mode == "constant" || s > 0 || n == 0, "pad: empty input dimension");
            new_shape[d] = n;
            src[d].resize(static_cast<size_t>(n));
            for (int64_t o = 0; o < n; ++o) {
                int64_t c = o - before;
                if (c < 0 || c >= s) {
                    if (mode == "constant") c = -1;
                    else if (mode == "replicate") c = c < 0 ? 0 : s - 1;
                    else if (mode == "circular") c = ((c % s) + s) % s;
                    else c = c < 0 ? -c : 2 * s - 2 - c;
                }
                src[d][static_cast<size_t>(o)] = c;
            }
        }

        std::vector<int64_t> in_stride(static_cast<size_t>(ndim), 1);
        for (int64_t d = ndim - 2; d >= 0; --d) in_stride[d] = in_stride[d + 1] * in_sizes[d + 1];

        const bool grad = torch::autograd::compute_requires_grad(x);
        std::vector<int64_t> out_idx, in_idx;
        Tensor output = at::full(new_shape, at::Scalar(value), at::TensorOptions().dtype(inp.dtype()));
        const int64_t total = output.numel();
        const int64_t last = new_shape[ndim - 1];
        const size_t esz = c10::elementSize(inp.dtype());
        const char* ip = reinterpret_cast<const char*>(inp.data_ptr<void>());
        char* op = reinterpret_cast<char*>(output.mutable_data_ptr<void>());
        std::vector<int64_t> coord(static_cast<size_t>(ndim), 0);
        for (int64_t base = 0; base < total; base += last) {
            int64_t row = 0;
            bool fill = false;
            for (int64_t d = 0; d + 1 < ndim; ++d) {
                const int64_t c = src[d][static_cast<size_t>(coord[d])];
                if (c < 0) { fill = true; break; }
                row += c * in_stride[d];
            }
            if (!fill) {
                for (int64_t o = 0; o < last; ++o) {
                    const int64_t c = src[ndim - 1][static_cast<size_t>(o)];
                    if (c < 0) continue;
                    std::memcpy(op + static_cast<size_t>(base + o) * esz,
                                ip + static_cast<size_t>(row + c) * esz, esz);
                    if (grad) { out_idx.push_back(base + o); in_idx.push_back(row + c); }
                }
            }
            for (int64_t d = ndim - 2; d >= 0; --d) {
                if (++coord[d] < new_shape[d]) break;
                coord[d] = 0;
            }
        }
        return nn::detail::attach_linear_map(output, x, std::move(out_idx), std::move(in_idx));
    });
}

// ============================================================================
// Unfold (im2col) and Fold (col2im)
// ============================================================================

inline Tensor unfold(const Tensor& input,
                     std::array<int64_t, 2> kernel_size,
                     std::array<int64_t, 2> dilation = {1, 1},
                     std::array<int64_t, 2> padding = {0, 0},
                     std::array<int64_t, 2> stride = {1, 1}) {
    return on_host(input, [&](const Tensor& x) {
        Tensor out = at::native::unfold_im2col(x, kernel_size, dilation, padding, stride);
        if (!torch::autograd::compute_requires_grad(x)) return out;
        std::vector<int64_t> cols, img;
        im2col_index(x.size(0), x.size(1), x.size(2), x.size(3), out.size(2),
                     kernel_size, dilation, padding, stride, cols, img);
        return nn::detail::attach_linear_map(out, x, std::move(cols), std::move(img));
    });
}

inline Tensor fold(const Tensor& input,
                   std::array<int64_t, 2> output_size,
                   std::array<int64_t, 2> kernel_size,
                   std::array<int64_t, 2> dilation = {1, 1},
                   std::array<int64_t, 2> padding = {0, 0},
                   std::array<int64_t, 2> stride = {1, 1}) {
    return on_host(input, [&](const Tensor& x) {
        Tensor out = at::native::fold_col2im(x, output_size, kernel_size, dilation, padding, stride);
        if (!torch::autograd::compute_requires_grad(x)) return out;
        std::vector<int64_t> cols, img;
        im2col_index(out.size(0), out.size(1), out.size(2), out.size(3), x.size(2),
                     kernel_size, dilation, padding, stride, cols, img);
        return nn::detail::attach_linear_map(out, x, std::move(img), std::move(cols));
    });
}

// ============================================================================
// Embedding
// ============================================================================

inline Tensor embedding(
    const Tensor& input,
    const Tensor& weight,
    int64_t padding_idx = -1,
    double max_norm = -1.0,
    double norm_type = 2.0,
    bool scale_grad_by_freq = false,
    bool sparse = false
) {
    (void)sparse;  // gradients are always dense
    PT_CHECK_MSG(!scale_grad_by_freq, "embedding: scale_grad_by_freq=true is not supported");
    return nn::detail::embedding_lookup(input, weight, padding_idx, max_norm, norm_type);
}

// ============================================================================
// One-Hot Encoding
// ============================================================================

inline Tensor one_hot(const Tensor& input, int64_t num_classes = -1) {
    return nn::one_hot(input, num_classes);
}

// ============================================================================
// Loss Functions (Functional Interface)
// ============================================================================

inline Tensor mse_loss(const Tensor& input, const Tensor& target, const std::string& reduction = "mean") {
    return nn::MSELoss(parse_reduction(reduction)).forward(input, target);
}

inline Tensor l1_loss(const Tensor& input, const Tensor& target, const std::string& reduction = "mean") {
    return nn::L1Loss(parse_reduction(reduction)).forward(input, target);
}

inline Tensor cross_entropy(
    const Tensor& input,
    const Tensor& target,
    const Tensor* weight = nullptr,
    int64_t ignore_index = -100,
    double label_smoothing = 0.0,
    const std::string& reduction = "mean"
) {
    // input: [N, C, *]; target: class indices [N, *] (int64/int32, legacy float) or
    // probabilities [N, C, *].
    return nn::CrossEntropyLoss(parse_reduction(reduction), ignore_index, label_smoothing, weight)
        .forward(input, target);
}

inline Tensor binary_cross_entropy(
    const Tensor& input,
    const Tensor& target,
    const Tensor* weight = nullptr,
    const std::string& reduction = "mean"
) {
    return nn::BCELoss(parse_reduction(reduction), weight).forward(input, target);
}

inline Tensor nll_loss(
    const Tensor& input,
    const Tensor& target,
    const Tensor* weight = nullptr,
    int64_t ignore_index = -100,
    const std::string& reduction = "mean"
) {
    return nn::NLLLoss(parse_reduction(reduction), ignore_index, weight).forward(input, target);
}

// ============================================================================
// Interpolate — Resize tensor (nearest or bilinear)
// ============================================================================
// Input: (N, C, H, W) or (C, H, W) or (H, W)
// Output: resized to target size or scaled by scale_factor

inline Tensor interpolate(const Tensor& input,
                           std::vector<int64_t> size = {},
                           std::vector<double> scale_factor = {},
                           const std::string& mode = "nearest",
                           bool align_corners = false) {
    const int64_t ndim = input.dim();
    PT_CHECK_MSG(ndim >= 2, "interpolate: input must have at least 2 dimensions");
    PT_CHECK_MSG(mode == "nearest" || mode == "bilinear",
                 "interpolate: unsupported mode. Use 'nearest' or 'bilinear'");
    PT_CHECK_MSG(!(align_corners && mode == "nearest"),
                 "interpolate: align_corners can only be set with mode='bilinear'");

    const int64_t in_h = input.size(ndim - 2), in_w = input.size(ndim - 1);
    int64_t out_h, out_w;
    double sf_h = 0.0, sf_w = 0.0;   // user-given scale factors (0: derive from the sizes)
    if (!size.empty()) {
        PT_CHECK(size.size() == 2);
        out_h = size[0];
        out_w = size[1];
    } else {
        PT_CHECK_MSG(!scale_factor.empty(), "interpolate: either size or scale_factor must be provided");
        PT_CHECK(scale_factor.size() == 1 || scale_factor.size() == 2);
        sf_h = scale_factor[0];
        sf_w = scale_factor.back();
        PT_CHECK_MSG(sf_h > 0.0 && sf_w > 0.0, "interpolate: scale_factor must be positive");
        out_h = static_cast<int64_t>(std::floor(in_h * sf_h));
        out_w = static_cast<int64_t>(std::floor(in_w * sf_w));
    }
    PT_CHECK_MSG(in_h > 0 && in_w > 0 && out_h > 0 && out_w > 0,
                 "interpolate: input and output spatial sizes must be positive");

    // Two source positions and the weight of the second one per output position.
    struct Axis { std::vector<int64_t> i0, i1; std::vector<double> w1; };
    auto make_axis = [&](int64_t in, int64_t out, double sf) {
        Axis a;
        a.i0.resize(out); a.i1.resize(out); a.w1.assign(out, 0.0);
        for (int64_t o = 0; o < out; ++o) {
            if (mode == "nearest") {
                const float sc = sf > 0.0 ? static_cast<float>(1.0 / sf)
                                          : static_cast<float>(in) / static_cast<float>(out);
                int64_t i = in == out ? o : (out == 2 * in ? o / 2
                                : static_cast<int64_t>(std::floor(static_cast<float>(o) * sc)));
                a.i0[o] = a.i1[o] = std::min(i, in - 1);
                continue;
            }
            double s;
            if (align_corners) {
                s = out > 1 ? static_cast<double>(o) * (in - 1) / (out - 1) : 0.0;
            } else {
                const double sc = sf > 0.0 ? 1.0 / sf : static_cast<double>(in) / out;
                s = (o + 0.5) * sc - 0.5;
            }
            if (s < 0.0) s = 0.0;
            a.i0[o] = std::min(static_cast<int64_t>(std::floor(s)), in - 1);
            a.i1[o] = std::min(a.i0[o] + 1, in - 1);
            a.w1[o] = std::min(std::max(s - static_cast<double>(a.i0[o]), 0.0), 1.0);
        }
        return a;
    };
    const Axis ah = make_axis(in_h, out_h, sf_h);
    const Axis aw = make_axis(in_w, out_w, sf_w);

    return on_host(input, [&](const Tensor& x) {
        Tensor inp = x.is_contiguous() ? x : x.contiguous();
        std::vector<int64_t> out_shape = x.sizes().vec();
        out_shape[ndim - 2] = out_h;
        out_shape[ndim - 1] = out_w;
        int64_t outer = 1;
        for (int64_t d = 0; d < ndim - 2; ++d) outer *= x.size(d);
        Tensor result = at::empty(out_shape, at::TensorOptions().dtype(x.dtype()));
        const bool grad = torch::autograd::compute_requires_grad(x);
        const bool bilinear = mode == "bilinear";
        std::vector<int64_t> out_idx, in_idx;
        std::vector<float> w;

        PT_DISPATCH_FLOATING_TYPES(x.dtype(), "interpolate", [&] {
            const scalar_t* src = inp.data_ptr<scalar_t>();
            scalar_t* dst = result.mutable_data_ptr<scalar_t>();
            for (int64_t o = 0; o < outer; ++o) {
                const int64_t ib = o * in_h * in_w, ob = o * out_h * out_w;
                for (int64_t oh = 0; oh < out_h; ++oh) {
                    const int64_t r0 = ib + ah.i0[oh] * in_w, r1 = ib + ah.i1[oh] * in_w;
                    const double dh = ah.w1[oh];
                    for (int64_t ow = 0; ow < out_w; ++ow) {
                        const int64_t oi = ob + oh * out_w + ow;
                        const int64_t c0 = aw.i0[ow], c1 = aw.i1[ow];
                        if (!bilinear) {
                            dst[oi] = src[r0 + c0];
                            if (grad) { out_idx.push_back(oi); in_idx.push_back(r0 + c0); }
                            continue;
                        }
                        const double dw = aw.w1[ow];
                        const int64_t ii[4] = {r0 + c0, r0 + c1, r1 + c0, r1 + c1};
                        const double ww[4] = {(1.0 - dh) * (1.0 - dw), (1.0 - dh) * dw,
                                              dh * (1.0 - dw), dh * dw};
                        double v = 0.0;
                        for (int k = 0; k < 4; ++k) {
                            v += ww[k] * static_cast<double>(src[ii[k]]);
                            if (grad) {
                                out_idx.push_back(oi);
                                in_idx.push_back(ii[k]);
                                w.push_back(static_cast<float>(ww[k]));
                            }
                        }
                        dst[oi] = static_cast<scalar_t>(v);
                    }
                }
            }
        });
        return nn::detail::attach_linear_map(result, x, std::move(out_idx), std::move(in_idx), std::move(w));
    });
}

// ============================================================================
// Normalize — L_p normalization along a dimension
// ============================================================================

inline Tensor normalize(const Tensor& input, double p = 2.0, int64_t dim = 1, double eps = 1e-12) {
    namespace ag = torch::autograd;
    Tensor norm_val = ag::norm_autograd(input, at::Scalar(p), nn::detail::wrap_dim(dim, input.dim()),
                                        /*keepdim=*/true);
    // Clamp to avoid division by zero
    Tensor denom = ag::clamp_autograd(norm_val, at::Scalar(eps),
                                      at::Scalar(std::numeric_limits<double>::infinity()));
    return ag::div_autograd(input, denom);
}

// ============================================================================
// Cosine Similarity — pairwise cosine similarity along a dimension
// ============================================================================

inline Tensor cosine_similarity(const Tensor& x1, const Tensor& x2, int64_t dim = 1, double eps = 1e-8) {
    // Each norm is clamped on its own (PyTorch semantics), not the product of the norms.
    namespace ag = torch::autograd;
    const int64_t nd = std::max(x1.dim(), x2.dim());
    const int64_t d = nn::detail::wrap_dim(dim, nd) - nd;   // negative: valid for both ranks
    PT_CHECK_MSG(-d <= x1.dim() && -d <= x2.dim(), "cosine_similarity: dim is missing in one of the inputs");
    // The clamp only changes the value: PyTorch differentiates the norm even where
    // eps replaced it.
    auto unit = [&](const Tensor& x) {
        Tensor n = ag::norm_autograd(x, at::Scalar(2.0), x.dim() + d, /*keepdim=*/true);
        Tensor raw = n.detach();
        Tensor lift = raw.clamp_min(at::Scalar(eps)).sub(raw);
        return ag::div_autograd(x, ag::add_autograd(n, lift));
    };
    Tensor prod = ag::mul_autograd(unit(x1), unit(x2));
    return ag::sum_autograd(prod, nd + d, /*keepdim=*/false);
}

// ============================================================================
// Pairwise Distance — Euclidean (or Lp) distance between pairs
// ============================================================================

inline Tensor pairwise_distance(const Tensor& x1, const Tensor& x2, double p = 2.0, double eps = 1e-6, bool keepdim = false) {
    // ||x1 - x2 + eps||_p over the last dimension (eps used to be ignored)
    namespace ag = torch::autograd;
    Tensor diff = ag::add_scalar_autograd(ag::sub_autograd(x1, x2), at::Scalar(eps));
    return ag::norm_autograd(diff, at::Scalar(p), diff.dim() - 1, keepdim);
}

// ============================================================================
// Grid Sample — bilinear sampling from a grid of coordinates
// ============================================================================

inline Tensor grid_sample(const Tensor& input, const Tensor& grid,
                          const std::string& mode = "bilinear",
                          const std::string& padding_mode = "zeros",
                          bool align_corners = false) {
    PT_CHECK_MSG(input.dim() == 4, "grid_sample: input must be 4D (N,C,H,W)");
    PT_CHECK_MSG(grid.dim() == 4, "grid_sample: grid must be 4D (N,H_out,W_out,2)");
    PT_CHECK_MSG(grid.size(3) == 2, "grid_sample: last dim of grid must be 2");
    PT_CHECK_MSG(input.size(0) == grid.size(0), "grid_sample: batch size must match");
    PT_CHECK_MSG(input.dtype() == grid.dtype(), "grid_sample: input and grid must have the same dtype");
    PT_CHECK_MSG(input.size(2) > 0 && input.size(3) > 0, "grid_sample: input spatial size must be positive");
    PT_CHECK_MSG(mode == "bilinear" || mode == "nearest",
                 "grid_sample: unsupported mode. Use 'bilinear' or 'nearest'");
    PT_CHECK_MSG(padding_mode == "zeros" || padding_mode == "border" || padding_mode == "reflection",
                 "grid_sample: unsupported padding_mode. Use 'zeros', 'border' or 'reflection'");

    const c10::Device host(c10::DeviceType::CPU);
    Tensor x = nn::detail::to_device_autograd(input, host);
    Tensor g = nn::detail::to_device_autograd(grid, host);
    auto fn = std::make_shared<GridSampleBackward>();
    fn->input_ = x.detach().contiguous();
    fn->grid_ = g.detach().contiguous();
    fn->bilinear_ = mode == "bilinear";
    fn->pad_ = padding_mode == "zeros" ? 0 : (padding_mode == "border" ? 1 : 2);
    fn->align_corners_ = align_corners;

    Tensor output = at::zeros({x.size(0), x.size(1), g.size(1), g.size(2)},
                              at::TensorOptions().dtype(x.dtype()));
    fn->run(&output, nullptr, nullptr, nullptr);
    if (torch::autograd::compute_requires_grad(x) || torch::autograd::compute_requires_grad(g)) {
        fn->add_input_metadata(x);
        fn->add_input_metadata(g);
        torch::autograd::set_grad_fn(output, fn);
        output.set_requires_grad(true);
    }
    return nn::detail::to_device_autograd(output, input.device());
}

// ============================================================================
// Affine Grid — generate sampling grid from affine transformation matrix
// ============================================================================

inline Tensor affine_grid(const Tensor& theta, const std::vector<int64_t>& size, bool align_corners = false) {
    namespace ag = torch::autograd;
    PT_CHECK_MSG(theta.dim() == 3 && theta.size(1) == 2 && theta.size(2) == 3,
        "affine_grid: theta must be Nx2x3");
    PT_CHECK_MSG(size.size() == 4, "affine_grid: size must be (N,C,H,W)");
    const int64_t N = size[0], H = size[2], W = size[3];
    PT_CHECK_MSG(theta.size(0) == N, "affine_grid: theta batch must match size[0]");
    PT_CHECK_MSG(H > 0 && W > 0, "affine_grid: H and W must be positive");

    return on_host(theta, [&](const Tensor& th) {
        // grid = base [N, H*W, 3] @ theta^T [N, 3, 2]; base rows are (x, y, 1)
        Tensor base = at::empty({N, H * W, 3}, at::TensorOptions().dtype(th.dtype()));
        PT_DISPATCH_FLOATING_TYPES(th.dtype(), "affine_grid", [&] {
            scalar_t* b = base.mutable_data_ptr<scalar_t>();
            auto coord = [&](int64_t i, int64_t n) -> scalar_t {
                if (align_corners) return n > 1 ? static_cast<scalar_t>(2.0 * i / (n - 1) - 1.0) : scalar_t(0);
                return static_cast<scalar_t>((2.0 * i + 1.0) / n - 1.0);
            };
            for (int64_t n = 0; n < N; ++n)
                for (int64_t h = 0; h < H; ++h)
                    for (int64_t w = 0; w < W; ++w) {
                        *b++ = coord(w, W);
                        *b++ = coord(h, H);
                        *b++ = scalar_t(1);
                    }
        });
        Tensor tt = ag::transpose_autograd(th, 1, 2);
        tt = ag::reshape_autograd(tt, tt.sizes().vec());
        return ag::reshape_autograd(ag::bmm_autograd(base, tt), {N, H, W, 2});
    });
}

// ============================================================================
// scaled_dot_product_attention — thin wrapper around at::scaled_dot_product_attention.
// On CUDA-compiled builds with head_dim in {64,128}, delegates to FlashAttention.
// CPU (and any other head_dim): explicit softmax(QK^T / sqrt(d))V reference impl.
// Q/K/V shape: [B, N, H, D].
// ============================================================================
inline at::Tensor scaled_dot_product_attention(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& attn_mask = at::Tensor(),
    float dropout_p = 0.0f,
    bool is_causal = false,
    float scale = -1.0f)
{
    namespace ag = torch::autograd;
    const bool grad = ag::compute_requires_grad(query) || ag::compute_requires_grad(key) ||
                      ag::compute_requires_grad(value);
    if (!grad) {
        return at::scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale);
    }
    // The differentiable path runs on the host (graph-preserving device copies).
    const c10::Device host(c10::DeviceType::CPU);
    Tensor y = ag::scaled_dot_product_attention_autograd(
        nn::detail::to_device_autograd(query, host), nn::detail::to_device_autograd(key, host),
        nn::detail::to_device_autograd(value, host), nn::detail::copy_to_device(attn_mask, host),
        dropout_p, is_causal, scale);
    return nn::detail::to_device_autograd(y, query.device());
}

} // namespace functional

// Namespace alias for convenience
namespace F = functional;

} // namespace nn
} // namespace torch
