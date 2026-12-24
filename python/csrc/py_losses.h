#pragma once
// ============================================================================
// PromeTorch Python bindings — differentiable loss functions (python/csrc only)
// ----------------------------------------------------------------------------
// Shared by prometorch.nn.functional.* and the prometorch.nn.*Loss modules
// (audit A07).  The C++ MSELoss/L1Loss/BCELoss/NLLLoss modules compute the value
// with raw float loops and attach no grad_fn, and CrossEntropyLoss reads int64
// class indices as float32 bits (target 2 -> class 0); from Python the training
// loop therefore either silently did not learn or learned the wrong classes.
// These implementations are graph compositions of autograd-aware ops.
// C++17 only.
// ============================================================================

#include <pybind11/pybind11.h>

#include <string>

#include "aten/src/ATen/ATen.h"
#include "torch/nn/nn.h"
#include "torch/csrc/autograd/autograd.h"

#include "py_ops.h"

namespace pyloss {

namespace py = pybind11;
namespace ag = torch::autograd;

inline std::string reduction_str(py::object r) {
    if (py::isinstance<py::str>(r)) return r.cast<std::string>();
    auto e = r.cast<torch::nn::Reduction>();
    if (e == torch::nn::Reduction::Sum) return "sum";
    if (e == torch::nn::Reduction::None) return "none";
    return "mean";
}

inline at::Tensor reduce_loss(const at::Tensor& per_elem, const std::string& reduction) {
    if (reduction == "mean") return pyops::mean(per_elem);
    if (reduction == "sum") return pyops::sum(per_elem);
    if (reduction == "none") return per_elem;
    throw py::value_error("reduction must be 'none' | 'mean' | 'sum', got '" + reduction + "'");
}

inline at::Tensor opt_tensor(py::object o) { return o.is_none() ? at::Tensor() : o.cast<at::Tensor>(); }

inline at::Tensor mse(const at::Tensor& input, const at::Tensor& target, const std::string& reduction) {
    at::Tensor diff = ag::sub_autograd(input, target);
    return reduce_loss(ag::mul_autograd(diff, diff), reduction);
}

inline at::Tensor l1(const at::Tensor& input, const at::Tensor& target, const std::string& reduction) {
    return reduce_loss(ag::abs_autograd(ag::sub_autograd(input, target)), reduction);
}

inline at::Tensor bce(const at::Tensor& input, const at::Tensor& target, const at::Tensor& weight,
                      const std::string& reduction) {
    // -[t*log(x) + (1-t)*log(1-x)], log argument clamped to >= 1e-12
    pyops::require_floating(input, "binary_cross_entropy");
    at::Tensor one_m_x = ag::rsub_scalar_autograd(at::Scalar(1.0), input);
    at::Tensor lx = ag::log_autograd(pyops::clamp(input, py::float_(1e-12), py::none()));
    at::Tensor l1x = ag::log_autograd(pyops::clamp(one_m_x, py::float_(1e-12), py::none()));
    at::Tensor term1 = ag::mul_autograd(target, lx);
    at::Tensor term2 = ag::mul_autograd(ag::rsub_scalar_autograd(at::Scalar(1.0), target), l1x);
    at::Tensor per = ag::neg_autograd(ag::add_autograd(term1, term2));
    if (weight.defined()) per = ag::mul_autograd(per, weight);
    return reduce_loss(per, reduction);
}

inline void check_class_target(const at::Tensor& input, const at::Tensor& target, const char* op) {
    if (input.dim() != 2) throw py::value_error(std::string(op) + ": only (N, C) input is supported by the Python binding");
    if (target.dtype() != c10::ScalarType::Long) {
        throw py::type_error(std::string(op) + ": target must be an int64 tensor of class indices (got " +
                             c10::toString(target.dtype()) + ")");
    }
    if (target.dim() != 1 || target.size(0) != input.size(0)) {
        throw py::value_error(std::string(op) + ": target must have shape (N,)");
    }
}

// per-sample weights: class weight (or 1), 0 for ignore_index; validates indices
inline at::Tensor class_sample_weights(const at::Tensor& input, const at::Tensor& target,
                                       const at::Tensor& weight, int64_t ignore_index, const char* op) {
    torch::autograd::NoGradGuard ng;
    const int64_t n = input.size(0), C = input.size(1);
    at::Tensor tgt = target.contiguous();
    at::Tensor w = torch::ones({n}, at::TensorOptions().dtype(c10::ScalarType::Double));
    double* wd = w.mutable_data_ptr<double>();
    const int64_t* td = tgt.data_ptr<int64_t>();
    at::Tensor cw;
    if (weight.defined()) {
        if (weight.dim() != 1 || weight.size(0) != C) {
            throw py::value_error(std::string(op) + ": weight must be a 1-D tensor with one entry per class");
        }
        cw = weight.contiguous().to(c10::ScalarType::Double).contiguous();
    }
    const double* cwd = cw.defined() ? cw.data_ptr<double>() : nullptr;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c = td[i];
        if (c == ignore_index) { wd[i] = 0.0; continue; }
        if (c < 0 || c >= C) {
            throw py::index_error(std::string(op) + ": target " + std::to_string(c) + " is out of bounds for " +
                                  std::to_string(C) + " classes");
        }
        wd[i] = cwd ? cwd[c] : 1.0;
    }
    return w.to(input.dtype());
}

// gather index for class losses; ignored rows point at class 0 (their weight is 0)
inline at::Tensor class_index(const at::Tensor& target, int64_t ignore_index) {
    torch::autograd::NoGradGuard ng;
    at::Tensor t = target.contiguous();
    at::Tensor zero = at::zeros(t.sizes().vec(), at::TensorOptions().dtype(c10::ScalarType::Long));
    at::Tensor safe = at::native::where(t.eq(at::Scalar(ignore_index)), zero, t);
    return safe.unsqueeze(1).contiguous();
}

inline at::Tensor weighted_class_loss(const at::Tensor& per, const at::Tensor& w, const std::string& reduction) {
    at::Tensor weighted = ag::mul_autograd(per, w);
    if (reduction == "mean") {
        // PyTorch: sum(w_i * l_i) / sum(w_i)   (ignored samples carry w_i = 0)
        at::Tensor wsum;
        {
            torch::autograd::NoGradGuard ng;
            wsum = at::native::sum(w);
        }
        return ag::div_autograd(pyops::sum(weighted), wsum);
    }
    return reduce_loss(weighted, reduction);
}

inline at::Tensor nll(const at::Tensor& input, const at::Tensor& target, const at::Tensor& weight,
                      int64_t ignore_index, const std::string& reduction) {
    check_class_target(input, target, "nll_loss");
    at::Tensor w = class_sample_weights(input, target, weight, ignore_index, "nll_loss");
    at::Tensor per = ag::neg_autograd(ag::squeeze_autograd(pyops::gather(input, 1, class_index(target, ignore_index)), 1));
    return weighted_class_loss(per, w, reduction);
}

inline at::Tensor cross_entropy(const at::Tensor& input, const at::Tensor& target, const at::Tensor& weight,
                                int64_t ignore_index, const std::string& reduction, double label_smoothing) {
    if (label_smoothing < 0.0 || label_smoothing > 1.0) throw py::value_error("label_smoothing must be in [0, 1]");
    check_class_target(input, target, "cross_entropy");
    at::Tensor logp = pyops::log_softmax(input, 1);
    at::Tensor w = class_sample_weights(input, target, weight, ignore_index, "cross_entropy");
    at::Tensor per = ag::neg_autograd(ag::squeeze_autograd(pyops::gather(logp, 1, class_index(target, ignore_index)), 1));
    if (label_smoothing > 0.0) {
        if (weight.defined()) {
            throw std::runtime_error("cross_entropy: label_smoothing together with class weight is not supported by the Python binding");
        }
        at::Tensor smooth = ag::neg_autograd(pyops::mean(logp, 1, false));   // mean_c(-log p_c)
        per = ag::add_autograd(ag::mul_scalar_autograd(per, at::Scalar(1.0 - label_smoothing)),
                               ag::mul_scalar_autograd(smooth, at::Scalar(label_smoothing)));
    }
    return weighted_class_loss(per, w, reduction);
}

// nn.*Loss modules keep their C++ base (isinstance(m, nn.Module), module
// bookkeeping) but forward through the differentiable implementations above.
struct MSELoss : public torch::nn::MSELoss {
    std::string red;
    explicit MSELoss(std::string r) : torch::nn::MSELoss(), red(std::move(r)) {}
};
struct L1Loss : public torch::nn::L1Loss {
    std::string red;
    explicit L1Loss(std::string r) : torch::nn::L1Loss(), red(std::move(r)) {}
};
struct BCELoss : public torch::nn::BCELoss {
    std::string red;
    at::Tensor weight;
    BCELoss(std::string r, at::Tensor w) : torch::nn::BCELoss(), red(std::move(r)), weight(std::move(w)) {}
};
struct NLLLoss : public torch::nn::NLLLoss {
    std::string red;
    int64_t ignore_index;
    at::Tensor weight;
    NLLLoss(std::string r, int64_t ii, at::Tensor w)
        : torch::nn::NLLLoss(), red(std::move(r)), ignore_index(ii), weight(std::move(w)) {}
};
struct CrossEntropyLoss : public torch::nn::CrossEntropyLoss {
    std::string red;
    int64_t ignore_index;
    double label_smoothing;
    at::Tensor weight;
    CrossEntropyLoss(std::string r, int64_t ii, double ls, at::Tensor w)
        : torch::nn::CrossEntropyLoss(), red(std::move(r)), ignore_index(ii), label_smoothing(ls), weight(std::move(w)) {}
};

}  // namespace pyloss
