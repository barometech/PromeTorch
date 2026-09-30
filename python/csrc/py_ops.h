#pragma once
// ============================================================================
// PromeTorch Python bindings — autograd-aware op layer (python/csrc only)
// ----------------------------------------------------------------------------
// Every Python-visible op (Tensor method, prometorch.* free function,
// prometorch.nn.functional.*) goes through this layer so that the three forms
//   x + y   /   x.add(y)   /   prometorch.add(x, y)
// build the SAME autograd graph (audit A07, PT-AUDIT-A07-001).  Previously the
// methods and free functions called raw at::Tensor members / at::native ops:
// no grad_fn was attached, native view ops copied requires_grad=True onto a
// disconnected tensor, and loss.backward() silently left upstream parameters
// without gradients.
//
// Rules of this layer:
//   * use the existing torch::autograd::*_autograd wrappers where they exist;
//   * otherwise attach the existing backward node (ShapeBackward.h,
//     ReduceBackward.h, MathBackward.h) exactly like autograd.h does;
//   * never attach a node when the native op returned `self` itself (that would
//     overwrite self's grad_fn and create a cycle);
//   * kernels that are float32-only (raw float loops) get an explicit dtype
//     check instead of reinterpreting other dtypes' bytes;
//   * ops without a derivative refuse explicitly when a graph is requested.
// C++17 only (GCC / MSVC / LCC).
// ============================================================================

#include <pybind11/pybind11.h>

#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/native/cpu/IndexOps.h"
#include "torch/csrc/autograd/autograd.h"
#include "py_fp.h"

namespace pyops {

namespace py = pybind11;
namespace ag = torch::autograd;
using at::Scalar;
using at::Tensor;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
inline bool records_grad(const Tensor& t) { return ag::compute_requires_grad(t); }

inline bool same_impl(const Tensor& a, const Tensor& b) {
    return a.defined() && b.defined() &&
           a.unsafeGetTensorImpl() == b.unsafeGetTensorImpl();
}

inline std::string dtype_name(const Tensor& t) { return c10::toString(t.dtype()); }

inline int64_t wrap_dim(int64_t dim, int64_t ndim, const char* op) {
    const int64_t n = ndim > 0 ? ndim : 1;  // 0-d tensors accept dim 0 / -1
    if (dim < -n || dim >= n) {
        throw py::index_error(std::string(op) + ": dimension out of range (expected to be in range of [" +
                              std::to_string(-n) + ", " + std::to_string(n - 1) + "], but got " +
                              std::to_string(dim) + ")");
    }
    return dim < 0 ? dim + n : dim;
}

inline void require_dtype(const Tensor& t, c10::ScalarType st, const char* op) {
    if (t.dtype() != st) {
        throw py::type_error(std::string(op) + ": only " + c10::toString(st) +
                             " tensors are supported by this kernel (got " + dtype_name(t) + ")");
    }
}

inline void require_floating(const Tensor& t, const char* op) {
    if (!c10::isFloatingType(t.dtype())) {
        throw py::type_error(std::string(op) + ": expected a floating point tensor (got " + dtype_name(t) + ")");
    }
}

// Backward nodes in ShapeBackward.h / ReduceBackward.h build their gradient in
// at::zeros(...) (float32).  For other dtypes the gradient would silently come
// back as float32 or fail inside backward; refuse up front instead.
inline void require_f32_for_grad(const Tensor& t, const char* op) {
    if (records_grad(t) && t.dtype() != c10::ScalarType::Float) {
        throw py::type_error(std::string(op) + ": autograd for this op supports float32 tensors only (got " +
                             dtype_name(t) + "); use .float() or run it under prometorch.no_grad()");
    }
}

inline void refuse_grad(const Tensor& t, const char* op) {
    if (records_grad(t)) {
        throw std::runtime_error(std::string(op) +
                                 ": this operation has no autograd support; the result would silently "
                                 "lose its gradient. Detach the input or wrap the call in prometorch.no_grad()");
    }
}

// Native view ops copy requires_grad=True from their input.  When no graph is
// recorded (no_grad or input without grad) the copied flag would turn the
// result into a disconnected pseudo-leaf; clear it.
inline Tensor strip_stray_flag(const Tensor& self, Tensor result) {
    if (!same_impl(self, result) && result.defined() && result.requires_grad() && !records_grad(self)) {
        result.set_requires_grad(false);
    }
    return result;
}

template <class NodeT, class... Saved>
inline Tensor attach(const Tensor& self, Tensor result, Saved&&... saved) {
    if (same_impl(self, result)) return result;  // op was a no-op: keep self's graph untouched
    if (records_grad(self)) {
        auto fn = ag::NodePool<NodeT>::make_shared(std::forward<Saved>(saved)...);
        fn->add_input_metadata(self);
        ag::set_grad_fn(result, fn);
        result.set_requires_grad(true);
        return result;
    }
    return strip_stray_flag(self, std::move(result));
}

// ---------------------------------------------------------------------------
// binding-local backward nodes
// ---------------------------------------------------------------------------
// The C++ MaxBackward/MinBackward/ClampBackward build their masks with
// Tensor::to(dtype) on a Bool tensor, which the ATen dispatcher rejects
// ("Unsupported dtype: Bool"), so backward() through max()/min()/clamp() always
// threw.  These nodes build the same gradients with native where() on the
// Bool condition (no Bool->float cast) and keep the input dtype.
inline Tensor zeros_like_dtype(const Tensor& like) {
    return at::zeros(like.sizes().vec(), at::TensorOptions().dtype(like.dtype()));
}

// Full-reduction max/min: gradient split evenly between tied extrema (PyTorch
// semantics for the dim-less overload).  `weights_` = mask / count, in input dtype.
struct PyExtremumAllBackward : public ag::Node {
    Tensor weights_;
    explicit PyExtremumAllBackward(Tensor weights) : weights_(std::move(weights)) {}
    void release_saved_tensors() override { weights_ = Tensor(); }
    ag::variable_list apply(ag::variable_list&& grads) override {
        auto& g = grads[0];
        if (!g.defined()) return {Tensor()};
        return {weights_.mul(Scalar(g.item().toDouble()))};
    }
    std::string name() const override { return "PyExtremumAllBackward"; }
};

// clamp: gradient passes where lo <= x <= hi (inclusive bounds, PyTorch semantics).
struct PyClampBackward : public ag::Node {
    Tensor x_;
    double lo_, hi_;
    PyClampBackward(Tensor x, double lo, double hi) : x_(std::move(x)), lo_(lo), hi_(hi) {}
    void release_saved_tensors() override { x_ = Tensor(); }
    ag::variable_list apply(ag::variable_list&& grads) override {
        auto& g = grads[0];
        if (!g.defined()) return {Tensor()};
        Tensor z = zeros_like_dtype(g);
        Tensor inside = at::native::where(x_.gt(Scalar(hi_)), z, g);
        return {at::native::where(x_.lt(Scalar(lo_)), z, inside)};
    }
    std::string name() const override { return "PyClampBackward"; }
};

template <class NodeT, class... Args>
inline Tensor attach_local(const Tensor& self, Tensor result, Args&&... args) {
    if (same_impl(self, result)) return result;
    if (records_grad(self)) {
        std::shared_ptr<ag::Node> fn = std::make_shared<NodeT>(std::forward<Args>(args)...);
        fn->add_input_metadata(self);
        ag::set_grad_fn(result, fn);
        result.set_requires_grad(true);
        return result;
    }
    return strip_stray_flag(self, std::move(result));
}

// ---------------------------------------------------------------------------
// elementwise / binary
// ---------------------------------------------------------------------------
inline Tensor add(const Tensor& a, const Tensor& b, double alpha = 1.0) { return ag::add_autograd(a, b, Scalar(alpha)); }
inline Tensor sub(const Tensor& a, const Tensor& b, double alpha = 1.0) { return ag::sub_autograd(a, b, Scalar(alpha)); }
inline Tensor add_s(const Tensor& a, double s) { return ag::add_scalar_autograd(a, Scalar(s)); }
inline Tensor sub_s(const Tensor& a, double s) { return ag::sub_scalar_autograd(a, Scalar(s)); }
inline Tensor mul(const Tensor& a, const Tensor& b) { return ag::mul_autograd(a, b); }
inline Tensor mul_s(const Tensor& a, double s) { return ag::mul_scalar_autograd(a, Scalar(s)); }
inline Tensor div(const Tensor& a, const Tensor& b) { return ag::div_autograd(a, b); }
inline Tensor div_s(const Tensor& a, double s) { return ag::div_scalar_autograd(a, Scalar(s)); }
inline Tensor pow_t(const Tensor& a, const Tensor& e) { return ag::pow_autograd(a, e); }
inline Tensor pow_s(const Tensor& a, double e) { return ag::pow_autograd(a, Scalar(e)); }

// ---------------------------------------------------------------------------
// shape / view ops
// ---------------------------------------------------------------------------
inline Tensor view(const Tensor& self, const std::vector<int64_t>& sizes) {
    return strip_stray_flag(self, ag::view_autograd(self, sizes));
}

inline Tensor reshape(const Tensor& self, const std::vector<int64_t>& sizes) {
    return strip_stray_flag(self, ag::reshape_autograd(self, sizes));
}

inline Tensor flatten(const Tensor& self, int64_t start_dim, int64_t end_dim) {
    if (self.dim() == 0) return reshape(self, {1});
    const int64_t nd = self.dim();
    int64_t s = wrap_dim(start_dim, nd, "flatten");
    int64_t e = wrap_dim(end_dim, nd, "flatten");
    if (s > e) throw py::value_error("flatten() has invalid args: start_dim cannot come after end_dim");
    if (s == e) return self;
    std::vector<int64_t> shape;
    for (int64_t i = 0; i < s; ++i) shape.push_back(self.size(i));
    int64_t prod = 1;
    for (int64_t i = s; i <= e; ++i) prod *= self.size(i);
    shape.push_back(prod);
    for (int64_t i = e + 1; i < nd; ++i) shape.push_back(self.size(i));
    return reshape(self, shape);
}

inline Tensor squeeze(const Tensor& self) {
    bool any = false;
    for (int64_t i = 0; i < self.dim(); ++i) any = any || self.size(i) == 1;
    if (!any) return self;
    return strip_stray_flag(self, ag::squeeze_autograd(self));
}

inline Tensor squeeze(const Tensor& self, int64_t dim) {
    if (self.dim() == 0) return self;
    int64_t d = wrap_dim(dim, self.dim(), "squeeze");
    if (self.size(d) != 1) return self;  // no-op (PyTorch semantics); never re-wire self
    return strip_stray_flag(self, ag::squeeze_autograd(self, d));
}

inline Tensor unsqueeze(const Tensor& self, int64_t dim) {
    int64_t d = wrap_dim(dim, self.dim() + 1, "unsqueeze");
    return strip_stray_flag(self, ag::unsqueeze_autograd(self, d));
}

inline Tensor transpose(const Tensor& self, int64_t d0, int64_t d1) {
    if (self.dim() < 2) {
        wrap_dim(d0, self.dim(), "transpose");
        wrap_dim(d1, self.dim(), "transpose");
        return self;
    }
    int64_t a = wrap_dim(d0, self.dim(), "transpose");
    int64_t b = wrap_dim(d1, self.dim(), "transpose");
    if (a == b) return self;
    return strip_stray_flag(self, ag::transpose_autograd(self, a, b));
}

inline Tensor t(const Tensor& self) {
    if (self.dim() > 2) throw py::value_error("t() expects a tensor with <= 2 dimensions");
    if (self.dim() < 2) return self;
    return strip_stray_flag(self, ag::t_autograd(self));
}

inline Tensor permute(const Tensor& self, const std::vector<int64_t>& dims) {
    if (static_cast<int64_t>(dims.size()) != self.dim()) {
        throw py::value_error("permute: number of dims doesn't match the tensor dimension");
    }
    std::vector<int64_t> nd(dims.size());
    std::vector<bool> seen(dims.size(), false);
    for (size_t i = 0; i < dims.size(); ++i) {
        nd[i] = wrap_dim(dims[i], self.dim(), "permute");
        if (seen[static_cast<size_t>(nd[i])]) throw py::value_error("permute: repeated dim");
        seen[static_cast<size_t>(nd[i])] = true;
    }
    Tensor r = at::native::permute(self, nd);
    return attach<ag::PermuteBackward>(self, r, c10::IntArrayRef(nd));
}

inline Tensor expand(const Tensor& self, const std::vector<int64_t>& sizes) {
    Tensor r = at::native::expand(self, sizes);
    return attach<ag::ExpandBackward>(self, r, self.sizes());
}

inline Tensor repeat(const Tensor& self, const std::vector<int64_t>& repeats) {
    for (int64_t r : repeats) {
        if (r < 0) throw py::value_error("repeat: repeats must be non-negative");
    }
    Tensor r = at::native::repeat(self, repeats);
    return attach<ag::RepeatBackward>(self, r, self.sizes(), c10::IntArrayRef(repeats));
}

inline Tensor clone(const Tensor& self) {
    Tensor r = at::native::clone(self);
    return attach<ag::CloneBackward>(self, r);
}

inline Tensor contiguous(const Tensor& self) {
    if (self.is_contiguous()) return self;
    Tensor r = at::native::contiguous(self);
    return attach<ag::ContiguousBackward>(self, r);
}

inline Tensor detach(const Tensor& self) { return at::native::detach(self); }

inline Tensor select(const Tensor& self, int64_t dim, int64_t index) {
    if (self.dim() == 0) throw py::index_error("invalid index of a 0-dim tensor");
    int64_t d = wrap_dim(dim, self.dim(), "select");
    const int64_t n = self.size(d);
    if (index < -n || index >= n) {
        throw py::index_error("index " + std::to_string(index) + " is out of bounds for dimension " +
                              std::to_string(d) + " with size " + std::to_string(n));
    }
    if (index < 0) index += n;
    require_f32_for_grad(self, "select/indexing");
    return strip_stray_flag(self, ag::select_autograd(self, d, index));
}

inline Tensor narrow(const Tensor& self, int64_t dim, int64_t start, int64_t length) {
    int64_t d = wrap_dim(dim, self.dim(), "narrow");
    const int64_t n = self.size(d);
    if (start < 0) start += n;
    if (start < 0 || length < 0 || start + length > n) {
        throw py::index_error("narrow: start (" + std::to_string(start) + ") + length (" +
                              std::to_string(length) + ") exceeds dimension size (" + std::to_string(n) + ")");
    }
    require_f32_for_grad(self, "narrow");
    return strip_stray_flag(self, ag::narrow_autograd(self, d, start, length));
}

// Python slice semantics (step > 0), grad via SliceBackward.
inline Tensor slice(const Tensor& self, int64_t dim, int64_t start, int64_t end, int64_t step) {
    if (self.dim() == 0) throw py::index_error("invalid index of a 0-dim tensor");
    if (step <= 0) throw py::value_error("step must be greater than zero");
    int64_t d = wrap_dim(dim, self.dim(), "slice");
    const int64_t n = self.size(d);
    if (start < 0) start += n;
    if (end < 0) end += n;
    start = std::max<int64_t>(0, std::min<int64_t>(start, n));
    end = std::max<int64_t>(0, std::min<int64_t>(end, n));
    Tensor r = at::native::slice(self, d, start, end, step);
    if (start >= end) return strip_stray_flag(self, r);  // empty slice: no gradient to route
    require_f32_for_grad(self, "slice");
    return attach<ag::SliceBackward>(self, r, self.sizes(), d, start, end, step);
}

inline std::vector<Tensor> split(const Tensor& self, int64_t split_size, int64_t dim) {
    if (split_size <= 0) throw py::value_error("split: split_size must be positive");
    int64_t d = wrap_dim(dim, self.dim(), "split");
    std::vector<Tensor> out;
    const int64_t n = self.size(d);
    for (int64_t s = 0; s < n; s += split_size) out.push_back(narrow(self, d, s, std::min(split_size, n - s)));
    return out;
}

inline std::vector<Tensor> chunk(const Tensor& self, int64_t chunks, int64_t dim) {
    if (chunks <= 0) throw py::value_error("chunk: chunks must be positive");
    int64_t d = wrap_dim(dim, self.dim(), "chunk");
    const int64_t n = self.size(d);
    const int64_t sz = (n + chunks - 1) / chunks;
    if (sz == 0) return {self};
    return split(self, sz, d);
}

inline Tensor cat(const std::vector<Tensor>& ts, int64_t dim) {
    if (ts.empty()) throw py::value_error("cat: expected a non-empty list of tensors");
    int64_t d = wrap_dim(dim, ts[0].dim(), "cat");
    bool any = false;
    for (const auto& t : ts) any = any || records_grad(t);
    if (!any) {
        Tensor r = at::native::cat(ts, d);
        if (r.requires_grad()) r.set_requires_grad(false);
        return r;
    }
    return ag::cat_autograd(ts, d);
}

inline Tensor stack(const std::vector<Tensor>& ts, int64_t dim) {
    if (ts.empty()) throw py::value_error("stack: expected a non-empty list of tensors");
    int64_t d = wrap_dim(dim, ts[0].dim() + 1, "stack");
    std::vector<Tensor> u;
    u.reserve(ts.size());
    for (const auto& t : ts) {
        if (t.sizes() != ts[0].sizes()) throw py::value_error("stack expects each tensor to be equal size");
        u.push_back(unsqueeze(t, d));
    }
    return pyops::cat(u, d);
}

// ---------------------------------------------------------------------------
// reductions
// ---------------------------------------------------------------------------
// Global sum/mean: SumBackward/MeanBackward build their gradient with at::full (float32);
// for other dtypes reduce the flattened tensor along dim 0 instead, whose backward
// (SumDimBackward/MeanDimBackward = expand/div) keeps the input dtype.
inline Tensor sum(const Tensor& self) {
    if (self.dtype() == c10::ScalarType::Float || !records_grad(self)) return ag::sum_autograd(self);
    return ag::sum_autograd(ag::reshape_autograd(self, {-1}), 0, false);
}
inline Tensor sum(const Tensor& self, int64_t dim, bool keepdim) {
    int64_t d = wrap_dim(dim, self.dim(), "sum");
    return ag::sum_autograd(self, d, keepdim);
}
inline Tensor mean(const Tensor& self) {
    require_floating(self, "mean");
    if (self.dtype() == c10::ScalarType::Float || !records_grad(self)) return ag::mean_autograd(self);
    return ag::mean_autograd(ag::reshape_autograd(self, {-1}), 0, false);
}
inline Tensor mean(const Tensor& self, int64_t dim, bool keepdim) {
    require_floating(self, "mean");
    int64_t d = wrap_dim(dim, self.dim(), "mean");
    return ag::mean_autograd(self, d, keepdim);
}

inline Tensor extremum_weights(const Tensor& self, const Tensor& r) {
    // 1/count at every position equal to the extremum, 0 elsewhere (input dtype)
    torch::autograd::NoGradGuard ng;
    Tensor x = self.contiguous();
    Tensor hit = x.eq(Scalar(r.item().toDouble()));
    Tensor ones = at::ones(x.sizes().vec(), at::TensorOptions().dtype(x.dtype()));
    Tensor mask = at::native::where(hit, ones, zeros_like_dtype(x));
    double cnt = at::native::sum(mask).item().toDouble();
    return mask.mul(Scalar(cnt > 0 ? 1.0 / cnt : 0.0));
}
inline Tensor max_all(const Tensor& self) {
    if (self.numel() == 0) throw py::value_error("max(): expected a non-empty tensor");
    Tensor r = at::native::max(self);
    if (!records_grad(self)) return strip_stray_flag(self, r);
    require_floating(self, "max");
    return attach_local<PyExtremumAllBackward>(self, r, extremum_weights(self, r));
}
inline Tensor min_all(const Tensor& self) {
    if (self.numel() == 0) throw py::value_error("min(): expected a non-empty tensor");
    Tensor r = at::native::min(self);
    if (!records_grad(self)) return strip_stray_flag(self, r);
    require_floating(self, "min");
    return attach_local<PyExtremumAllBackward>(self, r, extremum_weights(self, r));
}

inline std::tuple<Tensor, Tensor> max_dim(const Tensor& self, int64_t dim, bool keepdim) {
    int64_t d = wrap_dim(dim, self.dim(), "max");
    if (self.dim() > 0 && self.size(d) == 0) throw py::value_error("max(): reduction dim has size 0");
    require_f32_for_grad(self, "max");
    auto vi = at::native::max(self.contiguous(), d, keepdim);
    Tensor v = std::get<0>(vi), i = std::get<1>(vi);
    v = attach<ag::MaxDimBackward>(self, v, self, i, d, keepdim);
    return std::make_tuple(v, i);
}
inline std::tuple<Tensor, Tensor> min_dim(const Tensor& self, int64_t dim, bool keepdim) {
    int64_t d = wrap_dim(dim, self.dim(), "min");
    if (self.dim() > 0 && self.size(d) == 0) throw py::value_error("min(): reduction dim has size 0");
    require_f32_for_grad(self, "min");
    auto vi = at::native::min(self.contiguous(), d, keepdim);
    Tensor v = std::get<0>(vi), i = std::get<1>(vi);
    v = attach<ag::MinDimBackward>(self, v, self, i, d, keepdim);
    return std::make_tuple(v, i);
}

// var/std as graph compositions of autograd wrappers (exact derivative for any
// reduction layout, no dependence on the scalar-only VarBackward/StdBackward).
inline Tensor var(const Tensor& self, py::object dim, bool unbiased, bool keepdim) {
    require_floating(self, "var");
    if (dim.is_none()) {
        // reduce the flattened tensor along dim 0 (dtype-preserving backward)
        return var(ag::reshape_autograd(self, {-1}), py::int_(0), unbiased, false);
    }
    int64_t d = wrap_dim(dim.cast<int64_t>(), self.dim(), "var");
    const int64_t n = self.size(d);
    Tensor diff = ag::sub_autograd(self, ag::mean_autograd(self, d, /*keepdim=*/true));
    Tensor ss = ag::sum_autograd(ag::mul_autograd(diff, diff), d, keepdim);
    const double denom = static_cast<double>(unbiased ? n - 1 : n);
    return ag::div_scalar_autograd(ss, Scalar(denom));
}
inline Tensor std_(const Tensor& self, py::object dim, bool unbiased, bool keepdim) {
    return ag::sqrt_autograd(var(self, dim, unbiased, keepdim));
}

inline double parse_p(py::object p) {
    if (p.is_none()) return 2.0;
    if (py::isinstance<py::str>(p)) {
        std::string s = p.cast<std::string>();
        if (s == "fro") return 2.0;
        throw py::value_error("norm: unsupported p='" + s + "' (supported: numbers, 'fro', inf, -inf)");
    }
    return p.cast<double>();
}

inline Tensor norm(const Tensor& self, py::object p_obj, py::object dim_obj, bool keepdim) {
    require_floating(self, "norm");
    const double p = parse_p(p_obj);
    if (p == 0.0) throw py::value_error("norm: p=0 (count of non-zeros) is not supported");
    const Tensor& x = self;
    if (dim_obj.is_none()) {
        if (pyfp::is_inf(p)) {  // not std::isinf: folded under -ffast-math (E2K)
            Tensor a = ag::abs_autograd(x);
            return p > 0 ? max_all(a) : min_all(a);
        }
        if (p < 0) throw py::value_error("norm: negative p is only supported as -inf");
        Tensor r = at::native::norm(self.contiguous(), Scalar(p));
        return attach<ag::NormBackward>(self, r, self, r, p);
    }
    int64_t d = wrap_dim(dim_obj.cast<int64_t>(), self.dim(), "norm");
    if (pyfp::is_inf(p) && p < 0) {
        return std::get<0>(min_dim(ag::abs_autograd(x), d, keepdim));
    }
    if (p < 0) throw py::value_error("norm: negative p is only supported as -inf");
    return ag::norm_autograd(contiguous(self), Scalar(p), d, keepdim);
}

inline Tensor cumsum(const Tensor& self, int64_t dim) {
    int64_t d = wrap_dim(dim, self.dim(), "cumsum");
    return ag::cumsum_autograd(self, d);
}

// ---------------------------------------------------------------------------
// softmax family (compositions of autograd wrappers; max shift is a constant)
// ---------------------------------------------------------------------------
inline Tensor softmax(const Tensor& x, int64_t dim) {
    require_floating(x, "softmax");
    int64_t d = wrap_dim(dim, x.dim(), "softmax");
    Tensor m = std::get<0>(at::native::max(x.contiguous(), d, /*keepdim=*/true));
    Tensor e = ag::exp_autograd(ag::sub_autograd(x, m));
    return ag::div_autograd(e, ag::sum_autograd(e, d, /*keepdim=*/true));
}

inline Tensor log_softmax(const Tensor& x, int64_t dim) {
    require_floating(x, "log_softmax");
    int64_t d = wrap_dim(dim, x.dim(), "log_softmax");
    Tensor m = std::get<0>(at::native::max(x.contiguous(), d, /*keepdim=*/true));
    Tensor sh = ag::sub_autograd(x, m);
    Tensor lse = ag::log_autograd(ag::sum_autograd(ag::exp_autograd(sh), d, /*keepdim=*/true));
    return ag::sub_autograd(sh, lse);
}

// ---------------------------------------------------------------------------
// clamp (dtype-generic forward via native clamp; ClampBackward for the graph)
// ---------------------------------------------------------------------------
inline Tensor clamp(const Tensor& self, py::object min_v, py::object max_v) {
    if (min_v.is_none() && max_v.is_none()) {
        throw py::value_error("clamp: at least one of 'min' or 'max' must not be None");
    }
    std::optional<Scalar> lo, hi;
    double lo_d = -std::numeric_limits<double>::infinity();
    double hi_d = std::numeric_limits<double>::infinity();
    if (!min_v.is_none()) { lo_d = min_v.cast<double>(); lo = Scalar(lo_d); }
    if (!max_v.is_none()) { hi_d = max_v.cast<double>(); hi = Scalar(hi_d); }
    Tensor r = at::native::clamp(self, lo, hi);
    if (records_grad(self)) require_floating(self, "clamp");
    return attach_local<PyClampBackward>(self, r, self, lo_d, hi_d);
}

// ---------------------------------------------------------------------------
// index ops with explicit validation (the native kernels only check the index
// value along `dim`; other extents, dtypes and layouts are validated here)
// ---------------------------------------------------------------------------
inline void check_index_tensor(const Tensor& self, int64_t d, const Tensor& index, const char* op) {
    if (index.dtype() != c10::ScalarType::Long) {
        throw py::type_error(std::string(op) + ": index must be an int64 (Long) tensor, got " + dtype_name(index));
    }
    if (index.dim() != self.dim()) {
        throw py::value_error(std::string(op) + ": index tensor must have the same number of dimensions as input");
    }
    for (int64_t k = 0; k < self.dim(); ++k) {
        if (k != d && index.size(k) > self.size(k)) {
            throw py::value_error(std::string(op) + ": size of index along dimension " + std::to_string(k) +
                                  " must be <= the input size");
        }
    }
}

inline Tensor gather(const Tensor& self, int64_t dim, const Tensor& index) {
    int64_t d = wrap_dim(dim, self.dim(), "gather");
    check_index_tensor(self, d, index, "gather");
    return ag::gather_autograd(self, d, index.contiguous());
}

inline Tensor scatter(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    int64_t d = wrap_dim(dim, self.dim(), "scatter");
    check_index_tensor(self, d, index, "scatter");
    if (src.dtype() != self.dtype()) {
        throw py::type_error("scatter: src dtype (" + dtype_name(src) + ") must match self dtype (" + dtype_name(self) + ")");
    }
    if (src.dim() != index.dim()) throw py::value_error("scatter: src must have the same number of dimensions as index");
    for (int64_t k = 0; k < index.dim(); ++k) {
        if (index.size(k) > src.size(k)) throw py::value_error("scatter: index is larger than src along a dimension");
    }
    refuse_grad(self, "scatter");
    refuse_grad(src, "scatter");
    // the native kernel reads src linearly with the index's layout
    Tensor s = src;
    for (int64_t k = 0; k < index.dim(); ++k) s = at::native::narrow(s, k, 0, index.size(k));
    Tensor r = at::native::clone(self);
    if (r.requires_grad()) r.set_requires_grad(false);
    Tensor idx = index.contiguous();
    Tensor sc = s.contiguous();
    at::native::scatter_(r, d, idx, sc);
    return r;
}

inline Tensor masked_fill(const Tensor& self, const Tensor& mask, double value) {
    if (mask.dtype() != c10::ScalarType::Bool) throw py::type_error("masked_fill: mask must be a bool tensor");
    return ag::masked_fill_autograd(self, mask, Scalar(value));
}

inline Tensor where(const Tensor& cond, const Tensor& x, const Tensor& y) {
    if (cond.dtype() != c10::ScalarType::Bool) throw py::type_error("where: condition must be a bool tensor");
    return ag::where_autograd(cond, x, y);
}

inline Tensor einsum(const std::string& eq, const std::vector<Tensor>& ts) {
    if (ts.empty()) throw py::value_error("einsum(): must provide at least one operand");
    bool any = false;
    for (const auto& t : ts) any = any || records_grad(t);
    if (!any) {
        Tensor r = at::native::einsum(eq, ts);
        if (r.requires_grad()) r.set_requires_grad(false);
        return r;
    }
    return ag::einsum_autograd(eq, ts);
}

// ---------------------------------------------------------------------------
// in-place guard: the in-place kernels mutate storage without recording the
// mutation in the autograd graph (no version counter), so when a graph is being
// recorded the result/gradients would silently be wrong.  Mirrors PyTorch for
// leaves; for non-leaf tensors it is an explicit refusal instead of silent error.
// ---------------------------------------------------------------------------
inline void check_inplace(const Tensor& self, const char* op, const Tensor* other = nullptr) {
    if (!ag::GradMode::is_enabled()) return;
    const bool self_rg = self.defined() && self.requires_grad();
    const bool other_rg = other != nullptr && other->defined() && other->requires_grad();
    if (self_rg || other_rg) {
        throw std::runtime_error(
            std::string(op) + ": in-place operation on a tensor that requires grad (or with an operand that "
            "requires grad) is not supported: prometorch autograd does not track in-place mutations, "
            "the gradient would be silently wrong. Use the out-of-place form (y = y + x) or wrap the update "
            "in prometorch.no_grad()");
    }
}

}  // namespace pyops
