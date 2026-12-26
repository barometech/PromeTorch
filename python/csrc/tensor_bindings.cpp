// ============================================================================
// PromeTorch Python Bindings - Tensor
// ============================================================================
// Audit A07 (1fe1c4a): every differentiable method / free function is routed
// through python/csrc/py_ops.h so that `x.op()`, `prometorch.op(x)` and the
// operators build the same autograd graph; NumPy conversion honours dtype
// (platform-independent), strides and byte order; float-only hand-written loops
// were replaced by dtype-dispatched native kernels or explicit refusals.
// ============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include <pybind11/numpy.h>

#include <sstream>
#include <limits>
#include <cstring>
#include <random>
#include <cstdlib>
#include <tuple>

#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/native/cpu/IndexOps.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/nn/nn.h"
#include "torch/nn/utils/rnn.h"
#include "torch/compile/promepile.h"
#include <map>

#include "py_ops.h"

namespace py = pybind11;

// ============================================================================
// Helper: Convert numpy array to Tensor
// ============================================================================
// The dtype is derived from numpy's (kind, itemsize) pair instead of the buffer
// format character: the format char of int64/int32 differs between platforms
// ('l' is int64 on Linux but int32 on Windows), which made
// prometorch.tensor([1, 2, 3]) fail on Linux.  Non-C-contiguous arrays
// (transposed views, a[::2], a[::-1]) are copied to C order first; previously
// their buffer was memcpy'd as if it were contiguous (wrong values, and an
// out-of-bounds read for negative strides).

static c10::ScalarType numpy_dtype_to_scalar(const py::dtype& dt) {
    const char kind = dt.kind();
    const py::ssize_t isz = dt.itemsize();
    if (kind == 'f' && isz == 4) return c10::ScalarType::Float;
    if (kind == 'f' && isz == 8) return c10::ScalarType::Double;
    if (kind == 'i' && isz == 8) return c10::ScalarType::Long;
    if (kind == 'i' && isz == 4) return c10::ScalarType::Int;
    if (kind == 'i' && isz == 2) return c10::ScalarType::Short;
    if (kind == 'i' && isz == 1) return c10::ScalarType::Char;
    if (kind == 'u' && isz == 1) return c10::ScalarType::Byte;
    if (kind == 'b' && isz == 1) return c10::ScalarType::Bool;
    throw py::type_error("Unsupported numpy dtype: " + std::string(1, dt.kind()) + std::to_string((long)dt.itemsize()) +
                         " (supported: float32, float64, int64, int32, int16, int8, uint8, bool)");
}

at::Tensor numpy_to_tensor(py::array arr, bool requires_grad = false) {
    py::dtype dt = arr.dtype();
    const c10::ScalarType dtype = numpy_dtype_to_scalar(dt);
    // non-native byte order -> native (e.g. '>f4' arrays read from files)
    if (!py::cast<bool>(dt.attr("isnative"))) {
        arr = py::array::ensure(arr.attr("astype")(dt.attr("newbyteorder")("=")));
    }
    // C-contiguous copy when needed (handles transposed / strided / negative strides)
    py::array c = py::array::ensure(arr, py::array::c_style);
    if (!c) throw py::error_already_set();

    std::vector<int64_t> shape(static_cast<size_t>(c.ndim()));
    for (py::ssize_t i = 0; i < c.ndim(); ++i) shape[static_cast<size_t>(i)] = static_cast<int64_t>(c.shape(i));

    at::Tensor tensor = torch::empty(shape, at::TensorOptions().dtype(dtype));
    const size_t nbytes = static_cast<size_t>(c.nbytes());
    if (nbytes != tensor.nbytes()) {
        throw std::runtime_error("from_numpy: size mismatch between array (" + std::to_string(nbytes) +
                                 " bytes) and tensor (" + std::to_string(tensor.nbytes()) + " bytes)");
    }
    if (nbytes > 0) std::memcpy(tensor.data_ptr(), c.data(), nbytes);
    if (requires_grad) tensor.set_requires_grad(true);
    return tensor;
}

// ============================================================================
// Helper: Convert Tensor to numpy array (always a copy)
// ============================================================================

py::array tensor_to_numpy(const at::Tensor& tensor) {
    if (!tensor.defined()) throw std::runtime_error("numpy(): tensor is undefined");
    at::Tensor t = tensor;
    if (t.device().type() != c10::DeviceType::CPU) {
        throw std::runtime_error("Tensor must be on CPU for numpy conversion (call .cpu() first)");
    }
    t = t.contiguous();

    std::vector<py::ssize_t> shape(static_cast<size_t>(t.dim()));
    std::vector<py::ssize_t> strides(static_cast<size_t>(t.dim()));
    for (int64_t i = 0; i < t.dim(); ++i) {
        shape[static_cast<size_t>(i)] = static_cast<py::ssize_t>(t.size(i));
        strides[static_cast<size_t>(i)] = static_cast<py::ssize_t>(t.stride(i) * static_cast<int64_t>(t.itemsize()));
    }

    switch (t.dtype()) {
        case c10::ScalarType::Float:
            return py::array(py::dtype::of<float>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Double:
            return py::array(py::dtype::of<double>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Half:
            return py::array(py::dtype("float16"), shape, strides, t.data_ptr());
        case c10::ScalarType::Int:
            return py::array(py::dtype::of<int32_t>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Long:
            return py::array(py::dtype::of<int64_t>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Short:
            return py::array(py::dtype::of<int16_t>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Char:  // int8_t
            return py::array(py::dtype::of<int8_t>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Byte:
            return py::array(py::dtype::of<uint8_t>(), shape, strides, t.data_ptr());
        case c10::ScalarType::Bool:
            return py::array(py::dtype::of<bool>(), shape, strides, t.data_ptr());
        default:
            throw py::type_error(std::string("Unsupported dtype for numpy conversion: ") + c10::toString(t.dtype()));
    }
}

// Python scalar from a 1-element tensor, typed like PyTorch's Tensor.item():
// int for integer dtypes, bool for Bool, float otherwise.  Previously
// item<double>() reinterpreted the raw bytes (int64 3 -> 1.5e-323).
static py::object tensor_item(const at::Tensor& t) {
    if (!t.defined()) throw std::runtime_error("item(): tensor is undefined");
    if (t.numel() != 1) {
        throw py::value_error("a Tensor with " + std::to_string(t.numel()) + " elements cannot be converted to Scalar");
    }
    at::Tensor c = t;
    if (c.device().type() != c10::DeviceType::CPU) c = c.to(c10::Device(c10::DeviceType::CPU));
    c = c.contiguous();
    switch (c.dtype()) {
        case c10::ScalarType::Float:  return py::float_(static_cast<double>(c.data_ptr<float>()[0]));
        case c10::ScalarType::Double: return py::float_(c.data_ptr<double>()[0]);
        case c10::ScalarType::Long:   return py::int_(c.data_ptr<int64_t>()[0]);
        case c10::ScalarType::Int:    return py::int_(c.data_ptr<int32_t>()[0]);
        case c10::ScalarType::Short:  return py::int_(c.data_ptr<int16_t>()[0]);
        case c10::ScalarType::Char:   return py::int_(static_cast<int>(c.data_ptr<int8_t>()[0]));
        case c10::ScalarType::Byte:   return py::int_(static_cast<int>(c.data_ptr<uint8_t>()[0]));
        case c10::ScalarType::Bool:   return py::bool_(c.data_ptr<bool>()[0]);
        default: {
            at::Tensor f = c.to(c10::ScalarType::Double);
            return py::float_(f.data_ptr<double>()[0]);
        }
    }
}

// Accept both x.view(2, 3) and x.view([2, 3]) / x.view((2, 3)).
static std::vector<int64_t> shape_args(const py::args& args, const char* op) {
    if (args.size() == 1 && !py::isinstance<py::int_>(args[0])) {
        return args[0].cast<std::vector<int64_t>>();
    }
    std::vector<int64_t> out;
    for (const auto& a : args) {
        if (!py::isinstance<py::int_>(a)) throw py::type_error(std::string(op) + ": expected ints or a sequence of ints");
        out.push_back(a.cast<int64_t>());
    }
    return out;
}

// Basic indexing: int, slice, None, Ellipsis and tuples of those.
static at::Tensor index_tensor(const at::Tensor& self, const py::object& idx) {
    std::vector<py::object> items;
    if (py::isinstance<py::tuple>(idx)) {
        for (auto h : py::reinterpret_borrow<py::tuple>(idx)) items.push_back(py::reinterpret_borrow<py::object>(h));
    } else {
        items.push_back(idx);
    }
    int64_t consumed = 0, n_ellipsis = 0;
    for (const auto& it : items) {
        if (it.is(py::ellipsis())) { ++n_ellipsis; continue; }
        if (it.is_none()) continue;
        if (py::isinstance<py::int_>(it) || py::isinstance<py::slice>(it)) { ++consumed; continue; }
        throw py::type_error("only integers, slices (`:`), ellipsis (`...`) and None are valid indices "
                             "(tensor/boolean indexing is not supported by the Python bindings)");
    }
    if (n_ellipsis > 1) throw py::index_error("an index can only have a single ellipsis ('...')");
    if (consumed > self.dim()) {
        throw py::index_error("too many indices for tensor of dimension " + std::to_string(self.dim()));
    }
    at::Tensor r = self;
    int64_t dim = 0;
    for (const auto& it : items) {
        if (it.is(py::ellipsis())) {
            dim += self.dim() - consumed;
        } else if (it.is_none()) {
            r = pyops::unsqueeze(r, dim);
            ++dim;
        } else if (py::isinstance<py::int_>(it)) {
            r = pyops::select(r, dim, it.cast<int64_t>());
        } else {
            py::slice sl = py::reinterpret_borrow<py::slice>(it);
            py::ssize_t start, stop, step, length;
            if (!sl.compute(static_cast<py::ssize_t>(r.size(dim)), &start, &stop, &step, &length)) {
                throw py::error_already_set();
            }
            if (step <= 0) throw py::value_error("step must be greater than zero");
            if (!(start == 0 && step == 1 && length == r.size(dim))) {
                if (length == 0) {
                    r = pyops::slice(r, dim, 0, 0, 1);
                } else {
                    r = pyops::slice(r, dim, static_cast<int64_t>(start),
                                     static_cast<int64_t>(start + (length - 1) * step + 1),
                                     static_cast<int64_t>(step));
                }
            }
            ++dim;
        }
    }
    return r;
}

static at::Tensor scalar_like(const at::Tensor& t, double v) {
    return torch::full({}, v, at::TensorOptions().dtype(t.dtype()));
}

// ============================================================================
// Tensor Bindings
// ============================================================================

void init_tensor_bindings(py::module& m) {

    // TensorOptions
    py::class_<at::TensorOptions>(m, "TensorOptions")
        .def(py::init<>())
        .def("dtype", [](at::TensorOptions& self, c10::ScalarType dtype) {
            return self.dtype(dtype);
        })
        .def("device", [](at::TensorOptions& self, const c10::Device& device) {
            return self.device(device);
        })
        .def("requires_grad", [](at::TensorOptions& self, bool requires_grad) {
            return self.requires_grad(requires_grad);
        });

    // Tensor class
    py::class_<at::Tensor>(m, "Tensor")
        // Constructors
        .def(py::init<>())

        // From numpy
        .def(py::init([](py::array arr, bool requires_grad) {
            return numpy_to_tensor(arr, requires_grad);
        }), py::arg("data"), py::arg("requires_grad") = false)

        // Properties
        .def_property_readonly("shape", [](const at::Tensor& t) {
            return std::vector<int64_t>(t.sizes().begin(), t.sizes().end());
        })
        .def("size", [](const at::Tensor& t, py::object dim) -> py::object {
            if (dim.is_none()) {
                return py::cast(std::vector<int64_t>(t.sizes().begin(), t.sizes().end()));
            }
            return py::cast(t.size(pyops::wrap_dim(dim.cast<int64_t>(), t.dim(), "size")));
        }, py::arg("dim") = py::none())
        .def_property_readonly("dtype", &at::Tensor::dtype)
        .def_property_readonly("device", &at::Tensor::device)
        .def_property_readonly("ndim", &at::Tensor::dim)
        .def_property_readonly("dim", &at::Tensor::dim)
        .def_property_readonly("numel", &at::Tensor::numel)
        .def_property_readonly("is_contiguous", [](const at::Tensor& t) { return t.is_contiguous(); })
        .def_property("requires_grad",
                      [](const at::Tensor& t) { return t.requires_grad(); },
                      [](at::Tensor& t, bool r) {
                          if (!r && !t.is_leaf()) {
                              throw std::runtime_error("you can only change requires_grad flags of leaf variables");
                          }
                          t.set_requires_grad(r);
                      })
        // .grad is None until a gradient has been accumulated (PyTorch contract);
        // previously an undefined-tensor sentinel was returned whose repr() raised.
        .def_property_readonly("grad", [](const at::Tensor& t) -> py::object {
            at::Tensor g = t.grad();
            if (!g.defined()) return py::none();
            return py::cast(g);
        })
        .def_property_readonly("is_leaf", [](const at::Tensor& t) { return t.is_leaf(); })
        .def("defined", [](const at::Tensor& t) { return t.defined(); })

        // Methods
        .def("numpy", &tensor_to_numpy)
        .def("__array__", [](const at::Tensor& t, py::object dtype, py::object /*copy*/) {
            py::array a = tensor_to_numpy(t);
            if (!dtype.is_none()) return py::array::ensure(a.attr("astype")(dtype));
            return a;
        }, py::arg("dtype") = py::none(), py::arg("copy") = py::none())
        .def("tolist", [](const at::Tensor& t) {
            return tensor_to_numpy(t).attr("tolist")();
        })
        .def("item", &tensor_item)
        .def("clone", &pyops::clone)
        .def("detach", &pyops::detach)
        .def("contiguous", &pyops::contiguous)
        .def("requires_grad_", [](at::Tensor& t, bool requires_grad) {
            if (!requires_grad && !t.is_leaf()) {
                throw std::runtime_error("you can only change requires_grad flags of leaf variables");
            }
            t.set_requires_grad(requires_grad);
            return t;
        }, py::arg("requires_grad") = true)
        .def("zero_", [](at::Tensor& t) -> at::Tensor& {
            pyops::check_inplace(t, "zero_");
            return t.zero_();
        }, py::return_value_policy::reference)
        .def("fill_", [](at::Tensor& t, double value) -> at::Tensor& {
            pyops::check_inplace(t, "fill_");
            return t.fill_(at::Scalar(value));
        }, py::arg("value"), py::return_value_policy::reference)
        .def("data_ptr", [](const at::Tensor& t) { return (uintptr_t)t.data_ptr(); })

        // Shape operations (autograd-aware)
        .def("view", [](const at::Tensor& t, py::args shape) { return pyops::view(t, shape_args(shape, "view")); })
        .def("reshape", [](const at::Tensor& t, py::args shape) { return pyops::reshape(t, shape_args(shape, "reshape")); })
        .def("flatten", &pyops::flatten, py::arg("start_dim") = 0, py::arg("end_dim") = -1)
        .def("squeeze", [](const at::Tensor& t, py::object dim) {
            if (dim.is_none()) return pyops::squeeze(t);
            return pyops::squeeze(t, dim.cast<int64_t>());
        }, py::arg("dim") = py::none())
        .def("unsqueeze", &pyops::unsqueeze, py::arg("dim"))
        .def("transpose", &pyops::transpose, py::arg("dim0"), py::arg("dim1"))
        .def("permute", [](const at::Tensor& t, py::args dims) { return pyops::permute(t, shape_args(dims, "permute")); })
        .def("t", &pyops::t)
        .def("expand", [](const at::Tensor& t, py::args shape) { return pyops::expand(t, shape_args(shape, "expand")); })
        .def("repeat", [](const at::Tensor& t, py::args reps) { return pyops::repeat(t, shape_args(reps, "repeat")); })
        .def("narrow", &pyops::narrow, py::arg("dim"), py::arg("start"), py::arg("length"))
        .def("split", &pyops::split, py::arg("split_size"), py::arg("dim") = 0)
        .def("chunk", &pyops::chunk, py::arg("chunks"), py::arg("dim") = 0)

        // Math operations (autograd-aware)
        .def("neg", [](const at::Tensor& t) { return torch::autograd::neg_autograd(t); })
        .def("abs", [](const at::Tensor& t) { return torch::autograd::abs_autograd(t); })
        .def("sqrt", [](const at::Tensor& t) { return torch::autograd::sqrt_autograd(t); })
        .def("rsqrt", [](const at::Tensor& t) { return torch::autograd::rsqrt_autograd(t); })
        .def("exp", [](const at::Tensor& t) { return torch::autograd::exp_autograd(t); })
        .def("log", [](const at::Tensor& t) { return torch::autograd::log_autograd(t); })
        .def("sin", [](const at::Tensor& t) { return torch::autograd::sin_autograd(t); })
        .def("cos", [](const at::Tensor& t) { return torch::autograd::cos_autograd(t); })
        .def("tanh", [](const at::Tensor& t) { return torch::autograd::tanh_autograd(t); })
        .def("sigmoid", [](const at::Tensor& t) { return torch::autograd::sigmoid_autograd(t); })
        .def("relu", [](const at::Tensor& t) { return torch::autograd::relu_autograd(t); })
        .def("pow", [](const at::Tensor& t, const at::Tensor& e) { return pyops::pow_t(t, e); })
        .def("pow", [](const at::Tensor& t, double e) { return pyops::pow_s(t, e); })
        .def("add", [](const at::Tensor& a, const at::Tensor& b, double alpha) { return pyops::add(a, b, alpha); },
             py::arg("other"), py::arg("alpha") = 1.0)
        .def("add", [](const at::Tensor& a, double s) { return pyops::add_s(a, s); }, py::arg("other"))
        .def("sub", [](const at::Tensor& a, const at::Tensor& b, double alpha) { return pyops::sub(a, b, alpha); },
             py::arg("other"), py::arg("alpha") = 1.0)
        .def("sub", [](const at::Tensor& a, double s) { return pyops::sub_s(a, s); }, py::arg("other"))
        .def("mul", [](const at::Tensor& a, const at::Tensor& b) { return pyops::mul(a, b); }, py::arg("other"))
        .def("mul", [](const at::Tensor& a, double s) { return pyops::mul_s(a, s); }, py::arg("other"))
        .def("div", [](const at::Tensor& a, const at::Tensor& b) { return pyops::div(a, b); }, py::arg("other"))
        .def("div", [](const at::Tensor& a, double s) { return pyops::div_s(a, s); }, py::arg("other"))

        // In-place operations: refused while a graph is being recorded (no version tracking)
        .def("neg_", [](at::Tensor& t) -> at::Tensor& { pyops::check_inplace(t, "neg_"); return t.neg_(); },
             py::return_value_policy::reference)
        .def("abs_", [](at::Tensor& t) -> at::Tensor& { pyops::check_inplace(t, "abs_"); return t.abs_(); },
             py::return_value_policy::reference)
        .def("sqrt_", [](at::Tensor& t) -> at::Tensor& { pyops::check_inplace(t, "sqrt_"); return t.sqrt_(); },
             py::return_value_policy::reference)
        .def("exp_", [](at::Tensor& t) -> at::Tensor& { pyops::check_inplace(t, "exp_"); return t.exp_(); },
             py::return_value_policy::reference)
        .def("log_", [](at::Tensor& t) -> at::Tensor& { pyops::check_inplace(t, "log_"); return t.log_(); },
             py::return_value_policy::reference)
        .def("add_", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "add_", &other); return t.add_(other);
        }, py::return_value_policy::reference)
        .def("add_", [](at::Tensor& t, double s) -> at::Tensor& {
            pyops::check_inplace(t, "add_"); return t.add_(at::Scalar(s));
        }, py::return_value_policy::reference)
        .def("sub_", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "sub_", &other); return t.sub_(other);
        }, py::return_value_policy::reference)
        .def("sub_", [](at::Tensor& t, double s) -> at::Tensor& {
            pyops::check_inplace(t, "sub_"); return t.sub_(at::Scalar(s));
        }, py::return_value_policy::reference)
        .def("mul_", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "mul_", &other); return t.mul_(other);
        }, py::return_value_policy::reference)
        .def("mul_", [](at::Tensor& t, double s) -> at::Tensor& {
            pyops::check_inplace(t, "mul_"); return t.mul_(at::Scalar(s));
        }, py::return_value_policy::reference)
        .def("div_", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "div_", &other); return t.div_(other);
        }, py::return_value_policy::reference)
        .def("div_", [](at::Tensor& t, double s) -> at::Tensor& {
            pyops::check_inplace(t, "div_"); return t.div_(at::Scalar(s));
        }, py::return_value_policy::reference)

        // Reductions (autograd-aware)
        .def("sum", [](const at::Tensor& t, py::object dim, bool keepdim) {
            if (dim.is_none()) return pyops::sum(t);
            return pyops::sum(t, dim.cast<int64_t>(), keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("mean", [](const at::Tensor& t, py::object dim, bool keepdim) {
            if (dim.is_none()) return pyops::mean(t);
            return pyops::mean(t, dim.cast<int64_t>(), keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("max", [](const at::Tensor& t, py::object dim, bool keepdim) -> py::object {
            if (dim.is_none()) return py::cast(pyops::max_all(t));
            auto r = pyops::max_dim(t, dim.cast<int64_t>(), keepdim);
            return py::make_tuple(std::get<0>(r), std::get<1>(r));
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("min", [](const at::Tensor& t, py::object dim, bool keepdim) -> py::object {
            if (dim.is_none()) return py::cast(pyops::min_all(t));
            auto r = pyops::min_dim(t, dim.cast<int64_t>(), keepdim);
            return py::make_tuple(std::get<0>(r), std::get<1>(r));
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("argmax", [](const at::Tensor& t, py::object dim, bool keepdim) {
            if (dim.is_none()) return t.contiguous().argmax();
            return t.contiguous().argmax(pyops::wrap_dim(dim.cast<int64_t>(), t.dim(), "argmax"), keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("argmin", [](const at::Tensor& t, py::object dim, bool keepdim) {
            if (dim.is_none()) return t.contiguous().argmin();
            return t.contiguous().argmin(pyops::wrap_dim(dim.cast<int64_t>(), t.dim(), "argmin"), keepdim);
        }, py::arg("dim") = py::none(), py::arg("keepdim") = false)
        .def("var", [](const at::Tensor& t, py::object dim, bool unbiased, bool keepdim) {
            // PyTorch: x.var(unbiased) with a bool first argument
            if (py::isinstance<py::bool_>(dim)) return pyops::var(t, py::none(), dim.cast<bool>(), keepdim);
            return pyops::var(t, dim, unbiased, keepdim);
        }, py::arg("dim") = py::none(), py::arg("unbiased") = true, py::arg("keepdim") = false)
        .def("std", [](const at::Tensor& t, py::object dim, bool unbiased, bool keepdim) {
            if (py::isinstance<py::bool_>(dim)) return pyops::std_(t, py::none(), dim.cast<bool>(), keepdim);
            return pyops::std_(t, dim, unbiased, keepdim);
        }, py::arg("dim") = py::none(), py::arg("unbiased") = true, py::arg("keepdim") = false)

        // Linear algebra (autograd-aware)
        .def("mm", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::mm_autograd(a, b); })
        .def("mv", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::mv_autograd(a, b); })
        .def("bmm", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::bmm_autograd(a, b); })
        .def("matmul", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::matmul_autograd(a, b); })
        .def("dot", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::dot_autograd(a, b); })

        // Autograd
        .def("backward", [](at::Tensor& t, py::object gradient,
                            bool retain_graph, bool create_graph) {
            // PyTorch raises here; without the check backward() silently did
            // nothing and parameters kept their previous (or no) gradient.
            if (!t.requires_grad()) {
                throw std::runtime_error("element 0 of tensors does not require grad and does not have a grad_fn");
            }
            if (gradient.is_none()) {
                torch::autograd::tensor_backward(t, at::Tensor(), retain_graph, create_graph);
            } else {
                at::Tensor g = gradient.cast<at::Tensor>();
                if (g.sizes() != t.sizes()) {
                    throw std::runtime_error("backward: gradient shape does not match the tensor shape");
                }
                torch::autograd::tensor_backward(t, g, retain_graph, create_graph);
            }
        }, py::arg("gradient") = py::none(),
           py::arg("retain_graph") = false, py::arg("create_graph") = false)

        // retain_grad — keep gradient for non-leaf tensors. The flag alone was
        // never read by the engine (y.grad stayed None); the C++ helper
        // registers the capture on y's grad_fn.
        .def("retain_grad", [](at::Tensor& t) {
            if (!t.defined()) return;
            if (!t.requires_grad()) {
                throw std::runtime_error("can't retain_grad on Tensor that has requires_grad=False");
            }
            torch::autograd::retain_grad(t);
        })

        // Copy
        .def("copy_", [](at::Tensor& t, const at::Tensor& src) -> at::Tensor& {
            pyops::check_inplace(t, "copy_", &src);
            t.copy_(src);
            return t;
        }, py::arg("src"), py::return_value_policy::reference)

        // Type conversion (dtype casts keep the graph between floating types)
        .def("to", [](const at::Tensor& t, const std::string& device_or_dtype) {
            try {
                c10::Device device(device_or_dtype);
                return t.to(device);
            } catch (...) {}
            throw std::runtime_error("Invalid device string: " + device_or_dtype);
        }, py::arg("device"))
        .def("to", [](const at::Tensor& t, c10::ScalarType dtype) {
            return torch::autograd::to_autograd(t, dtype);
        }, py::arg("dtype"))
        .def("to", [](const at::Tensor& t, const c10::Device& device) {
            return t.to(device);
        }, py::arg("device"))
        .def("float", [](const at::Tensor& t) { return torch::autograd::to_autograd(t, c10::ScalarType::Float); })
        .def("double", [](const at::Tensor& t) { return torch::autograd::to_autograd(t, c10::ScalarType::Double); })
        .def("half", [](const at::Tensor& t) { return torch::autograd::to_autograd(t, c10::ScalarType::Half); })
        .def("int", [](const at::Tensor& t) { return torch::autograd::to_autograd(t, c10::ScalarType::Int); })
        .def("long", [](const at::Tensor& t) { return torch::autograd::to_autograd(t, c10::ScalarType::Long); })
        .def("bool", [](const at::Tensor& t) { return t.to(c10::ScalarType::Bool); })
        .def("cuda", [](const at::Tensor& t, int device_index) {
            return t.to(c10::Device(c10::DeviceType::CUDA, device_index));
        }, py::arg("device") = 0)
        .def("cpu", [](const at::Tensor& t) {
            return t.to(c10::Device(c10::DeviceType::CPU));
        })

        // Operators — route through *_autograd wrappers so graph is built
        // when any operand requires grad.
        .def("__neg__", [](const at::Tensor& a) { return torch::autograd::neg_autograd(a); })
        .def("__pos__", [](const at::Tensor& a) { return a; })
        .def("__abs__", [](const at::Tensor& a) { return torch::autograd::abs_autograd(a); })
        .def("__add__", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::add_autograd(a, b); })
        .def("__sub__", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::sub_autograd(a, b); })
        .def("__mul__", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::mul_autograd(a, b); })
        .def("__truediv__", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::div_autograd(a, b); })
        .def("__matmul__", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::matmul_autograd(a, b); })
        .def("__pow__", [](const at::Tensor& a, const at::Tensor& b) { return pyops::pow_t(a, b); })
        .def("__pow__", [](const at::Tensor& a, double e) { return pyops::pow_s(a, e); })
        // Tensor-scalar (t op s)
        .def("__add__", [](const at::Tensor& a, double s) { return torch::autograd::add_scalar_autograd(a, at::Scalar(s)); })
        .def("__sub__", [](const at::Tensor& a, double s) { return torch::autograd::sub_scalar_autograd(a, at::Scalar(s)); })
        .def("__mul__", [](const at::Tensor& a, double s) { return torch::autograd::mul_scalar_autograd(a, at::Scalar(s)); })
        .def("__truediv__", [](const at::Tensor& a, double s) { return torch::autograd::div_scalar_autograd(a, at::Scalar(s)); })
        // Scalar-tensor (s op t) — add/mul commute, sub/div do not
        .def("__radd__", [](const at::Tensor& a, double s) { return torch::autograd::add_scalar_autograd(a, at::Scalar(s)); })
        .def("__rsub__", [](const at::Tensor& a, double s) { return torch::autograd::rsub_scalar_autograd(at::Scalar(s), a); })
        .def("__rmul__", [](const at::Tensor& a, double s) { return torch::autograd::mul_scalar_autograd(a, at::Scalar(s)); })
        .def("__rtruediv__", [](const at::Tensor& a, double s) { return torch::autograd::rdiv_scalar_autograd(at::Scalar(s), a); })
        .def("__rpow__", [](const at::Tensor& a, double s) { return pyops::pow_t(scalar_like(a, s), a); })
        .def(py::self == py::self)
        .def(py::self != py::self)
        .def(py::self < py::self)
        .def(py::self <= py::self)
        .def(py::self > py::self)
        .def(py::self >= py::self)
        .def("__eq__", [](const at::Tensor& a, double s) { return a.eq(at::Scalar(s)); })
        .def("__ne__", [](const at::Tensor& a, double s) { return a.ne(at::Scalar(s)); })
        .def("__lt__", [](const at::Tensor& a, double s) { return a.lt(at::Scalar(s)); })
        .def("__le__", [](const at::Tensor& a, double s) { return a.le(at::Scalar(s)); })
        .def("__gt__", [](const at::Tensor& a, double s) { return a.gt(at::Scalar(s)); })
        .def("__ge__", [](const at::Tensor& a, double s) { return a.ge(at::Scalar(s)); })
        .def("__hash__", [](const at::Tensor& a) { return reinterpret_cast<std::uintptr_t>(a.unsafeGetTensorImpl()); })

        // In-place operators (+=, -=, *=, /=): refused while a graph is recorded
        .def("__iadd__", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "+=", &other); t.add_(other); return t;
        }, py::return_value_policy::reference)
        .def("__iadd__", [](at::Tensor& t, double val) -> at::Tensor& {
            pyops::check_inplace(t, "+="); t.add_(at::Scalar(val)); return t;
        }, py::return_value_policy::reference)
        .def("__isub__", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "-=", &other); t.sub_(other); return t;
        }, py::return_value_policy::reference)
        .def("__isub__", [](at::Tensor& t, double val) -> at::Tensor& {
            pyops::check_inplace(t, "-="); t.sub_(at::Scalar(val)); return t;
        }, py::return_value_policy::reference)
        .def("__imul__", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "*=", &other); t.mul_(other); return t;
        }, py::return_value_policy::reference)
        .def("__imul__", [](at::Tensor& t, double val) -> at::Tensor& {
            pyops::check_inplace(t, "*="); t.mul_(at::Scalar(val)); return t;
        }, py::return_value_policy::reference)
        .def("__itruediv__", [](at::Tensor& t, const at::Tensor& other) -> at::Tensor& {
            pyops::check_inplace(t, "/=", &other); t.div_(other); return t;
        }, py::return_value_policy::reference)
        .def("__itruediv__", [](at::Tensor& t, double val) -> at::Tensor& {
            pyops::check_inplace(t, "/="); t.div_(at::Scalar(val)); return t;
        }, py::return_value_policy::reference)

        // Indexing (int / slice / None / ... / tuples), autograd-aware
        .def("__getitem__", [](const at::Tensor& t, py::object idx) {
            if (t.dim() == 0 && py::isinstance<py::int_>(idx)) {
                throw py::index_error("invalid index of a 0-dim tensor");
            }
            // iterator protocol (list(t) / for x in t) relies on IndexError for ints
            return index_tensor(t, idx);
        })
        .def("__setitem__", [](at::Tensor& t, py::object idx, const at::Tensor& value) {
            pyops::check_inplace(t, "__setitem__", &value);
            torch::autograd::NoGradGuard guard;
            at::Tensor dst = index_tensor(t, idx);
            if (value.sizes() == dst.sizes()) {
                dst.copy_(value.dtype() == dst.dtype() ? value : value.to(dst.dtype()));
            } else {
                dst.copy_(at::native::expand(value.to(dst.dtype()), dst.sizes()).contiguous());
            }
        })
        .def("__setitem__", [](at::Tensor& t, py::object idx, double value) {
            pyops::check_inplace(t, "__setitem__");
            torch::autograd::NoGradGuard guard;
            at::Tensor dst = index_tensor(t, idx);
            // copy_ is stride-aware (fill_ on a non-contiguous view is not guaranteed to be)
            dst.copy_(torch::full(dst.sizes(), value, at::TensorOptions().dtype(dst.dtype())));
        })
        .def("__len__", [](const at::Tensor& t) {
            if (t.dim() == 0) throw py::type_error("len() of a 0-d tensor");
            return t.size(0);
        })

        // 0-D tensor → Python scalar (для float(t), int(t), bool(t))
        .def("__float__", [](const at::Tensor& t) -> double {
            if (t.numel() != 1) {
                throw py::type_error("only 1-element tensors can be converted to Python scalars");
            }
            return py::cast<double>(py::float_(tensor_item(t)));
        })
        .def("__int__", [](const at::Tensor& t) -> int64_t {
            if (t.numel() != 1) {
                throw py::type_error("only 1-element tensors can be converted to Python scalars");
            }
            py::object v = tensor_item(t);
            return py::cast<int64_t>(py::int_(v));
        })
        .def("__index__", [](const at::Tensor& t) -> int64_t {
            if (t.numel() != 1 || c10::isFloatingType(t.dtype())) {
                throw py::type_error("only integer tensors of a single element can be converted to an index");
            }
            return py::cast<int64_t>(tensor_item(t));
        })
        .def("__bool__", [](const at::Tensor& t) -> bool {
            if (t.numel() != 1) {
                throw py::value_error("Boolean value of Tensor with more than one element is ambiguous");
            }
            return py::cast<bool>(py::bool_(tensor_item(t)));
        })

        // cumsum / topk / sort / norm (autograd-aware)
        .def("cumsum", &pyops::cumsum, py::arg("dim"))
        .def("topk", [](const at::Tensor& t, int64_t k, int64_t dim, bool largest, bool sorted) {
            int64_t d = pyops::wrap_dim(dim, t.dim(), "topk");
            if (k < 0 || k > t.size(d)) throw py::index_error("topk: k is out of range");
            auto result = torch::autograd::topk_autograd(pyops::contiguous(t), k, d, largest, sorted);
            return py::make_tuple(std::get<0>(result), std::get<1>(result));
        }, py::arg("k"), py::arg("dim") = -1, py::arg("largest") = true, py::arg("sorted") = true)
        .def("sort", [](const at::Tensor& t, int64_t dim, bool descending) {
            int64_t d = pyops::wrap_dim(dim, t.dim(), "sort");
            auto result = torch::autograd::sort_autograd(pyops::contiguous(t), d, descending);
            return py::make_tuple(std::get<0>(result), std::get<1>(result));
        }, py::arg("dim") = -1, py::arg("descending") = false)
        .def("norm", &pyops::norm, py::arg("p") = py::none(), py::arg("dim") = py::none(), py::arg("keepdim") = false)

        // type_as
        .def("type_as", [](const at::Tensor& t, const at::Tensor& other) {
            return torch::autograd::to_autograd(t, other.dtype());
        })

        // index ops (validated; the old hand-written scatter wrote out of bounds
        // for bad indices and silently returned an unmodified copy for non-2D inputs)
        .def("scatter", &pyops::scatter, py::arg("dim"), py::arg("index"), py::arg("src"))
        .def("scatter_", [](at::Tensor& t, int64_t dim, const at::Tensor& index, const at::Tensor& src) -> at::Tensor& {
            pyops::check_inplace(t, "scatter_", &src);
            at::Tensor r = pyops::scatter(t, dim, index, src);
            t.copy_(r);
            return t;
        }, py::arg("dim"), py::arg("index"), py::arg("src"), py::return_value_policy::reference)
        .def("gather", &pyops::gather, py::arg("dim"), py::arg("index"))
        .def("masked_fill", &pyops::masked_fill, py::arg("mask"), py::arg("value"))
        .def("masked_fill_", [](at::Tensor& t, const at::Tensor& mask, double value) -> at::Tensor& {
            pyops::check_inplace(t, "masked_fill_");
            if (mask.dtype() != c10::ScalarType::Bool) throw py::type_error("masked_fill_: mask must be a bool tensor");
            at::native::masked_fill_(t, mask, at::Scalar(value));
            return t;
        }, py::arg("mask"), py::arg("value"), py::return_value_policy::reference)

        // clamp (dtype-generic, stride-aware; the old loop reinterpreted every
        // dtype as float32 and ignored strides)
        .def("clamp", &pyops::clamp, py::arg("min") = py::none(), py::arg("max") = py::none())
        .def("clamp_", [](at::Tensor& t, py::object min_val, py::object max_val) -> at::Tensor& {
            pyops::check_inplace(t, "clamp_");
            at::Tensor r;
            {
                torch::autograd::NoGradGuard guard;
                r = pyops::clamp(t, min_val, max_val);
            }
            t.copy_(r);
            return t;
        }, py::arg("min") = py::none(), py::arg("max") = py::none(), py::return_value_policy::reference)

        // String representation
        .def("__repr__", [](const at::Tensor& t) {
            if (!t.defined()) return std::string("tensor(<undefined>)");
            std::ostringstream oss;
            oss << "tensor(";
            // For small tensors (numel <= 20), print actual data
            if (t.numel() <= 20 && t.numel() > 0 && t.dtype() == c10::ScalarType::Float) {
                at::Tensor tc = t.contiguous();
                const float* data = tc.data_ptr<float>();
                if (t.dim() == 0) {
                    oss << data[0];
                } else if (t.dim() == 1) {
                    oss << "[";
                    for (int64_t i = 0; i < t.numel(); ++i) {
                        if (i > 0) oss << ", ";
                        oss << data[i];
                    }
                    oss << "]";
                } else {
                    oss << "shape=[";
                    auto sizes = t.sizes();
                    for (size_t i = 0; i < sizes.size(); ++i) {
                        if (i > 0) oss << ", ";
                        oss << sizes[i];
                    }
                    oss << "]";
                }
            } else {
                oss << "shape=[";
                auto sizes = t.sizes();
                for (size_t i = 0; i < sizes.size(); ++i) {
                    if (i > 0) oss << ", ";
                    oss << sizes[i];
                }
                oss << "]";
            }
            oss << ", dtype=" << c10::toString(t.dtype());
            if (t.device().type() != c10::DeviceType::CPU) {
                oss << ", device=" << t.device().str();
            }
            if (t.requires_grad()) {
                oss << ", requires_grad=True";
            }
            oss << ")";
            return oss.str();
        })
        .def("__str__", [](const at::Tensor& t) {
            if (!t.defined()) return std::string("tensor(<undefined>)");
            std::ostringstream oss;
            oss << t;
            return oss.str();
        });

    // ============================================================================
    // Factory Functions
    // ============================================================================

    // tensor(data, dtype=..., device=..., requires_grad=...) — list / tuple /
    // scalar / numpy array.  Python floats default to float32 (PyTorch parity),
    // Python ints to int64.
    m.def("tensor", [](py::object data, py::object dtype, py::object device, bool requires_grad) {
        py::array arr;
        bool was_numpy = py::isinstance<py::array>(data);
        if (py::isinstance<at::Tensor>(data)) {
            at::Tensor src = data.cast<at::Tensor>();
            at::Tensor t = at::native::clone(src.contiguous());
            if (t.requires_grad()) t.set_requires_grad(false);
            if (!dtype.is_none()) t = t.to(dtype.cast<c10::ScalarType>());
            if (!device.is_none()) t = t.to(device.cast<c10::Device>());
            if (requires_grad) t.set_requires_grad(true);
            return t;
        }
        if (was_numpy) {
            arr = py::cast<py::array>(data);
        } else {
            py::module np = py::module::import("numpy");
            arr = py::cast<py::array>(np.attr("asarray")(data));
        }
        at::Tensor t = numpy_to_tensor(arr, /*requires_grad=*/false);
        if (dtype.is_none() && !was_numpy && t.dtype() == c10::ScalarType::Double) {
            t = t.to(c10::ScalarType::Float);
        }
#ifdef _WIN32
        // NumPy 1.x on Windows reads Python ints as int32.
        if (dtype.is_none() && !was_numpy && t.dtype() == c10::ScalarType::Int) t = t.to(c10::ScalarType::Long);
#endif
        if (!dtype.is_none()) {
            t = t.to(dtype.cast<c10::ScalarType>());
        }
        if (!device.is_none()) {
            t = t.to(device.cast<c10::Device>());
        }
        if (requires_grad) {
            if (!c10::isFloatingType(t.dtype())) {
                throw std::runtime_error("Only Tensors of floating point dtype can require gradients");
            }
            t.set_requires_grad(true);
        }
        return t;
    }, py::arg("data"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("empty", [](std::vector<int64_t> size, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::empty(size, opts);
    }, py::arg("size"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("zeros", [](std::vector<int64_t> size, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::zeros(size, opts);
    }, py::arg("size"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("ones", [](std::vector<int64_t> size, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::ones(size, opts);
    }, py::arg("size"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("full", [](std::vector<int64_t> size, double fill_value, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::full(size, fill_value, opts);
    }, py::arg("size"), py::arg("fill_value"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("rand", [](std::vector<int64_t> size, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::rand(size, opts);
    }, py::arg("size"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("randn", [](std::vector<int64_t> size, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::randn(size, opts);
    }, py::arg("size"), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    m.def("randint", [](int64_t low, int64_t high, std::vector<int64_t> size, py::object dtype, py::object device) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        else opts = opts.dtype(c10::ScalarType::Long);
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        return torch::randint(low, high, size, opts);
    }, py::arg("low"), py::arg("high"), py::arg("size"),
       py::arg("dtype") = py::none(), py::arg("device") = py::none());

    m.def("arange", [](double start, double end, double step, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::arange(start, end, step, opts);
    }, py::arg("start"), py::arg("end"), py::arg("step") = 1.0,
       py::arg("dtype") = py::none(), py::arg("device") = py::none(),
       py::arg("requires_grad") = false);

    m.def("linspace", [](double start, double end, int64_t steps, py::object dtype, py::object device, bool requires_grad) {
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::linspace(start, end, steps, opts);
    }, py::arg("start"), py::arg("end"), py::arg("steps"),
       py::arg("dtype") = py::none(), py::arg("device") = py::none(),
       py::arg("requires_grad") = false);

    m.def("eye", [](int64_t n, py::object m, py::object dtype, py::object device, bool requires_grad) {
        int64_t cols = m.is_none() ? n : m.cast<int64_t>();
        at::TensorOptions opts;
        if (!dtype.is_none()) opts = opts.dtype(dtype.cast<c10::ScalarType>());
        if (!device.is_none()) opts = opts.device(device.cast<c10::Device>());
        opts = opts.requires_grad(requires_grad);
        return torch::eye(n, cols, opts);
    }, py::arg("n"), py::arg("m") = py::none(), py::arg("dtype") = py::none(),
       py::arg("device") = py::none(), py::arg("requires_grad") = false);

    // Global RNG seeding: the C++ default generator (rand/randn/randint,
    // module initialisers that use it), the C library rand() used by the
    // nn.init / multinomial helpers, and Python's `random`.  Previously
    // prometorch.manual_seed only seeded Python's `random` module.
    m.def("manual_seed", [](int64_t seed) {
        at::manual_seed(static_cast<uint64_t>(seed));
        std::srand(static_cast<unsigned>(static_cast<uint64_t>(seed) & 0xffffffffULL));
    }, py::arg("seed"));

    // ============================================================================
    // Operations on Tensors (free functions, autograd-aware)
    // ============================================================================

    m.def("cat", &pyops::cat, py::arg("tensors"), py::arg("dim") = 0);
    m.def("stack", &pyops::stack, py::arg("tensors"), py::arg("dim") = 0);
    m.def("split", &pyops::split, py::arg("tensor"), py::arg("split_size"), py::arg("dim") = 0);
    m.def("chunk", &pyops::chunk, py::arg("tensor"), py::arg("chunks"), py::arg("dim") = 0);

    m.def("mm", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::mm_autograd(a, b); });
    m.def("bmm", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::bmm_autograd(a, b); });
    m.def("matmul", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::matmul_autograd(a, b); });
    m.def("mv", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::mv_autograd(a, b); });
    m.def("dot", [](const at::Tensor& a, const at::Tensor& b) { return torch::autograd::dot_autograd(a, b); });

    m.def("add", [](const at::Tensor& a, const at::Tensor& b, double alpha) { return pyops::add(a, b, alpha); },
          py::arg("input"), py::arg("other"), py::arg("alpha") = 1.0);
    m.def("add", [](const at::Tensor& a, double s) { return pyops::add_s(a, s); }, py::arg("input"), py::arg("other"));
    m.def("sub", [](const at::Tensor& a, const at::Tensor& b, double alpha) { return pyops::sub(a, b, alpha); },
          py::arg("input"), py::arg("other"), py::arg("alpha") = 1.0);
    m.def("sub", [](const at::Tensor& a, double s) { return pyops::sub_s(a, s); }, py::arg("input"), py::arg("other"));
    m.def("mul", [](const at::Tensor& a, const at::Tensor& b) { return pyops::mul(a, b); }, py::arg("input"), py::arg("other"));
    m.def("mul", [](const at::Tensor& a, double s) { return pyops::mul_s(a, s); }, py::arg("input"), py::arg("other"));
    m.def("div", [](const at::Tensor& a, const at::Tensor& b) { return pyops::div(a, b); }, py::arg("input"), py::arg("other"));
    m.def("div", [](const at::Tensor& a, double s) { return pyops::div_s(a, s); }, py::arg("input"), py::arg("other"));
    m.def("pow", [](const at::Tensor& a, const at::Tensor& e) { return pyops::pow_t(a, e); }, py::arg("input"), py::arg("exponent"));
    m.def("pow", [](const at::Tensor& a, double e) { return pyops::pow_s(a, e); }, py::arg("input"), py::arg("exponent"));
    m.def("neg", [](const at::Tensor& t) { return torch::autograd::neg_autograd(t); }, py::arg("input"));
    m.def("abs", [](const at::Tensor& t) { return torch::autograd::abs_autograd(t); }, py::arg("input"));

    m.def("reshape", [](const at::Tensor& t, std::vector<int64_t> shape) { return pyops::reshape(t, shape); },
          py::arg("input"), py::arg("shape"));
    m.def("flatten", &pyops::flatten, py::arg("input"), py::arg("start_dim") = 0, py::arg("end_dim") = -1);
    m.def("transpose", &pyops::transpose, py::arg("input"), py::arg("dim0"), py::arg("dim1"));
    m.def("permute", &pyops::permute, py::arg("input"), py::arg("dims"));
    m.def("unsqueeze", &pyops::unsqueeze, py::arg("input"), py::arg("dim"));
    m.def("squeeze", [](const at::Tensor& t, py::object dim) {
        if (dim.is_none()) return pyops::squeeze(t);
        return pyops::squeeze(t, dim.cast<int64_t>());
    }, py::arg("input"), py::arg("dim") = py::none());

    m.def("sum", [](const at::Tensor& t, py::object dim, bool keepdim) {
        if (dim.is_none()) return pyops::sum(t);
        return pyops::sum(t, dim.cast<int64_t>(), keepdim);
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("keepdim") = false);

    m.def("mean", [](const at::Tensor& t, py::object dim, bool keepdim) {
        if (dim.is_none()) return pyops::mean(t);
        return pyops::mean(t, dim.cast<int64_t>(), keepdim);
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("keepdim") = false);

    m.def("var", [](const at::Tensor& t, py::object dim, bool unbiased, bool keepdim) {
        return pyops::var(t, dim, unbiased, keepdim);
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("unbiased") = true, py::arg("keepdim") = false);
    m.def("std", [](const at::Tensor& t, py::object dim, bool unbiased, bool keepdim) {
        return pyops::std_(t, dim, unbiased, keepdim);
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("unbiased") = true, py::arg("keepdim") = false);

    m.def("max", [](const at::Tensor& t, py::object dim, bool keepdim) -> py::object {
        if (dim.is_none()) return py::cast(pyops::max_all(t));
        auto r = pyops::max_dim(t, dim.cast<int64_t>(), keepdim);
        return py::make_tuple(std::get<0>(r), std::get<1>(r));
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
    m.def("min", [](const at::Tensor& t, py::object dim, bool keepdim) -> py::object {
        if (dim.is_none()) return py::cast(pyops::min_all(t));
        auto r = pyops::min_dim(t, dim.cast<int64_t>(), keepdim);
        return py::make_tuple(std::get<0>(r), std::get<1>(r));
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
    m.def("argmax", [](const at::Tensor& t, py::object dim, bool keepdim) {
        if (dim.is_none()) return t.contiguous().argmax();
        return t.contiguous().argmax(pyops::wrap_dim(dim.cast<int64_t>(), t.dim(), "argmax"), keepdim);
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
    m.def("argmin", [](const at::Tensor& t, py::object dim, bool keepdim) {
        if (dim.is_none()) return t.contiguous().argmin();
        return t.contiguous().argmin(pyops::wrap_dim(dim.cast<int64_t>(), t.dim(), "argmin"), keepdim);
    }, py::arg("input"), py::arg("dim") = py::none(), py::arg("keepdim") = false);

    m.def("sqrt", [](const at::Tensor& t) { return torch::autograd::sqrt_autograd(t); });
    m.def("exp", [](const at::Tensor& t) { return torch::autograd::exp_autograd(t); });
    m.def("log", [](const at::Tensor& t) { return torch::autograd::log_autograd(t); });
    m.def("sin", [](const at::Tensor& t) { return torch::autograd::sin_autograd(t); });
    m.def("cos", [](const at::Tensor& t) { return torch::autograd::cos_autograd(t); });
    m.def("tanh", [](const at::Tensor& t) { return torch::autograd::tanh_autograd(t); });
    m.def("sigmoid", [](const at::Tensor& t) { return torch::autograd::sigmoid_autograd(t); });
    m.def("relu", [](const at::Tensor& t) { return torch::autograd::relu_autograd(t); });
    m.def("softmax", &pyops::softmax, py::arg("input"), py::arg("dim"));
    m.def("log_softmax", &pyops::log_softmax, py::arg("input"), py::arg("dim"));

    m.def("clamp", &pyops::clamp, py::arg("input"), py::arg("min") = py::none(), py::arg("max") = py::none());

    m.def("where", &pyops::where, py::arg("condition"), py::arg("input"), py::arg("other"));

    // ============================================================================
    // Additional Operations for PIR model support
    // ============================================================================

    m.def("cumsum", &pyops::cumsum, py::arg("input"), py::arg("dim"));
    m.def("rsqrt", [](const at::Tensor& t) { return torch::autograd::rsqrt_autograd(t); });
    m.def("norm", &pyops::norm, py::arg("input"), py::arg("p") = py::none(), py::arg("dim") = py::none(),
          py::arg("keepdim") = false);

    m.def("topk", [](const at::Tensor& t, int64_t k, int64_t dim, bool largest, bool sorted) {
        int64_t d = pyops::wrap_dim(dim, t.dim(), "topk");
        if (k < 0 || k > t.size(d)) throw py::index_error("topk: k is out of range");
        auto result = torch::autograd::topk_autograd(pyops::contiguous(t), k, d, largest, sorted);
        return py::make_tuple(std::get<0>(result), std::get<1>(result));
    }, py::arg("input"), py::arg("k"), py::arg("dim") = -1,
       py::arg("largest") = true, py::arg("sorted") = true);

    m.def("sort", [](const at::Tensor& t, int64_t dim, bool descending) {
        int64_t d = pyops::wrap_dim(dim, t.dim(), "sort");
        auto result = torch::autograd::sort_autograd(pyops::contiguous(t), d, descending);
        return py::make_tuple(std::get<0>(result), std::get<1>(result));
    }, py::arg("input"), py::arg("dim") = -1, py::arg("descending") = false);

    m.def("gather", &pyops::gather, py::arg("input"), py::arg("dim"), py::arg("index"));
    m.def("scatter", &pyops::scatter, py::arg("input"), py::arg("dim"), py::arg("index"), py::arg("src"));
    m.def("masked_fill", &pyops::masked_fill, py::arg("input"), py::arg("mask"), py::arg("value"));

    // zeros_like / ones_like keep dtype AND device (device used to be dropped)
    m.def("zeros_like", [](const at::Tensor& t) {
        return torch::zeros(t.sizes(), at::TensorOptions().dtype(t.dtype()).device(t.device()));
    }, py::arg("input"));
    m.def("ones_like", [](const at::Tensor& t) {
        return torch::ones(t.sizes(), at::TensorOptions().dtype(t.dtype()).device(t.device()));
    }, py::arg("input"));

    // from_numpy (copies; see numpy_to_tensor)
    m.def("from_numpy", [](py::array arr) {
        return numpy_to_tensor(arr, false);
    }, py::arg("ndarray"));

    // nan_to_num: dtype-dispatched (the old loop assumed float32 for every dtype).
    // NOTE: the default posinf/neginf (1e4/-1e4) differ from PyTorch (dtype max/lowest);
    // kept unchanged — see audit DECISION NEEDED.
    m.def("nan_to_num", [](const at::Tensor& t, double nan_val, double posinf_val, double neginf_val) {
        pyops::refuse_grad(t, "nan_to_num");
        at::Tensor result = at::native::clone(t.contiguous());
        if (result.requires_grad()) result.set_requires_grad(false);
        if (!c10::isFloatingType(result.dtype())) return result;
        PT_DISPATCH_FLOATING_TYPES(result.dtype(), "nan_to_num", [&] {
            scalar_t* d = result.mutable_data_ptr<scalar_t>();
            const int64_t n = result.numel();
            for (int64_t i = 0; i < n; ++i) {
                const double v = static_cast<double>(d[i]);
                // bit-pattern tests: std::isnan/isinf fold to false under -ffast-math (E2K)
                if (pyfp::is_nan(v)) d[i] = static_cast<scalar_t>(nan_val);
                else if (pyfp::is_inf(v)) d[i] = static_cast<scalar_t>(v > 0 ? posinf_val : neginf_val);
            }
        });
        return result;
    }, py::arg("input"), py::arg("nan") = 0.0, py::arg("posinf") = 1e4, py::arg("neginf") = -1e4);

    // isinf / isnan / isfinite: native dtype-dispatched, stride-safe kernels
    // (the old loops read every dtype as float32 and ignored strides).
    m.def("isinf", [](const at::Tensor& t) {
        if (!c10::isFloatingType(t.dtype())) return torch::zeros(t.sizes(), at::TensorOptions().dtype(c10::ScalarType::Bool));
        return at::native::isinf(t);
    }, py::arg("input"));
    m.def("isnan", [](const at::Tensor& t) {
        if (!c10::isFloatingType(t.dtype())) return torch::zeros(t.sizes(), at::TensorOptions().dtype(c10::ScalarType::Bool));
        return at::native::isnan(t);
    }, py::arg("input"));
    m.def("isfinite", [](const at::Tensor& t) {
        if (!c10::isFloatingType(t.dtype())) return torch::ones(t.sizes(), at::TensorOptions().dtype(c10::ScalarType::Bool));
        return at::native::isfinite(t);
    }, py::arg("input"));

    // multinomial: sampling from (unnormalised) non-negative weights with the
    // C++ default generator (seeded by prometorch.manual_seed).  The old version
    // ignored `replacement`, treated weights as already normalised (weights
    // [1, 1] always gave class 0) and used ::rand().
    m.def("multinomial", [](const at::Tensor& t, int64_t num_samples, bool replacement) {
        if (t.dim() != 1 && t.dim() != 2) throw py::value_error("multinomial: prob_dist must be 1 or 2 dim");
        if (num_samples <= 0) throw py::value_error("multinomial: num_samples must be positive");
        pyops::require_floating(t, "multinomial");
        const bool batched = t.dim() == 2;
        const int64_t rows = batched ? t.size(0) : 1;
        const int64_t ncat = batched ? t.size(1) : t.size(0);
        if (ncat == 0) throw py::value_error("multinomial: number of categories cannot be zero");
        at::Tensor p = t.contiguous().to(c10::ScalarType::Double).contiguous();
        const double* pd = p.data_ptr<double>();
        std::vector<int64_t> shape = batched ? std::vector<int64_t>{rows, num_samples} : std::vector<int64_t>{num_samples};
        at::Tensor out = torch::zeros(shape, at::TensorOptions().dtype(c10::ScalarType::Long));
        int64_t* od = out.mutable_data_ptr<int64_t>();
        auto& gen = at::Generator::getDefault().engine();
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        std::vector<double> w(static_cast<size_t>(ncat));
        for (int64_t r = 0; r < rows; ++r) {
            int64_t nonzero = 0;
            for (int64_t c = 0; c < ncat; ++c) {
                const double v = pd[r * ncat + c];
                if (!pyfp::is_finite(v) || v < 0) throw py::value_error("multinomial: probability tensor contains inf, nan or element < 0");
                w[static_cast<size_t>(c)] = v;
                nonzero += v > 0;
            }
            if (nonzero == 0) throw py::value_error("multinomial: invalid multinomial distribution (sum of probabilities <= 0)");
            if (!replacement && num_samples > nonzero) {
                throw py::value_error("multinomial: cannot sample n_sample > prob_dist.size(-1) samples without replacement");
            }
            for (int64_t s = 0; s < num_samples; ++s) {
                double total = 0.0;
                for (int64_t c = 0; c < ncat; ++c) total += w[static_cast<size_t>(c)];
                const double u = uni(gen) * total;
                double acc = 0.0;
                int64_t chosen = -1;
                for (int64_t c = 0; c < ncat; ++c) {
                    if (w[static_cast<size_t>(c)] <= 0) continue;
                    acc += w[static_cast<size_t>(c)];
                    chosen = c;
                    if (u < acc) break;
                }
                od[r * num_samples + s] = chosen;
                if (!replacement) w[static_cast<size_t>(chosen)] = 0.0;
            }
        }
        return out;
    }, py::arg("input"), py::arg("num_samples"), py::arg("replacement") = false);

    // einsum: any number of operands through the native parser (the old
    // version returned a single operand unchanged whatever the equation was)
    m.def("einsum", [](const std::string& equation, py::args tensors) {
        std::vector<at::Tensor> ts;
        if (tensors.size() == 1 && (py::isinstance<py::list>(tensors[0]) || py::isinstance<py::tuple>(tensors[0]))) {
            ts = tensors[0].cast<std::vector<at::Tensor>>();
        } else {
            for (auto h : tensors) ts.push_back(h.cast<at::Tensor>());
        }
        return pyops::einsum(equation, ts);
    }, py::arg("equation"));

    // ========================================================================
    // CompiledModule — wrapper returned by torch.compile()
    // ========================================================================
    // Holds a CompiledForward graph and exposes __call__ for fast inference.
    // Falls back to the original model for unsupported inputs.

    struct PyCompiledModule {
        std::shared_ptr<torch::nn::Module> cpp_module;  // the C++ module (or built from Python)
        py::object py_module;                            // original Python object (fallback)
        // One plan per input shape; further shapes run uncompiled.
        enum : size_t { kMaxPlans = 8 };
        std::map<std::vector<int64_t>, std::unique_ptr<torch::compile::CompiledForward>> plans;
        torch::compile::CompiledForward* compiled = nullptr;   // the plan used last
        bool trace_failed = false;
        std::string trace_error;

        // Try to extract a C++ module from a Python module wrapper.
        // Many Python nn.Module subclasses have a _cpp attribute pointing to
        // the underlying C++ module.
        static std::shared_ptr<torch::nn::Module> extract_cpp_child(py::object obj) {
            // Direct C++ module?
            try { return obj.cast<std::shared_ptr<torch::nn::Sequential>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::Linear>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::ReLU>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::Sigmoid>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::Tanh>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::GELU>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::SiLU>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::Softmax>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::BatchNorm1d>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::BatchNorm2d>>(); } catch (...) {}
            try { return obj.cast<std::shared_ptr<torch::nn::Module>>(); } catch (...) {}

            // Python wrapper with _cpp attribute?
            if (py::hasattr(obj, "_cpp")) {
                py::object cpp_attr = obj.attr("_cpp");
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::Linear>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::ReLU>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::Sigmoid>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::Tanh>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::GELU>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::SiLU>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::Softmax>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::BatchNorm1d>>(); } catch (...) {}
                try { return cpp_attr.cast<std::shared_ptr<torch::nn::Module>>(); } catch (...) {}
            }
            return nullptr;
        }

        // Build a C++ Sequential from a Python module with _module_list
        static std::shared_ptr<torch::nn::Sequential> build_cpp_sequential(py::object model) {
            if (!py::hasattr(model, "_module_list")) return nullptr;

            py::list modules = model.attr("_module_list");
            auto seq = std::make_shared<torch::nn::Sequential>();
            for (auto& m : modules) {
                auto cpp_child = extract_cpp_child(py::reinterpret_borrow<py::object>(m));
                if (!cpp_child) return nullptr;  // can't convert all children
                seq->add(cpp_child);
            }
            return seq;
        }

        PyCompiledModule(py::object model, py::kwargs opts) : py_module(model) {
            // Try to extract the C++ Module pointer
            // 1. Direct C++ module cast
            try {
                auto seq = model.cast<std::shared_ptr<torch::nn::Sequential>>();
                cpp_module = seq;
                return;
            } catch (...) {}
            try {
                auto mod = model.cast<std::shared_ptr<torch::nn::Module>>();
                cpp_module = mod;
                return;
            } catch (...) {}

            // 2. Python Sequential with _module_list of C++ wrappers
            auto seq = build_cpp_sequential(model);
            if (seq) {
                cpp_module = seq;
                return;
            }

            // 3. Python module with _cpp attribute
            auto child = extract_cpp_child(model);
            if (child) {
                cpp_module = child;
                return;
            }
            // If all extraction fails, we'll use fallback mode
        }

        // PromePile records no graph: a call that needs gradients goes to the model.
        bool needs_grad(const at::Tensor& input) const {
            if (!torch::autograd::GradMode::is_enabled()) return false;
            if (input.requires_grad()) return true;
            for (auto* p : cpp_module->parameters(/*recurse=*/true))
                if (p && p->defined() && p->data().requires_grad()) return true;
            return false;
        }

        at::Tensor call(const at::Tensor& input) {
            if (cpp_module && !trace_failed && !needs_grad(input)) {
                auto it = plans.find(input.sizes().vec());
                if (it == plans.end() && plans.size() < kMaxPlans) {
                    auto plan = std::make_unique<torch::compile::CompiledForward>();
                    try {
                        plan->compile(*cpp_module, input);
                        it = plans.emplace(input.sizes().vec(), std::move(plan)).first;
                    } catch (const std::exception& e) {
                        trace_failed = true;
                        trace_error = e.what();
                        if (PyErr_WarnEx(PyExc_UserWarning,
                                ("prometorch.compile: running the model uncompiled: " + trace_error).c_str(), 1) < 0)
                            throw py::error_already_set();
                    }
                }
                if (it != plans.end()) {
                    compiled = it->second.get();
                    return compiled->run(input);
                }
            }
            return py_module(input).cast<at::Tensor>();
        }

        std::string repr() const {
            std::ostringstream oss;
            oss << "CompiledModule(";
            if (compiled && compiled->is_compiled()) {
                oss << "compiled, ops=" << compiled->num_ops()
                    << ", buffers=" << compiled->num_buffers()
                    << ", mem=" << (compiled->total_buffer_bytes() / 1024) << "KB"
                    << ", compile_time=" << compiled->compile_time_us() << "us";
            } else if (trace_failed) {
                oss << "fallback mode — " << trace_error;
            } else {
                oss << "not yet traced — call with input to compile";
            }
            oss << ")";
            return oss.str();
        }
    };

    py::class_<PyCompiledModule, std::shared_ptr<PyCompiledModule>>(m, "CompiledModule")
        .def("__call__", &PyCompiledModule::call, py::arg("input"))
        .def("forward", &PyCompiledModule::call, py::arg("input"))
        .def("__repr__", &PyCompiledModule::repr)
        .def_property_readonly("is_compiled", [](const PyCompiledModule& self) {
            return self.compiled && self.compiled->is_compiled();
        })
        .def_property_readonly("num_ops", [](const PyCompiledModule& self) -> int64_t {
            return self.compiled ? static_cast<int64_t>(self.compiled->num_ops()) : 0;
        })
        .def_property_readonly("num_buffers", [](const PyCompiledModule& self) -> int64_t {
            return self.compiled ? static_cast<int64_t>(self.compiled->num_buffers()) : 0;
        })
        .def_property_readonly("compile_time_us", [](const PyCompiledModule& self) -> int64_t {
            return self.compiled ? self.compiled->compile_time_us() : 0;
        })
        .def_property_readonly("total_buffer_bytes", [](const PyCompiledModule& self) -> int64_t {
            return self.compiled ? static_cast<int64_t>(self.compiled->total_buffer_bytes()) : 0;
        });

    // compile: trace model forward and return a CompiledModule
    m.def("compile", [](py::object model, py::kwargs kwargs) {
        return std::make_shared<PyCompiledModule>(model, kwargs);
    }, py::arg("model"),
    "Compile a model for fast inference using PromePile JIT.\n"
    "Returns a CompiledModule that builds a plan per input shape on first use and\n"
    "executes it with pre-allocated buffers and fused ops. Calls that need\n"
    "gradients run the original model; so do models PromePile has no kernel for\n"
    "(with a UserWarning).");

    // ========================================================================
    // PackedSequence & RNN Utilities
    // ========================================================================

    using torch::nn::utils::rnn::PackedSequence;

    py::class_<PackedSequence>(m, "PackedSequence")
        .def(py::init<>())
        // ВАЖНО: default-construct at::Tensor() в py::arg(...) = at::Tensor()
        // ломал module-init с PT_CHECK(defined()) — pybind11 eagerly зовёт
        // __repr__ на default arg, который дёргает .numel() и т.д.
        // Поэтому передаём ВСЕ 4 аргумента обязательными.
        .def(py::init<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(),
             py::arg("data"), py::arg("batch_sizes"),
             py::arg("sorted_indices"),
             py::arg("unsorted_indices"))
        .def_readwrite("data", &PackedSequence::data)
        .def_readwrite("batch_sizes", &PackedSequence::batch_sizes)
        .def_readwrite("sorted_indices", &PackedSequence::sorted_indices)
        .def_readwrite("unsorted_indices", &PackedSequence::unsorted_indices)
        .def("__repr__", [](const PackedSequence& ps) {
            std::ostringstream oss;
            oss << "PackedSequence(data=tensor(shape=[";
            if (ps.data.defined()) {
                auto s = ps.data.sizes();
                for (size_t i = 0; i < s.size(); ++i) {
                    if (i > 0) oss << ", ";
                    oss << s[i];
                }
            }
            oss << "]), batch_sizes=tensor(shape=[";
            if (ps.batch_sizes.defined()) {
                oss << ps.batch_sizes.numel();
            }
            oss << "]))";
            return oss.str();
        });

    // pack_padded_sequence
    m.def("pack_padded_sequence", [](const at::Tensor& input,
                                      const at::Tensor& lengths,
                                      bool batch_first,
                                      bool enforce_sorted) {
        return torch::nn::utils::rnn::pack_padded_sequence(
            input, lengths, batch_first, enforce_sorted);
    }, py::arg("input"), py::arg("lengths"),
       py::arg("batch_first") = false, py::arg("enforce_sorted") = true);

    // pad_packed_sequence
    m.def("pad_packed_sequence", [](const PackedSequence& sequence,
                                     bool batch_first,
                                     float padding_value,
                                     int64_t total_length) {
        auto [padded, lengths] = torch::nn::utils::rnn::pad_packed_sequence(
            sequence, batch_first, padding_value, total_length);
        return py::make_tuple(padded, lengths);
    }, py::arg("sequence"),
       py::arg("batch_first") = false, py::arg("padding_value") = 0.0f,
       py::arg("total_length") = 0);

    // pad_sequence
    m.def("pad_sequence", [](const std::vector<at::Tensor>& sequences,
                              bool batch_first,
                              float padding_value) {
        return torch::nn::utils::rnn::pad_sequence(
            sequences, batch_first, padding_value);
    }, py::arg("sequences"),
       py::arg("batch_first") = false, py::arg("padding_value") = 0.0f);

    // pack_sequence
    m.def("pack_sequence", [](const std::vector<at::Tensor>& sequences,
                               bool enforce_sorted) {
        return torch::nn::utils::rnn::pack_sequence(sequences, enforce_sorted);
    }, py::arg("sequences"), py::arg("enforce_sorted") = true);

    // Note: no_grad context manager is defined in autograd_bindings.cpp
}
