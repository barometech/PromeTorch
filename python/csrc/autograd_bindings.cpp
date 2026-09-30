// ============================================================================
// PromeTorch Python Bindings - Autograd
// ============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include "aten/src/ATen/ATen.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/grad_mode.h"

namespace py = pybind11;

// ============================================================================
// Python-friendly wrappers around real C++ GradMode guards
// ============================================================================
// We need thin wrappers because the C++ guards are non-copyable RAII objects.
// These wrappers delegate to torch::autograd::GradMode directly.
//
// BUG-C9 FIX: Added `restored_` flag to prevent double-restore.
// Without it, __exit__() restores prev_enabled_, then the destructor
// restores it AGAIN — which can flip grad mode to the wrong state if
// another guard was entered/exited between __exit__ and destruction.

class PyNoGradGuard {
public:
    PyNoGradGuard()
        : prev_enabled_(torch::autograd::GradMode::is_enabled())
        , restored_(false) {
        torch::autograd::GradMode::set_enabled(false);
    }

    ~PyNoGradGuard() {
        if (!restored_) {
            torch::autograd::GradMode::set_enabled(prev_enabled_);
        }
    }

    // __enter__ must return self for Python context manager protocol
    PyNoGradGuard& enter() { return *this; }

    void exit(py::object, py::object, py::object) {
        if (!restored_) {
            torch::autograd::GradMode::set_enabled(prev_enabled_);
            restored_ = true;
        }
    }

private:
    bool prev_enabled_;
    bool restored_;
};

class PyEnableGradGuard {
public:
    PyEnableGradGuard()
        : prev_enabled_(torch::autograd::GradMode::is_enabled())
        , restored_(false) {
        torch::autograd::GradMode::set_enabled(true);
    }

    ~PyEnableGradGuard() {
        if (!restored_) {
            torch::autograd::GradMode::set_enabled(prev_enabled_);
        }
    }

    // __enter__ must return self for Python context manager protocol
    PyEnableGradGuard& enter() { return *this; }

    void exit(py::object, py::object, py::object) {
        if (!restored_) {
            torch::autograd::GradMode::set_enabled(prev_enabled_);
            restored_ = true;
        }
    }

private:
    bool prev_enabled_;
    bool restored_;
};

// ============================================================================
// Autograd Bindings
// ============================================================================

void init_autograd_bindings(py::module& m) {

    // GradMode - delegates to the REAL C++ torch::autograd::GradMode
    py::class_<torch::autograd::GradMode>(m, "GradMode")
        .def_static("is_enabled", &torch::autograd::GradMode::is_enabled)
        .def_static("set_enabled", &torch::autograd::GradMode::set_enabled);

    // no_grad context manager
    py::class_<PyNoGradGuard>(m, "no_grad")
        .def(py::init<>())
        .def("__enter__", &PyNoGradGuard::enter, py::return_value_policy::reference)
        .def("__exit__", &PyNoGradGuard::exit);

    // enable_grad context manager
    py::class_<PyEnableGradGuard>(m, "enable_grad")
        .def(py::init<>())
        .def("__enter__", &PyEnableGradGuard::enter, py::return_value_policy::reference)
        .def("__exit__", &PyEnableGradGuard::exit);

    // is_grad_enabled - delegates to real GradMode
    m.def("is_grad_enabled", &torch::autograd::GradMode::is_enabled);
    m.def("set_grad_enabled", &torch::autograd::GradMode::set_enabled);

    // backward function - uses tensor_backward from autograd.h
    m.def("backward", [](const at::Tensor& tensor, py::object grad_tensor,
                         bool retain_graph, bool create_graph) {
        // PyTorch raises for a root without grad; the engine silently did nothing.
        if (!tensor.requires_grad()) {
            throw std::runtime_error("element 0 of tensors does not require grad and does not have a grad_fn");
        }
        if (grad_tensor.is_none()) {
            torch::autograd::tensor_backward(tensor, at::Tensor(), retain_graph, create_graph);
        } else {
            torch::autograd::tensor_backward(tensor, grad_tensor.cast<at::Tensor>(), retain_graph, create_graph);
        }
    }, py::arg("tensor"), py::arg("grad_tensor") = py::none(),
       py::arg("retain_graph") = false, py::arg("create_graph") = false);

    // grad function (compute gradients without accumulating).
    // Python contract (PyTorch): an input that the outputs do not depend on is an
    // error unless allow_unused=True, in which case its gradient is None.  The
    // binding used to return undefined-tensor sentinels (repr() raised) and did
    // not expose allow_unused at all.
    m.def("grad", [](py::object outputs, py::object inputs,
                     py::object grad_outputs, bool retain_graph, bool create_graph,
                     bool allow_unused) {
        auto as_list = [](py::object o) {
            std::vector<at::Tensor> v;
            if (o.is_none()) return v;
            if (py::isinstance<at::Tensor>(o)) { v.push_back(o.cast<at::Tensor>()); return v; }
            return o.cast<std::vector<at::Tensor>>();
        };
        std::vector<at::Tensor> outs = as_list(outputs);
        std::vector<at::Tensor> ins = as_list(inputs);
        std::vector<at::Tensor> gouts = as_list(grad_outputs);
        if (outs.empty() || ins.empty()) throw py::value_error("grad requires non-empty outputs and inputs");
        for (const auto& o : outs) {
            if (!o.requires_grad()) {
                throw std::runtime_error("element 0 of tensors does not require grad and does not have a grad_fn");
            }
        }
        for (const auto& i : ins) {
            if (!i.requires_grad()) throw std::runtime_error("One of the differentiated Tensors does not require grad");
        }
        if (!gouts.empty() && gouts.size() != outs.size()) {
            throw py::value_error("grad_outputs must have the same length as outputs");
        }
        auto res = torch::autograd::grad(outs, ins, gouts, retain_graph, create_graph, allow_unused);
        py::tuple out(ins.size());
        for (size_t k = 0; k < ins.size(); ++k) {
            if (k < res.size() && res[k].defined()) {
                out[k] = py::cast(res[k]);
            } else if (allow_unused) {
                out[k] = py::none();
            } else {
                throw std::runtime_error(
                    "One of the differentiated Tensors appears to not have been used in the graph "
                    "(or its gradient was not produced). Set allow_unused=True if this is the desired behavior.");
            }
        }
        return out;
    }, py::arg("outputs"), py::arg("inputs"), py::arg("grad_outputs") = py::none(),
       py::arg("retain_graph") = false, py::arg("create_graph") = false,
       py::arg("allow_unused") = false);
}
