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

    // grad function (compute gradients without accumulating into .grad)
    // torch.autograd.grad-compatible: outputs/inputs may be a Tensor or a
    // sequence, grad_outputs may contain None, retain_graph defaults to
    // create_graph, allow_unused -> None for inputs not reached from outputs.
    // Returns a tuple with None for undefined gradients (an undefined C++
    // tensor cannot be converted to a Python Tensor).
    m.def("grad", [](py::object outputs, py::object inputs, py::object grad_outputs,
                     py::object retain_graph, bool create_graph, bool allow_unused) {
        auto to_tensors = [](py::object o, const char* what) {
            std::vector<at::Tensor> v;
            if (py::isinstance<at::Tensor>(o)) {
                v.push_back(o.cast<at::Tensor>());
                return v;
            }
            for (auto item : o) {
                if (item.is_none()) {
                    throw py::type_error(std::string("grad: ") + what + " must not contain None");
                }
                v.push_back(item.cast<at::Tensor>());
            }
            return v;
        };
        std::vector<at::Tensor> outs = to_tensors(outputs, "outputs");
        std::vector<at::Tensor> ins = to_tensors(inputs, "inputs");
        std::vector<at::Tensor> grad_out;
        if (!grad_outputs.is_none()) {
            if (py::isinstance<at::Tensor>(grad_outputs)) {
                grad_out.push_back(grad_outputs.cast<at::Tensor>());
            } else {
                for (auto item : grad_outputs) {
                    grad_out.push_back(item.is_none() ? at::Tensor() : item.cast<at::Tensor>());
                }
            }
        }
        const bool retain = retain_graph.is_none() ? create_graph : retain_graph.cast<bool>();
        auto result = torch::autograd::grad(outs, ins, grad_out, retain, create_graph, allow_unused);
        py::tuple out(result.size());
        for (size_t i = 0; i < result.size(); ++i) {
            out[i] = result[i].defined() ? py::cast(result[i]) : py::none();
        }
        return out;
    }, py::arg("outputs"), py::arg("inputs"), py::arg("grad_outputs") = py::none(),
       py::arg("retain_graph") = py::none(), py::arg("create_graph") = false,
       py::arg("allow_unused") = false);
}
