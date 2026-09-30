// ============================================================================
// PromeTorch Python Bindings - Automatic Mixed Precision (torch::amp)
// ============================================================================
// Exposes the real C++ AMP machinery as prometorch._C.amp:
//   * thread-local autocast state (the state read by the Linear / Conv2d
//     autocast preamble), so prometorch.amp.autocast actually switches it;
//   * torch::amp::GradScaler, operating on the C++ optimizers bound in
//     optim_bindings.cpp (their Parameters share TensorImpl/grad with the
//     Python tensors, so unscale_ writes the Python-visible .grad).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "aten/src/ATen/ATen.h"
#include "torch/amp/amp.h"
#include "torch/optim/optimizer.h"

#include <string>

namespace py = pybind11;

namespace {

// "cuda" / "cuda:1" / "cpu" / DeviceType / device -> DeviceType (autocast keys by type).
c10::DeviceType amp_device_type(const py::object& dev) {
    if (py::isinstance<c10::DeviceType>(dev)) return dev.cast<c10::DeviceType>();
    if (py::isinstance<c10::Device>(dev)) return dev.cast<c10::Device>().type();
    if (py::isinstance<py::str>(dev)) {
        std::string s = dev.cast<std::string>();
        const auto colon = s.find(':');
        if (colon != std::string::npos) s = s.substr(0, colon);
        if (s == "cuda") return c10::DeviceType::CUDA;
        if (s == "cpu") return c10::DeviceType::CPU;
        throw py::value_error("autocast: unsupported device_type '" + s +
                              "' (supported: 'cuda', 'cpu')");
    }
    throw py::type_error("autocast: device_type must be a str, DeviceType or device");
}

} // namespace

void init_amp_bindings(py::module& m) {
    py::module amp = m.def_submodule("amp", "Automatic mixed precision (C++ torch::amp)");

    amp.def("is_autocast_enabled", [](const py::object& dev) {
        return torch::amp::is_autocast_enabled(amp_device_type(dev));
    }, py::arg("device_type") = "cuda");
    amp.def("set_autocast_enabled", [](const py::object& dev, bool enabled) {
        torch::amp::set_autocast_enabled(amp_device_type(dev), enabled);
    }, py::arg("device_type"), py::arg("enabled"));
    amp.def("get_autocast_dtype", [](const py::object& dev) {
        return torch::amp::get_autocast_dtype(amp_device_type(dev));
    }, py::arg("device_type") = "cuda");
    amp.def("set_autocast_dtype", [](const py::object& dev, c10::ScalarType dtype) {
        torch::amp::set_autocast_dtype(amp_device_type(dev), dtype);
    }, py::arg("device_type"), py::arg("dtype"));

    using torch::amp::GradScaler;
    py::class_<GradScaler>(amp, "GradScaler")
        .def(py::init([](double init_scale, double growth_factor, double backoff_factor,
                         int growth_interval, bool enabled) {
            torch::amp::GradScalerOptions o;
            o.init_scale = init_scale;
            o.growth_factor = growth_factor;
            o.backoff_factor = backoff_factor;
            o.growth_interval = growth_interval;
            o.enabled = enabled;
            return GradScaler(o);
        }), py::arg("init_scale") = 65536.0, py::arg("growth_factor") = 2.0,
            py::arg("backoff_factor") = 0.5, py::arg("growth_interval") = 2000,
            py::arg("enabled") = true)
        .def("scale", &GradScaler::scale, py::arg("loss"))
        .def("unscale_", &GradScaler::unscale, py::arg("optimizer"))
        .def("step", &GradScaler::step, py::arg("optimizer"),
             "Unscale (if needed) and run optimizer.step() unless its gradients contain "
             "inf/nan. Returns True if the optimizer stepped.")
        .def("update", [](GradScaler& s, py::object new_scale) {
            if (new_scale.is_none()) s.update();
            else s.update(new_scale.cast<double>());
        }, py::arg("new_scale") = py::none())
        .def("get_scale", &GradScaler::get_scale)
        .def("is_enabled", &GradScaler::is_enabled)
        .def("found_inf", [](const GradScaler& s) { return s.found_inf(); })
        .def("get_growth_factor", &GradScaler::get_growth_factor)
        .def("set_growth_factor", &GradScaler::set_growth_factor)
        .def("get_backoff_factor", &GradScaler::get_backoff_factor)
        .def("set_backoff_factor", &GradScaler::set_backoff_factor)
        .def("get_growth_interval", &GradScaler::get_growth_interval)
        .def("set_growth_interval", &GradScaler::set_growth_interval)
        .def("get_growth_tracker", &GradScaler::get_growth_tracker)
        // Same keys as torch.amp.GradScaler.state_dict()
        .def("state_dict", [](const GradScaler& s) {
            py::dict d;
            d["scale"] = s.get_scale();
            d["growth_factor"] = s.get_growth_factor();
            d["backoff_factor"] = s.get_backoff_factor();
            d["growth_interval"] = s.get_growth_interval();
            d["_growth_tracker"] = s.get_growth_tracker();
            return d;
        })
        .def("load_state_dict", [](GradScaler& s, const py::dict& d) {
            if (!d.contains("scale") || !d.contains("_growth_tracker")) {
                throw py::key_error("GradScaler.load_state_dict: 'scale' and '_growth_tracker' are required");
            }
            if (d.contains("growth_factor")) s.set_growth_factor(d["growth_factor"].cast<double>());
            if (d.contains("backoff_factor")) s.set_backoff_factor(d["backoff_factor"].cast<double>());
            if (d.contains("growth_interval")) s.set_growth_interval(d["growth_interval"].cast<int>());
            s.load_state_dict(GradScaler::State(d["scale"].cast<double>(),
                                                d["_growth_tracker"].cast<int>()));
        }, py::arg("state_dict"));
}
