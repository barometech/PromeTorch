// ============================================================================
// PromeTorch Python Bindings - Neural Network (Full)
// ============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>
#include <sstream>
#include <functional>
#include <utility>
#include <cmath>

#include "aten/src/ATen/ATen.h"
#include "torch/nn/nn.h"
#include "torch/serialization.h"
#include "torch/csrc/autograd/autograd.h"

#include "py_fp.h"
#include "py_ops.h"
#include "py_losses.h"

namespace py = pybind11;
namespace ag = torch::autograd;

// ============================================================================
// NN Module Bindings (Full)
// ============================================================================

void init_nn_bindings(py::module& m) {

    // Base Module class
    py::class_<torch::nn::Module, std::shared_ptr<torch::nn::Module>>(m, "Module")
        .def("train", [](torch::nn::Module& self, bool mode) {
            self.train(mode);
        }, py::arg("mode") = true)
        .def("eval", &torch::nn::Module::eval)
        .def("zero_grad", &torch::nn::Module::zero_grad)
        .def("parameters", [](torch::nn::Module& self) {
            std::vector<at::Tensor> params;
            for (auto* p : self.parameters()) {
                params.push_back(p->data());
            }
            return params;
        })
        .def("named_parameters", [](torch::nn::Module& self) {
            std::vector<std::pair<std::string, at::Tensor>> params;
            for (auto& np : self.named_parameters()) {
                params.push_back(std::make_pair(np.first, np.second->data()));
            }
            return params;
        })
        .def("name", &torch::nn::Module::name)
        .def("is_training", &torch::nn::Module::is_training)
        .def("to", [](torch::nn::Module& self, const std::string& device_str) {
            c10::Device device(device_str);
            self.to(device);
        }, py::arg("device"))
        .def("to", [](torch::nn::Module& self, const c10::Device& device) {
            self.to(device);
        }, py::arg("device"))
        .def("to", [](torch::nn::Module& self, c10::ScalarType dtype) {
            self.to(dtype);
        }, py::arg("dtype"))
        .def("cuda", [](torch::nn::Module& self, int device_index) {
            self.to(c10::Device(c10::DeviceType::CUDA, device_index));
        }, py::arg("device") = 0)
        .def("cpu", [](torch::nn::Module& self) {
            self.to(c10::Device(c10::DeviceType::CPU));
        })
        .def("state_dict", [](torch::nn::Module& self) {
            return self.state_dict();
        })
        .def("load_state_dict", [](torch::nn::Module& self,
                const std::unordered_map<std::string, at::Tensor>& state_dict, bool strict) {
            self.load_state_dict(state_dict, strict);
        }, py::arg("state_dict"), py::arg("strict") = true)
        .def("__repr__", [](torch::nn::Module& self) {
            return torch::nn::module_repr(self);
        })
        .def("children", [](torch::nn::Module& self) {
            std::vector<std::shared_ptr<torch::nn::Module>> result;
            for (auto& nc : self.named_children()) {
                result.push_back(nc.second);
            }
            return result;
        })
        .def("named_children", [](torch::nn::Module& self) {
            return self.named_children();
        })
        // forward / __call__ on the base class (virtual dispatch). A module that
        // reaches Python as a plain torch::nn::Module because its C++ class is not
        // registered — e.g. prometorch.vision.mobilenet_v2() — had neither, so it
        // could not be run from Python at all (audit PT-AUDIT-A07-046).
        .def("forward", [](torch::nn::Module& self, const at::Tensor& x) { return self.forward(x); },
             py::arg("input"))
        .def("__call__", [](torch::nn::Module& self, const at::Tensor& x) { return self.forward(x); },
             py::arg("input"));

    // ========================================================================
    // Sequential container
    // ========================================================================
    py::class_<torch::nn::Sequential, torch::nn::Module, std::shared_ptr<torch::nn::Sequential>>(m, "Sequential")
        .def(py::init<>())
        .def(py::init([](py::args modules) {
            auto seq = std::make_shared<torch::nn::Sequential>();
            for (auto& m : modules) {
                auto mod = m.cast<std::shared_ptr<torch::nn::Module>>();
                seq->add(mod);
            }
            return seq;
        }))
        .def("add", [](torch::nn::Sequential& self, std::shared_ptr<torch::nn::Module> module) {
            self.add(module);
        })
        .def("forward", &torch::nn::Sequential::forward)
        .def("__call__", &torch::nn::Sequential::forward)
        .def("__len__", &torch::nn::Sequential::size)
        .def("__getitem__", [](torch::nn::Sequential& self, size_t index) {
            return self[index];
        });

    // ========================================================================
    // ModuleList container
    // ========================================================================
    py::class_<torch::nn::ModuleList, torch::nn::Module, std::shared_ptr<torch::nn::ModuleList>>(m, "ModuleList")
        .def(py::init<>())
        .def(py::init([](py::list modules) {
            auto ml = std::make_shared<torch::nn::ModuleList>();
            for (auto& m : modules) {
                auto mod = m.cast<std::shared_ptr<torch::nn::Module>>();
                ml->append(mod);
            }
            return ml;
        }))
        .def("append", [](torch::nn::ModuleList& self, std::shared_ptr<torch::nn::Module> module) {
            self.append(module);
        })
        .def("__len__", &torch::nn::ModuleList::size)
        .def("__getitem__", [](torch::nn::ModuleList& self, size_t index) {
            return self[index];
        });

    // ========================================================================
    // Linear layer
    // ========================================================================
    py::class_<torch::nn::Linear, torch::nn::Module, std::shared_ptr<torch::nn::Linear>>(m, "Linear")
        .def(py::init<int64_t, int64_t, bool>(),
             py::arg("in_features"), py::arg("out_features"), py::arg("bias") = true)
        .def("forward", &torch::nn::Linear::forward)
        .def("__call__", &torch::nn::Linear::forward)
        .def_property_readonly("in_features", &torch::nn::Linear::in_features)
        .def_property_readonly("out_features", &torch::nn::Linear::out_features)
        .def_property_readonly("weight", [](torch::nn::Linear& self) {
            auto* p = self.get_parameter("weight");
            return p ? p->data() : at::Tensor();
        })
        .def_property_readonly("bias", [](torch::nn::Linear& self) -> py::object {
            auto* p = self.get_parameter("bias");
            if (p && p->data().defined()) {
                return py::cast(p->data());
            }
            return py::none();
        });

    // ========================================================================
    // Activation functions as modules
    // ========================================================================
    py::class_<torch::nn::ReLU, torch::nn::Module, std::shared_ptr<torch::nn::ReLU>>(m, "ReLU")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", &torch::nn::ReLU::forward)
        .def("__call__", &torch::nn::ReLU::forward);

    py::class_<torch::nn::ReLU6, torch::nn::Module, std::shared_ptr<torch::nn::ReLU6>>(m, "ReLU6")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", &torch::nn::ReLU6::forward)
        .def("__call__", &torch::nn::ReLU6::forward);

    py::class_<torch::nn::LeakyReLU, torch::nn::Module, std::shared_ptr<torch::nn::LeakyReLU>>(m, "LeakyReLU")
        .def(py::init<double, bool>(), py::arg("negative_slope") = 0.01, py::arg("inplace") = false)
        .def("forward", &torch::nn::LeakyReLU::forward)
        .def("__call__", &torch::nn::LeakyReLU::forward);

    py::class_<torch::nn::PReLU, torch::nn::Module, std::shared_ptr<torch::nn::PReLU>>(m, "PReLU")
        .def(py::init<int64_t, double>(), py::arg("num_parameters") = 1, py::arg("init") = 0.25)
        .def("forward", &torch::nn::PReLU::forward)
        .def("__call__", &torch::nn::PReLU::forward);

    py::class_<torch::nn::ELU, torch::nn::Module, std::shared_ptr<torch::nn::ELU>>(m, "ELU")
        .def(py::init<double, bool>(), py::arg("alpha") = 1.0, py::arg("inplace") = false)
        .def("forward", &torch::nn::ELU::forward)
        .def("__call__", &torch::nn::ELU::forward);

    py::class_<torch::nn::SELU, torch::nn::Module, std::shared_ptr<torch::nn::SELU>>(m, "SELU")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", &torch::nn::SELU::forward)
        .def("__call__", &torch::nn::SELU::forward);

    py::class_<torch::nn::Sigmoid, torch::nn::Module, std::shared_ptr<torch::nn::Sigmoid>>(m, "Sigmoid")
        .def(py::init<>())
        .def("forward", &torch::nn::Sigmoid::forward)
        .def("__call__", &torch::nn::Sigmoid::forward);

    py::class_<torch::nn::Tanh, torch::nn::Module, std::shared_ptr<torch::nn::Tanh>>(m, "Tanh")
        .def(py::init<>())
        .def("forward", &torch::nn::Tanh::forward)
        .def("__call__", &torch::nn::Tanh::forward);

    py::class_<torch::nn::Softmax, torch::nn::Module, std::shared_ptr<torch::nn::Softmax>>(m, "Softmax")
        .def(py::init<int64_t>(), py::arg("dim") = -1)
        .def("forward", &torch::nn::Softmax::forward)
        .def("__call__", &torch::nn::Softmax::forward);

    py::class_<torch::nn::LogSoftmax, torch::nn::Module, std::shared_ptr<torch::nn::LogSoftmax>>(m, "LogSoftmax")
        .def(py::init<int64_t>(), py::arg("dim") = -1)
        .def("forward", &torch::nn::LogSoftmax::forward)
        .def("__call__", &torch::nn::LogSoftmax::forward);

    py::class_<torch::nn::GELU, torch::nn::Module, std::shared_ptr<torch::nn::GELU>>(m, "GELU")
        .def(py::init<std::string>(), py::arg("approximate") = "none")
        .def("forward", &torch::nn::GELU::forward)
        .def("__call__", &torch::nn::GELU::forward);

    py::class_<torch::nn::SiLU, torch::nn::Module, std::shared_ptr<torch::nn::SiLU>>(m, "SiLU")
        .def(py::init<>())
        .def("forward", &torch::nn::SiLU::forward)
        .def("__call__", &torch::nn::SiLU::forward);

    py::class_<torch::nn::Mish, torch::nn::Module, std::shared_ptr<torch::nn::Mish>>(m, "Mish")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", &torch::nn::Mish::forward)
        .def("__call__", &torch::nn::Mish::forward);

    py::class_<torch::nn::Softplus, torch::nn::Module, std::shared_ptr<torch::nn::Softplus>>(m, "Softplus")
        .def(py::init<double, double>(), py::arg("beta") = 1.0, py::arg("threshold") = 20.0)
        .def("forward", &torch::nn::Softplus::forward)
        .def("__call__", &torch::nn::Softplus::forward);

    py::class_<torch::nn::Softsign, torch::nn::Module, std::shared_ptr<torch::nn::Softsign>>(m, "Softsign")
        .def(py::init<>())
        .def("forward", &torch::nn::Softsign::forward)
        .def("__call__", &torch::nn::Softsign::forward);

    py::class_<torch::nn::Hardtanh, torch::nn::Module, std::shared_ptr<torch::nn::Hardtanh>>(m, "Hardtanh")
        .def(py::init<double, double, bool>(),
             py::arg("min_val") = -1.0, py::arg("max_val") = 1.0, py::arg("inplace") = false)
        .def("forward", &torch::nn::Hardtanh::forward)
        .def("__call__", &torch::nn::Hardtanh::forward);

    py::class_<torch::nn::Hardsigmoid, torch::nn::Module, std::shared_ptr<torch::nn::Hardsigmoid>>(m, "Hardsigmoid")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", &torch::nn::Hardsigmoid::forward)
        .def("__call__", &torch::nn::Hardsigmoid::forward);

    py::class_<torch::nn::Hardswish, torch::nn::Module, std::shared_ptr<torch::nn::Hardswish>>(m, "Hardswish")
        .def(py::init<bool>(), py::arg("inplace") = false)
        .def("forward", &torch::nn::Hardswish::forward)
        .def("__call__", &torch::nn::Hardswish::forward);

    // ========================================================================
    // Dropout
    // ========================================================================
    py::class_<torch::nn::Dropout, torch::nn::Module, std::shared_ptr<torch::nn::Dropout>>(m, "Dropout")
        .def(py::init<double, bool>(), py::arg("p") = 0.5, py::arg("inplace") = false)
        .def("forward", &torch::nn::Dropout::forward)
        .def("__call__", &torch::nn::Dropout::forward);

    // ========================================================================
    // Normalization
    // ========================================================================
    py::class_<torch::nn::BatchNorm1d, torch::nn::Module, std::shared_ptr<torch::nn::BatchNorm1d>>(m, "BatchNorm1d")
        .def(py::init<int64_t, double, double, bool, bool>(),
             py::arg("num_features"), py::arg("eps") = 1e-5, py::arg("momentum") = 0.1,
             py::arg("affine") = true, py::arg("track_running_stats") = true)
        .def("forward", &torch::nn::BatchNorm1d::forward)
        .def("__call__", &torch::nn::BatchNorm1d::forward);

    py::class_<torch::nn::BatchNorm2d, torch::nn::Module, std::shared_ptr<torch::nn::BatchNorm2d>>(m, "BatchNorm2d")
        .def(py::init<int64_t, double, double, bool, bool>(),
             py::arg("num_features"), py::arg("eps") = 1e-5, py::arg("momentum") = 0.1,
             py::arg("affine") = true, py::arg("track_running_stats") = true)
        .def("forward", &torch::nn::BatchNorm2d::forward)
        .def("__call__", &torch::nn::BatchNorm2d::forward);

    py::class_<torch::nn::LayerNorm, torch::nn::Module, std::shared_ptr<torch::nn::LayerNorm>>(m, "LayerNorm")
        .def(py::init<std::vector<int64_t>, double, bool>(),
             py::arg("normalized_shape"), py::arg("eps") = 1e-5, py::arg("elementwise_affine") = true)
        .def("forward", &torch::nn::LayerNorm::forward)
        .def("__call__", &torch::nn::LayerNorm::forward);

    // ========================================================================
    // Convolution
    // ========================================================================
    py::class_<torch::nn::Conv2d, torch::nn::Module, std::shared_ptr<torch::nn::Conv2d>>(m, "Conv2d")
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool>(),
             py::arg("in_channels"), py::arg("out_channels"), py::arg("kernel_size"),
             py::arg("stride") = 1, py::arg("padding") = 0, py::arg("dilation") = 1,
             py::arg("groups") = 1, py::arg("bias") = true)
        .def("forward", &torch::nn::Conv2d::forward)
        .def("__call__", &torch::nn::Conv2d::forward)
        .def_property_readonly("weight", [](torch::nn::Conv2d& self) {
            auto* p = self.get_parameter("weight");
            return p ? p->data() : at::Tensor();
        });

    // ========================================================================
    // Pooling
    // ========================================================================
    py::class_<torch::nn::MaxPool2d, torch::nn::Module, std::shared_ptr<torch::nn::MaxPool2d>>(m, "MaxPool2d")
        .def(py::init<int64_t, int64_t, int64_t>(),
             py::arg("kernel_size"), py::arg("stride") = 0, py::arg("padding") = 0)
        .def("forward", &torch::nn::MaxPool2d::forward)
        .def("__call__", &torch::nn::MaxPool2d::forward);

    py::class_<torch::nn::AvgPool2d, torch::nn::Module, std::shared_ptr<torch::nn::AvgPool2d>>(m, "AvgPool2d")
        .def(py::init<int64_t, int64_t, int64_t>(),
             py::arg("kernel_size"), py::arg("stride") = 0, py::arg("padding") = 0)
        .def("forward", &torch::nn::AvgPool2d::forward)
        .def("__call__", &torch::nn::AvgPool2d::forward);

    // ========================================================================
    // Embedding
    // ========================================================================
    py::class_<torch::nn::Embedding, torch::nn::Module, std::shared_ptr<torch::nn::Embedding>>(m, "Embedding")
        .def(py::init<int64_t, int64_t, int64_t, double, bool>(),
             py::arg("num_embeddings"), py::arg("embedding_dim"),
             py::arg("padding_idx") = -1, py::arg("max_norm") = 0.0, py::arg("sparse") = false)
        .def("forward", &torch::nn::Embedding::forward)
        .def("__call__", &torch::nn::Embedding::forward)
        .def_property_readonly("weight", [](torch::nn::Embedding& self) {
            auto* p = self.get_parameter("weight");
            return p ? p->data() : at::Tensor();
        });

    // ========================================================================
    // Recurrent modules
    // ========================================================================
    py::class_<torch::nn::RNN, torch::nn::Module, std::shared_ptr<torch::nn::RNN>>(m, "RNN")
        .def(py::init<int64_t, int64_t, int64_t, bool, bool, double, bool>(),
             py::arg("input_size"), py::arg("hidden_size"),
             py::arg("num_layers") = 1, py::arg("bias") = true,
             py::arg("batch_first") = false, py::arg("dropout") = 0.0,
             py::arg("bidirectional") = false)
        .def("forward", [](torch::nn::RNN& self, const at::Tensor& input, py::object h0) {
            if (h0.is_none()) {
                return self.forward_rnn(input);
            }
            return self.forward_rnn(input, h0.cast<at::Tensor>());
        }, py::arg("input"), py::arg("h0") = py::none())
        .def("__call__", [](torch::nn::RNN& self, const at::Tensor& input, py::object h0) {
            if (h0.is_none()) {
                return self.forward_rnn(input);
            }
            return self.forward_rnn(input, h0.cast<at::Tensor>());
        }, py::arg("input"), py::arg("h0") = py::none());

    py::class_<torch::nn::LSTM::LSTMOutput>(m, "LSTMOutput")
        .def_readonly("output", &torch::nn::LSTM::LSTMOutput::output)
        .def_readonly("h_n", &torch::nn::LSTM::LSTMOutput::h_n)
        .def_readonly("c_n", &torch::nn::LSTM::LSTMOutput::c_n);

    py::class_<torch::nn::LSTM, torch::nn::Module, std::shared_ptr<torch::nn::LSTM>>(m, "LSTM")
        .def(py::init<int64_t, int64_t, int64_t, bool, bool, double, bool>(),
             py::arg("input_size"), py::arg("hidden_size"),
             py::arg("num_layers") = 1, py::arg("bias") = true,
             py::arg("batch_first") = false, py::arg("dropout") = 0.0,
             py::arg("bidirectional") = false)
        .def("forward", [](torch::nn::LSTM& self, const at::Tensor& input,
                           py::object h0, py::object c0) {
            at::Tensor h = h0.is_none() ? at::Tensor() : h0.cast<at::Tensor>();
            at::Tensor c = c0.is_none() ? at::Tensor() : c0.cast<at::Tensor>();
            auto result = self.forward_lstm(input, h, c);
            return py::make_tuple(result.output, result.h_n, result.c_n);
        }, py::arg("input"), py::arg("h0") = py::none(), py::arg("c0") = py::none())
        .def("__call__", [](torch::nn::LSTM& self, const at::Tensor& input,
                            py::object h0, py::object c0) {
            at::Tensor h = h0.is_none() ? at::Tensor() : h0.cast<at::Tensor>();
            at::Tensor c = c0.is_none() ? at::Tensor() : c0.cast<at::Tensor>();
            auto result = self.forward_lstm(input, h, c);
            return py::make_tuple(result.output, result.h_n, result.c_n);
        }, py::arg("input"), py::arg("h0") = py::none(), py::arg("c0") = py::none());

    py::class_<torch::nn::GRU, torch::nn::Module, std::shared_ptr<torch::nn::GRU>>(m, "GRU")
        .def(py::init<int64_t, int64_t, int64_t, bool, bool, double, bool>(),
             py::arg("input_size"), py::arg("hidden_size"),
             py::arg("num_layers") = 1, py::arg("bias") = true,
             py::arg("batch_first") = false, py::arg("dropout") = 0.0,
             py::arg("bidirectional") = false)
        .def("forward", [](torch::nn::GRU& self, const at::Tensor& input, py::object h0) {
            if (h0.is_none()) {
                return self.forward_gru(input);
            }
            return self.forward_gru(input, h0.cast<at::Tensor>());
        }, py::arg("input"), py::arg("h0") = py::none())
        .def("__call__", [](torch::nn::GRU& self, const at::Tensor& input, py::object h0) {
            if (h0.is_none()) {
                return self.forward_gru(input);
            }
            return self.forward_gru(input, h0.cast<at::Tensor>());
        }, py::arg("input"), py::arg("h0") = py::none());

    // ========================================================================
    // Reduction enum
    // ========================================================================
    py::enum_<torch::nn::Reduction>(m, "Reduction")
        .value("None_", torch::nn::Reduction::None)
        .value("Mean", torch::nn::Reduction::Mean)
        .value("Sum", torch::nn::Reduction::Sum)
        .export_values();

    // ========================================================================
    // Loss functions
    // ========================================================================
    // nn.*Loss: differentiable forward (python/csrc/py_losses.h).  `reduction`
    // accepts the Reduction enum (old API) or 'mean' | 'sum' | 'none'.
    py::class_<pyloss::MSELoss, torch::nn::Module, std::shared_ptr<pyloss::MSELoss>>(m, "MSELoss")
        .def(py::init([](py::object r) { return std::make_shared<pyloss::MSELoss>(pyloss::reduction_str(r)); }),
             py::arg("reduction") = torch::nn::Reduction::Mean)
        .def("forward", [](pyloss::MSELoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::mse(input, target, self.red);
        })
        .def("__call__", [](pyloss::MSELoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::mse(input, target, self.red);
        });

    py::class_<pyloss::CrossEntropyLoss, torch::nn::Module, std::shared_ptr<pyloss::CrossEntropyLoss>>(m, "CrossEntropyLoss")
        .def(py::init([](py::object r, int64_t ignore_index, double label_smoothing, py::object weight) {
                 if (label_smoothing < 0.0 || label_smoothing > 1.0) throw py::value_error("label_smoothing must be in [0, 1]");
                 return std::make_shared<pyloss::CrossEntropyLoss>(pyloss::reduction_str(r), ignore_index,
                                                                   label_smoothing, pyloss::opt_tensor(weight));
             }),
             py::arg("reduction") = torch::nn::Reduction::Mean,
             py::arg("ignore_index") = -100, py::arg("label_smoothing") = 0.0, py::arg("weight") = py::none())
        .def("forward", [](pyloss::CrossEntropyLoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::cross_entropy(input, target, self.weight, self.ignore_index, self.red, self.label_smoothing);
        })
        .def("__call__", [](pyloss::CrossEntropyLoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::cross_entropy(input, target, self.weight, self.ignore_index, self.red, self.label_smoothing);
        });

    py::class_<pyloss::NLLLoss, torch::nn::Module, std::shared_ptr<pyloss::NLLLoss>>(m, "NLLLoss")
        .def(py::init([](py::object r, int64_t ignore_index, py::object weight) {
                 return std::make_shared<pyloss::NLLLoss>(pyloss::reduction_str(r), ignore_index, pyloss::opt_tensor(weight));
             }),
             py::arg("reduction") = torch::nn::Reduction::Mean, py::arg("ignore_index") = -100,
             py::arg("weight") = py::none())
        .def("forward", [](pyloss::NLLLoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::nll(input, target, self.weight, self.ignore_index, self.red);
        })
        .def("__call__", [](pyloss::NLLLoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::nll(input, target, self.weight, self.ignore_index, self.red);
        });

    py::class_<pyloss::BCELoss, torch::nn::Module, std::shared_ptr<pyloss::BCELoss>>(m, "BCELoss")
        .def(py::init([](py::object r, py::object weight) {
                 return std::make_shared<pyloss::BCELoss>(pyloss::reduction_str(r), pyloss::opt_tensor(weight));
             }),
             py::arg("reduction") = torch::nn::Reduction::Mean, py::arg("weight") = py::none())
        .def("forward", [](pyloss::BCELoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::bce(input, target, self.weight, self.red);
        })
        .def("__call__", [](pyloss::BCELoss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::bce(input, target, self.weight, self.red);
        });

    py::class_<pyloss::L1Loss, torch::nn::Module, std::shared_ptr<pyloss::L1Loss>>(m, "L1Loss")
        .def(py::init([](py::object r) { return std::make_shared<pyloss::L1Loss>(pyloss::reduction_str(r)); }),
             py::arg("reduction") = torch::nn::Reduction::Mean)
        .def("forward", [](pyloss::L1Loss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::l1(input, target, self.red);
        })
        .def("__call__", [](pyloss::L1Loss& self, const at::Tensor& input, const at::Tensor& target) {
            return pyloss::l1(input, target, self.red);
        });

    // ========================================================================
    // Functional API
    // ========================================================================
    py::module functional = m.def_submodule("functional", "Functional API");

    // Every functional here builds the autograd graph (audit A07): the old
    // hand-written float loops / raw at::Tensor operators produced tensors with
    // no grad_fn, so loss.backward() silently left the upstream parameters
    // without gradients (training was a no-op).
    functional.def("relu", [](const at::Tensor& input, bool inplace) {
        (void)inplace;
        return ag::relu_autograd(input);
    }, py::arg("input"), py::arg("inplace") = false);

    functional.def("leaky_relu", [](const at::Tensor& input, double negative_slope, bool inplace) {
        (void)inplace;
        return ag::leaky_relu_autograd(input, negative_slope);
    }, py::arg("input"), py::arg("negative_slope") = 0.01, py::arg("inplace") = false);

    functional.def("elu", [](const at::Tensor& input, double alpha, bool inplace) {
        (void)inplace;
        return ag::elu_autograd(input, alpha);
    }, py::arg("input"), py::arg("alpha") = 1.0, py::arg("inplace") = false);

    functional.def("selu", [](const at::Tensor& input, bool inplace) {
        (void)inplace;
        return ag::selu_autograd(input);
    }, py::arg("input"), py::arg("inplace") = false);

    functional.def("gelu", [](const at::Tensor& input, const std::string& approximate) {
        // matches torch.nn.functional.gelu(approximate=): 'none' = exact erf GELU,
        // 'tanh' = tanh approximation.
        return ag::gelu_autograd(input, /*approximate=*/approximate == "tanh");
    }, py::arg("input"), py::arg("approximate") = "none");

    functional.def("silu", [](const at::Tensor& input, bool inplace) {
        (void)inplace;
        return ag::silu_autograd(input);
    }, py::arg("input"), py::arg("inplace") = false);

    functional.def("sigmoid", [](const at::Tensor& input) {
        return ag::sigmoid_autograd(input);
    }, py::arg("input"));

    functional.def("tanh", [](const at::Tensor& input) {
        return ag::tanh_autograd(input);
    }, py::arg("input"));

    functional.def("softmax", &pyops::softmax, py::arg("input"), py::arg("dim"));
    functional.def("log_softmax", &pyops::log_softmax, py::arg("input"), py::arg("dim"));

    functional.def("dropout", [](const at::Tensor& input, double p, bool training, bool inplace) {
        (void)inplace;
        if (p < 0.0 || p > 1.0) throw py::value_error("dropout probability must be in [0, 1]");
        if (!training || p == 0.0) return input;
        pyops::require_floating(input, "dropout");
        // Bernoulli(1-p) keep-mask, scaled by 1/(1-p) (inverted dropout).  The
        // mask is a constant w.r.t. autograd; multiplying the graph tensor by it
        // keeps the gradient path (MulBackward).
        at::Tensor mask;
        {
            torch::autograd::NoGradGuard ng;
            at::Tensor r = torch::rand(input.sizes(), at::TensorOptions().dtype(input.dtype()));
            at::Tensor ones = at::ones(input.sizes().vec(), at::TensorOptions().dtype(input.dtype()));
            at::Tensor zeros = at::zeros(input.sizes().vec(), at::TensorOptions().dtype(input.dtype()));
            mask = at::native::where(r.ge(at::Scalar(p)), ones, zeros);   // 1 where kept
        }
        at::Tensor kept = ag::mul_autograd(input, mask);
        return ag::mul_scalar_autograd(kept, at::Scalar(1.0 / (1.0 - p)));
    }, py::arg("input"), py::arg("p") = 0.5, py::arg("training") = true, py::arg("inplace") = false);

    functional.def("linear", [](const at::Tensor& input, const at::Tensor& weight, py::object bias) {
        at::Tensor out = ag::matmul_autograd(input, ag::t_autograd(weight));
        if (!bias.is_none()) out = ag::add_autograd(out, bias.cast<at::Tensor>());
        return out;
    }, py::arg("input"), py::arg("weight"), py::arg("bias") = py::none());

    // cross_entropy / nll_loss / binary_cross_entropy / mse_loss / l1_loss:
    // shared differentiable implementations (python/csrc/py_losses.h).  The
    // previous bindings called the non-differentiable C++ loss modules, dropped
    // `weight`, and CrossEntropyLoss misread int64 targets.
    functional.def("cross_entropy", [](const at::Tensor& input, const at::Tensor& target,
                                       py::object weight, int64_t ignore_index,
                                       const std::string& reduction, double label_smoothing) {
        return pyloss::cross_entropy(input, target, pyloss::opt_tensor(weight), ignore_index, reduction, label_smoothing);
    }, py::arg("input"), py::arg("target"), py::arg("weight") = py::none(),
       py::arg("ignore_index") = -100, py::arg("reduction") = "mean",
       py::arg("label_smoothing") = 0.0);

    functional.def("nll_loss", [](const at::Tensor& input, const at::Tensor& target,
                                  py::object weight, int64_t ignore_index,
                                  const std::string& reduction) {
        return pyloss::nll(input, target, pyloss::opt_tensor(weight), ignore_index, reduction);
    }, py::arg("input"), py::arg("target"), py::arg("weight") = py::none(),
       py::arg("ignore_index") = -100, py::arg("reduction") = "mean");

    functional.def("binary_cross_entropy", [](const at::Tensor& input, const at::Tensor& target,
                                              py::object weight, const std::string& reduction) {
        return pyloss::bce(input, target, pyloss::opt_tensor(weight), reduction);
    }, py::arg("input"), py::arg("target"), py::arg("weight") = py::none(),
       py::arg("reduction") = "mean");

    functional.def("pad", [](const at::Tensor& input, std::vector<int64_t> pad, const std::string& mode, double value) {
        // Only constant padding is implemented; reflect/replicate/circular used
        // to silently produce constant padding (wrong values) — refuse instead.
        if (mode != "constant") {
            throw std::runtime_error("F.pad: mode '" + mode + "' is not supported (only 'constant'); "
                                     "reflect/replicate/circular padding is not implemented");
        }
        if (pad.size() % 2 != 0) throw py::value_error("F.pad: padding length must be even");
        for (int64_t p : pad) if (p < 0) throw std::runtime_error("F.pad: negative padding is not supported");
        const int64_t ndim = input.dim();
        const int64_t num_pad_dims = static_cast<int64_t>(pad.size()) / 2;
        if (num_pad_dims > ndim) throw py::value_error("F.pad: padding covers more dimensions than the input has");
        // concatenate constant blocks around the input along each padded dim:
        // the graph goes through cat (CatBackward routes the gradient to input)
        at::Tensor x = input;
        for (int64_t i = 0; i < num_pad_dims; ++i) {
            const int64_t dim = ndim - 1 - i;
            const int64_t before = pad[2 * i], after = pad[2 * i + 1];
            if (before == 0 && after == 0) continue;
            std::vector<at::Tensor> parts;
            auto block = [&](int64_t n) {
                std::vector<int64_t> shp(x.sizes().begin(), x.sizes().end());
                shp[static_cast<size_t>(dim)] = n;
                return torch::full(shp, value, at::TensorOptions().dtype(x.dtype()));
            };
            if (before > 0) parts.push_back(block(before));
            parts.push_back(x);
            if (after > 0) parts.push_back(block(after));
            x = pyops::cat(parts, dim);
        }
        return x;
    }, py::arg("input"), py::arg("pad"), py::arg("mode") = "constant", py::arg("value") = 0.0);

    functional.def("mse_loss", [](const at::Tensor& input, const at::Tensor& target, const std::string& reduction) {
        return pyloss::mse(input, target, reduction);
    }, py::arg("input"), py::arg("target"), py::arg("reduction") = "mean");

    functional.def("l1_loss", [](const at::Tensor& input, const at::Tensor& target, const std::string& reduction) {
        return pyloss::l1(input, target, reduction);
    }, py::arg("input"), py::arg("target"), py::arg("reduction") = "mean");

    // ========================================================================
    // nn.utils: gradient clipping
    // ========================================================================
    py::module utils = m.def_submodule("utils", "NN utilities");

    utils.def("clip_grad_norm_", [](py::object parameters, double max_norm, double norm_type) {
        // total_norm follows torch.nn.utils.clip_grad_norm_: for norm_type=inf it
        // is max |grad| (the old version always computed the L2 norm regardless
        // of norm_type, so gradient clipping used the wrong scale).
        // Gradients are read in their own dtype (float64 gradients were read as
        // float32: total_norm 2.125 instead of 5 for [3,-4]), any iterable of
        // tensors is accepted (torch passes generators), the real .grad is scaled
        // in place (a non-contiguous gradient was scaled in a temporary copy) and
        // inf is recognised by its bit pattern (std::isinf folds under the E2K
        // -ffast flags) — audit PT-AUDIT-A07-031/032.
        std::vector<at::Tensor> grads;
        auto collect = [&](py::handle h) {
            at::Tensor g = h.cast<at::Tensor>().grad();
            if (!g.defined()) return;
            if (g.dtype() != c10::ScalarType::Float && g.dtype() != c10::ScalarType::Double) {
                throw py::type_error("clip_grad_norm_: only float32/float64 gradients are supported (got " +
                                     std::string(c10::toString(g.dtype())) + ")");
            }
            grads.push_back(g);
        };
        if (py::isinstance<at::Tensor>(parameters)) {
            collect(parameters);
        } else {
            for (auto h : parameters) collect(h);
        }
        const bool inf_norm = pyfp::is_inf(norm_type);
        if (inf_norm ? norm_type < 0 : !(norm_type > 0)) {
            throw py::value_error("clip_grad_norm_: norm_type must be positive or inf");
        }
        double total_norm = 0.0;
        for (const auto& g : grads) {
            const at::Tensor c = g.is_contiguous() ? g : g.contiguous();
            const int64_t n = c.numel();
            auto accumulate = [&](const auto* d) {
                for (int64_t i = 0; i < n; ++i) {
                    const double a = std::fabs(static_cast<double>(d[i]));
                    if (inf_norm) total_norm = std::max(total_norm, a);
                    else if (norm_type == 1.0) total_norm += a;
                    else total_norm += std::pow(a, norm_type);
                }
            };
            if (c.dtype() == c10::ScalarType::Float) accumulate(c.data_ptr<float>());
            else accumulate(c.data_ptr<double>());
        }
        if (!inf_norm && norm_type != 1.0) total_norm = std::pow(total_norm, 1.0 / norm_type);
        const double clip_coef = max_norm / (total_norm + 1e-6);
        if (clip_coef < 1.0) {
            for (auto& g : grads) {
                if (g.is_contiguous()) {
                    g.mul_(at::Scalar(clip_coef));
                } else {
                    at::Tensor c = g.contiguous();
                    c.mul_(at::Scalar(clip_coef));
                    g.copy_(c);
                }
            }
        }
        return total_norm;
    }, py::arg("parameters"), py::arg("max_norm"), py::arg("norm_type") = 2.0);

    // ========================================================================
    // Initialization functions
    // ========================================================================
    m.def("zeros_", [](at::Tensor& tensor) {
        tensor.zero_();
        return tensor;
    });

    m.def("ones_", [](at::Tensor& tensor) {
        tensor.fill_(at::Scalar(1.0));
        return tensor;
    });

    // Initialisers write raw values and must honour dtype and strides.  The old
    // loops reinterpreted every dtype as float32 (float64 tensors got garbage),
    // ignored strides, and normal_ divided by (RAND_MAX + 1): a signed-int
    // overflow on glibc (RAND_MAX = 2^31-1) that made u1 negative, so every
    // element of nn.init.normal_ became NaN (audit PT-AUDIT-A07-019).
    // The random source stays the C library rand() (seeded by manual_seed).
    auto rnd01 = []() { return static_cast<double>(::rand()) / static_cast<double>(RAND_MAX); };
    auto rnd01_open = []() {  // (0, 1]: safe for log()
        return (static_cast<double>(::rand()) + 1.0) / (static_cast<double>(RAND_MAX) + 1.0);
    };
    auto init_fill = [](at::Tensor& t, const char* op, const std::function<double()>& gen) {
        if (t.dtype() != c10::ScalarType::Float && t.dtype() != c10::ScalarType::Double) {
            throw py::type_error(std::string(op) + ": only float32/float64 tensors are supported (got " +
                                 c10::toString(t.dtype()) + ")");
        }
        at::Tensor c = t.is_contiguous() ? t : t.contiguous();
        const int64_t n = c.numel();
        if (c.dtype() == c10::ScalarType::Float) {
            float* d = c.mutable_data_ptr<float>();
            for (int64_t i = 0; i < n; ++i) d[i] = static_cast<float>(gen());
        } else {
            double* d = c.mutable_data_ptr<double>();
            for (int64_t i = 0; i < n; ++i) d[i] = gen();
        }
        if (!pyops::same_impl(c, t)) t.copy_(c);
    };
    // PyTorch fan computation: receptive field = prod(size[2:])
    auto fans = [](const at::Tensor& t) {
        if (t.dim() < 2) throw py::value_error("Fan in and fan out can not be computed for tensor with fewer than 2 dimensions");
        int64_t rf = 1;
        for (int64_t d = 2; d < t.dim(); ++d) rf *= t.size(d);
        return std::make_pair(t.size(1) * rf, t.size(0) * rf);
    };

    m.def("uniform_", [init_fill, rnd01](at::Tensor& tensor, double a, double b) {
        init_fill(tensor, "uniform_", [&]() { return a + rnd01() * (b - a); });
        return tensor;
    }, py::arg("tensor"), py::arg("a") = 0.0, py::arg("b") = 1.0);

    m.def("normal_", [init_fill, rnd01, rnd01_open](at::Tensor& tensor, double mean, double std_val) {
        init_fill(tensor, "normal_", [&]() {
            const double u1 = rnd01_open();
            const double u2 = rnd01();
            return mean + std_val * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
        });
        return tensor;
    }, py::arg("tensor"), py::arg("mean") = 0.0, py::arg("std") = 1.0);

    m.def("xavier_uniform_", [init_fill, rnd01, fans](at::Tensor& tensor, double gain) {
        auto f = fans(tensor);
        const double std_val = gain * std::sqrt(2.0 / static_cast<double>(f.first + f.second));
        const double a = std::sqrt(3.0) * std_val;
        init_fill(tensor, "xavier_uniform_", [&]() { return -a + rnd01() * 2.0 * a; });
        return tensor;
    }, py::arg("tensor"), py::arg("gain") = 1.0);

    m.def("kaiming_uniform_", [init_fill, rnd01, fans](at::Tensor& tensor, double a, const std::string& mode,
                                                       const std::string& nonlinearity) {
        if (mode != "fan_in" && mode != "fan_out") throw py::value_error("kaiming_uniform_: mode must be 'fan_in' or 'fan_out'");
        (void)nonlinearity;
        auto f = fans(tensor);
        const int64_t fan = (mode == "fan_out") ? f.second : f.first;
        const double std_val = std::sqrt(2.0 / ((1.0 + a * a) * static_cast<double>(fan)));
        const double bound = std::sqrt(3.0) * std_val;
        init_fill(tensor, "kaiming_uniform_", [&]() { return -bound + rnd01() * 2.0 * bound; });
        return tensor;
    }, py::arg("tensor"), py::arg("a") = 0.0, py::arg("mode") = "fan_in", py::arg("nonlinearity") = "leaky_relu");

    // orthogonal_ initialization (via QR decomposition approximation)
    m.def("orthogonal_", [](at::Tensor& tensor, double gain) {
        // Simple orthogonal init: fill with random normal, then orthogonalize via Gram-Schmidt
        if (tensor.dtype() != c10::ScalarType::Float) {
            throw py::type_error(std::string("orthogonal_: only float32 tensors are supported (got ") +
                                 c10::toString(tensor.dtype()) + ")");
        }
        if (tensor.dim() < 2) throw py::value_error("orthogonal_: only tensors with 2 or more dimensions are supported");
        at::Tensor work = tensor.is_contiguous() ? tensor : tensor.contiguous();
        int64_t rows = work.size(0);
        int64_t cols = work.numel() / rows;
        float* data = work.mutable_data_ptr<float>();

        // Fill with random normal
        for (int64_t i = 0; i < work.numel(); ++i) {
            double u1 = ((double)::rand() + 1.0) / ((double)RAND_MAX + 1.0);
            double u2 = (double)::rand() / RAND_MAX;
            data[i] = (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2));
        }

        // Gram-Schmidt orthogonalization (for rows)
        int64_t n = std::min(rows, cols);
        for (int64_t i = 0; i < n; ++i) {
            float* row_i = data + i * cols;
            // Subtract projections of previous rows
            for (int64_t j = 0; j < i; ++j) {
                float* row_j = data + j * cols;
                // dot product
                double dot = 0.0;
                for (int64_t k = 0; k < cols; ++k) {
                    dot += (double)row_i[k] * row_j[k];
                }
                for (int64_t k = 0; k < cols; ++k) {
                    row_i[k] -= (float)(dot * row_j[k]);
                }
            }
            // Normalize
            double norm = 0.0;
            for (int64_t k = 0; k < cols; ++k) {
                norm += (double)row_i[k] * row_i[k];
            }
            norm = std::sqrt(norm);
            if (norm > 1e-8) {
                float scale = (float)(gain / norm);
                for (int64_t k = 0; k < cols; ++k) {
                    row_i[k] *= scale;
                }
            }
        }

        // Scale remaining rows
        for (int64_t i = n; i < rows; ++i) {
            float* row_i = data + i * cols;
            double norm = 0.0;
            for (int64_t k = 0; k < cols; ++k) norm += (double)row_i[k] * row_i[k];
            norm = std::sqrt(norm);
            if (norm > 1e-8) {
                float scale = (float)(gain / norm);
                for (int64_t k = 0; k < cols; ++k) row_i[k] *= scale;
            }
        }

        if (!pyops::same_impl(work, tensor)) tensor.copy_(work);
        return tensor;
    }, py::arg("tensor"), py::arg("gain") = 1.0);
}
