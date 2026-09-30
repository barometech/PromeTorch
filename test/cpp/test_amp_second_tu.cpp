// Second translation unit for the AMP tests (linked into optimizer_tests next to
// test_amp.cpp). It includes torch/amp/grad_scaler.h FIRST and ALONE, then the
// umbrella amp.h, then torch/nn/nn.h: the order in which the old
// PT_DISPATCH_FLOATING_TYPES redefinition in grad_scaler.h broke
// torch/nn/functional.h. Compiling and linking this TU together with
// test_amp.cpp is the regression check for R01 / E02 (self-contained public
// header, no ODR/multiple-definition problems across TUs).
#include "torch/amp/grad_scaler.h"
#include "torch/amp/amp.h"
#include "torch/nn/nn.h"
#include "torch/optim/sgd.h"

#include <limits>

double amp_second_tu_default_scale() {
    torch::amp::GradScaler s;
    return s.get_scale();
}

bool amp_second_tu_detects_inf() {
    at::Tensor p0 = at::zeros({3});
    torch::nn::Parameter p(p0);
    at::Tensor g = at::zeros({3});
    g.mutable_data_ptr<float>()[1] = std::numeric_limits<float>::infinity();
    p.set_grad(g);
    torch::optim::SGD opt({&p}, 1.0);
    torch::amp::GradScaler s;
    s.unscale(opt);
    return s.found_inf();
}
