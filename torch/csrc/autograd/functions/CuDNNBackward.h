#pragma once

// Backward nodes of the cuDNN forward kernels (Conv2d, MaxPool2d, BatchNorm2d), float32.

#if defined(PT_USE_CUDA) && defined(PT_USE_CUDNN)

#include "torch/csrc/autograd/node.h"
#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/cudnn/CuDNN.h"
#include <array>

namespace torch {
namespace autograd {

struct CudnnConv2dBackward : public Node {
    using Pair = std::array<int64_t, 2>;

    CudnnConv2dBackward(const Tensor& input, const Tensor& weight, const Pair& stride, const Pair& padding,
                        const Pair& dilation, int64_t groups)
        : input_(input), weight_(weight), s_(stride), p_(padding), d_(dilation), groups_(groups) {}

    void release_saved_tensors() override { input_ = Tensor(); weight_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        if (!grads[0].defined()) return {Tensor(), Tensor(), Tensor()};
        const Tensor go = at::to_cuda_like(grads[0], input_).contiguous();
        const c10::cuda::CUDAGuard guard(input_.device().index());
        Tensor gx, gw, gb;
        if (should_compute_output(0)) {
            gx = at::cudnn::cudnn_convolution_backward_data(go, weight_, input_.sizes(), p_[0], p_[1], s_[0], s_[1],
                                                            d_[0], d_[1], groups_);
        }
        if (should_compute_output(1)) {
            gw = at::cudnn::cudnn_convolution_backward_filter(input_, go, weight_.sizes(), p_[0], p_[1], s_[0], s_[1],
                                                              d_[0], d_[1], groups_);
        }
        if (should_compute_output(2)) gb = go.sum(3).sum(2).sum(0);
        return {gx, gw, gb};
    }

    std::string name() const override { return "Conv2dBackward"; }

private:
    Tensor input_, weight_;
    Pair s_, p_, d_;
    int64_t groups_;
};

struct CudnnMaxPool2dBackward : public Node {
    using Pair = std::array<int64_t, 2>;

    CudnnMaxPool2dBackward(const Tensor& input, const Tensor& output, const Pair& kernel, const Pair& stride,
                           const Pair& padding)
        : input_(input), output_(output), k_(kernel), s_(stride), p_(padding) {}

    void release_saved_tensors() override { input_ = Tensor(); output_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        if (!grads[0].defined()) return {Tensor()};
        const Tensor go = at::to_cuda_like(grads[0], input_).contiguous();
        const c10::cuda::CUDAGuard guard(input_.device().index());
        return {at::cudnn::cudnn_max_pool2d_backward(go, input_, output_, k_[0], k_[1], s_[0], s_[1], p_[0], p_[1])};
    }

    std::string name() const override { return "MaxPool2dBackward"; }

private:
    Tensor input_, output_;
    Pair k_, s_, p_;
};

struct CudnnBatchNorm2dBackward : public Node {
    CudnnBatchNorm2dBackward(const Tensor& input, const Tensor& gamma, const Tensor& mean, const Tensor& inv_var,
                             double eps, bool affine)
        : input_(input), gamma_(gamma), mean_(mean), inv_var_(inv_var), eps_(eps), affine_(affine) {}

    void release_saved_tensors() override { input_ = gamma_ = mean_ = inv_var_ = Tensor(); }

    variable_list apply(variable_list&& grads) override {
        if (!grads[0].defined()) return {Tensor(), Tensor(), Tensor()};
        const Tensor go = at::to_cuda_like(grads[0], input_).contiguous();
        const c10::cuda::CUDAGuard guard(input_.device().index());
        auto [gx, gw, gb] = at::cudnn::cudnn_batch_norm_backward(go, input_, gamma_, mean_, inv_var_, eps_);
        if (!affine_) return {gx, Tensor(), Tensor()};
        return {gx, gw, gb};
    }

    std::string name() const override { return "BatchNorm2dBackward"; }

private:
    Tensor input_, gamma_, mean_, inv_var_;
    double eps_;
    bool affine_;
};

// Attaches `fn` to `output`; `inputs` are the tensors it returns gradients for, in order.
inline Tensor attach_cudnn_node(Tensor output, const std::shared_ptr<Node>& fn, std::initializer_list<Tensor> inputs) {
    for (const Tensor& t : inputs) {
        if (t.defined()) fn->add_input_metadata(t);
    }
    set_grad_fn(output, fn);
    output.set_requires_grad(true);
    return output;
}

} // namespace autograd
} // namespace torch

#endif
