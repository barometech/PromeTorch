#pragma once
// ============================================================================
// PromePile — ahead-of-time plan for a Sequential model on CPU (float32)
// ============================================================================
//   1. compile(): walks the Sequential once, records a flat list of ops,
//      merges Linear+ReLU / Linear+GELU(tanh) / BatchNorm1d+ReLU and allocates
//      every intermediate buffer.
//   2. run(): plain float* -> float* loops, one allocation (the result).
//
// compile() replays the plan on the sample input and throws when it does not
// reproduce model.forward(); a module without a kernel here is an error too,
// it is never skipped.
//
// The model must outlive the compiled object. Weights are read through the
// Parameters on every run, so optimizer steps and load_state_dict() are seen.
// One object must not be run from several threads at once (shared buffers).
//
// Supported: Sequential (nested), Linear, ReLU, Sigmoid, Tanh, GELU, SiLU,
// Softmax over the last dimension, BatchNorm1d in eval mode, Flatten,
// Identity, Dropout in eval mode.
// ============================================================================

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include "c10/util/ThreadPool.h"
#include "torch/nn/module.h"
#include "torch/nn/parameter.h"
#include "torch/nn/modules/activation.h"
#include "torch/nn/modules/container.h"
#include "torch/nn/modules/dropout.h"
#include "torch/nn/modules/linear.h"
#include "torch/nn/modules/normalization.h"
#include "torch/csrc/autograd/grad_mode.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _MSC_VER
#include <malloc.h>
#define PROMEPILE_ALIGNED_ALLOC(align, size) _aligned_malloc(size, align)
#define PROMEPILE_ALIGNED_FREE(ptr) _aligned_free(ptr)
#else
#define PROMEPILE_ALIGNED_ALLOC(align, size) std::aligned_alloc(align, size)
#define PROMEPILE_ALIGNED_FREE(ptr) std::free(ptr)
#endif

namespace torch {
namespace compile {

enum class OpType {
    LINEAR,           // x @ W^T [+ b]
    LINEAR_RELU,
    LINEAR_GELU_TANH,
    BATCHNORM1D,      // x * scale + shift, scale = gamma / sqrt(var + eps)
    BATCHNORM1D_RELU,
    RELU,
    SIGMOID,
    TANH,
    SILU,
    GELU,             // exact: x * Phi(x)
    GELU_TANH,        // tanh approximation
    SOFTMAX,          // last dimension
};

namespace detail {

inline const char* op_name(OpType t) {
    switch (t) {
        case OpType::LINEAR:           return "LINEAR";
        case OpType::LINEAR_RELU:      return "LINEAR_RELU";
        case OpType::LINEAR_GELU_TANH: return "LINEAR_GELU_TANH";
        case OpType::BATCHNORM1D:      return "BATCHNORM1D";
        case OpType::BATCHNORM1D_RELU: return "BATCHNORM1D_RELU";
        case OpType::RELU:             return "RELU";
        case OpType::SIGMOID:          return "SIGMOID";
        case OpType::TANH:             return "TANH";
        case OpType::SILU:             return "SILU";
        case OpType::GELU:             return "GELU";
        case OpType::GELU_TANH:        return "GELU_TANH";
        case OpType::SOFTMAX:          return "SOFTMAX";
    }
    return "UNKNOWN";
}

[[noreturn]] inline void fail(const std::string& msg) { throw std::runtime_error("PromePile: " + msg); }

// Live view of a parameter/buffer; checked because set_data() may have replaced it.
inline const float* live_data(const at::Tensor& t, int64_t numel) {
    if (!t.defined() || !t.is_cpu() || t.dtype() != c10::ScalarType::Float ||
        !t.is_contiguous() || t.numel() != numel)
        fail("a model tensor is no longer a contiguous float32 CPU tensor of the compiled size");
    return t.data_ptr<float>();
}

} // namespace detail

// ============================================================================
// CompiledForward — inference
// ============================================================================
class CompiledForward {
public:
    CompiledForward() = default;
    CompiledForward(CompiledForward&&) = default;
    CompiledForward& operator=(CompiledForward&&) = default;

    void compile(torch::nn::Module& model, const at::Tensor& sample_input) {
        const auto t0 = std::chrono::high_resolution_clock::now();
        *this = CompiledForward();
        check_input(sample_input);
        torch::autograd::NoGradGuard no_grad;

        shape_ = input_shape_ = sample_input.sizes().vec();
        trace(model);

        buffers_.resize(static_cast<size_t>(last_buffer_ + 1));
        ptrs_.resize(buffers_.size());
        for (const auto& op : ops_)
            if (op.out != last_buffer_ && !buffers_[op.out].defined()) buffers_[op.out] = at::empty({op.out_numel});
        compiled_ = true;
        compile_us_ = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::high_resolution_clock::now() - t0).count();

        const at::Tensor want = model.forward(sample_input).contiguous(), got = run(sample_input);
        bool same = want.sizes().vec() == got.sizes().vec();
        const float *a = want.data_ptr<float>(), *b = got.data_ptr<float>();
        float scale = 1.0f;
        for (int64_t i = 0; same && i < want.numel(); ++i)
            if (std::isfinite(a[i])) scale = std::max(scale, std::fabs(a[i]));
        for (int64_t i = 0; same && i < want.numel(); ++i)
            same = a[i] == b[i] || (std::isnan(a[i]) && std::isnan(b[i])) || std::fabs(a[i] - b[i]) <= 1e-4f * scale;
        if (!same) {
            compiled_ = false;
            detail::fail("the compiled plan does not reproduce model.forward() on the sample input");
        }
    }

    at::Tensor run(const at::Tensor& input) {
        if (!compiled_) detail::fail("graph not compiled, call compile() first");
        check_input(input);
        if (input.sizes().vec() != input_shape_) detail::fail("input shape differs from the compiled one");
        for (const auto* m : eval_only_)
            if (m->is_training()) detail::fail(m->name() + " was switched to training mode after compile()");

        const at::Tensor x = input.contiguous();
        if (ops_.empty()) return x.clone().reshape(shape_);
        at::Tensor result = at::empty(shape_);
        for (size_t i = 1; i < buffers_.size(); ++i)
            ptrs_[i] = buffers_[i].defined() ? buffers_[i].mutable_data_ptr<float>() : nullptr;
        ptrs_[static_cast<size_t>(last_buffer_)] = result.mutable_data_ptr<float>();
        for (auto& op : ops_) execute(op, op.in == 0 ? x.data_ptr<float>() : ptrs_[op.in], ptrs_[op.out]);
        return result;
    }

    bool is_compiled() const { return compiled_; }
    int64_t compile_time_us() const { return compile_us_; }
    size_t num_ops() const { return ops_.size(); }
    size_t num_buffers() const {
        return static_cast<size_t>(std::count_if(buffers_.begin(), buffers_.end(),
                                                 [](const at::Tensor& t) { return t.defined(); }));
    }
    size_t total_buffer_bytes() const {
        size_t total = 0;
        for (const auto& b : buffers_) if (b.defined()) total += static_cast<size_t>(b.numel()) * sizeof(float);
        return total;
    }

    void print_summary() const {
        std::cout << "=== PromePile Compiled Graph ===\n  Ops: " << ops_.size()
                  << "\n  Buffers: " << num_buffers() << " (" << total_buffer_bytes() / 1024 << " KB)"
                  << "\n  Compile time: " << compile_us_ << " us\n";
        for (size_t i = 0; i < ops_.size(); ++i)
            std::cout << "  [" << i << "] " << detail::op_name(ops_[i].type) << "  in=" << ops_[i].in
                      << " out=" << ops_[i].out << "\n";
        std::cout.flush();
    }

private:
    struct Op {
        OpType type;
        int in = 0, out = 0;          // buffer ids; 0 is the caller's input
        int64_t out_numel = 0;
        int64_t rows = 0, K = 0, N = 0, L = 1;
        torch::nn::Parameter* weight = nullptr;
        torch::nn::Parameter* bias = nullptr;
        torch::nn::BatchNorm1d* bn = nullptr;
        std::vector<float> scale, shift;
    };

    static void check_input(const at::Tensor& t) {
        if (!t.defined() || !t.is_cpu() || t.dtype() != c10::ScalarType::Float)
            detail::fail("input must be a float32 CPU tensor");
    }

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape_) n *= d;
        return n;
    }

    // Element-wise ops overwrite the previous intermediate buffer (never the input).
    Op& add(OpType type, bool elementwise) {
        Op op;
        op.type = type;
        op.in = last_buffer_;
        op.out = (elementwise && last_buffer_ != 0) ? last_buffer_ : last_buffer_ + 1;
        last_buffer_ = op.out;
        op.out_numel = numel();
        ops_.push_back(std::move(op));
        return ops_.back();
    }

    // The op whose result is only consumed by the module being traced.
    bool fuse(OpType prev, OpType merged) {
        if (ops_.empty() || ops_.back().type != prev) return false;
        ops_.back().type = merged;
        return true;
    }

    void trace(torch::nn::Module& module) {
        namespace nn = torch::nn;
        if (auto* seq = dynamic_cast<nn::Sequential*>(&module)) {
            for (size_t i = 0; i < seq->size(); ++i) if ((*seq)[i]) trace(*(*seq)[i]);
        } else if (auto* linear = dynamic_cast<nn::Linear*>(&module)) {
            if (shape_.empty() || shape_.back() != linear->in_features()) detail::fail("wrong input size for Linear");
            const int64_t rows = linear->in_features() ? numel() / linear->in_features() : 0;
            shape_.back() = linear->out_features();
            Op& op = add(linear->fused_relu() ? OpType::LINEAR_RELU : OpType::LINEAR, false);
            op.rows = rows; op.K = linear->in_features(); op.N = linear->out_features();
            op.weight = linear->get_parameter("weight");
            op.bias = linear->get_parameter("bias");
        } else if (dynamic_cast<nn::ReLU*>(&module)) {
            if (!fuse(OpType::LINEAR, OpType::LINEAR_RELU) && !fuse(OpType::BATCHNORM1D, OpType::BATCHNORM1D_RELU))
                add(OpType::RELU, true);
        } else if (auto* gelu = dynamic_cast<nn::GELU*>(&module)) {
            const bool approx = gelu->approximate() == "tanh";
            const bool merged = approx && !ops_.empty() && ops_.back().bias &&
                                fuse(OpType::LINEAR, OpType::LINEAR_GELU_TANH);
            if (!merged) add(approx ? OpType::GELU_TANH : OpType::GELU, true);
        } else if (dynamic_cast<nn::Sigmoid*>(&module)) {
            add(OpType::SIGMOID, true);
        } else if (dynamic_cast<nn::Tanh*>(&module)) {
            add(OpType::TANH, true);
        } else if (dynamic_cast<nn::SiLU*>(&module)) {
            add(OpType::SILU, true);
        } else if (auto* softmax = dynamic_cast<nn::Softmax*>(&module)) {
            const int64_t rank = static_cast<int64_t>(shape_.size());
            if (rank == 0 || (softmax->dim() < 0 ? softmax->dim() + rank : softmax->dim()) != rank - 1)
                detail::fail("Softmax is supported over the last dimension only");
            Op& op = add(OpType::SOFTMAX, false);
            op.N = shape_.back();
            op.rows = op.N ? numel() / op.N : 0;
        } else if (auto* bn = dynamic_cast<nn::BatchNorm1d*>(&module)) {
            if (bn->is_training() || !bn->get_buffer("running_mean") || !bn->get_buffer("running_var"))
                detail::fail("BatchNorm1d needs eval mode and running statistics");
            if (shape_.size() != 2 && shape_.size() != 3) detail::fail("wrong input rank for BatchNorm1d");
            eval_only_.push_back(bn);
            Op& op = add(OpType::BATCHNORM1D, true);
            op.rows = shape_[0]; op.N = shape_[1]; op.L = shape_.size() == 3 ? shape_[2] : 1;
            op.bn = bn;
            op.scale.resize(static_cast<size_t>(op.N));
            op.shift.resize(static_cast<size_t>(op.N));
        } else if (auto* fl = dynamic_cast<nn::Flatten*>(&module)) {
            const int64_t rank = static_cast<int64_t>(shape_.size());
            const int64_t a = fl->start_dim() < 0 ? fl->start_dim() + rank : fl->start_dim();
            const int64_t b = fl->end_dim() < 0 ? fl->end_dim() + rank : fl->end_dim();
            if (!(0 <= a && a <= b && b < rank)) detail::fail("bad Flatten dimensions");
            for (int64_t i = a + 1; i <= b; ++i) shape_[a] *= shape_[i];
            shape_.erase(shape_.begin() + a + 1, shape_.begin() + b + 1);
        } else if (dynamic_cast<nn::Dropout*>(&module)) {
            if (module.is_training()) detail::fail("Dropout in training mode");
            eval_only_.push_back(&module);
        } else if (!dynamic_cast<nn::Identity*>(&module)) {
            detail::fail("unsupported module " + module.name());
        }
    }

    static void execute(Op& op, const float* x, float* out) {
        namespace hot = at::native::hot;
        const int64_t n = op.out_numel;
        switch (op.type) {
            case OpType::LINEAR:
            case OpType::LINEAR_RELU:
            case OpType::LINEAR_GELU_TANH: {
                const float* W = detail::live_data(op.weight->data(), op.N * op.K);
                const float* b = op.bias ? detail::live_data(op.bias->data(), op.N) : nullptr;
                hot::sgemm_nt(op.rows, op.K, op.N, 1.0f, x, op.K, W, op.K, 0.0f, out, op.N);
                if (op.type == OpType::LINEAR_GELU_TANH)       hot::bias_gelu_fused(out, b, op.rows, op.N);
                else if (op.type == OpType::LINEAR_RELU && b)  hot::bias_relu_fused(out, b, op.rows, op.N);
                else if (op.type == OpType::LINEAR_RELU)       hot::relu_loop(out, out, n);
                else if (b)                                    hot::add_broadcast_loop(out, b, out, op.rows, op.N, 1.0f);
                break;
            }
            case OpType::BATCHNORM1D:
            case OpType::BATCHNORM1D_RELU: {
                const float* m = detail::live_data(op.bn->get_buffer("running_mean")->data(), op.N);
                const float* v = detail::live_data(op.bn->get_buffer("running_var")->data(), op.N);
                auto *gp = op.bn->get_parameter("weight"), *bp = op.bn->get_parameter("bias");
                const float* g = gp && gp->defined() ? detail::live_data(gp->data(), op.N) : nullptr;
                const float* b = bp && bp->defined() ? detail::live_data(bp->data(), op.N) : nullptr;
                const float eps = static_cast<float>(op.bn->eps());
                for (int64_t c = 0; c < op.N; ++c) {
                    op.scale[c] = (g ? g[c] : 1.0f) / std::sqrt(v[c] + eps);
                    op.shift[c] = (b ? b[c] : 0.0f) - m[c] * op.scale[c];
                }
                const float *scale = op.scale.data(), *shift = op.shift.data();
                if (op.L == 1) {
                    for (int64_t r = 0; r < op.rows; ++r)
                        for (int64_t c = 0; c < op.N; ++c)
                            out[r * op.N + c] = x[r * op.N + c] * scale[c] + shift[c];
                } else {
                    for (int64_t i = 0; i < op.rows * op.N; ++i)
                        for (int64_t l = 0; l < op.L; ++l)
                            out[i * op.L + l] = x[i * op.L + l] * scale[i % op.N] + shift[i % op.N];
                }
                if (op.type == OpType::BATCHNORM1D_RELU) hot::relu_loop(out, out, n);
                break;
            }
            case OpType::RELU:      hot::relu_loop(x, out, n); break;
            case OpType::SIGMOID:   hot::sigmoid_loop(x, out, n); break;
            case OpType::TANH:      hot::tanh_loop(x, out, n); break;
            case OpType::GELU_TANH: hot::fused_gelu(x, out, n); break;
            case OpType::SOFTMAX:   hot::softmax_fused(x, out, op.rows, op.N); break;
            case OpType::GELU:
                c10::parallel_for_1d(n, [&](int64_t s, int64_t e) {
                    for (int64_t i = s; i < e; ++i)
                        out[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678118654752f));
                });
                break;
            case OpType::SILU:
                c10::parallel_for_1d(n, [&](int64_t s, int64_t e) {
                    for (int64_t i = s; i < e; ++i) out[i] = x[i] / (1.0f + std::exp(-x[i]));
                });
                break;
        }
    }

    std::vector<Op> ops_;
    std::vector<at::Tensor> buffers_;      // by id; 0 (input) and the last one (result) stay undefined
    std::vector<float*> ptrs_;
    std::vector<const torch::nn::Module*> eval_only_;
    std::vector<int64_t> input_shape_, shape_;   // shape_: running shape while tracing, then the output's
    int last_buffer_ = 0;
    bool compiled_ = false;
    int64_t compile_us_ = 0;
};

// ============================================================================
// CompiledTrainingStep — forward + mean cross-entropy + backward of an MLP
// ============================================================================
//   auto step = torch::compile::promepile_train(model, batch_size, 784, 10);
//   float loss = step.step(input_data, targets_i64, model);
//   step.write_gradients();      // overwrites .grad, does not accumulate
//   optimizer.step();
class CompiledTrainingStep {
public:
    CompiledTrainingStep() = default;
    CompiledTrainingStep(CompiledTrainingStep&&) = default;
    CompiledTrainingStep& operator=(CompiledTrainingStep&&) = default;

    float step(const float* input_data, const int64_t* targets, torch::nn::Module& /*model*/) {
        namespace hot = at::native::hot;
        if (layers_.empty()) detail::fail("training step not compiled, use promepile_train()");
        const int64_t M = batch_size_;
        for (int64_t i = 0; i < M; ++i)
            if (targets[i] < 0 || targets[i] >= layers_.back().out)
                detail::fail("target " + std::to_string(targets[i]) + " is out of range");

        for (size_t i = 0; i < layers_.size(); ++i) {
            Layer& l = layers_[i];
            const float* x = i ? layers_[i - 1].act.data_ptr<float>() : input_data;
            float* out = l.act.mutable_data_ptr<float>();
            hot::sgemm_nt(M, l.in, l.out, 1.0f, x, l.in, detail::live_data(l.weight->data(), l.in * l.out), l.in,
                          0.0f, out, l.out);
            const float* b = l.bias ? detail::live_data(l.bias->data(), l.out) : nullptr;
            if (b && l.relu)  hot::bias_relu_fused(out, b, M, l.out);
            else if (b)       hot::add_broadcast_loop(out, b, out, M, l.out, 1.0f);
            else if (l.relu)  hot::relu_loop(out, out, M * l.out);
        }

        float loss = 0.0f;
        hot::cross_entropy_fused(layers_.back().act.data_ptr<float>(), targets, &loss,
                                 layers_.back().grad_act.mutable_data_ptr<float>(), M, layers_.back().out);

        for (size_t i = layers_.size(); i-- > 0;) {
            Layer& l = layers_[i];
            float* g = l.grad_act.mutable_data_ptr<float>();
            if (l.relu) hot::relu_mask_mul(g, l.act.data_ptr<float>(), g, M * l.out);
            const float* x = i ? layers_[i - 1].act.data_ptr<float>() : input_data;
            hot::sgemm_tn(M, l.out, l.in, 1.0f, g, l.out, x, l.in, 0.0f, l.grad_w.mutable_data_ptr<float>(), l.in);
            if (l.bias) hot::col_sum(g, l.grad_b.mutable_data_ptr<float>(), M, l.out);
            if (i > 0)
                hot::sgemm(M, l.out, l.in, 1.0f, g, l.out, l.weight->data().data_ptr<float>(), l.in,
                           0.0f, layers_[i - 1].grad_act.mutable_data_ptr<float>(), l.in);
        }
        return loss;
    }

    // Writes the gradients of the last step() into the parameters' .grad.
    void write_gradients() {
        for (auto& l : layers_) {
            if (l.weight->data().requires_grad()) l.weight->set_grad(l.grad_w.clone());
            if (l.bias && l.bias->data().requires_grad()) l.bias->set_grad(l.grad_b.clone());
        }
    }

    bool is_compiled() const { return !layers_.empty(); }
    int64_t compile_time_us() const { return compile_us_; }
    int num_layers() const { return static_cast<int>(layers_.size()); }

    size_t total_buffer_bytes() const {
        int64_t n = 0;
        for (const auto& l : layers_)
            n += l.act.numel() + l.grad_act.numel() + l.grad_w.numel() + (l.bias ? l.grad_b.numel() : 0);
        return static_cast<size_t>(n) * sizeof(float);
    }

    void print_summary() const {
        std::cout << "=== PromePile Compiled Training Step ===\n  Batch size: " << batch_size_
                  << "\n  Architecture: " << (layers_.empty() ? 0 : layers_.front().in);
        for (const auto& l : layers_) std::cout << " -> " << l.out << (l.relu ? "(relu)" : "");
        std::cout << "\n  Buffer memory: " << total_buffer_bytes() / 1024 << " KB\n  Compile time: "
                  << compile_us_ << " us" << std::endl;
    }

private:
    struct Layer {
        int64_t in = 0, out = 0;
        bool relu = false;
        torch::nn::Parameter* weight = nullptr;
        torch::nn::Parameter* bias = nullptr;
        at::Tensor act, grad_act, grad_w, grad_b;
    };

    // Only Linear and ReLU have a backward here; anything else would silently
    // train a different network, so it is rejected.
    void collect(torch::nn::Module& module) {
        namespace nn = torch::nn;
        auto children = module.named_children();
        if (auto* linear = dynamic_cast<nn::Linear*>(&module)) {
            Layer l;
            l.in = linear->in_features();
            l.out = linear->out_features();
            l.relu = linear->fused_relu();
            l.weight = linear->get_parameter("weight");
            l.bias = linear->get_parameter("bias");
            if (!layers_.empty() && layers_.back().out != l.in) detail::fail("layer sizes do not chain");
            layers_.push_back(std::move(l));
        } else if (dynamic_cast<nn::ReLU*>(&module)) {
            if (layers_.empty()) detail::fail("ReLU before the first Linear is not supported in training");
            layers_.back().relu = true;
        } else if (dynamic_cast<nn::Flatten*>(&module) && layers_.empty()) {
            // step() takes the batch already flattened
        } else if (!children.empty()) {
            for (auto& kv : children) if (kv.second) collect(*kv.second);
        } else if (!dynamic_cast<nn::Identity*>(&module)) {
            detail::fail("unsupported module in a training step: " + module.name());
        }
    }

    std::vector<Layer> layers_;
    int64_t batch_size_ = 0;
    int64_t compile_us_ = 0;

    friend CompiledTrainingStep promepile_train(torch::nn::Module&, int64_t, int64_t, int64_t);
};

// ============================================================================
// Convenience API
// ============================================================================

inline CompiledForward promepile(torch::nn::Module& model, const at::Tensor& sample_input) {
    CompiledForward cf;
    cf.compile(model, sample_input);
    return cf;
}

// `model`: Linear/ReLU layers applied in registration order. The forward pass
// is checked against model.forward() on one synthetic batch.
inline CompiledTrainingStep promepile_train(torch::nn::Module& model, int64_t batch_size,
                                            int64_t in_features, int64_t num_classes) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    if (batch_size <= 0) detail::fail("batch_size must be positive");
    CompiledTrainingStep step;
    step.batch_size_ = batch_size;
    step.collect(model);
    if (step.layers_.empty()) detail::fail("no Linear layers found in model");
    if (step.layers_.front().in != in_features || step.layers_.back().out != num_classes)
        detail::fail("in_features/num_classes do not match the model");
    for (auto& l : step.layers_) {
        l.act = at::empty({batch_size, l.out});
        l.grad_act = at::empty({batch_size, l.out});
        l.grad_w = at::empty({l.out, l.in});
        if (l.bias) l.grad_b = at::empty({l.out});
    }
    step.compile_us_ = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - t0).count();

    // A container may do more in forward() than apply its children in order.
    at::Tensor x = at::empty({batch_size, in_features});
    float* xp = x.mutable_data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) xp[i] = std::sin(0.7f * static_cast<float>(i) + 0.3f);
    std::vector<int64_t> targets(static_cast<size_t>(batch_size));
    for (int64_t i = 0; i < batch_size; ++i) targets[i] = i % num_classes;
    step.step(xp, targets.data(), model);
    torch::autograd::NoGradGuard no_grad;
    const at::Tensor want = model.forward(x).contiguous();
    const at::Tensor& got = step.layers_.back().act;
    bool same = want.sizes().vec() == got.sizes().vec();
    for (int64_t i = 0; same && i < got.numel(); ++i) {
        const float a = want.data_ptr<float>()[i], b = got.data_ptr<float>()[i];
        same = std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(a));
    }
    if (!same) detail::fail("the model's forward() is not its Linear/ReLU layers applied in order");
    return step;
}

} // namespace compile
} // namespace torch
