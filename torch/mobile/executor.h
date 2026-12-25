#pragma once
// =============================================================================
// PromeTorch Mobile Executor — ExecuTorch-like compact mobile inference format.
// =============================================================================
// One-file binary representation of a forward-only nn::Sequential model:
//   1. export_model(seq, example_input, path) walks the Sequential, dumps
//      weights + a flat op-record table.
//   2. MobileExecutor::load(path) reads the table back; ::forward(x) executes
//      ops sequentially using at::* ops (no autograd, no backprop).
//
// Binary layout:
//   Header:   "PTMB" (4 bytes), version int32
//   Weights:  num_weights int32, then for each weight:
//               shape_dim int32, dims int32 * shape_dim,
//               numel_bytes int32, raw float data
//   Ops:      num_ops int32, then for each op:
//               op_type int32, num_weights int32, weight_ids int32 * N,
//               num_params int32, params int32 * N
//
// Supported ops (initial set): Linear, ReLU, Sigmoid, Tanh, Conv2d, MaxPool2d,
// BatchNorm2d, Flatten, Softmax.
// =============================================================================

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

#include "torch/nn/module.h"
#include "torch/nn/modules/container.h"
#include "torch/nn/modules/dropout.h"
#include "torch/nn/modules/linear.h"
#include "torch/nn/modules/activation.h"
#include "torch/nn/modules/conv.h"
#include "torch/nn/modules/pooling.h"
#include "torch/nn/modules/normalization.h"
#include "torch/csrc/autograd/grad_mode.h"

#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdint>
#include <cstring>

namespace torch {
namespace mobile {

using at::Tensor;

// ----------------------------------------------------------------------------
// Op codes — keep in sync with both export and runtime dispatch.
// ----------------------------------------------------------------------------
enum OpCode : int32_t {
    OP_LINEAR      = 1,
    OP_RELU        = 2,
    OP_SIGMOID     = 3,
    OP_TANH        = 4,
    OP_CONV2D      = 5,
    OP_MAXPOOL2D   = 6,
    OP_BATCHNORM2D = 7,
    OP_FLATTEN     = 8,
    OP_SOFTMAX     = 9,
};

constexpr char     MOBILE_MAGIC[4]      = {'P','T','M','B'};
constexpr int32_t  MOBILE_VERSION       = 1;

namespace detail {

inline void w_bytes(std::ofstream& f, const void* p, size_t n) {
    f.write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
    if (!f) throw std::runtime_error("mobile: write failed");
}
inline void r_bytes(std::ifstream& f, void* p, size_t n) {
    f.read(static_cast<char*>(p), static_cast<std::streamsize>(n));
    if (!f) throw std::runtime_error("mobile: read failed");
}
inline void w_i32(std::ofstream& f, int32_t v) { w_bytes(f, &v, sizeof(v)); }
inline int32_t r_i32(std::ifstream& f) {
    int32_t v;
    r_bytes(f, &v, sizeof(v));
    return v;
}

// Dump one float tensor as: shape_dim, dims..., numel_bytes, data.
inline void write_weight(std::ofstream& f, const Tensor& t) {
    Tensor c = (t.is_cpu() ? t : t.cpu()).contiguous();
    if (c.nbytes() > static_cast<size_t>(INT32_MAX)) {
        throw std::runtime_error("mobile: a weight larger than 2 GiB does not fit the format");
    }
    if (c.dtype() != c10::ScalarType::Float) {
        throw std::runtime_error("mobile: only float32 weights supported");
    }
    int32_t dim = static_cast<int32_t>(c.dim());
    w_i32(f, dim);
    for (int32_t i = 0; i < dim; ++i) {
        w_i32(f, static_cast<int32_t>(c.size(i)));
    }
    int32_t nbytes = static_cast<int32_t>(c.nbytes());
    w_i32(f, nbytes);
    w_bytes(f, c.data_ptr(), static_cast<size_t>(nbytes));
}

// Count field of a (possibly corrupted) file: every counted item takes at least
// `item_bytes`, so a valid count never exceeds what is left in the file.
inline int32_t r_count(std::ifstream& f, std::streamoff file_size, std::streamoff item_bytes,
                       const char* what) {
    const int32_t n = r_i32(f);
    if (n < 0 || static_cast<std::streamoff>(n) > (file_size - f.tellg()) / item_bytes)
        throw std::runtime_error(std::string("mobile: corrupted file, bad ") + what + " " + std::to_string(n));
    return n;
}

inline Tensor read_weight(std::ifstream& f, std::streamoff file_size) {
    const int32_t dim = r_count(f, file_size, 4, "weight rank");
    std::vector<int64_t> shape(static_cast<size_t>(dim));
    int64_t numel = 1;
    for (auto& d : shape) {
        d = r_i32(f);
        if (d < 0 || (d > 0 && numel > file_size / d))
            throw std::runtime_error("mobile: corrupted file, bad weight shape");
        numel *= d;
    }
    const int32_t nbytes = r_count(f, file_size, 1, "weight size");
    if (numel * 4 != nbytes) throw std::runtime_error("mobile: weight nbytes mismatch");
    Tensor t = at::empty(shape, at::TensorOptions().dtype(c10::ScalarType::Float));
    if (nbytes > 0) r_bytes(f, t.mutable_data_ptr<float>(), static_cast<size_t>(nbytes));
    return t;
}

} // namespace detail

// ----------------------------------------------------------------------------
// Op record — N weight indices and N integer params.
// ----------------------------------------------------------------------------
struct OpRecord {
    int32_t              op_type;
    std::vector<int32_t> weight_ids;
    std::vector<int32_t> params;
};

// ----------------------------------------------------------------------------
// MobileExecutor — load + run.
// ----------------------------------------------------------------------------
class MobileExecutor {
public:
    // false: the file cannot be opened or is not a PTMB file of this version.
    // Throws on a truncated or corrupted file. The executor keeps its previous
    // model unless the whole file was read and checked.
    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        const std::streamoff size = f.tellg();
        f.seekg(0);

        char magic[4];
        detail::r_bytes(f, magic, 4);
        if (std::memcmp(magic, MOBILE_MAGIC, 4) != 0) return false;
        if (detail::r_i32(f) != MOBILE_VERSION) return false;

        std::vector<Tensor> weights(static_cast<size_t>(detail::r_count(f, size, 8, "weight count")));
        for (auto& w : weights) w = detail::read_weight(f, size);

        std::vector<OpRecord> ops(static_cast<size_t>(detail::r_count(f, size, 12, "op count")));
        std::vector<nn::ModulePtr> modules;
        for (auto& rec : ops) {
            rec.op_type = detail::r_i32(f);
            rec.weight_ids.resize(static_cast<size_t>(detail::r_count(f, size, 4, "weight id count")));
            for (auto& id : rec.weight_ids) id = detail::r_i32(f);
            rec.params.resize(static_cast<size_t>(detail::r_count(f, size, 4, "param count")));
            for (auto& p : rec.params) p = detail::r_i32(f);
            modules.push_back(prepare(rec, weights));
        }
        weights_ = std::move(weights);
        ops_ = std::move(ops);
        modules_ = std::move(modules);
        loaded_ = true;
        return true;
    }

    Tensor forward(const Tensor& input) {
        if (!loaded_) throw std::runtime_error("mobile: forward() called without a loaded model");
        if (input.dtype() != c10::ScalarType::Float || !input.is_cpu())
            throw std::runtime_error("mobile: input must be a float32 CPU tensor");
        // Inference only — no autograd.
        torch::autograd::NoGradGuard ng;

        Tensor x = input;
        for (size_t i = 0; i < ops_.size(); ++i) x = run_op(ops_[i], modules_[i].get(), x);
        return x;
    }

    size_t num_weights() const { return weights_.size(); }
    size_t num_ops()     const { return ops_.size();     }

    // Checks one record against the format and builds the module that executes it
    // (once, at load time: conv used to be constructed on every forward).
    static nn::ModulePtr prepare(const OpRecord& op, const std::vector<Tensor>& weights) {
        auto need = [&](bool ok, const char* what) {
            if (!ok) throw std::runtime_error("mobile: corrupted file, op " + std::to_string(op.op_type) + ": " + what);
        };
        auto shape_is = [&](size_t k, std::vector<int64_t> want) {
            need(weights[static_cast<size_t>(op.weight_ids[k])].sizes().vec() == want, "weight shape");
        };
        for (auto id : op.weight_ids) need(id >= 0 && static_cast<size_t>(id) < weights.size(), "weight id out of range");
        const auto& p = op.params;
        const auto& w = op.weight_ids;
        switch (op.op_type) {
            case OP_RELU: case OP_SIGMOID: case OP_TANH:
                return nullptr;
            case OP_LINEAR: {
                need(p.size() == 3 && w.size() == (p[2] ? 2u : 1u), "record layout");
                shape_is(0, {p[1], p[0]});
                if (p[2]) shape_is(1, {p[1]});
                return nullptr;
            }
            case OP_FLATTEN: need(p.size() == 2, "record layout"); return nullptr;
            case OP_SOFTMAX: need(p.size() == 1, "record layout"); return nullptr;
            case OP_CONV2D: {
                need(p.size() == 12 && w.size() == (p[11] ? 2u : 1u), "record layout");
                for (int i : {0, 1, 2, 3, 4, 5, 8, 9, 10}) need(p[i] > 0, "parameter must be positive");
                // Padding past the dilated kernel only adds constant output; in a damaged file
                // it is a request for gigabytes.
                for (int d : {0, 1}) {
                    need(p[6 + d] >= 0 && p[6 + d] <= static_cast<int64_t>(p[8 + d]) * (p[2 + d] - 1),
                         "bad padding");
                }
                need(p[0] % p[10] == 0 && p[1] % p[10] == 0, "channels not divisible by groups");
                shape_is(0, {p[1], p[0] / p[10], p[2], p[3]});
                if (p[11]) shape_is(1, {p[1]});
                auto conv = std::make_shared<nn::Conv2d>(
                    p[0], p[1], std::array<int64_t, 2>{p[2], p[3]}, std::array<int64_t, 2>{p[4], p[5]},
                    std::array<int64_t, 2>{p[6], p[7]}, std::array<int64_t, 2>{p[8], p[9]}, p[10], p[11] != 0);
                conv->get_parameter("weight")->data().copy_(weights[static_cast<size_t>(w[0])]);
                if (p[11]) conv->get_parameter("bias")->data().copy_(weights[static_cast<size_t>(w[1])]);
                return conv;
            }
            case OP_MAXPOOL2D: {
                // 9th parameter (ceil_mode) is absent in files written before it was stored.
                need(p.size() == 8 || p.size() == 9, "record layout");
                for (int i : {0, 1, 2, 3, 6, 7}) need(p[i] > 0, "parameter must be positive");
                need(p[4] >= 0 && p[5] >= 0 && 2 * p[4] <= p[0] && 2 * p[5] <= p[1], "bad padding");
                return std::make_shared<nn::MaxPool2d>(
                    std::array<int64_t, 2>{p[0], p[1]}, std::array<int64_t, 2>{p[2], p[3]},
                    std::array<int64_t, 2>{p[4], p[5]}, std::array<int64_t, 2>{p[6], p[7]},
                    p.size() == 9 && p[8] != 0);
            }
            case OP_BATCHNORM2D: {
                need(p.size() == 3 && w.size() == (p[1] ? 5u : 3u), "record layout");
                for (size_t k = 0; k + 1 < w.size(); ++k) shape_is(k, {p[0]});
                shape_is(w.size() - 1, {1});
                return nullptr;
            }
            default:
                need(false, "unknown op type");
                return nullptr;
        }
    }

private:
    Tensor run_op(const OpRecord& op, nn::Module* module, const Tensor& x) {
        if (module) return module->forward(x);
        switch (op.op_type) {
            case OP_LINEAR: {
                // params: [in_features, out_features, has_bias]; weights: [W, (bias)]
                PT_CHECK_MSG(x.dim() >= 1 && x.size(-1) == op.params[0], "mobile: wrong input size for Linear");
                const Tensor& W = weights_[op.weight_ids[0]];
                std::vector<int64_t> os = x.sizes().vec();
                os.back() = op.params[1];
                Tensor y = x.contiguous().reshape({-1, op.params[0]}).mm(W.t()).reshape(os);
                return op.params[2] ? y.add(weights_[op.weight_ids[1]]) : y;
            }
            case OP_RELU:    return x.relu();
            case OP_SIGMOID: return x.sigmoid();
            case OP_TANH:    return x.tanh();
            case OP_BATCHNORM2D: {
                // params: [num_features, affine, track]
                // weights: [gamma?, beta?, running_mean, running_var, eps_tensor]
                const int64_t C = op.params[0];
                PT_CHECK_MSG(x.dim() == 4 && x.size(1) == C, "mobile: wrong input shape for BatchNorm2d");
                const bool affine = op.params[1] != 0;
                const size_t k = affine ? 2 : 0;
                const float* g  = affine ? weights_[op.weight_ids[0]].data_ptr<float>() : nullptr;
                const float* be = affine ? weights_[op.weight_ids[1]].data_ptr<float>() : nullptr;
                const float* m  = weights_[op.weight_ids[k]].data_ptr<float>();
                const float* v  = weights_[op.weight_ids[k + 1]].data_ptr<float>();
                const float eps = weights_[op.weight_ids[k + 2]].data_ptr<float>()[0];

                // Inference-mode batchnorm: y = (x - rm) / sqrt(rv + eps) * gamma + beta
                const int64_t N = x.size(0), spatial = x.size(2) * x.size(3);
                Tensor out = at::empty(x.sizes().vec());
                Tensor xc = x.contiguous();
                const float* in_d = xc.data_ptr<float>();
                float* out_d = out.mutable_data_ptr<float>();
                for (int64_t n = 0; n < N; ++n) {
                    for (int64_t c = 0; c < C; ++c) {
                        const float mul = (g ? g[c] : 1.0f) / std::sqrt(v[c] + eps);
                        const float bc = be ? be[c] : 0.0f, mc = m[c];
                        const float* src = in_d + (n * C + c) * spatial;
                        float*       dst = out_d + (n * C + c) * spatial;
                        for (int64_t s = 0; s < spatial; ++s) dst[s] = (src[s] - mc) * mul + bc;
                    }
                }
                return out;
            }
            case OP_FLATTEN: return x.flatten(op.params[0], op.params[1]);
            case OP_SOFTMAX: return nn::Softmax(op.params[0]).forward(x);
            default:
                throw std::runtime_error("mobile: unknown op_type " + std::to_string(op.op_type));
        }
    }

    std::vector<nn::ModulePtr> modules_;   // conv/pool executors, null for stateless ops
    bool                  loaded_ = false;
    std::vector<Tensor>   weights_;
    std::vector<OpRecord> ops_;
};

// ----------------------------------------------------------------------------
// Export — visit each module of a Sequential, append weights + op record.
// ----------------------------------------------------------------------------
namespace detail {

inline void emit(std::vector<Tensor>& W, std::vector<OpRecord>& ops,
                 nn::Module* mod) {
    if (auto* m = dynamic_cast<nn::Linear*>(mod)) {
        OpRecord r;
        r.op_type = OP_LINEAR;
        int32_t wid = static_cast<int32_t>(W.size());
        W.push_back(m->get_parameter("weight")->data());
        r.weight_ids.push_back(wid);
        bool has_bias = (m->get_parameter("bias") != nullptr);
        if (has_bias) {
            r.weight_ids.push_back(static_cast<int32_t>(W.size()));
            W.push_back(m->get_parameter("bias")->data());
        }
        r.params = { static_cast<int32_t>(m->in_features()),
                     static_cast<int32_t>(m->out_features()),
                     has_bias ? 1 : 0 };
        ops.push_back(std::move(r));
        if (m->fused_relu()) ops.push_back({OP_RELU, {}, {}});
        return;
    }
    if (dynamic_cast<nn::ReLU*>(mod))    { ops.push_back({OP_RELU,    {}, {}}); return; }
    if (dynamic_cast<nn::Sigmoid*>(mod)) { ops.push_back({OP_SIGMOID, {}, {}}); return; }
    if (dynamic_cast<nn::Tanh*>(mod))    { ops.push_back({OP_TANH,    {}, {}}); return; }

    if (auto* m = dynamic_cast<nn::Conv2d*>(mod)) {
        OpRecord r;
        r.op_type = OP_CONV2D;
        r.weight_ids.push_back(static_cast<int32_t>(W.size()));
        W.push_back(m->get_parameter("weight")->data());
        bool has_bias = m->has_bias();
        if (has_bias) {
            r.weight_ids.push_back(static_cast<int32_t>(W.size()));
            W.push_back(m->get_parameter("bias")->data());
        }
        const auto& ks = m->kernel_size();
        const auto& st = m->stride();
        const auto& pd = m->padding();
        const auto& dl = m->dilation();
        r.params = {
            static_cast<int32_t>(m->in_channels()),
            static_cast<int32_t>(m->out_channels()),
            static_cast<int32_t>(ks[0]), static_cast<int32_t>(ks[1]),
            static_cast<int32_t>(st[0]), static_cast<int32_t>(st[1]),
            static_cast<int32_t>(pd[0]), static_cast<int32_t>(pd[1]),
            static_cast<int32_t>(dl[0]), static_cast<int32_t>(dl[1]),
            static_cast<int32_t>(m->groups()),
            has_bias ? 1 : 0
        };
        ops.push_back(std::move(r));
        return;
    }
    if (auto* m = dynamic_cast<nn::MaxPool2d*>(mod)) {
        OpRecord r;
        r.op_type = OP_MAXPOOL2D;
        const auto& ks = m->kernel_size();
        const auto& st = m->stride();
        const auto& pd = m->padding();
        const auto& dl = m->dilation();
        r.params = {
            static_cast<int32_t>(ks[0]), static_cast<int32_t>(ks[1]),
            static_cast<int32_t>(st[0]), static_cast<int32_t>(st[1]),
            static_cast<int32_t>(pd[0]), static_cast<int32_t>(pd[1]),
            static_cast<int32_t>(dl[0]), static_cast<int32_t>(dl[1]),
            m->ceil_mode() ? 1 : 0
        };
        ops.push_back(std::move(r));
        return;
    }
    if (auto* m = dynamic_cast<nn::BatchNorm2d*>(mod)) {
        if (!m->track_running_stats() || !m->get_buffer("running_mean")) {
            throw std::runtime_error("mobile::export_model: BatchNorm2d without running statistics "
                                     "normalises by the batch and has no inference form");
        }
        OpRecord r;
        r.op_type = OP_BATCHNORM2D;
        bool affine = m->affine();
        if (affine) {
            r.weight_ids.push_back(static_cast<int32_t>(W.size()));
            W.push_back(m->get_parameter("weight")->data());
            r.weight_ids.push_back(static_cast<int32_t>(W.size()));
            W.push_back(m->get_parameter("bias")->data());
        }
        // Always emit running_mean/running_var (BN inference needs them).
        r.weight_ids.push_back(static_cast<int32_t>(W.size()));
        W.push_back(m->get_buffer("running_mean")->data());
        r.weight_ids.push_back(static_cast<int32_t>(W.size()));
        W.push_back(m->get_buffer("running_var")->data());
        // Pack eps as a 1-element float tensor.
        Tensor eps_t = at::empty({1}, at::TensorOptions().dtype(c10::ScalarType::Float));
        eps_t.mutable_data_ptr<float>()[0] = static_cast<float>(m->eps());
        r.weight_ids.push_back(static_cast<int32_t>(W.size()));
        W.push_back(eps_t);

        r.params = {
            static_cast<int32_t>(m->num_features()),
            affine ? 1 : 0,
            m->track_running_stats() ? 1 : 0
        };
        ops.push_back(std::move(r));
        return;
    }
    if (auto* m = dynamic_cast<nn::Flatten*>(mod)) {
        OpRecord r;
        r.op_type = OP_FLATTEN;
        r.params = { static_cast<int32_t>(m->start_dim()), static_cast<int32_t>(m->end_dim()) };
        ops.push_back(std::move(r));
        return;
    }
    if (auto* m = dynamic_cast<nn::Softmax*>(mod)) {
        OpRecord r;
        r.op_type = OP_SOFTMAX;
        r.params = { static_cast<int32_t>(m->dim()) };
        ops.push_back(std::move(r));
        return;
    }

    if (dynamic_cast<nn::Identity*>(mod)) return;
    if (dynamic_cast<nn::Dropout*>(mod) && !mod->is_training()) return;
    if (auto* m = dynamic_cast<nn::Sequential*>(mod)) {
        for (size_t i = 0; i < m->size(); ++i) if ((*m)[i]) emit(W, ops, (*m)[i].get());
        return;
    }

    throw std::runtime_error("mobile::export_model: unsupported module type '"
                             + mod->name() + "'");
}

} // namespace detail

inline bool export_model(nn::Sequential& model,
                         const Tensor& /*example_input*/,
                         const std::string& path) {
    std::vector<Tensor>   weights;
    std::vector<OpRecord> ops;

    // Walk Sequential children in registration order.
    for (size_t i = 0; i < model.size(); ++i) {
        nn::ModulePtr mp = model[i];
        if (!mp) continue;
        detail::emit(weights, ops, mp.get());
    }

    // What the executor would refuse to load is refused here, before the file exists.
    for (const auto& op : ops) MobileExecutor::prepare(op, weights);

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;

    detail::w_bytes(f, MOBILE_MAGIC, 4);
    detail::w_i32(f, MOBILE_VERSION);

    detail::w_i32(f, static_cast<int32_t>(weights.size()));
    for (const auto& w : weights) detail::write_weight(f, w);

    detail::w_i32(f, static_cast<int32_t>(ops.size()));
    for (const auto& op : ops) {
        detail::w_i32(f, op.op_type);
        detail::w_i32(f, static_cast<int32_t>(op.weight_ids.size()));
        for (auto id : op.weight_ids) detail::w_i32(f, id);
        detail::w_i32(f, static_cast<int32_t>(op.params.size()));
        for (auto p  : op.params)     detail::w_i32(f, p);
    }
    return static_cast<bool>(f);
}

} // namespace mobile
} // namespace torch
