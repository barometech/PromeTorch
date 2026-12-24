// ============================================================================
// pipeline_schedule.h — 1F1B (one-forward-one-backward) pipeline schedule
// ============================================================================
// Multi-process pipeline parallelism: the model is split into S stages, each
// stage runs in its own PROCESS (matching torch::distributed::fsdp's model) and
// a batch is split into M micro-batches. Stages exchange activations (forward)
// and activation gradients (backward) through files in a per-run session
// directory (see file_session.h), so files of an earlier job can never be read.
//
// Training: Pipeline1F1BStage::train_step(input, target, loss_fn)
//   * stage 0 splits `input` into M micro-batches whose sizes differ by at most
//     one row — every sample is used, B % M != 0 is fine (B >= M required);
//   * each stage runs forward WITH autograd; intermediate activations received
//     from stage i-1 are leaves that require grad;
//   * the last stage evaluates loss_fn(output_mb, target_mb) — loss_fn must
//     return the MEAN loss of the micro-batch — and back-propagates it with
//     weight n_mb / B, so the gradient accumulated over the M micro-batches is
//     exactly the gradient of the full-batch mean loss (the same as running
//     the unsplit model on the whole batch);
//   * stage i > 0 sends dL/d(input_mb) to stage i-1, which continues backward
//     through its own graph. Every stage's parameters receive their .grad
//     (accumulated, like Tensor::backward — zero grads before a step), and the
//     caller then runs its optimizer step on its stage.
//   Returns the full-batch loss on the last stage, an undefined tensor elsewhere.
//
// Inference: Pipeline1F1BStage::run(input) — the same forward pipeline without
// autograd and without any backward traffic; the last stage returns the
// concatenated outputs (all B rows).
//
// Schedule for S stages and M micro-batches (PipeDream-Flush / Megatron 1F1B):
//   warmup (stage i): min(S - i, M) forwards; steady state: alternate
//   (backward, forward) until the forwards are exhausted; cooldown: the
//   remaining backwards. At most S - i activations are alive on stage i.
//
// History: until 2026-09 the "backward" of this class sent a tensor of zeros
// upstream and never ran autograd (R08, audit 1fe1c4a); the self-test compared
// forward outputs only. train_step() is the real implementation.
// ============================================================================
#pragma once

#include "torch/distributed/file_session.h"
#include "torch/nn/modules/container.h"
#include "torch/nn/parallel/pipeline.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

// Feature macro: Pipeline1F1BStage::train_step() performs a real backward.
#define PT_PIPELINE_1F1B_HAS_BACKWARD 1

namespace torch { namespace distributed {

struct PipelineScheduleConfig {
    int num_stages  = 2;
    int num_micros  = 4;
    std::string sync_dir = "/dev/shm/pt_pipe1f1b";   // base dir; each run uses <sync_dir>/s_<id>
    int timeout_ms  = 60000;                         // wall-clock budget of every wait
    int poll_us     = 500;
};

namespace pipe_detail {

inline void mkdir_p(const std::string& d) { file_session::mkdir_p(d); }

inline std::string fwd_path(const std::string& dir, int stage, int64_t step, int mb) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/fwd_s%d_t%lld_m%d.bin", dir.c_str(), stage, (long long)step, mb);
    return buf;
}
inline std::string bwd_path(const std::string& dir, int stage, int64_t step, int mb) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/bwd_s%d_t%lld_m%d.bin", dir.c_str(), stage, (long long)step, mb);
    return buf;
}

// Wait until `p` exists (files are published with an atomic rename).
inline void wait_file(const std::string& p, int timeout_ms, int poll_us) {
    file_session::Deadline dl(timeout_ms);
    while (!file_session::path_exists(p)) {
        if (dl.expired()) throw std::runtime_error("pipe1f1b: timeout (" + std::to_string(timeout_ms) +
                                                   " ms) waiting for " + p);
        file_session::sleep_us(poll_us);
    }
}

static constexpr uint32_t kTensorMagic = 0x46314650u;   // "PF1F"
static constexpr int      kMaxDim      = 8;

// [magic u32][ndim i32][sizes i64 * ndim][float32 data]; published atomically.
inline void write_tensor(const std::string& path, const at::Tensor& t) {
    if (t.dtype() != c10::ScalarType::Float)
        throw std::runtime_error("pipe1f1b: only float32 activations/gradients are supported");
    at::Tensor c = t.is_contiguous() ? t : t.contiguous();
    const int ndim = (int)c.dim();
    if (ndim > kMaxDim) throw std::runtime_error("pipe1f1b: tensor rank > 8");
    std::vector<char> buf(sizeof(uint32_t) + sizeof(int) + sizeof(int64_t) * (size_t)ndim +
                          sizeof(float) * (size_t)c.numel());
    char* p = buf.data();
    std::memcpy(p, &kTensorMagic, sizeof(uint32_t)); p += sizeof(uint32_t);
    std::memcpy(p, &ndim, sizeof(int));               p += sizeof(int);
    for (int i = 0; i < ndim; ++i) { int64_t s = c.size(i); std::memcpy(p, &s, sizeof(int64_t)); p += sizeof(int64_t); }
    if (c.numel() > 0) std::memcpy(p, c.data_ptr<float>(), sizeof(float) * (size_t)c.numel());
    file_session::atomic_write(path, buf.data(), buf.size());
}

inline at::Tensor read_tensor(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("pipe1f1b: cannot read " + path);
    auto fail = [&](const char* why) -> at::Tensor {
        std::fclose(f);
        throw std::runtime_error(std::string("pipe1f1b: malformed file ") + path + ": " + why);
    };
    uint32_t magic = 0; int ndim = -1;
    if (std::fread(&magic, sizeof(uint32_t), 1, f) != 1 || magic != kTensorMagic) return fail("bad magic");
    if (std::fread(&ndim, sizeof(int), 1, f) != 1 || ndim < 0 || ndim > kMaxDim) return fail("bad rank");
    std::vector<int64_t> sizes((size_t)ndim);
    int64_t numel = 1;
    for (int i = 0; i < ndim; ++i) {
        if (std::fread(&sizes[(size_t)i], sizeof(int64_t), 1, f) != 1) return fail("truncated header");
        if (sizes[(size_t)i] < 0 || sizes[(size_t)i] > (int64_t)1 << 40) return fail("bad size");
        numel *= sizes[(size_t)i];
        if (numel > ((int64_t)1 << 40)) return fail("tensor too large");
    }
    at::Tensor out = at::empty(sizes);
    if (numel > 0 && std::fread(out.mutable_data_ptr<float>(), sizeof(float), (size_t)numel, f) != (size_t)numel)
        return fail("truncated payload");
    char extra;
    if (std::fread(&extra, 1, 1, f) != 0) return fail("trailing bytes");
    std::fclose(f);
    return out;
}

// Consume a file written by a neighbour stage: wait, read, delete.
inline at::Tensor receive(const std::string& path, int timeout_ms, int poll_us) {
    wait_file(path, timeout_ms, poll_us);
    at::Tensor t = read_tensor(path);
    std::remove(path.c_str());
    return t;
}

// Balanced split of B rows into M micro-batches (sizes differ by at most 1).
inline void micro_range(int64_t B, int M, int mb, int64_t& begin, int64_t& len) {
    const int64_t base = B / M, rem = B % M;
    begin = (int64_t)mb * base + std::min<int64_t>(mb, rem);
    len = base + (mb < rem ? 1 : 0);
}

}  // namespace pipe_detail

// ----------------------------------------------------------------------------
// One-process view of a 1F1B stage.
// ----------------------------------------------------------------------------
class Pipeline1F1BStage {
public:
    // loss_fn(output_mb, target_mb) -> scalar MEAN loss of the micro-batch.
    using LossFn = std::function<at::Tensor(const at::Tensor&, const at::Tensor&)>;

    // Validates the configuration and joins the per-run session of all S
    // stages (blocks until every stage has constructed its Pipeline1F1BStage
    // with the same sync_dir, or cfg.timeout_ms expires).
    Pipeline1F1BStage(std::shared_ptr<nn::Sequential> stage_mod,
                      const PipelineScheduleConfig& cfg, int stage_id)
        : stage_(std::move(stage_mod)), cfg_(cfg), stage_id_(stage_id) {
        if (!stage_) throw std::invalid_argument("Pipeline1F1BStage: stage module is null");
        if (cfg_.num_stages < 1) throw std::invalid_argument("Pipeline1F1BStage: num_stages must be >= 1");
        if (cfg_.num_micros < 1) throw std::invalid_argument("Pipeline1F1BStage: num_micros must be >= 1");
        if (stage_id_ < 0 || stage_id_ >= cfg_.num_stages)
            throw std::invalid_argument("Pipeline1F1BStage: stage_id " + std::to_string(stage_id_) +
                                        " out of range [0, " + std::to_string(cfg_.num_stages) + ")");
        if (cfg_.timeout_ms <= 0 || cfg_.poll_us <= 0)
            throw std::invalid_argument("Pipeline1F1BStage: timeout_ms and poll_us must be > 0");
        session_dir_ = file_session::establish_file_session(cfg_.sync_dir, stage_id_, cfg_.num_stages,
                                                            cfg_.timeout_ms, cfg_.poll_us);
    }

    // Forward-only pipelined evaluation (no autograd, no backward traffic).
    // `input_first_stage` is used by stage 0 only. The last stage returns the
    // outputs of all micro-batches concatenated along dim 0 (all B rows).
    at::Tensor run(const at::Tensor& input_first_stage) {
        torch::autograd::NoGradGuard no_grad;
        const int M = cfg_.num_micros;
        const int64_t step = step_++;
        if (stage_id_ == 0) check_batch(input_first_stage, "input");
        std::vector<at::Tensor> outs;
        for (int mb = 0; mb < M; ++mb) {
            at::Tensor in = stage_input(input_first_stage, step, mb);
            at::Tensor out = stage_->forward(in);
            if (is_last()) outs.push_back(out);
            else pipe_detail::write_tensor(pipe_detail::fwd_path(session_dir_, stage_id_, step, mb), out);
        }
        last_outputs_ = is_last() ? at::cat(outs, 0) : at::Tensor();
        return last_outputs_;
    }

    // One 1F1B training step (see header). Parameter gradients of this stage are
    // ACCUMULATED into .grad; call the optimizer on this stage afterwards.
    // `input` is read by stage 0, `target` and `loss_fn` by the last stage.
    at::Tensor train_step(const at::Tensor& input, const at::Tensor& target, const LossFn& loss_fn) {
        const int S = cfg_.num_stages, M = cfg_.num_micros, id = stage_id_;
        const int64_t step = step_++;
        if (id == 0) check_batch(input, "input");
        if (is_last()) {
            check_batch(target, "target");
            if (!loss_fn) throw std::invalid_argument("Pipeline1F1BStage::train_step: loss_fn is empty on the last stage");
        }
        torch::autograd::EnableGradGuard enable_grad;   // restores the caller's mode on exit

        std::vector<at::Tensor> saved_in((size_t)M), saved_out((size_t)M), saved_loss((size_t)M);
        std::vector<at::Tensor> outs;
        double total_loss = 0.0;

        auto forward_one = [&](int mb) {
            at::Tensor in = stage_input(input, step, mb);
            if (id > 0) {   // activation from the previous stage: a leaf that collects dL/d(input)
                in.set_requires_grad(true);
                torch::autograd::ensure_autograd_meta_impl(in);
            }
            at::Tensor out = stage_->forward(in);
            if (is_last()) {
                int64_t tb, tl;
                pipe_detail::micro_range(target.size(0), M, mb, tb, tl);
                if (out.dim() < 1 || out.size(0) != tl)
                    throw std::runtime_error("Pipeline1F1BStage: micro-batch " + std::to_string(mb) +
                                             " has " + std::to_string(out.dim() ? out.size(0) : 0) +
                                             " rows but the target slice has " + std::to_string(tl) +
                                             " (input and target batch sizes differ?)");
                at::Tensor l = loss_fn(out, target.narrow(0, tb, tl));
                if (!l.defined() || l.numel() != 1)
                    throw std::runtime_error("Pipeline1F1BStage: loss_fn must return a scalar");
                const float w = (float)tl / (float)target.size(0);
                total_loss += (double)w * (double)l.contiguous().data_ptr<float>()[0];
                saved_loss[(size_t)mb] = torch::autograd::mul_autograd(l, at::full({}, w));
                outs.push_back(out.detach());
            } else {
                pipe_detail::write_tensor(pipe_detail::fwd_path(session_dir_, id, step, mb), out);
            }
            saved_in[(size_t)mb] = in;
            saved_out[(size_t)mb] = out;
        };

        auto backward_one = [&](int mb) {
            at::Tensor& out = saved_out[(size_t)mb];
            if (is_last()) {
                at::Tensor& l = saved_loss[(size_t)mb];
                if (l.requires_grad()) torch::autograd::tensor_backward(l);
            } else {
                at::Tensor g = pipe_detail::receive(pipe_detail::bwd_path(session_dir_, id, step, mb),
                                                    cfg_.timeout_ms, cfg_.poll_us);
                if (g.sizes() != out.sizes())
                    throw std::runtime_error("Pipeline1F1BStage: gradient shape mismatch for micro-batch " +
                                             std::to_string(mb));
                if (out.requires_grad()) torch::autograd::backward({out}, {g});
            }
            if (id > 0) {
                at::Tensor gin = saved_in[(size_t)mb].grad();
                // an input the stage output does not depend on has a zero gradient
                if (!gin.defined()) gin = at::zeros(saved_in[(size_t)mb].sizes().vec());
                pipe_detail::write_tensor(pipe_detail::bwd_path(session_dir_, id - 1, step, mb), gin);
            }
            saved_in[(size_t)mb] = at::Tensor();
            saved_out[(size_t)mb] = at::Tensor();
            saved_loss[(size_t)mb] = at::Tensor();
        };

        int f = 0, b = 0;
        const int warmup = std::min(S - id, M);
        for (int k = 0; k < warmup; ++k) forward_one(f++);
        while (f < M) { backward_one(b++); forward_one(f++); }
        while (b < M) backward_one(b++);

        last_outputs_ = is_last() ? at::cat(outs, 0) : at::Tensor();
        return is_last() ? at::full({}, (float)total_loss) : at::Tensor();
    }

    // Outputs of the last run()/train_step() on the last stage (detached).
    const at::Tensor& last_outputs() const { return last_outputs_; }
    const std::string& session_dir() const { return session_dir_; }
    int stage_id() const { return stage_id_; }

private:
    bool is_last() const { return stage_id_ == cfg_.num_stages - 1; }

    void check_batch(const at::Tensor& t, const char* what) const {
        if (!t.defined() || t.dim() < 1)
            throw std::invalid_argument(std::string("Pipeline1F1BStage: ") + what + " must have a batch dimension");
        if (t.size(0) < cfg_.num_micros)
            throw std::invalid_argument(std::string("Pipeline1F1BStage: ") + what + " batch " +
                                        std::to_string(t.size(0)) + " < num_micros " +
                                        std::to_string(cfg_.num_micros) + " (empty micro-batches)");
    }

    at::Tensor stage_input(const at::Tensor& input, int64_t step, int mb) {
        if (stage_id_ == 0) {
            int64_t begin, len;
            pipe_detail::micro_range(input.size(0), cfg_.num_micros, mb, begin, len);
            return input.narrow(0, begin, len).contiguous();
        }
        return pipe_detail::receive(pipe_detail::fwd_path(session_dir_, stage_id_ - 1, step, mb),
                                    cfg_.timeout_ms, cfg_.poll_us);
    }

    std::shared_ptr<nn::Sequential>  stage_;
    PipelineScheduleConfig           cfg_;
    int                              stage_id_ = 0;
    std::string                      session_dir_;
    int64_t                          step_ = 0;
    at::Tensor                       last_outputs_;

public:
    // Every message file is deleted by its consumer; the (then empty) session
    // directory is removed by whichever stage finishes last.
    ~Pipeline1F1BStage() { if (!session_dir_.empty()) file_session::remove_dir_if_empty(session_dir_); }
    Pipeline1F1BStage(const Pipeline1F1BStage&) = delete;
    Pipeline1F1BStage& operator=(const Pipeline1F1BStage&) = delete;
};

// ----------------------------------------------------------------------------
// Self-test (POSIX, fork): S = 2 stages, M = 4 micro-batches, B = 10 rows
// (B % M != 0). Checks, against the unsplit model on the whole batch:
//   (a) run(): forward outputs of all 10 rows;
//   (b) train_step(): the gradient of every stage parameter equals the
//       full-batch mean-loss gradient (and is non-zero).
// Returns 0 on success.
// ----------------------------------------------------------------------------
#if !defined(_WIN32)
namespace pipe_detail {

// Autograd-aware tiny linear layer (y = x @ w). Member Tensor::matmul does not
// record an autograd graph, so the explicit *_autograd op is required here.
struct TinyLinear : public nn::Module {
    nn::Parameter w;
    int inF, outF;
    TinyLinear(int in, int out, int seed)
        : nn::Module("TinyLinear"), inF(in), outF(out) {
        std::srand(seed);
        at::Tensor t = at::empty({in * out});
        float* p = t.mutable_data_ptr<float>();
        for (int i = 0; i < in * out; ++i)
            p[i] = ((std::rand() % 1000) - 500) / 5000.0f;
        w = nn::Parameter(t.view({in, out}));
        register_parameter("w", w);
    }
    at::Tensor forward(const at::Tensor& x) override {
        return torch::autograd::matmul_autograd(x, get_parameter("w")->data());
    }
};

inline std::shared_ptr<nn::Sequential> build_4layer_mlp(int seed) {
    auto seq = std::make_shared<nn::Sequential>();
    seq->push_back(std::make_shared<TinyLinear>(8, 16, seed + 1));
    seq->push_back(std::make_shared<TinyLinear>(16, 16, seed + 2));
    seq->push_back(std::make_shared<TinyLinear>(16, 16, seed + 3));
    seq->push_back(std::make_shared<TinyLinear>(16, 4, seed + 4));
    return seq;
}

inline std::shared_ptr<nn::Sequential> stage_slice(
        const std::shared_ptr<nn::Sequential>& full, int lo, int hi) {
    auto out = std::make_shared<nn::Sequential>();
    for (int i = lo; i < hi; ++i) out->push_back((*full)[(size_t)i]);
    return out;
}

inline at::Tensor selftest_mse(const at::Tensor& y, const at::Tensor& t) {
    at::Tensor d = torch::autograd::sub_autograd(y, t);
    return torch::autograd::mean_autograd(torch::autograd::mul_autograd(d, d));
}

inline void selftest_dump(const std::string& path, const std::vector<at::Tensor>& ts) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    for (const auto& t : ts) {
        int64_t n = t.defined() ? t.numel() : -1;
        std::fwrite(&n, sizeof(n), 1, f);
        if (n > 0) { at::Tensor c = t.contiguous(); std::fwrite(c.data_ptr<float>(), sizeof(float), (size_t)n, f); }
    }
    std::fclose(f);
}

inline bool selftest_load(const std::string& path, std::vector<std::vector<float>>& out, size_t count) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.clear();
    for (size_t i = 0; i < count; ++i) {
        int64_t n = 0;
        if (std::fread(&n, sizeof(n), 1, f) != 1 || n < 0) { std::fclose(f); return false; }
        std::vector<float> v((size_t)n);
        if (n > 0 && std::fread(v.data(), sizeof(float), (size_t)n, f) != (size_t)n) { std::fclose(f); return false; }
        out.push_back(std::move(v));
    }
    std::fclose(f);
    return true;
}

}  // namespace pipe_detail

inline int pipeline_1f1b_selftest_main(
        const std::string& sync_dir = "/dev/shm/pt_pipe1f1b_test") {
    using namespace pipe_detail;
    constexpr int S = 2, M = 4, B = 10;
    const std::string work = sync_dir + "/selftest_" + std::to_string((int)getpid());
    file_session::mkdir_p(work);
    const std::string res_path[S] = {work + "/stage0.bin", work + "/stage1.bin"};
    for (const auto& p : res_path) std::remove(p.c_str());

    at::Tensor x = at::empty({B, 8}), t = at::empty({B, 4});
    {
        float* xp = x.mutable_data_ptr<float>();
        float* tp = t.mutable_data_ptr<float>();
        for (int i = 0; i < B * 8; ++i) xp[i] = (i % 7) / 10.0f - 0.3f;
        for (int i = 0; i < B * 4; ++i) tp[i] = (i % 5) / 10.0f - 0.2f;
    }

    // Reference: unsplit model, whole batch, autograd.
    auto ref = build_4layer_mlp(42);
    at::Tensor y_ref = ref->forward(x);
    torch::autograd::tensor_backward(selftest_mse(y_ref, t));
    std::vector<std::vector<float>> ref_grads;
    for (auto* p : ref->parameters(true)) {
        at::Tensor g = p->grad();
        if (!g.defined()) { std::fprintf(stderr, "pipe1f1b: reference has no gradient\n"); return 4; }
        at::Tensor c = g.contiguous();
        ref_grads.emplace_back(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
    }

    PipelineScheduleConfig cfg;
    cfg.num_stages = S; cfg.num_micros = M; cfg.sync_dir = work;
    cfg.timeout_ms = 30000; cfg.poll_us = 200;

    std::fflush(stdout); std::fflush(stderr);
    pid_t pids[S] = {0};
    for (int id = 0; id < S; ++id) {
        pid_t pid = fork();
        if (pid == 0) {
            alarm(120);
            int rc = 0;
            try {
                auto full = build_4layer_mlp(42);
                int N = (int)full->size();
                auto stage = stage_slice(full, (id * N) / S, ((id + 1) * N) / S);
                Pipeline1F1BStage worker(stage, cfg, id);
                at::Tensor y = worker.run(x);
                worker.train_step(x, t, selftest_mse);
                std::vector<at::Tensor> dump;
                dump.push_back(y);
                for (auto* p : stage->parameters(true)) dump.push_back(p->grad());
                selftest_dump(res_path[id], dump);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "pipe1f1b: stage %d failed: %s\n", id, e.what());
                rc = 3;
            }
            std::fflush(stderr);
            std::_Exit(rc);
        }
        if (pid < 0) { std::fprintf(stderr, "pipe1f1b: fork failed\n"); return 2; }
        pids[id] = pid;
    }
    int bad_exit = 0;
    for (int i = 0; i < S; ++i) {
        int st = 0;
        waitpid(pids[i], &st, 0);
        if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) ++bad_exit;
    }
    if (bad_exit) { std::fprintf(stderr, "pipe1f1b: %d stage process(es) failed\n", bad_exit); return 2; }

    auto max_err = [](const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) return INFINITY;
        float m = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            float e = std::fabs(a[i] - b[i]);
            if (!(e <= m)) m = e;   // NaN propagates
        }
        return m;
    };
    std::vector<std::vector<float>> s0, s1;
    if (!selftest_load(res_path[0], s0, 3) || !selftest_load(res_path[1], s1, 3)) {
        std::fprintf(stderr, "pipe1f1b: missing stage results\n");
        return 2;
    }
    at::Tensor yr = y_ref.contiguous();
    std::vector<float> yv(yr.data_ptr<float>(), yr.data_ptr<float>() + yr.numel());
    float e_fwd = max_err(s1[0], yv);
    float e_grad = 0.0f, g_max = 0.0f;
    const std::vector<float>* got[4] = {&s0[1], &s0[2], &s1[1], &s1[2]};
    for (int k = 0; k < 4; ++k) {
        e_grad = std::max(e_grad, max_err(*got[k], ref_grads[(size_t)k]));
        for (float v : ref_grads[(size_t)k]) g_max = std::max(g_max, std::fabs(v));
    }
    std::fprintf(stderr, "pipe1f1b: forward err=%.3e (rows=%zu/%d)  grad err=%.3e (max|grad|=%.3e)\n",
                 e_fwd, s1[0].size() / 4, B, e_grad, g_max);
    for (const auto& p : res_path) std::remove(p.c_str());
    file_session::remove_dir_if_empty(work);   // stages removed their (empty) session dirs
    return (e_fwd < 1e-5f && g_max > 1e-4f && e_grad < 1e-6f + 1e-4f * g_max) ? 0 : 1;
}
#endif  // !_WIN32

}}  // namespace torch::distributed
