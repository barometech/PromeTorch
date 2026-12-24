// ============================================================================
// fsdp.h — Fully Sharded Data Parallel + ZeRO for PromeTorch (CPU/Elbrus)
// ============================================================================
// Implements PyTorch FSDP and DeepSpeed ZeRO sharding entirely with file-based
// inter-process collectives (no MPI/NCCL). Designed to compile on E2K (LCC) and
// run across multiple processes that share /dev/shm (tmpfs).
//
// Sharding model
// --------------
// Every parameter is treated as a flat float32 array. Each rank owns the slice
//   [rank * ceil(N / W), min((rank+1) * ceil(N / W), N))
// where N = numel(param) and W = world_size. The shard owned by this rank is
// kept in `local_shards_[i]`. Parameters that share one tensor (tied weights)
// are sharded once and stay tied.
//
// Training loop (FULL_SHARD / SHARD_GRAD_OP):
//   out = fsdp.forward(x)          // gathers the full parameters if needed
//   loss.backward()
//   fsdp.reduce_scatter_grads()    // p->grad() = my shard of the SUM over ranks
//                                  // (divide by world_size for a mean);
//                                  // FULL_SHARD also frees the full parameters
//   update fsdp.local_shards()[i] (or run an optimizer over
//   fsdp.shard_parameters(), whose .grad is the same shard)
//   next forward() re-gathers the updated shards.
// reshard_params() frees resident full parameters; it never overwrites shards
// that were updated after reduce_scatter_grads().
//
// Sharding strategies
// -------------------
//   FULL_SHARD     : params + grads sharded between steps (ZeRO-3 layout; the
//                    whole model is gathered for forward/backward, there is no
//                    per-layer gathering, so PEAK memory is not reduced)
//   SHARD_GRAD_OP  : params replicated, grads sharded       (== ZeRO-2)
//   NO_SHARD       : pure replicated DDP                    (== ZeRO-0)
//   Optimizer state is sharded only if the optimizer is built over
//   shard_parameters().
//
// Wire protocol
// -------------
// All files live in a per-run session directory <sync_dir>/s_<id> created by
// file_session::establish_file_session() in the constructor, so files of an
// earlier job with the same sync_dir are never read. Generation counter `gen_`
// increments every collective. Each rank publishes
//   <session>/p{idx}_r{rank}_g{gen}.bin        (tmp + atomic rename)
// Readers wait for the .bin, read it, then drop a marker
//   <session>/p{idx}_r{rank}_g{gen}.done
// Rank 0 deletes the files of a generation only after every rank's .done
// marker exists (no sleep-based cleanup).
//
// Self-test
// ---------
// `fsdp_selftest_main()` forks two child processes, each training an identical
// 4-layer MLP (autograd-aware ops) on its half of the batch under FULL_SHARD
// for two steps, and compares the parameters against a single-process
// global-batch baseline (max |diff| < 1e-5, and the baseline must move).
// ============================================================================
#pragma once

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/distributed/file_session.h"
#include "torch/nn/module.h"
#include "torch/nn/parameter.h"
#include "torch/optim/optimizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cmath>

#if !defined(_WIN32)
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace torch { namespace distributed {

// ----------------------------------------------------------------------------
// Configuration
// ----------------------------------------------------------------------------
struct FSDPConfig {
    int rank        = 0;
    int world_size  = 1;
    std::string sync_dir = "/dev/shm/pt_fsdp";   // base dir; the run uses <sync_dir>/s_<id>
    int timeout_ms  = 120000;          // per-wait wall-clock budget
    int poll_us     = 1000;            // poll interval for files

    enum class ShardingStrategy { FULL_SHARD, SHARD_GRAD_OP, NO_SHARD };
    ShardingStrategy strategy = ShardingStrategy::FULL_SHARD;
};

// ----------------------------------------------------------------------------
// Internal helpers — file-based collectives
// ----------------------------------------------------------------------------
namespace fsdp_detail {

inline void mkdir_p(const std::string& dir) { file_session::mkdir_p(dir); }

inline std::string shard_path(const std::string& dir, int pidx, int rank, int gen) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/p%d_r%d_g%d.bin", dir.c_str(), pidx, rank, gen);
    return buf;
}
inline std::string done_path(const std::string& dir, int pidx, int rank, int gen) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/p%d_r%d_g%d.done", dir.c_str(), pidx, rank, gen);
    return buf;
}

inline void write_blob(const std::string& path, const float* data, int64_t n) {
    file_session::atomic_write(path, data, sizeof(float) * (size_t)n);
}

inline void read_blob(const std::string& path, float* data, int64_t n) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("fsdp: cannot read " + path);
    size_t r = n > 0 ? std::fread(data, sizeof(float), (size_t)n, f) : 0;
    char extra;
    bool trailing = std::fread(&extra, 1, 1, f) != 0;
    std::fclose(f);
    if ((int64_t)r != n || trailing)
        throw std::runtime_error("fsdp: size mismatch reading " + path +
                                 " (ranks disagree on the parameter shapes?)");
}

// Like read_blob, but an empty file means "no data" (returns false).
inline bool read_blob_or_empty(const std::string& path, float* data, int64_t n) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("fsdp: cannot read " + path);
    char first;
    if (std::fread(&first, 1, 1, f) != 1) { std::fclose(f); return false; }
    std::fclose(f);
    read_blob(path, data, n);
    return true;
}

inline void touch(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("fsdp: cannot create " + path);
    std::fclose(f);
}

inline void wait_file(const std::string& path, int timeout_ms, int poll_us) {
    file_session::Deadline dl(timeout_ms);
    while (!file_session::path_exists(path)) {
        if (dl.expired())
            throw std::runtime_error("fsdp: timeout (" + std::to_string(timeout_ms) +
                                     " ms) waiting for " + path);
        file_session::sleep_us(poll_us);
    }
}

// shard layout helpers
inline int64_t shard_chunk(int64_t numel, int world_size) {
    return (numel + world_size - 1) / world_size;
}
inline int64_t shard_begin(int64_t numel, int rank, int world_size) {
    int64_t c = shard_chunk(numel, world_size);
    int64_t b = (int64_t)rank * c;
    return b > numel ? numel : b;
}
inline int64_t shard_end(int64_t numel, int rank, int world_size) {
    int64_t c = shard_chunk(numel, world_size);
    int64_t e = (int64_t)(rank + 1) * c;
    return e > numel ? numel : e;
}
inline int64_t shard_size(int64_t numel, int rank, int world_size) {
    return shard_end(numel, rank, world_size) - shard_begin(numel, rank, world_size);
}

}  // namespace fsdp_detail

// ----------------------------------------------------------------------------
// FullyShardedDataParallel — sharded module wrapper
// ----------------------------------------------------------------------------
class FullyShardedDataParallel : public nn::Module {
public:
    FullyShardedDataParallel(std::shared_ptr<nn::Module> module, const FSDPConfig& cfg)
        : nn::Module("FSDP"), module_(std::move(module)), cfg_(cfg) {
        if (!module_) throw std::runtime_error("FSDP: module is null");
        if (cfg_.world_size <= 0) throw std::runtime_error("FSDP: bad world_size");
        if (cfg_.rank < 0 || cfg_.rank >= cfg_.world_size)
            throw std::runtime_error("FSDP: bad rank");
        if (cfg_.timeout_ms <= 0 || cfg_.poll_us <= 0)
            throw std::runtime_error("FSDP: timeout_ms and poll_us must be > 0");

        register_module("module", module_);
        // Per-run namespace: stale files of earlier jobs can never be read.
        dir_ = file_session::establish_file_session(cfg_.sync_dir, cfg_.rank, cfg_.world_size,
                                                    cfg_.timeout_ms, cfg_.poll_us);

        // Snapshot the parameters in deterministic order. Parameters that share
        // one tensor (tied weights) are managed once; the other Parameter
        // objects are kept as aliases and always receive the same tensor.
        std::unordered_map<const void*, size_t> index_of;
        for (nn::Parameter* p : module_->parameters(/*recurse=*/true)) {
            if (!p || !p->defined()) continue;
            const void* key = p->data().getIntrusivePtr().get();
            auto it = index_of.find(key);
            if (it != index_of.end()) { aliases_[it->second].push_back(p); continue; }
            if (p->data().dtype() != c10::ScalarType::Float)
                throw std::runtime_error("FSDP: only float32 parameters are supported");
            index_of[key] = params_.size();
            params_.push_back(p);
            aliases_.emplace_back();
        }
        local_shards_.resize(params_.size());
        param_sizes_.resize(params_.size());
        shard_params_.resize(params_.size());   // never resized again: stable Parameter*

        sync_initial_params_from_rank0();
        for (size_t i = 0; i < params_.size(); ++i) {
            param_sizes_[i] = params_[i]->data().sizes().vec();
            save_local_shard(i);
            shard_params_[i] = nn::Parameter(local_shards_[i]);
        }
        if (cfg_.strategy == FSDPConfig::ShardingStrategy::FULL_SHARD) {
            // Free non-shard storage on each rank (keep tensors as 0-element
            // placeholders so optim/Module bookkeeping is preserved).
            for (size_t i = 0; i < params_.size(); ++i) drop_full_param(i);
            params_resident_ = false;
        } else {
            params_resident_ = true;
        }
    }

    ~FullyShardedDataParallel() override { file_session::remove_dir_if_empty(dir_); }

    // ------------------------------------------------------------------
    // Forward / backward hooks
    // ------------------------------------------------------------------
    at::Tensor forward(const at::Tensor& input) override {
        if (!params_resident_) all_gather_params();
        return module_->forward(input);
    }
    at::Tensor forward(const at::Tensor& a, const at::Tensor& b) override {
        if (!params_resident_) all_gather_params();
        return module_->forward(a, b);
    }
    at::Tensor forward(const std::vector<at::Tensor>& xs) override {
        if (!params_resident_) all_gather_params();
        return module_->forward(xs);
    }

    // ------------------------------------------------------------------
    // Public collective API
    // ------------------------------------------------------------------
    // Rebuilds every full parameter from the current local shards.
    void all_gather_params() {
        for (size_t i = 0; i < params_.size(); ++i) {
            gather_full_param(i);
        }
        params_resident_ = true;
    }

    // FULL_SHARD: keep only the local shards. If the full parameters are
    // resident (and were not superseded by shard updates after
    // reduce_scatter_grads), their current values are captured first.
    // No-op when nothing is resident (a repeated call cannot destroy shards).
    void reshard_params() {
        if (cfg_.strategy != FSDPConfig::ShardingStrategy::FULL_SHARD) return;
        if (!params_resident_) return;
        for (size_t i = 0; i < params_.size(); ++i) {
            save_local_shard(i);     // capture latest values into local shard
            drop_full_param(i);      // free non-shard storage
        }
        params_resident_ = false;
    }

    // Reduce-scatter: each rank ends up with its shard of the SUMMED gradient.
    // For SHARD_GRAD_OP / FULL_SHARD the param's grad tensor is then resized to
    // shard_size and contains only the local slice of (sum of grads); the
    // same tensor is the .grad of shard_parameters()[i]. The local shards
    // become the source of truth: the next forward() re-gathers them
    // (FULL_SHARD frees the full parameters right away).
    // For NO_SHARD this is a plain all-reduce-sum.
    void reduce_scatter_grads() {
        ++gen_;
        const int W = cfg_.world_size;
        const int R = cfg_.rank;
        const bool no_shard = cfg_.strategy == FSDPConfig::ShardingStrategy::NO_SHARD;
        std::vector<at::Tensor> shard_grads(params_.size());
        for (size_t i = 0; i < params_.size(); ++i) {
            nn::Parameter* p = params_[i];
            int64_t N = 1;
            for (auto d : param_sizes_[i]) N *= d;
            // Every rank takes part for every parameter (otherwise ranks whose
            // parameter was unused would pair different parameters). A rank
            // without a gradient publishes an empty file = zero contribution;
            // if no rank has one, .grad stays undefined (PyTorch semantics).
            at::Tensor grad = p->grad();
            const bool has = grad.defined() && grad.numel() == N && N > 0;
            if (grad.defined() && grad.numel() != N && grad.numel() != 0)
                throw std::runtime_error("FSDP: gradient of parameter " + std::to_string(i) +
                                         " has " + std::to_string(grad.numel()) + " elements, expected " +
                                         std::to_string(N) + " (reduce_scatter_grads called twice without backward?)");
            if (has) grad = grad.is_contiguous() ? grad : grad.contiguous();

            // 1) publish my full grad (or nothing)
            fsdp_detail::write_blob(fsdp_detail::shard_path(dir_, (int)i, R, gen_),
                                    has ? grad.data_ptr<float>() : nullptr, has ? N : 0);

            // 2) wait for everyone, sum into a local accumulator
            std::vector<float> sum(N, 0.0f);
            std::vector<float> tmp(N);
            bool any = false;
            for (int r = 0; r < W; ++r) {
                std::string bp = fsdp_detail::shard_path(dir_, (int)i, r, gen_);
                fsdp_detail::wait_file(bp, cfg_.timeout_ms, cfg_.poll_us);
                if (!fsdp_detail::read_blob_or_empty(bp, tmp.data(), N)) continue;
                any = true;
                for (int64_t k = 0; k < N; ++k) sum[k] += tmp[k];
            }
            finish_generation((int)i);
            if (!any) continue;

            // 3) keep only my shard slice (or full sum for NO_SHARD)
            if (no_shard) {
                at::Tensor full = at::empty(param_sizes_[i]);
                std::memcpy(full.mutable_data_ptr<float>(), sum.data(), sizeof(float) * (size_t)N);
                p->set_grad(full);
            } else {
                int64_t b = fsdp_detail::shard_begin(N, R, W);
                int64_t e = fsdp_detail::shard_end(N, R, W);
                at::Tensor sharded = at::empty({e - b});
                if (e > b) std::memcpy(sharded.mutable_data_ptr<float>(), sum.data() + b, sizeof(float) * (size_t)(e - b));
                shard_grads[i] = sharded;
            }
        }
        if (no_shard) return;
        const bool full = cfg_.strategy == FSDPConfig::ShardingStrategy::FULL_SHARD;
        for (size_t i = 0; i < params_.size(); ++i) {
            if (!shard_grads[i].defined()) continue;
            if (full) drop_full_param(i);      // stale once the shards are updated
            params_[i]->set_grad(shard_grads[i]);
            shard_params_[i].set_grad(shard_grads[i]);
        }
        params_resident_ = false;
    }

    // Accessors
    std::shared_ptr<nn::Module> module() const { return module_; }
    bool params_resident() const { return params_resident_; }
    int rank() const { return cfg_.rank; }
    int world_size() const { return cfg_.world_size; }
    const FSDPConfig& config() const { return cfg_; }
    const std::string& session_dir() const { return dir_; }

    // The local-shard tensors (one per unique parameter), updated in place.
    std::vector<at::Tensor>& local_shards() { return local_shards_; }
    const std::vector<nn::Parameter*>& flat_params() const { return params_; }
    // Parameters wrapping the local shards (same storage as local_shards());
    // after reduce_scatter_grads() their .grad is this rank's gradient shard.
    // An optimizer built over them keeps shard-sized state (ZeRO).
    std::vector<nn::Parameter*> shard_parameters() {
        std::vector<nn::Parameter*> v;
        for (auto& p : shard_params_) v.push_back(&p);
        return v;
    }

private:
    void set_param_tensor(size_t i, const at::Tensor& t) {
        params_[i]->set_data(t);
        for (nn::Parameter* a : aliases_[i]) a->set_data(params_[i]->data());
    }

    // Copies my slice of the (resident) full param into local_shards_[i]
    // (in place once the shard tensor exists, so shard_parameters() stay valid).
    void save_local_shard(size_t i) {
        nn::Parameter* p = params_[i];
        at::Tensor t = p->data().is_contiguous() ? p->data() : p->data().contiguous();
        const int64_t N = t.numel();
        const int W = cfg_.world_size;
        int64_t b = fsdp_detail::shard_begin(N, cfg_.rank, W);
        int64_t e = fsdp_detail::shard_end(N, cfg_.rank, W);
        int64_t sz = e - b;
        if (!local_shards_[i].defined() || local_shards_[i].numel() != sz)
            local_shards_[i] = at::empty({sz});
        if (sz > 0) {
            std::memcpy(local_shards_[i].mutable_data_ptr<float>(),
                        t.data_ptr<float>() + b,
                        sizeof(float) * (size_t)sz);
        }
    }

    // Drop the in-RAM full param storage (replace with 0-element placeholder).
    void drop_full_param(size_t i) {
        set_param_tensor(i, at::empty({0}));
    }

    // Every rank calls this after it has read all files of generation gen_ for
    // parameter pidx. Rank 0 deletes the generation once all ranks are done.
    void finish_generation(int pidx) {
        const int W = cfg_.world_size, R = cfg_.rank;
        if (R != 0) {
            fsdp_detail::touch(fsdp_detail::done_path(dir_, pidx, R, gen_));
            return;
        }
        for (int r = 1; r < W; ++r)
            fsdp_detail::wait_file(fsdp_detail::done_path(dir_, pidx, r, gen_), cfg_.timeout_ms, cfg_.poll_us);
        for (int r = 0; r < W; ++r) {
            std::remove(fsdp_detail::shard_path(dir_, pidx, r, gen_).c_str());
            std::remove(fsdp_detail::done_path(dir_, pidx, r, gen_).c_str());
        }
    }

    // Rebuild the full param tensor by gathering shards from all ranks.
    void gather_full_param(size_t i) {
        ++gen_;
        const std::vector<int64_t>& shape = param_sizes_[i];
        int64_t N = 1;
        for (auto s : shape) N *= s;
        const int W = cfg_.world_size;
        const int R = cfg_.rank;

        // 1) publish my shard
        const at::Tensor& my = local_shards_[i];
        fsdp_detail::write_blob(fsdp_detail::shard_path(dir_, (int)i, R, gen_), my.data_ptr<float>(), my.numel());

        // 2) wait for all peers, concatenate
        at::Tensor full = at::empty(shape);
        float* dst = full.mutable_data_ptr<float>();
        for (int r = 0; r < W; ++r) {
            int64_t b = fsdp_detail::shard_begin(N, r, W);
            int64_t sz = fsdp_detail::shard_size(N, r, W);
            std::string bp = fsdp_detail::shard_path(dir_, (int)i, r, gen_);
            fsdp_detail::wait_file(bp, cfg_.timeout_ms, cfg_.poll_us);
            fsdp_detail::read_blob(bp, dst + b, sz);
        }
        finish_generation((int)i);
        set_param_tensor(i, full);
    }

    // Broadcast: rank 0 writes its params; others read.
    void sync_initial_params_from_rank0() {
        for (size_t i = 0; i < params_.size(); ++i) {
            ++gen_;
            nn::Parameter* p = params_[i];
            at::Tensor t = p->data().is_contiguous() ? p->data() : p->data().contiguous();
            std::string bp = fsdp_detail::shard_path(dir_, (int)i, 0, gen_);
            if (cfg_.rank == 0) {
                fsdp_detail::write_blob(bp, t.data_ptr<float>(), t.numel());
            } else {
                fsdp_detail::wait_file(bp, cfg_.timeout_ms, cfg_.poll_us);
                fsdp_detail::read_blob(bp, t.mutable_data_ptr<float>(), t.numel());
                set_param_tensor(i, t);
            }
            finish_generation((int)i);
        }
    }

    std::shared_ptr<nn::Module>    module_;
    FSDPConfig                     cfg_;
    std::string                    dir_;
    std::vector<nn::Parameter*>    params_;          // unique parameters
    std::vector<std::vector<nn::Parameter*>> aliases_;   // tied Parameter objects per unique param
    std::vector<at::Tensor>        local_shards_;
    std::vector<nn::Parameter>     shard_params_;
    std::vector<std::vector<int64_t>> param_sizes_;
    bool                           params_resident_ = true;
    int                            gen_ = 0;
};

// ----------------------------------------------------------------------------
// ZeROOptimizer — wraps an inner per-shard optimizer
// ----------------------------------------------------------------------------
// stage 1 : optimizer state sharded   (params + grads replicated)
// stage 2 : + grads sharded
// stage 3 : + params sharded          (FSDP / FULL_SHARD)
//
// The inner optimizer must be constructed by the caller over
// FullyShardedDataParallel::shard_parameters() (so it only allocates state for
// the local shard of every parameter); after reduce_scatter_grads() those
// parameters carry the gradient shard, and inner->step() updates the local
// shards in place. The next forward() gathers the updated shards.
// ZeROOptimizer::step() only forwards to the inner optimizer.
// ----------------------------------------------------------------------------
class ZeROOptimizer : public optim::Optimizer {
public:
    ZeROOptimizer(std::vector<nn::Parameter*> shard_params,
                  std::shared_ptr<optim::Optimizer> inner,
                  int zero_stage,
                  const FSDPConfig& cfg)
        : optim::Optimizer(shard_params, inner ? inner->get_lr() : 0.01),
          shard_params_(std::move(shard_params)),
          inner_(std::move(inner)),
          stage_(zero_stage),
          cfg_(cfg) {
        if (!inner_) throw std::runtime_error("ZeRO: inner optimizer is null");
        if (zero_stage < 1 || zero_stage > 3)
            throw std::runtime_error("ZeRO: stage must be 1, 2, or 3");
    }

    void step() override {
        // The inner optimizer has been built over the same shard_params_, so
        // its state is already shard-sized — that's the ZeRO-1 win.
        inner_->step();
    }

    void zero_grad(bool set_to_none = false) override {
        inner_->zero_grad(set_to_none);
    }

    int stage() const { return stage_; }
    std::shared_ptr<optim::Optimizer> inner() const { return inner_; }

private:
    std::vector<nn::Parameter*>        shard_params_;
    std::shared_ptr<optim::Optimizer>  inner_;
    int                                stage_;
    FSDPConfig                         cfg_;
};

// ----------------------------------------------------------------------------
// Self-test (forks 2 workers, compares against unsharded baseline)
// ----------------------------------------------------------------------------
// Returns 0 on success, non-zero on failure. Defined here as a header-only
// helper so it can be invoked from a tiny .cpp test driver. POSIX-only.
// ----------------------------------------------------------------------------
#if !defined(_WIN32)
namespace fsdp_detail {

// Tiny 4-layer MLP used for the self-test. The explicit *_autograd ops are
// required: member Tensor::matmul/relu/operator- do not record a graph, and a
// model without gradients would make the comparison meaningless.
struct TinyMLP : public nn::Module {
    nn::Parameter w1, w2, w3, w4;
    TinyMLP(int seed) : nn::Module("TinyMLP") {
        std::srand(seed);
        auto rnd = [](int n){
            at::Tensor t = at::empty({n});
            float* p = t.mutable_data_ptr<float>();
            for (int i = 0; i < n; ++i) p[i] = ((std::rand() % 1000) - 500) / 5000.0f;
            return t;
        };
        w1 = nn::Parameter(rnd(8 * 16).view({8, 16}));
        w2 = nn::Parameter(rnd(16 * 16).view({16, 16}));
        w3 = nn::Parameter(rnd(16 * 16).view({16, 16}));
        w4 = nn::Parameter(rnd(16 * 4).view({16, 4}));
        register_parameter("w1", w1);
        register_parameter("w2", w2);
        register_parameter("w3", w3);
        register_parameter("w4", w4);
    }
    at::Tensor forward(const at::Tensor& x) override {
        namespace ag = torch::autograd;
        // x: (B, 8). MLP with relu.
        at::Tensor h1 = ag::relu_autograd(ag::matmul_autograd(x, get_parameter("w1")->data()));
        at::Tensor h2 = ag::relu_autograd(ag::matmul_autograd(h1, get_parameter("w2")->data()));
        at::Tensor h3 = ag::relu_autograd(ag::matmul_autograd(h2, get_parameter("w3")->data()));
        return ag::matmul_autograd(h3, get_parameter("w4")->data());
    }
};

inline at::Tensor selftest_loss(const at::Tensor& out, const at::Tensor& y) {
    namespace ag = torch::autograd;
    at::Tensor diff = ag::sub_autograd(out, y);
    return ag::mean_autograd(ag::mul_autograd(diff, diff));
}

}  // namespace fsdp_detail

inline int fsdp_selftest_main(const std::string& sync_dir = "/dev/shm/pt_fsdp_test") {
    using namespace fsdp_detail;
    constexpr int W = 2, B = 8, STEPS = 3;
    constexpr float LR = 2.0f;
    const std::string work = sync_dir + "/selftest_" + std::to_string((int)getpid());
    mkdir_p(work);
    const std::string result = work + "/RESULT.bin";
    std::remove(result.c_str());

    // Deterministic input/target.
    at::Tensor x = at::empty({B, 8});
    at::Tensor y = at::empty({B, 4});
    {
        float* xp = x.mutable_data_ptr<float>();
        float* yp = y.mutable_data_ptr<float>();
        for (int i = 0; i < B * 8; ++i) xp[i] = (i % 7) / 10.0f;
        for (int i = 0; i < B * 4; ++i) yp[i] = (i % 5) / 10.0f;
    }

    // Baseline (unsharded) — single process, identical seed, global batch.
    auto baseline = std::make_shared<TinyMLP>(42);
    std::vector<float> init_flat;
    for (auto* p : baseline->parameters(true)) {
        const float* d = p->data().data_ptr<float>();
        init_flat.insert(init_flat.end(), d, d + p->numel());
    }
    for (int s = 0; s < STEPS; ++s) {
        for (auto* p : baseline->parameters(true)) p->zero_grad();
        torch::autograd::tensor_backward(selftest_loss(baseline->forward(x), y));
        for (auto* p : baseline->parameters(true)) {
            at::Tensor g = p->grad();
            if (!g.defined()) { std::fprintf(stderr, "fsdp_selftest: baseline has no gradient\n"); return 4; }
            float* pd = p->data().mutable_data_ptr<float>();
            const float* gd = g.data_ptr<float>();
            for (int64_t k = 0; k < p->numel(); ++k) pd[k] -= LR * gd[k];
        }
    }

    // Fork two workers running FSDP, each on its half of the batch.
    std::fflush(stdout); std::fflush(stderr);
    pid_t pids[W] = {0};
    for (int r = 0; r < W; ++r) {
        pid_t pid = fork();
        if (pid == 0) {
            alarm(120);
            int rc = 0;
            try {
                FSDPConfig cfg;
                cfg.rank = r;
                cfg.world_size = W;
                cfg.sync_dir = work;
                cfg.strategy = FSDPConfig::ShardingStrategy::FULL_SHARD;
                auto m = std::make_shared<TinyMLP>(42);
                FullyShardedDataParallel fsdp(m, cfg);
                at::Tensor xl = x.narrow(0, r * (B / W), B / W).contiguous();
                at::Tensor yl = y.narrow(0, r * (B / W), B / W).contiguous();
                for (int s = 0; s < STEPS; ++s) {
                    torch::autograd::tensor_backward(selftest_loss(fsdp.forward(xl), yl));
                    fsdp.reduce_scatter_grads();
                    // SGD on local shards; the SUM over ranks / W = global-batch mean gradient
                    for (size_t i = 0; i < fsdp.flat_params().size(); ++i) {
                        at::Tensor g = fsdp.flat_params()[i]->grad();
                        if (!g.defined()) throw std::runtime_error("no gradient shard");
                        at::Tensor& shard = fsdp.local_shards()[i];
                        float* sp = shard.mutable_data_ptr<float>();
                        const float* gp = g.data_ptr<float>();
                        for (int64_t k = 0; k < shard.numel(); ++k) sp[k] -= LR * gp[k] / (float)W;
                    }
                }
                // Gather updated params, rank 0 writes result for parent to verify.
                fsdp.all_gather_params();
                if (r == 0) {
                    std::FILE* f = std::fopen(result.c_str(), "wb");
                    if (!f) throw std::runtime_error("cannot write result");
                    for (auto* p : fsdp.flat_params())
                        std::fwrite(p->data().data_ptr<float>(), sizeof(float), (size_t)p->numel(), f);
                    std::fclose(f);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "fsdp_selftest: rank %d failed: %s\n", r, e.what());
                rc = 3;
            }
            std::fflush(stderr);
            std::_Exit(rc);
        } else if (pid > 0) {
            pids[r] = pid;
        } else {
            std::fprintf(stderr, "fsdp_selftest: fork failed\n");
            return 2;
        }
    }
    int bad_exit = 0;
    for (int r = 0; r < W; ++r) {
        int st = 0;
        waitpid(pids[r], &st, 0);
        if (!(WIFEXITED(st) && WEXITSTATUS(st) == 0)) ++bad_exit;
    }
    if (bad_exit) { std::fprintf(stderr, "fsdp_selftest: %d worker(s) failed\n", bad_exit); return 2; }

    // Compare baseline vs FSDP rank-0 result.
    std::vector<float> base_flat;
    for (auto* p : baseline->parameters(true)) {
        const float* d = p->data().data_ptr<float>();
        base_flat.insert(base_flat.end(), d, d + p->numel());
    }
    std::vector<float> fsdp_flat(base_flat.size());
    {
        std::FILE* f = std::fopen(result.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "fsdp_selftest: missing RESULT.bin\n");
            return 3;
        }
        size_t got = std::fread(fsdp_flat.data(), sizeof(float), fsdp_flat.size(), f);
        std::fclose(f);
        if (got != fsdp_flat.size()) { std::fprintf(stderr, "fsdp_selftest: short RESULT.bin\n"); return 3; }
    }
    std::remove(result.c_str());
    file_session::remove_dir_if_empty(work);
    float max_err = 0.0f, moved = 0.0f;
    for (size_t i = 0; i < base_flat.size(); ++i) {
        float e = std::fabs(base_flat[i] - fsdp_flat[i]);
        if (!(e <= max_err)) max_err = e;   // NaN propagates
        moved = std::max(moved, std::fabs(base_flat[i] - init_flat[i]));
    }
    std::fprintf(stderr, "fsdp_selftest: max|baseline - FSDP| = %.3e (baseline moved by %.3e)\n", max_err, moved);
    // moved >> tolerance: a wrong gradient scale (e.g. SUM instead of mean) or
    // a missing update changes the result by ~moved and cannot pass.
    return (max_err < 1e-6f && moved > 1e-4f) ? 0 : 1;
}
#endif  // !_WIN32

}}  // namespace torch::distributed
