// ============================================================================
// tensor_parallel.h — Megatron-style Tensor Parallelism for PromeTorch
// ============================================================================
// Header-only. CPU-only. No CUDA, no NCCL, no MPI.
// Cross-process collectives via /dev/shm tmpfs files (rename-atomic publish,
// generation counter, file-based barrier rendezvous) inside a per-run session
// directory <sync_dir>/s_<id> (torch/distributed/file_session.h), so files of
// an earlier job with the same sync_dir are never read.
//
//   ColumnParallelLinear : weight sharded along OUT (rows of W in PyTorch
//                          [out, in] storage). Optional all_gather of output.
//   RowParallelLinear    : weight sharded along IN (cols of W). Forward
//                          requires input to be already split along last dim
//                          (one shard per rank); partial output is all-reduced
//                          (sum) to produce the full result.
//
//   tp_all_gather(local, dim, tp)   — concat all ranks' shards along `dim`.
//   tp_all_reduce_sum(local, tp)    — element-wise sum across all ranks.
//   tp_barrier(tp)                  — file-based rendezvous.
//
// Autograd (Megatron conventions; the loss is computed identically on every
// rank from replicated tensors):
//   tp_all_reduce_sum : backward = identity
//   tp_all_gather     : backward = this rank's slice of the gradient
//   ColumnParallelLinear input (replicated): backward all-reduces dL/dx
//   RowParallelLinear, input_is_parallel=false: backward all-gathers dL/dx
// Backward therefore also runs collectives: every rank must run backward on
// the same graph (as in any tensor-parallel training).
//
// All collectives are blocking and run on the calling thread. They serialize
// tensors as raw float32 (currently the only TP-supported dtype). The
// generation counter and the session are shared by every TPConfig (and every
// copy of it) with the same (sync_dir, rank, world_size) in a process, so
// several layers built from one TPConfig stay in lock-step.
// ============================================================================
#pragma once

#include "torch/nn/module.h"
#include "torch/nn/parameter.h"
#include "torch/nn/init.h"
#include "torch/nn/modules/linear.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "torch/autograd/function.h"
#include "torch/distributed/file_session.h"
#include "aten/src/ATen/ATen.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <stdexcept>

#if defined(_WIN32)
  #include <direct.h>
  #include <io.h>
  #define PT_TP_UNLINK(p) _unlink(p)
#else
  #include <unistd.h>
  #include <sys/stat.h>
  #include <sys/types.h>
  #define PT_TP_UNLINK(p) ::unlink(p)
#endif

namespace torch {
namespace nn {
namespace parallel {

using at::Tensor;

namespace detail {
// State shared by every TPConfig with the same (sync_dir, rank, world_size).
struct TPState {
    int64_t gen = 0;                 // monotonic collective counter
    int64_t last_barrier_gen = 0;    // markers of this barrier are removed by rank 0 at the next one
    std::string session_dir;         // <sync_dir>/s_<id>, empty until the first collective
};
}  // namespace detail

// ============================================================================
// TPConfig — process-group description.
// ============================================================================

struct TPConfig {
    int rank = 0;
    int world_size = 1;
    std::string sync_dir = "/dev/shm/pt_tp";
    long timeout_us = 60L * 1000000L;     // 60s default (wall clock, per wait)
    mutable std::shared_ptr<detail::TPState> state_;   // shared by copies; see detail::state_for
};

// ----------------------------------------------------------------------------
// Filesystem helpers (private).
// ----------------------------------------------------------------------------

namespace detail {

inline std::shared_ptr<TPState> state_for(const TPConfig& tp) {
    if (tp.state_) return tp.state_;
    static std::mutex mu;
    static std::map<std::string, std::weak_ptr<TPState>> registry;
    std::lock_guard<std::mutex> lk(mu);
    const std::string key = tp.sync_dir + "|" + std::to_string(tp.rank) + "|" + std::to_string(tp.world_size);
    auto sp = registry[key].lock();
    if (!sp) { sp = std::make_shared<TPState>(); registry[key] = sp; }
    tp.state_ = sp;
    return sp;
}

inline int timeout_ms(const TPConfig& tp) {
    long ms = tp.timeout_us / 1000;
    return ms < 1 ? 1 : (ms > 2000000000L ? 2000000000 : (int)ms);
}

// Joins (once) the per-run session of this process group.
inline const std::string& session(const TPConfig& tp) {
    auto st = state_for(tp);
    if (st->session_dir.empty()) {
        if (tp.world_size < 1 || tp.rank < 0 || tp.rank >= tp.world_size)
            throw std::runtime_error("tp: bad rank/world_size");
        st->session_dir = torch::distributed::file_session::establish_file_session(
            tp.sync_dir, tp.rank, tp.world_size, timeout_ms(tp), 1000);
    }
    return st->session_dir;
}

inline std::string make_path(const TPConfig& tp, const char* tag,
                             int64_t gen, int rank) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/%s_g%lld_r%d.bin",
                  session(tp).c_str(), tag, (long long)gen, rank);
    return std::string(buf);
}

inline std::string make_ready(const TPConfig& tp, const char* tag,
                              int64_t gen, int rank) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s/%s_g%lld_r%d.ready",
                  session(tp).c_str(), tag, (long long)gen, rank);
    return std::string(buf);
}

// Atomic publish: write full payload to a tmp file, rename into place, then
// touch a sibling .ready marker. Readers wait for the marker before opening
// the data file, which guarantees they never see a partial write.
inline void atomic_write_blob(const std::string& final_path,
                              const std::string& ready_path,
                              const void* data, size_t bytes) {
    torch::distributed::file_session::atomic_write(final_path, data, bytes);
    FILE* mf = std::fopen(ready_path.c_str(), "w");
    if (!mf) throw std::runtime_error("tp: cannot create " + ready_path);
    std::fclose(mf);
}

inline void wait_for(const std::string& path, long timeout_us) {
    torch::distributed::file_session::Deadline dl(timeout_us / 1000 > 0 ? timeout_us / 1000 : 1);
    while (!torch::distributed::file_session::path_exists(path)) {
        if (dl.expired()) {
            throw std::runtime_error("tp: timeout waiting for " + path);
        }
        torch::distributed::file_session::sleep_us(1000);
    }
}

inline void read_blob(const std::string& path, void* dst, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("tp: fopen failed: " + path);
    size_t got = std::fread(dst, 1, bytes, f);
    char extra;
    bool trailing = std::fread(&extra, 1, 1, f) != 0;
    std::fclose(f);
    if (got != bytes || trailing)
        throw std::runtime_error("tp: size mismatch reading " + path +
                                 " (ranks passed tensors of different shapes)");
}

inline void cleanup_gen(const TPConfig& tp, const char* tag, int64_t gen) {
    for (int r = 0; r < tp.world_size; ++r) {
        PT_TP_UNLINK(make_path(tp, tag, gen, r).c_str());
        PT_TP_UNLINK(make_ready(tp, tag, gen, r).c_str());
    }
}

}  // namespace detail

// ----------------------------------------------------------------------------
// Barrier — every rank publishes a marker, waits for everyone else's marker.
// ----------------------------------------------------------------------------

inline void tp_barrier(const TPConfig& tp) {
    if (tp.world_size <= 1) return;
    auto st = detail::state_for(tp);
    int64_t gen = ++st->gen;
    std::string my_ready = detail::make_ready(tp, "bar", gen, tp.rank);
    FILE* f = std::fopen(my_ready.c_str(), "w");
    if (!f) throw std::runtime_error("tp: cannot create " + my_ready);
    std::fclose(f);
    for (int r = 0; r < tp.world_size; ++r) {
        detail::wait_for(detail::make_ready(tp, "bar", gen, r), tp.timeout_us);
    }
    if (tp.rank == 0) {
        // Every rank has arrived at this barrier, hence has left the previous
        // one: its markers can go. The current markers stay until the next
        // barrier (a straggler may still be polling for them).
        if (st->last_barrier_gen > 0) detail::cleanup_gen(tp, "bar", st->last_barrier_gen);
    }
    st->last_barrier_gen = gen;
}

// ----------------------------------------------------------------------------
// Raw (non-autograd) collectives.
// ----------------------------------------------------------------------------
namespace detail {

inline Tensor all_gather_raw(const Tensor& local, int gather_dim, const TPConfig& tp) {
    if (local.dtype() != c10::ScalarType::Float) {
        throw std::runtime_error("tp_all_gather: only float32 supported");
    }
    auto st = state_for(tp);
    int64_t gen = ++st->gen;

    Tensor local_c = local.contiguous();
    size_t local_bytes = local_c.numel() * sizeof(float);

    // 1. Publish my shard.
    atomic_write_blob(make_path(tp, "ag", gen, tp.rank), make_ready(tp, "ag", gen, tp.rank),
                      local_c.data_ptr<float>(), local_bytes);

    // 2. Collect every rank's shard (all shards must have identical shape;
    //    read_blob rejects a shard of a different size).
    std::vector<Tensor> shards;
    shards.reserve(tp.world_size);
    for (int r = 0; r < tp.world_size; ++r) {
        if (r == tp.rank) {
            shards.push_back(local_c);
            continue;
        }
        wait_for(make_ready(tp, "ag", gen, r), tp.timeout_us);
        Tensor t = at::empty(local_c.sizes());
        read_blob(make_path(tp, "ag", gen, r), t.mutable_data_ptr<float>(), local_bytes);
        shards.push_back(t);
    }

    // 3. Concatenate into the full tensor.
    Tensor full = at::native::cat(shards, gather_dim);

    // 4. Synchronize so no rank deletes files another is still reading, then
    //    rank 0 reaps the generation.
    tp_barrier(tp);
    if (tp.rank == 0) cleanup_gen(tp, "ag", gen);

    return full;
}

inline Tensor all_reduce_sum_raw(const Tensor& local, const TPConfig& tp) {
    if (local.dtype() != c10::ScalarType::Float) {
        throw std::runtime_error("tp_all_reduce_sum: only float32 supported");
    }
    auto st = state_for(tp);
    int64_t gen = ++st->gen;

    Tensor local_c = local.contiguous();
    int64_t n = local_c.numel();
    size_t bytes = n * sizeof(float);

    atomic_write_blob(make_path(tp, "ar", gen, tp.rank), make_ready(tp, "ar", gen, tp.rank),
                      local_c.data_ptr<float>(), bytes);

    Tensor result = at::empty(local_c.sizes());
    float* out = result.mutable_data_ptr<float>();
    std::memcpy(out, local_c.data_ptr<float>(), bytes);

    std::vector<float> tmp(n);
    for (int r = 0; r < tp.world_size; ++r) {
        if (r == tp.rank) continue;
        wait_for(make_ready(tp, "ar", gen, r), tp.timeout_us);
        read_blob(make_path(tp, "ar", gen, r), tmp.data(), bytes);
        for (int64_t i = 0; i < n; ++i) out[i] += tmp[i];
    }

    tp_barrier(tp);
    if (tp.rank == 0) cleanup_gen(tp, "ar", gen);
    return result;
}

// ---- autograd wrappers (torch::autograd::Function) ----
using torch::autograd::FunctionCtx;
using torch::autograd::variable_list;

// forward: all-reduce SUM; backward: identity (the loss is replicated).
struct AllReduceSumFn : torch::autograd::Function<AllReduceSumFn> {
    static variable_list forward(FunctionCtx& ctx, variable_list&& in) {
        return {all_reduce_sum_raw(in[0], ctx.get_data<TPConfig>("tp"))};
    }
    static variable_list backward(FunctionCtx&, variable_list&& g) { return {g[0]}; }
};

// forward: all-gather along dim; backward: this rank's slice of the gradient.
struct AllGatherFn : torch::autograd::Function<AllGatherFn> {
    static variable_list forward(FunctionCtx& ctx, variable_list&& in) {
        const TPConfig tp = ctx.get_data<TPConfig>("tp");
        int64_t dim = ctx.get_data<int64_t>("dim");
        return {all_gather_raw(in[0], (int)dim, tp)};
    }
    static variable_list backward(FunctionCtx& ctx, variable_list&& g) {
        const TPConfig tp = ctx.get_data<TPConfig>("tp");
        int64_t dim = ctx.get_data<int64_t>("dim");
        int64_t len = ctx.get_data<int64_t>("len");
        return {g[0].narrow(dim, (int64_t)tp.rank * len, len).contiguous()};
    }
};

// forward: identity (replicated input); backward: all-reduce SUM of dL/dx.
struct CopyToTPRegionFn : torch::autograd::Function<CopyToTPRegionFn> {
    static variable_list forward(FunctionCtx&, variable_list&& in) { return {in[0].clone()}; }
    static variable_list backward(FunctionCtx& ctx, variable_list&& g) {
        return {all_reduce_sum_raw(g[0], ctx.get_data<TPConfig>("tp"))};
    }
};

// forward: keep this rank's slice of the last dim; backward: all-gather dL/dx.
struct ScatterToTPRegionFn : torch::autograd::Function<ScatterToTPRegionFn> {
    static variable_list forward(FunctionCtx& ctx, variable_list&& in) {
        const TPConfig tp = ctx.get_data<TPConfig>("tp");
        int64_t len = ctx.get_data<int64_t>("len");
        int64_t last = in[0].dim() - 1;
        return {in[0].narrow(last, (int64_t)tp.rank * len, len).contiguous()};
    }
    static variable_list backward(FunctionCtx& ctx, variable_list&& g) {
        const TPConfig tp = ctx.get_data<TPConfig>("tp");
        return {all_gather_raw(g[0], (int)(g[0].dim() - 1), tp)};
    }
};

// Runs Fn with ctx data filled in before forward. A copy of the TPConfig is
// kept in the ctx (it shares the TPState), so no lifetime constraint.
template <typename Fn>
inline Tensor apply_tp_fn(const Tensor& x, const TPConfig& tp, int64_t dim, int64_t len) {
    // Function<>::apply creates the ctx internally; stash the parameters in a
    // thread-local that forward() moves into the ctx.
    struct Args { const TPConfig* tp; int64_t dim; int64_t len; };
    static thread_local Args args;
    args = Args{&tp, dim, len};
    struct Wrapped : torch::autograd::Function<Wrapped> {
        static variable_list forward(FunctionCtx& ctx, variable_list&& in) {
            ctx.save_data("tp", *args.tp);   // copy: shares the TPState, no dangling pointer
            ctx.save_data("dim", args.dim);
            ctx.save_data("len", args.len);
            return Fn::forward(ctx, std::move(in));
        }
        static variable_list backward(FunctionCtx& ctx, variable_list&& g) {
            return Fn::backward(ctx, std::move(g));
        }
    };
    return Wrapped::apply({x})[0];
}

inline bool needs_graph(const Tensor& t) {
    return torch::autograd::GradMode::is_enabled() && t.requires_grad();
}

}  // namespace detail

// ----------------------------------------------------------------------------
// All-gather along arbitrary dim. Each rank contributes a contiguous shard;
// shards must already share all dims except `gather_dim`.
// Differentiable (backward: slice), when the input requires grad.
// ----------------------------------------------------------------------------

inline Tensor tp_all_gather(const Tensor& local, int gather_dim,
                            const TPConfig& tp) {
    if (tp.world_size <= 1) return local;
    if (gather_dim < 0) gather_dim += (int)local.dim();
    if (detail::needs_graph(local))
        return detail::apply_tp_fn<detail::AllGatherFn>(local, tp, gather_dim, local.size(gather_dim));
    return detail::all_gather_raw(local, gather_dim, tp);
}

// ----------------------------------------------------------------------------
// All-reduce sum. Every rank ends up with the same elementwise sum.
// Differentiable (backward: identity), when the input requires grad.
// ----------------------------------------------------------------------------

inline Tensor tp_all_reduce_sum(const Tensor& local, const TPConfig& tp) {
    if (tp.world_size <= 1) return local;
    if (detail::needs_graph(local))
        return detail::apply_tp_fn<detail::AllReduceSumFn>(local, tp, 0, 0);
    return detail::all_reduce_sum_raw(local, tp);
}

// ============================================================================
// ColumnParallelLinear
// ============================================================================
// Weight stored in PyTorch convention W[out, in]; we shard the OUT dimension
// across ranks. Each rank owns rows [rank*shard, (rank+1)*shard) of W and the
// matching slice of bias. The forward computes the local slice y_local =
// x @ W_local^T + b_local; if `gather_output` is true we all_gather along the
// last dim to reproduce the full output.
//
// Init contract: every rank produces the *same* full weight (seeded RNG) and
// then keeps only its own slice. This makes weight-loading deterministic and
// matches how Megatron initializes column-parallel layers.
// ============================================================================

class ColumnParallelLinear : public Module {
public:
    ColumnParallelLinear(int64_t in_features, int64_t out_features,
                         TPConfig tp, bool gather_output = true,
                         bool bias = true, uint64_t init_seed = 1234567ULL)
        : Module("ColumnParallelLinear")
        , in_features_(in_features)
        , out_features_(out_features)
        , tp_(tp)
        , gather_output_(gather_output)
        , has_bias_(bias)
    {
        if (tp_.world_size < 1 || tp_.rank < 0 || tp_.rank >= tp_.world_size) {
            throw std::runtime_error("ColumnParallelLinear: bad rank/world_size");
        }
        if (out_features % tp_.world_size != 0) {
            throw std::runtime_error(
                "ColumnParallelLinear: out_features must be divisible by world_size");
        }
        shard_ = out_features / tp_.world_size;

        // Allocate sharded parameters [shard_, in_features].
        register_parameter("weight",
            Parameter(at::empty({shard_, in_features})));
        if (has_bias_) {
            register_parameter("bias", Parameter(at::empty({shard_})));
        }
        seed_ = init_seed;
        reset_parameters();
    }

    void reset_parameters() override {
        // Identical RNG state on every rank → identical full weight; we then
        // keep only our slice. This guarantees that ColumnParallel + gather
        // is mathematically identical to a plain Linear with the same seed.
        double bound = 1.0 / std::sqrt(static_cast<double>(in_features_));
        Tensor W = get_parameter("weight")->data();
        float* wd = W.mutable_data_ptr<float>();
        uint64_t s = seed_;
        // Skip rows belonging to lower ranks.
        for (int64_t i = 0; i < tp_.rank * shard_ * in_features_; ++i) {
            (void)next_uniform_(s, bound);
        }
        for (int64_t i = 0; i < shard_ * in_features_; ++i) {
            wd[i] = next_uniform_(s, bound);
        }
        if (has_bias_) {
            // Continue RNG stream past all weight elements, then skip lower
            // ranks' bias slice.
            for (int64_t i = (tp_.rank + 1) * shard_ * in_features_;
                 i < out_features_ * in_features_; ++i) {
                (void)next_uniform_(s, bound);
            }
            for (int64_t i = 0; i < tp_.rank * shard_; ++i) {
                (void)next_uniform_(s, bound);
            }
            Tensor b = get_parameter("bias")->data();
            float* bd = b.mutable_data_ptr<float>();
            for (int64_t i = 0; i < shard_; ++i) bd[i] = next_uniform_(s, bound);
        }
    }

    Tensor forward(const Tensor& input_in) override {
        // The input is replicated on every rank; each rank's dL/dx is only the
        // contribution of its output slice, so backward all-reduces it.
        Tensor input = (tp_.world_size > 1 && detail::needs_graph(input_in))
                           ? detail::apply_tp_fn<detail::CopyToTPRegionFn>(input_in, tp_, 0, 0)
                           : input_in;
        Tensor W = get_parameter("weight")->data();   // [shard, in]
        // y_local = input @ W^T   -> last dim becomes `shard`.
        Tensor Wt = torch::autograd::t_autograd(W);
        Tensor flat = input;
        std::vector<int64_t> out_shape;
        if (input.dim() != 2) {
            int64_t batch = 1;
            for (int64_t d = 0; d < input.dim() - 1; ++d) batch *= input.size(d);
            flat = torch::autograd::reshape_autograd(input, {batch, in_features_});
            out_shape.assign(input.sizes().begin(), input.sizes().end() - 1);
        }
        Tensor y = torch::autograd::mm_autograd(flat, Wt);  // [batch, shard]
        if (has_bias_) {
            y = torch::autograd::add_autograd(y, get_parameter("bias")->data());
        }
        if (input.dim() != 2) {
            std::vector<int64_t> shape = out_shape;
            shape.push_back(shard_);
            y = torch::autograd::reshape_autograd(y, shape);
        }
        if (!gather_output_ || tp_.world_size == 1) return y;

        // Gather along the last (feature) dim; backward keeps this rank's slice.
        return tp_all_gather(y, /*gather_dim=*/(int)(y.dim() - 1), tp_);
    }

    int64_t in_features() const { return in_features_; }
    int64_t out_features() const { return out_features_; }
    int64_t shard_size() const { return shard_; }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << "in_features=" << in_features_
           << ", out_features=" << out_features_
           << " (shard=" << shard_ << "/" << tp_.world_size << ")"
           << ", gather_output=" << (gather_output_ ? "True" : "False")
           << ", bias=" << (has_bias_ ? "True" : "False");
        return ss.str();
    }

private:
    static float next_uniform_(uint64_t& state, double bound) {
        // splitmix64 → uniform in [-bound, bound). Same on every rank.
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        double u = (double)(z >> 11) / (double)(1ULL << 53);  // [0,1)
        return (float)((2.0 * u - 1.0) * bound);
    }

    int64_t in_features_;
    int64_t out_features_;
    int64_t shard_ = 0;
    TPConfig tp_;
    bool gather_output_;
    bool has_bias_;
    uint64_t seed_ = 1234567ULL;
};

// ============================================================================
// RowParallelLinear
// ============================================================================
// Weight stored as W[out, in]; we shard the IN dimension. Each rank owns
// columns [rank*shard, (rank+1)*shard) of W. Forward expects either:
//   * input_is_parallel = true  : input already contains this rank's slice
//                                 along the last dim (shape [..., in/world])
//   * input_is_parallel = false : full input [..., in]; this rank slices it
// The local matmul produces a partial sum over the in dim; we all_reduce_sum
// to combine partials. Bias (full-width) is added once after the reduce.
// ============================================================================

class RowParallelLinear : public Module {
public:
    RowParallelLinear(int64_t in_features, int64_t out_features,
                      TPConfig tp, bool input_is_parallel = true,
                      bool bias = true, uint64_t init_seed = 7654321ULL)
        : Module("RowParallelLinear")
        , in_features_(in_features)
        , out_features_(out_features)
        , tp_(tp)
        , input_is_parallel_(input_is_parallel)
        , has_bias_(bias)
    {
        if (tp_.world_size < 1 || tp_.rank < 0 || tp_.rank >= tp_.world_size) {
            throw std::runtime_error("RowParallelLinear: bad rank/world_size");
        }
        if (in_features % tp_.world_size != 0) {
            throw std::runtime_error(
                "RowParallelLinear: in_features must be divisible by world_size");
        }
        shard_ = in_features / tp_.world_size;

        register_parameter("weight",
            Parameter(at::empty({out_features, shard_})));
        if (has_bias_) {
            register_parameter("bias", Parameter(at::empty({out_features})));
        }
        seed_ = init_seed;
        reset_parameters();
    }

    void reset_parameters() override {
        // Same trick as ColumnParallel: identical RNG → keep our column slice.
        double bound = 1.0 / std::sqrt(static_cast<double>(in_features_));
        Tensor W = get_parameter("weight")->data();   // [out, shard]
        float* wd = W.mutable_data_ptr<float>();
        uint64_t s = seed_;
        // The full virtual weight is W_full[out, in]; we walk it row by row.
        for (int64_t r = 0; r < out_features_; ++r) {
            for (int64_t c = 0; c < in_features_; ++c) {
                float v = next_uniform_(s, bound);
                if (c >= tp_.rank * shard_ && c < (tp_.rank + 1) * shard_) {
                    wd[r * shard_ + (c - tp_.rank * shard_)] = v;
                }
            }
        }
        if (has_bias_) {
            // Bias is replicated, not sharded — same value on every rank.
            Tensor b = get_parameter("bias")->data();
            float* bd = b.mutable_data_ptr<float>();
            for (int64_t i = 0; i < out_features_; ++i) bd[i] = next_uniform_(s, bound);
        }
    }

    Tensor forward(const Tensor& input) override {
        Tensor W = get_parameter("weight")->data();   // [out, shard]
        Tensor x = input;

        if (!input_is_parallel_) {
            if (x.size(x.dim() - 1) != in_features_)
                throw std::runtime_error("RowParallelLinear: full input expected (last dim = in_features)");
            // Slice the last dim down to our shard; backward all-gathers dL/dx.
            if (tp_.world_size > 1 && detail::needs_graph(x)) {
                x = detail::apply_tp_fn<detail::ScatterToTPRegionFn>(x, tp_, 0, shard_);
            } else {
                int64_t last = x.dim() - 1;
                x = x.narrow(last, tp_.rank * shard_, shard_).contiguous();
            }
        }

        // Flatten leading dims for mm.
        std::vector<int64_t> out_shape;
        Tensor flat = x;
        if (x.dim() != 2) {
            int64_t batch = 1;
            for (int64_t d = 0; d < x.dim() - 1; ++d) batch *= x.size(d);
            flat = torch::autograd::reshape_autograd(x, {batch, shard_});
            out_shape.assign(x.sizes().begin(), x.sizes().end() - 1);
        }

        Tensor Wt = torch::autograd::t_autograd(W);     // [shard, out]
        Tensor partial = torch::autograd::mm_autograd(flat, Wt);   // [batch, out]

        if (x.dim() != 2) {
            std::vector<int64_t> shape = out_shape;
            shape.push_back(out_features_);
            partial = torch::autograd::reshape_autograd(partial, shape);
        }

        // All-reduce SUM across the in-dim shards (backward: identity). Bias
        // is added *after* the reduce so it isn't summed `world_size` times.
        Tensor reduced = (tp_.world_size > 1) ? tp_all_reduce_sum(partial, tp_)
                                              : partial;
        if (has_bias_) {
            reduced = torch::autograd::add_autograd(
                reduced, get_parameter("bias")->data());
        }
        return reduced;
    }

    int64_t in_features() const { return in_features_; }
    int64_t out_features() const { return out_features_; }
    int64_t shard_size() const { return shard_; }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << "in_features=" << in_features_
           << " (shard=" << shard_ << "/" << tp_.world_size << ")"
           << ", out_features=" << out_features_
           << ", input_is_parallel=" << (input_is_parallel_ ? "True" : "False")
           << ", bias=" << (has_bias_ ? "True" : "False");
        return ss.str();
    }

private:
    static float next_uniform_(uint64_t& state, double bound) {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        double u = (double)(z >> 11) / (double)(1ULL << 53);
        return (float)((2.0 * u - 1.0) * bound);
    }

    int64_t in_features_;
    int64_t out_features_;
    int64_t shard_ = 0;
    TPConfig tp_;
    bool input_is_parallel_;
    bool has_bias_;
    uint64_t seed_ = 7654321ULL;
};

}  // namespace parallel
}  // namespace nn
}  // namespace torch
