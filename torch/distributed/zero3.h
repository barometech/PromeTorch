// ============================================================================
// zero3.h — DeepSpeed ZeRO-3 / FSDP with prefetch + hierarchical partitioning
// ============================================================================
// Wraps torch::distributed::FullyShardedDataParallel with:
//
//   1) Param prefetch. prefetch_next_layer() starts an asynchronous
//      all-gather of ALL parameter shards on a background thread (there are
//      no per-layer hooks: the granularity is the whole model); forward()
//      and reduce_scatter_grads() wait for it first, so the collectives of
//      the two threads never interleave.
//
//   2) Hierarchical partitioning (inner node-local group x inter cross-node
//      group) is NOT implemented: the two FSDP wrappers used to be built over
//      the same parameters with shared per-level sync directories, so ranks
//      of different nodes collided on the same file names and no two-level
//      algorithm existed. The constructor rejects inner_world_size > 1 &&
//      inter_world_size > 1 with an explicit error (audit 1fe1c4a).
//
// If prefetch_depth=0 we fall through to the base FSDP behaviour.
//
// Everything is built on top of fsdp.h's file-based collectives, so it
// runs unchanged on Elbrus (LCC) and on Windows/MSVC.
// ============================================================================
#pragma once

#include "torch/distributed/fsdp.h"

#include <atomic>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace torch { namespace distributed {

struct ZeROStage3Config {
    FSDPConfig fsdp;                    // base config (rank, world, sync_dir)
    int prefetch_depth    = 1;          // how many layers ahead to gather
    int inner_world_size  = 1;          // ranks per node (for hierarchy)
    int inter_world_size  = 1;          // number of nodes
    std::string inner_sync_dir;         // subdir for node-local collectives
    std::string inter_sync_dir;         // subdir for cross-node collectives
};

// ----------------------------------------------------------------------------
// ZeROStage3 — wraps FullyShardedDataParallel + prefetch.
// ----------------------------------------------------------------------------
// Usage:
//   ZeROStage3Config cfg; cfg.fsdp.rank=r; cfg.fsdp.world_size=W;
//   auto z = std::make_shared<ZeROStage3>(model, cfg);
//   z->prefetch_next_layer();          // optional: overlap the gather
//   Tensor out = z->forward(x);        // waits for the prefetch
//
// At most `prefetch_depth` asynchronous gathers are in flight.
class ZeROStage3 : public nn::Module {
public:
    ZeROStage3(std::shared_ptr<nn::Module> module, const ZeROStage3Config& cfg)
        : nn::Module("ZeROStage3"), cfg_(cfg) {
        if (cfg_.inter_world_size > 1 && cfg_.inner_world_size > 1) {
            throw std::runtime_error(
                "ZeROStage3: hierarchical partitioning (inner_world_size > 1 and "
                "inter_world_size > 1) is not implemented; use inter_world_size = 1 "
                "(flat FULL_SHARD over all ranks)");
        } else {
            FSDPConfig fc = cfg_.fsdp;
            fsdp_flat_ = std::make_shared<FullyShardedDataParallel>(
                std::move(module), fc);
            register_module("fsdp_flat", fsdp_flat_);
        }
    }

    ~ZeROStage3() override { cancel_prefetch(); }

    at::Tensor forward(const at::Tensor& x) override {
        ensure_resident_all();
        at::Tensor out;
        if (fsdp_flat_) out = fsdp_flat_->forward(x);
        else            out = fsdp_inner_->forward(x);
        return out;
    }

    void reduce_scatter_grads() {
        // An in-flight prefetch runs collectives on another thread; both must
        // not advance the FSDP generation counter concurrently.
        ensure_resident_all();
        if (fsdp_flat_) fsdp_flat_->reduce_scatter_grads();
        else {
            // Two-level reduce: cross-node first (expensive), then node-local.
            if (fsdp_inter_) fsdp_inter_->reduce_scatter_grads();
            if (fsdp_inner_) fsdp_inner_->reduce_scatter_grads();
        }
    }

    // Prefetch API: kick off the all-gather for the next shard while the
    // current one is still computing.
    void prefetch_next_layer() {
        if (cfg_.prefetch_depth <= 0) return;
        if (!fsdp_flat_) return;        // prefetch currently only for flat mode
        std::unique_lock<std::mutex> lock(pref_mu_);
        if (in_flight_.size() >= (size_t)cfg_.prefetch_depth) return;
        // A gather replaces the parameter tensors: while the full parameters
        // are resident (between forward/backward and reduce_scatter_grads) it
        // would discard their gradients.
        if (in_flight_.empty() && fsdp_flat_->params_resident())
            throw std::runtime_error("ZeROStage3::prefetch_next_layer: parameters are already resident; "
                                     "prefetch after reduce_scatter_grads() (and the shard update)");
        auto fsdp = fsdp_flat_;
        auto fut = std::async(std::launch::async, [fsdp] {
            fsdp->all_gather_params();
        });
        in_flight_.emplace_back(std::move(fut));
    }

    // Block on all in-flight prefetches so forward() starts with every
    // param resident.
    void ensure_resident_all() {
        std::unique_lock<std::mutex> lock(pref_mu_);
        for (auto& f : in_flight_) {
            if (f.valid()) f.get();
        }
        in_flight_.clear();
    }

    void cancel_prefetch() {
        // We cannot really cancel std::async, but we can drain it.
        ensure_resident_all();
    }

    int rank() const { return cfg_.fsdp.rank; }
    int world_size() const { return cfg_.fsdp.world_size; }
    int inner_world_size() const { return cfg_.inner_world_size; }
    int inter_world_size() const { return cfg_.inter_world_size; }
    std::shared_ptr<FullyShardedDataParallel> flat() const { return fsdp_flat_; }

private:
    ZeROStage3Config                           cfg_;
    std::shared_ptr<FullyShardedDataParallel>  fsdp_flat_;
    std::shared_ptr<FullyShardedDataParallel>  fsdp_inner_;
    std::shared_ptr<FullyShardedDataParallel>  fsdp_inter_;

    std::mutex                                 pref_mu_;
    std::vector<std::future<void>>             in_flight_;
};

}}  // namespace torch::distributed
