#pragma once
// ============================================================================
// distributed.h — Multi-device distributed training for PromeTorch
// ============================================================================
// Supports: AllReduce (sum/avg), Broadcast, Barrier, DDP, SyncBatchNorm
// Backends: shared_memory (intra-process), nccl (CUDA multi-GPU)
//
// Usage (DDP):
//   auto pg = dist::init_process_group("nccl", rank, world_size);
//   auto ddp_model = DistributedDataParallel(model, pg);
//   auto output = ddp_model->forward(input);
//   loss.backward();
//   ddp_model->finish_gradient_synchronization();
//   optimizer.step();
//
// Usage (legacy):
//   dist::init(world_size=4);
//   dist::all_reduce(grads, rank, ReduceOp::AVG);
//   dist::finalize();
// ============================================================================

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "torch/autograd/function.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/nn/module.h"
#include <chrono>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <functional>
#include <cstring>
#include <memory>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <cmath>

#ifdef PT_USE_CUDA
#include <cuda_runtime.h>
// NCCL is optional even with CUDA — user may not have it installed
#ifdef PT_USE_NCCL
#include <nccl.h>
#endif
#endif

namespace torch {
namespace distributed {

// ============================================================================
// Reduce operations
// ============================================================================

enum class ReduceOp {
    SUM,
    AVG,
    MAX,
    MIN
};

// ============================================================================
// Backend type
// ============================================================================

enum class BackendType {
    SHARED_MEMORY,   // Intra-process shared memory (CPU, always available)
    NCCL             // NVIDIA NCCL (requires CUDA + NCCL)
};

// ============================================================================
// ProcessGroup — abstract interface for collective operations
// ============================================================================

class ProcessGroup {
public:
    ProcessGroup(int rank, int world_size, BackendType backend)
        : rank_(rank), world_size_(world_size), backend_(backend) {}

    virtual ~ProcessGroup() = default;

    virtual void all_reduce(at::Tensor& tensor, ReduceOp op = ReduceOp::SUM) = 0;
    virtual void broadcast(at::Tensor& tensor, int src = 0) = 0;
    virtual void barrier() = 0;

    int rank() const { return rank_; }
    int world_size() const { return world_size_; }
    BackendType backend() const { return backend_; }

protected:
    int rank_;
    int world_size_;
    BackendType backend_;
};

using ProcessGroupPtr = std::shared_ptr<ProcessGroup>;

// ============================================================================
// Helpers shared by the in-process backends
// ============================================================================
namespace pg_detail {

// The in-process collectives operate on raw float32 storage: another dtype
// would be reinterpreted byte-wise, a strided view would be read/written
// outside its elements.
inline void check_tensor(const at::Tensor& t, const char* what) {
    if (!t.defined()) throw std::runtime_error(std::string(what) + ": undefined tensor");
    if (t.dtype() != c10::ScalarType::Float)
        throw std::runtime_error(std::string(what) + ": only float32 tensors are supported (got " +
                                 c10::toString(t.dtype()) + ")");
    if (!t.is_contiguous())
        throw std::runtime_error(std::string(what) + ": tensor must be contiguous");
}

// Reduces `bufs` (all of length n) into `out` (resized to n for this call).
inline void reduce_into(std::vector<float>& out, const std::vector<std::vector<float>>& bufs,
                        int64_t n, ReduceOp op) {
    const int W = (int)bufs.size();
    switch (op) {
        case ReduceOp::SUM:
        case ReduceOp::AVG:
            out.assign((size_t)n, 0.0f);
            for (int r = 0; r < W; ++r)
                for (int64_t i = 0; i < n; ++i) out[(size_t)i] += bufs[(size_t)r][(size_t)i];
            if (op == ReduceOp::AVG) {
                float inv = 1.0f / static_cast<float>(W);
                for (int64_t i = 0; i < n; ++i) out[(size_t)i] *= inv;
            }
            break;
        case ReduceOp::MAX:
            out = bufs[0];
            for (int r = 1; r < W; ++r)
                for (int64_t i = 0; i < n; ++i) out[(size_t)i] = std::max(out[(size_t)i], bufs[(size_t)r][(size_t)i]);
            break;
        case ReduceOp::MIN:
            out = bufs[0];
            for (int r = 1; r < W; ++r)
                for (int64_t i = 0; i < n; ++i) out[(size_t)i] = std::min(out[(size_t)i], bufs[(size_t)r][(size_t)i]);
            break;
    }
}

// Every rank calls this after the deposit barrier: all ranks see the same
// element counts and therefore all throw (nobody is left waiting).
inline void check_counts(const std::vector<int64_t>& counts, int64_t mine, int rank, const char* what) {
    for (size_t r = 0; r < counts.size(); ++r) {
        if (counts[r] != mine)
            throw std::runtime_error(std::string(what) + ": rank " + std::to_string(r) + " passed " +
                                     std::to_string(counts[r]) + " elements, rank " +
                                     std::to_string(rank) + " passed " + std::to_string(mine) +
                                     " (tensor sizes differ between ranks)");
    }
}
inline void check_counts(const std::vector<std::vector<float>>& bufs, int64_t mine, int rank, const char* what) {
    std::vector<int64_t> c;
    for (const auto& b : bufs) c.push_back((int64_t)b.size());
    check_counts(c, mine, rank, what);
}

// Bounded, failure-aware generation barrier for the ranks (threads) of ONE process.
inline void timed_barrier(std::mutex& m, std::condition_variable& cv, int& count, int& generation,
                          bool& broken, int world_size, int timeout_ms) {
    std::unique_lock<std::mutex> lock(m);
    if (broken) throw std::runtime_error("shared_memory process group is unusable after an earlier failure");
    int gen = generation;
    count++;
    if (count >= world_size) {
        count = 0;
        generation++;
        cv.notify_all();
        return;
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    if (!cv.wait_until(lock, deadline, [&] { return generation > gen || broken; })) {
        int arrived = count;
        broken = true;
        cv.notify_all();
        throw std::runtime_error("shared_memory barrier: only " + std::to_string(arrived) + " of " +
                                 std::to_string(world_size) + " ranks arrived within " +
                                 std::to_string(timeout_ms / 1000) + " s. The shared_memory/gloo "
                                 "backend only connects ranks that are threads of ONE process; separate "
                                 "processes need the TCP process group (torch/distributed/ddp.h).");
    }
    if (broken) throw std::runtime_error("shared_memory process group is unusable after an earlier failure");
}

}  // namespace pg_detail

// ============================================================================
// SharedMemoryBackend — intra-process, works on CPU (always available)
// ============================================================================
// All ranks must be threads of the same process (they share SharedState).

class SharedMemoryBackend : public ProcessGroup {
public:
    // Shared state across all ranks in the same process group
    struct SharedState {
        std::mutex mutex;
        std::vector<std::vector<float>> buffers;
        std::vector<float> result_buffer;
        std::vector<int64_t> counts;   // element count per rank (broadcast)

        std::mutex barrier_mutex;
        std::condition_variable barrier_cv;
        int barrier_count = 0;
        int barrier_generation = 0;
        int world_size = 1;
        int timeout_ms = 300000;   // every wait is bounded (same default as DDPConfig)
        bool broken = false;

        void barrier_wait() {
            pg_detail::timed_barrier(barrier_mutex, barrier_cv, barrier_count, barrier_generation,
                                     broken, world_size, timeout_ms);
        }
    };

    SharedMemoryBackend(int rank, int world_size, std::shared_ptr<SharedState> state)
        : ProcessGroup(rank, world_size, BackendType::SHARED_MEMORY)
        , state_(std::move(state))
    {}

    // Bound of every collective wait (shared by all ranks of the group).
#define PT_SHM_PG_HAS_TIMEOUT 1
    void set_timeout_ms(int ms) { state_->timeout_ms = ms > 0 ? ms : 1; }
    int timeout_ms() const { return state_->timeout_ms; }

    void all_reduce(at::Tensor& tensor, ReduceOp op = ReduceOp::SUM) override {
        pg_detail::check_tensor(tensor, "SharedMemoryBackend::all_reduce");
        const int64_t numel = tensor.numel();
        const size_t nbytes = numel * sizeof(float);

        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (state_->buffers.size() != static_cast<size_t>(world_size_)) {
                state_->buffers.resize(world_size_);
            }
            const float* src = tensor.data_ptr<float>();
            state_->buffers[rank_].assign(src, src + numel);
        }

        state_->barrier_wait();
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            pg_detail::check_counts(state_->buffers, numel, rank_, "SharedMemoryBackend::all_reduce");
        }

        // Rank 0 computes reduction (result buffer sized for THIS call)
        if (rank_ == 0) {
            std::lock_guard<std::mutex> lock(state_->mutex);
            pg_detail::reduce_into(state_->result_buffer, state_->buffers, numel, op);
        }

        state_->barrier_wait();

        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            std::memcpy(tensor.mutable_data_ptr<float>(), state_->result_buffer.data(), nbytes);
        }

        state_->barrier_wait();
    }

    void broadcast(at::Tensor& tensor, int src = 0) override {
        pg_detail::check_tensor(tensor, "SharedMemoryBackend::broadcast");
        if (src < 0 || src >= world_size_) throw std::runtime_error("SharedMemoryBackend::broadcast: bad src");
        const int64_t numel = tensor.numel();
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (state_->counts.size() != static_cast<size_t>(world_size_)) {
                state_->counts.resize(world_size_);
            }
            // every rank records its element count; the source also its data
            state_->counts[rank_] = numel;
            if (rank_ == src) {
                const float* p = tensor.data_ptr<float>();
                state_->result_buffer.assign(p, p + numel);
            }
        }

        state_->barrier_wait();

        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            pg_detail::check_counts(state_->counts, numel, rank_, "SharedMemoryBackend::broadcast");
            if (rank_ != src) {
                std::memcpy(tensor.mutable_data_ptr<float>(), state_->result_buffer.data(),
                           (size_t)numel * sizeof(float));
            }
        }

        state_->barrier_wait();
    }

    void barrier() override {
        state_->barrier_wait();
    }

private:
    std::shared_ptr<SharedState> state_;
};

// ============================================================================
// NCCLBackend — NVIDIA NCCL for real multi-GPU distributed training
// ============================================================================

#if defined(PT_USE_CUDA) && defined(PT_USE_NCCL)

// Helper macro for NCCL error checking
#define NCCL_CHECK(cmd) do {                                             \
    ncclResult_t result = cmd;                                           \
    if (result != ncclSuccess) {                                         \
        throw std::runtime_error(                                        \
            std::string("NCCL error in ") + __FILE__ + ":" +             \
            std::to_string(__LINE__) + " '" + #cmd + "': " +             \
            ncclGetErrorString(result));                                  \
    }                                                                    \
} while(0)

class NCCLBackend : public ProcessGroup {
public:
    // Shared state for NCCL communicator (created once, shared by all ranks)
    struct NCCLSharedState {
        ncclComm_t* comms = nullptr;   // Array of communicators, one per rank
        int world_size = 0;
        bool initialized = false;

        ~NCCLSharedState() {
            if (initialized && comms) {
                for (int i = 0; i < world_size; ++i) {
                    ncclCommDestroy(comms[i]);
                }
                delete[] comms;
                comms = nullptr;
            }
        }
    };

    NCCLBackend(int rank, int world_size, std::shared_ptr<NCCLSharedState> state,
                cudaStream_t stream = nullptr)
        : ProcessGroup(rank, world_size, BackendType::NCCL)
        , state_(std::move(state))
        , stream_(stream)
        , owns_stream_(false)
    {
        if (!stream_) {
            cudaStreamCreate(&stream_);
            owns_stream_ = true;
        }
    }

    ~NCCLBackend() override {
        if (owns_stream_ && stream_) {
            cudaStreamDestroy(stream_);
        }
    }

    void all_reduce(at::Tensor& tensor, ReduceOp op = ReduceOp::SUM) override {
        if (!state_->initialized) {
            throw std::runtime_error("NCCLBackend: communicator not initialized");
        }

        // Multi-dtype dispatch (BF16/FP16/FP32/FP64/INT32/INT64).
        ncclDataType_t nccl_dtype;
        switch (tensor.scalar_type()) {
            case c10::ScalarType::Half:    nccl_dtype = ncclHalf;     break;
            case c10::ScalarType::BFloat16: nccl_dtype = ncclBfloat16; break;
            case c10::ScalarType::Float:   nccl_dtype = ncclFloat;    break;
            case c10::ScalarType::Double:  nccl_dtype = ncclDouble;   break;
            case c10::ScalarType::Int:     nccl_dtype = ncclInt32;    break;
            case c10::ScalarType::Long:    nccl_dtype = ncclInt64;    break;
            case c10::ScalarType::Char:    nccl_dtype = ncclInt8;     break;
            case c10::ScalarType::Byte:    nccl_dtype = ncclUint8;    break;
            default:
                throw std::runtime_error("NCCLBackend::all_reduce: unsupported dtype "
                                          + std::to_string((int)tensor.scalar_type()));
        }
        ncclRedOp_t nccl_op = to_nccl_op(op);
        int64_t count = tensor.numel();
        void* data = tensor.mutable_data_ptr();  // generic, no template

        // In-place allreduce
        NCCL_CHECK(ncclAllReduce(data, data, count, nccl_dtype, nccl_op,
                                 state_->comms[rank_], stream_));

        // Synchronize stream to ensure completion
        cudaStreamSynchronize(stream_);

        // For AVG: NCCL only supports SUM natively, divide after
        if (op == ReduceOp::AVG) {
            float inv = 1.0f / static_cast<float>(world_size_);
            float* fdata = tensor.mutable_data_ptr<float>();
            // Launch a simple scale kernel or do it on CPU after D2H
            // For simplicity, use cudaMemcpy pattern: the tensor is on GPU
            // We scale in-place on the GPU via a trivial kernel
            scale_tensor_cuda(fdata, count, inv, stream_);
            cudaStreamSynchronize(stream_);
        }
    }

    void broadcast(at::Tensor& tensor, int src = 0) override {
        if (!state_->initialized) {
            throw std::runtime_error("NCCLBackend: communicator not initialized");
        }

        ncclDataType_t nccl_dtype = ncclFloat;
        int64_t count = tensor.numel();
        void* data = tensor.mutable_data_ptr<float>();

        NCCL_CHECK(ncclBroadcast(data, data, count, nccl_dtype, src,
                                 state_->comms[rank_], stream_));
        cudaStreamSynchronize(stream_);
    }

    void barrier() override {
        // NCCL barrier: allreduce a single element
        // This is the standard pattern used by PyTorch
        float dummy = 1.0f;
        float* d_dummy = nullptr;
        cudaSetDevice(rank_);
        cudaMalloc(&d_dummy, sizeof(float));
        cudaMemcpy(d_dummy, &dummy, sizeof(float), cudaMemcpyHostToDevice);

        NCCL_CHECK(ncclAllReduce(d_dummy, d_dummy, 1, ncclFloat, ncclSum,
                                 state_->comms[rank_], stream_));
        cudaStreamSynchronize(stream_);

        // Don't cudaFree — follow PyTorch pattern of not freeing CUDA memory
        // to avoid shutdown ordering issues. Leak is negligible (4 bytes).
    }

    cudaStream_t stream() const { return stream_; }

private:
    std::shared_ptr<NCCLSharedState> state_;
    cudaStream_t stream_;
    bool owns_stream_;

    static ncclRedOp_t to_nccl_op(ReduceOp op) {
        switch (op) {
            case ReduceOp::SUM:
            case ReduceOp::AVG:  // AVG = SUM + scale
                return ncclSum;
            case ReduceOp::MAX:
                return ncclMax;
            case ReduceOp::MIN:
                return ncclMin;
            default:
                return ncclSum;
        }
    }

    // Simple GPU scale: fdata[i] *= scale for all i
    // Implemented as a host-side loop with cudaMemcpy for correctness.
    // For production, this should be a CUDA kernel (see CUDAKernels.cu).
    static void scale_tensor_cuda(float* d_data, int64_t count, float scale,
                                  cudaStream_t stream) {
        // Allocate host buffer, copy down, scale, copy back
        // This is suboptimal but correct without a separate .cu file.
        // In practice, use the element-wise CUDA kernel from CUDAKernels.cu.
        std::vector<float> host(count);
        cudaMemcpyAsync(host.data(), d_data, count * sizeof(float),
                       cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (int64_t i = 0; i < count; ++i) {
            host[i] *= scale;
        }
        cudaMemcpyAsync(d_data, host.data(), count * sizeof(float),
                       cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }
};

#endif // PT_USE_CUDA && PT_USE_NCCL

// ============================================================================
// DistributedContext (legacy shared-memory backend — kept for compatibility)
// ============================================================================

class DistributedContext {
public:
    static DistributedContext& get() {
        static DistributedContext instance;
        return instance;
    }

    // Initialize distributed context
    void init(int world_size) {
        if (world_size < 1) throw std::runtime_error("DistributedContext::init: world_size must be >= 1");
        std::lock_guard<std::mutex> lock(mutex_);
        std::lock_guard<std::mutex> block(barrier_mutex_);
        world_size_ = world_size;
        initialized_ = true;
        barrier_count_ = 0;
        barrier_generation_ = 0;
        broken_ = false;
        buffers_.clear();
        counts_.clear();
    }

    void finalize() {
        std::lock_guard<std::mutex> lock(mutex_);
        initialized_ = false;
        world_size_ = 1;
        buffers_.clear();
        counts_.clear();
    }

    bool is_initialized() const { return initialized_; }
    int world_size() const { return world_size_; }

    // Bound of every wait (ranks are threads of this process).
    void set_timeout_ms(int ms) { timeout_ms_ = ms > 0 ? ms : 1; }

    // ================================================================
    // AllReduce: all ranks contribute a tensor, all get the reduced result
    // ================================================================

    // Synchronous AllReduce (called from each rank's thread)
    void all_reduce(at::Tensor& tensor, int rank, ReduceOp op = ReduceOp::SUM) {
        pg_detail::check_tensor(tensor, "dist::all_reduce");
        check_rank(rank);
        const int64_t numel = tensor.numel();
        const size_t nbytes = numel * sizeof(float);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (buffers_.size() != static_cast<size_t>(world_size_)) {
                buffers_.resize(world_size_);
            }
            // Copy this rank's data into shared buffer
            const float* src = tensor.data_ptr<float>();
            buffers_[rank].assign(src, src + numel);
        }

        // Barrier — wait for all ranks
        barrier();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pg_detail::check_counts(buffers_, numel, rank, "dist::all_reduce");
        }

        // Rank 0 computes the reduction (result buffer sized for THIS call)
        if (rank == 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            pg_detail::reduce_into(result_buffer_, buffers_, numel, op);
        }

        // Barrier — wait for reduction to complete
        barrier();

        // All ranks copy result back
        {
            std::lock_guard<std::mutex> lock(mutex_);
            std::memcpy(tensor.mutable_data_ptr<float>(), result_buffer_.data(), nbytes);
        }

        // Final barrier to ensure no one modifies result_buffer_ before copy
        barrier();
    }

    // ================================================================
    // Broadcast: rank src sends tensor to all other ranks
    // ================================================================

    void broadcast(at::Tensor& tensor, int rank, int src = 0) {
        pg_detail::check_tensor(tensor, "dist::broadcast");
        check_rank(rank);
        check_rank(src);
        const int64_t numel = tensor.numel();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (counts_.size() != static_cast<size_t>(world_size_)) counts_.resize(world_size_);
            counts_[rank] = numel;
            if (rank == src) {
                const float* p = tensor.data_ptr<float>();
                result_buffer_.assign(p, p + numel);
            }
        }

        barrier();

        {
            std::lock_guard<std::mutex> lock(mutex_);
            pg_detail::check_counts(counts_, numel, rank, "dist::broadcast");
            if (rank != src) {
                std::memcpy(tensor.mutable_data_ptr<float>(), result_buffer_.data(),
                           (size_t)numel * sizeof(float));
            }
        }

        barrier();
    }

    // ================================================================
    // Barrier: wait for all ranks (bounded by the timeout)
    // ================================================================

    void barrier() {
        pg_detail::timed_barrier(barrier_mutex_, barrier_cv_, barrier_count_, barrier_generation_,
                                 broken_, world_size_, timeout_ms_);
    }

    // ================================================================
    // Scatter data across ranks (for DataParallel)
    // ================================================================

    // Split a batch tensor along dim 0 for given rank
    at::Tensor scatter(const at::Tensor& tensor, int rank) {
        int64_t batch = tensor.size(0);
        int64_t chunk = batch / world_size_;
        int64_t start = rank * chunk;
        int64_t end = (rank == world_size_ - 1) ? batch : start + chunk;
        return tensor.slice(0, start, end);
    }

private:
    DistributedContext() = default;

    void check_rank(int rank) const {
        if (rank < 0 || rank >= world_size_)
            throw std::runtime_error("dist: rank " + std::to_string(rank) + " out of range [0, " +
                                     std::to_string(world_size_) + ")");
    }

    bool initialized_ = false;
    int world_size_ = 1;

    std::mutex mutex_;
    std::vector<std::vector<float>> buffers_;
    std::vector<float> result_buffer_;
    std::vector<int64_t> counts_;

    // Barrier state
    std::mutex barrier_mutex_;
    std::condition_variable barrier_cv_;
    int barrier_count_ = 0;
    int barrier_generation_ = 0;
    bool broken_ = false;
    int timeout_ms_ = 300000;
};

// ============================================================================
// DistributedDataParallel (DDP) — Module wrapper for gradient synchronization
// ============================================================================
// Wraps a Module + ProcessGroup. After backward(), call
// finish_gradient_synchronization() to AllReduce all parameter gradients
// and average by world_size.
//
// Usage:
//   auto pg = dist::init_process_group("shared_memory", rank, world_size);
//   auto ddp = std::make_shared<DistributedDataParallel>(model, pg);
//   auto output = ddp->forward(input);
//   // ... backward ...
//   ddp->finish_gradient_synchronization();
//   optimizer.step();
//
// no_sync() — gradient accumulation across micro-batches:
//   When training with gradient accumulation (N micro-batches per
//   optimizer step), running an AllReduce after every micro-batch wastes
//   N-1 AllReduces of bandwidth. Wrap the first N-1 micro-batches in a
//   DDPNoSyncGuard so finish_gradient_synchronization() / sync_gradients()
//   become no-ops; on the Nth micro-batch (without the guard) the single
//   sync averages the locally-accumulated gradient across all ranks.
//
//     for (int mb = 0; mb < N; ++mb) {
//         std::optional<DDPNoSyncGuard> g;
//         if (mb < N - 1) g.emplace(*ddp);
//         auto loss = loss_fn(ddp->forward(x[mb]), y[mb]);
//         loss.backward();
//     }
//     ddp->finish_gradient_synchronization();   // single AllReduce
//     optimizer.step();
//
//   Backwards-compat: code that never touches no_sync()/require_grad_sync()
//   sees the previous behaviour (every sync call performs AllReduce).

class DistributedDataParallel : public nn::Module {
public:
    DistributedDataParallel(
        std::shared_ptr<nn::Module> module,
        ProcessGroupPtr process_group,
        bool broadcast_parameters = true
    )
        : nn::Module("DistributedDataParallel")
        , module_(std::move(module))
        , process_group_(std::move(process_group))
    {
        if (!module_) {
            throw std::runtime_error("DistributedDataParallel: module cannot be null");
        }
        if (!process_group_) {
            throw std::runtime_error("DistributedDataParallel: process_group cannot be null");
        }

        // Register the wrapped module as a submodule
        register_module("module", module_);

        // Broadcast parameters from rank 0 to all ranks (ensure identical init)
        if (broadcast_parameters) {
            broadcast_params_from_rank0();
        }
    }

    // Forward: delegates to wrapped module
    at::Tensor forward(const at::Tensor& input) override {
        return module_->forward(input);
    }

    at::Tensor forward(const at::Tensor& input1, const at::Tensor& input2) override {
        return module_->forward(input1, input2);
    }

    at::Tensor forward(const std::vector<at::Tensor>& inputs) override {
        return module_->forward(inputs);
    }

    // ================================================================
    // Gradient synchronization — call AFTER backward(), BEFORE step()
    // ================================================================

    // AllReduce all parameter gradients, then divide by world_size.
    // No-op when require_grad_sync_ is false (used by DDPNoSyncGuard for
    // gradient accumulation across micro-batches).
    void finish_gradient_synchronization() {
        if (!require_grad_sync_) return;
        sync_all_grads(ReduceOp::SUM, /*divide=*/true);
    }

    // Convenience: sync gradients using ReduceOp::AVG directly.
    // No-op when require_grad_sync_ is false (DDPNoSyncGuard).
    void sync_gradients() {
        if (!require_grad_sync_) return;
        sync_all_grads(ReduceOp::AVG, /*divide=*/false);
    }

    // Access the wrapped module
    std::shared_ptr<nn::Module> module() const { return module_; }
    ProcessGroupPtr process_group() const { return process_group_; }

    // ---- no_sync support (gradient accumulation across micro-batches) ----
    bool require_grad_sync() const     { return require_grad_sync_; }
    void set_require_grad_sync(bool v) { require_grad_sync_ = v; }

private:
    std::shared_ptr<nn::Module> module_;
    ProcessGroupPtr process_group_;
    // When false, finish_gradient_synchronization() and sync_gradients()
    // are no-ops. Toggled by DDPNoSyncGuard. Default true preserves
    // legacy behaviour (every call performs AllReduce).
    bool require_grad_sync_ = true;

    // Every rank must issue the SAME sequence of collectives. Which parameters
    // hold a gradient differs between ranks when a parameter is unused on some
    // of them; iterating "params that have a grad" paired unrelated tensors
    // across ranks. Protocol: unique trainable parameters in registration order
    // (tied weights once) -> all-reduce a has-grad flag per parameter -> the
    // parameters that have a gradient on some rank are reduced on every rank,
    // a missing local gradient contributing zeros (PyTorch DDP
    // find_unused_parameters semantics); unused-everywhere parameters keep an
    // undefined .grad.
    void sync_all_grads(ReduceOp op, bool divide) {
        auto params = module_->parameters(/*recurse=*/true);
        std::vector<at::Tensor> uniq;
        std::vector<const void*> seen;
        for (auto* param : params) {
            if (!param) continue;
            at::Tensor& w = param->data();
            if (!w.defined() || !w.requires_grad()) continue;
            const void* key = w.getIntrusivePtr().get();
            if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
            seen.push_back(key);
            uniq.push_back(w);
        }
        if (uniq.empty()) return;
        at::Tensor flags = at::zeros({(int64_t)uniq.size()});
        float* fl = flags.mutable_data_ptr<float>();
        for (size_t i = 0; i < uniq.size(); ++i) {
            auto* meta = uniq[i].autograd_meta();
            fl[i] = (meta && meta->grad_ && at::Tensor(meta->grad_).numel() > 0) ? 1.0f : 0.0f;
        }
        process_group_->all_reduce(flags, ReduceOp::SUM);

        const float inv_ws = 1.0f / static_cast<float>(process_group_->world_size());
        for (size_t i = 0; i < uniq.size(); ++i) {
            if (fl[i] == 0.0f) continue;
            at::Tensor& w = uniq[i];
            auto* meta = w.autograd_meta();
            at::Tensor g;
            if (meta && meta->grad_) g = at::Tensor(meta->grad_);
            if (!g.defined() || g.numel() == 0) {
                g = at::zeros(w.sizes().vec());
                torch::autograd::ensure_autograd_meta_impl(w)->grad_ = g.getIntrusivePtr();
            }
            at::Tensor gc = g.is_contiguous() ? g : g.contiguous();
            process_group_->all_reduce(gc, op);
            if (divide) {
                float* gd = gc.mutable_data_ptr<float>();
                for (int64_t k = 0; k < gc.numel(); ++k) gd[k] *= inv_ws;
            }
            if (gc.getIntrusivePtr().get() != g.getIntrusivePtr().get()) g.copy_(gc);
        }
    }

    // Broadcast all parameters from rank 0 to ensure identical starting weights
    void broadcast_params_from_rank0() {
        auto params = module_->parameters(/*recurse=*/true);
        for (auto* param : params) {
            at::Tensor& t = param->data();
            if (!t.defined() || t.numel() == 0) continue;
            process_group_->broadcast(t, /*src=*/0);
        }
        // Also broadcast buffers (e.g., running_mean, running_var in BatchNorm)
        auto bufs = module_->buffers(/*recurse=*/true);
        for (auto* buf : bufs) {
            at::Tensor& t = buf->data();
            if (t.defined() && t.numel() > 0) {
                process_group_->broadcast(t, /*src=*/0);
            }
        }
    }
};

// ============================================================================
// DDPNoSyncGuard — RAII guard that disables gradient AllReduce on a DDP
// ============================================================================
// While alive, finish_gradient_synchronization() and sync_gradients() on
// the wrapped DDP become no-ops. Style mirrors torch::autograd::NoGradGuard.
//
//   {
//       torch::distributed::DDPNoSyncGuard g(*ddp);
//       // forward + backward here: grads accumulate locally, no AllReduce
//   } // destructor restores previous flag
//
// Nestable: each guard saves and restores the prior value. Non-copyable
// and non-movable (RAII binding to a specific DDP instance).
class DDPNoSyncGuard {
public:
    explicit DDPNoSyncGuard(DistributedDataParallel& ddp)
        : ddp_(ddp), prev_(ddp.require_grad_sync()) {
        ddp_.set_require_grad_sync(false);
    }
    ~DDPNoSyncGuard() {
        ddp_.set_require_grad_sync(prev_);
    }

    DDPNoSyncGuard(const DDPNoSyncGuard&)            = delete;
    DDPNoSyncGuard& operator=(const DDPNoSyncGuard&) = delete;
    DDPNoSyncGuard(DDPNoSyncGuard&&)                 = delete;
    DDPNoSyncGuard& operator=(DDPNoSyncGuard&&)      = delete;

private:
    DistributedDataParallel& ddp_;
    bool                     prev_;
};

// ============================================================================
// SyncBatchNorm — BatchNorm with cross-rank mean/variance synchronization
// ============================================================================
// During training, computes the global mean and variance over all ranks
// (two all-reduces), then normalizes with the global statistics.
// Ensures consistent normalization across all ranks (important for DDP).
// Differentiable (PyTorch SyncBatchNorm semantics): weight/bias gradients are
// the LOCAL sums (DDP then averages them), the input gradient uses the
// all-reduced sums of dy and dy*xhat, so every rank must run backward.

namespace syncbn_detail {

struct Saved {
    ProcessGroupPtr pg;
    bool batch_stats = true;      // statistics of this batch (training / no running stats)
    bool affine = true;
    int64_t N = 0, C = 0, S = 1;
    float count = 1.0f;           // global number of elements per channel
    std::vector<float> mean, inv_std, gamma, beta;
    at::Tensor xhat;
};

// Hand-off from SyncBatchNorm::forward to SyncBNFunction::forward (same thread).
inline std::shared_ptr<Saved>& pending() {
    static thread_local std::shared_ptr<Saved> p;
    return p;
}

inline void pg_sum(const ProcessGroupPtr& pg, std::vector<float>& v) {
    if (!pg || pg->world_size() <= 1 || v.empty()) return;
    at::Tensor t = at::empty({(int64_t)v.size()});
    std::memcpy(t.mutable_data_ptr<float>(), v.data(), v.size() * sizeof(float));
    pg->all_reduce(t, ReduceOp::SUM);
    std::memcpy(v.data(), t.data_ptr<float>(), v.size() * sizeof(float));
}

struct SyncBNFunction : torch::autograd::Function<SyncBNFunction> {
    // in = {x} or {x, weight, bias}
    static torch::autograd::variable_list forward(torch::autograd::FunctionCtx& ctx,
                                                  torch::autograd::variable_list&& in) {
        std::shared_ptr<Saved> s = pending();
        pending().reset();
        const int64_t N = s->N, C = s->C, S = s->S;
        at::Tensor x = in[0].is_contiguous() ? in[0] : in[0].contiguous();
        at::Tensor y = at::empty(x.sizes().vec());
        at::Tensor xhat = at::empty(x.sizes().vec());
        const float* xp = x.data_ptr<float>();
        float* yp = y.mutable_data_ptr<float>();
        float* hp = xhat.mutable_data_ptr<float>();
        for (int64_t n = 0; n < N; ++n)
            for (int64_t c = 0; c < C; ++c) {
                const float m = s->mean[(size_t)c], is = s->inv_std[(size_t)c];
                const float g = s->gamma[(size_t)c], b = s->beta[(size_t)c];
                for (int64_t k = 0; k < S; ++k) {
                    int64_t idx = (n * C + c) * S + k;
                    hp[idx] = (xp[idx] - m) * is;
                    yp[idx] = hp[idx] * g + b;
                }
            }
        s->xhat = xhat;
        ctx.save_data("s", s);
        return {y};
    }

    static torch::autograd::variable_list backward(torch::autograd::FunctionCtx& ctx,
                                                   torch::autograd::variable_list&& grads) {
        std::shared_ptr<Saved> s = ctx.get_data<std::shared_ptr<Saved>>("s");
        const int64_t N = s->N, C = s->C, S = s->S;
        at::Tensor dy = grads[0].is_contiguous() ? grads[0] : grads[0].contiguous();
        const float* d = dy.data_ptr<float>();
        const float* hp = s->xhat.data_ptr<float>();
        std::vector<double> sdy((size_t)C, 0.0), sdyx((size_t)C, 0.0);
        for (int64_t n = 0; n < N; ++n)
            for (int64_t c = 0; c < C; ++c)
                for (int64_t k = 0; k < S; ++k) {
                    int64_t idx = (n * C + c) * S + k;
                    sdy[(size_t)c] += d[idx];
                    sdyx[(size_t)c] += (double)d[idx] * hp[idx];
                }
        at::Tensor dgamma, dbeta;
        if (s->affine) {
            dgamma = at::empty({C});
            dbeta = at::empty({C});
            float* gw = dgamma.mutable_data_ptr<float>();
            float* gb = dbeta.mutable_data_ptr<float>();
            for (int64_t c = 0; c < C; ++c) { gw[c] = (float)sdyx[(size_t)c]; gb[c] = (float)sdy[(size_t)c]; }
        }
        std::vector<float> glob((size_t)(2 * C), 0.0f);
        if (s->batch_stats) {
            for (int64_t c = 0; c < C; ++c) { glob[(size_t)c] = (float)sdy[(size_t)c]; glob[(size_t)(C + c)] = (float)sdyx[(size_t)c]; }
            pg_sum(s->pg, glob);
        }
        at::Tensor dx = at::empty(dy.sizes().vec());
        float* dxp = dx.mutable_data_ptr<float>();
        for (int64_t n = 0; n < N; ++n)
            for (int64_t c = 0; c < C; ++c) {
                const float scale = s->gamma[(size_t)c] * s->inv_std[(size_t)c];
                const float m_dy = s->batch_stats ? glob[(size_t)c] / s->count : 0.0f;
                const float m_dyx = s->batch_stats ? glob[(size_t)(C + c)] / s->count : 0.0f;
                for (int64_t k = 0; k < S; ++k) {
                    int64_t idx = (n * C + c) * S + k;
                    dxp[idx] = scale * (d[idx] - m_dy - hp[idx] * m_dyx);
                }
            }
        if (s->affine) return {dx, dgamma, dbeta};
        return {dx};
    }
};

}  // namespace syncbn_detail

class SyncBatchNorm : public nn::Module {
public:
    explicit SyncBatchNorm(
        int64_t num_features,
        ProcessGroupPtr process_group,
        double eps = 1e-5,
        double momentum = 0.1,
        bool affine = true,
        bool track_running_stats = true
    )
        : nn::Module("SyncBatchNorm")
        , num_features_(num_features)
        , eps_(eps)
        , momentum_(momentum)
        , affine_(affine)
        , track_running_stats_(track_running_stats)
        , process_group_(std::move(process_group))
    {
        if (affine_) {
            register_parameter("weight", nn::Parameter(at::ones({num_features})));
            register_parameter("bias", nn::Parameter(at::zeros({num_features})));
        }
        if (track_running_stats_) {
            register_buffer("running_mean", nn::Buffer(at::zeros({num_features})));
            register_buffer("running_var", nn::Buffer(at::ones({num_features})));
            register_buffer("num_batches_tracked", nn::Buffer(at::zeros({})));
        }
    }

    at::Tensor forward(const at::Tensor& input_in) override {
        if (input_in.dim() < 2) throw std::runtime_error("SyncBatchNorm: input must be [N, C, *]");
        if (input_in.dtype() != c10::ScalarType::Float)
            throw std::runtime_error("SyncBatchNorm: only float32 input is supported");
        at::Tensor input = input_in.is_contiguous() ? input_in : input_in.contiguous();
        const int64_t batch_size = input.size(0);
        const int64_t channels = input.size(1);
        if (channels != num_features_)
            throw std::runtime_error("SyncBatchNorm: expected " + std::to_string(num_features_) +
                                     " channels, got " + std::to_string(channels));
        int64_t spatial = 1;
        for (int d = 2; d < input.dim(); ++d) spatial *= input.size(d);
        const float* in_data = input.data_ptr<float>();

        // Batch statistics in training, and also in eval without running
        // statistics (PyTorch semantics).
        const bool batch_stats = is_training() || !track_running_stats_;
        auto saved = std::make_shared<syncbn_detail::Saved>();
        saved->pg = process_group_;
        saved->batch_stats = batch_stats;
        saved->affine = affine_;
        saved->N = batch_size; saved->C = channels; saved->S = spatial;
        saved->mean.assign((size_t)channels, 0.0f);
        saved->inv_std.assign((size_t)channels, 0.0f);
        saved->gamma.assign((size_t)channels, 1.0f);
        saved->beta.assign((size_t)channels, 0.0f);

        std::vector<float> var((size_t)channels, 0.0f);
        if (batch_stats) {
            // Two-pass global statistics over all ranks: mean, then the sum of
            // squared deviations (no E[x^2]-E[x]^2 cancellation).
            std::vector<double> acc((size_t)channels, 0.0);
            for (int64_t n = 0; n < batch_size; ++n)
                for (int64_t c = 0; c < channels; ++c)
                    for (int64_t s = 0; s < spatial; ++s)
                        acc[(size_t)c] += in_data[(n * channels + c) * spatial + s];
            std::vector<float> red((size_t)channels + 1);
            for (int64_t c = 0; c < channels; ++c) red[(size_t)c] = (float)acc[(size_t)c];
            red[(size_t)channels] = (float)(batch_size * spatial);
            syncbn_detail::pg_sum(process_group_, red);
            const float total = red[(size_t)channels];
            if (!(total > 0.0f)) throw std::runtime_error("SyncBatchNorm: empty global batch");
            for (int64_t c = 0; c < channels; ++c) saved->mean[(size_t)c] = red[(size_t)c] / total;

            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t n = 0; n < batch_size; ++n)
                for (int64_t c = 0; c < channels; ++c)
                    for (int64_t s = 0; s < spatial; ++s) {
                        double dv = (double)in_data[(n * channels + c) * spatial + s] - saved->mean[(size_t)c];
                        acc[(size_t)c] += dv * dv;
                    }
            std::vector<float> m2((size_t)channels);
            for (int64_t c = 0; c < channels; ++c) m2[(size_t)c] = (float)acc[(size_t)c];
            syncbn_detail::pg_sum(process_group_, m2);
            for (int64_t c = 0; c < channels; ++c) var[(size_t)c] = m2[(size_t)c] / total;   // biased
            saved->count = total;

            // Update running stats (using global statistics)
            if (is_training() && track_running_stats_) {
                float* rm = get_buffer("running_mean")->data().mutable_data_ptr<float>();
                float* rv = get_buffer("running_var")->data().mutable_data_ptr<float>();
                float mom = static_cast<float>(momentum_);
                for (int64_t c = 0; c < channels; ++c) {
                    rm[c] = (1.0f - mom) * rm[c] + mom * saved->mean[(size_t)c];
                    // Store unbiased variance in running_var (PyTorch convention)
                    float var_unbiased = (total > 1.0f) ? var[(size_t)c] * total / (total - 1.0f) : var[(size_t)c];
                    rv[c] = (1.0f - mom) * rv[c] + mom * var_unbiased;
                }
                at::Tensor& nbt = get_buffer("num_batches_tracked")->data();
                if (nbt.defined() && nbt.numel() == 1 && nbt.dtype() == c10::ScalarType::Float)
                    nbt.mutable_data_ptr<float>()[0] += 1.0f;
            }
        } else {
            // Eval mode with running statistics (no sync needed)
            const float* rm = get_buffer("running_mean")->data().data_ptr<float>();
            const float* rv = get_buffer("running_var")->data().data_ptr<float>();
            for (int64_t c = 0; c < channels; ++c) { saved->mean[(size_t)c] = rm[c]; var[(size_t)c] = rv[c]; }
        }
        for (int64_t c = 0; c < channels; ++c)
            saved->inv_std[(size_t)c] = 1.0f / std::sqrt(var[(size_t)c] + static_cast<float>(eps_));

        // Normalize through a differentiable function: gradients flow to the
        // input and to weight/bias (the input gradient of batch statistics is
        // itself reduced across ranks in backward).
        torch::autograd::variable_list inputs{input};
        if (affine_) {
            at::Tensor w = get_parameter("weight")->data(), b = get_parameter("bias")->data();
            const float* gw = w.data_ptr<float>();
            const float* gb = b.data_ptr<float>();
            for (int64_t c = 0; c < channels; ++c) { saved->gamma[(size_t)c] = gw[c]; saved->beta[(size_t)c] = gb[c]; }
            inputs.push_back(w);
            inputs.push_back(b);
        }
        syncbn_detail::pending() = saved;
        return syncbn_detail::SyncBNFunction::apply(std::move(inputs))[0];
    }

    // Convert a regular BatchNorm module to SyncBatchNorm
    // (copies weight, bias, running_mean, running_var)
    static std::shared_ptr<SyncBatchNorm> convert_sync_batchnorm(
        std::shared_ptr<nn::Module> bn_module,
        int64_t num_features,
        ProcessGroupPtr process_group,
        double eps = 1e-5,
        double momentum = 0.1
    ) {
        auto sync_bn = std::make_shared<SyncBatchNorm>(
            num_features, std::move(process_group), eps, momentum);

        // Copy parameters if they exist
        auto* src_weight = bn_module->get_parameter("weight");
        auto* src_bias = bn_module->get_parameter("bias");
        auto* dst_weight = sync_bn->get_parameter("weight");
        auto* dst_bias = sync_bn->get_parameter("bias");

        if (src_weight && dst_weight) {
            dst_weight->data().copy_(src_weight->data());
        }
        if (src_bias && dst_bias) {
            dst_bias->data().copy_(src_bias->data());
        }

        // Copy running stats
        auto* src_rm = bn_module->get_buffer("running_mean");
        auto* src_rv = bn_module->get_buffer("running_var");
        auto* dst_rm = sync_bn->get_buffer("running_mean");
        auto* dst_rv = sync_bn->get_buffer("running_var");

        if (src_rm && dst_rm) {
            dst_rm->data().copy_(src_rm->data());
        }
        if (src_rv && dst_rv) {
            dst_rv->data().copy_(src_rv->data());
        }

        return sync_bn;
    }

    std::string extra_repr() const override {
        std::ostringstream ss;
        ss << num_features_ << ", eps=" << eps_ << ", momentum=" << momentum_;
        if (!affine_) ss << ", affine=False";
        if (!track_running_stats_) ss << ", track_running_stats=False";
        ss << ", process_group=" << (process_group_ ? "active" : "none");
        return ss.str();
    }

private:
    int64_t num_features_;
    double eps_;
    double momentum_;
    bool affine_;
    bool track_running_stats_;
    ProcessGroupPtr process_group_;
};

// ============================================================================
// Convenience free functions
// ============================================================================

namespace dist {

inline void init(int world_size) {
    DistributedContext::get().init(world_size);
}

inline void finalize() {
    DistributedContext::get().finalize();
}

inline bool is_initialized() {
    return DistributedContext::get().is_initialized();
}

inline int world_size() {
    return DistributedContext::get().world_size();
}

inline void all_reduce(at::Tensor& tensor, int rank, ReduceOp op = ReduceOp::SUM) {
    DistributedContext::get().all_reduce(tensor, rank, op);
}

inline void all_reduce(std::vector<at::Tensor>& tensors, int rank, ReduceOp op = ReduceOp::SUM) {
    for (auto& t : tensors)
        DistributedContext::get().all_reduce(t, rank, op);
}

inline void broadcast(at::Tensor& tensor, int rank, int src = 0) {
    DistributedContext::get().broadcast(tensor, rank, src);
}

inline void barrier() {
    // Can't use standalone barrier without rank — noop
}

inline at::Tensor scatter(const at::Tensor& tensor, int rank) {
    return DistributedContext::get().scatter(tensor, rank);
}

// ============================================================================
// init_process_group — create a ProcessGroup with the specified backend
// ============================================================================
// backend: "shared_memory" or "nccl"
// For shared_memory: all ranks in the same process share state via SharedState.
// For nccl: requires PT_USE_CUDA + PT_USE_NCCL, one GPU per rank.
//
// Returns a vector of ProcessGroupPtr (one per rank) for intra-process use.
// For true multi-process NCCL, use init_process_group_single_rank() instead.

inline std::vector<ProcessGroupPtr> init_process_group(
    const std::string& backend,
    int world_size
) {
    std::vector<ProcessGroupPtr> groups;

    if (backend == "shared_memory" || backend == "gloo") {
        auto state = std::make_shared<SharedMemoryBackend::SharedState>();
        state->world_size = world_size;

        for (int rank = 0; rank < world_size; ++rank) {
            groups.push_back(std::make_shared<SharedMemoryBackend>(
                rank, world_size, state));
        }
    }
#if defined(PT_USE_CUDA) && defined(PT_USE_NCCL)
    else if (backend == "nccl") {
        // Create NCCL communicators for all ranks
        auto state = std::make_shared<NCCLBackend::NCCLSharedState>();
        state->world_size = world_size;
        state->comms = new ncclComm_t[world_size];

        // For intra-process multi-GPU: use ncclCommInitAll
        // Each rank corresponds to a different GPU device
        int* dev_list = new int[world_size];
        for (int i = 0; i < world_size; ++i) {
            dev_list[i] = i;  // rank i -> GPU i
        }

        ncclResult_t result = ncclCommInitAll(state->comms, world_size, dev_list);
        delete[] dev_list;

        if (result != ncclSuccess) {
            throw std::runtime_error(
                std::string("Failed to initialize NCCL communicators: ") +
                ncclGetErrorString(result));
        }
        state->initialized = true;

        for (int rank = 0; rank < world_size; ++rank) {
            cudaSetDevice(rank);
            cudaStream_t stream;
            cudaStreamCreate(&stream);
            groups.push_back(std::make_shared<NCCLBackend>(
                rank, world_size, state, stream));
        }
    }
#endif
    else {
        throw std::runtime_error(
            "Unknown distributed backend: '" + backend + "'. "
            "Available: 'shared_memory'"
#if defined(PT_USE_CUDA) && defined(PT_USE_NCCL)
            ", 'nccl'"
#endif
        );
    }

    return groups;
}

// ============================================================================
// init_process_group (single rank) — for true multi-process training
// ============================================================================
// Each process calls this once with its own rank.
// For NCCL: requires ncclUniqueId to be broadcast from rank 0 (via e.g. MPI).
// For shared_memory: returns a ProcessGroupPtr backed by DistributedContext.

inline ProcessGroupPtr init_process_group_single_rank(
    const std::string& backend,
    int rank,
    int world_size
) {
    if (backend == "shared_memory" || backend == "gloo") {
        // Shared-memory single-rank: all ranks must be THREADS of this process
        // ("gloo" is an alias of the same in-process backend, not real Gloo).
        // Separate processes never meet: their collectives fail with a clear
        // error after SharedState::timeout_ms instead of hanging forever.
        if (world_size < 1 || rank < 0 || rank >= world_size)
            throw std::runtime_error("init_process_group_single_rank: bad rank/world_size");
        static auto state = std::make_shared<SharedMemoryBackend::SharedState>();
        static std::once_flag flag;
        std::call_once(flag, [&]() {
            state->world_size = world_size;
        });
        if (state->world_size != world_size)
            throw std::runtime_error("init_process_group_single_rank: world_size " + std::to_string(world_size) +
                                     " differs from the one this process group was created with (" +
                                     std::to_string(state->world_size) + ")");
        return std::make_shared<SharedMemoryBackend>(rank, world_size, state);
    }
#if defined(PT_USE_CUDA) && defined(PT_USE_NCCL)
    else if (backend == "nccl") {
        // For multi-process NCCL: each process creates one communicator
        // Rank 0 generates ncclUniqueId and broadcasts it
        // (In practice, use MPI_Bcast or TCP store to distribute the ID)
        static auto state = std::make_shared<NCCLBackend::NCCLSharedState>();
        static ncclUniqueId nccl_id;
        static std::mutex init_mutex;

        std::lock_guard<std::mutex> lock(init_mutex);

        if (!state->initialized) {
            state->world_size = world_size;
            state->comms = new ncclComm_t[world_size];

            if (rank == 0) {
                ncclGetUniqueId(&nccl_id);
                // In real multi-process setup, broadcast nccl_id to all ranks
                // via MPI, TCP, or filesystem. For intra-process, it's shared.
            }
            // Barrier would go here in multi-process setup
        }

        cudaSetDevice(rank);
        ncclResult_t result = ncclCommInitRank(
            &state->comms[rank], world_size, nccl_id, rank);

        if (result != ncclSuccess) {
            throw std::runtime_error(
                std::string("ncclCommInitRank failed for rank ") +
                std::to_string(rank) + ": " + ncclGetErrorString(result));
        }
        state->initialized = true;

        cudaStream_t stream;
        cudaStreamCreate(&stream);
        return std::make_shared<NCCLBackend>(rank, world_size, state, stream);
    }
#endif
    else {
        throw std::runtime_error(
            "Unknown distributed backend: '" + backend + "'. "
            "Available: 'shared_memory'"
#if defined(PT_USE_CUDA) && defined(PT_USE_NCCL)
            ", 'nccl'"
#endif
        );
    }
}

// ============================================================================
// DataParallel: run forward+backward on multiple virtual devices
// ============================================================================

// Simple data-parallel training step
// fn(rank, data_shard, label_shard) -> loss_scalar (fn runs forward + backward)
// Gradients are averaged across all ranks: after the call every parameter's
// .grad holds (previous .grad) + mean over ranks of the per-shard gradients.
//
// The "ranks" share ONE set of parameters in this process, so their backward
// passes accumulate into the same .grad. They are therefore run one after
// another and the accumulated contribution is divided by world_size. (Running
// them on threads and all-reducing the shared .grad raced with the backward
// passes still in flight and averaged partial sums: wrong, non-deterministic
// gradients — audit 1fe1c4a.)
template<typename ForwardFn>
float data_parallel_step(
    ForwardFn fn,
    const at::Tensor& data,
    const at::Tensor& labels,
    std::vector<at::Tensor>& params,
    int world_size
) {
    if (world_size < 1) throw std::runtime_error("data_parallel_step: world_size must be >= 1");
    auto& ctx = DistributedContext::get();
    if (!ctx.is_initialized()) ctx.init(world_size);
    if (ctx.world_size() != world_size)
        throw std::runtime_error("data_parallel_step: DistributedContext was initialized with world_size " +
                                 std::to_string(ctx.world_size()));

    // Gradients that existed before this step are kept as they are.
    std::vector<at::Tensor> before(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
        at::Tensor g = params[i].defined() ? params[i].grad() : at::Tensor();
        if (g.defined()) before[i] = g.clone();
    }

    float total_loss = 0.0f;
    for (int rank = 0; rank < world_size; ++rank) {
        at::Tensor data_shard = ctx.scatter(data, rank);
        at::Tensor label_shard = ctx.scatter(labels, rank);
        total_loss += fn(rank, data_shard, label_shard);
    }

    const float inv = 1.0f / static_cast<float>(world_size);
    for (size_t i = 0; i < params.size(); ++i) {
        at::Tensor g = params[i].defined() ? params[i].grad() : at::Tensor();
        if (!g.defined()) continue;
        if (!g.is_contiguous() || g.dtype() != c10::ScalarType::Float)
            throw std::runtime_error("data_parallel_step: gradients must be contiguous float32");
        float* gd = g.mutable_data_ptr<float>();
        const float* bd = before[i].defined() ? before[i].data_ptr<float>() : nullptr;
        for (int64_t k = 0; k < g.numel(); ++k) {
            const float b = bd ? bd[k] : 0.0f;
            gd[k] = b + (gd[k] - b) * inv;
        }
    }
    return total_loss / static_cast<float>(world_size);
}

} // namespace dist

} // namespace distributed
} // namespace torch
