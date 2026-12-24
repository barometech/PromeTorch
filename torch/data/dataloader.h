#pragma once

#include "torch/data/dataset.h"
#include "torch/data/sampler.h"
#include <vector>
#include <memory>
#include <functional>
#include <thread>
#include <queue>
#include <deque>
#include <map>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <future>
#include <utility>
#include <stdexcept>

namespace torch {
namespace data {

namespace detail {
// Seed of the generator used while loading batch #seq of an epoch
// (splitmix64 finaliser: well-mixed, cheap, identical on every platform).
inline uint64_t batch_generator_seed(uint64_t epoch_seed, uint64_t seq) {
    auto mix = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    };
    return mix(epoch_seed ^ mix(seq));
}
} // namespace detail

// ============================================================================
// Batch - A batch of examples
// ============================================================================
// Contains stacked data and target tensors for a batch of examples.

template<typename Data = Tensor, typename Target = Tensor>
struct Batch {
    Data data;
    Target target;
    size_t size;  // Number of examples in batch

    Batch() : size(0) {}

    Batch(Data data_, Target target_, size_t size_)
        : data(std::move(data_)), target(std::move(target_)), size(size_) {}
};

// ============================================================================
// Collate Functions - Stack examples into batches
// ============================================================================

// Default collate: stack tensors along new dimension 0
template<typename Data = Tensor, typename Target = Tensor>
struct DefaultCollate {
    Batch<Data, Target> operator()(
        const std::vector<Example<Data, Target>>& examples
    ) const {
        if (examples.empty()) {
            return Batch<Data, Target>();
        }

        // Stack data tensors
        std::vector<Tensor> data_tensors;
        std::vector<Tensor> target_tensors;
        data_tensors.reserve(examples.size());

        bool has_targets = examples[0].target.defined();
        if (has_targets) {
            target_tensors.reserve(examples.size());
        }

        for (const auto& ex : examples) {
            if (!ex.data.defined()) {
                throw std::invalid_argument(
                    "DefaultCollate: an example has an undefined data tensor");
            }
            // Deciding from examples[0] alone would silently drop the targets
            // of the other examples (or crash in stack() the other way round).
            if (ex.target.defined() != has_targets) {
                throw std::invalid_argument(
                    "DefaultCollate: a batch mixes examples with and without a target tensor");
            }
            data_tensors.push_back(ex.data);
            if (has_targets) {
                target_tensors.push_back(ex.target);
            }
        }

        // Stack into batch
        Tensor batch_data = at::native::stack(data_tensors, 0);
        Tensor batch_target;
        if (has_targets) {
            batch_target = at::native::stack(target_tensors, 0);
        }

        return Batch<Data, Target>(
            std::move(batch_data),
            std::move(batch_target),
            examples.size()
        );
    }
};

// ============================================================================
// DataLoaderOptions - Configuration for DataLoader
// ============================================================================

struct DataLoaderOptions {
    size_t batch_size = 1;       // must be > 0
    bool shuffle = false;
    // 0 = main thread only (synchronous). >0 = worker THREADS (not processes)
    // sharing the dataset: dataset.get()/collate must be thread safe. Random
    // draws made while loading batch k (at::rand*, torch::data transforms) use
    // a per-batch generator seeded from (default generator at begin(), k), so
    // they are reproducible under at::manual_seed whatever the scheduling.
    size_t num_workers = 0;
    size_t prefetch_factor = 2;  // Batches in flight per worker (only when num_workers>0; 0 is treated as 1)
    bool drop_last = false;      // Drop incomplete last batch
    // Accepted for PyTorch API compatibility only: no page-locked (pinned)
    // allocation and no asynchronous host-to-device copy is performed.
    bool pin_memory = false;
    // Shuffle seed. Unset: each epoch's permutation is drawn from the default
    // generator (at::manual_seed controls it, get_rng_state captures it).
    std::optional<uint64_t> seed = std::nullopt;

    DataLoaderOptions& batch_size_(size_t value) { batch_size = value; return *this; }
    DataLoaderOptions& shuffle_(bool value) { shuffle = value; return *this; }
    DataLoaderOptions& num_workers_(size_t value) { num_workers = value; return *this; }
    DataLoaderOptions& prefetch_factor_(size_t value) { prefetch_factor = value; return *this; }
    DataLoaderOptions& drop_last_(bool value) { drop_last = value; return *this; }
    DataLoaderOptions& pin_memory_(bool value) { pin_memory = value; return *this; }
    DataLoaderOptions& seed_(uint64_t value) { seed = value; return *this; }
};

// ============================================================================
// ThreadSafeQueue - bounded blocking queue used for the worker prefetch path
// ============================================================================
// Only header-only STL primitives are used so this compiles cleanly on the
// Elbrus LCC toolchain (no Boost / no platform-specific synchronization).
//
// close() is a one-shot signal: producers stop pushing, consumers drain the
// queue then receive nullopt from pop().

template<typename T>
class ThreadSafeQueue {
public:
    ThreadSafeQueue() : capacity_(1), closed_(false) {}
    explicit ThreadSafeQueue(size_t capacity)
        : capacity_(capacity == 0 ? 1 : capacity), closed_(false) {}

    // Returns false if the queue was closed before the push completed.
    bool push(T value) {
        std::unique_lock<std::mutex> lock(mu_);
        not_full_.wait(lock, [this] { return closed_ || queue_.size() < capacity_; });
        if (closed_) {
            return false;
        }
        queue_.push_back(std::move(value));
        not_empty_.notify_one();
        return true;
    }

    // Blocks until an element is available or the queue has been closed AND drained.
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mu_);
        not_empty_.wait(lock, [this] { return !queue_.empty() || closed_; });
        if (queue_.empty()) {
            return std::nullopt;  // closed and drained
        }
        T value = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
        return value;
    }

    // Wakes up all waiters. Subsequent push() calls fail; pop() drains and
    // then returns nullopt.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            closed_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    bool is_closed() const {
        std::lock_guard<std::mutex> lock(mu_);
        return closed_;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return queue_.size();
    }

private:
    mutable std::mutex mu_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::deque<T> queue_;
    size_t capacity_;
    bool closed_;
};

// ============================================================================
// DataLoader - Iterate over dataset in batches
// ============================================================================
// Combines a dataset with a sampler and provides an iterable over batches.
//
// Usage:
//   TensorDataset dataset(inputs, labels);
//   DataLoader loader(dataset, DataLoaderOptions().batch_size_(32).shuffle_(true));
//
//   for (auto& batch : loader) {
//       auto output = model.forward(batch.data);
//       auto loss = criterion(output, batch.target);
//       loss.backward();
//       optimizer.step();
//   }
//
// Contract (num_workers == 0 and num_workers > 0 alike):
//   * batches are produced in sampler order;
//   * an exception thrown by dataset.get()/collate for batch k is rethrown by
//     the iterator when batch k is due; incrementing the iterator again
//     continues with batch k+1;
//   * one epoch iterator per loader at a time: begin() ends the previous
//     epoch (its worker threads are stopped and joined before the sampler is
//     reset), and leaving the loop early (break / exception) stops and joins
//     the workers of that epoch;
//   * the DataLoader must outlive its iterators; destroying or moving the
//     DataLoader stops the running epoch first.

template<
    typename Dataset,
    typename Collate = DefaultCollate<typename Dataset::DataType, typename Dataset::TargetType>
>
class DataLoader {
public:
    using DataType = typename Dataset::DataType;
    using TargetType = typename Dataset::TargetType;
    using ExampleType = typename Dataset::ExampleType;
    using BatchType = Batch<DataType, TargetType>;

    DataLoader(
        Dataset dataset,
        DataLoaderOptions options = DataLoaderOptions(),
        Collate collate_fn = Collate()
    )
        : dataset_(std::move(dataset))
        , options_(options)
        , collate_fn_(std::move(collate_fn))
        , batch_sampler_(nullptr)
    {
        // Create appropriate sampler
        std::unique_ptr<Sampler> sampler;
        if (options_.shuffle) {
            sampler = std::make_unique<RandomSampler>(
                dataset_.size(), false, std::nullopt, options_.seed
            );
        } else {
            sampler = std::make_unique<SequentialSampler>(dataset_.size());
        }

        // Wrap in batch sampler
        batch_sampler_ = std::make_unique<BatchSampler>(
            std::move(sampler),
            options_.batch_size,
            options_.drop_last
        );
    }

    // Constructor with custom sampler
    DataLoader(
        Dataset dataset,
        std::unique_ptr<Sampler> sampler,
        DataLoaderOptions options = DataLoaderOptions(),
        Collate collate_fn = Collate()
    )
        : dataset_(std::move(dataset))
        , options_(options)
        , collate_fn_(std::move(collate_fn))
    {
        batch_sampler_ = std::make_unique<BatchSampler>(
            std::move(sampler),
            options_.batch_size,
            options_.drop_last
        );
    }

    // Worker threads of a running epoch hold a pointer to this loader, so the
    // epoch is stopped (threads joined) before the loader goes away or moves.
    ~DataLoader() { stop_epoch_(); }

    DataLoader(DataLoader&& other)
        : dataset_((other.stop_epoch_(), std::move(other.dataset_)))
        , options_(other.options_)
        , collate_fn_(std::move(other.collate_fn_))
        , batch_sampler_(std::move(other.batch_sampler_))
    {}

    DataLoader& operator=(DataLoader&& other) {
        if (this != &other) {
            stop_epoch_();
            other.stop_epoch_();
            dataset_ = std::move(other.dataset_);
            options_ = other.options_;
            collate_fn_ = std::move(other.collate_fn_);
            batch_sampler_ = std::move(other.batch_sampler_);
        }
        return *this;
    }

    DataLoader(const DataLoader&) = delete;
    DataLoader& operator=(const DataLoader&) = delete;

    // Number of batches
    size_t size() const {
        return batch_sampler_->size();
    }

    // Dataset size
    size_t dataset_size() const {
        return dataset_.size();
    }

    // Batch size
    size_t batch_size() const {
        return options_.batch_size;
    }

    // ========================================================================
    // PrefetchContext - per-epoch shared state used when num_workers > 0
    // ========================================================================
    // Ownership: only Iterator objects own the context (shared_ptr). The feeder
    // and worker threads get a raw pointer; the context outlives them because
    // ~PrefetchContext() stops and joins every thread. The last owner is thus
    // always a user thread, never a worker (a worker dropping the last
    // reference would have to join itself -> std::terminate).
    //
    // Threading model:
    //   * the feeder thread drains batch_sampler_ (NOT thread safe) on a single
    //     thread and tags every index list with its sequence number;
    //   * N worker threads fetch dataset_.get(idx) + collate_fn_ for a task and
    //     store the result (batch or exception) under its sequence number;
    //   * the consuming iterator takes results strictly in sequence order.
    // Bounded prefetch: at most num_workers * prefetch_factor batches are
    // dispatched and not yet consumed (credit window), so memory stays bounded
    // however the workers are scheduled.
    struct PrefetchContext {
        struct Task {
            size_t seq;
            std::vector<size_t> indices;
        };
        struct Result {
            std::optional<BatchType> batch;
            std::exception_ptr error;
        };

        explicit PrefetchContext(size_t window)
            : tasks(window), capacity(window) {}

        ~PrefetchContext() { shutdown(); }

        PrefetchContext(const PrefetchContext&) = delete;
        PrefetchContext& operator=(const PrefetchContext&) = delete;

        // Idempotent: stop feeding, wake every waiter, join all threads.
        // Threads finish the dataset_.get()/collate call they are in, then exit.
        void shutdown() {
            {
                std::lock_guard<std::mutex> lock(mu);
                stop = true;
            }
            cv_credit.notify_all();
            cv_result.notify_all();
            tasks.close();
            std::lock_guard<std::mutex> join_lock(join_mu);
            if (feeder.joinable()) feeder.join();
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }

        bool stopping() {
            std::lock_guard<std::mutex> lock(mu);
            return stop;
        }

        void feeder_loop(DataLoader* self) {
            try {
                while (true) {
                    size_t seq;
                    {
                        std::unique_lock<std::mutex> lock(mu);
                        cv_credit.wait(lock, [this] {
                            return stop || dispatched - consumed < capacity;
                        });
                        if (stop) break;
                        seq = dispatched;  // only this thread advances `dispatched`
                    }
                    auto indices = self->batch_sampler_->next_batch();
                    if (!indices.has_value()) break;
                    if (!tasks.push(Task{seq, std::move(indices.value())})) break;
                    {
                        // Counted only after a successful push, so feeder_done
                        // implies every counted task will produce a result. A
                        // fast worker may deliver #seq before this increment;
                        // `consumed <= dispatched` holds again right here.
                        std::lock_guard<std::mutex> lock(mu);
                        ++dispatched;
                    }
                }
            } catch (...) {
                // Sampler failure: reported when the consumer reaches batch #dispatched.
                std::lock_guard<std::mutex> lock(mu);
                feeder_error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mu);
                feeder_done = true;
            }
            cv_result.notify_all();
            tasks.close();  // workers drain the remaining tasks, then exit
        }

        void worker_loop(DataLoader* self) {
            try {
                while (true) {
                    auto task = tasks.pop();
                    if (!task.has_value()) break;  // closed and drained
                    if (stopping()) break;
                    Result r;
                    try {
                        // Random draws for this batch come from its own
                        // generator (see DataLoaderOptions::num_workers).
                        at::Generator batch_gen(detail::batch_generator_seed(epoch_seed, task->seq));
                        at::GeneratorGuard rng_guard(batch_gen);
                        std::vector<ExampleType> examples;
                        examples.reserve(task->indices.size());
                        for (size_t idx : task->indices) {
                            examples.push_back(self->dataset_.get(idx));
                        }
                        r.batch.emplace(self->collate_fn_(examples));
                    } catch (...) {
                        r.error = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        results.emplace(task->seq, std::move(r));
                    }
                    cv_result.notify_all();
                }
            } catch (...) {
                // Infrastructure failure (e.g. allocation of the result slot):
                // never leave the consumer waiting for a batch that cannot come.
                {
                    std::lock_guard<std::mutex> lock(mu);
                    if (!fatal_error) fatal_error = std::current_exception();
                }
                cv_result.notify_all();
            }
        }

        ThreadSafeQueue<Task> tasks;
        std::mutex mu;                        // guards every field below
        std::condition_variable cv_credit;    // feeder waits for window space
        std::condition_variable cv_result;    // consumer waits for batch #consumed
        std::map<size_t, Result> results;     // finished, not yet consumed
        size_t capacity;
        uint64_t epoch_seed = 0;              // drawn from the default generator in begin()
        size_t dispatched = 0;                // tasks handed to workers
        size_t consumed = 0;                  // next sequence number to deliver
        bool feeder_done = false;
        bool stop = false;
        std::exception_ptr feeder_error;
        std::exception_ptr fatal_error;
        bool fatal_reported = false;

        std::mutex join_mu;
        std::thread feeder;
        std::vector<std::thread> workers;
    };

    // Iterator class
    class Iterator {
    public:
        Iterator() : loader_(nullptr), at_end_(true) {}

        Iterator(DataLoader* loader) : loader_(loader), at_end_(false) {
            advance();
        }

        Iterator(DataLoader* loader, std::shared_ptr<PrefetchContext> ctx)
            : loader_(loader), ctx_(std::move(ctx)), at_end_(false) {
            advance();
        }

        const BatchType& operator*() const { return current_batch_; }
        const BatchType* operator->() const { return &current_batch_; }

        Iterator& operator++() {
            advance();
            return *this;
        }

        Iterator operator++(int) {
            Iterator tmp = *this;
            advance();
            return tmp;
        }

        bool operator==(const Iterator& other) const {
            return at_end_ == other.at_end_;
        }

        bool operator!=(const Iterator& other) const {
            return !(*this == other);
        }

    private:
        void advance() {
            if (!loader_) {
                at_end_ = true;
                return;
            }

            if (ctx_) {
                // Multi-worker prefetch path: take batch #consumed (sampler
                // order), rethrowing a worker/sampler exception at its position.
                PrefetchContext& c = *ctx_;
                std::unique_lock<std::mutex> lock(c.mu);
                c.cv_result.wait(lock, [&c] {
                    return c.stop || c.fatal_error || c.results.count(c.consumed) != 0 ||
                           (c.feeder_done && c.consumed == c.dispatched);
                });
                if (c.stop) {
                    at_end_ = true;  // epoch stopped by begin() / ~DataLoader
                    return;
                }
                auto it = c.results.find(c.consumed);
                if (it != c.results.end()) {
                    typename PrefetchContext::Result r = std::move(it->second);
                    c.results.erase(it);
                    ++c.consumed;
                    lock.unlock();
                    c.cv_credit.notify_one();
                    if (r.error) {
                        std::rethrow_exception(r.error);
                    }
                    current_batch_ = std::move(r.batch.value());
                    return;
                }
                if (c.fatal_error) {
                    if (c.fatal_reported) {
                        at_end_ = true;
                        return;
                    }
                    c.fatal_reported = true;
                    std::exception_ptr ep = c.fatal_error;
                    lock.unlock();
                    std::rethrow_exception(ep);
                }
                if (c.feeder_error) {
                    std::exception_ptr ep = c.feeder_error;
                    c.feeder_error = nullptr;  // report once; the epoch ends afterwards
                    lock.unlock();
                    std::rethrow_exception(ep);
                }
                at_end_ = true;  // epoch exhausted
                return;
            }

            // Synchronous path (num_workers == 0) - identical to legacy behavior.
            auto indices = loader_->batch_sampler_->next_batch();
            if (!indices.has_value()) {
                at_end_ = true;
                return;
            }

            std::vector<ExampleType> examples;
            examples.reserve(indices->size());

            for (size_t idx : *indices) {
                examples.push_back(loader_->dataset_.get(idx));
            }

            current_batch_ = loader_->collate_fn_(examples);
        }

        DataLoader* loader_;
        std::shared_ptr<PrefetchContext> ctx_;
        BatchType current_batch_;
        bool at_end_;
    };

    Iterator begin() {
        // The sampler is shared by all epochs: stop the workers of a previous
        // (possibly abandoned) epoch before resetting it.
        stop_epoch_();
        batch_sampler_->reset();

        if (options_.num_workers == 0) {
            return Iterator(this);
        }

        // ====================================================================
        // Multi-worker prefetch (see PrefetchContext for the threading model)
        // ====================================================================
        // The dataset is accessed concurrently by N workers. The user is
        // expected to provide a thread-safe `get(size_t)` (the built-in
        // TensorDataset is read-only after construction and therefore safe).
        const size_t num_workers = options_.num_workers;
        const size_t pf = options_.prefetch_factor == 0 ? 1 : options_.prefetch_factor;

        auto ctx = std::make_shared<PrefetchContext>(num_workers * pf);
        PrefetchContext* c = ctx.get();
        c->epoch_seed = at::Generator::getDefault().random_u64();
        DataLoader* self = this;
        // On a thread-creation failure `ctx` is destroyed here, which stops and
        // joins the threads started so far.
        c->feeder = std::thread([c, self] { c->feeder_loop(self); });
        c->workers.reserve(num_workers);
        for (size_t w = 0; w < num_workers; ++w) {
            c->workers.emplace_back([c, self] { c->worker_loop(self); });
        }

        active_epoch_ = ctx;
        return Iterator(this, std::move(ctx));
    }

    Iterator end() {
        return Iterator();
    }

    // Access dataset
    Dataset& dataset() { return dataset_; }
    const Dataset& dataset() const { return dataset_; }

private:
    void stop_epoch_() {
        if (auto c = active_epoch_.lock()) {
            c->shutdown();
        }
        active_epoch_.reset();
    }

    Dataset dataset_;
    DataLoaderOptions options_;
    Collate collate_fn_;
    std::unique_ptr<BatchSampler> batch_sampler_;
    std::weak_ptr<PrefetchContext> active_epoch_;
};

// ============================================================================
// Factory function
// ============================================================================

template<typename Dataset>
DataLoader<Dataset> make_data_loader(
    Dataset dataset,
    DataLoaderOptions options = DataLoaderOptions()
) {
    return DataLoader<Dataset>(std::move(dataset), options);
}

template<typename Dataset>
DataLoader<Dataset> make_data_loader(
    Dataset dataset,
    size_t batch_size,
    bool shuffle = false
) {
    return DataLoader<Dataset>(
        std::move(dataset),
        DataLoaderOptions().batch_size_(batch_size).shuffle_(shuffle)
    );
}

// ============================================================================
// Utility: count batches
// ============================================================================

template<typename Dataset>
size_t count_batches(const Dataset& dataset, size_t batch_size, bool drop_last = false) {
    if (batch_size == 0) {
        throw std::invalid_argument(
            "count_batches: batch_size should be a positive integer value, but got batch_size=0");
    }
    size_t n = dataset.size();
    if (drop_last) {
        return n / batch_size;
    }
    return (n + batch_size - 1) / batch_size;
}

} // namespace data
} // namespace torch
