// ============================================================================
// PromeTorch Data Loading Tests
// ============================================================================

#include "torch/data/data.h"
#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <future>
#include <map>
#include <thread>
#include <vector>
#include <set>
#if defined(__linux__)
#include <dirent.h>
#endif

using namespace torch;
using namespace torch::data;

// ============================================================================
// TensorDataset Tests
// ============================================================================

TEST(TensorDatasetTest, BasicConstruction) {
    at::Tensor inputs = at::randn({100, 10});
    at::Tensor labels = at::randint(0, 5, {100});

    TensorDataset dataset(inputs, labels);

    EXPECT_EQ(dataset.size(), 100);
    EXPECT_FALSE(dataset.empty());
}

TEST(TensorDatasetTest, GetExample) {
    at::Tensor inputs = at::arange(0, 30).view({10, 3});  // 10 samples, 3 features
    at::Tensor labels = at::arange(0, 10);  // Float tensor by default

    TensorDataset dataset(inputs, labels);

    auto example = dataset.get(5);

    // Check data shape
    EXPECT_EQ(example.data.numel(), 3);

    // Check data values: row 5 should be [15, 16, 17]
    float* data = example.data.mutable_data_ptr<float>();
    EXPECT_NEAR(data[0], 15.0f, 1e-5f);
    EXPECT_NEAR(data[1], 16.0f, 1e-5f);
    EXPECT_NEAR(data[2], 17.0f, 1e-5f);

    // Check label (arange returns float by default)
    float* label = example.target.mutable_data_ptr<float>();
    EXPECT_NEAR(label[0], 5.0f, 1e-5f);
}

TEST(TensorDatasetTest, WithoutTargets) {
    at::Tensor inputs = at::randn({50, 5});
    TensorDataset dataset(inputs);

    EXPECT_EQ(dataset.size(), 50);

    auto example = dataset.get(0);
    EXPECT_TRUE(example.data.defined());
    EXPECT_FALSE(example.target.defined());
}

// ============================================================================
// Sampler Tests
// ============================================================================

TEST(SequentialSamplerTest, ProducesCorrectSequence) {
    SequentialSampler sampler(5);

    std::vector<size_t> indices;
    for (size_t idx : sampler) {
        indices.push_back(idx);
    }

    EXPECT_EQ(indices.size(), 5);
    EXPECT_EQ(indices[0], 0);
    EXPECT_EQ(indices[1], 1);
    EXPECT_EQ(indices[2], 2);
    EXPECT_EQ(indices[3], 3);
    EXPECT_EQ(indices[4], 4);
}

TEST(SequentialSamplerTest, Reset) {
    SequentialSampler sampler(3);

    // First pass
    std::vector<size_t> pass1;
    for (size_t idx : sampler) {
        pass1.push_back(idx);
    }

    // Second pass after reset
    std::vector<size_t> pass2;
    for (size_t idx : sampler) {
        pass2.push_back(idx);
    }

    EXPECT_EQ(pass1, pass2);
}

TEST(RandomSamplerTest, ProducesAllIndices) {
    RandomSampler sampler(10, false, std::nullopt, 42);

    std::set<size_t> indices;
    for (size_t idx : sampler) {
        indices.insert(idx);
    }

    // Should produce all indices exactly once (no replacement)
    EXPECT_EQ(indices.size(), 10);
    for (size_t i = 0; i < 10; ++i) {
        EXPECT_TRUE(indices.count(i) > 0);
    }
}

TEST(RandomSamplerTest, WithReplacement) {
    RandomSampler sampler(5, true, 20, 42);  // 20 samples with replacement

    size_t count = 0;
    for (size_t idx : sampler) {
        EXPECT_LT(idx, 5);  // All indices should be valid
        ++count;
    }

    EXPECT_EQ(count, 20);
}

TEST(RandomSamplerTest, Reproducible) {
    RandomSampler sampler1(10, false, std::nullopt, 12345);
    RandomSampler sampler2(10, false, std::nullopt, 12345);

    std::vector<size_t> seq1, seq2;
    for (size_t idx : sampler1) seq1.push_back(idx);
    for (size_t idx : sampler2) seq2.push_back(idx);

    EXPECT_EQ(seq1, seq2);
}

TEST(SubsetRandomSamplerTest, SamplesFromSubset) {
    std::vector<size_t> subset = {2, 5, 7, 9};
    SubsetRandomSampler sampler(subset, 42);

    std::set<size_t> sampled;
    for (size_t idx : sampler) {
        sampled.insert(idx);
    }

    EXPECT_EQ(sampled.size(), 4);
    for (size_t idx : subset) {
        EXPECT_TRUE(sampled.count(idx) > 0);
    }
}

TEST(BatchSamplerTest, CreatesBatches) {
    auto base_sampler = std::make_unique<SequentialSampler>(10);
    BatchSampler batch_sampler(std::move(base_sampler), 3, false);

    std::vector<std::vector<size_t>> batches;
    for (const auto& batch : batch_sampler) {
        batches.push_back(batch);
    }

    // With 10 items, batch_size=3, drop_last=false: 4 batches (3,3,3,1)
    EXPECT_EQ(batches.size(), 4);
    EXPECT_EQ(batches[0].size(), 3);
    EXPECT_EQ(batches[1].size(), 3);
    EXPECT_EQ(batches[2].size(), 3);
    EXPECT_EQ(batches[3].size(), 1);
}

TEST(BatchSamplerTest, DropLast) {
    auto base_sampler = std::make_unique<SequentialSampler>(10);
    BatchSampler batch_sampler(std::move(base_sampler), 3, true);  // drop_last=true

    std::vector<std::vector<size_t>> batches;
    for (const auto& batch : batch_sampler) {
        batches.push_back(batch);
    }

    // With drop_last=true: only 3 full batches
    EXPECT_EQ(batches.size(), 3);
    for (const auto& batch : batches) {
        EXPECT_EQ(batch.size(), 3);
    }
}

// ============================================================================
// DataLoader Tests
// ============================================================================

TEST(DataLoaderTest, BasicIteration) {
    at::Tensor inputs = at::randn({100, 5});
    at::Tensor labels = at::randint(0, 10, {100});
    TensorDataset dataset(inputs, labels);

    auto loader = make_data_loader(dataset, 10, false);  // batch_size=10, no shuffle

    size_t batch_count = 0;
    size_t total_samples = 0;

    for (auto& batch : loader) {
        EXPECT_EQ(batch.data.size(0), 10);  // batch size
        EXPECT_EQ(batch.data.size(1), 5);   // features
        EXPECT_EQ(batch.target.size(0), 10);
        batch_count++;
        total_samples += batch.size;
    }

    EXPECT_EQ(batch_count, 10);  // 100 / 10 = 10 batches
    EXPECT_EQ(total_samples, 100);
}

TEST(DataLoaderTest, WithShuffle) {
    at::Tensor inputs = at::arange(0, 20).view({20, 1});
    at::Tensor labels = at::arange(0, 20);
    TensorDataset dataset(inputs, labels);

    auto loader = make_data_loader(
        dataset,
        DataLoaderOptions().batch_size_(5).shuffle_(true).seed_(42)
    );

    std::vector<int64_t> all_labels;
    for (auto& batch : loader) {
        const int64_t* ptr = batch.target.data_ptr<int64_t>();
        for (size_t i = 0; i < batch.size; ++i) {
            all_labels.push_back(ptr[i]);
        }
    }

    // Should have all 20 labels
    EXPECT_EQ(all_labels.size(), 20);

    // Should be shuffled (not in order 0,1,2,...)
    bool is_ordered = true;
    for (size_t i = 0; i < all_labels.size(); ++i) {
        if (all_labels[i] != static_cast<int64_t>(i)) {
            is_ordered = false;
            break;
        }
    }
    EXPECT_FALSE(is_ordered);  // Should be shuffled
}

TEST(DataLoaderTest, DropLast) {
    at::Tensor inputs = at::randn({25, 3});
    at::Tensor labels = at::randint(0, 5, {25});
    TensorDataset dataset(inputs, labels);

    auto loader = make_data_loader(
        dataset,
        DataLoaderOptions().batch_size_(10).drop_last_(true)
    );

    size_t batch_count = 0;
    for (auto& batch : loader) {
        EXPECT_EQ(batch.size, 10);  // All batches should be full
        batch_count++;
    }

    // 25 / 10 = 2 full batches (last 5 dropped)
    EXPECT_EQ(batch_count, 2);
}

TEST(DataLoaderTest, Size) {
    at::Tensor inputs = at::randn({100, 5});
    at::Tensor labels = at::randint(0, 10, {100});
    TensorDataset dataset(inputs, labels);

    auto loader1 = make_data_loader(dataset, DataLoaderOptions().batch_size_(10));
    EXPECT_EQ(loader1.size(), 10);  // 100 / 10 = 10

    auto loader2 = make_data_loader(dataset, DataLoaderOptions().batch_size_(30));
    EXPECT_EQ(loader2.size(), 4);  // ceil(100 / 30) = 4

    auto loader3 = make_data_loader(dataset, DataLoaderOptions().batch_size_(30).drop_last_(true));
    EXPECT_EQ(loader3.size(), 3);  // 100 / 30 = 3
}

TEST(DataLoaderTest, MultipleEpochs) {
    at::Tensor inputs = at::randn({20, 3});
    at::Tensor labels = at::randint(0, 5, {20});
    TensorDataset dataset(inputs, labels);

    auto loader = make_data_loader(dataset, 5, false);

    for (int epoch = 0; epoch < 3; ++epoch) {
        size_t batch_count = 0;
        for (auto& batch : loader) {
            (void)batch;
            batch_count++;
        }
        EXPECT_EQ(batch_count, 4);
    }
}

// ============================================================================
// Dataset Utilities Tests
// ============================================================================

TEST(ConcatDatasetTest, ConcatenateTwoDatasets) {
    at::Tensor inputs1 = at::full({10, 2}, 1.0f);
    at::Tensor labels1 = at::full({10}, 0);
    auto ds1 = std::make_shared<TensorDataset>(inputs1, labels1);

    at::Tensor inputs2 = at::full({5, 2}, 2.0f);
    at::Tensor labels2 = at::full({5}, 1);
    auto ds2 = std::make_shared<TensorDataset>(inputs2, labels2);

    ConcatDataset<Tensor, Tensor> concat_ds({ds1, ds2});

    EXPECT_EQ(concat_ds.size(), 15);

    // First dataset items
    auto ex0 = concat_ds.get(0);
    EXPECT_NEAR(ex0.data.data_ptr<float>()[0], 1.0f, 1e-5f);

    // Second dataset items
    auto ex10 = concat_ds.get(10);
    EXPECT_NEAR(ex10.data.data_ptr<float>()[0], 2.0f, 1e-5f);
}

TEST(SubsetDatasetTest, CreatesSubset) {
    at::Tensor inputs = at::arange(0, 10).view({10, 1});
    at::Tensor labels = at::arange(0, 10);
    auto full_ds = std::make_shared<TensorDataset>(inputs, labels);

    std::vector<size_t> indices = {2, 5, 7};
    SubsetDataset<Tensor, Tensor> subset(full_ds, indices);

    EXPECT_EQ(subset.size(), 3);

    auto ex0 = subset.get(0);
    EXPECT_NEAR(ex0.data.data_ptr<float>()[0], 2.0f, 1e-5f);

    auto ex1 = subset.get(1);
    EXPECT_NEAR(ex1.data.data_ptr<float>()[0], 5.0f, 1e-5f);

    auto ex2 = subset.get(2);
    EXPECT_NEAR(ex2.data.data_ptr<float>()[0], 7.0f, 1e-5f);
}

// ============================================================================
// Transform Tests
// ============================================================================

TEST(TransformTest, Normalize) {
    Example<Tensor, Tensor> example(
        at::full({3}, 10.0f),
        at::full({1}, 0)
    );

    Normalize normalize(5.0, 2.0);  // (x - 5) / 2
    auto transformed = normalize(example);

    // (10 - 5) / 2 = 2.5
    float* data = transformed.data.mutable_data_ptr<float>();
    EXPECT_NEAR(data[0], 2.5f, 1e-5f);
    EXPECT_NEAR(data[1], 2.5f, 1e-5f);
    EXPECT_NEAR(data[2], 2.5f, 1e-5f);
}

TEST(TransformTest, Compose) {
    Example<Tensor, Tensor> example(
        at::full({2, 3}, 10.0f),
        at::full({1}, 0)
    );

    auto transform = compose(
        Flatten(),
        Normalize(5.0, 2.0)
    );

    auto transformed = transform(example);

    // Should be flattened to 6 elements
    EXPECT_EQ(transformed.data.numel(), 6);

    // And normalized: (10 - 5) / 2 = 2.5
    float* data = transformed.data.mutable_data_ptr<float>();
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(data[i], 2.5f, 1e-5f);
    }
}

// ============================================================================
// Integration Tests
// ============================================================================

TEST(IntegrationTest, TrainingLoopSimulation) {
    // Create synthetic dataset
    at::Tensor X = at::randn({64, 10});
    at::Tensor y = at::randint(0, 2, {64});
    TensorDataset dataset(X, y);

    // Create dataloader
    auto loader = make_data_loader(
        dataset,
        DataLoaderOptions().batch_size_(16).shuffle_(true)
    );

    // Simulate training loop
    int num_epochs = 2;
    for (int epoch = 0; epoch < num_epochs; ++epoch) {
        size_t batch_idx = 0;
        for (auto& batch : loader) {
            // Verify batch shapes
            EXPECT_EQ(batch.data.dim(), 2);
            EXPECT_EQ(batch.data.size(1), 10);
            EXPECT_LE(batch.size, 16);

            batch_idx++;
        }
        EXPECT_EQ(batch_idx, 4);  // 64 / 16 = 4 batches
    }
}

// ============================================================================
// Multi-worker Prefetch Tests (num_workers > 0)
// ============================================================================
// Compare a synchronous DataLoader against a 4-worker prefetching DataLoader
// over the same synthetic dataset. Both must yield the same total number of
// batches and the same total number of items, regardless of arrival order.

TEST(DataLoaderMultiWorker, SameTotalsAsSingleThreaded) {
    const int64_t N = 256;
    at::Tensor X = at::arange(0, N).view({N, 1});  // each sample is its own index
    TensorDataset dataset(X);

    // Synchronous reference run.
    auto loader_sync = make_data_loader(
        dataset,
        DataLoaderOptions().batch_size_(8).shuffle_(false).drop_last_(false)
    );

    size_t batches_sync = 0;
    size_t items_sync = 0;
    std::set<int64_t> seen_sync;
    for (auto& batch : loader_sync) {
        ++batches_sync;
        items_sync += batch.size;
        float* p = batch.data.data_ptr<float>();
        for (size_t i = 0; i < batch.size; ++i) {
            seen_sync.insert(static_cast<int64_t>(p[i]));
        }
    }

    // Multi-worker run with the same dataset/options + workers.
    auto loader_mt = make_data_loader(
        dataset,
        DataLoaderOptions().batch_size_(8).shuffle_(false).drop_last_(false)
            .num_workers_(4).prefetch_factor_(2)
    );

    size_t batches_mt = 0;
    size_t items_mt = 0;
    std::set<int64_t> seen_mt;
    for (auto& batch : loader_mt) {
        ++batches_mt;
        items_mt += batch.size;
        float* p = batch.data.data_ptr<float>();
        for (size_t i = 0; i < batch.size; ++i) {
            seen_mt.insert(static_cast<int64_t>(p[i]));
        }
    }

    EXPECT_EQ(batches_mt, batches_sync);
    EXPECT_EQ(items_mt, items_sync);
    EXPECT_EQ(items_mt, static_cast<size_t>(N));
    EXPECT_EQ(seen_mt, seen_sync);  // every index covered exactly once
}

// ----------------------------------------------------------------------------
// Worker lifecycle / ordering / error regression tests (audit A08, E15).
// Every multi-threaded test runs under a deadline: a deadlock terminates the
// test binary with a diagnostic instead of hanging the whole test run.
// ----------------------------------------------------------------------------
namespace {

template <class F>
void run_with_deadline(const char* name, int seconds, F body) {
    auto done = std::make_shared<std::promise<void>>();
    std::future<void> fut = done->get_future();
    std::thread t([body, done]() mutable {
        try {
            body();
            done->set_value();
        } catch (...) {
            done->set_exception(std::current_exception());
        }
    });
    if (fut.wait_for(std::chrono::seconds(seconds)) != std::future_status::ready) {
        std::fprintf(stderr, "DEADLINE EXCEEDED: '%s' did not finish in %d s (deadlock)\n",
                     name, seconds);
        std::fflush(stderr);
        std::_Exit(3);  // a deadlocked thread cannot be joined; fail the binary
    }
    t.join();
    fut.get();
}

int live_threads() {
#if defined(__linux__)
    int n = 0;
    if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d)) {
            if (e->d_name[0] != '.') ++n;
        }
        closedir(d);
    }
    return n;
#else
    return -1;
#endif
}

// get(i) -> data = [i]. Optional per-sample delay (varies with i so that later
// batches often finish before earlier ones) and one index that throws.
struct SampleIdDataset : Dataset<Tensor, Tensor> {
    size_t n;
    int delay_us;
    long throw_on;
    std::shared_ptr<std::atomic<long>> fetched = std::make_shared<std::atomic<long>>(0);

    explicit SampleIdDataset(size_t n_, int delay = 0, long thr = -1)
        : n(n_), delay_us(delay), throw_on(thr) {}

    ExampleType get(size_t i) override {
        fetched->fetch_add(1);
        if (static_cast<long>(i) == throw_on) {
            throw std::runtime_error("corrupt sample " + std::to_string(i));
        }
        if (delay_us > 0) {
            std::this_thread::sleep_for(
                std::chrono::microseconds(static_cast<int>((n - i) % 7) * delay_us));
        }
        return ExampleType(at::full({1}, static_cast<double>(i)), Tensor());
    }
    size_t size() const override { return n; }
};

std::vector<long> sample_ids(const Batch<Tensor, Tensor>& b) {
    std::vector<long> v;
    const float* p = b.data.data_ptr<float>();
    for (size_t i = 0; i < b.size; ++i) v.push_back(static_cast<long>(p[i]));
    return v;
}

template <class Loader>
std::vector<long> epoch_ids(Loader& loader) {
    std::vector<long> v;
    for (auto& b : loader) {
        for (long id : sample_ids(b)) v.push_back(id);
    }
    return v;
}

}  // namespace

// Before the fix batches were delivered in worker completion order, so a fixed
// seed did not give a reproducible batch stream.
TEST(DataLoaderMultiWorker, InOrderDeliveryMatchesSamplerOrder) {
    run_with_deadline("InOrderDeliveryMatchesSamplerOrder", 120, [] {
        SampleIdDataset ds(64, 200);
        auto loader = make_data_loader(
            ds, DataLoaderOptions().batch_size_(4).num_workers_(4).prefetch_factor_(2));
        for (int epoch = 0; epoch < 3; ++epoch) {
            std::vector<long> ids = epoch_ids(loader);
            ASSERT_EQ(ids.size(), 64u);
            for (long i = 0; i < 64; ++i) {
                ASSERT_EQ(ids[i], i) << "epoch " << epoch << " position " << i;
            }
        }
        // Shuffled + explicit seed: identical stream to the synchronous loader.
        SampleIdDataset ds_sync(64);
        auto sync = make_data_loader(ds_sync, DataLoaderOptions().batch_size_(4).shuffle_(true).seed_(11));
        SampleIdDataset ds_mt(64, 200);
        auto mt = make_data_loader(
            ds_mt, DataLoaderOptions().batch_size_(4).shuffle_(true).seed_(11).num_workers_(3));
        for (int epoch = 0; epoch < 2; ++epoch) {
            EXPECT_EQ(epoch_ids(mt), epoch_ids(sync)) << "epoch " << epoch;
        }
    });
}

// Before the fix the worker/feeder threads kept the per-epoch context alive
// themselves: an early break left them blocked forever (5 threads per break).
TEST(DataLoaderMultiWorker, EarlyBreakJoinsWorkerThreads) {
    run_with_deadline("EarlyBreakJoinsWorkerThreads", 120, [] {
        SampleIdDataset ds(4096);
        auto loader = make_data_loader(
            ds, DataLoaderOptions().batch_size_(8).num_workers_(4).prefetch_factor_(2));
        (void)epoch_ids(loader);  // warm-up: any lazily created runtime threads exist now
        // Linux lists a joined thread in /proc/self/task for a moment after join() returns:
        // take the lowest count over a short time instead of the first one.
        auto settled = [](int enough, int tries) {
            int n = live_threads();
            for (int i = 0; i < tries && n > enough; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                n = std::min(n, live_threads());
            }
            return n;
        };
        const int before = settled(0, 20);
        for (int i = 0; i < 20; ++i) {
            for (auto& b : loader) {
                (void)b;
                break;
            }
        }
        const int after = settled(before, 400);
        if (before < 0) GTEST_SKIP() << "thread counting needs /proc/self/task";
        // the deadline helper thread is alive in both samples
        EXPECT_EQ(after, before) << "worker threads leaked by early break";
    });
}

// Before the fix the feeder of an abandoned epoch kept pulling indices from the
// shared sampler after the next begin() reset it: the next epoch silently lost
// sample IDs (49 of 50 rounds on the baseline) and TSan reported races.
TEST(DataLoaderMultiWorker, ReuseAfterBreakLosesNoSamples) {
    run_with_deadline("ReuseAfterBreakLosesNoSamples", 180, [] {
        SampleIdDataset ds(512);
        auto loader = make_data_loader(
            ds, DataLoaderOptions().batch_size_(8).num_workers_(3).shuffle_(true).seed_(3));
        for (int round = 0; round < 30; ++round) {
            for (auto& b : loader) {
                (void)b;
                break;
            }
            std::map<long, int> count;
            for (long id : epoch_ids(loader)) count[id]++;
            ASSERT_EQ(count.size(), 512u) << "round " << round << ": sample IDs lost";
            for (const auto& kv : count) {
                ASSERT_EQ(kv.second, 1) << "round " << round << ": sample " << kv.first << " duplicated";
            }
        }
    });
}

// Before the fix the exception of batch #1 surfaced only after all other 15
// batches were consumed (and was lost entirely on an early break).
TEST(DataLoaderMultiWorker, WorkerExceptionSurfacesAtFailingBatch) {
    run_with_deadline("WorkerExceptionSurfacesAtFailingBatch", 120, [] {
        for (size_t workers : {size_t(0), size_t(2), size_t(4)}) {
            SampleIdDataset ds(64, 100, /*throw_on=*/5);  // sample 5 lives in batch #1
            auto loader = make_data_loader(
                ds, DataLoaderOptions().batch_size_(4).num_workers_(workers));
            auto it = loader.begin();
            std::vector<long> first_ids{sample_ids(*it)[0]};
            size_t delivered_before_error = 0;
            bool thrown = false;
            while (true) {
                try {
                    ++it;
                } catch (const std::runtime_error& e) {
                    if (thrown) {
                        ADD_FAILURE() << "workers=" << workers << ": exception repeated: " << e.what();
                        break;
                    }
                    thrown = true;
                    delivered_before_error = first_ids.size();
                    EXPECT_NE(std::string(e.what()).find("corrupt sample 5"), std::string::npos);
                    continue;  // the iterator stays usable: next batch follows
                }
                if (it == loader.end()) break;
                first_ids.push_back(sample_ids(*it)[0]);
            }
            EXPECT_TRUE(thrown) << "workers=" << workers;
            EXPECT_EQ(delivered_before_error, 1u) << "workers=" << workers;
            ASSERT_EQ(first_ids.size(), 15u) << "workers=" << workers;
            std::vector<long> expected{0};
            for (long k = 2; k < 16; ++k) expected.push_back(4 * k);
            EXPECT_EQ(first_ids, expected) << "workers=" << workers;
        }
    });
}

// Before the fix the last reference to the per-epoch context was sometimes
// dropped by a worker thread, whose destructor then joined itself:
// std::system_error("Resource deadlock avoided") -> std::terminate (SIGABRT).
TEST(DataLoaderMultiWorker, ManyShortEpochsDoNotAbort) {
    run_with_deadline("ManyShortEpochsDoNotAbort", 300, [] {
        SampleIdDataset ds(8);
        auto loader = make_data_loader(ds, DataLoaderOptions().batch_size_(4).num_workers_(2));
        for (int epoch = 0; epoch < 500; ++epoch) {
            size_t n = 0;
            for (auto& b : loader) {
                (void)b;
                ++n;
            }
            ASSERT_EQ(n, 2u) << "epoch " << epoch;
        }
    });
}

// Destroying the loader while an iterator of a running epoch is still alive:
// the loader stops and joins its workers first (no access to a dead loader).
TEST(DataLoaderMultiWorker, DestroyLoaderWithLiveIterator) {
    run_with_deadline("DestroyLoaderWithLiveIterator", 120, [] {
        for (int round = 0; round < 20; ++round) {
            SampleIdDataset ds(1024);
            auto loader = std::make_unique<DataLoader<SampleIdDataset>>(
                ds, DataLoaderOptions().batch_size_(8).num_workers_(3));
            auto it = loader->begin();
            ++it;
            loader.reset();         // workers stopped here
            EXPECT_TRUE(++it == DataLoader<SampleIdDataset>::Iterator());  // stopped epoch ends
        }
    });
}

// Prefetch stays bounded: while the consumer is slow, workers never run more
// than num_workers * prefetch_factor batches (+ the batch being delivered) ahead.
TEST(DataLoaderMultiWorker, PrefetchIsBounded) {
    run_with_deadline("PrefetchIsBounded", 120, [] {
        SampleIdDataset ds(256);
        const size_t bs = 4, nw = 2, pf = 2;
        auto loader = make_data_loader(
            ds, DataLoaderOptions().batch_size_(bs).num_workers_(nw).prefetch_factor_(pf));
        long consumed = 0;
        long max_ahead = 0;
        for (auto& b : loader) {
            consumed += static_cast<long>(b.size);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            max_ahead = std::max(max_ahead, ds.fetched->load() - consumed);
        }
        EXPECT_EQ(consumed, 256);
        EXPECT_LE(max_ahead, static_cast<long>((nw * pf + nw + 2 * nw) * bs));
    });
}

TEST(DataLoaderMultiWorker, MultiEpochAndDropLast) {
    const int64_t N = 100;
    at::Tensor X = at::arange(0, N).view({N, 1});
    TensorDataset dataset(X);

    auto loader = make_data_loader(
        dataset,
        DataLoaderOptions().batch_size_(16).shuffle_(true).drop_last_(true)
            .num_workers_(2).prefetch_factor_(3).seed_(42)
    );

    // drop_last=true => 100/16 = 6 full batches.
    for (int epoch = 0; epoch < 3; ++epoch) {
        size_t batches = 0;
        size_t items = 0;
        for (auto& batch : loader) {
            ++batches;
            items += batch.size;
            EXPECT_EQ(batch.size, 16u);
        }
        EXPECT_EQ(batches, 6u);
        EXPECT_EQ(items, 96u);
    }
}

// ============================================================================
// Argument validation and bounds (audit A08)
// ============================================================================

// Before the fix batch_size=0 was accepted: the epoch silently yielded no batch
// and DataLoader::size() divided by zero (SIGFPE).
TEST(DataLoaderValidation, RejectsZeroBatchSize) {
    SampleIdDataset ds(10);
    EXPECT_THROW(make_data_loader(ds, DataLoaderOptions().batch_size_(0)), std::invalid_argument);
    EXPECT_THROW(BatchSampler(std::make_unique<SequentialSampler>(10), 0), std::invalid_argument);
    EXPECT_THROW(BatchSampler(nullptr, 4), std::invalid_argument);
    EXPECT_THROW(count_batches(ds, 0), std::invalid_argument);
}

// Guard (holds on the baseline too): batch_size 1 / larger than the dataset,
// empty dataset with and without shuffle and workers.
TEST(DataLoaderValidation, BatchSizeEdgesAndEmptyDataset) {
    SampleIdDataset ds(10);
    auto big = make_data_loader(ds, DataLoaderOptions().batch_size_(32));
    EXPECT_EQ(big.size(), 1u);
    EXPECT_EQ(epoch_ids(big).size(), 10u);
    auto big_drop = make_data_loader(ds, DataLoaderOptions().batch_size_(32).drop_last_(true));
    EXPECT_EQ(big_drop.size(), 0u);
    EXPECT_TRUE(epoch_ids(big_drop).empty());
    auto one = make_data_loader(ds, DataLoaderOptions().batch_size_(1));
    EXPECT_EQ(one.size(), 10u);
    EXPECT_EQ(epoch_ids(one).size(), 10u);
    for (size_t workers : {size_t(0), size_t(2)}) {
        for (bool shuffle : {false, true}) {
            SampleIdDataset empty(0);
            auto l = make_data_loader(
                empty, DataLoaderOptions().batch_size_(4).shuffle_(shuffle).num_workers_(workers));
            EXPECT_EQ(l.size(), 0u);
            EXPECT_TRUE(epoch_ids(l).empty());
        }
    }
}

// Before the fix: indices_[current_++] read past a vector of `size` elements.
TEST(RandomSamplerTest, NumSamplesLargerThanSizeWithoutReplacement) {
    RandomSampler sampler(5, /*replacement=*/false, /*num_samples=*/12, /*seed=*/7);
    std::vector<size_t> idx;
    for (size_t i : sampler) idx.push_back(i);
    ASSERT_EQ(idx.size(), 12u);
    for (size_t i : idx) ASSERT_LT(i, 5u);
    // blocks of `size` draws are permutations (PyTorch semantics), tail is distinct
    for (size_t start : {size_t(0), size_t(5)}) {
        std::set<size_t> block(idx.begin() + start, idx.begin() + start + 5);
        EXPECT_EQ(block.size(), 5u) << "block at " << start;
    }
    EXPECT_NE(idx[10], idx[11]);
}

// Before the fix: uniform_int_distribution(0, size-1) with size == 0 produced
// arbitrary 64-bit "indices".
TEST(RandomSamplerTest, EmptyIndexSpace) {
    EXPECT_THROW(RandomSampler(0, /*replacement=*/true, /*num_samples=*/3, 1), std::invalid_argument);
    EXPECT_THROW(RandomSampler(0, /*replacement=*/false, /*num_samples=*/3, 1), std::invalid_argument);
    RandomSampler empty(0);
    size_t n = 0;
    for (size_t i : empty) { (void)i; ++n; }
    EXPECT_EQ(n, 0u);
}

// Before the fix reset() looped forever (rejection sampling) when fewer
// positive weights than num_samples existed, and practically forever for
// valid but skewed weights.
TEST(WeightedRandomSamplerTest, NoReplacementTerminates) {
    run_with_deadline("WeightedRandomSampler no-replacement", 30, [] {
        EXPECT_THROW(WeightedRandomSampler({1.0, 0.0, 0.0}, 2, /*replacement=*/false, 1),
                     std::invalid_argument);
        WeightedRandomSampler skewed({1e12, 1.0, 1.0}, 3, /*replacement=*/false, 1);
        std::vector<size_t> idx;
        for (size_t i : skewed) idx.push_back(i);
        ASSERT_EQ(idx.size(), 3u);
        EXPECT_EQ(std::set<size_t>(idx.begin(), idx.end()).size(), 3u);
    });
}

// size() must match what the sampler yields; before the fix: size()=5, yield 3.
TEST(WeightedRandomSamplerTest, SizeMatchesYield) {
    EXPECT_THROW(WeightedRandomSampler({1.0, 1.0, 1.0}, 5, /*replacement=*/false, 1),
                 std::invalid_argument);
    WeightedRandomSampler s({1.0, 1.0, 1.0}, 2, /*replacement=*/false, 1);
    size_t direct = 0;  // next() without a prior reset()/begin()
    while (s.next().has_value()) ++direct;
    EXPECT_EQ(direct, s.size());
    size_t n = 0;
    for (size_t i : s) { (void)i; ++n; }
    EXPECT_EQ(n, s.size());
}

TEST(WeightedRandomSamplerTest, InvalidWeightsRejected) {
    EXPECT_THROW(WeightedRandomSampler({1.0, -1.0}, 1), std::invalid_argument);
    EXPECT_THROW(WeightedRandomSampler({1.0, std::nan("")}, 1), std::invalid_argument);
    EXPECT_THROW(WeightedRandomSampler({0.0, 0.0}, 1), std::invalid_argument);
    EXPECT_THROW(WeightedRandomSampler({}, 1), std::invalid_argument);
}

// Joint law of the first two draws without replacement:
// P(i, then j) = w_i / W * w_j / (W - w_i). 20000 epochs; cell std <= 0.0032,
// tolerance 0.02 (> 6 sigma).
TEST(WeightedRandomSamplerTest, NoReplacementLawIsExact) {
    const std::vector<double> w{1.0, 2.0, 3.0, 4.0};
    WeightedRandomSampler s(w, 2, /*replacement=*/false, 2024);
    const int T = 20000;
    std::map<std::pair<size_t, size_t>, int> count;
    for (int t = 0; t < T; ++t) {
        s.reset();
        size_t a = *s.next();
        size_t b = *s.next();
        ASSERT_NE(a, b);
        count[{a, b}]++;
    }
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            if (i == j) continue;
            double exact = w[i] / 10.0 * w[j] / (10.0 - w[i]);
            double emp = static_cast<double>(count[{i, j}]) / T;
            EXPECT_NEAR(emp, exact, 0.02) << "pair (" << i << "," << j << ")";
        }
    }
}

// Before the fix the decision was taken from examples[0] only: a defined target
// of a later example was silently dropped, or stack() failed on an undefined one.
TEST(DefaultCollateTest, MixedTargetsRejected) {
    DefaultCollate<Tensor, Tensor> collate;
    std::vector<Example<Tensor, Tensor>> undef_first{
        Example<Tensor, Tensor>(at::full({2}, 0.0), Tensor()),
        Example<Tensor, Tensor>(at::full({2}, 1.0), at::full({1}, 1.0))};
    EXPECT_THROW(collate(undef_first), std::invalid_argument);
    std::vector<Example<Tensor, Tensor>> def_first{
        Example<Tensor, Tensor>(at::full({2}, 0.0), at::full({1}, 1.0)),
        Example<Tensor, Tensor>(at::full({2}, 1.0), Tensor())};
    EXPECT_THROW(collate(def_first), std::invalid_argument);
    std::vector<Example<Tensor, Tensor>> no_data{Example<Tensor, Tensor>(Tensor(), Tensor())};
    EXPECT_THROW(collate(no_data), std::invalid_argument);
    // consistent batches still work
    std::vector<Example<Tensor, Tensor>> ok{
        Example<Tensor, Tensor>(at::full({2}, 0.0), at::full({1}, 0.0)),
        Example<Tensor, Tensor>(at::full({2}, 1.0), at::full({1}, 1.0))};
    auto b = collate(ok);
    EXPECT_EQ(b.size, 2u);
    EXPECT_TRUE(b.target.defined());
    EXPECT_EQ(b.target.size(0), 2);
}

// Before the fix: an empty dataset started Fisher-Yates at SIZE_MAX (SIGSEGV);
// train_ratio > 1 built an iterator past the end (heap over-read, then a
// std::length_error by accident).
TEST(SubsetDatasetTest, RandomSplitEdgeCases) {
    std::shared_ptr<Dataset<Tensor, Tensor>> empty = std::make_shared<TensorDataset>(at::empty({0, 1}));
    auto parts = random_split<Tensor, Tensor>(empty, 0.5);
    EXPECT_EQ(parts.first.size(), 0u);
    EXPECT_EQ(parts.second.size(), 0u);
    std::shared_ptr<Dataset<Tensor, Tensor>> ds =
        std::make_shared<TensorDataset>(at::arange(0, 10).view({10, 1}));
    EXPECT_THROW((random_split<Tensor, Tensor>(ds, 1.5)), std::invalid_argument);
    EXPECT_THROW((random_split<Tensor, Tensor>(ds, -0.1)), std::invalid_argument);
    EXPECT_THROW((random_split<Tensor, Tensor>(ds, std::nan(""))), std::invalid_argument);
    auto all_train = random_split<Tensor, Tensor>(ds, 1.0);
    EXPECT_EQ(all_train.first.size(), 10u);
    EXPECT_EQ(all_train.second.size(), 0u);
    // the two parts are a partition of the dataset
    auto split = random_split<Tensor, Tensor>(ds, 0.7);
    std::set<long> seen;
    for (size_t i = 0; i < split.first.size(); ++i)
        seen.insert(static_cast<long>(split.first.get(i).data.data_ptr<float>()[0]));
    for (size_t i = 0; i < split.second.size(); ++i)
        seen.insert(static_cast<long>(split.second.get(i).data.data_ptr<float>()[0]));
    EXPECT_EQ(split.first.size(), 7u);
    EXPECT_EQ(seen.size(), 10u);
}
