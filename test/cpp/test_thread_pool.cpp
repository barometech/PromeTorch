// Регрессионные тесты c10::ThreadPool (аудит A16, сигнал R15 / эксперимент E18).
//
// Контракт parallel_for(begin, end, fn): каждая точка [begin, end) исполняется
// ровно один раз ТОЛЬКО своей fn; вызов возвращается после завершения всех
// своих чанков; исключение из fn доходит до вызывающего; безопасен для
// одновременных внешних вызывающих (DataLoader-воркеры, OpenMP-потоки vmap,
// пользовательские потоки).
//
// Зависание здесь — это дефект, а не «медленный тест»: сторож завершает
// процесс с ненулевым кодом, чтобы CI не висел.

#include <gtest/gtest.h>

#include "c10/util/ThreadPool.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// Запускает body; если не завершилось за timeout — печатает причину и
// аварийно завершает процесс (зависшие потоки нельзя join'ить).
void run_with_deadline(const std::function<void()>& body, int timeout_sec, const char* what) {
    std::mutex mu;
    std::condition_variable cv;
    bool finished = false;
    std::thread t([&] {
        body();
        std::lock_guard<std::mutex> g(mu);
        finished = true;
        cv.notify_all();
    });
    std::unique_lock<std::mutex> lk(mu);
    if (!cv.wait_for(lk, std::chrono::seconds(timeout_sec), [&] { return finished; })) {
        std::fprintf(stderr, "[ThreadPoolTest] DEADLOCK: %s did not finish in %d s\n", what, timeout_sec);
        std::fflush(stderr);
        std::_Exit(3);
    }
    lk.unlock();
    t.join();
}

struct CallerStats {
    long lost = 0, dup = 0, alien = 0;
};

// Один внешний вызывающий: свой диапазон [id*span, (id+1)*span), массив
// покрывает диапазоны всех вызывающих — чужая область служит канарейкой.
void external_caller(c10::ThreadPool& pool, int id, int callers, int iters,
                     int64_t span, CallerStats& st) {
    const int64_t total = span * callers;
    std::vector<std::atomic<int>> mark(static_cast<size_t>(total));
    const int64_t b = id * span, e = (id + 1) * span;
    for (int it = 0; it < iters; ++it) {
        for (auto& m : mark) m.store(0, std::memory_order_relaxed);
        {
            std::function<void(int64_t, int64_t)> fn = [&mark, total](int64_t s, int64_t t) {
                for (int64_t i = s; i < t; ++i) {
                    if (i >= 0 && i < total) {
                        mark[static_cast<size_t>(i)].fetch_add(1, std::memory_order_relaxed);
                    }
                }
                volatile int spin = 0;
                for (int k = 0; k < 200; ++k) spin = spin + k;
            };
            pool.parallel_for(b, e, fn, /*min_grain=*/64);
        }
        for (int64_t i = 0; i < total; ++i) {
            const int v = mark[static_cast<size_t>(i)].load(std::memory_order_relaxed);
            if (i >= b && i < e) {
                if (v == 0) ++st.lost;
                else if (v > 1) ++st.dup;
            } else if (v != 0) {
                ++st.alien;
            }
        }
    }
}

void expect_concurrent_callers_ok(int pool_threads, int callers, int iters) {
    c10::ThreadPool pool(pool_threads);
    std::vector<CallerStats> st(static_cast<size_t>(callers));
    run_with_deadline([&] {
        std::vector<std::thread> ts;
        for (int c = 0; c < callers; ++c) {
            ts.emplace_back(external_caller, std::ref(pool), c, callers, iters,
                            int64_t{1} << 13, std::ref(st[static_cast<size_t>(c)]));
        }
        for (auto& t : ts) t.join();
    }, 120, "concurrent external parallel_for callers");
    for (int c = 0; c < callers; ++c) {
        EXPECT_EQ(st[static_cast<size_t>(c)].lost, 0) << "caller " << c << ": chunks of its own range never executed";
        EXPECT_EQ(st[static_cast<size_t>(c)].dup, 0) << "caller " << c << ": indices executed more than once";
        EXPECT_EQ(st[static_cast<size_t>(c)].alien, 0) << "caller " << c << ": its fn was called on another caller's range";
    }
}

}  // namespace

// ----------------------------------------------------------------------------
// R15 / E18: несколько внешних вызывающих на одном пуле
// ----------------------------------------------------------------------------

TEST(ThreadPoolTest, TwoExternalCallersIndependentRanges) {
    expect_concurrent_callers_ok(/*pool_threads=*/4, /*callers=*/2, /*iters=*/300);
}

TEST(ThreadPoolTest, FourExternalCallersNonPowerOfTwoPool) {
    expect_concurrent_callers_ok(/*pool_threads=*/3, /*callers=*/4, /*iters=*/150);
}

TEST(ThreadPoolTest, GlobalPoolParallelFor1dFromSeveralThreads) {
    // Путь, которым идут все поэлементные операции (hot_loops.cpp).
    const int64_t n = 1 << 18;  // > порога parallel_for_1d (65536)
    std::atomic<long> bad{0};
    run_with_deadline([&] {
        std::vector<std::thread> ts;
        for (int c = 0; c < 3; ++c) {
            ts.emplace_back([&, c] {
                std::vector<float> a(static_cast<size_t>(n)), out(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) a[static_cast<size_t>(i)] = static_cast<float>((i + c) % 1000);
                for (int it = 0; it < 100; ++it) {
                    std::fill(out.begin(), out.end(), -1.0f);
                    c10::parallel_for_1d(n, [&](int64_t s, int64_t e) {
                        for (int64_t i = s; i < e; ++i) out[static_cast<size_t>(i)] = a[static_cast<size_t>(i)] * 2.0f + 1.0f;
                    });
                    for (int64_t i = 0; i < n; ++i) {
                        if (out[static_cast<size_t>(i)] != a[static_cast<size_t>(i)] * 2.0f + 1.0f) { bad.fetch_add(1); break; }
                    }
                }
            });
        }
        for (auto& t : ts) t.join();
    }, 120, "global pool parallel_for_1d from 3 threads");
    EXPECT_EQ(bad.load(), 0) << "calls with wrong output";
}

TEST(ThreadPoolTest, NestedCallFromChunkRunsInline) {
    c10::ThreadPool pool(4);
    std::atomic<int64_t> inner_points{0};
    run_with_deadline([&] {
        pool.parallel_for(0, 1 << 14, [&](int64_t s, int64_t e) {
            pool.parallel_for(s, e, [&](int64_t a, int64_t b) {
                inner_points.fetch_add(b - a);
            }, 1);
        }, 64);
    }, 60, "nested parallel_for");
    EXPECT_EQ(inner_points.load(), int64_t{1} << 14);
}

// ----------------------------------------------------------------------------
// Исключения из fn
// ----------------------------------------------------------------------------

TEST(ThreadPoolTest, ExceptionInWorkerChunkPropagatesToCaller) {
    // База: исключение в воркере → std::terminate всего процесса.
    c10::ThreadPool pool(4);
    const auto caller = std::this_thread::get_id();
    bool caught = false;
    bool worker_ran = false;
    // Какой поток возьмёт какой чанк — недетерминировано; повторяем, пока
    // хотя бы один чанк не исполнил именно воркер.
    for (int attempt = 0; attempt < 10 && !worker_ran; ++attempt) {
        std::atomic<bool> w{false};
        try {
            pool.parallel_for(0, 1 << 16, [&](int64_t, int64_t) {
                if (std::this_thread::get_id() != caller) {
                    w.store(true);
                    throw std::runtime_error("boom-in-worker");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }, 256);
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()) == "boom-in-worker";
        }
        worker_ran = w.load();
    }
    if (!worker_ran) GTEST_SKIP() << "no chunk ever ran on a worker thread (overloaded machine)";
    EXPECT_TRUE(caught);
    // Пул остаётся рабочим.
    std::atomic<int64_t> pts{0};
    pool.parallel_for(0, 1 << 16, [&](int64_t s, int64_t e) { pts.fetch_add(e - s); }, 256);
    EXPECT_EQ(pts.load(), int64_t{1} << 16);
}

TEST(ThreadPoolTest, ExceptionInCallerChunkWaitsForWorkersAndResetsNesting) {
    // База: вызывающий уходил, пока воркеры ещё исполняли уже разрушенную
    // fn (SIGSEGV / ASan stack-use-after-scope), а t_in_parallel «залипал»
    // в true — все последующие parallel_for этого потока шли в 1 поток.
    c10::ThreadPool pool(4);
    const auto caller = std::this_thread::get_id();
    std::atomic<bool> returned{false};
    std::atomic<int> after_return{0};
    bool caught = false;
    bool caller_ran = false;
    // Повторяем, пока хотя бы один чанк не достался самому вызывающему.
    for (int attempt = 0; attempt < 10 && !caller_ran; ++attempt) {
        std::atomic<bool> c{false};
        returned.store(false);
        try {
            std::function<void(int64_t, int64_t)> fn = [&](int64_t, int64_t) {
                if (std::this_thread::get_id() == caller) {
                    c.store(true);
                    throw std::runtime_error("boom-in-caller");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                if (returned.load()) after_return.fetch_add(1);
            };
            pool.parallel_for(0, 1 << 16, fn, 256);
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()) == "boom-in-caller";
        }
        returned.store(true);
        caller_ran = c.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    if (!caller_ran) GTEST_SKIP() << "caller never executed a chunk (overloaded machine)";
    EXPECT_TRUE(caught);
    EXPECT_EQ(after_return.load(), 0) << "workers still ran fn after parallel_for returned";
    EXPECT_FALSE(c10::t_in_parallel) << "nesting flag stuck after exception";

    std::mutex mu;
    std::set<std::thread::id> ids;
    pool.parallel_for(0, 1 << 16, [&](int64_t, int64_t) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::lock_guard<std::mutex> g(mu);
        ids.insert(std::this_thread::get_id());
    }, 256);
    EXPECT_GT(ids.size(), 1u) << "next parallel_for on this thread ran serially";
}
