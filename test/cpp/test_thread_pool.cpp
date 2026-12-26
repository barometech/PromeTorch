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

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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

#if defined(__linux__)
std::vector<int> mask_cpus(const cpu_set_t& s) {
    std::vector<int> v;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &s)) v.push_back(c);
    }
    return v;
}

// Сужает affinity ТЕКУЩЕГО потока до последних k разрешённых CPU (потоки
// пула наследуют её) и восстанавливает в деструкторе.
struct ScopedAffinity {
    cpu_set_t saved;
    cpu_set_t narrowed;
    bool ok = false;
    explicit ScopedAffinity(int k) {
        CPU_ZERO(&saved);
        CPU_ZERO(&narrowed);
        if (pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved) != 0) return;
        const std::vector<int> all = mask_cpus(saved);
        if (static_cast<int>(all.size()) < k + 1) return;
        for (size_t i = all.size() - static_cast<size_t>(k); i < all.size(); ++i) CPU_SET(all[i], &narrowed);
        ok = pthread_setaffinity_np(pthread_self(), sizeof(narrowed), &narrowed) == 0;
    }
    ~ScopedAffinity() {
        if (ok) pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
    }
};

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string old;
    ScopedEnv(const char* n, const char* value) : name(n) {
        const char* v = std::getenv(n);
        if (v) { had = true; old = v; }
        if (value) setenv(n, value, 1); else unsetenv(n);
    }
    ~ScopedEnv() {
        if (had) setenv(name.c_str(), old.c_str(), 1); else unsetenv(name.c_str());
    }
};
#endif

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

// ----------------------------------------------------------------------------
// Watchdog (PT_TP_TIMEOUT_MS) и futex_wait_timed
// ----------------------------------------------------------------------------

TEST(FutexTest, TimedWaitReportsTimeoutOnlyOnTimeout) {
    std::atomic<uint32_t> word{1};
    // Значение уже не expected → ждать нечего; это НЕ таймаут.
    EXPECT_TRUE(c10::futex_wait_timed(&word, /*expected=*/0, /*timeout_ms=*/1000));
    // Настоящий таймаут.
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_FALSE(c10::futex_wait_timed(&word, /*expected=*/1, /*timeout_ms=*/20));
    EXPECT_GE(std::chrono::steady_clock::now() - t0, std::chrono::milliseconds(15));
}

#if defined(__linux__)
namespace {
void noop_signal_handler(int) {}
}

TEST(ThreadPoolTest, WatchdogDoesNotFireWithoutTimeout) {
    // Сигнал без SA_RESTART (как SIGPROF профилировщика) прерывает futex
    // с EINTR. База печатала «watchdog fire» десятки раз за 100 мс при
    // таймауте 5000 мс.
    ScopedEnv wd("PT_TP_TIMEOUT_MS", "5000");
    c10::ThreadPool pool(4);
    struct sigaction sa, old_sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = noop_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ASSERT_EQ(sigaction(SIGUSR2, &sa, &old_sa), 0);
    const pthread_t master = pthread_self();
    std::atomic<bool> stop{false};
    testing::internal::CaptureStderr();
    std::thread pinger([&] {
        while (!stop.load()) {
            pthread_kill(master, SIGUSR2);
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    });
    for (int it = 0; it < 20; ++it) {
        pool.parallel_for(0, 1 << 16, [&](int64_t s, int64_t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1 + (s / 4096) % 7));
        }, 256);
    }
    stop.store(true);
    pinger.join();
    const std::string err = testing::internal::GetCapturedStderr();
    sigaction(SIGUSR2, &old_sa, nullptr);
    EXPECT_EQ(err.find("watchdog fire"), std::string::npos) << "false watchdog alarms:\n" << err.substr(0, 400);
}

// ----------------------------------------------------------------------------
// Affinity / cpuset / numactl
// ----------------------------------------------------------------------------

TEST(ThreadPoolTest, PinnedWorkersStayInsideAllowedCpus) {
    // Как ранг TP под numactl --cpunodebind=N: процессу разрешена часть CPU.
    // База: PT_PIN_THREADS=1 закреплял воркер i на абсолютном CPU i — вне набора.
    ScopedAffinity aff(2);
    if (!aff.ok) GTEST_SKIP() << "need >= 3 CPUs and permission to change affinity";
    ScopedEnv pin("PT_PIN_THREADS", "1");
    c10::ThreadPool pool(2);
    const auto caller = std::this_thread::get_id();
    std::mutex mu;
    std::vector<std::vector<int>> masks;
    for (int attempt = 0; attempt < 10 && masks.empty(); ++attempt) {
        pool.parallel_for(0, 1 << 16, [&](int64_t, int64_t) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            if (std::this_thread::get_id() == caller) return;
            cpu_set_t m;
            CPU_ZERO(&m);
            pthread_getaffinity_np(pthread_self(), sizeof(m), &m);
            std::lock_guard<std::mutex> g(mu);
            masks.push_back(mask_cpus(m));
        }, 256);
    }
    if (masks.empty()) GTEST_SKIP() << "no chunk ever ran on a worker thread (overloaded machine)";
    for (const auto& m : masks) {
        ASSERT_FALSE(m.empty());
        for (int c : m) {
            EXPECT_TRUE(CPU_ISSET(c, &aff.narrowed)) << "worker pinned to CPU " << c << " outside the allowed set";
        }
    }
}

TEST(ThreadPoolTest, DefaultSizeRespectsAllowedCpus) {
    // База: hardware_concurrency() — все CPU машины (под numactl ранг на 8
    // ядрах получал 32 потока).
    ScopedAffinity aff(2);
    if (!aff.ok) GTEST_SKIP() << "need >= 3 CPUs and permission to change affinity";
    ScopedEnv a("PT_NUM_THREADS", nullptr);
    ScopedEnv b("OMP_NUM_THREADS", nullptr);
    c10::ThreadPool pool;
    EXPECT_EQ(pool.num_threads(), CPU_COUNT(&aff.narrowed));
}

// ----------------------------------------------------------------------------
// NUMA-топология (без libnuma): current_numa_node() и sysfs-разбор
// ----------------------------------------------------------------------------

TEST(ThreadPoolTest, CurrentNumaNodeMatchesKernelTopology) {
    // Эталон — независимый источник: symlink /sys/devices/system/cpu/cpuN/nodeM.
    // База без libnuma: node = cpu / 8 (зашитые 8 ядер на узел) — неверно на
    // E2S/4C (4 узла × 4 ядра) и E16C (16 ядер на 1 узле).
    ScopedEnv cpn("PT_CORES_PER_NODE", nullptr);  // только реальная топология
    cpu_set_t all;
    CPU_ZERO(&all);
    ASSERT_EQ(sched_getaffinity(0, sizeof(all), &all), 0);
    int checked = 0;
    for (int cpu : mask_cpus(all)) {
        int truth = -1;
        for (int n = 0; n < 256 && truth < 0; ++n) {
            struct stat sb;
            const std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/node" + std::to_string(n);
            if (lstat(p.c_str(), &sb) == 0) truth = n;
        }
        if (truth < 0) continue;  // нет sysfs (контейнер) — нечего сравнивать
        int got = -2;
        std::thread t([&] {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpu, &one);
            if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0) {
                got = c10::current_numa_node();
            }
        });
        t.join();
        if (got == -2) continue;
        EXPECT_EQ(got, truth) << "cpu " << cpu;
        ++checked;
    }
    if (checked == 0) GTEST_SKIP() << "no /sys/devices/system/cpu/cpuN/nodeM topology available";
}
#endif  // __linux__

TEST(CpuTopologyTest, ParseCpuList) {
    using c10::detail::parse_cpu_list;
    EXPECT_EQ(parse_cpu_list("0-3\n"), (std::vector<int>{0, 1, 2, 3}));
    EXPECT_EQ(parse_cpu_list("0-1,4,8-9"), (std::vector<int>{0, 1, 4, 8, 9}));
    EXPECT_EQ(parse_cpu_list("5"), (std::vector<int>{5}));
    EXPECT_TRUE(parse_cpu_list("").empty());
    EXPECT_TRUE(parse_cpu_list("3-1").empty());   // убывающий диапазон
    EXPECT_TRUE(parse_cpu_list("x").empty());
    EXPECT_TRUE(parse_cpu_list("1-").empty());
}

TEST(CpuTopologyTest, NodeMapFromSyntheticSysfs) {
    // Топологии реальных стендов: E2S/4C (4 узла × 4), 8C2 (4 × 8), E16C (1 × 16).
    struct Topo { const char* name; int nodes; int cpn; };
    const Topo topos[] = {{"e2s", 4, 4}, {"e8c2", 4, 8}, {"e16c", 1, 16}};
    for (const auto& tp : topos) {
        char tmpl[] = "/tmp/pt_a16_sysfs_XXXXXX";
#if defined(__linux__)
        const char* dir = mkdtemp(tmpl);
        ASSERT_NE(dir, nullptr);
        const std::string root = dir;
        {
            std::ofstream(root + "/online") << "0-" << (tp.nodes - 1) << "\n";
        }
        for (int n = 0; n < tp.nodes; ++n) {
            const std::string nd = root + "/node" + std::to_string(n);
            ASSERT_EQ(mkdir(nd.c_str(), 0700), 0);
            std::ofstream(nd + "/cpulist") << n * tp.cpn << "-" << (n + 1) * tp.cpn - 1 << "\n";
        }
        const std::vector<int> map = c10::detail::read_cpu_to_node_map(root);
        ASSERT_EQ(static_cast<int>(map.size()), tp.nodes * tp.cpn) << tp.name;
        for (int cpu = 0; cpu < tp.nodes * tp.cpn; ++cpu) {
            EXPECT_EQ(map[static_cast<size_t>(cpu)], cpu / tp.cpn) << tp.name << " cpu " << cpu;
            EXPECT_EQ(c10::detail::cpu_numa_node(cpu, map), cpu / tp.cpn) << tp.name << " cpu " << cpu;
        }
        // CPU вне карты → узел 0, отрицательный → 0.
        EXPECT_EQ(c10::detail::cpu_numa_node(10000, map), 0);
        EXPECT_EQ(c10::detail::cpu_numa_node(-1, map), 0);
        for (int n = 0; n < tp.nodes; ++n) {
            const std::string nd = root + "/node" + std::to_string(n);
            std::remove((nd + "/cpulist").c_str());
            rmdir(nd.c_str());
        }
        std::remove((root + "/online").c_str());
        rmdir(root.c_str());
#else
        (void)tmpl;
        GTEST_SKIP() << "sysfs layout is Linux-specific";
#endif
    }
    // Нет sysfs → пустая карта → узел 0 для всех.
    EXPECT_TRUE(c10::detail::read_cpu_to_node_map("/nonexistent/pt_a16").empty());
}

#if defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>

// A child process has no worker threads of its parent; its pools have to work all the same.
TEST(ThreadPoolFork, PoolsWorkInTheChildAndInTheParent) {
    c10::ThreadPool own(4);
    auto total = [](c10::ThreadPool& pool) {
        std::atomic<int64_t> sum{0};
        for (int round = 0; round < 50; ++round) {
            pool.parallel_for(0, 100000, [&](int64_t b, int64_t e) { sum += e - b; }, 1);
        }
        return sum.load();
    };
    ASSERT_EQ(total(own), 5000000);
    ASSERT_EQ(total(c10::get_thread_pool()), 5000000);
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        alarm(30);
        const pid_t grandchild = fork();
        const bool good = total(own) == 5000000 && total(c10::get_thread_pool()) == 5000000;
        int status = 0;
        if (grandchild > 0) waitpid(grandchild, &status, 0);
        _exit(good && status == 0 ? 0 : 1);
    }
    EXPECT_EQ(total(own), 5000000);
    int status = -1;
    waitpid(child, &status, 0);
    EXPECT_EQ(status, 0);
}
#endif
