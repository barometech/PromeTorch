#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

// ============================================================================
// ThreadPool.h — Persistent broadcast-dispatch pool (Round 4 rev)
// ============================================================================
// Замена mutex+queue+CV паттерна (10ms fork/join overhead на каждый
// parallel_for) на:
//   - один shared task descriptor (master-written, workers-read)
//   - atomic gen counter с futex wake/wait
//   - per-worker ack slots (cacheline-padded, false-sharing-free)
//   - master также участвует в drain (extra worker для small jobs)
//
// Ключевые инварианты (предотвращение Round 3 deadlock):
//   I0. Дескриптор ОДИН на пул, поэтому одновременно его публикует только
//       один внешний вызывающий: dispatch_mu_ сериализует внешние потоки
//       (DataLoader-воркеры, OpenMP-потоки vmap, пользовательские потоки).
//       Без этого два вызывающих перетирали cur_fn_/slots_/done_count_
//       друг друга: терялись и дублировались чанки, воркеры исполняли
//       уже разрушенную fn, возможен вечный wait (аудит A16 / R15).
//   I1. Master НЕ публикует новый descriptor пока все воркеры не ack'нули
//       предыдущий gen — `slot.ack == prev_gen` для всех слотов.
//   I2. Воркер всегда перечитывает `state_.n_chunks` ПОСЛЕ observed gen
//       change, не кеширует между gen.
//   I3. Чанк k закреплён за потоком k (0 — вызывающий, i+1 — воркер i), как
//       static-расписание OpenMP: повторные операции над тем же тензором
//       находят свою часть данных в кэше своего ядра. Раздача «кто первый»
//       гоняла строки между L3 ядер (fill 4 МБ: 56 мкс против 15). Чужой чанк
//       поток берёт, только закончив свой, — на случай занятого ядра.
//       Захват — slots_[k].taken == gen, поэтому сбрасывать его не нужно.
//   I4. `tp_in_parallel` thread_local флаг блокирует nested parallel_for
//       (превращает его в serial), предотвращая deadlock self-recursion.
//       Флаг ставится/снимается RAII-guard'ом — исключение его не «залипает».
//   I5. Watchdog timer — если PT_TP_TIMEOUT_MS установлен, master timeout
//       на done_count → сообщение в stderr (для отладки, не production).
//   I6. Исключение из fn не выходит за пределы чанка: первое сохраняется,
//       остальные чанки этого вызова пропускаются, master дожидается ВСЕХ
//       чанков (ни один воркер больше не держит fn) и только потом
//       пробрасывает исключение вызывающему — как at::parallel_for.
//
// Drop-in replacement для предыдущего ThreadPool.h: API public идентичный.
// ============================================================================

#include <thread>
#include <vector>
#include <memory>
#include <functional>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif

#include "Futex.h"

#if defined(__unix__) || defined(__APPLE__)
#  include <pthread.h>
#endif

#if defined(__linux__) && !defined(_WIN32)
#  ifndef _GNU_SOURCE
#    define _GNU_SOURCE
#  endif
#  include <sched.h>
#  include <pthread.h>
#endif

namespace c10 {

namespace detail {

// Список CPU/узлов в формате ядра Linux ("0-3,8-11,15\n").
// При синтаксической ошибке — пустой вектор (вызывающий считает
// топологию неизвестной).
inline std::vector<int> parse_cpu_list(const char* s) {
    std::vector<int> out;
    if (!s) return out;
    const char* p = s;
    for (;;) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p == '\0') break;
        if (*p < '0' || *p > '9') return {};
        char* q = nullptr;
        const long a = std::strtol(p, &q, 10);
        long b = a;
        if (*q == '-') {
            p = q + 1;
            if (*p < '0' || *p > '9') return {};
            b = std::strtol(p, &q, 10);
        }
        if (a < 0 || b < a || b > 65535) return {};
        for (long c = a; c <= b; ++c) out.push_back(static_cast<int>(c));
        p = q;
        if (*p == ',') { ++p; continue; }
        if (*p != '\0' && *p != '\n' && *p != '\r' && *p != ' ' && *p != '\t') return {};
    }
    return out;
}

inline bool read_small_file(const std::string& path, std::string& out) {
    out.clear();
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char buf[1024];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

// Карта cpu → NUMA-узел из sysfs: <root>/online + <root>/node<N>/cpulist.
// Пустой результат — топология недоступна (не Linux, /sys не смонтирован).
// libnuma НЕ нужна: numa_node_of_cpu() в libnuma читает те же файлы.
inline std::vector<int> read_cpu_to_node_map(const std::string& root) {
    std::vector<int> map;
    std::string text;
    if (!read_small_file(root + "/online", text)) return map;
    const std::vector<int> nodes = parse_cpu_list(text.c_str());
    for (int node : nodes) {
        if (!read_small_file(root + "/node" + std::to_string(node) + "/cpulist", text)) continue;
        for (int cpu : parse_cpu_list(text.c_str())) {
            if (cpu >= static_cast<int>(map.size())) map.resize(static_cast<size_t>(cpu) + 1, -1);
            map[static_cast<size_t>(cpu)] = node;
        }
    }
    return map;
}

inline const std::vector<int>& system_cpu_to_node_map() {
#if defined(__linux__) && !defined(_WIN32)
    static const std::vector<int> m = read_cpu_to_node_map("/sys/devices/system/node");
#else
    static const std::vector<int> m;
#endif
    return m;
}

// NUMA-узел CPU. Явный PT_CORES_PER_NODE (эмуляция многоузловой машины)
// имеет приоритет; иначе реальная топология; неизвестно → 0.
inline int cpu_numa_node(int cpu, const std::vector<int>& map) {
    if (cpu < 0) return 0;
    const char* env = std::getenv("PT_CORES_PER_NODE");
    if (env && env[0]) {
        const int v = std::atoi(env);
        if (v > 0) return cpu / v;
    }
    if (cpu < static_cast<int>(map.size()) && map[static_cast<size_t>(cpu)] >= 0) {
        return map[static_cast<size_t>(cpu)];
    }
    return 0;
}

// CPU, на которых процессу/потоку разрешено исполняться (numactl, taskset,
// cgroup cpuset сужают этот набор). Пусто — неизвестно (не Linux).
inline std::vector<int> allowed_cpus() {
    std::vector<int> v;
#if defined(__linux__) && !defined(_WIN32)
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &cs)) v.push_back(c);
        }
    }
#endif
    return v;
}

}  // namespace detail

// Per-thread NUMA node id. Cached; populated lazily on first call.
inline thread_local int t_numa_node = -1;

inline int current_numa_node() {
    if (t_numa_node >= 0) return t_numa_node;
#if defined(__linux__) && !defined(_WIN32)
    const int cpu = sched_getcpu();
    t_numa_node = detail::cpu_numa_node(cpu, detail::system_cpu_to_node_map());
#else
    t_numa_node = 0;
#endif
    return t_numa_node;
}

// Number of fork() calls between the original process and this one. A child has none of its
// parent's threads: a pool created before the fork has to start its workers again.
inline std::atomic<uint32_t>& fork_generation() {
    static std::atomic<uint32_t> generation{0};
#if defined(__unix__) || defined(__APPLE__)
    static const int registered = pthread_atfork(nullptr, nullptr, [] {
        fork_generation().fetch_add(1, std::memory_order_relaxed);
    });
    (void)registered;
#endif
    return generation;
}

// I4 reentrancy guard. thread_local — каждый воркер свой, master свой.
inline thread_local bool t_in_parallel = false;

class ThreadPool {
public:
    explicit ThreadPool(int num_threads = 0) {
        allowed_cpus_ = detail::allowed_cpus();
        if (num_threads <= 0) {
            const char* env = std::getenv("PT_NUM_THREADS");
            if (!env || !env[0]) env = std::getenv("OMP_NUM_THREADS");
            if (env && env[0]) {
                int n = std::atoi(env);
                if (n > 0) num_threads = n;
            }
            if (num_threads <= 0) {
                // Столько, сколько CPU реально разрешено процессу (numactl /
                // taskset / cgroup), а не все CPU машины: hardware_concurrency()
                // под numactl --cpunodebind давал 32 потока на 8 ядер ранга.
                num_threads = static_cast<int>(allowed_cpus_.size());
            }
            if (num_threads <= 0) {
                num_threads = static_cast<int>(std::thread::hardware_concurrency());
            }
            if (num_threads <= 0) num_threads = 4;
        }
        num_workers_ = num_threads;
        // Вызывающий поток исполняет чанки наравне с воркерами, поэтому своих
        // потоков на один меньше: иначе на N ядрах работали бы N+1 поток.
        helpers_ = num_workers_ - 1;
        slots_ = std::unique_ptr<Slot[]>(new Slot[num_workers_]);
        for (int i = 0; i < num_workers_; ++i) {
            slots_[i].ack.store(0, std::memory_order_relaxed);
        }

        // Watchdog timeout (debug). 0 = disabled.
        const char* wd = std::getenv("PT_TP_TIMEOUT_MS");
        watchdog_ms_ = (wd && wd[0]) ? static_cast<uint32_t>(std::atoi(wd)) : 0;

        // Сколько воркер крутится в ожидании следующего вызова до сна в futex.
        // Пробуждение спящего стоит десятки мкс — дольше, чем сама операция над
        // тензором в сотни тысяч элементов. PT_TP_SPIN_US=0 — спать сразу.
        const char* spin = std::getenv("PT_TP_SPIN_US");
        spin_ = std::chrono::microseconds(spin && spin[0] ? std::max(0, std::atoi(spin)) : 100);

        fork_generation_.store(fork_generation().load(std::memory_order_relaxed), std::memory_order_relaxed);
        start_workers();
    }

    ~ThreadPool() {
        if (fork_generation_.load(std::memory_order_relaxed) != fork_generation().load(std::memory_order_relaxed)) {
            abandon_workers();   // they belong to the parent process
            return;
        }
        // Дождаться dispatch'а, который ещё исполняет другой поток.
        std::lock_guard<std::mutex> lk(dispatch_mu_);
        // Сигнал shutdown: stop=true, бамп gen, wake all workers
        stop_.store(1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_release);
        futex_wake_all(&gen_);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ThreadPool(const ThreadPool&)            = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int num_threads() const { return num_workers_; }

    // Главный API. Семантика идентична предыдущему ThreadPool::parallel_for.
    // Потокобезопасен: внешние вызывающие из разных потоков сериализуются (I0).
    // Исключение из fn пробрасывается вызывающему после завершения всех
    // чанков этого вызова (I6).
    void parallel_for(int64_t begin, int64_t end,
                      const std::function<void(int64_t, int64_t)>& fn,
                      int64_t min_grain = 1024) {
        const int64_t total = end - begin;
        if (total <= 0) return;

        // I4: nested parallel_for внутри текущего pool'а — serial.
        if (t_in_parallel) { fn(begin, end); return; }

        // Маленькая работа — serial без bouncing на воркеров.
        // min_grain == 1 — единицы крупные: делим, даже если их меньше, чем потоков.
        if (total < (min_grain <= 1 ? 2 : min_grain * num_workers_) || num_workers_ <= 1) {
            fn(begin, end);
            return;
        }

        // Round chunk_size до 16 (cache line × 4) для предотвращения
        // false sharing на boundaries.
        int64_t chunk_size = (total + num_workers_ - 1) / num_workers_;
        // Мелкие chunk'и — это крупные единицы работы (строки, блоки), а не элементы:
        // округление 32 строк на 8 потоков до 16 оставляло работу двум.
        if (chunk_size >= 64) chunk_size = ((chunk_size + 15) / 16) * 16;

        // Реальное число chunks — сколько workers получит работу.
        int n_chunks = 0;
        for (int i = 0; i < num_workers_; ++i) {
            int64_t s = begin + (int64_t)i * chunk_size;
            if (s >= end) break;
            n_chunks++;
        }
        if (n_chunks <= 1) { fn(begin, end); return; }

        restart_after_fork();

        // I0: дескриптор один на пул — публикует только один внешний поток.
        std::lock_guard<std::mutex> dispatch_lock(dispatch_mu_);

        // I1: ждём пока все воркеры ack'нули предыдущий gen.
        const uint32_t prev_gen = gen_.load(std::memory_order_relaxed);
        for (int i = 0; i < helpers_; ++i) {
            // Простой spin — обычно занят 0 циклов в steady state
            for (int spin = 0; spin < 256; ++spin) {
                if (slots_[i].ack.load(std::memory_order_acquire) == prev_gen) goto next_slot;
            }
            // Slot отстаёт — ждём
            while (slots_[i].ack.load(std::memory_order_acquire) != prev_gen) {
                std::this_thread::yield();
            }
        next_slot:;
        }

        // I3: сейчас ВСЕ воркеры sleeping на gen_, безопасно публиковать
        // descriptor.
        cur_fn_     = &fn;
        cur_begin_  = begin;
        cur_end_    = end;
        cur_chunk_  = chunk_size;
        cur_n_chunks_.store(n_chunks, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        error_flag_.store(false, std::memory_order_relaxed);
        error_ = nullptr;

        // Бампим gen и будим всех — release-store пары с acquire-load
        // в worker_loop'е.
        const uint32_t new_gen = prev_gen + 1;
        // seq_cst: пара с sleepers_ в worker_loop — либо воркер увидит новый gen,
        // либо мы увидим, что он собрался спать.
        gen_.store(new_gen, std::memory_order_seq_cst);
        if (sleepers_.load(std::memory_order_seq_cst) != 0) futex_wake_all(&gen_);

        // Master тоже работает (не ждёт впустую).
        drain(0, new_gen, n_chunks);

        // Ждём пока все chunks dispatched. Spin → futex_wait.
        if (spin_until([&] { return done_count_.load(std::memory_order_acquire)
                                    >= static_cast<uint32_t>(n_chunks); })) goto done_wait;
        for (;;) {
            const uint32_t cur = done_count_.load(std::memory_order_acquire);
            if (cur >= static_cast<uint32_t>(n_chunks)) break;
            if (watchdog_ms_) {
                bool ok = futex_wait_timed(&done_count_, cur, watchdog_ms_);
                if (!ok && done_count_.load() < (uint32_t)n_chunks) {
                    // Watchdog fire — debug assert
                    std::fprintf(stderr,
                        "[ThreadPool] watchdog fire: gen=%u, done=%u/%d\n",
                        new_gen, done_count_.load(), n_chunks);
                    // Не abort — просто продолжаем ждать
                }
            } else {
                futex_wait(&done_count_, cur);
            }
        }
    done_wait:;
        // Note: воркеры теперь ack'нут new_gen в своих slot'ах перед тем
        // как уснуть на следующем gen_. Master НЕ ждёт ack здесь —
        // следующий parallel_for сделает это в I1 wait выше.

        // I6: все чанки завершены (done_count_ == n_chunks), fn больше никто
        // не исполняет — теперь можно пробросить исключение.
        if (error_flag_.load(std::memory_order_acquire)) {
            std::exception_ptr ep;
            {
                std::lock_guard<std::mutex> g(error_mu_);
                ep = error_;
                error_ = nullptr;
            }
            error_flag_.store(false, std::memory_order_relaxed);
            if (ep) std::rethrow_exception(ep);
        }
    }

    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
        parallel_for(0, n, fn);
    }

private:
    void start_workers() {
        workers_.reserve(static_cast<size_t>(helpers_));
        for (int i = 0; i < helpers_; ++i) workers_.emplace_back(&ThreadPool::worker_loop, this, i);
    }

    // The std::thread objects refer to threads that do not exist here: neither join() nor
    // detach() is valid, so they are leaked.
    void abandon_workers() { new std::vector<std::thread>(std::move(workers_)); }

    void restart_after_fork() {
        const uint32_t now = fork_generation().load(std::memory_order_relaxed);
        if (fork_generation_.load(std::memory_order_acquire) == now) return;
        while (restarting_.exchange(true, std::memory_order_acquire)) std::this_thread::yield();
        if (fork_generation_.load(std::memory_order_relaxed) != now) {
            abandon_workers();
            new (&dispatch_mu_) std::mutex;   // may have been held by another thread of the parent
            new (&error_mu_) std::mutex;
            for (int i = 0; i < num_workers_; ++i) {
                slots_[i].ack.store(0, std::memory_order_relaxed);
                slots_[i].taken.store(0, std::memory_order_relaxed);
            }
            gen_.store(0, std::memory_order_relaxed);
            sleepers_.store(0, std::memory_order_relaxed);
            start_workers();
            fork_generation_.store(now, std::memory_order_release);
        }
        restarting_.store(false, std::memory_order_release);
    }

    struct alignas(64) Slot {
        std::atomic<uint32_t> ack{0};
        std::atomic<uint32_t> taken{0};   // gen, в котором чанк с номером слота уже взят
        uint32_t pad[14];  // pad до 64 байт
    };

    // I4: t_in_parallel на время drain'а; снимается и при исключении.
    struct ParallelRegionGuard {
        bool prev;
        ParallelRegionGuard() : prev(t_in_parallel) { t_in_parallel = true; }
        ~ParallelRegionGuard() { t_in_parallel = prev; }
    };

    // I6: исполнение одного чанка. После первой ошибки остальные чанки
    // пропускаются (результат вызова всё равно недействителен).
    void run_chunk(const std::function<void(int64_t, int64_t)>& fn,
                   int64_t s, int64_t e) noexcept {
        if (error_flag_.load(std::memory_order_relaxed)) return;
        try {
            fn(s, e);
        } catch (...) {
            std::lock_guard<std::mutex> g(error_mu_);
            if (!error_) error_ = std::current_exception();
            error_flag_.store(true, std::memory_order_release);
        }
    }

    // I3: сначала свой чанк, потом оставшиеся чужие.
    void drain(int self, uint32_t gen, int n_chunks) {
        ParallelRegionGuard in_parallel;
        for (int i = 0; i < n_chunks; ++i) {
            const int k = (self + i) % n_chunks;
            std::atomic<uint32_t>& taken = slots_[k].taken;
            if (taken.load(std::memory_order_relaxed) == gen ||
                taken.exchange(gen, std::memory_order_acq_rel) == gen) continue;
            const int64_t s = cur_begin_ + static_cast<int64_t>(k) * cur_chunk_;
            run_chunk(*cur_fn_, s, std::min(s + cur_chunk_, cur_end_));
            const uint32_t d = done_count_.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (d == static_cast<uint32_t>(n_chunks)) futex_wake_all(&done_count_);
        }
    }

    static void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(_M_X64) || defined(_M_IX86)
        _mm_pause();
#elif defined(__aarch64__) && defined(__GNUC__)
        __asm__ __volatile__("yield");
#endif
    }

    // true — условие наступило за время spin_.
    template <typename Ready>
    bool spin_until(Ready ready) const {
        if (ready()) return true;
        if (spin_.count() == 0) return false;
        const auto deadline = std::chrono::steady_clock::now() + spin_;
        do {
            for (int i = 0; i < 64; ++i) {
                if (ready()) return true;
                cpu_relax();
            }
        } while (std::chrono::steady_clock::now() < deadline);
        return ready();
    }

    void worker_loop(int worker_id) {
#if defined(__linux__) && !defined(_WIN32)
        // PT_PIN_THREADS=1: воркер i закрепляется на i-м CPU из РАЗРЕШЁННОГО
        // процессу набора (sched_getaffinity), а не на абсолютном CPU i.
        // Раньше под numactl --cpunodebind=N воркеры рангов 1..3 уезжали на
        // CPU узла 0 (1.4 tok/s в TP-4, bisect 2026-04-30).
        const char* pin = std::getenv("PT_PIN_THREADS");
        if (pin && pin[0] == '1' && !allowed_cpus_.empty()) {
            const int cpu = allowed_cpus_[static_cast<size_t>(worker_id) % allowed_cpus_.size()];
            cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(cpu, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
#endif
        (void)current_numa_node();  // прогрев t_numa_node
        (void)worker_id;

        uint32_t observed_gen = 0;

        for (;;) {
            // Ждём изменения gen
            for (;;) {
                if (stop_.load(std::memory_order_acquire)) return;
                const uint32_t g = gen_.load(std::memory_order_acquire);
                if (g != observed_gen) { observed_gen = g; break; }
                if (spin_until([&] { return gen_.load(std::memory_order_acquire) != observed_gen; })) continue;
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                if (gen_.load(std::memory_order_seq_cst) == observed_gen) futex_wait(&gen_, observed_gen);
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
            }

            if (stop_.load(std::memory_order_acquire)) return;

            // I2: перечитываем descriptor КАЖДЫЙ wake — не кешируем.
            const int n_chunks = cur_n_chunks_.load(std::memory_order_acquire);

            drain(worker_id + 1, observed_gen, n_chunks);

            // Ack текущий gen → master разрешит следующий dispatch
            slots_[worker_id].ack.store(observed_gen, std::memory_order_release);
        }
    }

    int num_workers_ = 0;
    int helpers_ = 0;                 // собственных потоков (num_workers_ - 1)
    std::chrono::microseconds spin_{0};
    uint32_t watchdog_ms_ = 0;
    std::vector<int> allowed_cpus_;   // affinity процесса на момент создания

    // Workers
    std::vector<std::thread>  workers_;
    std::unique_ptr<Slot[]>   slots_;

    // I0: один внешний dispatch за раз.
    std::mutex dispatch_mu_;

    std::atomic<uint32_t> fork_generation_{0};
    std::atomic<bool>     restarting_{false};

    // Synchronization
    std::atomic<uint32_t> gen_{0};
    std::atomic<uint32_t> sleepers_{0};   // воркеры, уснувшие (или засыпающие) на gen_
    std::atomic<uint32_t> done_count_{0};
    std::atomic<int>      cur_n_chunks_{0};
    std::atomic<uint32_t> stop_{0};
    std::atomic<bool>     error_flag_{false};

    // I6: первое исключение текущего dispatch'а.
    std::mutex         error_mu_;
    std::exception_ptr error_;

    // Descriptor (master-written under wait_workers_idle protection)
    const std::function<void(int64_t,int64_t)>* cur_fn_ = nullptr;
    int64_t cur_begin_ = 0;
    int64_t cur_end_   = 0;
    int64_t cur_chunk_ = 0;
};

inline ThreadPool& get_thread_pool() {
    static ThreadPool pool;
    return pool;
}

inline void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& fn) {
    get_thread_pool().parallel_for(n, fn);
}

inline void parallel_for_1d(int64_t n,
                            const std::function<void(int64_t, int64_t)>& fn,
                            int64_t threshold = 65536) {
    if (n <= threshold) {
        fn(0, n);
    } else {
        get_thread_pool().parallel_for(0, n, fn);
    }
}

}  // namespace c10
