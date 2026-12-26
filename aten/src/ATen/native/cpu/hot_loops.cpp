// ============================================================================
// hot_loops.cpp — Compiled inner loops for LTO on Elbrus E2K
// ============================================================================
// THREADING: c10::ThreadPool (persistent threads) replaces OpenMP fork/join.
// On Elbrus, OpenMP fork/join costs ~10ms per region = 93s overhead/epoch.
// ============================================================================

#include "aten/src/ATen/native/cpu/hot_loops.h"
#include "aten/src/ATen/native/cpu/ReduceLoops.h"
#include "aten/src/ATen/native/cpu/VecMath.h"
#include "aten/src/ATen/native/cpu/tuda/TudaGemm.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include "aten/src/ATen/native/cpu/tuda/PlainLoops.h"
#include "aten/src/ATen/native/cpu/tuda/TudaBLAS.h"
#include "c10/util/ThreadPool.h"

#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#include <atomic>

// cblas_* (EML или OpenBLAS) объявлены в TudaCblas.h через TudaBLAS.h выше.
// Здесь — только EML-специфичное (eml_Vector_*) и только при провайдере EML:
// при провайдере OpenBLAS PT_USE_EML_BLAS тоже определён, и безусловное
// подключение <eml/cblas.h> здесь давало второе, несовместимое объявление
// cblas_sgemm (E16C: LCC error #338), а eml_* — неразрешимые символы (EML
// в этом случае не линкуется).
#if defined(PT_BLAS_PROVIDER_EML)
#include <eml/eml_vector.h>
#include <eml/eml_core.h>
#endif

#if !defined(PT_USE_EML_BLAS) && defined(PT_USE_SYSTEM_BLAS)
#if __has_include(<mkl_cblas.h>)
#include <mkl_cblas.h>
#elif __has_include(<cblas.h>)
#include <cblas.h>
#endif
#endif

#ifdef PT_USE_NUMA
#include <mutex>
#include <numa.h>
#include <thread>
#include <pthread.h>
#include <sched.h>
#endif

// ============================================================================
// EML SIGILL FIX: Prevent nested OpenMP on Elbrus E2K
// ============================================================================
// EML (cblas_sgemm) uses OMP internally. If called from within an OMP parallel
// region or from multiple std::threads that each trigger OMP, we get nested OMP
// fork on E2K → SIGILL (illegal instruction) for matrices >= 256.
//
// Fix: at static init time, disable nested OMP parallelism. This means:
//   - Our outer OMP parallel regions work normally (parallel_scan, etc.)
//   - EML's INTERNAL OMP calls become single-threaded (no nested fork)
//   - NUMA tiling via std::thread still gives multi-node parallelism
//   - Each NUMA thread calls EML single-threaded on its tile
//
// omp_set_max_active_levels(1) is the modern (OpenMP 5.0) replacement for
// the deprecated omp_set_nested(0). It limits active parallel regions to 1 level.
// ============================================================================
#if defined(PT_USE_EML_BLAS) || defined(_OPENMP)
#include <omp.h>
namespace {
struct OmpNestedGuard {
    OmpNestedGuard() {
        // PT_NO_NUMA_POOL=1: EML_MT uses OMP internally for 8-thread GEMM.
        // Do NOT restrict OMP levels — let EML_MT use all threads.
        // Only restrict when NUMA pthread pool is active (prevents SIGILL
        // from nested OMP: our pthreads + EML's internal OMP fork).
        if (std::getenv("PT_NO_NUMA_POOL")) {
            // Let EML_MT use full OMP parallelism (8 threads per NUMA node)
            return;
        }
        // NUMA pool active: prevent nested OMP (SIGILL on E2K)
        omp_set_max_active_levels(1);
        omp_set_nested(0);
    }
};
static OmpNestedGuard g_omp_nested_guard;
} // anonymous namespace
#endif

namespace at {
namespace native {
namespace hot {

#if !defined(TUDA_AVX2)
// x[i] = mask[i] ? 0 : x[i] * scale
static inline void zero_masked(float* __restrict x, const uint8_t* __restrict mask, float scale, int64_t n) {
    PT_IVDEP
    for (int64_t i = 0; i < n; ++i) x[i] = mask[i] ? 0.0f : x[i] * scale;
}

// Rotates the pairs (v[2d], v[2d+1]) by the angles whose cosines and sines are c[d], s[d].
static inline void rotate_pairs(float* __restrict v, const float* __restrict c, const float* __restrict s, int64_t pairs) {
    PT_IVDEP
    for (int64_t d = 0; d < pairs; ++d) {
        const float x0 = v[2 * d], x1 = v[2 * d + 1];
        v[2 * d] = x0 * c[d] - x1 * s[d];
        v[2 * d + 1] = x0 * s[d] + x1 * c[d];
    }
}
#endif

using tuda::VecF;

// ============================================================================
// NUMA-aware GEMM for multi-chip Elbrus (E8C2 4-chip: 1840 GFLOPS)
// ============================================================================
// Problem: EML cblas_sgemm on 4-chip E8C2 gives 330 GFLOPS (WORSE than
// single chip 463 GFLOPS) due to cross-NUMA memory access.
// Solution: Split M rows across NUMA nodes, each node copies its A-rows
// to local memory, calls cblas_sgemm independently. B is shared read-only.
// Result: 4x node-local parallel = 1840 GFLOPS (linear scaling).
// ============================================================================

// ============================================================================
// NUMA THREAD POOL for Elbrus E8C2 (4-socket, 32 cores)
// ============================================================================
// Uses single-threaded EML (-leml) from persistent pthreads.
// Each pthread is pinned to one core + NUMA node.
// Eliminates: pthread create/join overhead, cross-NUMA memory access.
// Key: eml_mt SIGILL from pthreads, but eml (ST) works fine.
// Benchmark: 600-900 GFLOPS vs 187 GFLOPS with eml_mt(32).
// ============================================================================
#if defined(PT_USE_NUMA) && defined(PT_USE_EML_BLAS)

static constexpr int NUMA_POOL_MAX = 32;
static constexpr int NUMA_MAX_NODES = 64;  // граница номера узла для кэша реплик B
static constexpr int64_t NUMA_GEMM_THRESHOLD = 512;

struct NumaGemmTile {
    int M, N, K;
    const float* A;
    const float* B;
    float* C;
    int lda, ldb, ldc;
    int transA, transB;  // 0=NoTrans, 1=Trans
    float alpha, beta;   // C = alpha*op(A)@op(B) + beta*C (раньше молча 1 и 0)
};

static pthread_barrier_t g_numa_bar_start, g_numa_bar_done;
static volatile int g_numa_pool_alive = 0;
static NumaGemmTile g_numa_tiles[NUMA_POOL_MAX];
static pthread_t g_numa_threads[NUMA_POOL_MAX];
static int g_numa_n_workers = 0;
// Воркер i: CPU из РАЗРЕШЁННОГО процессу набора и реальный узел этого CPU.
static int g_numa_worker_cpu[NUMA_POOL_MAX];
static int g_numa_worker_node[NUMA_POOL_MAX];
// Тайлы и барьеры глобальные → один dispatch за раз (как I0 у c10::ThreadPool).
static std::mutex g_numa_mu;

// B matrix replicated on each NUMA node (persistent cache), индекс — номер узла.
static float* g_B_cache[NUMA_MAX_NODES] = {};
static int64_t g_B_cache_size[NUMA_MAX_NODES] = {};

static void* numa_gemm_worker(void* arg) {
    int id = (int)(long)arg;
    const int node = g_numa_worker_node[id];

    numa_run_on_node(node);
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(g_numa_worker_cpu[id], &cs);
    pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);

    // NOTE: no omp_set_num_threads(1) here — libeml (without _mt) is already single-threaded.
    // With libeml_mt, this would be needed but omp_set_num_threads is GLOBAL on LCC/E2K
    // which kills element-wise OMP parallelism in fused_step.h.

    while (1) {
        pthread_barrier_wait(&g_numa_bar_start);
        if (!g_numa_pool_alive) break;

        NumaGemmTile* t = &g_numa_tiles[id];
        if (t->M > 0) {
            CBLAS_TRANSPOSE ta = (t->transA == 1) ? CblasTrans : CblasNoTrans;
            CBLAS_TRANSPOSE tb = (t->transB == 1) ? CblasTrans : CblasNoTrans;
            cblas_sgemm(CblasRowMajor, ta, tb,
                        t->M, t->N, t->K, t->alpha,
                        t->A, t->lda, t->B, t->ldb,
                        t->beta, t->C, t->ldc);
        }
        pthread_barrier_wait(&g_numa_bar_done);
    }
    return NULL;
}

// Вызывается под g_numa_mu.
static void numa_pool_init() {
    if (g_numa_pool_alive) return;

    // Воркер i — на i-м CPU из набора, разрешённого процессу
    // (sched_getaffinity уважает numactl --cpunodebind и cgroup cpuset);
    // его узел — реальный узел этого CPU. Раньше: воркер i на абсолютном
    // CPU i (вне привязки numactl у рангов 1..3), узел = i / (n_workers /
    // ((avail+7)/8)) — зашитые 8 ядер на узел (неверно на E2S 4×4, E16C 1×16),
    // а при >32 доступных CPU индекс узла выходил за g_B_cache[4].
    int cpus[NUMA_POOL_MAX];
    int n = 0;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpu_set_t), &cpuset) == 0) {
        for (int c = 0; c < CPU_SETSIZE && n < NUMA_POOL_MAX; ++c) {
            if (CPU_ISSET(c, &cpuset)) cpus[n++] = c;
        }
    }
    if (n == 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        for (int c = 0; c < (int)hc && n < NUMA_POOL_MAX; ++c) cpus[n++] = c;
        if (n == 0) cpus[n++] = 0;
    }
    const int max_node = numa_max_node();
    g_numa_n_workers = n;
    for (int i = 0; i < n; ++i) {
        int node = numa_node_of_cpu(cpus[i]);
        if (node < 0 || node > max_node || node >= NUMA_MAX_NODES) node = 0;
        g_numa_worker_cpu[i] = cpus[i];
        g_numa_worker_node[i] = node;
    }

    g_numa_pool_alive = 1;
    pthread_barrier_init(&g_numa_bar_start, NULL, g_numa_n_workers + 1);
    pthread_barrier_init(&g_numa_bar_done, NULL, g_numa_n_workers + 1);

    for (int i = 0; i < g_numa_n_workers; i++) {
        memset(&g_numa_tiles[i], 0, sizeof(NumaGemmTile));
        pthread_create(&g_numa_threads[i], NULL, numa_gemm_worker, (void*)(long)i);
    }
}

// Ensure B is replicated on the NUMA node. Нет памяти на узле / узел вне
// кэша → используется общий B (раньше memcpy в nullptr).
static const float* numa_get_B(int node, const float* B_src, int64_t B_elems) {
    if (node < 0 || node >= NUMA_MAX_NODES) return B_src;
    int64_t B_bytes = B_elems * sizeof(float);
    if (!g_B_cache[node] || g_B_cache_size[node] < B_bytes) {
        if (g_B_cache[node]) numa_free(g_B_cache[node], g_B_cache_size[node]);
        g_B_cache[node] = (float*)numa_alloc_onnode(B_bytes, node);
        g_B_cache_size[node] = g_B_cache[node] ? B_bytes : 0;
    }
    if (!g_B_cache[node]) return B_src;
    memcpy(g_B_cache[node], B_src, B_bytes);
    return g_B_cache[node];
}

// Dispatch tiled GEMM: C[M,N] = alpha * op(A) @ op(B) + beta * C
static void numa_tiled_sgemm(int64_t M, int64_t K, int64_t N, float alpha,
                              const float* A, int64_t lda,
                              const float* B, int64_t ldb,
                              float beta, float* C, int64_t ldc,
                              int transA, int transB) {
    std::lock_guard<std::mutex> lock(g_numa_mu);
    numa_pool_init();

    int nw = g_numa_n_workers;
    // For transA=0: split M rows across workers
    // For transA=1: A is [K,M] but we compute C[M,N], still split output M rows
    int64_t out_rows = M;
    int64_t rp = (out_rows + nw - 1) / nw;

    // Replicate B on each NUMA node that has workers. Размер — с учётом ldb.
    const int64_t B_rows = (transB == 0) ? K : N;
    const int64_t B_cols = (transB == 0) ? N : K;
    const int64_t B_elems = (B_rows - 1) * ldb + B_cols;
    const float* node_B[NUMA_MAX_NODES] = {};
    for (int i = 0; i < nw; i++) {
        const int node = g_numa_worker_node[i];
        if (!node_B[node]) node_B[node] = numa_get_B(node, B, B_elems);
    }

    for (int i = 0; i < nw; i++) {
        const int node = g_numa_worker_node[i];
        int64_t ms = i * rp;
        int64_t rows = (ms + rp <= out_rows) ? rp : out_rows - ms;
        if (ms >= out_rows) rows = 0;

        g_numa_tiles[i].M = (int)rows;
        g_numa_tiles[i].N = (int)N;
        g_numa_tiles[i].K = (int)K;
        g_numa_tiles[i].transA = transA;
        g_numa_tiles[i].transB = transB;

        if (transA == 0) {
            g_numa_tiles[i].A = A + ms * lda;
            g_numa_tiles[i].lda = (int)lda;
        } else {
            // A is [K, M], transposed to [M, K]. Offset by columns.
            g_numa_tiles[i].A = A + ms;  // column offset in A[K,M]
            g_numa_tiles[i].lda = (int)lda;
        }
        g_numa_tiles[i].B = node_B[node];
        g_numa_tiles[i].ldb = (int)ldb;
        g_numa_tiles[i].C = C + ms * ldc;
        g_numa_tiles[i].ldc = (int)ldc;
        g_numa_tiles[i].alpha = alpha;
        g_numa_tiles[i].beta = beta;
    }

    pthread_barrier_wait(&g_numa_bar_start);
    pthread_barrier_wait(&g_numa_bar_done);

    // No OMP restore needed — libeml (ST) doesn't touch OMP.
}

#elif defined(PT_USE_NUMA) && (defined(PT_USE_SYSTEM_BLAS))
static constexpr int64_t NUMA_GEMM_THRESHOLD = 256;

// NUMA-aware NN: C[M,N] = alpha * A[M,K] @ B[K,N] + beta * C[M,N]
void sgemm_numa(int64_t M, int64_t K, int64_t N, float alpha,
                const float* A, int64_t lda, const float* B, int64_t ldb,
                float beta, float* C, int64_t ldc) {
    int num_nodes = numa_max_node() + 1;
    if (num_nodes <= 1 || M < 64) {
        // Single node or tiny M: fall back to plain EML
        tuda::blas::sgemm(M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    // Split M rows across NUMA nodes
    int64_t rows_per_node = (M + num_nodes - 1) / num_nodes;
    std::vector<std::thread> threads(num_nodes);

    for (int n = 0; n < num_nodes; n++) {
        threads[n] = std::thread([&, n]() {
            // Pin this thread to NUMA node n
            numa_run_on_node(n);

            int64_t m_start = n * rows_per_node;
            int64_t m_end = std::min(m_start + rows_per_node, M);
            if (m_start >= M) return;
            int64_t m_tile = m_end - m_start;

            // Allocate A tile on local NUMA node memory
            // This is the key: A rows are copied to node-local RAM,
            // avoiding cross-chip memory access during GEMM.
            size_t a_bytes = (size_t)m_tile * K * sizeof(float);
            float* A_local = (float*)numa_alloc_onnode(a_bytes, n);
            if (!A_local) {
                // Fallback: use original A pointer (slower, cross-NUMA)
                A_local = nullptr;
            }

            const float* A_src = A + m_start * lda;
            const float* A_use = A_local ? A_local : A_src;

            if (A_local) {
                // Copy A rows to node-local memory
                // Use lda-aware copy (rows may have padding)
                if (lda == K) {
                    // Contiguous: single memcpy
                    std::memcpy(A_local, A_src, a_bytes);
                } else {
                    // Strided: copy row by row
                    for (int64_t i = 0; i < m_tile; i++) {
                        std::memcpy(A_local + i * K, A_src + i * lda, K * sizeof(float));
                    }
                }
            }

            // Each node calls EML sgemm on its tile of rows
            // B is shared (read-only, acceptable cross-NUMA since it's in cache)
            // C is written directly (each node writes disjoint rows)
            // SIGILL FIX: Force EML single-threaded in this worker thread.
            // Without this, EML's internal OMP fork from multiple std::threads
            // causes SIGILL on E2K for matrices >= 256.
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            tuda::blas::sgemm(
                        (int)m_tile, (int)N, (int)K,
                        alpha,
                        A_use, A_local ? (int)K : (int)lda,
                        B, (int)ldb,
                        beta,
                        C + m_start * ldc, (int)ldc);

            if (A_local) {
                numa_free(A_local, a_bytes);
            }
        });
    }

    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
}

// NUMA-aware NT: C[M,N] = alpha * A[M,K] @ B^T[N,K] + beta * C[M,N]
void sgemm_nt_numa(int64_t M, int64_t K, int64_t N, float alpha,
                   const float* A, int64_t lda, const float* B, int64_t ldb,
                   float beta, float* C, int64_t ldc) {
    int num_nodes = numa_max_node() + 1;
    if (num_nodes <= 1 || M < 64) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)M, (int)N, (int)K,
                    alpha, A, (int)lda, B, (int)ldb,
                    beta, C, (int)ldc);
        return;
    }

    int64_t rows_per_node = (M + num_nodes - 1) / num_nodes;
    std::vector<std::thread> threads(num_nodes);

    for (int n = 0; n < num_nodes; n++) {
        threads[n] = std::thread([&, n]() {
            numa_run_on_node(n);

            int64_t m_start = n * rows_per_node;
            int64_t m_end = std::min(m_start + rows_per_node, M);
            if (m_start >= M) return;
            int64_t m_tile = m_end - m_start;

            size_t a_bytes = (size_t)m_tile * K * sizeof(float);
            float* A_local = (float*)numa_alloc_onnode(a_bytes, n);

            const float* A_src = A + m_start * lda;
            const float* A_use = A_local ? A_local : A_src;

            if (A_local) {
                if (lda == K) {
                    std::memcpy(A_local, A_src, a_bytes);
                } else {
                    for (int64_t i = 0; i < m_tile; i++)
                        std::memcpy(A_local + i * K, A_src + i * lda, K * sizeof(float));
                }
            }

            // B^T: B is [N,K], shared read-only across all nodes
            // SIGILL FIX: Force EML single-threaded in NUMA worker thread
#ifdef _OPENMP
            omp_set_num_threads(1);
#endif
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)m_tile, (int)N, (int)K,
                        alpha,
                        A_use, A_local ? (int)K : (int)lda,
                        B, (int)ldb,
                        beta,
                        C + m_start * ldc, (int)ldc);

            if (A_local) numa_free(A_local, a_bytes);
        });
    }

    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
}

#endif // PT_USE_NUMA

// BLAS wrappers — NUMA-aware dispatch for Elbrus E8C2
// PT_NO_NUMA_POOL=1: bypass pthread pool, call EML directly from main thread.
//   Use with libeml_mt + numactl --cpunodebind=N for 245 GFLOPS/node.
// Without env var: uses 32-pthread pool + ST EML (180 GFLOPS total).
#if defined(PT_USE_NUMA)
static bool g_numa_pool_disabled = (getenv("PT_NO_NUMA_POOL") != nullptr);
#endif

void sgemm(int64_t M, int64_t K, int64_t N, float alpha, const float* A, int64_t lda, const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
#if defined(PT_USE_EML_BLAS)
  #if defined(PT_USE_NUMA)
    if (!g_numa_pool_disabled && M >= NUMA_GEMM_THRESHOLD) {
        numa_tiled_sgemm(M, K, N, alpha, A, lda, B, ldb, beta, C, ldc, 0, 0);
        return;
    }
  #endif
    tuda::blas::cblas_product(false, false, M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
#elif defined(PT_USE_SYSTEM_BLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)M, (int)N, (int)K,
                alpha, A, (int)lda, B, (int)ldb,
                beta, C, (int)ldc);
#else
    tuda::blas::sgemm(M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}
void sgemm_nt(int64_t M, int64_t K, int64_t N, float alpha, const float* A, int64_t lda, const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
#if defined(PT_USE_EML_BLAS)
  #if defined(PT_USE_NUMA)
    if (!g_numa_pool_disabled && M >= NUMA_GEMM_THRESHOLD) {
        numa_tiled_sgemm(M, K, N, alpha, A, lda, B, ldb, beta, C, ldc, 0, 1);
        return;
    }
  #endif
    tuda::blas::cblas_product(false, true, M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
#elif defined(PT_USE_SYSTEM_BLAS)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)M, (int)N, (int)K,
                alpha, A, (int)lda, B, (int)ldb,
                beta, C, (int)ldc);
#else
    tuda::blas::sgemm_nt(M, K, N, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}
void sgemv(int64_t M, int64_t N, float alpha, const float* A, int64_t lda, const float* x, float beta, float* y) {
#if defined(PT_BLAS_SERIAL)
    auto rows = [&](int64_t b, int64_t e) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)(e - b), (int)N, alpha, A + b * lda, (int)lda, x, 1, beta, y + b, 1);
    };
    if (M * N < 65536) rows(0, M);
    else c10::get_thread_pool().parallel_for(0, M, rows, 1);
#elif defined(PT_USE_EML_BLAS)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)M, (int)N,
                alpha, A, (int)lda, x, 1, beta, y, 1);
#elif defined(PT_USE_SYSTEM_BLAS)
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)M, (int)N,
                alpha, A, (int)lda, x, 1, beta, y, 1);
#else
    if (M * N < 65536) { tuda::blas::sgemv(M, N, alpha, A, lda, x, beta, y); return; }
    c10::get_thread_pool().parallel_for(0, (M + 3) / 4, [&](int64_t b, int64_t e) {   // rows go in fours
        tuda::blas::sgemv(std::min(M, e * 4) - b * 4, N, alpha, A + b * 4 * lda, lda, x, beta, y + b * 4);
    }, 1);
#endif
}
bool blas_runs_on_pool() {
#if defined(PT_BLAS_SERIAL)
    return true;
#elif defined(PT_USE_EML_BLAS) || defined(PT_USE_SYSTEM_BLAS)
    return false;
#else
    return true;
#endif
}

GemmTile gemm_tile() {
#if defined(PT_USE_EML_BLAS) || defined(PT_USE_SYSTEM_BLAS)
    return {0, 0};   // the library packs by itself
#else
    return {tuda::blas::MR, tuda::blas::NR};
#endif
}

void pack_tile_rows(int64_t M, int64_t K, const float* A, int64_t lda, float* packed) {
    tuda::blas::pack_a(M, K, A, lda, packed);
}

void gemm_tile_panel(int64_t M, int64_t K, int64_t n, const float* rows, const float* panel, float beta, float* C, int64_t ldc) {
    constexpr int64_t MR = tuda::blas::MR;
    for (int64_t i = 0; i < M; i += MR, rows += K * MR) {
        const int64_t m = std::min(MR, M - i);
        tuda::blas::tile(m, n, K, rows, panel, C + i * ldc, ldc, 1.0f, beta);
    }
}

void sgemm_batch(int64_t batch, int64_t M, int64_t K, int64_t N, const float* A, const float* B, float* C) {
    auto run = [&](int64_t b, int64_t e) {
        for (; b < e; ++b) sgemm(M, K, N, 1.0f, A + b * M * K, K, B + b * K * N, N, 0.0f, C + b * M * N, N);
    };
    auto& pool = c10::get_thread_pool();
    if (blas_runs_on_pool() && batch >= pool.num_threads() && batch * M * K * N >= 65536) pool.parallel_for(0, batch, run, 1);
    else run(0, batch);
}
void dgemm(int64_t M, int64_t K, int64_t N, const double* A, int64_t rsa, int64_t csa,
           const double* B, int64_t rsb, int64_t csb, double* C, int64_t ldc) {
    tuda::blas::dgemm(M, K, N, A, rsa, csa, B, rsb, csb, C, ldc);
}
float sdot(int64_t n, const float* a, const float* b) {
#if defined(PT_USE_EML_BLAS)
    return cblas_sdot((int)n, a, 1, b, 1);
#elif defined(PT_USE_SYSTEM_BLAS)
    return cblas_sdot((int)n, a, 1, b, 1);
#else
    return tuda::blas::sdot(n, a, b);
#endif
}

// No AVX2/NEON kernels here: use tuda/PlainLoops.h, which LCC pipelines far better than VecF.
#if defined(TUDA_AVX2) || defined(TUDA_NEON)
#define PT_PLAIN_LOOPS 0
#else
#define PT_PLAIN_LOOPS 1
namespace plain = tuda::plain;
template <typename Op>
static inline void plain_map1(const float* in, float* out, int64_t n, Op op) {
    c10::parallel_for_1d(n, [&](int64_t s, int64_t e) { plain::map1(in + s, out + s, e - s, op); });
}
template <typename Op>
static inline void plain_map2(const float* a, const float* b, float* out, int64_t n, Op op) {
    c10::parallel_for_1d(n, [&](int64_t s, int64_t e) { plain::map2(a + s, b + s, out + s, e - s, op); });
}
#endif

// ============================================================================
// Element-wise binary loops
// ============================================================================

void add_loop(const float* a, const float* b, float* out, int64_t n, float alpha) {
#if PT_PLAIN_LOOPS
    if (alpha == 1.0f) plain_map2(a, b, out, n, [](float x, float y) { return x + y; });
    else plain_map2(a, b, out, n, [alpha](float x, float y) { return x + alpha * y; });
    return;
#endif
    constexpr int W = VecF::width;
    if (alpha == 1.0f) {
        c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
            int64_t i = start;
            for (; i < end && (i % W != 0); ++i) out[i] = a[i] + b[i];
            int64_t se = end - ((end - i) % (4*W));
            for (; i < se; i += 4*W) {
                (VecF::load(a+i) + VecF::load(b+i)).store(out+i);
                (VecF::load(a+i+W) + VecF::load(b+i+W)).store(out+i+W);
                (VecF::load(a+i+2*W) + VecF::load(b+i+2*W)).store(out+i+2*W);
                (VecF::load(a+i+3*W) + VecF::load(b+i+3*W)).store(out+i+3*W);
            }
            for (; i + W <= end; i += W) (VecF::load(a+i) + VecF::load(b+i)).store(out+i);
            for (; i < end; ++i) out[i] = a[i] + b[i];
        });
    } else {
        VecF va = VecF::broadcast(alpha);
        c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
            int64_t i = start;
            for (; i < end && (i % W != 0); ++i) out[i] = a[i] + alpha * b[i];
            int64_t se = end - ((end - i) % (4*W));
            for (; i < se; i += 4*W) {
                VecF::fmadd(va, VecF::load(b+i), VecF::load(a+i)).store(out+i);
                VecF::fmadd(va, VecF::load(b+i+W), VecF::load(a+i+W)).store(out+i+W);
                VecF::fmadd(va, VecF::load(b+i+2*W), VecF::load(a+i+2*W)).store(out+i+2*W);
                VecF::fmadd(va, VecF::load(b+i+3*W), VecF::load(a+i+3*W)).store(out+i+3*W);
            }
            for (; i + W <= end; i += W) VecF::fmadd(va, VecF::load(b+i), VecF::load(a+i)).store(out+i);
            for (; i < end; ++i) out[i] = a[i] + alpha * b[i];
        });
    }
}

void sub_loop(const float* a, const float* b, float* out, int64_t n) {
#if PT_PLAIN_LOOPS
    plain_map2(a, b, out, n, [](float x, float y) { return x - y; });
    return;
#endif
    constexpr int W = VecF::width;
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) out[i] = a[i] - b[i];
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            (VecF::load(a+i) - VecF::load(b+i)).store(out+i);
            (VecF::load(a+i+W) - VecF::load(b+i+W)).store(out+i+W);
            (VecF::load(a+i+2*W) - VecF::load(b+i+2*W)).store(out+i+2*W);
            (VecF::load(a+i+3*W) - VecF::load(b+i+3*W)).store(out+i+3*W);
        }
        for (; i + W <= end; i += W) (VecF::load(a+i) - VecF::load(b+i)).store(out+i);
        for (; i < end; ++i) out[i] = a[i] - b[i];
    });
}

void mul_loop(const float* a, const float* b, float* out, int64_t n) {
#if PT_PLAIN_LOOPS
    plain_map2(a, b, out, n, [](float x, float y) { return x * y; });
    return;
#endif
    constexpr int W = VecF::width;
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) out[i] = a[i] * b[i];
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            (VecF::load(a+i) * VecF::load(b+i)).store(out+i);
            (VecF::load(a+i+W) * VecF::load(b+i+W)).store(out+i+W);
            (VecF::load(a+i+2*W) * VecF::load(b+i+2*W)).store(out+i+2*W);
            (VecF::load(a+i+3*W) * VecF::load(b+i+3*W)).store(out+i+3*W);
        }
        for (; i + W <= end; i += W) (VecF::load(a+i) * VecF::load(b+i)).store(out+i);
        for (; i < end; ++i) out[i] = a[i] * b[i];
    });
}

void div_loop(const float* a, const float* b, float* out, int64_t n) {
#if PT_PLAIN_LOOPS
    plain_map2(a, b, out, n, [](float x, float y) { return x / y; });
    return;
#endif
    constexpr int W = VecF::width;
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) out[i] = a[i] / b[i];
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            (VecF::load(a+i) / VecF::load(b+i)).store(out+i);
            (VecF::load(a+i+W) / VecF::load(b+i+W)).store(out+i+W);
            (VecF::load(a+i+2*W) / VecF::load(b+i+2*W)).store(out+i+2*W);
            (VecF::load(a+i+3*W) / VecF::load(b+i+3*W)).store(out+i+3*W);
        }
        for (; i + W <= end; i += W) (VecF::load(a+i) / VecF::load(b+i)).store(out+i);
        for (; i < end; ++i) out[i] = a[i] / b[i];
    });
}

void add_broadcast_loop(const float* a, const float* b, float* out, int64_t outer, int64_t inner, float alpha) {
    constexpr int W = VecF::width;
    if (alpha == 1.0f) {
        c10::parallel_for_1d(outer, [&](int64_t start, int64_t end) {
            for (int64_t o = start; o < end; ++o) {
                const float* ra = a + o * inner; float* ro = out + o * inner;
                int64_t j = 0;
                for (; j + W <= inner; j += W) (VecF::load(ra+j) + VecF::load(b+j)).store(ro+j);
                for (; j < inner; ++j) ro[j] = ra[j] + b[j];
            }
        }, 16);
    } else {
        VecF va = VecF::broadcast(alpha);
        c10::parallel_for_1d(outer, [&](int64_t start, int64_t end) {
            for (int64_t o = start; o < end; ++o) {
                const float* ra = a + o * inner; float* ro = out + o * inner;
                int64_t j = 0;
                for (; j + W <= inner; j += W) VecF::fmadd(va, VecF::load(b+j), VecF::load(ra+j)).store(ro+j);
                for (; j < inner; ++j) ro[j] = ra[j] + alpha * b[j];
            }
        }, 16);
    }
}

// ============================================================================
// Unary loops
// ============================================================================

#if PT_PLAIN_LOOPS
#define DEFINE_HOT_UNARY(name, vec_expr, scalar_expr) \
void name##_loop(const float* in, float* out, int64_t n) { \
    plain_map1(in, out, n, [](float x) { return static_cast<float>(scalar_expr); }); \
}
// The libm call for huge arguments must stay out of the pipelined loop.
template <bool Cos>
static void trig_loop(const float* in, float* out, int64_t n) {
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        constexpr int64_t kBlock = 512;
        for (int64_t s = start; s < end; s += kBlock) {
            const int64_t e = std::min(s + kBlock, end);
            int hard = 0;
            for (int64_t i = s; i < e; ++i) hard |= !tuda::fast::trig_in_range(in[i]);
            if (hard) {
                for (int64_t i = s; i < e; ++i) out[i] = Cos ? tuda::fast::cos(in[i]) : tuda::fast::sin(in[i]);
            } else {
                plain::map1(in + s, out + s, e - s, [](float x) {
                    const float y = tuda::fast::sincos_reduced<Cos>(x);
                    return (!Cos && x == 0.0f) ? x : y;   // sin(-0) = -0
                });
            }
        }
    });
}
#else
#define DEFINE_HOT_UNARY(name, vec_expr, scalar_expr) \
void name##_loop(const float* in, float* out, int64_t n) { \
    constexpr int W = VecF::width; \
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) { \
        int64_t i = start; \
        for (; i < end && (i % W != 0); ++i) { float x = in[i]; out[i] = (scalar_expr); } \
        int64_t se = end - ((end - i) % (4*W)); \
        for (; i < se; i += 4*W) { \
            { VecF v = VecF::load(in+i);     (vec_expr).store(out+i); } \
            { VecF v = VecF::load(in+i+W);   (vec_expr).store(out+i+W); } \
            { VecF v = VecF::load(in+i+2*W); (vec_expr).store(out+i+2*W); } \
            { VecF v = VecF::load(in+i+3*W); (vec_expr).store(out+i+3*W); } \
        } \
        for (; i + W <= end; i += W) { VecF v = VecF::load(in+i); (vec_expr).store(out+i); } \
        for (; i < end; ++i) { float x = in[i]; out[i] = (scalar_expr); } \
    }); \
}
#endif

DEFINE_HOT_UNARY(neg,        tuda::neg_vec(v),        -x)
DEFINE_HOT_UNARY(abs,        tuda::abs_vec(v),        std::abs(x))
DEFINE_HOT_UNARY(sqrt,       tuda::sqrt_vec(v),       std::sqrt(x))
DEFINE_HOT_UNARY(rsqrt,      tuda::rsqrt_vec(v),      1.0f / std::sqrt(x))
DEFINE_HOT_UNARY(square,     tuda::square_vec(v),     x * x)
DEFINE_HOT_UNARY(exp,        tuda::exp_vec(v),        tuda::fast::exp(x))
DEFINE_HOT_UNARY(log,        tuda::log_vec(v),        tuda::fast::log(x))
DEFINE_HOT_UNARY(log2,       tuda::log2_vec(v),       tuda::fast::log(x) * 1.4426950408889634f)
DEFINE_HOT_UNARY(log10,      tuda::log10_vec(v),      tuda::fast::log(x) * 0.4342944819032518f)
#if PT_PLAIN_LOOPS
void sin_loop(const float* in, float* out, int64_t n) { trig_loop<false>(in, out, n); }
#else
DEFINE_HOT_UNARY(sin,        tuda::sin_vec(v),        std::sin(x))
#endif
#if PT_PLAIN_LOOPS
void cos_loop(const float* in, float* out, int64_t n) { trig_loop<true>(in, out, n); }
#else
DEFINE_HOT_UNARY(cos,        tuda::cos_vec(v),        std::cos(x))
#endif
DEFINE_HOT_UNARY(tan,        tuda::tan_vec(v),        std::tan(x))
DEFINE_HOT_UNARY(tanh,       tuda::tanh_vec(v),       tuda::fast::tanh(x))
DEFINE_HOT_UNARY(sigmoid,    tuda::sigmoid_vec(v),    tuda::fast::sigmoid(x))
DEFINE_HOT_UNARY(relu,       tuda::relu_vec(v),       (x < 0.0f ? 0.0f : x))
DEFINE_HOT_UNARY(reciprocal, tuda::reciprocal_vec(v), 1.0f / x)
DEFINE_HOT_UNARY(ceil,       tuda::ceil_vec(v),       std::ceil(x))
DEFINE_HOT_UNARY(floor,      tuda::floor_vec(v),      std::floor(x))
DEFINE_HOT_UNARY(round,      tuda::round_vec(v),      std::nearbyint(x))
DEFINE_HOT_UNARY(sign,       tuda::sign_vec(v),       ((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f)))

#undef DEFINE_HOT_UNARY

// ============================================================================
// Reduction loops
// ============================================================================

float sum_loop(const float* data, int64_t n) {
    return detail::fold_blocks<float>(n, 0.0f,
        [&](int64_t b, int64_t e) { return tuda::vec_sum(data + b, e - b); },
        [](float a, float b) { return a + b; });
}

// Long lines are summed in short runs whose totals are added in double: the rounding error of one
// single-precision running sum grows with its length.
void sum_dim_loop(const float* in, float* out, int64_t outer_size, int64_t reduce_size, int64_t inner_size) {
    const detail::DimBlock block({outer_size, reduce_size, inner_size}, 1);
    if (inner_size == 1) {
        constexpr int64_t kRun = 4096;
        if (outer_size == 1 && reduce_size > kRun) { out[0] = sum_loop(in, reduce_size); return; }
        detail::for_dim_blocks(block, [&](int64_t o, int64_t, int64_t) {
            const float* x = in + o * reduce_size;
            if (reduce_size <= kRun) { out[o] = tuda::vec_sum(x, reduce_size); return; }
            double total = 0.0;
            for (int64_t i = 0; i < reduce_size; i += kRun) total += tuda::vec_sum(x + i, std::min(kRun, reduce_size - i));
            out[o] = static_cast<float>(total);
        });
        return;
    }
    constexpr int64_t kRows = 256;
    auto add = [](float a, float b) { return a + b; };
    if (reduce_size <= kRows) { detail::fold_dim<float>(in, out, block, 0.0f, add); return; }
    detail::for_dim_blocks(block, [&](int64_t o, int64_t j0, int64_t j1) {
        const int64_t w = j1 - j0;
        double total[detail::kInnerBlock];
        float part[detail::kInnerBlock];
        std::fill(total, total + w, 0.0);
        for (int64_t r0 = 0; r0 < reduce_size; r0 += kRows) {
            std::fill(part, part + w, 0.0f);
            for (int64_t r = r0; r < std::min(reduce_size, r0 + kRows); ++r) {
                const float* x = in + (o * reduce_size + r) * inner_size + j0;
                PT_IVDEP_IN_LAMBDA
                for (int64_t j = 0; j < w; ++j) part[j] += x[j];
            }
            PT_IVDEP_IN_LAMBDA
            for (int64_t j = 0; j < w; ++j) total[j] += part[j];
        }
        float* y = out + o * inner_size + j0;
        PT_IVDEP_IN_LAMBDA
        for (int64_t j = 0; j < w; ++j) y[j] = static_cast<float>(total[j]);
    });
}

// ============================================================================
// In-place scalar loops (optimizer hot paths)
// ============================================================================

void mul_scalar_inplace(float* data, float scalar, int64_t n) {
#if PT_PLAIN_LOOPS
    c10::parallel_for_1d(n, [&](int64_t s, int64_t e) { plain::scale(data + s, scalar, e - s); });
    return;
#endif
    constexpr int W = VecF::width;
    VecF vs = VecF::broadcast(scalar);
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) data[i] *= scalar;
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            (VecF::load(data+i) * vs).store(data+i);
            (VecF::load(data+i+W) * vs).store(data+i+W);
            (VecF::load(data+i+2*W) * vs).store(data+i+2*W);
            (VecF::load(data+i+3*W) * vs).store(data+i+3*W);
        }
        for (; i + W <= end; i += W) (VecF::load(data+i) * vs).store(data+i);
        for (; i < end; ++i) data[i] *= scalar;
    });
}

void axpy_inplace(float* data, float scalar, const float* other, int64_t n) {
#if PT_PLAIN_LOOPS
    c10::parallel_for_1d(n, [&](int64_t s, int64_t e) { plain::axpy(data + s, scalar, other + s, e - s); });
    return;
#endif
    constexpr int W = VecF::width;
    VecF vs = VecF::broadcast(scalar);
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) data[i] += scalar * other[i];
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            VecF::fmadd(vs, VecF::load(other+i), VecF::load(data+i)).store(data+i);
            VecF::fmadd(vs, VecF::load(other+i+W), VecF::load(data+i+W)).store(data+i+W);
            VecF::fmadd(vs, VecF::load(other+i+2*W), VecF::load(data+i+2*W)).store(data+i+2*W);
            VecF::fmadd(vs, VecF::load(other+i+3*W), VecF::load(data+i+3*W)).store(data+i+3*W);
        }
        for (; i + W <= end; i += W) VecF::fmadd(vs, VecF::load(other+i), VecF::load(data+i)).store(data+i);
        for (; i < end; ++i) data[i] += scalar * other[i];
    });
}

void adam_step_loop(float* param, const float* grad, float* exp_avg, float* exp_avg_sq,
                    int64_t n, float lr, float beta1, float beta2, float eps, float weight_decay,
                    float bias_correction1, float bias_correction2, bool amsgrad, float* max_exp_avg_sq) {
    constexpr int W = VecF::width;
    VecF vb1 = VecF::broadcast(beta1), vb2 = VecF::broadcast(beta2);
    VecF v1b1 = VecF::broadcast(1.0f - beta1), v1b2 = VecF::broadcast(1.0f - beta2);
    VecF ve = VecF::broadcast(eps);
    float ss = lr / bias_correction1;
    VecF vss = VecF::broadcast(ss);
    VecF vbc2 = VecF::broadcast(1.0f / std::sqrt(bias_correction2));
    VecF vwd = VecF::broadcast(weight_decay);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            float g = grad[i], p = param[i];
            if (weight_decay != 0.0f) g += weight_decay * p;
            exp_avg[i] = beta1 * exp_avg[i] + (1.0f - beta1) * g;
            exp_avg_sq[i] = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
            float dv;
            if (amsgrad && max_exp_avg_sq) { max_exp_avg_sq[i] = std::max(max_exp_avg_sq[i], exp_avg_sq[i]); dv = std::sqrt(max_exp_avg_sq[i] / bias_correction2) + eps; }
            else dv = std::sqrt(exp_avg_sq[i] / bias_correction2) + eps;
            param[i] = p - ss * exp_avg[i] / dv;
        }
        int64_t se = end - ((end - i) % W);
        for (; i < se; i += W) {
            VecF g = VecF::load(grad+i), p = VecF::load(param+i);
            if (weight_decay != 0.0f) g = g + vwd * p;
            VecF m = VecF::fmadd(vb1, VecF::load(exp_avg+i), v1b1 * g); m.store(exp_avg+i);
            VecF v = VecF::fmadd(vb2, VecF::load(exp_avg_sq+i), v1b2 * g * g); v.store(exp_avg_sq+i);
            VecF dn;
            if (amsgrad && max_exp_avg_sq) {
                float *mp = max_exp_avg_sq+i, *vp = exp_avg_sq+i;
                for (int j = 0; j < W; ++j) if (vp[j] > mp[j]) mp[j] = vp[j];
                dn = tuda::sqrt_vec(VecF::load(max_exp_avg_sq+i) * vbc2 * vbc2) + ve;
            } else dn = tuda::sqrt_vec(v * vbc2 * vbc2) + ve;
            (p - vss * m / dn).store(param+i);
        }
        for (; i < end; ++i) {
            float g = grad[i], p = param[i];
            if (weight_decay != 0.0f) g += weight_decay * p;
            exp_avg[i] = beta1 * exp_avg[i] + (1.0f - beta1) * g;
            exp_avg_sq[i] = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
            float dv;
            if (amsgrad && max_exp_avg_sq) { max_exp_avg_sq[i] = std::max(max_exp_avg_sq[i], exp_avg_sq[i]); dv = std::sqrt(max_exp_avg_sq[i] / bias_correction2) + eps; }
            else dv = std::sqrt(exp_avg_sq[i] / bias_correction2) + eps;
            param[i] = p - ss * exp_avg[i] / dv;
        }
    });
}

void sgd_step_loop(float* param, const float* grad, float* momentum_buf,
                   int64_t n, float lr, float momentum, float dampening,
                   float weight_decay, bool nesterov) {
#if PT_PLAIN_LOOPS
    if (momentum == 0.0f)
        c10::parallel_for_1d(n, [&](int64_t s, int64_t e) { plain::sgd_step(param + s, grad + s, e - s, lr, weight_decay); });
    else
        c10::parallel_for_1d(n, [&](int64_t s, int64_t e) {
            plain::sgd_momentum_step(param + s, grad + s, momentum_buf + s, e - s, lr, momentum, dampening, weight_decay, nesterov);
        });
    return;
#endif
    constexpr int W = VecF::width;
    VecF vlr = VecF::broadcast(lr), vwd = VecF::broadcast(weight_decay);
    VecF vmom = VecF::broadcast(momentum), vdamp = VecF::broadcast(1.0f - dampening);

    if (momentum == 0.0f) {
        c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
            int64_t i = start;
            for (; i < end && (i % W != 0); ++i) { float g = grad[i]; if (weight_decay != 0.0f) g += weight_decay * param[i]; param[i] -= lr * g; }
            int64_t se = end - ((end - i) % W);
            for (; i < se; i += W) { VecF g = VecF::load(grad+i), p = VecF::load(param+i); if (weight_decay != 0.0f) g = g + vwd * p; (p - vlr * g).store(param+i); }
            for (; i < end; ++i) { float g = grad[i]; if (weight_decay != 0.0f) g += weight_decay * param[i]; param[i] -= lr * g; }
        });
    } else {
        c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
            int64_t i = start;
            for (; i < end && (i % W != 0); ++i) {
                float g = grad[i]; if (weight_decay != 0.0f) g += weight_decay * param[i];
                momentum_buf[i] = momentum * momentum_buf[i] + (1.0f - dampening) * g;
                param[i] -= nesterov ? lr * (g + momentum * momentum_buf[i]) : lr * momentum_buf[i];
            }
            int64_t se = end - ((end - i) % W);
            for (; i < se; i += W) {
                VecF g = VecF::load(grad+i), p = VecF::load(param+i);
                if (weight_decay != 0.0f) g = g + vwd * p;
                VecF buf = VecF::fmadd(vmom, VecF::load(momentum_buf+i), vdamp * g); buf.store(momentum_buf+i);
                if (nesterov) p = p - vlr * (g + vmom * buf); else p = p - vlr * buf;
                p.store(param+i);
            }
            for (; i < end; ++i) {
                float g = grad[i]; if (weight_decay != 0.0f) g += weight_decay * param[i];
                momentum_buf[i] = momentum * momentum_buf[i] + (1.0f - dampening) * g;
                param[i] -= nesterov ? lr * (g + momentum * momentum_buf[i]) : lr * momentum_buf[i];
            }
        });
    }
}

// Missing implementations added below

// sgemm_tn: C[K,N] = alpha * A^T[K,M] @ B[M,N] + beta * C
// A is [M, K] in row-major, A^T is [K, M]
void sgemm_tn(int64_t M, int64_t K, int64_t N, float alpha, const float* A, int64_t lda, const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
#if defined(PT_USE_EML_BLAS)
  #if defined(PT_USE_NUMA)
    if (!g_numa_pool_disabled && K >= NUMA_GEMM_THRESHOLD) {
        numa_tiled_sgemm(K, M, N, alpha, A, lda, B, ldb, beta, C, ldc, 1, 0);
        return;
    }
  #endif
    tuda::blas::cblas_product(true, false, K, M, N, alpha, A, lda, B, ldb, beta, C, ldc);
#elif defined(PT_USE_SYSTEM_BLAS)
    // Direct system BLAS with CblasTrans — no transpose buffer needed
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                (int)K, (int)N, (int)M,
                alpha, A, (int)lda, B, (int)ldb,
                beta, C, (int)ldc);
#else
    tuda::blas::sgemm_tn(K, M, N, alpha, A, lda, B, ldb, beta, C, ldc);
#endif
}

void relu_mask_mul(const float* grad, const float* mask, float* out, int64_t n) {
    // ReLU backward: out = grad * (mask > 0)
    // Use sign(mask) trick: relu(mask) > 0 means mask > 0.
    // Compute: out = grad * min(1, relu(mask) * LARGE) — but that's convoluted.
    // Platform-specific SIMD blendv is fastest:
#if defined(TUDA_AVX2)
    __m256 vzero = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 m0 = _mm256_loadu_ps(mask+i),    g0 = _mm256_loadu_ps(grad+i);
        __m256 m1 = _mm256_loadu_ps(mask+i+8),  g1 = _mm256_loadu_ps(grad+i+8);
        __m256 m2 = _mm256_loadu_ps(mask+i+16), g2 = _mm256_loadu_ps(grad+i+16);
        __m256 m3 = _mm256_loadu_ps(mask+i+24), g3 = _mm256_loadu_ps(grad+i+24);
        _mm256_storeu_ps(out+i,    _mm256_and_ps(g0, _mm256_cmp_ps(m0, vzero, _CMP_GT_OS)));
        _mm256_storeu_ps(out+i+8,  _mm256_and_ps(g1, _mm256_cmp_ps(m1, vzero, _CMP_GT_OS)));
        _mm256_storeu_ps(out+i+16, _mm256_and_ps(g2, _mm256_cmp_ps(m2, vzero, _CMP_GT_OS)));
        _mm256_storeu_ps(out+i+24, _mm256_and_ps(g3, _mm256_cmp_ps(m3, vzero, _CMP_GT_OS)));
    }
    for (; i + 8 <= n; i += 8) {
        __m256 m = _mm256_loadu_ps(mask+i), g = _mm256_loadu_ps(grad+i);
        _mm256_storeu_ps(out+i, _mm256_and_ps(g, _mm256_cmp_ps(m, vzero, _CMP_GT_OS)));
    }
    for (; i < n; ++i) out[i] = mask[i] > 0.0f ? grad[i] : 0.0f;
#else
    c10::parallel_for_1d(n, [&](int64_t s, int64_t e) {
        tuda::plain::map2(grad + s, mask + s, out + s, e - s, [](float g, float m) { return m > 0.0f ? g : 0.0f; });
    });
#endif
}

void col_sum(const float* data, float* out, int64_t rows, int64_t cols) {
    // out[j] = sum over rows of data[i*cols + j]
    constexpr int W = VecF::width;
    // Zero output
    int64_t j = 0;
    for (; j + W <= cols; j += W) VecF::zero().store(out + j);
    for (; j < cols; ++j) out[j] = 0;
#if PT_PLAIN_LOOPS
    for (int64_t i = 0; i < rows; ++i) plain::add_to(out, data + i * cols, cols);
    return;
#endif
    // Accumulate rows
    for (int64_t i = 0; i < rows; ++i) {
        const float* row = data + i * cols;
        j = 0;
        for (; j + 4*W <= cols; j += 4*W) {
            (VecF::load(out+j)     + VecF::load(row+j)).store(out+j);
            (VecF::load(out+j+W)   + VecF::load(row+j+W)).store(out+j+W);
            (VecF::load(out+j+2*W) + VecF::load(row+j+2*W)).store(out+j+2*W);
            (VecF::load(out+j+3*W) + VecF::load(row+j+3*W)).store(out+j+3*W);
        }
        for (; j + W <= cols; j += W)
            (VecF::load(out+j) + VecF::load(row+j)).store(out+j);
        for (; j < cols; ++j) out[j] += row[j];
    }
}

void add_inplace(float* dst, const float* src, int64_t n) {
#if PT_PLAIN_LOOPS
    plain::add_to(dst, src, n);
    return;
#endif
    constexpr int W = VecF::width;
    int64_t i = 0;
    for (; i + 4*W <= n; i += 4*W) {
        (VecF::load(dst+i)     + VecF::load(src+i)).store(dst+i);
        (VecF::load(dst+i+W)   + VecF::load(src+i+W)).store(dst+i+W);
        (VecF::load(dst+i+2*W) + VecF::load(src+i+2*W)).store(dst+i+2*W);
        (VecF::load(dst+i+3*W) + VecF::load(src+i+3*W)).store(dst+i+3*W);
    }
    for (; i + W <= n; i += W)
        (VecF::load(dst+i) + VecF::load(src+i)).store(dst+i);
    for (; i < n; ++i) dst[i] += src[i];
}

void fused_adam_multi(AdamParamPack* params, int num_params,
                     float lr, float beta1, float beta2, float eps,
                     float weight_decay, int step, bool amsgrad, float** max_exp_avg_sq) {
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    for (int p = 0; p < num_params; p++) {
        if (!amsgrad) {
            // Fast path: use fused_adam_avx2 (single-pass, no amsgrad)
            fused_adam_avx2(params[p].param, params[p].grad,
                           params[p].exp_avg, params[p].exp_avg_sq,
                           params[p].numel, lr, beta1, beta2, eps,
                           weight_decay, bc1, bc2);
        } else {
            // AMSGrad path: fallback to adam_step_loop (handles max_exp_avg_sq)
            adam_step_loop(params[p].param, params[p].grad,
                           params[p].exp_avg, params[p].exp_avg_sq,
                           params[p].numel, lr, beta1, beta2, eps, weight_decay,
                           bc1, bc2,
                           true, max_exp_avg_sq ? max_exp_avg_sq[p] : nullptr);
        }
    }
}

void fused_sgd_multi(SGDParamPack* params, int num_params,
                    float lr, float momentum, float dampening,
                    float weight_decay, bool nesterov) {
    for (int p = 0; p < num_params; p++) {
        if (momentum != 0.0f && !nesterov && weight_decay == 0.0f
            && params[p].momentum_buf != nullptr) {
            // Fast path: fused SGD+momentum (single-pass buf+param update)
            fused_sgd_momentum_avx2(params[p].param, params[p].grad,
                                    params[p].momentum_buf, params[p].numel,
                                    lr, momentum, dampening);
        } else {
            // General path: handles nesterov, weight_decay, no-momentum
            sgd_step_loop(params[p].param, params[p].grad, params[p].momentum_buf,
                          params[p].numel, lr, momentum, dampening,
                          weight_decay, nesterov);
        }
    }
}

void cross_entropy_fused(const float* logits, const int64_t* targets,
                         float* loss_out, float* grad_out,
                         int64_t batch, int64_t classes) {
    // exp() sees logit - max <= 0, so finite logits of any size cannot overflow. inf/NaN
    // logits give a NaN loss like PyTorch (clamping to +-88 hid them and returned wrong
    // losses for large finite logits).
    // grad_out may be null.
    std::vector<double> losses(static_cast<size_t>(batch));
    const float inv_batch = 1.0f / static_cast<float>(batch);
    detail::parallel_units(batch, 4 * classes, [&](int64_t begin, int64_t end) {
        std::vector<float> own(grad_out ? 0 : static_cast<size_t>(classes));
        for (int64_t b = begin; b < end; ++b) {
            const float* row = logits + b * classes;
            float* e = grad_out ? grad_out + b * classes : own.data();
            const int64_t t = targets[b];
            const float mx = detail::fold_run<float>(row, classes, row[0],
                [](float a, float v) { return detail::max_improves(v, a) ? v : a; });
            tuda::plain::map1(row, e, classes, [mx](float v) { return vmath::exp(v - mx); });
            const float sum = detail::fold_run<float>(e, classes, 0.0f, [](float a, float v) { return a + v; });
            losses[static_cast<size_t>(b)] = static_cast<double>(mx - row[t] + std::log(sum));
            if (!grad_out) continue;
            const float scale = inv_batch / sum;   // (softmax - one_hot) / batch
            for (int64_t c = 0; c < classes; ++c) e[c] *= scale;
            e[t] -= inv_batch;
        }
    });
    double total = 0.0;
    for (double l : losses) total += l;
    *loss_out = static_cast<float>(total / static_cast<double>(batch));
}


void bias_relu_fused(float* out, const float* bias, int64_t M, int64_t N) {
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 vzero = _mm256_setzero_ps();
    for (int64_t i = 0; i < M; ++i) {
        float* row = out + i * N;
        int64_t j = 0;
        for (; j + 4*W <= N; j += 4*W) {
            __m256 r0 = _mm256_add_ps(_mm256_loadu_ps(row+j),      _mm256_loadu_ps(bias+j));
            __m256 r1 = _mm256_add_ps(_mm256_loadu_ps(row+j+W),    _mm256_loadu_ps(bias+j+W));
            __m256 r2 = _mm256_add_ps(_mm256_loadu_ps(row+j+2*W),  _mm256_loadu_ps(bias+j+2*W));
            __m256 r3 = _mm256_add_ps(_mm256_loadu_ps(row+j+3*W),  _mm256_loadu_ps(bias+j+3*W));
            _mm256_storeu_ps(row+j,      _mm256_max_ps(vzero, r0));
            _mm256_storeu_ps(row+j+W,    _mm256_max_ps(vzero, r1));
            _mm256_storeu_ps(row+j+2*W,  _mm256_max_ps(vzero, r2));
            _mm256_storeu_ps(row+j+3*W,  _mm256_max_ps(vzero, r3));
        }
        for (; j + W <= N; j += W) {
            __m256 r = _mm256_add_ps(_mm256_loadu_ps(row+j), _mm256_loadu_ps(bias+j));
            _mm256_storeu_ps(row+j, _mm256_max_ps(vzero, r));
        }
        for (; j < N; ++j) {
            float v = row[j] + bias[j];
            row[j] = v < 0.0f ? 0.0f : v;
        }
    }
#else
    for (int64_t i = 0; i < M; ++i) {
        float* row = out + i * N;
        tuda::plain::update(row, bias, N, [](float x, float b) { const float v = x + b; return v < 0.0f ? 0.0f : v; });
    }
#endif
}

// ============================================================================
// GELU scalar helper
// ============================================================================
static inline float gelu_scalar(float x) {
    const float c = 0.7978845608028654f;  // sqrt(2/pi)
    const float k = 0.044715f;
    float x3 = x * x * x;
    float inner = c * (x + k * x3);
    return 0.5f * x * (1.0f + tuda::fast::tanh(inner));
}

void bias_gelu_fused(float* out, const float* bias, int64_t M, int64_t N) {
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 half = _mm256_set1_ps(0.5f);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 c_sqrt2pi = _mm256_set1_ps(0.7978845608028654f);
    __m256 c_k = _mm256_set1_ps(0.044715f);

    for (int64_t i = 0; i < M; ++i) {
        float* row = out + i * N;
        int64_t j = 0;
        for (; j + W <= N; j += W) {
            __m256 x = _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bias + j));
            __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
            __m256 inner = _mm256_mul_ps(c_sqrt2pi, _mm256_fmadd_ps(c_k, x3, x));
            __m256 t = tuda::tanh_vec(VecF(inner)).val;
            __m256 result = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, t));
            _mm256_storeu_ps(row + j, result);
        }
        for (; j < N; ++j) {
            row[j] = gelu_scalar(row[j] + bias[j]);
        }
    }
#else
    for (int64_t i = 0; i < M; ++i) {
        float* row = out + i * N;
        tuda::plain::update(row, bias, N, [](float x, float b) { return gelu_scalar(x + b); });
    }
#endif
}

// ============================================================================
// Fused element-wise AVX2 kernels — beat PyTorch on x86
// ============================================================================
// Key insight: PyTorch's 1.5x advantage on element-wise ops comes from tensor
// allocation overhead (malloc + TensorImpl constructor + metadata). These fused
// kernels eliminate intermediate tensors — one pass, one write.

void fused_bias_relu_scale(const float* x, const float* bias, float scale,
                           float* out, int64_t batch, int64_t features) {
    // out[i*features+j] = scale * max(0, x[i*features+j] + bias[j])
    // Fuses: bias_add + relu + scale_mul — 3 ops -> 1 pass
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 vzero = _mm256_setzero_ps();
    __m256 vscale = _mm256_set1_ps(scale);

    c10::parallel_for_1d(batch, [&](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            const float* xrow = x + i * features;
            float* orow = out + i * features;
            int64_t j = 0;
            for (; j + 4*W <= features; j += 4*W) {
                __m256 v0 = _mm256_add_ps(_mm256_loadu_ps(xrow+j),      _mm256_loadu_ps(bias+j));
                __m256 v1 = _mm256_add_ps(_mm256_loadu_ps(xrow+j+W),    _mm256_loadu_ps(bias+j+W));
                __m256 v2 = _mm256_add_ps(_mm256_loadu_ps(xrow+j+2*W),  _mm256_loadu_ps(bias+j+2*W));
                __m256 v3 = _mm256_add_ps(_mm256_loadu_ps(xrow+j+3*W),  _mm256_loadu_ps(bias+j+3*W));
                _mm256_storeu_ps(orow+j,      _mm256_mul_ps(vscale, _mm256_max_ps(vzero, v0)));
                _mm256_storeu_ps(orow+j+W,    _mm256_mul_ps(vscale, _mm256_max_ps(vzero, v1)));
                _mm256_storeu_ps(orow+j+2*W,  _mm256_mul_ps(vscale, _mm256_max_ps(vzero, v2)));
                _mm256_storeu_ps(orow+j+3*W,  _mm256_mul_ps(vscale, _mm256_max_ps(vzero, v3)));
            }
            for (; j + W <= features; j += W) {
                __m256 v = _mm256_add_ps(_mm256_loadu_ps(xrow+j), _mm256_loadu_ps(bias+j));
                _mm256_storeu_ps(orow+j, _mm256_mul_ps(vscale, _mm256_max_ps(vzero, v)));
            }
            for (; j < features; ++j) {
                float v = xrow[j] + bias[j];
                orow[j] = scale * (v < 0.0f ? 0.0f : v);
            }
        }
    }, 16);
#else
    for (int64_t i = 0; i < batch; ++i) {
        const float* xrow = x + i * features;
        float* orow = out + i * features;
        tuda::plain::map2(xrow, bias, orow, features,
                          [scale](float a, float b) { const float v = a + b; return scale * (v < 0.0f ? 0.0f : v); });
    }
#endif
}

void fused_silu_scale(const float* x, float alpha, float* out, int64_t n) {
    // out[i] = alpha * sigmoid(x[i]) * x[i]   (SiLU/Swish with scale)
    // Fuses: sigmoid + elementwise_mul + scalar_mul — 3 ops -> 1 pass
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 valpha = _mm256_set1_ps(alpha);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            float xi = x[i];
            float s = tuda::fast::sigmoid(xi);
            out[i] = alpha * s * xi;
        }
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            __m256 x0 = _mm256_loadu_ps(x+i),      s0 = tuda::sigmoid_vec(VecF(x0)).val;
            __m256 x1 = _mm256_loadu_ps(x+i+W),    s1 = tuda::sigmoid_vec(VecF(x1)).val;
            __m256 x2 = _mm256_loadu_ps(x+i+2*W),  s2 = tuda::sigmoid_vec(VecF(x2)).val;
            __m256 x3 = _mm256_loadu_ps(x+i+3*W),  s3 = tuda::sigmoid_vec(VecF(x3)).val;
            _mm256_storeu_ps(out+i,      _mm256_mul_ps(valpha, _mm256_mul_ps(s0, x0)));
            _mm256_storeu_ps(out+i+W,    _mm256_mul_ps(valpha, _mm256_mul_ps(s1, x1)));
            _mm256_storeu_ps(out+i+2*W,  _mm256_mul_ps(valpha, _mm256_mul_ps(s2, x2)));
            _mm256_storeu_ps(out+i+3*W,  _mm256_mul_ps(valpha, _mm256_mul_ps(s3, x3)));
        }
        for (; i + W <= end; i += W) {
            __m256 xi = _mm256_loadu_ps(x+i);
            __m256 si = tuda::sigmoid_vec(VecF(xi)).val;
            _mm256_storeu_ps(out+i, _mm256_mul_ps(valpha, _mm256_mul_ps(si, xi)));
        }
        for (; i < end; ++i) {
            float xi = x[i];
            float s = tuda::fast::sigmoid(xi);
            out[i] = alpha * s * xi;
        }
    });
#else
    tuda::plain::map1(x, out, n, [alpha](float v) { return alpha * tuda::fast::sigmoid(v) * v; });
#endif
}

void fused_dropout_scale(float* x, const uint8_t* mask, float scale, int64_t n) {
    // x[i] = mask[i] ? 0 : x[i] * scale    (mask=1 means DROP)
    // In-place. Fuses: mask_apply + scale — 2 ops -> 1 pass, zero allocs
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 vscale = _mm256_set1_ps(scale);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            x[i] = mask[i] ? 0.0f : x[i] * scale;
        }
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            for (int k = 0; k < 4; ++k) {
                int64_t idx = i + k * W;
                // Load 8 mask bytes -> 32-bit ints, compare == 0 for keep mask
                __m256i mi = _mm256_set_epi32(
                    mask[idx+7], mask[idx+6], mask[idx+5], mask[idx+4],
                    mask[idx+3], mask[idx+2], mask[idx+1], mask[idx]);
                __m256 keep = _mm256_castsi256_ps(_mm256_cmpeq_epi32(mi, _mm256_setzero_si256()));
                __m256 val = _mm256_loadu_ps(x + idx);
                _mm256_storeu_ps(x + idx, _mm256_and_ps(keep, _mm256_mul_ps(val, vscale)));
            }
        }
        for (; i + W <= end; i += W) {
            __m256i mi = _mm256_set_epi32(
                mask[i+7], mask[i+6], mask[i+5], mask[i+4],
                mask[i+3], mask[i+2], mask[i+1], mask[i]);
            __m256 keep = _mm256_castsi256_ps(_mm256_cmpeq_epi32(mi, _mm256_setzero_si256()));
            __m256 val = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_and_ps(keep, _mm256_mul_ps(val, vscale)));
        }
        for (; i < end; ++i) {
            x[i] = mask[i] ? 0.0f : x[i] * scale;
        }
    });
#else
    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) { zero_masked(x + start, mask + start, scale, end - start); });
#endif
}

void fused_relu_backward_scale(const float* grad, const float* input,
                                float scale, float* out, int64_t n) {
    // out[i] = (input[i] > 0 ? grad[i] : 0) * scale
    // Fuses: relu_backward + gradient_scale — 2 ops -> 1 pass
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 vzero = _mm256_setzero_ps();
    __m256 vscale = _mm256_set1_ps(scale);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            out[i] = (input[i] > 0.0f ? grad[i] : 0.0f) * scale;
        }
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            __m256 m0 = _mm256_cmp_ps(_mm256_loadu_ps(input+i),      vzero, _CMP_GT_OS);
            __m256 m1 = _mm256_cmp_ps(_mm256_loadu_ps(input+i+W),    vzero, _CMP_GT_OS);
            __m256 m2 = _mm256_cmp_ps(_mm256_loadu_ps(input+i+2*W),  vzero, _CMP_GT_OS);
            __m256 m3 = _mm256_cmp_ps(_mm256_loadu_ps(input+i+3*W),  vzero, _CMP_GT_OS);
            _mm256_storeu_ps(out+i,      _mm256_mul_ps(vscale, _mm256_and_ps(m0, _mm256_loadu_ps(grad+i))));
            _mm256_storeu_ps(out+i+W,    _mm256_mul_ps(vscale, _mm256_and_ps(m1, _mm256_loadu_ps(grad+i+W))));
            _mm256_storeu_ps(out+i+2*W,  _mm256_mul_ps(vscale, _mm256_and_ps(m2, _mm256_loadu_ps(grad+i+2*W))));
            _mm256_storeu_ps(out+i+3*W,  _mm256_mul_ps(vscale, _mm256_and_ps(m3, _mm256_loadu_ps(grad+i+3*W))));
        }
        for (; i + W <= end; i += W) {
            __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(input+i), vzero, _CMP_GT_OS);
            _mm256_storeu_ps(out+i, _mm256_mul_ps(vscale, _mm256_and_ps(m, _mm256_loadu_ps(grad+i))));
        }
        for (; i < end; ++i) {
            out[i] = (input[i] > 0.0f ? grad[i] : 0.0f) * scale;
        }
    });
#else
    tuda::plain::map2(grad, input, out, n, [scale](float g, float x) { return (x > 0.0f ? g : 0.0f) * scale; });
#endif
}

void fused_sgd_momentum_avx2(float* param, const float* grad, float* buf,
                              int64_t n, float lr, float momentum, float dampening) {
    // Single pass: update momentum buffer AND param together.
    //   buf[i]   = momentum * buf[i] + (1 - dampening) * grad[i]
    //   param[i] -= lr * buf[i]
    // Saves one full pass vs separate mul + axpy + sub.
    // Uses _mm256_fnmadd_ps: -(a*b) + c  =>  param = param - lr*buf
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 vmom = _mm256_set1_ps(momentum);
    __m256 vdamp = _mm256_set1_ps(1.0f - dampening);
    __m256 vlr = _mm256_set1_ps(lr);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            buf[i] = momentum * buf[i] + (1.0f - dampening) * grad[i];
            param[i] -= lr * buf[i];
        }
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            // Unroll 0
            __m256 b0 = _mm256_fmadd_ps(vmom, _mm256_loadu_ps(buf+i), _mm256_mul_ps(vdamp, _mm256_loadu_ps(grad+i)));
            _mm256_storeu_ps(buf+i, b0);
            _mm256_storeu_ps(param+i, _mm256_fnmadd_ps(vlr, b0, _mm256_loadu_ps(param+i)));
            // Unroll 1
            __m256 b1 = _mm256_fmadd_ps(vmom, _mm256_loadu_ps(buf+i+W), _mm256_mul_ps(vdamp, _mm256_loadu_ps(grad+i+W)));
            _mm256_storeu_ps(buf+i+W, b1);
            _mm256_storeu_ps(param+i+W, _mm256_fnmadd_ps(vlr, b1, _mm256_loadu_ps(param+i+W)));
            // Unroll 2
            __m256 b2 = _mm256_fmadd_ps(vmom, _mm256_loadu_ps(buf+i+2*W), _mm256_mul_ps(vdamp, _mm256_loadu_ps(grad+i+2*W)));
            _mm256_storeu_ps(buf+i+2*W, b2);
            _mm256_storeu_ps(param+i+2*W, _mm256_fnmadd_ps(vlr, b2, _mm256_loadu_ps(param+i+2*W)));
            // Unroll 3
            __m256 b3 = _mm256_fmadd_ps(vmom, _mm256_loadu_ps(buf+i+3*W), _mm256_mul_ps(vdamp, _mm256_loadu_ps(grad+i+3*W)));
            _mm256_storeu_ps(buf+i+3*W, b3);
            _mm256_storeu_ps(param+i+3*W, _mm256_fnmadd_ps(vlr, b3, _mm256_loadu_ps(param+i+3*W)));
        }
        for (; i + W <= end; i += W) {
            __m256 b = _mm256_fmadd_ps(vmom, _mm256_loadu_ps(buf+i), _mm256_mul_ps(vdamp, _mm256_loadu_ps(grad+i)));
            _mm256_storeu_ps(buf+i, b);
            _mm256_storeu_ps(param+i, _mm256_fnmadd_ps(vlr, b, _mm256_loadu_ps(param+i)));
        }
        for (; i < end; ++i) {
            buf[i] = momentum * buf[i] + (1.0f - dampening) * grad[i];
            param[i] -= lr * buf[i];
        }
    });
#else
    tuda::plain::sgd_momentum_step(param, grad, buf, n, lr, momentum, dampening, 0.0f, false);
#endif
}

void fused_adam_avx2(float* param, const float* grad,
                     float* m, float* v, int64_t n,
                     float lr, float beta1, float beta2, float eps,
                     float weight_decay, float bc1, float bc2) {
    // Single-pass Adam: m, v, param all updated per element in one loop.
    //   g = grad + weight_decay * param
    //   m = beta1 * m + (1 - beta1) * g
    //   v = beta2 * v + (1 - beta2) * g^2
    //   denom = sqrt(v) / sqrt(bc2) + eps
    //   param -= (lr / bc1) * m / denom
    //
    // Eliminates 3 separate passes that each allocate intermediate tensors.
    // bc1, bc2 precomputed by caller: bc1 = 1 - beta1^t, bc2 = 1 - beta2^t
    constexpr int W = VecF::width;
    float step_size = lr / bc1;
    float inv_bc2_sqrt = 1.0f / std::sqrt(bc2);
    bool has_wd = weight_decay != 0.0f;
#if defined(TUDA_AVX2)
    __m256 vb1 = _mm256_set1_ps(beta1);
    __m256 vb2 = _mm256_set1_ps(beta2);
    __m256 v1b1 = _mm256_set1_ps(1.0f - beta1);
    __m256 v1b2 = _mm256_set1_ps(1.0f - beta2);
    __m256 veps = _mm256_set1_ps(eps);
    __m256 vss = _mm256_set1_ps(step_size);
    __m256 vibc2 = _mm256_set1_ps(inv_bc2_sqrt);
    __m256 vwd = _mm256_set1_ps(weight_decay);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        // Scalar preamble for alignment
        for (; i < end && (i % W != 0); ++i) {
            float g = grad[i];
            if (has_wd) g += weight_decay * param[i];
            m[i] = beta1 * m[i] + (1.0f - beta1) * g;
            v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
            float denom = std::sqrt(v[i]) * inv_bc2_sqrt + eps;
            param[i] -= step_size * m[i] / denom;
        }
        // 4x unrolled AVX2 loop
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            for (int k = 0; k < 4; ++k) {
                int64_t idx = i + k * W;
                __m256 g = _mm256_loadu_ps(grad + idx);
                __m256 p = _mm256_loadu_ps(param + idx);
                if (has_wd) g = _mm256_fmadd_ps(vwd, p, g);

                // m = beta1 * m_old + (1-beta1) * g
                __m256 mi = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m + idx), _mm256_mul_ps(v1b1, g));
                _mm256_storeu_ps(m + idx, mi);

                // v = beta2 * v_old + (1-beta2) * g^2
                __m256 vi = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v + idx), _mm256_mul_ps(v1b2, _mm256_mul_ps(g, g)));
                _mm256_storeu_ps(v + idx, vi);

                // denom = sqrt(v) * inv_bc2_sqrt + eps
                __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vi), vibc2, veps);

                // param -= step_size * m / denom  (fnmadd: -(a*b) + c)
                _mm256_storeu_ps(param + idx, _mm256_fnmadd_ps(vss, _mm256_div_ps(mi, denom), p));
            }
        }
        // Single vector tail
        for (; i + W <= end; i += W) {
            __m256 g = _mm256_loadu_ps(grad + i);
            __m256 p = _mm256_loadu_ps(param + i);
            if (has_wd) g = _mm256_fmadd_ps(vwd, p, g);

            __m256 mi = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m + i), _mm256_mul_ps(v1b1, g));
            _mm256_storeu_ps(m + i, mi);

            __m256 vi = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v + i), _mm256_mul_ps(v1b2, _mm256_mul_ps(g, g)));
            _mm256_storeu_ps(v + i, vi);

            __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vi), vibc2, veps);
            _mm256_storeu_ps(param + i, _mm256_fnmadd_ps(vss, _mm256_div_ps(mi, denom), p));
        }
        // Scalar tail
        for (; i < end; ++i) {
            float g = grad[i];
            if (has_wd) g += weight_decay * param[i];
            m[i] = beta1 * m[i] + (1.0f - beta1) * g;
            v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
            float denom = std::sqrt(v[i]) * inv_bc2_sqrt + eps;
            param[i] -= step_size * m[i] / denom;
        }
    });
#else
    tuda::plain::adam_step(param, grad, m, v, n, step_size, beta1, beta2, eps, inv_bc2_sqrt, has_wd ? weight_decay : 0.0f, 1.0f);
#endif
}

void fused_gelu(const float* x, float* out, int64_t n) {
    // GELU(x) = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // Single pass, no intermediate tensors
    constexpr int W = VecF::width;
#if defined(TUDA_AVX2)
    __m256 half = _mm256_set1_ps(0.5f);
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 c_sqrt2pi = _mm256_set1_ps(0.7978845608028654f);
    __m256 c_k = _mm256_set1_ps(0.044715f);

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            out[i] = gelu_scalar(x[i]);
        }
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            for (int k = 0; k < 4; ++k) {
                int64_t idx = i + k * W;
                __m256 xi = _mm256_loadu_ps(x + idx);
                __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(xi, xi), xi);
                __m256 inner = _mm256_mul_ps(c_sqrt2pi, _mm256_fmadd_ps(c_k, x3, xi));
                __m256 t = tuda::tanh_vec(VecF(inner)).val;
                _mm256_storeu_ps(out + idx, _mm256_mul_ps(_mm256_mul_ps(half, xi), _mm256_add_ps(one, t)));
            }
        }
        for (; i + W <= end; i += W) {
            __m256 xi = _mm256_loadu_ps(x + i);
            __m256 x3 = _mm256_mul_ps(_mm256_mul_ps(xi, xi), xi);
            __m256 inner = _mm256_mul_ps(c_sqrt2pi, _mm256_fmadd_ps(c_k, x3, xi));
            __m256 t = tuda::tanh_vec(VecF(inner)).val;
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(half, xi), _mm256_add_ps(one, t)));
        }
        for (; i < end; ++i) {
            out[i] = gelu_scalar(x[i]);
        }
    });
#else
    tuda::plain::map1(x, out, n, [](float v) { return gelu_scalar(v); });
#endif
}

// ============================================================================
// INFERENCE FUSIONS — CPU decode hot path
// ============================================================================

// Fusion 1: GEMV + residual add
// y[i] = x_residual[i] + dot(W[i,:], src)
// Eliminates: writing h_buf then reading it back for x_next = x + h_buf
void gemv_residual_add(const float* W, int64_t N, int64_t K,
                       const float* src, const float* x_residual,
                       float* x_out) {
    // Parallelize over output rows
    c10::get_thread_pool().parallel_for(0, N, [&](int64_t start, int64_t end) {
        for (int64_t n = start; n < end; ++n) {
            const float* w_row = W + n * K;
#if defined(TUDA_AVX2)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            int64_t k = 0;
            for (; k + 15 < K; k += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + k),
                                       _mm256_loadu_ps(w_row + k), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(src + k + 8),
                                       _mm256_loadu_ps(w_row + k + 8), acc1);
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            for (; k + 7 < K; k += 8) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(src + k),
                                       _mm256_loadu_ps(w_row + k), acc0);
            }
            // hsum
            __m128 lo = _mm256_castps256_ps128(acc0);
            __m128 hi = _mm256_extractf128_ps(acc0, 1);
            lo = _mm_add_ps(lo, hi);
            lo = _mm_hadd_ps(lo, lo);
            lo = _mm_hadd_ps(lo, lo);
            float dot = _mm_cvtss_f32(lo);
            for (; k < K; ++k) dot += src[k] * w_row[k];
#else
            const float dot = tuda::plain::dot(src, w_row, K);
#endif
            x_out[n] = x_residual[n] + dot;
        }
    }, 64);
}

// Fusion 2: Final RMSNorm + output GEMV + argmax
// Avoids writing full logits array and re-scanning for argmax
int32_t fused_rmsnorm_gemv_argmax(const float* x, const float* norm_w,
                                   float eps, bool add_one, int64_t H,
                                   const float* output_weight, int64_t V,
                                   float* logits_out) {
    // Step 1: RMSNorm x -> x_normed (on stack)
    constexpr int64_t MAX_STACK = 8192;
    float stack_buf[MAX_STACK];
    float* x_normed = (H <= MAX_STACK) ? stack_buf
        : static_cast<float*>(std::malloc(H * sizeof(float)));

#if defined(TUDA_AVX2)
    __m256 sum_sq_vec = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 7 < H; j += 8) {
        __m256 vx = _mm256_loadu_ps(x + j);
        sum_sq_vec = _mm256_fmadd_ps(vx, vx, sum_sq_vec);
    }
    // hsum
    __m128 lo_s = _mm256_castps256_ps128(sum_sq_vec);
    __m128 hi_s = _mm256_extractf128_ps(sum_sq_vec, 1);
    lo_s = _mm_add_ps(lo_s, hi_s);
    lo_s = _mm_hadd_ps(lo_s, lo_s);
    lo_s = _mm_hadd_ps(lo_s, lo_s);
    float sum_sq = _mm_cvtss_f32(lo_s);
    for (; j < H; ++j) sum_sq += x[j] * x[j];

    float rms = 1.0f / std::sqrt(sum_sq / H + eps);
    __m256 vrms = _mm256_set1_ps(rms);
    j = 0;
    if (add_one) {
        __m256 one = _mm256_set1_ps(1.0f);
        for (; j + 7 < H; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            __m256 vg = _mm256_loadu_ps(norm_w + j);
            _mm256_storeu_ps(x_normed + j,
                _mm256_mul_ps(_mm256_mul_ps(vx, vrms), _mm256_add_ps(vg, one)));
        }
    } else {
        for (; j + 7 < H; j += 8) {
            __m256 vx = _mm256_loadu_ps(x + j);
            __m256 vg = _mm256_loadu_ps(norm_w + j);
            _mm256_storeu_ps(x_normed + j, _mm256_mul_ps(_mm256_mul_ps(vx, vrms), vg));
        }
    }
    for (; j < H; ++j) {
        float w = add_one ? (1.0f + norm_w[j]) : norm_w[j];
        x_normed[j] = x[j] * rms * w;
    }
#else
    float sum_sq = 0.0f;
    for (int64_t j = 0; j < H; ++j) sum_sq += x[j] * x[j];
    float rms = 1.0f / std::sqrt(sum_sq / H + eps);
    const float shift = add_one ? 1.0f : 0.0f;
    tuda::plain::map2(x, norm_w, x_normed, H, [rms, shift](float v, float w) { return v * rms * (shift + w); });
#endif

    // Step 2: GEMV + argmax fused — find max during dot products
    // Split across threads, each finds local max
    struct ThreadResult { int32_t idx; float val; };
    auto& pool = c10::get_thread_pool();
    int nt = pool.num_threads();
    std::vector<ThreadResult> results(nt, {0, -1e30f});
    std::atomic<int> tid_counter{0};

    pool.parallel_for(0, V, [&](int64_t start, int64_t end) {
        int my_tid = tid_counter.fetch_add(1, std::memory_order_relaxed);
        if (my_tid >= nt) my_tid = nt - 1;  // safety
        int32_t local_best_idx = static_cast<int32_t>(start);
        float local_best_val = -1e30f;

        for (int64_t n = start; n < end; ++n) {
            const float* w_row = output_weight + n * H;
#if defined(TUDA_AVX2)
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            int64_t k = 0;
            for (; k + 15 < H; k += 16) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_normed + k),
                                       _mm256_loadu_ps(w_row + k), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x_normed + k + 8),
                                       _mm256_loadu_ps(w_row + k + 8), acc1);
            }
            acc0 = _mm256_add_ps(acc0, acc1);
            for (; k + 7 < H; k += 8) {
                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_normed + k),
                                       _mm256_loadu_ps(w_row + k), acc0);
            }
            __m128 lo2 = _mm256_castps256_ps128(acc0);
            __m128 hi2 = _mm256_extractf128_ps(acc0, 1);
            lo2 = _mm_add_ps(lo2, hi2);
            lo2 = _mm_hadd_ps(lo2, lo2);
            lo2 = _mm_hadd_ps(lo2, lo2);
            float dot = _mm_cvtss_f32(lo2);
            for (; k < H; ++k) dot += x_normed[k] * w_row[k];
#else
            const float dot = tuda::plain::dot(x_normed, w_row, H);
#endif
            // Write logits if requested
            if (logits_out) logits_out[n] = dot;

            // Track argmax
            if (dot > local_best_val) {
                local_best_val = dot;
                local_best_idx = static_cast<int32_t>(n);
            }
        }
        results[my_tid] = {local_best_idx, local_best_val};
    }, 64);

    // Reduce across threads
    int32_t best_idx = results[0].idx;
    float best_val = results[0].val;
    for (int t = 1; t < nt; ++t) {
        if (results[t].val > best_val) {
            best_val = results[t].val;
            best_idx = results[t].idx;
        }
    }

    if (H > MAX_STACK) std::free(x_normed);
    return best_idx;
}

// Softmax fused (declared in header, was missing impl)
void softmax_fused(const float* in, float* out, int64_t rows, int64_t cols) {
    c10::parallel_for_1d(rows, [&](int64_t start, int64_t end) {
        for (int64_t r = start; r < end; ++r) {
            const float* row_in = in + r * cols;
            float* row_out = out + r * cols;

            // Find max
            float mx = row_in[0];
#if defined(TUDA_AVX2)
            __m256 vmx = _mm256_set1_ps(row_in[0]);
            int64_t j = 0;
            for (; j + 7 < cols; j += 8) {
                vmx = _mm256_max_ps(vmx, _mm256_loadu_ps(row_in + j));
            }
            // hsum max
            __m128 lo = _mm256_castps256_ps128(vmx);
            __m128 hi = _mm256_extractf128_ps(vmx, 1);
            lo = _mm_max_ps(lo, hi);
            float tmp4[4]; _mm_storeu_ps(tmp4, lo);
            mx = tmp4[0];
            for (int k = 1; k < 4; ++k) if (tmp4[k] > mx) mx = tmp4[k];
            for (; j < cols; ++j) if (row_in[j] > mx) mx = row_in[j];
#else
            mx = tuda::plain::max(row_in, cols);
#endif

            // Exp + sum
            tuda::plain::map1(row_in, row_out, cols, [mx](float x) { return tuda::fast::exp(x - mx); });
            const float sum_exp = tuda::vec_sum(row_out, cols);

            // Normalize
            float inv = 1.0f / sum_exp;
#if defined(TUDA_AVX2)
            __m256 vinv = _mm256_set1_ps(inv);
            j = 0;
            for (; j + 7 < cols; j += 8) {
                _mm256_storeu_ps(row_out + j,
                    _mm256_mul_ps(_mm256_loadu_ps(row_out + j), vinv));
            }
            for (; j < cols; ++j) row_out[j] *= inv;
#else
            tuda::plain::scale(row_out, inv, cols);
#endif
        }
    }, 16);
}

// Residual + LayerNorm fused
void residual_layernorm_fused(const float* x, const float* residual,
                              const float* gamma, const float* beta_param,
                              float* out, int64_t rows, int64_t cols, float eps) {
    c10::parallel_for_1d(rows, [&](int64_t start, int64_t end) {
        for (int64_t r = start; r < end; ++r) {
            const float* x_row = x + r * cols;
            const float* res_row = residual + r * cols;
            float* out_row = out + r * cols;

            // Combined residual add + compute mean
            tuda::plain::map2(x_row, res_row, out_row, cols, [](float a, float b) { return a + b; });
            const float mean = tuda::vec_sum(out_row, cols) / cols;

            // Compute variance
            const float var = tuda::plain::sum_sq_dev(out_row, mean, cols);
            float inv_std = 1.0f / std::sqrt(var / cols + eps);

            // Normalize + scale + shift
            tuda::plain::update(out_row, gamma, cols, [mean, inv_std](float v, float g) { return (v - mean) * inv_std * g; });
            if (beta_param) tuda::plain::add_to(out_row, beta_param, cols);
        }
    }, 16);
}

// ============================================================================
// TRAINING FUSIONS
// ============================================================================

// Fusion 4: AdamW single-pass step (decoupled weight decay + Adam in one loop)
void fused_adamw_step(float* param, const float* grad,
                      float* exp_avg, float* exp_avg_sq,
                      int64_t n, float lr, float beta1, float beta2,
                      float eps, float weight_decay,
                      float bc1, float bc2) {
    // Single pass: param *= (1 - lr*wd) then Adam update
    // Instead of separate mul_ + adam passes
    float decay_factor = 1.0f - lr * weight_decay;
    float step_size = lr / bc1;
    float inv_bc2_sqrt = 1.0f / std::sqrt(bc2);

#if defined(TUDA_AVX2)
    __m256 vdecay = _mm256_set1_ps(decay_factor);
    __m256 vb1 = _mm256_set1_ps(beta1);
    __m256 vb2 = _mm256_set1_ps(beta2);
    __m256 v1b1 = _mm256_set1_ps(1.0f - beta1);
    __m256 v1b2 = _mm256_set1_ps(1.0f - beta2);
    __m256 veps = _mm256_set1_ps(eps);
    __m256 vss = _mm256_set1_ps(step_size);
    __m256 vibc2 = _mm256_set1_ps(inv_bc2_sqrt);
    constexpr int W = VecF::width;

    c10::parallel_for_1d(n, [&](int64_t start, int64_t end) {
        int64_t i = start;
        for (; i < end && (i % W != 0); ++i) {
            float p = param[i] * decay_factor;  // weight decay
            float g = grad[i];
            exp_avg[i] = beta1 * exp_avg[i] + (1.0f - beta1) * g;
            exp_avg_sq[i] = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
            float denom = std::sqrt(exp_avg_sq[i]) * inv_bc2_sqrt + eps;
            param[i] = p - step_size * exp_avg[i] / denom;
        }
        int64_t se = end - ((end - i) % (4*W));
        for (; i < se; i += 4*W) {
            for (int k = 0; k < 4; ++k) {
                int64_t idx = i + k * W;
                __m256 p = _mm256_mul_ps(_mm256_loadu_ps(param + idx), vdecay);
                __m256 g = _mm256_loadu_ps(grad + idx);
                __m256 mi = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(exp_avg + idx), _mm256_mul_ps(v1b1, g));
                _mm256_storeu_ps(exp_avg + idx, mi);
                __m256 vi = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(exp_avg_sq + idx), _mm256_mul_ps(v1b2, _mm256_mul_ps(g, g)));
                _mm256_storeu_ps(exp_avg_sq + idx, vi);
                __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vi), vibc2, veps);
                _mm256_storeu_ps(param + idx, _mm256_fnmadd_ps(vss, _mm256_div_ps(mi, denom), p));
            }
        }
        for (; i + W <= end; i += W) {
            __m256 p = _mm256_mul_ps(_mm256_loadu_ps(param + i), vdecay);
            __m256 g = _mm256_loadu_ps(grad + i);
            __m256 mi = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(exp_avg + i), _mm256_mul_ps(v1b1, g));
            _mm256_storeu_ps(exp_avg + i, mi);
            __m256 vi = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(exp_avg_sq + i), _mm256_mul_ps(v1b2, _mm256_mul_ps(g, g)));
            _mm256_storeu_ps(exp_avg_sq + i, vi);
            __m256 denom = _mm256_fmadd_ps(_mm256_sqrt_ps(vi), vibc2, veps);
            _mm256_storeu_ps(param + i, _mm256_fnmadd_ps(vss, _mm256_div_ps(mi, denom), p));
        }
        for (; i < end; ++i) {
            float p = param[i] * decay_factor;
            float g = grad[i];
            exp_avg[i] = beta1 * exp_avg[i] + (1.0f - beta1) * g;
            exp_avg_sq[i] = beta2 * exp_avg_sq[i] + (1.0f - beta2) * g * g;
            float denom = std::sqrt(exp_avg_sq[i]) * inv_bc2_sqrt + eps;
            param[i] = p - step_size * exp_avg[i] / denom;
        }
    });
#else
    tuda::plain::adam_step(param, grad, exp_avg, exp_avg_sq, n, step_size, beta1, beta2, eps, inv_bc2_sqrt, 0.0f, decay_factor);
#endif
}

// Fusion 5: Fused multi-parameter AdamW
void fused_adamw_multi(AdamWParamPack* params, int num_params,
                       float lr, float beta1, float beta2, float eps,
                       float weight_decay, int step) {
    float bc1 = 1.0f - powf(beta1, (float)step);
    float bc2 = 1.0f - powf(beta2, (float)step);
    for (int p = 0; p < num_params; p++) {
        fused_adamw_step(params[p].param, params[p].grad,
                         params[p].exp_avg, params[p].exp_avg_sq,
                         params[p].numel, lr, beta1, beta2, eps,
                         weight_decay, bc1, bc2);
    }
}

// Fusion 6: zero_grad multi — memset all grad buffers in one call
void fused_zero_grad_multi(GradBufPack* bufs, int num_bufs) {
    for (int i = 0; i < num_bufs; ++i) {
        std::memset(bufs[i].grad_data, 0, bufs[i].numel * sizeof(float));
    }
}

// Fusion 7: RoPE precompute + apply
//
// `scale` is the linear RoPE scaling factor — `theta = (pos / scale) * freq`.
// Gemma3 has scale=8.0; LLaMA / Mistral / Qwen3 use scale=1.0 (no scaling).
// Default 1.0 keeps callers that pass freq_base only behaving as before.
void rope_precompute(float* cos_out, float* sin_out,
                     int64_t pos, int64_t head_dim, float freq_base,
                     float scale,
                     const float* rope_factors,
                     float attn_factor) {
    float scaled_pos = (scale > 0.0f && scale != 1.0f)
                        ? (static_cast<float>(pos) / scale)
                        : static_cast<float>(pos);
    bool apply_af = (attn_factor > 0.0f && attn_factor != 1.0f);
    for (int64_t d = 0; d < head_dim / 2; ++d) {
        float freq = 1.0f / std::pow(freq_base, 2.0f * d / head_dim);
        // Phi-3 LongRoPE: `inv_freq[d] /= factor[d]`. factor[d] обычно ≥1.0,
        // т.е. эффективная частота уменьшается → угол пропорционально меньше.
        if (rope_factors) freq /= rope_factors[d];
        float theta = scaled_pos * freq;
        float c = std::cos(theta);
        float s = std::sin(theta);
        // YaRN/LongRoPE attn_factor (mscale): cos/sin scaled by mscale → effectively
        // rotates AND scales Q/K vector by attn_factor → attention scores by af².
        if (apply_af) { c *= attn_factor; s *= attn_factor; }
        cos_out[d] = c;
        sin_out[d] = s;
    }
}

// YaRN RoPE precompute (DeepSeek-V2/V3, GigaChat3 deepseek2 architecture).
//
// Реализует "Yet Another RoPE extensioN" формулу из YaRN paper Peng et al. 2024.
// Сравнение с linear scaling:
//   - linear     : theta = (pos / factor) * inv_freq[d]   — все dim одинаково
//   - NTK        : theta = pos * (inv_freq[d] from base * factor^(D/(D-2)))
//   - YaRN       : смесь NTK (extrapolation) на низких частотах + linear на высоких,
//                   с мягким ramp в переходной зоне (beta_fast..beta_slow).
//
// inv_freq_extrap[d] = inv_freq[d]                  ← NTK side, для коротких prompts
// inv_freq_interp[d] = inv_freq[d] / factor          ← linear side, для длинных
// mask[d] in [0,1]: 1 = чистый NTK, 0 = чистый linear, между — линейный ramp.
//
// Boundary dimensions (low_dim, high_dim) считаются из beta_fast / beta_slow:
//   beta = orig_ctx / (2π * base^(2d/D))      ← число поворотов на orig_ctx
//   d(beta) = D * log(orig_ctx / (2π β)) / (2 log base)
//
// mscale (yarn_log_multiplier) корректирует амплитуду attention scores:
//   mscale = 1 + log_mul * log(factor)
//   GigaChat3 / DeepSeek-V3: log_mul = 0.1, factor = 64 → mscale ≈ 1.42.
//
// Параметры:
//   pos             — позиция токена
//   head_dim        — D (rope dimension count, для deepseek2 = 64, не full head)
//   base            — rope.freq_base (обычно 10000 или 100000 для deepseek2)
//   factor          — rope.scaling.factor (обычно 32 или 64 для long-context)
//   beta_fast       — high-freq boundary, обычно 32
//   beta_slow       — low-freq boundary, обычно 1
//   orig_ctx        — original context length (4096 для GigaChat3)
//   log_multiplier  — для mscale, 0 → mscale=1 (no amplitude correction)
void rope_precompute_yarn(float* cos_out, float* sin_out,
                          int64_t pos, int64_t head_dim,
                          float base, float factor,
                          float beta_fast, float beta_slow,
                          int64_t orig_ctx,
                          float log_multiplier) {
    // Compute mscale for attention factor correction.
    float mscale = 1.0f;
    if (log_multiplier > 0.0f && factor > 1.0f) {
        mscale = 1.0f + log_multiplier * std::log(factor);
    }
    // PT_DS2_NO_MSCALE=1 — bisect helper: disable mscale entirely.
    static const bool no_mscale = []{ const char* e = std::getenv("PT_DS2_NO_MSCALE"); return e && e[0]=='1'; }();
    if (no_mscale) mscale = 1.0f;
    // Compute boundary dims (low_dim → high_dim defines the ramp zone).
    auto find_dim = [&](float beta) -> float {
        // d(beta) = head_dim * log(orig_ctx / (2π β)) / (2 log base)
        float numer = std::log(static_cast<float>(orig_ctx) /
                                (2.0f * 3.14159265358979323846f * beta));
        float denom = 2.0f * std::log(base);
        return head_dim * numer / denom;
    };
    float low_dim_f  = std::floor(find_dim(beta_fast));
    float high_dim_f = std::ceil (find_dim(beta_slow));
    // Clamp to valid range and ensure low < high (prevents division by zero
    // in the ramp formula below).
    if (low_dim_f  < 0.0f)                low_dim_f  = 0.0f;
    if (high_dim_f > (head_dim / 2 - 1)) high_dim_f = static_cast<float>(head_dim / 2 - 1);
    if (high_dim_f - low_dim_f < 0.001f)  high_dim_f = low_dim_f + 0.001f;
    float ramp_span = high_dim_f - low_dim_f;
    float pos_f = static_cast<float>(pos);
    for (int64_t d = 0; d < head_dim / 2; ++d) {
        float inv_freq = 1.0f / std::pow(base, 2.0f * d / head_dim);
        // NTK extrapolation (no scaling) и linear interpolation (divide by factor).
        float inv_extrap = inv_freq;
        float inv_interp = inv_freq / factor;
        // Ramp: mask=1 means NTK, mask=0 means linear. Linear interp between.
        float mask = static_cast<float>(d - low_dim_f) / ramp_span;
        if (mask < 0.0f) mask = 0.0f;
        if (mask > 1.0f) mask = 1.0f;
        // Final freq: blend extrap (=1 at high d, low ramp) with interp (=0).
        // YaRN paper: attention is "interpolated" at low freq dims (long-range),
        // "extrapolated" (=NTK) at high freq dims (short-range). High d in our
        // indexing = low freq → use linear (interp). Low d = high freq → NTK.
        // mask grows with d, so mask=0 → NTK (extrap), mask=1 → linear (interp).
        float inv_yarn = inv_interp * mask + inv_extrap * (1.0f - mask);
        float theta = pos_f * inv_yarn;
        float c = std::cos(theta) * mscale;
        float s = std::sin(theta) * mscale;
        cos_out[d] = c;
        sin_out[d] = s;
    }
}

void rope_apply_fused(float* q, float* k,
                      const float* cos_table, const float* sin_table,
                      int64_t n_heads, int64_t n_kv_heads, int64_t head_dim) {
    int64_t half_dim = head_dim / 2;
    // Q: all heads
#if defined(TUDA_AVX2)
    for (int64_t h = 0; h < n_heads; ++h) {
        float* hd = q + h * head_dim;
        int64_t d = 0;
        for (; d + 3 < half_dim; d += 4) {
            // Pair (2d, 2d+1) for each d
            for (int dd = 0; dd < 4; ++dd) {
                float c = cos_table[d + dd];
                float s = sin_table[d + dd];
                float x0 = hd[2*(d+dd)];
                float x1 = hd[2*(d+dd)+1];
                hd[2*(d+dd)]   = x0 * c - x1 * s;
                hd[2*(d+dd)+1] = x0 * s + x1 * c;
            }
        }
        for (; d < half_dim; ++d) {
            float c = cos_table[d];
            float s = sin_table[d];
            float x0 = hd[2*d];
            float x1 = hd[2*d+1];
            hd[2*d]   = x0 * c - x1 * s;
            hd[2*d+1] = x0 * s + x1 * c;
        }
    }
    // K: kv_heads
    for (int64_t h = 0; h < n_kv_heads; ++h) {
        float* hd = k + h * head_dim;
        for (int64_t d = 0; d < half_dim; ++d) {
            float c = cos_table[d];
            float s = sin_table[d];
            float x0 = hd[2*d];
            float x1 = hd[2*d+1];
            hd[2*d]   = x0 * c - x1 * s;
            hd[2*d+1] = x0 * s + x1 * c;
        }
    }
#else
    for (int64_t h = 0; h < n_heads; ++h) {
        float* hd = q + h * head_dim;
        rotate_pairs(hd, cos_table, sin_table, half_dim);
    }
    for (int64_t h = 0; h < n_kv_heads; ++h) {
        float* hd = k + h * head_dim;
        rotate_pairs(hd, cos_table, sin_table, half_dim);
    }
#endif
}

// NeoX-style RoPE: pairs are (d, d + half_dim) instead of (2d, 2d+1).
// Used by qwen / qwen2 / qwen3 / gemma / gemma2 / gemma3 / phi-2 / phi-3 /
// stablelm / falcon / gpt-neox in llama.cpp's `llama_model_rope_type`.
// Without this, the rotation indexes the wrong dimensions and Q/K vectors
// are rotated against weights that were trained for the half-split layout —
// hidden state magnitudes look fine but the *direction* is wrong.
void rope_apply_fused_neox(float* q, float* k,
                           const float* cos_table, const float* sin_table,
                           int64_t n_heads, int64_t n_kv_heads, int64_t head_dim) {
    int64_t half_dim = head_dim / 2;
    for (int64_t h = 0; h < n_heads; ++h) {
        float* hd = q + h * head_dim;
        for (int64_t d = 0; d < half_dim; ++d) {
            float c = cos_table[d];
            float s = sin_table[d];
            float x0 = hd[d];
            float x1 = hd[d + half_dim];
            hd[d]            = x0 * c - x1 * s;
            hd[d + half_dim] = x0 * s + x1 * c;
        }
    }
    for (int64_t h = 0; h < n_kv_heads; ++h) {
        float* hd = k + h * head_dim;
        for (int64_t d = 0; d < half_dim; ++d) {
            float c = cos_table[d];
            float s = sin_table[d];
            float x0 = hd[d];
            float x1 = hd[d + half_dim];
            hd[d]            = x0 * c - x1 * s;
            hd[d + half_dim] = x0 * s + x1 * c;
        }
    }
}

} // namespace hot
} // namespace native
} // namespace at
