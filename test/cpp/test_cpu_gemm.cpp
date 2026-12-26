// Контракт CPU GEMM-обёрток at::native::hot::sgemm / sgemm_nt / sgemm_tn и
// Tensor::addmm (аудит A16).
//
// Тесты платформенно-независимые: на x86 проверяют обычный путь (cblas/TUDA),
// а на Эльбрусе со сборкой EML/OpenBLAS + libnuma (PT_USE_EML_BLAS +
// PT_USE_NUMA, без env PT_NO_NUMA_POOL) при M или K >= 512 — NUMA-пул
// hot_loops.cpp::numa_tiled_sgemm, который на базе 1fe1c4a:
//   * игнорировал alpha и beta (C = A@B вместо alpha*A@B + beta*C) —
//     Tensor::addmm терял self, LSTM/GRU-ячейка теряла x@W_ih;
//   * не сериализовал вызывающих (глобальные тайлы и барьеры) — GEMM из двух
//     потоков давал неверные результаты.
// x86-воспроизведение E2K-кода со стабами: audit/1fe1c4a/repro/A16/numa_pool.

#include <gtest/gtest.h>

#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace {

std::vector<float> pseudo_random(size_t n, unsigned seed) {
    std::vector<float> v(n);
    unsigned s = seed;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = static_cast<float>((s >> 9) % 2001) / 1000.0f - 1.0f;  // [-1, 1]
    }
    return v;
}

// max |C - (alpha*op(A)@op(B) + beta*C0)|, эталон в double; бесконечность при NaN/Inf.
double max_abs_err(int M, int N, int K, float alpha,
                   const float* A, int lda, bool tA,
                   const float* B, int ldb, bool tB,
                   float beta, const float* C0, const float* C) {
    double m = 0.0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                const double a = tA ? A[k * lda + i] : A[i * lda + k];
                const double b = tB ? B[j * ldb + k] : B[k * ldb + j];
                s += a * b;
            }
            const float c = C[i * N + j];
            if (!std::isfinite(c)) return INFINITY;
            m = std::max(m, std::fabs(alpha * s + beta * static_cast<double>(C0[i * N + j]) - c));
        }
    }
    return m;
}

// |a|,|b| <= 1, K <= 64: ошибка fp32-накопления ~K*eps*|сумма| << 1e-3,
// тогда как потеря alpha/beta даёт ошибку порядка 1.
constexpr double kTol = 1e-3;

}  // namespace

TEST(CpuGemmTest, SgemmHonorsAlphaBetaLargeM) {
    const int M = 512, K = 37, N = 29;
    auto A = pseudo_random(M * K, 1), B = pseudo_random(K * N, 2), C0 = pseudo_random(M * N, 3);
    auto C = C0;
    at::native::hot::sgemm(M, K, N, 0.5f, A.data(), K, B.data(), N, 2.0f, C.data(), N);
    EXPECT_LT(max_abs_err(M, N, K, 0.5f, A.data(), K, false, B.data(), N, false, 2.0f, C0.data(), C.data()), kTol);
}

TEST(CpuGemmTest, SgemmNtHonorsAlphaBetaLargeM) {
    const int M = 512, K = 37, N = 29;
    auto A = pseudo_random(M * K, 4), B = pseudo_random(N * K, 5), C0 = pseudo_random(M * N, 6);
    auto C = C0;
    at::native::hot::sgemm_nt(M, K, N, 0.5f, A.data(), K, B.data(), K, 2.0f, C.data(), N);
    EXPECT_LT(max_abs_err(M, N, K, 0.5f, A.data(), K, false, B.data(), K, true, 2.0f, C0.data(), C.data()), kTol);
}

TEST(CpuGemmTest, SgemmTnHonorsAlphaBetaLargeK) {
    // C[K,N] = alpha * A^T @ B + beta * C, A:[M,K], B:[M,N]
    const int M = 37, K = 512, N = 29;
    auto A = pseudo_random(M * K, 7), B = pseudo_random(M * N, 8), C0 = pseudo_random(K * N, 9);
    auto C = C0;
    at::native::hot::sgemm_tn(M, K, N, 0.5f, A.data(), K, B.data(), N, 2.0f, C.data(), N);
    EXPECT_LT(max_abs_err(K, N, M, 0.5f, A.data(), K, true, B.data(), N, false, 2.0f, C0.data(), C.data()), kTol);
}

// Every way a product is shared out among threads: few rows, few columns, a remainder in both.
TEST(CpuGemmTest, AllShapesMatchTheDefinition) {
    const int shapes[][3] = {{1, 700, 300}, {3, 300, 130}, {300, 300, 2}, {17, 65, 129}, {64, 784, 65},
                             {131, 9, 257}, {50, 50, 50}, {513, 31, 33}, {200, 1, 700}};
    for (const auto& s : shapes) {
        const int M = s[0], K = s[1], N = s[2];
        const auto A = pseudo_random(size_t(M) * K, 5), B = pseudo_random(size_t(K) * N, 6), C0 = pseudo_random(size_t(M) * N, 7);
        auto C = C0;
        at::native::hot::sgemm(M, K, N, 0.5f, A.data(), K, B.data(), N, 2.0f, C.data(), N);
        EXPECT_LT(max_abs_err(M, N, K, 0.5f, A.data(), K, false, B.data(), N, false, 2.0f, C0.data(), C.data()), kTol) << M << "x" << K << "x" << N;
        C = C0;
        at::native::hot::sgemm_nt(M, K, N, 0.5f, A.data(), K, B.data(), K, 2.0f, C.data(), N);
        EXPECT_LT(max_abs_err(M, N, K, 0.5f, A.data(), K, false, B.data(), K, true, 2.0f, C0.data(), C.data()), kTol) << M << "x" << K << "x" << N;
        C = C0;
        at::native::hot::sgemm_tn(K, M, N, 0.5f, A.data(), M, B.data(), N, 2.0f, C.data(), N);
        EXPECT_LT(max_abs_err(M, N, K, 0.5f, A.data(), M, true, B.data(), N, false, 2.0f, C0.data(), C.data()), kTol) << M << "x" << K << "x" << N;
    }
}

TEST(CpuGemmTest, AddmmKeepsSelfLargeM) {
    const int M = 512, K = 33, N = 21;
    auto vb = pseudo_random(M * N, 11), v1 = pseudo_random(M * K, 12), v2 = pseudo_random(K * N, 13);
    at::Tensor bias = at::empty({M, N}), m1 = at::empty({M, K}), m2 = at::empty({K, N});
    std::memcpy(bias.mutable_data_ptr<float>(), vb.data(), vb.size() * sizeof(float));
    std::memcpy(m1.mutable_data_ptr<float>(), v1.data(), v1.size() * sizeof(float));
    std::memcpy(m2.mutable_data_ptr<float>(), v2.data(), v2.size() * sizeof(float));
    at::Tensor out = bias.addmm(m1, m2);  // beta = 1, alpha = 1
    ASSERT_EQ(out.size(0), M);
    ASSERT_EQ(out.size(1), N);
    EXPECT_LT(max_abs_err(M, N, K, 1.0f, v1.data(), K, false, v2.data(), N, false, 1.0f,
                          vb.data(), out.data_ptr<float>()), kTol);
}

TEST(CpuGemmTest, ConcurrentSgemmFromTwoThreads) {
    std::atomic<long> wrong{0};
    std::mutex mu;
    std::condition_variable cv;
    int finished = 0;
    auto work = [&](unsigned seed) {
        const int M = 512, K = 24, N = 16;
        auto A = pseudo_random(M * K, seed), B = pseudo_random(K * N, seed + 1);
        std::vector<float> C0(M * N, 0.0f), C(M * N);
        for (int it = 0; it < 30; ++it) {
            std::fill(C.begin(), C.end(), 0.0f);
            at::native::hot::sgemm(M, K, N, 1.0f, A.data(), K, B.data(), N, 0.0f, C.data(), N);
            if (max_abs_err(M, N, K, 1.0f, A.data(), K, false, B.data(), N, false, 0.0f,
                            C0.data(), C.data()) >= kTol) {
                wrong.fetch_add(1);
            }
        }
        std::lock_guard<std::mutex> g(mu);
        ++finished;
        cv.notify_all();
    };
    std::thread t1(work, 100u), t2(work, 200u);
    {
        std::unique_lock<std::mutex> lk(mu);
        if (!cv.wait_for(lk, std::chrono::seconds(120), [&] { return finished == 2; })) {
            std::fprintf(stderr, "[CpuGemmTest] DEADLOCK: concurrent sgemm did not finish in 120 s\n");
            std::fflush(stderr);
            std::_Exit(3);
        }
    }
    t1.join();
    t2.join();
    EXPECT_EQ(wrong.load(), 0) << "wrong GEMM results out of 60 calls";
}
