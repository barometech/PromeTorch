// ============================================================================
// test_batch_decode_cuda.cpp — ядра батчевого декода GGUF (BatchDecode.cu)
// против эталона на процессоре. Нужна видеокарта (без неё тесты пропускаются).
//   * умножение квантованных весов на B строк: все типы, B от 1 до 64,
//     N не кратное 64, части split-K, запись и накопление; строка результата
//     побитово не зависит от размера батча (и от ядра одного потока, и от пары
//     матриц одним запуском, и от копии Q6_K с суперблоком 212 байт); остаток
//     R = копия + накопление;
//   * RMSNorm и SiLU с записью fp16 — побитово как прежние ядра;
//   * внимание по ячейкам (разные длины, пустые куски) — против softmax в double;
//   * QK-norm + RoPE + запись в кэш — против прежнего одиночного ядра;
//   * штраф повторов + argmax (NaN, равенства, -inf) — против процессора.
// ============================================================================

#include <gtest/gtest.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include "aten/src/ATen/cuda/CUDAOps.h"
#include "aten/src/ATen/cuda/QuantBlocks.cuh"
#include "torch/io/gguf_dequant.h"

namespace qb = at::cuda::qb;
namespace gg = torch::io::gguf;

namespace {

bool have_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

template <typename T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, h.size() * sizeof(T)), cudaSuccess);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <typename T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

uint16_t rand_half(std::mt19937& rng, int emin, int emax) {
    std::uniform_int_distribution<int> e(emin, emax), m(0, 1023), s(0, 1);
    return static_cast<uint16_t>((s(rng) << 15) | (e(rng) << 10) | m(rng));
}

void put16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }

// Строка весов из K/256 суперблоков со случайными квантами и разумными масштабами.
std::vector<uint8_t> make_row(int qt, int K, std::mt19937& rng) {
    const int sbb = qb::sb_bytes(qt);
    std::vector<uint8_t> row(static_cast<size_t>(K / 256) * sbb);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& x : row) x = static_cast<uint8_t>(byte(rng));
    for (int s = 0; s < K / 256; ++s) {
        uint8_t* b = row.data() + static_cast<size_t>(s) * sbb;
        switch (qt) {
            case qb::QT_Q4_K:
            case qb::QT_Q5_K:
                put16(b, rand_half(rng, 6, 10));
                put16(b + 2, rand_half(rng, 6, 10) & 0x7FFF);
                break;
            case qb::QT_Q6_K: put16(b + 208, rand_half(rng, 6, 10)); break;
            case qb::QT_Q8_0: for (int i = 0; i < 8; ++i) put16(b + 34 * i, rand_half(rng, 6, 10)); break;
            case qb::QT_Q4_0: for (int i = 0; i < 8; ++i) put16(b + 18 * i, rand_half(rng, 8, 12)); break;
            case qb::QT_F16: for (int i = 0; i < 256; ++i) put16(b + 2 * i, rand_half(rng, 10, 15)); break;
        }
    }
    return row;
}

void check_matmul(int qt, int K, int N, const std::vector<int>& Bs) {
    std::mt19937 rng(100 + qt * 7 + N);
    const int sbb = qb::sb_bytes(qt);
    const int64_t stride = static_cast<int64_t>(K / 256) * sbb;
    std::vector<uint8_t> W;
    std::vector<double> Wf(static_cast<size_t>(N) * K);
    std::vector<float> tmp(K);
    for (int n = 0; n < N; ++n) {
        std::vector<uint8_t> r = make_row(qt, K, rng);
        gg::dequantize(static_cast<gg::GGMLType>(qt), r.data(), tmp.data(), K);
        for (int k = 0; k < K; ++k) Wf[static_cast<size_t>(n) * K + k] = tmp[k];
        W.insert(W.end(), r.begin(), r.end());
    }
    uint8_t* dW = dev(W);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int B : Bs) {
        std::vector<float> X(static_cast<size_t>(B) * K);
        for (auto& v : X) v = nd(rng);
        std::vector<double> ref(static_cast<size_t>(B) * N, 0.0);
        for (int b = 0; b < B; ++b)
            for (int n = 0; n < N; ++n) {
                double s = 0;
                // fp16 X (как в ядре): ошибка эталона меньше допуска на порядок
                for (int k = 0; k < K; ++k) s += Wf[static_cast<size_t>(n) * K + k] * X[static_cast<size_t>(b) * K + k];
                ref[static_cast<size_t>(b) * N + n] = s;
            }
        float* dX = dev(X);
        void* dXh = nullptr;
        cudaMalloc(&dXh, static_cast<size_t>((B + 15) / 16 * 16) * K * 2);
        const int64_t wsf = at::cuda::batched_quant_workspace_floats(B, K, N);
        float* dws = nullptr;
        if (wsf) { cudaMalloc(&dws, wsf * sizeof(float)); cudaMemset(dws, 0, wsf * sizeof(float)); }
        std::vector<float> ones(static_cast<size_t>(B) * N, 1.0f), junk(static_cast<size_t>(B) * N, 1e30f);
        float* dY = dev(junk);
        float* dYa = dev(ones);
        at::cuda::launch_batch_x_to_half(dX, dXh, B, K, nullptr);
        ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride, dXh, dY, dws, wsf, B, K, N, false, nullptr));
        ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride, dXh, dYa, dws, wsf, B, K, N, true, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> Y = host(dY, ones.size()), Ya = host(dYa, ones.size());
        for (int b = 0; b < B; ++b) {
            double num = 0, numa = 0, den = 0;
            for (int n = 0; n < N; ++n) {
                const size_t i = static_cast<size_t>(b) * N + n;
                num += (Y[i] - ref[i]) * (Y[i] - ref[i]);
                numa += (Ya[i] - 1.0 - ref[i]) * (Ya[i] - 1.0 - ref[i]);
                den += ref[i] * ref[i];
            }
            const double e = std::sqrt(num / den), ea = std::sqrt(numa / den);
            ASSERT_LT(e, 5e-3) << "type " << qt << " K " << K << " N " << N << " B " << B << " row " << b;
            ASSERT_LT(ea, 5e-3) << "accumulate: type " << qt << " K " << K << " N " << N << " B " << B << " row " << b;
        }
        cudaFree(dX); cudaFree(dXh); cudaFree(dY); cudaFree(dYa);
        if (dws) cudaFree(dws);
    }
    cudaFree(dW);
}

}  // namespace

TEST(BatchDecodeCuda, QuantMatmulAllTypes) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    at::cuda::batched_quant_init();
    const std::vector<int> Bs = {1, 2, 8, 9, 15, 16, 17, 24, 32, 33, 40, 64};  // ядро mma (до 32) и прежнее
    for (int qt : {qb::QT_Q4_K, qb::QT_Q5_K, qb::QT_Q6_K, qb::QT_Q8_0, qb::QT_Q4_0, qb::QT_F16}) {
        check_matmul(qt, 256, 64, Bs);      // одна часть, одна плитка строк
        check_matmul(qt, 2560, 100, Bs);    // N не кратно 64, split-K
        check_matmul(qt, 1024, 1000, {3, 33});
        if (::testing::Test::HasFatalFailure()) return;
    }
    EXPECT_FALSE(at::cuda::launch_batched_quant_matmul(3, nullptr, 0, nullptr, nullptr, nullptr, 0, 2, 256, 16, false, nullptr));
    EXPECT_FALSE(at::cuda::batched_quant_supported(qb::QT_Q4_K, 300));
}

// Строка результата не зависит от размера батча: каждая из B строк побитово
// равна счёту этой строки одной (B = 1). Иначе ответ запроса менялся бы от
// того, сколько запросов идёт рядом (в т.ч. на границе 32/33 строк).
TEST(BatchDecodeCuda, QuantMatmulRowsIndependentOfBatch) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    at::cuda::batched_quant_init();
    const int K = 2560, N = 1000, BM = 64;
    for (int qt : {qb::QT_Q4_K, qb::QT_Q5_K, qb::QT_Q6_K, qb::QT_Q8_0, qb::QT_Q4_0, qb::QT_F16}) {
        std::mt19937 rng(7 + qt);
        std::vector<uint8_t> W;
        for (int n = 0; n < N; ++n) {
            std::vector<uint8_t> r = make_row(qt, K, rng);
            W.insert(W.end(), r.begin(), r.end());
        }
        const int64_t stride = static_cast<int64_t>(K / 256) * qb::sb_bytes(qt);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> X(static_cast<size_t>(BM) * K);
        for (auto& v : X) v = nd(rng);
        uint8_t* dW = dev(W);
        float* dX = dev(X);
        void* dXh = nullptr;
        // запас 16 строк: ядро читает плитку X целиком и для одной строки со сдвигом r
        cudaMalloc(&dXh, static_cast<size_t>(BM + 16) * K * 2);
        cudaMemset(dXh, 0, static_cast<size_t>(BM + 16) * K * 2);
        at::cuda::launch_batch_x_to_half(dX, dXh, BM, K, nullptr);
        const int64_t wsf = at::cuda::batched_quant_workspace_floats(BM, K, N);
        float* dws = nullptr;
        if (wsf) { cudaMalloc(&dws, wsf * sizeof(float)); cudaMemset(dws, 0, wsf * sizeof(float)); }
        float* dY = nullptr;
        cudaMalloc(&dY, static_cast<size_t>(BM) * N * sizeof(float));
        // по одной строке
        std::vector<float> single(static_cast<size_t>(BM) * N);
        for (int r = 0; r < BM; ++r) {
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride,
                                                              static_cast<const uint8_t*>(dXh) + static_cast<size_t>(r) * K * 2,
                                                              dY, dws, wsf, 1, K, N, false, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            cudaMemcpy(single.data() + static_cast<size_t>(r) * N, dY, N * sizeof(float), cudaMemcpyDeviceToHost);
        }
        for (int B : {2, 7, 8, 9, 16, 17, 31, 32, 33, 40, 63, 64}) {
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride, dXh, dY, dws, wsf, B, K, N, false, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> Y = host(dY, static_cast<size_t>(B) * N);
            int diff = 0;
            for (size_t i = 0; i < Y.size(); ++i) diff += std::memcmp(&Y[i], &single[i], sizeof(float)) != 0;
            ASSERT_EQ(diff, 0) << "type " << qt << " B " << B << ": " << diff << " of " << Y.size() << " values differ";
        }
        cudaFree(dW); cudaFree(dX); cudaFree(dXh); cudaFree(dY);
        if (dws) cudaFree(dws);
    }
}

// Один поток: пара матриц одним запуском (k и v, gate и up) побитово равна
// двум одиночным вызовам и строке батча B = 9 (ядро mma).
TEST(BatchDecodeCuda, QuantGemv1PairMatchesSingleAndBatch) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    at::cuda::batched_quant_init();
    struct Shape { int K, N; };
    for (int qt : {qb::QT_Q4_K, qb::QT_Q6_K}) {
        for (Shape sh : {Shape{2560, 1000}, Shape{9728, 300}, Shape{256, 40}, Shape{2560, 4096}, Shape{9728, 2560}}) {
            const int K = sh.K, N = sh.N, BM = 9;
            std::mt19937 rng(11 + qt + N);
            std::vector<uint8_t> W0, W1;
            for (int n = 0; n < N; ++n) {
                std::vector<uint8_t> r0 = make_row(qt, K, rng), r1 = make_row(qt, K, rng);
                W0.insert(W0.end(), r0.begin(), r0.end());
                W1.insert(W1.end(), r1.begin(), r1.end());
            }
            const int64_t stride = static_cast<int64_t>(K / 256) * qb::sb_bytes(qt);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> X(static_cast<size_t>(BM) * K);
            for (auto& v : X) v = nd(rng);
            uint8_t* dW0 = dev(W0);
            uint8_t* dW1 = dev(W1);
            float* dX = dev(X);
            void* dXh = nullptr;
            cudaMalloc(&dXh, static_cast<size_t>(16) * K * 2);
            at::cuda::launch_batch_x_to_half(dX, dXh, BM, K, nullptr);
            const int64_t wsf = at::cuda::batched_quant_workspace_floats(BM, K, N);
            float* dws = nullptr;
            if (wsf) { cudaMalloc(&dws, wsf * sizeof(float)); cudaMemset(dws, 0, wsf * sizeof(float)); }
            float *dA = nullptr, *dB = nullptr, *dS = nullptr, *dBt = nullptr;
            cudaMalloc(&dA, N * sizeof(float));
            cudaMalloc(&dB, N * sizeof(float));
            cudaMalloc(&dS, N * sizeof(float));
            cudaMalloc(&dBt, static_cast<size_t>(BM) * N * sizeof(float));
            if (!at::cuda::launch_quant_gemv1_pair(qt, dW0, dW1, stride, dXh, dA, dB, dws, wsf, K, N, nullptr)) {
                GTEST_SKIP() << "no mma kernel on this GPU";
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<float> A = host(dA, N), Bv = host(dB, N);
            // пара + SiLU/GELU одним запуском = пара + отдельное ядро SiLU, побитово
            for (bool gelu : {false, true}) {
                float *dS = nullptr, *dS2 = nullptr, *dA2 = nullptr, *dB2 = nullptr;
                void *dSh = nullptr, *dSh2 = nullptr;
                cudaMalloc(&dS, N * sizeof(float)); cudaMalloc(&dS2, N * sizeof(float));
                cudaMalloc(&dA2, N * sizeof(float)); cudaMalloc(&dB2, N * sizeof(float));
                cudaMalloc(&dSh, static_cast<size_t>(N) * 2); cudaMalloc(&dSh2, static_cast<size_t>(16) * N * 2);
                ASSERT_TRUE(at::cuda::launch_quant_gemv1_pair_silu(qt, dW0, dW1, stride, dXh, dA2, dB2, dS, dSh, gelu,
                                                                   dws, wsf, K, N, nullptr));
                at::cuda::launch_batch_silu_mul_half(dA, dB, dS2, dSh2, 1, N, gelu, nullptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const std::vector<float> A2 = host(dA2, N), B2 = host(dB2, N), S1 = host(dS, N), S2 = host(dS2, N);
                const std::vector<uint16_t> H1 = host(static_cast<uint16_t*>(dSh), N),
                                            H2 = host(static_cast<uint16_t*>(dSh2), N);
                ASSERT_EQ(std::memcmp(A2.data(), A.data(), N * 4), 0) << "silu pair gate, K " << K << " N " << N;
                ASSERT_EQ(std::memcmp(B2.data(), Bv.data(), N * 4), 0) << "silu pair up, K " << K << " N " << N;
                ASSERT_EQ(std::memcmp(S1.data(), S2.data(), N * 4), 0) << "silu fp32, gelu " << gelu << " K " << K;
                ASSERT_EQ(std::memcmp(H1.data(), H2.data(), N * 2), 0) << "silu fp16, gelu " << gelu << " K " << K;
                cudaFree(dS); cudaFree(dS2); cudaFree(dA2); cudaFree(dB2); cudaFree(dSh); cudaFree(dSh2);
            }
            const uint8_t* Ws[2] = {dW0, dW1};
            const std::vector<float>* P[2] = {&A, &Bv};
            for (int m = 0; m < 2; ++m) {
                ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, Ws[m], stride, dXh, dS, dws, wsf, 1, K, N, false,
                                                                  nullptr));
                ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, Ws[m], stride, dXh, dBt, dws, wsf, BM, K, N,
                                                                  false, nullptr));
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const std::vector<float> S = host(dS, N), Bt = host(dBt, N);   // строка 0 батча
                int d1 = 0, d2 = 0;
                for (int n = 0; n < N; ++n) {
                    d1 += std::memcmp(&(*P[m])[n], &S[n], sizeof(float)) != 0;
                    d2 += std::memcmp(&(*P[m])[n], &Bt[n], sizeof(float)) != 0;
                }
                ASSERT_EQ(d1, 0) << "pair vs single: type " << qt << " K " << K << " N " << N << " matrix " << m;
                ASSERT_EQ(d2, 0) << "pair vs batch: type " << qt << " K " << K << " N " << N << " matrix " << m;
            }
            cudaFree(dW0); cudaFree(dW1); cudaFree(dX); cudaFree(dXh);
            cudaFree(dA); cudaFree(dB); cudaFree(dS); cudaFree(dBt);
            if (dws) cudaFree(dws);
        }
    }
}

// Копия Q6_K с суперблоком 212 байт (launch_q6k_pad) даёт побитово тот же
// результат, что исходные веса, при любом B (ядро одного потока и mma).
TEST(BatchDecodeCuda, Q6kPaddedMatchesQ6k) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    at::cuda::batched_quant_init();
    if (!at::cuda::batched_quant_mma_available()) GTEST_SKIP() << "no mma kernel on this GPU";
    const int qt = qb::QT_Q6_K;
    for (int K : {2560, 9728, 256}) {
        const int N = K == 256 ? 40 : 1000, BM = 33;
        std::mt19937 rng(21 + K);
        std::vector<uint8_t> W;
        for (int n = 0; n < N; ++n) {
            std::vector<uint8_t> r = make_row(qt, K, rng);
            W.insert(W.end(), r.begin(), r.end());
        }
        const int nsb = K / 256;
        const int64_t stride = static_cast<int64_t>(nsb) * 210, pstride = static_cast<int64_t>(nsb) * 212;
        uint8_t* dW = dev(W);
        void* dP = nullptr;
        cudaMalloc(&dP, static_cast<size_t>(N) * pstride);
        at::cuda::launch_q6k_pad(dW, stride, dP, N, nsb, nullptr);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> X(static_cast<size_t>(BM) * K);
        for (auto& v : X) v = nd(rng);
        float* dX = dev(X);
        void* dXh = nullptr;
        cudaMalloc(&dXh, static_cast<size_t>(48) * K * 2);
        at::cuda::launch_batch_x_to_half(dX, dXh, BM, K, nullptr);
        const int64_t wsf = at::cuda::batched_quant_workspace_floats(BM, K, N);
        float* dws = nullptr;
        if (wsf) { cudaMalloc(&dws, wsf * sizeof(float)); cudaMemset(dws, 0, wsf * sizeof(float)); }
        float *dA = nullptr, *dB = nullptr;
        cudaMalloc(&dA, static_cast<size_t>(BM) * N * sizeof(float));
        cudaMalloc(&dB, static_cast<size_t>(BM) * N * sizeof(float));
        for (int B : {1, 2, 9, 33}) {
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride, dXh, dA, dws, wsf, B, K, N, false, nullptr));
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(at::cuda::kQuantTypeQ6KPadded, dP, pstride, dXh, dB, dws,
                                                              wsf, B, K, N, false, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<float> A = host(dA, static_cast<size_t>(B) * N), Bv = host(dB, static_cast<size_t>(B) * N);
            int diff = 0;
            for (size_t i = 0; i < A.size(); ++i) diff += std::memcmp(&A[i], &Bv[i], sizeof(float)) != 0;
            ASSERT_EQ(diff, 0) << "K " << K << " B " << B << ": " << diff << " values differ";
        }
        if (K == 2560) {   // пара одним запуском
            ASSERT_TRUE(at::cuda::launch_quant_gemv1_pair(at::cuda::kQuantTypeQ6KPadded, dP, dP, pstride, dXh, dA,
                                                          dA + N, dws, wsf, K, N, nullptr));
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride, dXh, dB, dws, wsf, 1, K, N, false, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<float> A = host(dA, static_cast<size_t>(2) * N), Bv = host(dB, N);
            for (int n = 0; n < N; ++n) {
                ASSERT_EQ(std::memcmp(&A[n], &Bv[n], 4), 0) << "pair 0, row " << n;
                ASSERT_EQ(std::memcmp(&A[N + n], &Bv[n], 4), 0) << "pair 1, row " << n;
            }
        }
        cudaFree(dW); cudaFree(dP); cudaFree(dX); cudaFree(dXh); cudaFree(dA); cudaFree(dB);
        if (dws) cudaFree(dws);
    }
}

// Y = R + W·X (остаток отдельным буфером) побитово равно копии R в Y и
// накоплению; счётчики split-K после запусков снова нули.
TEST(BatchDecodeCuda, QuantMatmulResidual) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    at::cuda::batched_quant_init();
    const int K = 2560, N = 2560;
    for (int qt : {qb::QT_Q4_K, qb::QT_Q6_K, qb::QT_Q8_0}) {
        std::mt19937 rng(11 + qt);
        std::vector<uint8_t> W;
        for (int n = 0; n < N; ++n) {
            std::vector<uint8_t> r = make_row(qt, K, rng);
            W.insert(W.end(), r.begin(), r.end());
        }
        const int64_t stride = static_cast<int64_t>(K / 256) * qb::sb_bytes(qt);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int B : {1, 5, 40}) {
            std::vector<float> X(static_cast<size_t>(B) * K), R(static_cast<size_t>(B) * N);
            for (auto& v : X) v = nd(rng);
            for (auto& v : R) v = nd(rng);
            uint8_t* dW = dev(W);
            float* dX = dev(X);
            float* dR = dev(R);
            float* dY1 = dev(R);   // копия R, потом накопление
            float* dY2 = nullptr;
            cudaMalloc(&dY2, R.size() * sizeof(float));
            void* dXh = nullptr;
            cudaMalloc(&dXh, static_cast<size_t>((B + 15) / 16 * 16) * K * 2);
            at::cuda::launch_batch_x_to_half(dX, dXh, B, K, nullptr);
            const int64_t wsf = at::cuda::batched_quant_workspace_floats(B, K, N);
            float* dws = nullptr;
            if (wsf) { cudaMalloc(&dws, wsf * sizeof(float)); cudaMemset(dws, 0, wsf * sizeof(float)); }
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul(qt, dW, stride, dXh, dY1, dws, wsf, B, K, N, true, nullptr));
            ASSERT_TRUE(at::cuda::launch_batched_quant_matmul_res(qt, dW, stride, dXh, dY2, dR, dws, wsf, B, K, N, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> Y1 = host(dY1, R.size()), Y2 = host(dY2, R.size());
            ASSERT_EQ(std::memcmp(Y1.data(), Y2.data(), Y1.size() * sizeof(float)), 0) << "type " << qt << " B " << B;
            if (wsf) {
                std::vector<float> cnt = host(dws, 1024);
                for (float c : cnt) ASSERT_EQ(c, 0.0f) << "split-K counter not reset, type " << qt << " B " << B;
            }
            cudaFree(dW); cudaFree(dX); cudaFree(dR); cudaFree(dY1); cudaFree(dY2); cudaFree(dXh);
            if (dws) cudaFree(dws);
        }
    }
}

// RMSNorm с записью fp16: fp32 побитово как launch_rms_norm, fp16 — как
// launch_batch_x_to_half, строки-заполнители — нули.
TEST(BatchDecodeCuda, RmsNormAndSiluHalfMatchOld) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (int H : {2560, 4096, 1000}) {
        for (bool add_one : {false, true}) {
            const int B = 7, Bpad = 16;
            std::vector<float> x(static_cast<size_t>(B) * H), w(H);
            for (auto& v : x) v = nd(rng);
            for (auto& v : w) v = nd(rng);
            float* dx = dev(x);
            float* dw = dev(w);
            float *d1 = nullptr, *d2 = nullptr;
            cudaMalloc(&d1, x.size() * sizeof(float));
            cudaMalloc(&d2, x.size() * sizeof(float));
            void *h1 = nullptr, *h2 = nullptr;
            cudaMalloc(&h1, static_cast<size_t>(Bpad) * H * 2);
            cudaMalloc(&h2, static_cast<size_t>(Bpad) * H * 2);
            cudaMemset(h2, 0xFF, static_cast<size_t>(Bpad) * H * 2);   // заполнители должны стать нулями
            at::cuda::launch_rms_norm(dx, dw, d1, B, H, 1e-6f, add_one, nullptr);
            at::cuda::launch_batch_x_to_half(d1, h1, B, H, nullptr);
            at::cuda::launch_batch_rms_norm_half(dx, dw, d2, h2, B, H, 1e-6f, add_one, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> y1 = host(d1, x.size()), y2 = host(d2, x.size());
            std::vector<uint16_t> hh1 = host(static_cast<uint16_t*>(h1), static_cast<size_t>(Bpad) * H),
                                  hh2 = host(static_cast<uint16_t*>(h2), static_cast<size_t>(Bpad) * H);
            ASSERT_EQ(std::memcmp(y1.data(), y2.data(), y1.size() * 4), 0) << "rms fp32 H " << H;
            ASSERT_EQ(std::memcmp(hh1.data(), hh2.data(), hh1.size() * 2), 0) << "rms fp16 H " << H;
            cudaFree(dx); cudaFree(dw); cudaFree(d1); cudaFree(d2); cudaFree(h1); cudaFree(h2);
        }
    }
    for (bool gelu : {false, true}) {
        const int B = 9, Bpad = 16;
        const int64_t n = 9728;
        std::vector<float> g(static_cast<size_t>(B) * n), u(g.size());
        for (auto& v : g) v = nd(rng);
        for (auto& v : u) v = nd(rng);
        float* dg = dev(g);
        float* du = dev(u);
        float *d1 = nullptr, *d2 = nullptr;
        cudaMalloc(&d1, g.size() * sizeof(float));
        cudaMalloc(&d2, g.size() * sizeof(float));
        void *h1 = nullptr, *h2 = nullptr;
        cudaMalloc(&h1, static_cast<size_t>(Bpad) * n * 2);
        cudaMalloc(&h2, static_cast<size_t>(Bpad) * n * 2);
        cudaMemset(h2, 0xFF, static_cast<size_t>(Bpad) * n * 2);
        at::cuda::launch_silu_mul(dg, du, d1, B * n, gelu, nullptr);
        at::cuda::launch_batch_x_to_half(d1, h1, B, static_cast<int>(n), nullptr);
        at::cuda::launch_batch_silu_mul_half(dg, du, d2, h2, B, n, gelu, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> y1 = host(d1, g.size()), y2 = host(d2, g.size());
        std::vector<uint16_t> hh1 = host(static_cast<uint16_t*>(h1), static_cast<size_t>(Bpad) * n),
                              hh2 = host(static_cast<uint16_t*>(h2), static_cast<size_t>(Bpad) * n);
        ASSERT_EQ(std::memcmp(y1.data(), y2.data(), y1.size() * 4), 0) << "silu fp32 gelu " << gelu;
        ASSERT_EQ(std::memcmp(hh1.data(), hh2.data(), hh1.size() * 2), 0) << "silu fp16 gelu " << gelu;
        cudaFree(dg); cudaFree(du); cudaFree(d1); cudaFree(d2); cudaFree(h1); cudaFree(h2);
    }
}

// Префилл: веса в fp16 построчно — против эталона gguf_dequant (в пределах
// округления до fp16) для всех типов; HGEMM с транспонированными весами — против double.
TEST(BatchDecodeCuda, DequantRowsAndHgemm) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    const int K = 512, N = 100, M = 37;
    for (int qt : {qb::QT_Q4_K, qb::QT_Q5_K, qb::QT_Q6_K, qb::QT_Q8_0, qb::QT_Q4_0, qb::QT_F16}) {
        std::mt19937 rng(21 + qt);
        std::vector<uint8_t> W;
        std::vector<float> ref(static_cast<size_t>(N) * K);
        for (int n = 0; n < N; ++n) {
            std::vector<uint8_t> r = make_row(qt, K, rng);
            gg::dequantize(static_cast<gg::GGMLType>(qt), r.data(), ref.data() + static_cast<size_t>(n) * K, K);
            W.insert(W.end(), r.begin(), r.end());
        }
        const int64_t stride = static_cast<int64_t>(K / 256) * qb::sb_bytes(qt);
        uint8_t* dW = dev(W);
        void* dWh = nullptr;
        cudaMalloc(&dWh, static_cast<size_t>(N) * K * 2);
        ASSERT_TRUE(at::cuda::launch_dequant_rows_to_fp16(qt, dW, stride, dWh, K, N, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> wh = host(static_cast<uint16_t*>(dWh), static_cast<size_t>(N) * K);
        std::vector<float> wf(wh.size());
        for (size_t i = 0; i < wh.size(); ++i) wf[i] = qb::h2f(wh[i]);
        for (size_t i = 0; i < wf.size(); ++i)
            ASSERT_LE(std::fabs(wf[i] - ref[i]), 1e-3f * std::fabs(ref[i]) + 1e-7f)
                << "type " << qt << " at " << i << ": " << wf[i] << " vs " << ref[i];

        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> X(static_cast<size_t>(M) * K);
        for (auto& v : X) v = nd(rng);
        float* dX = dev(X);
        float* dY = nullptr;
        cudaMalloc(&dY, static_cast<size_t>(M) * N * 4);
        void* dXh = nullptr;
        cudaMalloc(&dXh, static_cast<size_t>(M) * K * 2);
        at::cuda::launch_hgemm_wrows(dWh, dX, dY, M, K, N, dXh, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> Y = host(dY, static_cast<size_t>(M) * N);
        double num = 0, den = 0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double r = 0;
                for (int k = 0; k < K; ++k) r += static_cast<double>(wf[static_cast<size_t>(n) * K + k]) * X[static_cast<size_t>(m) * K + k];
                const double d = Y[static_cast<size_t>(m) * N + n] - r;
                num += d * d;
                den += r * r;
            }
        ASSERT_LT(std::sqrt(num / den), 5e-3) << "hgemm type " << qt;
        cudaFree(dW); cudaFree(dWh); cudaFree(dX); cudaFree(dY); cudaFree(dXh);
    }
    EXPECT_FALSE(at::cuda::launch_dequant_rows_to_fp16(3, nullptr, 0, nullptr, 256, 4, nullptr));
}

TEST(BatchDecodeCuda, FlashDecodePerSlot) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    // ctx 3000: 16 кусков длиннее 64 позиций; 600 — куски по <= 64
    for (auto hc : {std::pair<int, int>{64, 600}, {128, 600}, {256, 600}, {128, 3000}}) {
        const int hd = hc.first, ctx = hc.second;
        const int S = 3, nh = 4, nkv = 2, kv_dim = nkv * hd, B = 2;
        std::mt19937 rng(hd + ctx);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<std::vector<float>> Kc(S, std::vector<float>(static_cast<size_t>(ctx) * kv_dim)),
            Vc(S, std::vector<float>(static_cast<size_t>(ctx) * kv_dim));
        std::vector<float*> kp(S), vp(S);
        for (int s = 0; s < S; ++s) {
            for (auto& v : Kc[s]) v = nd(rng);
            for (auto& v : Vc[s]) v = nd(rng);
            kp[s] = dev(Kc[s]);
            vp[s] = dev(Vc[s]);
        }
        std::vector<int> slots = {2, 0}, pos = {ctx - 1, 17};
        std::vector<float> Q(static_cast<size_t>(B) * nh * hd);
        for (auto& v : Q) v = nd(rng);
        float** dkt = dev(kp);
        float** dvt = dev(vp);
        int* ds = dev(slots);
        int* dp = dev(pos);
        float* dQ = dev(Q);
        const int sp = at::cuda::batch_flash_num_splits(ctx);
        float *dO, *pO, *pL, *pM;
        cudaMalloc(&dO, Q.size() * 4);
        cudaMalloc(&pO, static_cast<size_t>(B) * sp * nh * hd * 4);
        cudaMalloc(&pL, static_cast<size_t>(B) * sp * nh * 4);
        cudaMalloc(&pM, static_cast<size_t>(B) * sp * nh * 4);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        ASSERT_TRUE(at::cuda::launch_batch_flash_decode(dQ, dkt, dvt, ds, dp, dO, pO, pL, pM, B, nh, nkv, hd, ctx, scale, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> O = host(dO, Q.size());
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < nh; ++h) {
                const int kh = h / (nh / nkv), T = pos[b] + 1;
                const auto& K = Kc[slots[b]];
                const auto& V = Vc[slots[b]];
                std::vector<double> sc(T);
                double mx = -1e300;
                for (int t = 0; t < T; ++t) {
                    double d = 0;
                    for (int i = 0; i < hd; ++i)
                        d += Q[(static_cast<size_t>(b) * nh + h) * hd + i] * K[static_cast<size_t>(t) * kv_dim + kh * hd + i];
                    sc[t] = d * scale;
                    mx = std::max(mx, sc[t]);
                }
                double sum = 0;
                for (auto& v : sc) { v = std::exp(v - mx); sum += v; }
                for (int i = 0; i < hd; ++i) {
                    double o = 0;
                    for (int t = 0; t < T; ++t) o += sc[t] * V[static_cast<size_t>(t) * kv_dim + kh * hd + i];
                    o /= sum;
                    ASSERT_NEAR(O[(static_cast<size_t>(b) * nh + h) * hd + i], o, 1e-4)
                        << "hd " << hd << " row " << b << " head " << h << " dim " << i;
                }
            }
        // каждая строка, посчитанная одна (B = 1), побитово равна строке батча
        for (int b = 0; b < B; ++b) {
            float* dO1 = nullptr;
            cudaMalloc(&dO1, static_cast<size_t>(nh) * hd * 4);
            ASSERT_TRUE(at::cuda::launch_batch_flash_decode(dQ + static_cast<size_t>(b) * nh * hd, dkt, dvt, ds + b,
                                                            dp + b, dO1, pO, pL, pM, 1, nh, nkv, hd, ctx, scale,
                                                            nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> O1 = host(dO1, static_cast<size_t>(nh) * hd);
            ASSERT_EQ(std::memcmp(O1.data(), O.data() + static_cast<size_t>(b) * nh * hd, O1.size() * 4), 0)
                << "hd " << hd << " ctx " << ctx << " row " << b << ": B = 1 differs from B = 2";
            cudaFree(dO1);
        }
        EXPECT_FALSE(at::cuda::launch_batch_flash_decode(dQ, dkt, dvt, ds, dp, dO, pO, pL, pM, B, nh, nkv, 288, ctx,
                                                         scale, nullptr));
        for (int s = 0; s < S; ++s) { cudaFree(kp[s]); cudaFree(vp[s]); }
        cudaFree(dkt); cudaFree(dvt); cudaFree(ds); cudaFree(dp); cudaFree(dQ);
        cudaFree(dO); cudaFree(pO); cudaFree(pL); cudaFree(pM);
    }
}

TEST(BatchDecodeCuda, QkNormRopeKvWriteMatchesSingle) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    for (bool neox : {false, true})
        for (bool qkn : {false, true}) {
            const int S = 2, ctx = 40, nh = 8, nkv = 2, hd = 128, q_dim = nh * hd, kv_dim = nkv * hd, B = 2;
            std::mt19937 rng(neox * 2 + qkn);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> Q(static_cast<size_t>(B) * q_dim), K(static_cast<size_t>(B) * kv_dim),
                V(static_cast<size_t>(B) * kv_dim), qn(hd), kn(hd);
            for (auto* v : {&Q, &K, &V, &qn, &kn}) for (auto& x : *v) x = nd(rng);
            std::vector<int> slots = {1, 0}, pos = {33, 5};
            std::vector<float> zero(static_cast<size_t>(ctx) * kv_dim, 0.0f);
            std::vector<float*> kp = {dev(zero), dev(zero)}, vp = {dev(zero), dev(zero)};
            float** dkt = dev(kp);
            float** dvt = dev(vp);
            int* ds = dev(slots);
            int* dp = dev(pos);
            float *dQ = dev(Q), *dK = dev(K), *dV = dev(V), *dqn = dev(qn), *dkn = dev(kn);
            at::cuda::launch_batch_qknorm_rope_kvwrite(dQ, dK, dV, qkn ? dqn : nullptr, qkn ? dkn : nullptr, dkt, dvt,
                                                       ds, dp, B, nh, nkv, hd, 1e6f, 1e-6f, false, neox, 1.0f, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<float> Qb = host(dQ, Q.size());
            for (int b = 0; b < B; ++b) {
                std::vector<float> q1(Q.begin() + b * q_dim, Q.begin() + (b + 1) * q_dim),
                    k1(K.begin() + b * kv_dim, K.begin() + (b + 1) * kv_dim),
                    v1(V.begin() + b * kv_dim, V.begin() + (b + 1) * kv_dim);
                float *rq = dev(q1), *rk = dev(k1), *rv = dev(v1), *rkc = dev(zero), *rvc = dev(zero);
                at::cuda::launch_fused_qknorm_rope_kvwrite(rq, rk, rv, qkn ? dqn : nullptr, qkn ? dkn : nullptr, rkc, rvc,
                                                           nh, nkv, hd, pos[b], 1e6f, 1e-6f, false, pos[b], neox, nullptr, 1.0f);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                std::vector<float> qr = host(rq, q1.size()), kcr = host(rkc, zero.size()), vcr = host(rvc, zero.size());
                std::vector<float> kcb = host(kp[slots[b]], zero.size()), vcb = host(vp[slots[b]], zero.size());
                for (int i = 0; i < q_dim; ++i) ASSERT_NEAR(Qb[b * q_dim + i], qr[i], 1e-5) << "q " << i;
                const size_t off = static_cast<size_t>(pos[b]) * kv_dim;
                for (int i = 0; i < kv_dim; ++i) {
                    ASSERT_NEAR(kcb[off + i], kcr[off + i], 1e-5) << "k cache " << i;
                    ASSERT_EQ(vcb[off + i], vcr[off + i]) << "v cache " << i;
                }
                for (float* p : {rq, rk, rv, rkc, rvc}) cudaFree(p);
            }
            for (float* p : {kp[0], kp[1], vp[0], vp[1], dQ, dK, dV, dqn, dkn}) cudaFree(p);
            cudaFree(dkt); cudaFree(dvt); cudaFree(ds); cudaFree(dp);
        }
}

TEST(BatchDecodeCuda, PenaltyArgmaxMatchesCpu) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    const int B = 4, V = 5003, PM = 8;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> L(static_cast<size_t>(B) * V);
    for (auto& v : L) v = nd(rng);
    L[0 * V + 4000] = 9.0f; L[0 * V + 17] = 9.0f;                 // равенство: меньший индекс
    for (int i = 0; i < V; ++i) L[1 * V + i] = std::nanf("");      // все NaN → -1
    L[2 * V + 100] = 50.0f; L[2 * V + 3] = 49.0f;                  // штраф 100 → выигрывает 3
    L[2 * V + 7] = std::nanf("");
    for (int i = 0; i < V; ++i) L[3 * V + i] = -INFINITY;          // все -inf → -1
    std::vector<int> pt(B * PM, 0), pc = {0, 0, 2, 0};
    pt[2 * PM + 0] = 100; pt[2 * PM + 1] = 5;
    std::vector<float> pen = {1.0f, 1.0f, 1.3f, 1.0f};
    float* dL = dev(L);
    int *dpt = dev(pt), *dpc = dev(pc), *dout;
    float* dpen = dev(pen);
    cudaMalloc(&dout, B * 4);
    at::cuda::launch_batch_penalty_argmax(dL, B, V, dpt, dpc, dpen, PM, dout, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<int> out = host(dout, B);
    std::vector<float> Lp = host(dL, L.size());
    EXPECT_EQ(out[0], 17);
    EXPECT_EQ(out[1], -1);
    EXPECT_EQ(out[2], 3);
    EXPECT_EQ(out[3], -1);
    EXPECT_FLOAT_EQ(Lp[2 * V + 100], 50.0f / 1.3f);
    const float l5 = L[2 * V + 5];
    EXPECT_FLOAT_EQ(Lp[2 * V + 5], l5 > 0 ? l5 / 1.3f : l5 * 1.3f);
    cudaFree(dL); cudaFree(dpt); cudaFree(dpc); cudaFree(dpen); cudaFree(dout);
}

// Скользящее окно (swa): запрос на позиции p видит ключи [p - swa + 1, p] — против double.
TEST(BatchDecodeCuda, PrefillAttentionSlidingWindow) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    for (int hd : {64, 128}) {
        const int S = 80, past = 20, nh = 4, nkv = 2, swa = 33, T = S + past;
        const int q_dim = nh * hd, kv_dim = nkv * hd;
        std::mt19937 rng(77 + hd);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> Q(static_cast<size_t>(S) * q_dim), K(static_cast<size_t>(T) * kv_dim),
            V(static_cast<size_t>(T) * kv_dim);
        for (auto* v : {&Q, &K, &V}) for (auto& x : *v) x = nd(rng);
        float *dQ = dev(Q), *dK = dev(K), *dV = dev(V), *dO;
        cudaMalloc(&dO, Q.size() * 4);
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        void* ws = nullptr;
        size_t cap = 0;
        ASSERT_TRUE(at::cuda::launch_prefill_attention(dQ, dK, dV, dO, S, T, nh, nkv, hd, past, scale, swa, &ws, &cap,
                                                       nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> Og = host(dO, Q.size());
        double num = 0, den = 0;
        for (int i = 0; i < S; ++i)
            for (int h = 0; h < nh; ++h) {
                const int p = past + i, lo = std::max(0, p - swa + 1), g = h / (nh / nkv);
                std::vector<double> w(p - lo + 1);
                double mx = -1e300, sum = 0;
                for (int t = lo; t <= p; ++t) {
                    double d = 0;
                    for (int k = 0; k < hd; ++k)
                        d += static_cast<double>(Q[static_cast<size_t>(i) * q_dim + h * hd + k]) * K[static_cast<size_t>(t) * kv_dim + g * hd + k];
                    w[t - lo] = d * scale;
                    mx = std::max(mx, w[t - lo]);
                }
                for (auto& x : w) { x = std::exp(x - mx); sum += x; }
                for (int k = 0; k < hd; ++k) {
                    double o = 0;
                    for (int t = lo; t <= p; ++t) o += w[t - lo] * V[static_cast<size_t>(t) * kv_dim + g * hd + k];
                    o /= sum;
                    const double d = Og[static_cast<size_t>(i) * q_dim + h * hd + k] - o;
                    num += d * d;
                    den += o * o;
                }
            }
        EXPECT_LT(std::sqrt(num / den), 5e-3) << "hd " << hd;
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
        if (ws) cudaFree(ws);
    }
}

TEST(BatchDecodeCuda, PrefillAttentionMatchesOldKernel) {
    if (!have_gpu()) GTEST_SKIP() << "no CUDA device";
    struct Case { int S, past, nh, nkv, hd; };
    // последний случай делится на куски запросов (оценки > 256 МБ)
    for (Case c : {Case{37, 0, 8, 2, 128}, Case{100, 50, 4, 4, 64}, Case{64, 10, 8, 4, 256},
                   Case{1, 200, 32, 8, 128}, Case{1000, 3096, 32, 8, 128}, Case{70, 30, 4, 2, 96}}) {
        const int T = c.S + c.past, q_dim = c.nh * c.hd, kv_dim = c.nkv * c.hd;
        std::mt19937 rng(c.S * 7 + c.hd);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> Q(static_cast<size_t>(c.S) * q_dim), K(static_cast<size_t>(T) * kv_dim),
            V(static_cast<size_t>(T) * kv_dim);
        for (auto* v : {&Q, &K, &V}) for (auto& x : *v) x = nd(rng);
        float *dQ = dev(Q), *dK = dev(K), *dV = dev(V), *dOn, *dOo;
        cudaMalloc(&dOn, Q.size() * 4);
        cudaMalloc(&dOo, Q.size() * 4);
        const float scale = 1.0f / std::sqrt(static_cast<float>(c.hd));
        void* ws = nullptr;
        size_t cap = 0;
        ASSERT_TRUE(at::cuda::launch_prefill_attention(dQ, dK, dV, dOn, c.S, T, c.nh, c.nkv, c.hd, c.past, scale, 0,
                                                       &ws, &cap, nullptr));
        at::cuda::launch_causal_attention(dQ, dK, dV, dOo, c.S, T, c.nh, c.nkv, c.hd, c.past, scale, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> On = host(dOn, Q.size()), Oo = host(dOo, Q.size());
        double num = 0, den = 0, mx = 0;
        for (size_t i = 0; i < On.size(); ++i) {
            const double d = On[i] - Oo[i];
            num += d * d;
            den += static_cast<double>(Oo[i]) * Oo[i];
            mx = std::max(mx, std::fabs(d));
        }
        EXPECT_LT(std::sqrt(num / den), 1e-2) << "S " << c.S << " past " << c.past << " hd " << c.hd << " max " << mx;
        for (float* p : {dQ, dK, dV, dOn, dOo}) cudaFree(p);
        if (ws) cudaFree(ws);
    }
}
