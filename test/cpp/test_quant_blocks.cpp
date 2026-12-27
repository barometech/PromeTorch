// ============================================================================
// test_quant_blocks.cpp — раскладка квантов батчевого декода на процессоре.
//
// Ядро батчевого декода (aten/src/ATen/cuda/BatchDecode.cu) деквантизует
// суперблок из 256 значений одной варпой: нить lane отдаёт 8 значений и их
// позиции (aten/src/ATen/cuda/QuantBlocks.cuh, __host__ __device__). Здесь те же
// функции вызываются на процессоре для всех 32 нитей и сверяются с эталонной
// деквантизацией torch/io/gguf_dequant.h: позиции покрывают 0..255 ровно по
// разу, значения совпадают побитово. Видеокарта не нужна.
// ============================================================================

#include <gtest/gtest.h>

#include "aten/src/ATen/cuda/QuantBlocks.cuh"
#include "torch/io/gguf_dequant.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace qb = at::cuda::qb;
namespace gg = torch::io::gguf;

namespace {

// Случайное «разумное» fp16 (нормальное число 2^-10..2^1, любой знак).
uint16_t rand_half(std::mt19937& rng) {
    std::uniform_int_distribution<int> e(5, 16), m(0, 1023), s(0, 1);
    return static_cast<uint16_t>((s(rng) << 15) | (e(rng) << 10) | m(rng));
}

void put16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }

// Случайный суперблок с корректными полями-масштабами для типа qt.
std::vector<uint8_t> make_sb(int qt, std::mt19937& rng) {
    std::vector<uint8_t> b(qb::sb_bytes(qt));
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& x : b) x = static_cast<uint8_t>(byte(rng));
    switch (qt) {
        case qb::QT_Q4_K:
        case qb::QT_Q5_K:
            put16(b.data(), rand_half(rng));
            put16(b.data() + 2, rand_half(rng));
            break;
        case qb::QT_Q6_K:
            put16(b.data() + 208, rand_half(rng));
            break;
        case qb::QT_Q8_0:
            for (int i = 0; i < 8; ++i) put16(b.data() + 34 * i, rand_half(rng));
            break;
        case qb::QT_Q4_0:
            for (int i = 0; i < 8; ++i) put16(b.data() + 18 * i, rand_half(rng));
            break;
        case qb::QT_F16:
            for (int i = 0; i < 256; ++i) put16(b.data() + 2 * i, rand_half(rng));
            break;
    }
    return b;
}

template <int QT>
void check_type(gg::GGMLType gt, int trials) {
    std::mt19937 rng(1234 + QT);
    for (int t = 0; t < trials; ++t) {
        std::vector<uint8_t> sb = make_sb(QT, rng);
        std::vector<float> ref(256);
        gg::dequantize(gt, sb.data(), ref.data(), 256);

        std::vector<float> got(256, std::nanf(""));
        std::vector<int> hits(256, 0);
        for (int lane = 0; lane < 32; ++lane) {
            float v[8];
            int idx[8];
            qb::dq8<QT>(sb.data(), lane, v, idx);
            for (int i = 0; i < 8; ++i) {
                ASSERT_GE(idx[i], 0);
                ASSERT_LT(idx[i], 256);
                hits[idx[i]]++;
                got[idx[i]] = v[i];
            }
        }
        for (int k = 0; k < 256; ++k) {
            ASSERT_EQ(hits[k], 1) << "type " << QT << " position " << k;
            uint32_t a, b;
            std::memcpy(&a, &ref[k], 4);
            std::memcpy(&b, &got[k], 4);
            ASSERT_EQ(a, b) << "type " << QT << " trial " << t << " position " << k
                            << ": ref " << ref[k] << " got " << got[k];
        }
    }
}

}  // namespace

TEST(QuantBlocks, SuperblockBytes) {
    EXPECT_EQ(qb::sb_bytes(qb::QT_Q4_K), 144);
    EXPECT_EQ(qb::sb_bytes(qb::QT_Q5_K), 176);
    EXPECT_EQ(qb::sb_bytes(qb::QT_Q6_K), 210);
    EXPECT_EQ(qb::sb_bytes(qb::QT_Q8_0), 8 * 34);
    EXPECT_EQ(qb::sb_bytes(qb::QT_Q4_0), 8 * 18);
    EXPECT_EQ(qb::sb_bytes(qb::QT_F16), 512);
    EXPECT_FALSE(qb::supported(3));   // Q4_1
    EXPECT_FALSE(qb::supported(6));   // Q5_0
}

TEST(QuantBlocks, HalfToFloatAllCodes) {
    for (uint32_t h = 0; h < 65536; ++h) {
        const float a = gg::fp16_to_fp32(static_cast<uint16_t>(h));
        const float b = qb::h2f(static_cast<uint16_t>(h));
        if (std::isnan(a)) {
            ASSERT_TRUE(std::isnan(b)) << h;
            continue;
        }
        uint32_t x, y;
        std::memcpy(&x, &a, 4);
        std::memcpy(&y, &b, 4);
        ASSERT_EQ(x, y) << "half code " << h;
    }
}

TEST(QuantBlocks, Q4K) { check_type<qb::QT_Q4_K>(gg::GGML_TYPE_Q4_K, 200); }
TEST(QuantBlocks, Q5K) { check_type<qb::QT_Q5_K>(gg::GGML_TYPE_Q5_K, 200); }
TEST(QuantBlocks, Q6K) { check_type<qb::QT_Q6_K>(gg::GGML_TYPE_Q6_K, 200); }
TEST(QuantBlocks, Q8_0) { check_type<qb::QT_Q8_0>(gg::GGML_TYPE_Q8_0, 200); }
TEST(QuantBlocks, Q4_0) { check_type<qb::QT_Q4_0>(gg::GGML_TYPE_Q4_0, 200); }
TEST(QuantBlocks, F16) { check_type<qb::QT_F16>(gg::GGML_TYPE_F16, 50); }

// Раскладка ядра на mma.m16n8k16 (bd_mma_kernel): нить t4 в плитке берёт
// физические позиции 4*t4..4*t4+3, которые стоят в mma на логических местах
// 2*t4, 2*t4+1, 2*t4+8, 2*t4+9; значение каждой позиции, собранное по
// формулам ядра (те же функции раскладки), равно эталонной деквантизации.
TEST(QuantBlocks, MmaFragmentLayout) {
    for (int t4 = 0; t4 < 4; ++t4) {
        EXPECT_EQ(qb::mma_phys(2 * t4), 4 * t4);
        EXPECT_EQ(qb::mma_phys(2 * t4 + 1), 4 * t4 + 1);
        EXPECT_EQ(qb::mma_phys(2 * t4 + 8), 4 * t4 + 2);
        EXPECT_EQ(qb::mma_phys(2 * t4 + 9), 4 * t4 + 3);
    }
    std::mt19937 rng(77);
    for (int trial = 0; trial < 100; ++trial) {
        // Q4_K
        {
            std::vector<uint8_t> sb = make_sb(qb::QT_Q4_K, rng);
            std::vector<float> ref(256);
            gg::dequantize(gg::GGML_TYPE_Q4_K, sb.data(), ref.data(), 256);
            const float d = qb::h2f(qb::rd16(sb.data())), dmin = qb::h2f(qb::rd16(sb.data() + 2));
            std::vector<int> hits(256, 0);
            for (int j = 0; j < 4; ++j)
                for (int hi = 0; hi < 2; ++hi)
                    for (int p = 0; p < 2; ++p)
                        for (int t4 = 0; t4 < 4; ++t4)
                            for (int i = 0; i < 4; ++i) {
                                uint8_t sc, m;
                                qb::scale_min_k4(qb::q4k_sub(j, hi), sb.data() + 4, sc, m);
                                const uint8_t byte = sb[qb::q4k_qs_off(j, p, t4) + i];
                                const int nib = hi ? (byte >> 4) : (byte & 0xF);
                                const float v = (d * sc) * nib - dmin * m;
                                const int k = qb::q4k_tile_kbase(j, hi, p) + 4 * t4 + i;
                                ASSERT_LT(k, 256);
                                hits[k]++;
                                ASSERT_NEAR(v, ref[k], 1e-6f * (1.0f + std::fabs(ref[k]))) << "Q4_K k " << k;
                            }
            for (int k = 0; k < 256; ++k) ASSERT_EQ(hits[k], 1) << "Q4_K k " << k;
        }
        // Q6_K
        {
            std::vector<uint8_t> sb = make_sb(qb::QT_Q6_K, rng);
            std::vector<float> ref(256);
            gg::dequantize(gg::GGML_TYPE_Q6_K, sb.data(), ref.data(), 256);
            const float d = qb::h2f(qb::rd16(sb.data() + 208));
            std::vector<int> hits(256, 0);
            for (int h = 0; h < 2; ++h)
                for (int l = 0; l < 2; ++l)
                    for (int qd = 0; qd < 4; ++qd)
                        for (int t4 = 0; t4 < 4; ++t4)
                            for (int i = 0; i < 4; ++i) {
                                const uint8_t ql = sb[qb::q6k_ql_off(h, 16 * l, qd & 1, t4) + i];
                                const uint8_t qh = sb[qb::q6k_qh_off(h, 16 * l, t4) + i];
                                const int q = ((qd >> 1) ? (ql >> 4) : (ql & 0xF)) | (((qh >> (2 * qd)) & 3) << 4);
                                const int8_t sc = static_cast<int8_t>(sb[192 + qb::q6k_sc_idx(h, 16 * l, qd)]);
                                const float v = d * sc * (q - 32);
                                const int k = qb::q6k_tile_kbase(h, 16 * l, qd) + 4 * t4 + i;
                                ASSERT_LT(k, 256);
                                hits[k]++;
                                ASSERT_NEAR(v, ref[k], 1e-6f * (1.0f + std::fabs(ref[k]))) << "Q6_K k " << k;
                            }
            for (int k = 0; k < 256; ++k) ASSERT_EQ(hits[k], 1) << "Q6_K k " << k;
        }
    }
}
