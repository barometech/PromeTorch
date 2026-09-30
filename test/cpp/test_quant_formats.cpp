// ============================================================================
// Quantization formats & kernels — regression tests (audit A12, baseline 1fe1c4a)
//
// * GGML dequant (torch/io/gguf_dequant.h) vs an INDEPENDENT per-element reference
//   written from the GGML block layouts (gguf-py quants.py / ggml-quants.c,
//   llama.cpp 7fe450e1): every product d*sc*q is exact in fp32, so the comparison
//   is bit-exact. Golden FNV-1a anchors were produced by gguf-py 0.19.0.
// * CPU GEMV kernels (torch/io/cpu_quant_gemv.h, q8_soa_repack.h) vs an FP64
//   reference with operation-derived tolerances.
// * torch/quantization: PTQ convert, fake-quant saturation, observers, INT4/NF4,
//   Linear4bit autograd/state_dict, QAT input gradient, quantized module state.
// ============================================================================
#include <gtest/gtest.h>

#include "aten/src/ATen/ATen.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/io/cpu_quant_gemv.h"
#include "torch/io/gguf_dequant.h"
#include "torch/io/q8_soa_repack.h"
#include "torch/nn/nn.h"
#include "torch/nn/modules/quantized.h"
#include "torch/quantization/qat.h"
#include "torch/quantization/quant4.h"
#include "torch/quantization/quantization.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using at::Tensor;
namespace gg = torch::io::gguf;
namespace cq = torch::io::cpu_quant;
namespace tq = torch::quantization;

namespace {

// ---------------------------------------------------------------- reference
float ref_f16(uint16_t h) {  // exact IEEE binary16 -> binary32, written independently
    const int s = h >> 15, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else v = std::ldexp(static_cast<float>(m | 0x400), e - 25);
    return s ? -v : v;
}
uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

// 6-bit scale/min of K-quant sub-block j (gguf-py Q4_K.get_scale_min)
void ref_k4_scale_min(const uint8_t* s12, int j, int& sc, int& mn) {
    if (j < 4) { sc = s12[j] & 0x3F; mn = s12[4 + j] & 0x3F; }
    else {
        sc = (s12[8 + j - 4] & 0x0F) | ((s12[j - 4] >> 2) & 0x30);
        mn = (s12[8 + j - 4] >> 4) | ((s12[j] >> 2) & 0x30);
    }
}

// Reference dequant of one block; returns element e (0..block_elems-1).
float ref_elem(gg::GGMLType t, const uint8_t* b, int e) {
    switch (t) {
    case gg::GGML_TYPE_Q3_K: {  // hmask[32] qs[64] scales[12] d
        const int s = e / 16;
        const int lo = s < 8 ? (b[96 + s] & 0xF) : (b[96 + s - 8] >> 4);
        const int hi = (b[96 + 8 + s % 4] >> (2 * (s / 4))) & 3;
        const int sc = (lo | (hi << 4)) - 32;
        const int h = e / 128, j = (e % 128) / 32, l = e % 32;
        const int q2 = (b[32 + h * 32 + l] >> (2 * j)) & 3;
        const int hb = (b[l] >> (e / 32)) & 1;  // hmask bit (e/32) of hmask[e%32]
        return (ref_f16(rd16(b + 108)) * static_cast<float>(sc)) * static_cast<float>(q2 - (hb ? 0 : 4));
    }
    case gg::GGML_TYPE_Q2_K: {  // scales[16] qs[64] d dmin
        const int s = e / 16, h = e / 128, j = (e % 128) / 32, l = e % 32;
        const int q = (b[16 + h * 32 + l] >> (2 * j)) & 3;
        return (ref_f16(rd16(b + 80)) * static_cast<float>(b[s] & 0xF)) * static_cast<float>(q) -
               ref_f16(rd16(b + 82)) * static_cast<float>(b[s] >> 4);
    }
    case gg::GGML_TYPE_Q4_K:
    case gg::GGML_TYPE_Q5_K: {  // d dmin scales[12] (qh[32]) qs[128]
        const bool q5 = t == gg::GGML_TYPE_Q5_K;
        const int sb = e / 32, l = e % 32;
        int sc, mn; ref_k4_scale_min(b + 4, sb, sc, mn);
        const uint8_t* qs = b + (q5 ? 48 : 16);
        int q = (qs[(sb / 2) * 32 + l] >> (4 * (sb & 1))) & 0xF;
        if (q5) q += ((b[16 + l] >> sb) & 1) << 4;
        return (ref_f16(rd16(b)) * static_cast<float>(sc)) * static_cast<float>(q) -
               ref_f16(rd16(b + 2)) * static_cast<float>(mn);
    }
    case gg::GGML_TYPE_Q6_K: {  // ql[128] qh[64] scales[16] d
        const int h = e / 128, r = e % 128;
        const int nib = (b[h * 64 + r % 64] >> (4 * (r / 64))) & 0xF;
        const int hb = (b[128 + h * 32 + r % 32] >> (2 * (r / 32))) & 3;
        const int q = (nib | (hb << 4)) - 32;
        return (ref_f16(rd16(b + 208)) * static_cast<float>(static_cast<int8_t>(b[192 + e / 16]))) * static_cast<float>(q);
    }
    case gg::GGML_TYPE_Q8_0:
        return static_cast<float>(static_cast<int8_t>(b[2 + e])) * ref_f16(rd16(b));
    case gg::GGML_TYPE_Q4_0: {
        const int q = e < 16 ? (b[2 + e] & 0xF) : (b[2 + e - 16] >> 4);
        return static_cast<float>(q - 8) * ref_f16(rd16(b));
    }
    default: return std::numeric_limits<float>::quiet_NaN();
    }
}

bool same_bits(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint32_t x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4);
    return x == y;
}

std::vector<uint8_t> random_blocks(gg::GGMLType t, int nblocks, uint32_t seed) {
    const int64_t bb = gg::ggml_type_block_bytes(t);
    std::mt19937 rng(seed);
    std::vector<uint8_t> v(nblocks * bb);
    for (auto& x : v) x = static_cast<uint8_t>(rng());
    // finite fp16 scales (0x3C00 +- small), keep sign bit random
    std::uniform_int_distribution<int> mant(0, 0x3FF), ex(0x08, 0x1A);
    auto fp16 = [&]() { return static_cast<uint16_t>((rng() & 0x8000) | (ex(rng) << 10) | mant(rng)); };
    for (int i = 0; i < nblocks; ++i) {
        uint8_t* b = v.data() + i * bb;
        auto put = [&](int off) { uint16_t h = fp16(); b[off] = h & 0xFF; b[off + 1] = h >> 8; };
        switch (t) {
            case gg::GGML_TYPE_Q3_K: put(108); break;
            case gg::GGML_TYPE_Q2_K: put(80); put(82); break;
            case gg::GGML_TYPE_Q6_K: put(208); break;
            case gg::GGML_TYPE_Q4_K: case gg::GGML_TYPE_Q5_K: put(0); put(2); break;
            default: put(0); break;
        }
    }
    return v;
}

// deterministic blocks shared with repro/A12/golden_anchors.py
std::vector<uint8_t> golden_blocks(gg::GGMLType t, int nblocks) {
    const int64_t bb = gg::ggml_type_block_bytes(t);
    std::vector<uint8_t> out;
    for (int b = 0; b < nblocks; ++b) {
        std::vector<uint8_t> blk(bb);
        for (int i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(((i * 131 + 7 + b * 29) ^ (i >> 3)) & 0xFF);
        auto put = [&](int off, uint16_t h) { blk[off] = h & 0xFF; blk[off + 1] = h >> 8; };
        switch (t) {
            case gg::GGML_TYPE_Q3_K: put(108, 0x2E66); break;
            case gg::GGML_TYPE_Q2_K: put(80, 0x2E66); put(82, 0x2A3D); break;
            case gg::GGML_TYPE_Q6_K: put(208, 0x2E66); break;
            case gg::GGML_TYPE_Q4_K: case gg::GGML_TYPE_Q5_K: put(0, 0x2E66); put(2, 0x2A3D); break;
            default: put(0, 0x2E66); break;
        }
        out.insert(out.end(), blk.begin(), blk.end());
    }
    return out;
}

uint64_t fnv1a64(const void* p, size_t n) {
    const uint8_t* c = static_cast<const uint8_t*>(p);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) { h ^= c[i]; h *= 0x100000001b3ULL; }
    return h;
}

void expect_dequant_matches_reference(gg::GGMLType t, const std::vector<uint8_t>& blocks) {
    const int64_t be = gg::ggml_block_size(t), bb = gg::ggml_type_block_bytes(t);
    const int64_t nb = static_cast<int64_t>(blocks.size()) / bb, n = nb * be;
    std::vector<float> y(n, -12345.f);
    gg::dequantize(t, blocks.data(), y.data(), n);
    int64_t bad = 0, first = -1;
    for (int64_t i = 0; i < n; ++i) {
        const float r = ref_elem(t, blocks.data() + (i / be) * bb, static_cast<int>(i % be));
        if (!same_bits(y[i], r)) { if (first < 0) first = i; ++bad; }
    }
    EXPECT_EQ(bad, 0) << gg::ggml_type_name(t) << ": " << bad << "/" << n
                      << " elements differ from the GGML layout, first at " << first;
}

}  // namespace

// ============================================================================
// GGML dequantization
// ============================================================================

// R20: hmask bit b of hmask[l] belongs to element 32*b + l. One set bit per block:
// with qs=0 and all scales +1, GGML yields 0 at that element and -4 elsewhere.
TEST(GgufDequant, Q3K_HmaskBitMapsToOneElement) {
    for (int p = 0; p < 256; ++p) {
        uint8_t blk[110] = {0};
        blk[p % 32] = static_cast<uint8_t>(1u << (p / 32));
        for (int i = 0; i < 8; ++i) blk[96 + i] = 0x11;   // low nibbles of all 16 scales = 1
        for (int i = 0; i < 4; ++i) blk[104 + i] = 0xAA;  // high 2 bits = 2 -> scale 33 -> +1
        blk[108] = 0x00; blk[109] = 0x3C;                 // d = 1.0
        float y[256];
        gg::dequantize_q3_k(blk, y, 256);
        int bad = 0;
        for (int e = 0; e < 256; ++e) bad += y[e] != (e == p ? 0.0f : -4.0f);
        ASSERT_EQ(bad, 0) << "hmask bit " << p / 32 << " of byte " << p % 32 << " (element " << p << ")";
    }
}

TEST(GgufDequant, Q3K_RandomBlocksMatchReference) {
    expect_dequant_matches_reference(gg::GGML_TYPE_Q3_K, random_blocks(gg::GGML_TYPE_Q3_K, 64, 11));
}

// Q2_K: byte l of each 32-byte half holds elements l, l+32, l+64, l+96 (bit pairs).
TEST(GgufDequant, Q2K_TwoBitFieldLayout) {
    for (int f = 0; f < 256; ++f) {  // byte f/4 (0..63), shift 2*(f%4)
        uint8_t blk[84] = {0};
        for (int i = 0; i < 16; ++i) blk[i] = 0x01;   // scale 1, min 0
        blk[16 + f / 4] = static_cast<uint8_t>(3u << (2 * (f % 4)));
        blk[80] = 0x00; blk[81] = 0x3C;               // d = 1
        blk[82] = 0x00; blk[83] = 0x3C;               // dmin = 1 (unused: mins are 0)
        const int byte = f / 4, j = f % 4;
        const int expect_e = (byte / 32) * 128 + j * 32 + byte % 32;
        float y[256];
        gg::dequantize_q2_k(blk, y, 256);
        int bad = 0;
        for (int e = 0; e < 256; ++e) bad += y[e] != (e == expect_e ? 3.0f : 0.0f);
        ASSERT_EQ(bad, 0) << "qs byte " << byte << " shift " << 2 * j << " must map to element " << expect_e;
    }
}

TEST(GgufDequant, Q2K_RandomBlocksMatchReference) {
    expect_dequant_matches_reference(gg::GGML_TYPE_Q2_K, random_blocks(gg::GGML_TYPE_Q2_K, 64, 12));
}

TEST(GgufDequant, OtherFormatsMatchReference) {
    for (auto t : {gg::GGML_TYPE_Q4_K, gg::GGML_TYPE_Q5_K, gg::GGML_TYPE_Q6_K, gg::GGML_TYPE_Q8_0,
                   gg::GGML_TYPE_Q4_0}) {
        expect_dequant_matches_reference(t, random_blocks(t, 64, 100 + static_cast<uint32_t>(t)));
    }
}

// Anchors produced by gguf-py 0.19.0 (repro/A12/golden_anchors.py): FNV-1a of the float32
// output bytes of 3 deterministic blocks + 5 sample bit patterns (elements 0,37,50,71,n-1).
TEST(GgufDequant, GoldenAnchorsFromGgufPy) {
    struct G { gg::GGMLType t; uint64_t h; uint32_t s[5]; };
    const G g[] = {
        {gg::GGML_TYPE_Q2_K, 0x63108b926a836b19ULL, {0x3f332800u, 0x3fa65c00u, 0xbee09400u, 0xbd47a000u, 0x40144900u}},
        {gg::GGML_TYPE_Q3_K, 0x59057fc48578ab54ULL, {0x40532600u, 0x80000000u, 0xbf4cc000u, 0xc0a32900u, 0x3fd98c00u}},
        {gg::GGML_TYPE_Q4_K, 0x0f8adba6c358a54cULL, {0x410091c0u, 0x41c58090u, 0x4137db20u, 0x41b9ea40u, 0x42244530u}},
        {gg::GGML_TYPE_Q5_K, 0xbe3559a6671ba106ULL, {0x41f6a3e0u, 0x402c5c80u, 0x41c58090u, 0x4254eda0u, 0x429db778u}},
        {gg::GGML_TYPE_Q6_K, 0x0c0e66641e131d48ULL, {0x435a7258u, 0xc2edf120u, 0xc31729c0u, 0xc32c7538u, 0x42d0f2f0u}},
        {gg::GGML_TYPE_Q8_0, 0x5df0608b29f27804ULL, {0x3fa65c00u, 0xc0e32500u, 0x411cc300u, 0xc05ff200u, 0x404cc000u}},
        {gg::GGML_TYPE_Q4_0, 0x6d318e201eeb6af7ULL, {0x3efff000u, 0x3dccc000u, 0xbefff000u, 0x3efff000u, 0x3f332800u}},
    };
    for (const auto& a : g) {
        auto blocks = golden_blocks(a.t, 3);
        const int64_t n = 3 * gg::ggml_block_size(a.t);
        std::vector<float> y(n);
        gg::dequantize(a.t, blocks.data(), y.data(), n);
        EXPECT_EQ(fnv1a64(y.data(), y.size() * 4), a.h) << gg::ggml_type_name(a.t);
        const int64_t idx[5] = {0, 37, 50, 71, n - 1};
        for (int k = 0; k < 5; ++k) {
            uint32_t bits; std::memcpy(&bits, &y[idx[k]], 4);
            EXPECT_EQ(bits, a.s[k]) << gg::ggml_type_name(a.t) << " element " << idx[k];
        }
    }
}

TEST(GgufDequant, F16AndBF16Exhaustive) {
    std::vector<uint16_t> all(65536);
    for (int i = 0; i < 65536; ++i) all[i] = static_cast<uint16_t>(i);
    std::vector<float> f(65536), b(65536);
    gg::dequantize(gg::GGML_TYPE_F16, all.data(), f.data(), 65536);
    gg::dequantize(gg::GGML_TYPE_BF16, all.data(), b.data(), 65536);
    int bad_f = 0, bad_b = 0;
    for (int i = 0; i < 65536; ++i) {
        bad_f += !same_bits(f[i], ref_f16(all[i]));
        const uint32_t bits = static_cast<uint32_t>(all[i]) << 16;
        float rb; std::memcpy(&rb, &bits, 4);
        bad_b += !same_bits(b[i], rb);
    }
    EXPECT_EQ(bad_f, 0);
    EXPECT_EQ(bad_b, 0);
}

TEST(GgufDequant, UndeclaredFormatsRefuseExplicitly) {
    for (auto t : {gg::GGML_TYPE_Q4_1, gg::GGML_TYPE_Q5_0, gg::GGML_TYPE_Q5_1, gg::GGML_TYPE_IQ2_XXS}) {
        EXPECT_FALSE(gg::is_type_supported(t));
        std::vector<uint8_t> blk(64, 0);
        float y[32];
        EXPECT_THROW(gg::dequantize(t, blk.data(), y, 32), std::runtime_error);
    }
}

