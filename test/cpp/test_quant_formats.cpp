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

// ggml 32-element blocks written out by hand: d = 0.5, m = -1 (fp16 0x3800 / 0xBC00);
// element j has the code j % 16 (Q4_1) or j (Q5_0, Q5_1: fifth bit in the qh word).
TEST(GgufDequant, LegacyQ41Q50Q51MatchTheFormatDefinition) {
    auto check = [](gg::GGMLType t, int nbits, bool has_m) {
        EXPECT_TRUE(gg::is_type_supported(t));
        std::vector<uint8_t> blk = {0x00, 0x38};
        if (has_m) { blk.push_back(0x00); blk.push_back(0xBC); }
        if (nbits == 5) for (uint8_t b : {0x00, 0x00, 0xFF, 0xFF}) blk.push_back(b);  // codes 16..31
        for (int j = 0; j < 16; ++j) blk.push_back(static_cast<uint8_t>(j | (j << 4)));
        ASSERT_EQ(static_cast<int64_t>(blk.size()), gg::ggml_type_block_bytes(t));
        float y[32];
        gg::dequantize(t, blk.data(), y, 32);
        for (int j = 0; j < 32; ++j) {
            const float code = static_cast<float>(nbits == 5 ? j : j % 16);
            const float want = has_m ? 0.5f * code - 1.0f : 0.5f * (code - 16.0f);
            EXPECT_EQ(y[j], want) << "type " << t << " element " << j;
        }
    };
    check(gg::GGML_TYPE_Q4_1, 4, true);
    check(gg::GGML_TYPE_Q5_0, 5, false);
    check(gg::GGML_TYPE_Q5_1, 5, true);
}

TEST(GgufDequant, UndeclaredFormatsRefuseExplicitly) {
    for (auto t : {gg::GGML_TYPE_Q8_1, gg::GGML_TYPE_IQ2_XXS}) {
        EXPECT_FALSE(gg::is_type_supported(t));
        std::vector<uint8_t> blk(64, 0);
        float y[32];
        EXPECT_THROW(gg::dequantize(t, blk.data(), y, 32), std::runtime_error);
    }
}

// ============================================================================
// CPU quantized GEMV
// ============================================================================
namespace {
struct Mat { gg::GGMLType t; int64_t N, K, rb; std::vector<uint8_t> w; std::vector<float> wf, x; };

Mat make_mat(gg::GGMLType t, int64_t N, int64_t K, uint32_t seed) {
    Mat m; m.t = t; m.N = N; m.K = K;
    const int64_t be = gg::ggml_block_size(t), bb = gg::ggml_type_block_bytes(t);
    m.rb = K / be * bb;
    m.w = random_blocks(t, static_cast<int>(N * K / be), seed);
    // bounded magnitudes: rescale fp16 scale fields to ~0.004 so dot products stay O(1)
    for (int64_t i = 0; i < N * K / be; ++i) {
        uint8_t* b = m.w.data() + i * bb;
        auto put = [&](int off, uint16_t h) { b[off] = h & 0xFF; b[off + 1] = h >> 8; };
        const uint16_t d = static_cast<uint16_t>(0x1C00 | (b[5] & 0x3FF)), dm = static_cast<uint16_t>(0x1800 | (b[6] & 0x3FF));
        switch (t) {
            case gg::GGML_TYPE_Q3_K: put(108, d); break;
            case gg::GGML_TYPE_Q2_K: put(80, d); put(82, dm); break;
            case gg::GGML_TYPE_Q6_K: put(208, d); break;
            case gg::GGML_TYPE_Q4_K: case gg::GGML_TYPE_Q5_K: put(0, d); put(2, dm); break;
            default: put(0, d); break;
        }
    }
    m.wf.resize(N * K);
    for (int64_t i = 0; i < N * K; ++i)
        m.wf[i] = ref_elem(t, m.w.data() + (i / be) * bb, static_cast<int>(i % be));
    std::mt19937 rng(seed ^ 0x9e3779b9u);
    std::normal_distribution<float> nd(0.f, 1.f);
    m.x.resize(K);
    for (auto& v : m.x) v = nd(rng);
    m.x[rng() % K] *= 40.f;  // one outlier channel
    return m;
}

// |y - W x|_fp64 <= c * (K + 16) * 2^-24 * S,  S = sum_k (|w_k| + 2|m_k|) |x_k|
// (m_k: K-quant min term, formed separately by the kernels). Q8-activation kernels are
// checked against W @ xhat (xhat = their documented per-32-block int8 rounding of x).
void expect_gemv_close(const Mat& m, const std::vector<float>& y, const std::vector<float>& xref,
                       const char* what, int64_t n_rows = -1) {
    if (n_rows < 0) n_rows = m.N;
    const double u = std::ldexp(1.0, -24);
    for (int64_t n = 0; n < n_rows; ++n) {
        double ref = 0, S = 0;
        for (int64_t k = 0; k < m.K; ++k) {
            double mk = 0;
            if (m.t == gg::GGML_TYPE_Q4_K || m.t == gg::GGML_TYPE_Q5_K || m.t == gg::GGML_TYPE_Q2_K)
                mk = 64.0 * std::ldexp(1.0, -8);  // |dmin*m| <= fp16(0x1BFF)*63 < 0.25 -> generous
            ref += static_cast<double>(m.wf[n * m.K + k]) * xref[k];
            S += (std::fabs(static_cast<double>(m.wf[n * m.K + k])) + 2 * mk) * std::fabs(static_cast<double>(xref[k]));
        }
        ASSERT_TRUE(std::isfinite(y[n])) << what << " row " << n;
        EXPECT_LE(std::fabs(y[n] - ref), 4.0 * (m.K + 16) * u * S) << what << " row " << n << " got " << y[n] << " ref " << ref;
    }
}

std::vector<float> xhat_q8_32(const std::vector<float>& x) {
    std::vector<float> h(x.size());
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0; for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
            float v = std::nearbyint(x[b * 32 + j] * id);
            h[b * 32 + j] = d * std::fmin(127.f, std::fmax(-127.f, v));
        }
    }
    return h;
}
}  // namespace

TEST(CpuQuantGemv, FloatActivationKernelsMatchReference) {
    auto q4 = make_mat(gg::GGML_TYPE_Q4_K, 7, 768, 1), q5 = make_mat(gg::GGML_TYPE_Q5_K, 7, 768, 2),
         q6 = make_mat(gg::GGML_TYPE_Q6_K, 7, 768, 3), q8 = make_mat(gg::GGML_TYPE_Q8_0, 5, 160, 4);
    std::vector<float> y;
    y.assign(q4.N, -1); cq::q4k_gemv_scalar(q4.w.data(), q4.x.data(), y.data(), q4.K, q4.N, q4.rb);
    expect_gemv_close(q4, y, q4.x, "q4k_gemv_scalar");
    y.assign(q4.N, -1); cq::q4k_gemv_k_slice_scalar(q4.w.data(), q4.x.data(), y.data(), q4.K / 256, q4.N, q4.rb);
    expect_gemv_close(q4, y, q4.x, "q4k_gemv_k_slice_scalar");
    y.assign(q5.N, -1); cq::q5k_gemv_scalar(q5.w.data(), q5.x.data(), y.data(), q5.K, q5.N, q5.rb);
    expect_gemv_close(q5, y, q5.x, "q5k_gemv_scalar");
    y.assign(q6.N, -1); cq::q6k_gemv_scalar(q6.w.data(), q6.x.data(), y.data(), q6.K, q6.N, q6.rb);
    expect_gemv_close(q6, y, q6.x, "q6k_gemv_scalar");
    y.assign(q8.N, -1); cq::q8_0_gemv_scalar(q8.w.data(), q8.x.data(), y.data(), q8.K, q8.N, q8.rb);
    expect_gemv_close(q8, y, q8.x, "q8_0_gemv_scalar");
    for (auto* m : {&q5, &q6, &q8}) {  // dispatcher (AVX2 when compiled in)
        y.assign(m->N, -1); cq::cpu_quant_gemv(m->t, m->w.data(), m->x.data(), y.data(), m->K, m->N, m->rb);
        expect_gemv_close(*m, y, m->x, "cpu_quant_gemv dispatcher");
    }
}

// Speculative-decode batched kernel for non-AVX2 builds (E2K): used an interleaved
// nibble layout instead of Q4_K's (low nibbles = even sub-block, high = odd).
TEST(CpuQuantGemv, Q4KBatchedScalarMatchesReference) {
    auto m = make_mat(gg::GGML_TYPE_Q4_K, 5, 512, 21);
    std::vector<float> xb(2 * m.K), yb(2 * m.N, -1);
    for (int b = 0; b < 2; ++b) std::memcpy(xb.data() + b * m.K, m.x.data(), m.K * 4);
    cq::q4k_gemv_batched_scalar(m.w.data(), xb.data(), yb.data(), 2, m.K, m.N, m.rb);
    for (int b = 0; b < 2; ++b)
        expect_gemv_close(m, std::vector<float>(yb.begin() + b * m.N, yb.begin() + (b + 1) * m.N), m.x,
                          "q4k_gemv_batched_scalar");
}

// dpair_buf[80*2] stack buffer overflowed for K > 256*80 (ASan: stack-buffer-overflow).
TEST(CpuQuantGemv, Q4KScalarKernelsLargeK) {
    auto m = make_mat(gg::GGML_TYPE_Q4_K, 2, 256 * 84, 31);  // 21504 = gemma3-27B ffn_down K
    std::vector<float> y(m.N, -1);
    cq::q4k_gemv_scalar(m.w.data(), m.x.data(), y.data(), m.K, m.N, m.rb);
    expect_gemv_close(m, y, m.x, "q4k_gemv_scalar K=21504");
    y.assign(m.N, -1);
    cq::q4k_gemv_k_slice_scalar(m.w.data(), m.x.data(), y.data(), m.K / 256, m.N, m.rb);
    expect_gemv_close(m, y, m.x, "q4k_gemv_k_slice_scalar K=21504");
    y.assign(m.N, -1);
    cq::q4k_gemv_batched_scalar(m.w.data(), m.x.data(), y.data(), 1, m.K, m.N, m.rb);
    expect_gemv_close(m, y, m.x, "q4k_gemv_batched_scalar K=21504");
}

#ifdef __AVX2__
TEST(CpuQuantGemv, Q8ActivationKernelsMatchInt8Contract) {
    auto m = make_mat(gg::GGML_TYPE_Q4_K, 7, 768, 41);
    const auto xh = xhat_q8_32(m.x);
    std::vector<float> y(m.N, -1);
    cq::q4k_gemv_avx2(m.w.data(), m.x.data(), y.data(), m.K, m.N, m.rb);
    expect_gemv_close(m, y, xh, "q4k_gemv_avx2");
    y.assign(m.N, -1);
    cq::q4k_gemv_avx2(m.w.data(), m.x.data(), y.data(), m.K, 1, m.rb);
    expect_gemv_close(m, y, xh, "q4k_gemv_avx2 N=1", 1);
    // PT_Q4K_V2=1 kernel: paired qs[16..31] low nibbles with x_hi and vice versa
    y.assign(m.N, -1);
    cq::q4k_gemv_sse41_v(m.w.data(), m.x.data(), y.data(), m.K, m.N, m.rb);
    expect_gemv_close(m, y, xh, "q4k_gemv_sse41_v (PT_Q4K_V2)");
    // fused Q/K/V over 3 row slices of one matrix (3 + 2 + 2 rows)
    std::vector<float> yq(3, -1), yk(2, -1), yv(2, -1);
    cq::cpu_quant_gemv_batched_qkv(12, m.w.data(), m.w.data() + 3 * m.rb, m.w.data() + 5 * m.rb, m.x.data(),
                                   yq.data(), yk.data(), yv.data(), m.K, 3, 2, 2, m.rb);
    y = {yq[0], yq[1], yq[2], yk[0], yk[1], yv[0], yv[1]};
    expect_gemv_close(m, y, xh, "cpu_quant_gemv_batched_qkv");
}
#endif

// load_quantized_to_cpu() marks Q4_0 tensors valid, PT8 maps F32 tensors to type 0;
// the decode loop calls cpu_quant_gemv() directly for every valid weight. Unknown
// types used to leave y untouched (silent garbage).
TEST(CpuQuantGemv, DispatcherComputesOrRefuses) {
    auto m = make_mat(gg::GGML_TYPE_Q4_0, 5, 160, 51);
    std::vector<float> y(m.N, -12345.f);
    cq::cpu_quant_gemv(gg::GGML_TYPE_Q4_0, m.w.data(), m.x.data(), y.data(), m.K, m.N, m.rb);
    expect_gemv_close(m, y, m.x, "cpu_quant_gemv(Q4_0)");

    std::vector<float> wf32(3 * 40), x(40), yf(3, -12345.f);
    for (size_t i = 0; i < wf32.size(); ++i) wf32[i] = 0.01f * static_cast<float>(i % 17) - 0.05f;
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * static_cast<float>(i % 7) - 0.3f;
    cq::cpu_quant_gemv(gg::GGML_TYPE_F32, wf32.data(), x.data(), yf.data(), 40, 3, 40 * 4);
    for (int n = 0; n < 3; ++n) {
        double r = 0; for (int k = 0; k < 40; ++k) r += static_cast<double>(wf32[n * 40 + k]) * x[k];
        EXPECT_NEAR(yf[n], r, 1e-5) << "F32 row " << n;
    }
    for (uint32_t t : {10u, 11u, 3u, 0x164u}) {  // Q2_K, Q3_K, Q4_1, PT8 Q4K_SOA4
        std::vector<uint8_t> w(4096, 0);
        std::vector<float> xx(256, 1.f), yy(2, -12345.f);
        EXPECT_THROW(cq::cpu_quant_gemv(t, w.data(), xx.data(), yy.data(), 256, 2, 128), std::runtime_error)
            << "type " << t;
    }
}

TEST(Q8SoA4, RepackIsLosslessAndGemvFollowsItsContract) {
    auto m = make_mat(gg::GGML_TYPE_Q4_K, 4, 512, 61);
    cq::Q8SoA4 s;
    ASSERT_TRUE(cq::repack_q4k_to_q8soa4(m.w.data(), 4, m.K, m.rb, &s));
    for (int64_t b = 0; b < m.K / 32; ++b) {
        const uint8_t* blk = s.mem + b * SOA4_GROUP_BYTES;
        const float* dw = reinterpret_cast<const float*>(blk);
        const float* dm = reinterpret_cast<const float*>(blk + 16);
        const int32_t* sq = reinterpret_cast<const int32_t*>(blk + 32);
        const int8_t* W = reinterpret_cast<const int8_t*>(blk + 48);
        for (int r = 0; r < 4; ++r) {
            int32_t sum = 0;
            for (int k = 0; k < 32; ++k) {
                const int8_t q = W[(k / 4) * 16 + r * 4 + (k % 4)];
                sum += q;
                ASSERT_TRUE(same_bits(dw[r] * static_cast<float>(q) - dm[r], m.wf[r * m.K + b * 32 + k]))
                    << "row " << r << " k " << b * 32 + k;
            }
            ASSERT_EQ(sum, sq[r]);
        }
    }
    const bool pb = cq::q8_soa4_per_block_scale_enabled();
    std::vector<uint8_t> a(m.K * 4);
    std::vector<int32_t> sa(m.K / 32);
    std::vector<float> sc(m.K / 32 + 1), y(4, -1);
    cq::q8_soa4_quant_activation(m.x.data(), m.K, a.data(), sa.data(), sc.data());
    cq::q8_soa4_gemv(&s, a.data(), sa.data(), sc.data(), y.data());
    std::vector<float> xh(m.K);  // documented activation rule (per-tensor or per-32-block absmax/127)
    auto quant = [&](int64_t i0, int64_t len) {
        float mx = 0; for (int64_t i = i0; i < i0 + len; ++i) mx = std::fmax(mx, std::fabs(m.x[i]));
        const float sa_ = mx > 0 ? mx / 127.0f : 1.0f, inv = 1.0f / sa_;
        for (int64_t i = i0; i < i0 + len; ++i) {
            long v = std::lrint(m.x[i] * inv); v = v > 127 ? 127 : (v < -127 ? -127 : v);
            xh[i] = sa_ * static_cast<float>(v);
        }
    };
    if (pb) { for (int64_t b = 0; b < m.K / 32; ++b) quant(b * 32, 32); } else { quant(0, m.K); }
    expect_gemv_close(m, y, xh, pb ? "q8_soa4_gemv per-block" : "q8_soa4_gemv per-tensor");
}

// ============================================================================
// torch/quantization
// ============================================================================
namespace {
Tensor from_vec(const std::vector<float>& v, std::vector<int64_t> shape) {
    Tensor t = at::empty(shape);
    std::memcpy(t.mutable_data_ptr<float>(), v.data(), v.size() * 4);
    return t;
}
Tensor grad_of(const Tensor& t) {
    auto* meta = t.autograd_meta();
    return (meta && meta->grad_) ? Tensor(meta->grad_) : Tensor();
}
}  // namespace

// default_per_channel_qconfig: convert() quantized per-tensor with the observer's
// averaged scale and zero_point 0 -> every negative weight became 0.
TEST(Quantization, PerChannelConvertKeepsSignedWeights) {
    const std::vector<float> W = {-1.0f, -0.5f, 0.5f, 1.0f, -2.0f, 0.0f, 1.0f, 3.0f, 0.1f, -0.1f, 0.2f, -0.2f};
    auto lin = std::make_shared<torch::nn::Linear>(4, 3);
    std::memcpy(lin->get_parameter("weight")->data().mutable_data_ptr<float>(), W.data(), 48);
    tq::quantize_model(*lin, {at::ones({2, 4})}, tq::default_per_channel_qconfig());
    const float* w = lin->get_parameter("weight")->data().data_ptr<float>();
    // PyTorch 2.6 PerChannelMinMaxObserver(quint8, per_channel_affine): max |W - fq(W)| = 0.0039215
    for (int i = 0; i < 12; ++i) EXPECT_LE(std::fabs(w[i] - W[i]), 0.0039216f) << "weight " << i;
}

// |x/scale| >= 2^31 wrapped through int32 and landed at the opposite end of the range.
TEST(Quantization, FakeQuantAndQuantizeSaturate) {
    const float s = 0.01f;
    Tensor y = tq::fake_quantize_qdq(from_vec({3e9f * s, -3e9f * s, 1.234f}, {3}), s, 0, -128, 127);
    EXPECT_EQ(y.data_ptr<float>()[0], 127 * s);
    EXPECT_EQ(y.data_ptr<float>()[1], -128 * s);
    EXPECT_FLOAT_EQ(y.data_ptr<float>()[2], 1.23f);
    auto q = tq::quantize_per_tensor(from_vec({3e8f, -3e8f, 12.3f}, {3}), 0.1, 128);
    EXPECT_EQ(q.int_repr().data_ptr<uint8_t>()[0], 255);
    EXPECT_EQ(q.int_repr().data_ptr<uint8_t>()[1], 0);
    EXPECT_EQ(q.int_repr().data_ptr<uint8_t>()[2], 251);
}

// Counts from earlier batches were re-interpreted with the new bin width instead of
// being re-binned: qparams depended on how calibration data was split (~100x scale).
TEST(Quantization, HistogramObserverIsBatchSplitInvariant) {
    std::vector<float> a(10000);
    for (int i = 0; i < 10000; ++i) a[i] = (i + 0.5f) / 10000.0f;
    std::vector<float> both = a; both.push_back(0.0f); both.push_back(100.0f);
    tq::HistogramObserver split(2048, 0, 255), whole(2048, 0, 255);
    split.forward(from_vec(a, {10000}));
    split.forward(from_vec({0.0f, 100.0f}, {2}));
    whole.forward(from_vec(both, {10002}));
    const double s1 = split.calculate_qparams().first, s2 = whole.calculate_qparams().first;
    const double bin_scale = (100.0 / 2048) / 255.0;  // one histogram bin, in scale units
    EXPECT_LE(std::fabs(s1 - s2), 2 * bin_scale) << "split " << s1 << " vs single batch " << s2;
}

TEST(Quantization, PerChannelObserverRejectsChannelCountChange) {
    tq::PerChannelMinMaxObserver o(0, 0, 255);
    o.forward(at::ones({2, 3}));
    EXPECT_THROW(o.forward(at::ones({5, 3})), std::runtime_error);
}

TEST(Quant4, Int4AndNf4RoundTripAndRefuseNonFinite) {
    const int n = 67;  // odd numel, partial last block
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = static_cast<float>((i % 15) - 7) * 0.25f;
    v[n - 1] = 1.75f;
    auto q4 = tq::quantize_int4(from_vec(v, {n}), 64);
    EXPECT_EQ(q4.packed.size(), 34u);
    Tensor r = tq::dequantize_int4(q4);
    for (int i = 0; i < n; ++i) EXPECT_EQ(r.data_ptr<float>()[i], v[i]) << i;
    const float nf4_ref[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                               -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                               0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f,
                               0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,
                               0.7229568362236023f, 1.0f};  // QLoRA / bitsandbytes NF4 codebook
    for (int i = 0; i < 16; ++i) EXPECT_TRUE(same_bits(tq::nf4_levels()[i], nf4_ref[i])) << i;
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_THROW(tq::quantize_nf4(from_vec({1.0f, inf, -0.5f}, {3}), 64), std::runtime_error);
    EXPECT_THROW(tq::quantize_int4(from_vec({1.0f, std::nanf(""), -0.5f}, {3}), 64), std::runtime_error);
}

// QLoRA base layer: weight frozen, but gradients must reach the input (adapters
// upstream) and the registered bias Parameter; packed weights must survive state_dict.
TEST(Quant4, Linear4bitGradientsAndStateDict) {
    tq::Linear4bit l4(4, 3, 64, tq::Linear4bit::Scheme::INT4, true);
    Tensor x = at::tensor({0.5f, -1.0f, 2.0f, 0.25f, 1.5f, 0.0f, -0.75f, 1.0f}).reshape({2, 4}).set_requires_grad(true);
    Tensor y = l4.forward(x);
    torch::autograd::tensor_backward(torch::autograd::sum_autograd(y));
    Tensor gx = grad_of(x), gb = grad_of(l4.get_parameter("bias")->data());
    ASSERT_TRUE(gx.defined());
    ASSERT_TRUE(gb.defined());
    Tensor Wd = l4.dequantized_weight();
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 4; ++k) {
            float e = 0; for (int o = 0; o < 3; ++o) e += Wd.data_ptr<float>()[o * 4 + k];
            EXPECT_NEAR(gx.data_ptr<float>()[r * 4 + k], e, 1e-5f);
        }
    for (int o = 0; o < 3; ++o) EXPECT_EQ(gb.data_ptr<float>()[o], 2.0f);

    tq::Linear4bit other(4, 3, 64, tq::Linear4bit::Scheme::INT4, true);
    other.load_state_dict(l4.state_dict(), /*strict=*/true);
    Tensor xa = at::tensor({0.5f, -1.0f, 2.0f, 0.25f}).reshape({1, 4});
    Tensor ya = l4.forward(xa), yb = other.forward(xa);
    for (int o = 0; o < 3; ++o) EXPECT_EQ(ya.data_ptr<float>()[o], yb.data_ptr<float>()[o]);
}

// Forward used fq(W) but the backward node saw the restored float W (memcpy swap).
TEST(Qat, QuantizedLinearInputGradientUsesFakeQuantizedWeight) {
    auto lin = std::make_shared<torch::nn::Linear>(4, 3);
    const std::vector<float> W = {0.123f, -0.456f, 0.789f, -0.1011f, 0.3141f, 0.2718f,
                                  -0.1618f, 0.5772f, -0.6931f, 0.4142f, 0.7071f, -0.3333f};
    std::memcpy(lin->get_parameter("weight")->data().mutable_data_ptr<float>(), W.data(), 48);
    auto ql = tq::QuantizedLinear::from_linear(lin);
    ql->train();
    Tensor x = at::tensor({0.1f, -0.2f, 0.3f, 0.05f}).reshape({1, 4}).set_requires_grad(true);
    Tensor y = ql->forward(x);
    torch::autograd::tensor_backward(torch::autograd::sum_autograd(y));
    Tensor gx = grad_of(x);
    ASSERT_TRUE(gx.defined());
    Tensor Wq = tq::fake_quantize_qdq(from_vec(W, {3, 4}), ql->weight_fq()->scale(), 0, -128, 127);
    for (int k = 0; k < 4; ++k) {
        float e = 0; for (int o = 0; o < 3; ++o) e += Wq.data_ptr<float>()[o * 4 + k];
        EXPECT_NEAR(gx.data_ptr<float>()[k], e, 1e-6f) << k;
    }
    // parameter itself stays the float master copy
    for (int i = 0; i < 12; ++i) EXPECT_EQ(ql->linear()->get_parameter("weight")->data().data_ptr<float>()[i], W[i]);
}

TEST(QuantizedModules, StateDictCarriesQuantizedWeights) {
    torch::nn::QuantizedLinear a(4, 3, true), b(4, 3, true);
    Tensor W = from_vec({-1.0f, -0.5f, 0.5f, 1.0f, -2.0f, 0.0f, 1.0f, 3.0f, 0.1f, -0.1f, 0.2f, -0.2f}, {3, 4});
    a.from_float(W, from_vec({0.1f, 0.2f, 0.3f}, {3}), 0.02, 128);
    b.load_state_dict(a.state_dict(), /*strict=*/true);
    Tensor x = at::tensor({0.5f, -1.0f, 2.0f, 0.25f}).reshape({1, 4});
    Tensor ya = a.forward(x), yb = b.forward(x);
    for (int o = 0; o < 3; ++o) EXPECT_EQ(ya.data_ptr<float>()[o], yb.data_ptr<float>()[o]);
    EXPECT_DOUBLE_EQ(b.scale(), 0.02);
    EXPECT_EQ(b.zero_point(), 128);

    torch::nn::QuantizedConv2d c(2, 2, {3, 3}), d(2, 2, {3, 3});
    Tensor Wc = at::empty({2, 2, 3, 3});
    for (int i = 0; i < 36; ++i) Wc.mutable_data_ptr<float>()[i] = 0.05f * static_cast<float>(i % 9) - 0.2f;
    c.from_float(Wc, from_vec({0.01f, -0.02f}, {2}), 0.005, 100);
    d.load_state_dict(c.state_dict(), /*strict=*/true);
    Tensor xi = at::ones({1, 2, 4, 4});
    Tensor yc = c.forward(xi), yd = d.forward(xi);
    for (int64_t i = 0; i < yc.numel(); ++i) EXPECT_EQ(yc.data_ptr<float>()[i], yd.data_ptr<float>()[i]);
}
