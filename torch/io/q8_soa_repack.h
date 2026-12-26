// Q8_SoA4 — 4-row interleaved INT8 weight layout for E2K v5 (8C2) qpmaddubsh.
//
// Round 3 Agent 5 design. Microbench (vliw_mission/e2k_vnni/q8_soa4_microbench.c)
// validated 1.21 ms / GEMV K=2560 N=2432 single-core = 0.85x EML cblas_sgemv on
// 8C2. Closes 4× of the gap that capped Round 2's single-row VNNI kernel.
//
// Layout per super-row (4 N-rows × 32 K-elements = 176 bytes):
//   bytes  0..15  : 4× fp32 d_w     (per-row block scale = d × sub_scale_q4k)
//   bytes 16..31  : 4× fp32 dmin_m  (per-row min      = dmin × sub_min_q4k)
//   bytes 32..47  : 4× int32 sum_q  (per-row sum of int8 weights in this block)
//   bytes 48..175 : 128 bytes byte-interleaved weights, 8 K-groups × 16B each:
//                    bytes [r0[0..3], r1[0..3], r2[0..3], r3[0..3]] per K-group
//
// qpmaddubsh(W_v, A_v) → 8 i16 lanes. With activation broadcast (4 bytes
// repeated 4×) the pair-mul-add gives lane[i] = a[K]*w[K]+a[K+1]*w[K+1]
// where lanes 0,1 are row 0; 2,3 row 1; 4,5 row 2; 6,7 row 3. Then
// qpmaddh(p16, ONES16) collapses adjacent pairs: 4 i32 lanes, ONE per row.
// No horizontal reduce inside K-loop. After K-loop: per-block fp32 fold.
//
// Used via env PT_Q8_SOA=1. Falls back to default Q4_K kernel otherwise.

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "torch/io/gguf_dequant.h"   // gguf::fp16_to_fp32, gguf::get_scale_min_k4
#include "c10/util/ThreadPool.h"

namespace torch {
namespace io {
namespace cpu_quant {

// E2K SIMD INT path detection — три уровня:
//   v5+ (E8C2 / E16C): qpmaddubsh = 4-lane × 4 i8 pairs (16 bytes register)
//                       → PT_E2K_VNNI=1, основной fast path
//   v4   (E8C):        pmaddubsh  = 2-lane × 4 i8 pairs (8 bytes register)
//                       → PT_E2K_VNNI_HALF=1, half-width fast path (новое 2026-05-20)
//   v3   (E2S / E4C):  нет integer SIMD mul-add → scalar fallback
//
// Документация по intrinsics-by-ISA: docs/elbrus_isa/PERFORMANCE_BY_ISA.md
#if defined(__e2k__) && defined(__iset__) && __iset__ >= 5
#define PT_E2K_VNNI 1
#define PT_E2K_VNNI_HALF 0
#elif defined(__e2k__) && defined(__iset__) && __iset__ >= 4
#define PT_E2K_VNNI 0
#define PT_E2K_VNNI_HALF 1
#else
#define PT_E2K_VNNI 0
#define PT_E2K_VNNI_HALF 0
#endif

#if PT_E2K_VNNI
typedef long long v2di __attribute__((vector_size(16)));
static const v2di SOA4_ONES16 = {0x0001000100010001LL, 0x0001000100010001LL};
static const v2di SOA4_SHIFT128 = {0x0000008000000080LL, 0x0000008000000080LL};
#endif

#if PT_E2K_VNNI_HALF
// v4 path. 8-byte registers, 4 i16 lanes per pmaddubsh.
// Layout group = 4 rows × 32 elements per kg-block. Per kg iteration
// обрабатываем 2 pmaddubsh: rows 0,1 (first 8B) + rows 2,3 (second 8B).
typedef long long v1di;  // __di: 64-bit packed builtins take a scalar
static const v1di SOA2_ONES16 = 0x0001000100010001LL;  // 4×i16
static const v1di SOA2_SHIFT128 = 0x0000008000000080LL; // 2×i32
#endif

#define SOA4_GROUP_BYTES 176
#define SOA4_HEADER_BYTES 48
#define SOA4_WEIGHT_BYTES 128

// Q8 4-row interleaved weight tensor.
// Sized [N/4 groups × bpr=K/32 blocks × 176 bytes/block].
struct Q8SoA4 {
    uint8_t* mem = nullptr;
    int64_t  N = 0;
    int64_t  K = 0;
    int64_t  group_stride = 0;   // bytes per super-row group = bpr * 176
    bool     valid = false;

    Q8SoA4() = default;
    Q8SoA4(const Q8SoA4&) = delete;
    Q8SoA4& operator=(const Q8SoA4&) = delete;
    Q8SoA4(Q8SoA4&& o) noexcept { *this = std::move(o); }
    Q8SoA4& operator=(Q8SoA4&& o) noexcept {
        if (this != &o) {
#ifdef _MSC_VER
            if (mem) _aligned_free(mem);
#else
            if (mem) std::free(mem);
#endif
            mem = o.mem; N = o.N; K = o.K;
            group_stride = o.group_stride; valid = o.valid;
            o.mem = nullptr; o.valid = false;
        }
        return *this;
    }
    ~Q8SoA4() {
#ifdef _MSC_VER
        if (mem) _aligned_free(mem);
#else
        if (mem) std::free(mem);
#endif
    }
};

// Allocate Q8SoA4 storage. N must be divisible by 4, K by 32.
inline bool q8_soa4_alloc(Q8SoA4* w, int64_t N, int64_t K) {
    if (N % 4 != 0 || K % 32 != 0) return false;
    int64_t bpr = K / 32;
    int64_t gpr = N / 4;
    w->N = N;
    w->K = K;
    w->group_stride = bpr * SOA4_GROUP_BYTES;
    void* p = nullptr;
#ifdef _MSC_VER
    p = _aligned_malloc(static_cast<size_t>(gpr * w->group_stride), 64);
    if (!p) return false;
#else
    if (posix_memalign(&p, 64, gpr * w->group_stride) != 0) return false;
#endif
    w->mem = static_cast<uint8_t*>(p);
    w->valid = true;
    return true;
}

// Repack Q4_K source matrix [N rows × K cols] into Q8_SoA4.
// Q4_K block layout (144B / 256 elements):
//   2B fp16 d, 2B fp16 dmin, 12B packed 6-bit sub-scales (8 sc + 8 m),
//   128B packed 4-bit qs (256 unsigned nibbles).
// Per super-block of 256 elements there are 8 sub-blocks of 32. Each
// sub-block becomes one Q8SoA4 32-elem block. Hence input bpr (Q4_K) =
// K/256 super-blocks; output bpr (Q8_SoA4) = K/32 = 8 × input bpr.
inline bool repack_q4k_to_q8soa4(const void* q4k_data, int64_t N, int64_t K,
                                  int64_t q4k_row_stride_bytes,
                                  Q8SoA4* out) {
    if (!q8_soa4_alloc(out, N, K)) return false;
    int64_t soa_bpr = K / 32;
    int64_t q4k_super_blocks_per_row = K / 256;
    if (q4k_super_blocks_per_row * 256 != K) return false;

    const uint8_t* src = static_cast<const uint8_t*>(q4k_data);

    for (int64_t g = 0; g < N / 4; g++) {
        uint8_t* gp = out->mem + g * out->group_stride;
        // Pre-convert all 4 rows' fp32 (d_w, dmin_m) per sub-block, plus
        // extract int8 weights and sum_q.
        // Per row r: q4k_row pointer = src + (g*4+r) * q4k_row_stride_bytes.
        // Per super-block sb (0..K/256-1): 8 sub-blocks (32 elements each).
        // The Q8_SoA4 block index b in [0, soa_bpr) corresponds to:
        //   sb = b / 8, j = b % 8 (Q4_K sub-block index).
        for (int64_t b = 0; b < soa_bpr; b++) {
            int64_t sb = b / 8;
            int j = (int)(b % 8);
            uint8_t* dst = gp + b * SOA4_GROUP_BYTES;
            float* d_w_field   = reinterpret_cast<float*>(dst + 0);
            float* dmin_field  = reinterpret_cast<float*>(dst + 16);
            int32_t* sum_q_fld = reinterpret_cast<int32_t*>(dst + 32);
            int8_t* W_field    = reinterpret_cast<int8_t*>(dst + 48);

            for (int r = 0; r < 4; r++) {
                int64_t row = g * 4 + r;
                const uint8_t* q4k_row = src + row * q4k_row_stride_bytes;
                const uint8_t* block = q4k_row + sb * 144;
                uint16_t d_bits, dmin_bits;
                std::memcpy(&d_bits,    block,     2);
                std::memcpy(&dmin_bits, block + 2, 2);
                float d = gguf::fp16_to_fp32(d_bits);
                float dmin = gguf::fp16_to_fp32(dmin_bits);
                const uint8_t* scales12 = block + 4;
                uint8_t sc, m;
                gguf::get_scale_min_k4(j, scales12, &sc, &m);
                d_w_field[r] = d * static_cast<float>(sc);
                dmin_field[r] = dmin * static_cast<float>(m);

                // Extract 32 4-bit values for sub-block j of super-block sb.
                // qs layout: 128 bytes for 256 elements, packed two per byte.
                // For sub-block j (32 elements), first 16 elements come from
                // the LOW nibbles of qs[j*16..(j+1)*16] (when j is even? need
                // to double-check Q4_K ordering).
                //
                // Standard llama.cpp Q4_K iteration: outer loop j in 0..7
                // pairs sub-blocks (0,1), (2,3), (4,5), (6,7) sharing one
                // 32-byte qs window. For pair index p = j/2:
                //   qs window = block + 16 + p * 32
                //   sub-block 2p:    LOW nibbles of these 32 bytes (32 elems
                //                    from byte[0..31] LOW bits)... actually
                //                    from byte[0..15] LOW + byte[0..15] HIGH
                //                    -- need to reread.
                // Looking at gguf_dequant.h pattern (line 698-720) used
                // elsewhere: for each pair (j, j+1) iterating j=0..6 step 2:
                //   d1 = d * sc_j;  m1 = dmin * m_j;
                //   d2 = d * sc_{j+1}; m2 = dmin * m_{j+1};
                //   qs += 32 (per pair); per pair iterate l in 0..31:
                //     dot += (d1*(qs[l] & 0xF) - m1) * x[base_k + l]
                //     dot += (d2*(qs[l] >> 4)  - m2) * x[base_k + 32 + l]
                // So pair p covers sub-blocks 2p (low nibbles of qs) and
                // 2p+1 (high nibbles of qs), each 32 elements.
                // The qs window for pair p is qs[(p)*32 .. (p+1)*32 - 1].
                int p = j / 2;
                bool is_high = (j & 1) != 0;
                const uint8_t* qs_window = block + 16 + p * 32;  // 32 bytes per pair
                int sum = 0;
                for (int l = 0; l < 32; l++) {
                    uint8_t byte = qs_window[l];
                    uint8_t q4 = is_high ? (byte >> 4) : (byte & 0x0F);
                    // Store as int8. q4 is 0..15 (unsigned), fits int8.
                    // sum_q tracked for activation-shift correction.
                    sum += (int)q4;
                    // Will be placed into W_field at correct interleaved
                    // position below; for now temporarily store in row-major
                    // scratch.
                    // We'll build interleaved layout directly in second pass.
                    // (Simpler: store row scratch in sum_q-overlapping area? No;
                    // use a stack array.)
                    // --- Postponed: use static thread_local row_q8[32] below.
                    (void)l;
                }
                sum_q_fld[r] = sum;
            }

            // Second pass: extract int8 weights for each row and write into
            // interleaved layout. Layout (16-byte K-group of 4 K elements ×
            // 4 rows): bytes [r0[0..3], r1[0..3], r2[0..3], r3[0..3]].
            // 8 K-groups per 32-elem block.
            int8_t row_q8[4][32];
            for (int r = 0; r < 4; r++) {
                int64_t row = g * 4 + r;
                const uint8_t* q4k_row = src + row * q4k_row_stride_bytes;
                const uint8_t* block = q4k_row + sb * 144;
                int p = j / 2;
                bool is_high = (j & 1) != 0;
                const uint8_t* qs_window = block + 16 + p * 32;
                for (int l = 0; l < 32; l++) {
                    uint8_t byte = qs_window[l];
                    uint8_t q4 = is_high ? (byte >> 4) : (byte & 0x0F);
                    row_q8[r][l] = static_cast<int8_t>(q4);  // 0..15 fits int8
                }
            }
            for (int kg = 0; kg < 8; kg++) {
                for (int r = 0; r < 4; r++) {
                    for (int k = 0; k < 4; k++) {
                        W_field[kg*16 + r*4 + k] = row_q8[r][kg*4 + k];
                    }
                }
            }
        }
    }
    return true;
}

// Quantize fp32 activation into uint8 (a_s8 + 128) + per-block sum + scale.
// Output:
//   a_b16: K*4 bytes = K/4 K-groups × 16 bytes (a[k..k+3] repeated 4×)
//   sum_a_per_block: K/32 int32
//   *out_scale_a
inline void q8_soa4_quant_activation(const float* x, int64_t K,
                                      uint8_t* a_b16,
                                      int32_t* sum_a_per_block,
                                      float* out_scale_a) {
    // BUG-12 final fix: per-block (32 elements) AbsMax scale вместо
    // per-tensor. Q8_0 llama.cpp подход. Защищает мелкие компоненты от
    // outlier-driven scale на cyrillic activations. PT_PER_BLOCK_SCALE=1
    // → массив scales[bpr] записан после первого scalar в out_scale_a
    // (вызывающий код выделяет out_scale_a как float[bpr+1] если хочет
    // per-block. Если он выделил float[1] — pass per-tensor fallback).
    //
    // Контракт: gguf_model.h TPParallelState теперь выделяет вектор
    // scale_a_per_block[bpr]; out_scale_a указывает на его data().
    // Совместимость со старым per-tensor API: если PT_PER_BLOCK_SCALE=0
    // (default) → пишем ОДИН scalar в out_scale_a[0] (старое поведение).
    static const bool per_block = []{
        const char* e = std::getenv("PT_PER_BLOCK_SCALE");
        return e && e[0] == '1';
    }();

    int64_t bpr = K / 32;
    std::vector<uint8_t> a_u8(K);

    if (per_block) {
        // PER-BLOCK path: каждый 32-block имеет свой scale.
        for (int64_t b = 0; b < bpr; b++) {
            float max_a = 0.0f;
            int64_t base = b * 32;
            for (int k = 0; k < 32; k++) {
                float v = std::fabs(x[base + k]);
                if (v > max_a) max_a = v;
            }
            float scale_a_b = max_a > 0.0f ? max_a / 127.0f : 1.0f;
            out_scale_a[b] = scale_a_b;
            float inv_a = 1.0f / scale_a_b;
            int sb_sum = 0;
            for (int k = 0; k < 32; k++) {
                int v = (int)std::lrint(x[base + k] * inv_a);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                a_u8[base + k] = static_cast<uint8_t>(v + 128);
                sb_sum += v;
            }
            sum_a_per_block[b] = sb_sum;
        }
    } else {
        // PER-TENSOR (legacy) path. Сохраняет 11.4 tok/s lossless baseline.
        float max_a = 0;
        for (int64_t i = 0; i < K; i++) {
            float v = std::fabs(x[i]);
            if (v > max_a) max_a = v;
        }
        float scale_a = max_a > 0 ? max_a / 127.0f : 1.0f;
        out_scale_a[0] = scale_a;
        float inv_a = 1.0f / scale_a;
        for (int64_t i = 0; i < K; i++) {
            int v = (int)std::lrint(x[i] * inv_a);
            if (v > 127) v = 127; else if (v < -127) v = -127;
            a_u8[i] = static_cast<uint8_t>(v + 128);
        }
        for (int64_t b = 0; b < bpr; b++) {
            int s = 0;
            for (int k = 0; k < 32; k++) s += (int)a_u8[b*32 + k] - 128;
            sum_a_per_block[b] = s;
        }
    }

    // Broadcast layout (одинаков для обоих режимов):
    // 16 bytes per K-group of 4. Layout: [a[k..k+3]] repeated 4 times.
    int64_t n_groups = K / 4;
    for (int64_t g = 0; g < n_groups; g++) {
        const uint8_t* p = a_u8.data() + g * 4;
        uint8_t* dst = a_b16 + g * 16;
        for (int r = 0; r < 4; r++) {
            dst[r*4 + 0] = p[0];
            dst[r*4 + 1] = p[1];
            dst[r*4 + 2] = p[2];
            dst[r*4 + 3] = p[3];
        }
    }
}

// Возвращает true если PT_PER_BLOCK_SCALE=1 (cached). Hot-path использование:
// callers выделяют scale-buffer соответствующего размера до вызова quant.
inline bool q8_soa4_per_block_scale_enabled() {
    static const bool enabled = []{
        const char* e = std::getenv("PT_PER_BLOCK_SCALE");
        return e && e[0] == '1';
    }();
    return enabled;
}

// q8_soa4_silu_quant_activation_fused — SiLU(gate)*up + Q8 SoA4 quant
// activation in 2 passes (vs scalar SiLU + q8_soa4_quant_activation = 5
// passes + 1 vector alloc). Lossless: identical arithmetic, just fewer
// memory passes and no per-call std::vector<uint8_t>(K) allocation.
//   silu_out: K floats — written as f32 SiLU result (still needed for the
//     ffn_down legacy path on neighbouring branches).
//   a_b16, sum_a_per_block, out_scale_a: same as q8_soa4_quant_activation.
inline void q8_soa4_silu_quant_activation_fused(
    const float* gate, const float* up,
    int64_t K, float* silu_out,
    uint8_t* a_b16, int32_t* sum_a_per_block,
    float* out_scale_a) {
    // BUG-12 final: per-block scale support. PT_PER_BLOCK_SCALE=1 →
    // out_scale_a[b] для каждого 32-block. Default = per-tensor scalar.
    const bool per_block = q8_soa4_per_block_scale_enabled();
    int64_t bpr = K / 32;

    // First pass: compute SiLU into silu_out
    for (int64_t i = 0; i < K; i++) {
        float g = gate[i];
        float s = (g / (1.0f + std::exp(-g))) * up[i];
        silu_out[i] = s;
    }

    if (per_block) {
        // Per-block scale + quantize
        for (int64_t b = 0; b < bpr; b++) {
            float max_a = 0.0f;
            int64_t base = b * 32;
            for (int k = 0; k < 32; k++) {
                float v = std::fabs(silu_out[base + k]);
                if (v > max_a) max_a = v;
            }
            float scale_a_b = max_a > 0.0f ? max_a / 127.0f : 1.0f;
            out_scale_a[b] = scale_a_b;
            float inv_a = 1.0f / scale_a_b;
            int sb_sum = 0;
            uint8_t* dst_block = a_b16 + b * 128;
            for (int kg = 0; kg < 8; kg++) {
                uint8_t buf4[4];
                for (int r = 0; r < 4; r++) {
                    int v = (int)std::lrint(silu_out[base + kg*4 + r] * inv_a);
                    if (v > 127) v = 127; else if (v < -127) v = -127;
                    buf4[r] = static_cast<uint8_t>(v + 128);
                    sb_sum += v;
                }
                uint8_t* dst = dst_block + kg * 16;
                dst[0]  = buf4[0]; dst[1]  = buf4[1]; dst[2]  = buf4[2]; dst[3]  = buf4[3];
                dst[4]  = buf4[0]; dst[5]  = buf4[1]; dst[6]  = buf4[2]; dst[7]  = buf4[3];
                dst[8]  = buf4[0]; dst[9]  = buf4[1]; dst[10] = buf4[2]; dst[11] = buf4[3];
                dst[12] = buf4[0]; dst[13] = buf4[1]; dst[14] = buf4[2]; dst[15] = buf4[3];
            }
            sum_a_per_block[b] = sb_sum;
        }
        return;  // skip per-tensor path below
    }

    // Per-tensor (legacy) path
    float max_a = 0.0f;
    for (int64_t i = 0; i < K; i++) {
        float v = std::fabs(silu_out[i]);
        if (v > max_a) max_a = v;
    }
    float scale_a = max_a > 0.0f ? max_a / 127.0f : 1.0f;
    out_scale_a[0] = scale_a;
    float inv_a = 1.0f / scale_a;

    // bpr already declared above
    for (int64_t b = 0; b < bpr; b++) {
        int sb_sum = 0;
        const float* row = silu_out + b * 32;
        uint8_t* dst_block = a_b16 + b * 128;  // 8 K-groups × 16 bytes
        for (int kg = 0; kg < 8; kg++) {
            uint8_t buf4[4];
            for (int r = 0; r < 4; r++) {
                int v = (int)std::lrint(row[kg*4 + r] * inv_a);
                if (v > 127) v = 127; else if (v < -127) v = -127;
                buf4[r] = static_cast<uint8_t>(v + 128);
                sb_sum += v;
            }
            uint8_t* dst = dst_block + kg * 16;
            dst[0]  = buf4[0]; dst[1]  = buf4[1]; dst[2]  = buf4[2]; dst[3]  = buf4[3];
            dst[4]  = buf4[0]; dst[5]  = buf4[1]; dst[6]  = buf4[2]; dst[7]  = buf4[3];
            dst[8]  = buf4[0]; dst[9]  = buf4[1]; dst[10] = buf4[2]; dst[11] = buf4[3];
            dst[12] = buf4[0]; dst[13] = buf4[1]; dst[14] = buf4[2]; dst[15] = buf4[3];
        }
        sum_a_per_block[b] = sb_sum;
    }
}

// ==============================================================================
// q8_soa4_gemv: production multi-threaded GEMV.
// ==============================================================================
// BUG-12 fix: scale_a_or_array — для совместимости один и тот же float*
// param используется и для per-tensor (1 элемент), и для per-block scale.
// Если q8_soa4_per_block_scale_enabled() == true → scale_a_or_array[b]
// для каждого block. Иначе — scale_a_or_array[0] = scalar, broadcast.
inline void q8_soa4_gemv(const Q8SoA4* w,
                          const uint8_t* a_b16,
                          const int32_t* sum_a_per_block,
                          const float* scale_a_or_array,
                          float* y) {
    int64_t bpr = w->K / 32;
    int64_t gpr = w->N / 4;
    const bool per_block = q8_soa4_per_block_scale_enabled();
    const float scale_a_scalar = scale_a_or_array[0];

#if PT_E2K_VNNI
    v2di scale_a_v_scalar;
    if (!per_block) {
        float arr[4] = {scale_a_scalar, scale_a_scalar, scale_a_scalar, scale_a_scalar};
        std::memcpy(&scale_a_v_scalar, arr, 16);
    }

    c10::get_thread_pool().parallel_for(0, gpr, [&](int64_t g_start, int64_t g_end) {
        for (int64_t g = g_start; g < g_end; g++) {
            const uint8_t* gp = w->mem + g * w->group_stride;
            v2di fp_acc = {0, 0};  // 4 fp32 lanes (one per row in this group)
            for (int64_t b = 0; b < bpr; b++) {
                const uint8_t* sb = gp + b * SOA4_GROUP_BYTES;
                v2di scales_v = *(const v2di*)(sb + 0);
                v2di dmins_v  = *(const v2di*)(sb + 16);
                v2di sum_q_v  = *(const v2di*)(sb + 32);
                const v2di* W_v = (const v2di*)(sb + 48);
                const v2di* A_v = (const v2di*)(a_b16 + b*128);

                v2di acc_i32 = {0, 0};
                _Pragma("loop count(8)") _Pragma("ivdep")
                for (int kg = 0; kg < 8; kg++) {
                    v2di p16 = __builtin_e2k_qpmaddubsh(W_v[kg], A_v[kg]);
                    v2di p32 = __builtin_e2k_qpmaddh(p16, SOA4_ONES16);
                    acc_i32  = __builtin_e2k_qpaddw(acc_i32, p32);
                }

                v2di shift_v = __builtin_e2k_qpmullw(sum_q_v, SOA4_SHIFT128);
                v2di dot_signed = __builtin_e2k_qpsubw(acc_i32, shift_v);
                v2di acc_f = __builtin_e2k_qpistofs(dot_signed);
                float sa_b_val = static_cast<float>(sum_a_per_block[b]);
                v2di sa_v;
                {
                    float arr[4] = {sa_b_val, sa_b_val, sa_b_val, sa_b_val};
                    std::memcpy(&sa_v, arr, 16);
                }
                v2di term_w = __builtin_e2k_qpfmuls(scales_v, acc_f);
                v2di term_d = __builtin_e2k_qpfmuls(dmins_v, sa_v);

                v2di scale_a_v_block;
                if (per_block) {
                    float sa = scale_a_or_array[b];
                    float arr[4] = {sa, sa, sa, sa};
                    std::memcpy(&scale_a_v_block, arr, 16);
                }
                v2di delta = __builtin_e2k_qpfmuls(
                                per_block ? scale_a_v_block : scale_a_v_scalar,
                                __builtin_e2k_qpfsubs(term_w, term_d));
                fp_acc = __builtin_e2k_qpfadds(fp_acc, delta);
            }
            float lanes[4]; std::memcpy(lanes, &fp_acc, 16);
            y[g*4 + 0] = lanes[0];
            y[g*4 + 1] = lanes[1];
            y[g*4 + 2] = lanes[2];
            y[g*4 + 3] = lanes[3];
        }
    }, 1);
#elif PT_E2K_VNNI_HALF
    // v4 (E8C) path. pmaddubsh — 2 i16 lanes per op (8-byte register).
    // Group layout остаётся 4 rows × 32 elements per kg-block. Per kg делаем
    // 2 pmaddubsh: первые 8 bytes (rows 0,1) + вторые 8 bytes (rows 2,3).
    // Каждый block weight = 128 bytes = 16 bytes × 8 kg-iterations.
    // Эстиматный speedup vs scalar fallback: ~3-4×.
    c10::get_thread_pool().parallel_for(0, gpr, [&](int64_t g_start, int64_t g_end) {
        for (int64_t g = g_start; g < g_end; g++) {
            const uint8_t* gp = w->mem + g * w->group_stride;
            // Два i32-аккумулятора по 2 lane: low (rows 0,1) и high (rows 2,3)
            int32_t acc_i32[4] = {0, 0, 0, 0};
            float fp_acc[4] = {0,0,0,0};

            for (int64_t b = 0; b < bpr; b++) {
                const uint8_t* sb = gp + b * SOA4_GROUP_BYTES;
                const float* scales = (const float*)(sb + 0);
                const float* dmins  = (const float*)(sb + 16);
                const int32_t* sum_q = (const int32_t*)(sb + 32);
                const uint8_t* W = sb + 48;
                const uint8_t* A = a_b16 + b*128;

                v1di acc_lo = 0;  // 4 i16 lanes — низ (rows 0,1 × 2 pairs each)
                v1di acc_hi = 0;
                _Pragma("loop count(8)") _Pragma("ivdep")
                for (int kg = 0; kg < 8; kg++) {
                    // W_lo = bytes[kg*16 .. kg*16+7]  → rows 0,1
                    // W_hi = bytes[kg*16+8 .. kg*16+15] → rows 2,3
                    v1di W_lo = *(const v1di*)(W + kg*16 + 0);
                    v1di W_hi = *(const v1di*)(W + kg*16 + 8);
                    v1di A_lo = *(const v1di*)(A + kg*16 + 0);
                    v1di A_hi = *(const v1di*)(A + kg*16 + 8);
                    // pmaddubsh: 2 lane × (4 byte pairs accumulated to i16)
                    v1di p_lo = __builtin_e2k_pmaddubsh(W_lo, A_lo);
                    v1di p_hi = __builtin_e2k_pmaddubsh(W_hi, A_hi);
                    // pmaddh: 4 i16 lanes → 2 i32 lanes (multiply-add by 1)
                    v1di q_lo = __builtin_e2k_pmaddh(p_lo, SOA2_ONES16);
                    v1di q_hi = __builtin_e2k_pmaddh(p_hi, SOA2_ONES16);
                    acc_lo = __builtin_e2k_paddw(acc_lo, q_lo);
                    acc_hi = __builtin_e2k_paddw(acc_hi, q_hi);
                }
                // Извлекаем 2 i32 lanes из каждого аккумулятора
                std::memcpy(&acc_i32[0], &acc_lo, 8);  // rows 0,1
                std::memcpy(&acc_i32[2], &acc_hi, 8);  // rows 2,3

                float sa_b = per_block ? scale_a_or_array[b] : scale_a_scalar;
                for (int r = 0; r < 4; r++) {
                    int dot_signed = acc_i32[r] - 128 * sum_q[r];
                    fp_acc[r] += sa_b * (scales[r] * (float)dot_signed
                                            - dmins[r] * (float)sum_a_per_block[b]);
                    acc_i32[r] = 0;
                }
            }
            y[g*4 + 0] = fp_acc[0];
            y[g*4 + 1] = fp_acc[1];
            y[g*4 + 2] = fp_acc[2];
            y[g*4 + 3] = fp_acc[3];
        }
    }, 1);
#else
    // v3 (E2S/E4C) и не-E2K: pure scalar fallback. Integer SIMD mul-add нет
    // на v3 архитектуре. Авто-vectorize LCC может найти что-то, но без VNNI.
    c10::get_thread_pool().parallel_for(0, gpr, [&](int64_t g_start, int64_t g_end) {
        for (int64_t g = g_start; g < g_end; g++) {
            const uint8_t* gp = w->mem + g * w->group_stride;
            float fp_acc[4] = {0,0,0,0};
            for (int64_t b = 0; b < bpr; b++) {
                const uint8_t* sb = gp + b * SOA4_GROUP_BYTES;
                const float* scales = (const float*)(sb + 0);
                const float* dmins  = (const float*)(sb + 16);
                const int32_t* sum_q = (const int32_t*)(sb + 32);
                const int8_t* W = (const int8_t*)(sb + 48);
                const uint8_t* A = a_b16 + b*128;
                float sa_b = per_block ? scale_a_or_array[b] : scale_a_scalar;
                for (int r = 0; r < 4; r++) {
                    int dot_us = 0;
                    for (int kg = 0; kg < 8; kg++) {
                        const int8_t* w_k = W + kg*16 + r*4;
                        const uint8_t* a_k = A + kg*16 + r*4;
                        for (int k = 0; k < 4; k++) dot_us += (int)w_k[k] * (int)a_k[k];
                    }
                    int dot_signed = dot_us - 128 * sum_q[r];
                    fp_acc[r] += sa_b * (scales[r] * (float)dot_signed
                                            - dmins[r] * (float)sum_a_per_block[b]);
                }
            }
            y[g*4 + 0] = fp_acc[0];
            y[g*4 + 1] = fp_acc[1];
            y[g*4 + 2] = fp_acc[2];
            y[g*4 + 3] = fp_acc[3];
        }
    }, 1);
#endif
}

// ==============================================================================
// q8_soa4_gemv_dual — fused 2-output GEMV (для gate+up): одна parallel_for
// dispatch вместо двух, single read of activation buffer per N-row group.
//
// Output layout: y0[N0], y1[N0] sequential. Both weights matrices must have
// equal N (gate.N == up.N == inter_local) и equal K. Каждый rank computes
// его 1/4 N-rows для обоих matrix.
// ==============================================================================
inline void q8_soa4_gemv_dual(const Q8SoA4* w0, const Q8SoA4* w1,
                               const uint8_t* a_b16,
                               const int32_t* sum_a_per_block,
                               const float* scale_a_or_array,
                               float* y0, float* y1) {
    int64_t bpr = w0->K / 32;
    int64_t gpr = w0->N / 4;
    const bool per_block = q8_soa4_per_block_scale_enabled();
    const float scale_a_scalar = scale_a_or_array[0];

#if PT_E2K_VNNI
    v2di scale_a_v_scalar;
    if (!per_block) {
        float arr[4] = {scale_a_scalar, scale_a_scalar, scale_a_scalar, scale_a_scalar};
        std::memcpy(&scale_a_v_scalar, arr, 16);
    }

    c10::get_thread_pool().parallel_for(0, gpr, [&](int64_t g_start, int64_t g_end) {
        for (int64_t g = g_start; g < g_end; g++) {
            const uint8_t* gp0 = w0->mem + g * w0->group_stride;
            const uint8_t* gp1 = w1->mem + g * w1->group_stride;
            v2di fp_acc0 = {0, 0};
            v2di fp_acc1 = {0, 0};
            for (int64_t b = 0; b < bpr; b++) {
                const uint8_t* sb0 = gp0 + b * SOA4_GROUP_BYTES;
                const uint8_t* sb1 = gp1 + b * SOA4_GROUP_BYTES;
                v2di scales0_v = *(const v2di*)(sb0 + 0);
                v2di dmins0_v  = *(const v2di*)(sb0 + 16);
                v2di sum_q0_v  = *(const v2di*)(sb0 + 32);
                v2di scales1_v = *(const v2di*)(sb1 + 0);
                v2di dmins1_v  = *(const v2di*)(sb1 + 16);
                v2di sum_q1_v  = *(const v2di*)(sb1 + 32);
                const v2di* W0_v = (const v2di*)(sb0 + 48);
                const v2di* W1_v = (const v2di*)(sb1 + 48);
                const v2di* A_v  = (const v2di*)(a_b16 + b*128);

                v2di acc_i32_0 = {0, 0};
                v2di acc_i32_1 = {0, 0};
                _Pragma("loop count(8)") _Pragma("ivdep")
                for (int kg = 0; kg < 8; kg++) {
                    v2di a_kg = A_v[kg];
                    v2di p16_0 = __builtin_e2k_qpmaddubsh(W0_v[kg], a_kg);
                    v2di p16_1 = __builtin_e2k_qpmaddubsh(W1_v[kg], a_kg);
                    v2di p32_0 = __builtin_e2k_qpmaddh(p16_0, SOA4_ONES16);
                    v2di p32_1 = __builtin_e2k_qpmaddh(p16_1, SOA4_ONES16);
                    acc_i32_0  = __builtin_e2k_qpaddw(acc_i32_0, p32_0);
                    acc_i32_1  = __builtin_e2k_qpaddw(acc_i32_1, p32_1);
                }

                float sa_b_val = static_cast<float>(sum_a_per_block[b]);
                v2di sa_v;
                {
                    float arr[4] = {sa_b_val, sa_b_val, sa_b_val, sa_b_val};
                    std::memcpy(&sa_v, arr, 16);
                }
                // matrix 0
                {
                    v2di shift_v = __builtin_e2k_qpmullw(sum_q0_v, SOA4_SHIFT128);
                    v2di dot_signed = __builtin_e2k_qpsubw(acc_i32_0, shift_v);
                    v2di acc_f = __builtin_e2k_qpistofs(dot_signed);
                    v2di term_w = __builtin_e2k_qpfmuls(scales0_v, acc_f);
                    v2di term_d = __builtin_e2k_qpfmuls(dmins0_v, sa_v);
                    v2di scale_a_v_local;
                    if (per_block) {
                        float sa = scale_a_or_array[b];
                        float arr2[4] = {sa, sa, sa, sa};
                        std::memcpy(&scale_a_v_local, arr2, 16);
                    }
                    v2di delta  = __builtin_e2k_qpfmuls(
                                  per_block ? scale_a_v_local : scale_a_v_scalar,
                                  __builtin_e2k_qpfsubs(term_w, term_d));
                    fp_acc0 = __builtin_e2k_qpfadds(fp_acc0, delta);
                }
                // matrix 1
                {
                    v2di shift_v = __builtin_e2k_qpmullw(sum_q1_v, SOA4_SHIFT128);
                    v2di dot_signed = __builtin_e2k_qpsubw(acc_i32_1, shift_v);
                    v2di acc_f = __builtin_e2k_qpistofs(dot_signed);
                    v2di term_w = __builtin_e2k_qpfmuls(scales1_v, acc_f);
                    v2di term_d = __builtin_e2k_qpfmuls(dmins1_v, sa_v);
                    v2di scale_a_v_local;
                    if (per_block) {
                        float sa = scale_a_or_array[b];
                        float arr2[4] = {sa, sa, sa, sa};
                        std::memcpy(&scale_a_v_local, arr2, 16);
                    }
                    v2di delta  = __builtin_e2k_qpfmuls(
                                  per_block ? scale_a_v_local : scale_a_v_scalar,
                                  __builtin_e2k_qpfsubs(term_w, term_d));
                    fp_acc1 = __builtin_e2k_qpfadds(fp_acc1, delta);
                }
            }
            float lanes0[4]; std::memcpy(lanes0, &fp_acc0, 16);
            float lanes1[4]; std::memcpy(lanes1, &fp_acc1, 16);
            y0[g*4 + 0] = lanes0[0]; y0[g*4 + 1] = lanes0[1];
            y0[g*4 + 2] = lanes0[2]; y0[g*4 + 3] = lanes0[3];
            y1[g*4 + 0] = lanes1[0]; y1[g*4 + 1] = lanes1[1];
            y1[g*4 + 2] = lanes1[2]; y1[g*4 + 3] = lanes1[3];
        }
    }, 1);
#else
    // Non-E2K fallback: 2 separate calls
    q8_soa4_gemv(w0, a_b16, sum_a_per_block, scale_a_or_array, y0);
    q8_soa4_gemv(w1, a_b16, sum_a_per_block, scale_a_or_array, y1);
#endif
}

// ==============================================================================
// q8_soa4_gemv_triple — fused 3-output GEMV (для Q+K+V): single parallel_for.
// w0/w1/w2 могут иметь РАЗНЫЕ N (qwen3 ratio Q:K:V = 4:1:1). Все три
// должны иметь одинаковый K.
// ==============================================================================
inline void q8_soa4_gemv_triple(const Q8SoA4* w0, const Q8SoA4* w1, const Q8SoA4* w2,
                                 const uint8_t* a_b16,
                                 const int32_t* sum_a_per_block,
                                 const float* scale_a_or_array,
                                 float* y0, float* y1, float* y2) {
    int64_t bpr   = w0->K / 32;
    int64_t gpr0  = w0->N / 4;
    int64_t gpr1  = w1->N / 4;
    int64_t gpr2  = w2->N / 4;
    int64_t gpr_max = std::max(gpr0, std::max(gpr1, gpr2));
    const bool per_block = q8_soa4_per_block_scale_enabled();
    const float scale_a_scalar = scale_a_or_array[0];

#if PT_E2K_VNNI
    v2di scale_a_v_scalar;
    if (!per_block) {
        float arr[4] = {scale_a_scalar, scale_a_scalar, scale_a_scalar, scale_a_scalar};
        std::memcpy(&scale_a_v_scalar, arr, 16);
    }

    auto compute_one = [&](const Q8SoA4* w, int64_t g, float* y) {
        const uint8_t* gp = w->mem + g * w->group_stride;
        v2di fp_acc = {0, 0};
        for (int64_t b = 0; b < bpr; b++) {
            const uint8_t* sb = gp + b * SOA4_GROUP_BYTES;
            v2di scales_v = *(const v2di*)(sb + 0);
            v2di dmins_v  = *(const v2di*)(sb + 16);
            v2di sum_q_v  = *(const v2di*)(sb + 32);
            const v2di* W_v = (const v2di*)(sb + 48);
            const v2di* A_v = (const v2di*)(a_b16 + b*128);

            v2di acc_i32 = {0, 0};
            _Pragma("loop count(8)") _Pragma("ivdep")
            for (int kg = 0; kg < 8; kg++) {
                v2di p16 = __builtin_e2k_qpmaddubsh(W_v[kg], A_v[kg]);
                v2di p32 = __builtin_e2k_qpmaddh(p16, SOA4_ONES16);
                acc_i32  = __builtin_e2k_qpaddw(acc_i32, p32);
            }

            v2di shift_v = __builtin_e2k_qpmullw(sum_q_v, SOA4_SHIFT128);
            v2di dot_signed = __builtin_e2k_qpsubw(acc_i32, shift_v);
            v2di acc_f = __builtin_e2k_qpistofs(dot_signed);
            float sa_b_val = static_cast<float>(sum_a_per_block[b]);
            v2di sa_v;
            {
                float arr[4] = {sa_b_val, sa_b_val, sa_b_val, sa_b_val};
                std::memcpy(&sa_v, arr, 16);
            }
            v2di term_w = __builtin_e2k_qpfmuls(scales_v, acc_f);
            v2di term_d = __builtin_e2k_qpfmuls(dmins_v, sa_v);
            v2di scale_a_v_local;
            if (per_block) {
                float sa = scale_a_or_array[b];
                float arr2[4] = {sa, sa, sa, sa};
                std::memcpy(&scale_a_v_local, arr2, 16);
            }
            v2di delta = __builtin_e2k_qpfmuls(
                          per_block ? scale_a_v_local : scale_a_v_scalar,
                          __builtin_e2k_qpfsubs(term_w, term_d));
            fp_acc = __builtin_e2k_qpfadds(fp_acc, delta);
        }
        float lanes[4]; std::memcpy(lanes, &fp_acc, 16);
        y[g*4 + 0] = lanes[0]; y[g*4 + 1] = lanes[1];
        y[g*4 + 2] = lanes[2]; y[g*4 + 3] = lanes[3];
    };

    c10::get_thread_pool().parallel_for(0, gpr_max, [&](int64_t g_start, int64_t g_end) {
        for (int64_t g = g_start; g < g_end; g++) {
            if (g < gpr0) compute_one(w0, g, y0);
            if (g < gpr1) compute_one(w1, g, y1);
            if (g < gpr2) compute_one(w2, g, y2);
        }
    }, 1);
#else
    q8_soa4_gemv(w0, a_b16, sum_a_per_block, scale_a_or_array, y0);
    q8_soa4_gemv(w1, a_b16, sum_a_per_block, scale_a_or_array, y1);
    q8_soa4_gemv(w2, a_b16, sum_a_per_block, scale_a_or_array, y2);
#endif
}

}  // namespace cpu_quant
}  // namespace io
}  // namespace torch
