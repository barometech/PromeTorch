#pragma once
// ============================================================================
// Деквантизация одного суперблока GGML (256 значений) одной варпой из 32 нитей:
// каждая нить отдаёт 8 значений и их позиции внутри суперблока.
//
// Общая для ядра батчевого декода (BatchDecode.cu) и для проверки на
// процессоре: функции __host__ __device__, поэтому раскладку квантов можно
// сверить с эталонной torch/io/gguf_dequant.h без видеокарты
// (test/cpp/test_quant_blocks.cpp). Порядок операций с плавающей точкой
// совпадает с эталоном — результат на процессоре побитово равен ему.
//
// Раскладки блоков Q4_0 / Q8_0 / Q4_K / Q5_K / Q6_K — как в GGML / llama.cpp
// (MIT), см. THIRD_PARTY_NOTICES.md.
// ============================================================================

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_fp16.h>
#define PT_QB_HD __host__ __device__ __forceinline__
#define PT_QB_HDC __host__ __device__ constexpr
#else
#define PT_QB_HD inline
#define PT_QB_HDC constexpr
#endif

namespace at {
namespace cuda {
namespace qb {

// Коды типов GGML (gguf::GGMLType).
enum : int {
    QT_F16 = 1,
    QT_Q4_0 = 2,
    QT_Q8_0 = 8,
    QT_Q4_K = 12,
    QT_Q5_K = 13,
    QT_Q6_K = 14,
    // Q6_K, суперблок дополнен до 212 байт (копия весов для декода,
    // launch_q6k_pad): все слова выровнены по 4, значения те же.
    QT_Q6_KP = 78,
};

// Байт на суперблок из 256 значений (0 — тип не поддержан).
PT_QB_HDC int sb_bytes(int qt) {
    switch (qt) {
        case QT_F16:  return 512;
        case QT_Q4_0: return 144;   // 8 блоков × 18
        case QT_Q8_0: return 272;   // 8 блоков × 34
        case QT_Q4_K: return 144;
        case QT_Q5_K: return 176;
        case QT_Q6_K: return 210;
        case QT_Q6_KP: return 212;
        default:      return 0;
    }
}

PT_QB_HDC bool supported(int qt) { return sb_bytes(qt) != 0; }

PT_QB_HD float h2f(uint16_t h) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -14;
            while (!(mant & 0x400u)) { mant <<= 1; --e; }
            mant &= 0x3FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (mant << 13);
    }
    float r;
    std::memcpy(&r, &f, 4);
    return r;
#endif
}

PT_QB_HD uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

PT_QB_HD void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// sb — начало суперблока, lane 0..31; v[8] — значения, idx[8] — их позиции 0..255.
template <int QT>
PT_QB_HD void dq8(const uint8_t* sb, int lane, float* v, int* idx);

template <>
PT_QB_HD void dq8<QT_Q4_K>(const uint8_t* sb, int lane, float* v, int* idx) {
    const int g = lane >> 3, pos = (lane & 7) * 4;
    const float d = h2f(rd16(sb)), dmin = h2f(rd16(sb + 2));
    uint8_t sc, m;
    scale_min_k4(2 * g, sb + 4, sc, m);
    const float d1 = d * sc, m1 = dmin * m;
    scale_min_k4(2 * g + 1, sb + 4, sc, m);
    const float d2 = d * sc, m2 = dmin * m;
    const uint8_t* qs = sb + 16 + 32 * g + pos;
    for (int i = 0; i < 4; ++i) {
        const uint8_t q = qs[i];
        v[i] = d1 * (q & 0xF) - m1;
        idx[i] = 64 * g + pos + i;
        v[4 + i] = d2 * (q >> 4) - m2;
        idx[4 + i] = 64 * g + 32 + pos + i;
    }
}

template <>
PT_QB_HD void dq8<QT_Q5_K>(const uint8_t* sb, int lane, float* v, int* idx) {
    const int l = lane;
    const float d = h2f(rd16(sb)), dmin = h2f(rd16(sb + 2));
    const uint8_t* scales = sb + 4;
    const uint8_t h = sb[16 + l];
    const uint8_t* qs = sb + 48;
    for (int j = 0; j < 4; ++j) {
        uint8_t sc, m;
        scale_min_k4(2 * j, scales, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        scale_min_k4(2 * j + 1, scales, sc, m);
        const float d2 = d * sc, m2 = dmin * m;
        const uint8_t q = qs[32 * j + l];
        v[2 * j] = d1 * ((q & 0xF) + (((h >> (2 * j)) & 1) ? 16 : 0)) - m1;
        idx[2 * j] = 64 * j + l;
        v[2 * j + 1] = d2 * ((q >> 4) + (((h >> (2 * j + 1)) & 1) ? 16 : 0)) - m2;
        idx[2 * j + 1] = 64 * j + 32 + l;
    }
}

template <>
PT_QB_HD void dq8<QT_Q6_K>(const uint8_t* sb, int lane, float* v, int* idx) {
    const int l = lane;
    const float d = h2f(rd16(sb + 208));
    const int8_t* sc = reinterpret_cast<const int8_t*>(sb + 192);
    for (int h = 0; h < 2; ++h) {
        const int is = 8 * h + l / 16;
        const uint8_t a = sb[64 * h + l];
        const uint8_t b = sb[64 * h + l + 32];
        const uint8_t c = sb[128 + 32 * h + l];
        const int8_t q1 = static_cast<int8_t>((a & 0xF) | (((c >> 0) & 3) << 4)) - 32;
        const int8_t q2 = static_cast<int8_t>((b & 0xF) | (((c >> 2) & 3) << 4)) - 32;
        const int8_t q3 = static_cast<int8_t>((a >> 4) | (((c >> 4) & 3) << 4)) - 32;
        const int8_t q4 = static_cast<int8_t>((b >> 4) | (((c >> 6) & 3) << 4)) - 32;
        v[4 * h + 0] = d * sc[is + 0] * q1;  idx[4 * h + 0] = 128 * h + l;
        v[4 * h + 1] = d * sc[is + 2] * q2;  idx[4 * h + 1] = 128 * h + l + 32;
        v[4 * h + 2] = d * sc[is + 4] * q3;  idx[4 * h + 2] = 128 * h + l + 64;
        v[4 * h + 3] = d * sc[is + 6] * q4;  idx[4 * h + 3] = 128 * h + l + 96;
    }
}

template <>
PT_QB_HD void dq8<QT_Q8_0>(const uint8_t* sb, int lane, float* v, int* idx) {
    const int blk = lane >> 2, off = (lane & 3) * 8;
    const uint8_t* b = sb + blk * 34;
    const float d = h2f(rd16(b));
    for (int i = 0; i < 8; ++i) {
        v[i] = d * static_cast<float>(static_cast<int8_t>(b[2 + off + i]));
        idx[i] = blk * 32 + off + i;
    }
}

template <>
PT_QB_HD void dq8<QT_Q4_0>(const uint8_t* sb, int lane, float* v, int* idx) {
    const int blk = lane >> 2, sub = lane & 3;
    const uint8_t* b = sb + blk * 18;
    const float d = h2f(rd16(b));
    for (int i = 0; i < 4; ++i) {
        const int j = sub * 4 + i;
        const uint8_t q = b[2 + j];
        v[i] = d * static_cast<float>((q & 0x0F) - 8);
        idx[i] = blk * 32 + j;
        v[4 + i] = d * static_cast<float>((q >> 4) - 8);
        idx[4 + i] = blk * 32 + 16 + j;
    }
}

template <>
PT_QB_HD void dq8<QT_F16>(const uint8_t* sb, int lane, float* v, int* idx) {
    for (int i = 0; i < 8; ++i) {
        const int k = lane * 8 + i;
        v[i] = h2f(rd16(sb + 2 * k));
        idx[i] = k;
    }
}

// ----------------------------------------------------------------------------
// Раскладка для ядра на mma.m16n8k16 (BatchDecode.cu, bd_mma_kernel).
// Суперблок 256 = 16 плиток по 16 позиций k. Нить t4 = lane & 3 берёт в плитке
// ФИЗИЧЕСКИЕ позиции 4*t4 .. 4*t4+3 (4 подряд идущих байта весов — одна
// загрузка), а в mma они стоят на ЛОГИЧЕСКИХ местах 2*t4, 2*t4+1, 2*t4+8,
// 2*t4+9 (фрагменты A и B). X переставляется так же, поэтому сумма та же.
// Функции ниже — общие для ядра и проверки на процессоре.
// ----------------------------------------------------------------------------
// физическая позиция в плитке для логической k (0..15)
PT_QB_HD int mma_phys(int k) { return 4 * ((k & 7) >> 1) + (k & 1) + ((k >> 3) << 1); }

// Q4_K: плитка (j, hi, p): чанк 64 j = 0..3, полубайт hi, половина p.
PT_QB_HD int q4k_tile_kbase(int j, int hi, int p) { return 64 * j + 32 * hi + 16 * p; }
PT_QB_HD int q4k_qs_off(int j, int p, int t4) { return 16 + 32 * j + 16 * p + 4 * t4; }  // байт от начала суперблока
PT_QB_HD int q4k_sub(int j, int hi) { return 2 * j + hi; }                                // номер масштаба

// Q6_K: плитка (h, l0, qd): половина h, l0 = 0|16, четверть qd = 0..3.
PT_QB_HD int q6k_tile_kbase(int h, int l0, int qd) { return 128 * h + 32 * qd + l0; }
PT_QB_HD int q6k_ql_off(int h, int l0, int odd, int t4) { return 64 * h + 32 * odd + l0 + 4 * t4; }
PT_QB_HD int q6k_qh_off(int h, int l0, int t4) { return 128 + 32 * h + l0 + 4 * t4; }
PT_QB_HD int q6k_sc_idx(int h, int l0, int qd) { return 8 * h + (l0 >> 4) + 2 * qd; }

}  // namespace qb
}  // namespace cuda
}  // namespace at
