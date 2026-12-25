#pragma once
// ============================================================================
// VectorizedOps.h — AVX2 SIMD implementations for transcendental functions
// Cephes-derived polynomial approximations, float32 accuracy ~1e-7
// NOTE: This file is AVX2-only. On non-x86 platforms, use TudaMath.h instead.
// ============================================================================

#if defined(__AVX2__) || defined(__AVX__) || defined(_MSC_VER)

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <immintrin.h>
#endif

#include <cmath>
#include <limits>
#include <cstdint>

namespace at {
namespace native {
namespace vec {

// ============================================================================
// AVX2 Constants
// ============================================================================

static inline __m256 _ps256_1()    { return _mm256_set1_ps(1.0f); }
static inline __m256 _ps256_0p5()  { return _mm256_set1_ps(0.5f); }
static inline __m256 _ps256_0()    { return _mm256_setzero_ps(); }
static inline __m256i _pi256_0x7f(){ return _mm256_set1_epi32(0x7f); }

static inline __m256 _ps256_sign_mask() {
    return _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000)));
}
static inline __m256 _ps256_abs_mask() {
    return _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
}

// ============================================================================
// Horizontal sum of 8 floats
// ============================================================================
static inline float hsum_avx2(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    lo = _mm_add_ps(lo, hi);          // 4 floats
    __m128 shuf = _mm_movehdup_ps(lo); // {1,1,3,3}
    lo = _mm_add_ps(lo, shuf);        // {0+1, _, 2+3, _}
    shuf = _mm_movehl_ps(shuf, lo);   // {2+3, ...}
    lo = _mm_add_ss(lo, shuf);        // {0+1+2+3, ...}
    return _mm_cvtss_f32(lo);
}

// ============================================================================
// AVX2 exp(x) — Cephes-derived, full float range (0, denormals, inf, NaN), ~1 ulp
// ============================================================================
static inline __m256 exp256_ps(__m256 x) {
    // Wide enough for the result to reach inf / 0 by itself, narrow enough for the two
    // half-exponents below to stay normal.
    const __m256 exp_hi = _mm256_set1_ps(100.0f);
    const __m256 exp_lo = _mm256_set1_ps(-110.0f);
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 c1     = _mm256_set1_ps(0.693359375f);
    const __m256 c2     = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 p0     = _mm256_set1_ps(1.9875691500E-4f);
    const __m256 p1     = _mm256_set1_ps(1.3981999507E-3f);
    const __m256 p2     = _mm256_set1_ps(8.3334519073E-3f);
    const __m256 p3     = _mm256_set1_ps(4.1665795894E-2f);
    const __m256 p4     = _mm256_set1_ps(1.6666665459E-1f);
    const __m256 p5     = _mm256_set1_ps(5.0000001201E-1f);
    const __m256 one    = _ps256_1();

    // min/max return the second operand when one is NaN: x goes second.
    x = _mm256_min_ps(exp_hi, x);
    x = _mm256_max_ps(exp_lo, x);

    // fx = round(x * log2(e))
    __m256 fx = _mm256_mul_ps(x, log2e);
    fx = _mm256_round_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    // x = x - fx * ln(2)  (high+low for precision)
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, c1));
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, c2));

    // Polynomial: 1 + x*(p4 + x*(p3 + x*(p2 + x*(p1 + x*p0))))
    __m256 y = p0;
    y = _mm256_fmadd_ps(y, x, p1);
    y = _mm256_fmadd_ps(y, x, p2);
    y = _mm256_fmadd_ps(y, x, p3);
    y = _mm256_fmadd_ps(y, x, p4);
    y = _mm256_fmadd_ps(y, x, p5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, one));

    // Multiply by 2^n in two halves: n up to 144 and down to -159 does not fit one
    // float exponent, and results below 2^-126 are denormal.
    const __m256i n  = _mm256_cvtps_epi32(fx);
    const __m256i n1 = _mm256_srai_epi32(n, 1);
    const __m256i n2 = _mm256_sub_epi32(n, n1);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n1, _pi256_0x7f()), 23)));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n2, _pi256_0x7f()), 23)));
}

// ============================================================================
// AVX2 log(x) — Cephes-derived, accuracy ~1e-7
// ============================================================================
static inline __m256 log256_ps(__m256 x) {
    const __m256 min_norm = _mm256_castsi256_ps(_mm256_set1_epi32(0x00800000));
    const __m256 inv_mant_mask = _mm256_castsi256_ps(_mm256_set1_epi32(~0x7f800000));
    const __m256 c_0p5    = _ps256_0p5();
    const __m256 c_one    = _ps256_1();
    const __m256 c_sqrthf = _mm256_set1_ps(0.707106781186547524f);

    const __m256 log_p0 = _mm256_set1_ps(7.0376836292E-2f);
    const __m256 log_p1 = _mm256_set1_ps(-1.1514610310E-1f);
    const __m256 log_p2 = _mm256_set1_ps(1.1676998740E-1f);
    const __m256 log_p3 = _mm256_set1_ps(-1.2420140846E-1f);
    const __m256 log_p4 = _mm256_set1_ps(1.4249322787E-1f);
    const __m256 log_p5 = _mm256_set1_ps(-1.6668057665E-1f);
    const __m256 log_p6 = _mm256_set1_ps(2.0000714765E-1f);
    const __m256 log_p7 = _mm256_set1_ps(-2.4999993993E-1f);
    const __m256 log_p8 = _mm256_set1_ps(3.3333331174E-1f);
    const __m256 log_q1 = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 log_q2 = _mm256_set1_ps(0.693359375f);

    const __m256 input = x;

    // Extract exponent
    __m256i emm0 = _mm256_srli_epi32(_mm256_castps_si256(x), 23);
    x = _mm256_and_ps(x, inv_mant_mask);
    x = _mm256_or_ps(x, c_0p5);

    emm0 = _mm256_sub_epi32(emm0, _mm256_set1_epi32(0x7f));
    __m256 e = _mm256_cvtepi32_ps(emm0);
    e = _mm256_add_ps(e, c_one);

    // Adjust if mantissa < sqrt(0.5)
    __m256 mask = _mm256_cmp_ps(x, c_sqrthf, _CMP_LT_OS);
    __m256 tmp = _mm256_and_ps(x, mask);
    x = _mm256_sub_ps(x, c_one);
    e = _mm256_sub_ps(e, _mm256_and_ps(c_one, mask));
    x = _mm256_add_ps(x, tmp);

    __m256 z = _mm256_mul_ps(x, x);

    // Polynomial
    __m256 y = log_p0;
    y = _mm256_fmadd_ps(y, x, log_p1);
    y = _mm256_fmadd_ps(y, x, log_p2);
    y = _mm256_fmadd_ps(y, x, log_p3);
    y = _mm256_fmadd_ps(y, x, log_p4);
    y = _mm256_fmadd_ps(y, x, log_p5);
    y = _mm256_fmadd_ps(y, x, log_p6);
    y = _mm256_fmadd_ps(y, x, log_p7);
    y = _mm256_fmadd_ps(y, x, log_p8);
    y = _mm256_mul_ps(y, x);
    y = _mm256_mul_ps(y, z);

    y = _mm256_fmadd_ps(e, log_q1, y);
    y = _mm256_sub_ps(y, _mm256_mul_ps(c_0p5, z));

    x = _mm256_add_ps(x, y);
    x = _mm256_fmadd_ps(e, log_q2, x);

    // Zero, denormals, negatives, inf and NaN: libm per lane.
    const int hard = 0xFF & ~_mm256_movemask_ps(_mm256_and_ps(
        _mm256_cmp_ps(input, min_norm, _CMP_GE_OQ),
        _mm256_cmp_ps(input, _mm256_set1_ps(INFINITY), _CMP_LT_OQ)));
    if (hard) {
        alignas(32) float in[8], out[8];
        _mm256_store_ps(in, input);
        _mm256_store_ps(out, x);
        for (int i = 0; i < 8; ++i)
            if (hard & (1 << i)) out[i] = std::log(in[i]);
        x = _mm256_load_ps(out);
    }
    return x;
}

// ============================================================================
// AVX2 sin(x) & cos(x) — Cephes polynomials, quadrant-exact, ~1 ulp of the result
// ============================================================================
template<bool Cos>
static inline __m256 sincos256_ps(__m256 input) {
    const __m256 abs_mask = _ps256_abs_mask();
    const __m256 c_2overpi = _mm256_set1_ps(0.636619772367581343f);
    // pi/2 split so that q * PIO2_A and q * PIO2_B are exact for q < 2^13
    const __m256 c_dp1 = _mm256_set1_ps(-1.5703125f);
    const __m256 c_dp2 = _mm256_set1_ps(-4.837512969970703125e-4f);
    const __m256 c_dp3 = _mm256_set1_ps(-7.5497899548918822e-8f);

    // q = round(x * 2/pi), r = x - q * pi/2 in [-pi/4, pi/4]
    const __m256 q = _mm256_round_ps(_mm256_mul_ps(input, c_2overpi),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(q, c_dp1, input);
    r = _mm256_fmadd_ps(q, c_dp2, r);
    r = _mm256_fmadd_ps(q, c_dp3, r);

    __m256i quadrant = _mm256_cvtps_epi32(q);
    if (Cos) quadrant = _mm256_add_epi32(quadrant, _mm256_set1_epi32(1));

    const __m256 z = _mm256_mul_ps(r, r);
    __m256 yc = _mm256_set1_ps(2.443315711809948E-005f);
    yc = _mm256_fmadd_ps(yc, z, _mm256_set1_ps(-1.388731625493765E-003f));
    yc = _mm256_fmadd_ps(yc, z, _mm256_set1_ps(4.166664568298827E-002f));
    yc = _mm256_fmadd_ps(yc, z, _mm256_set1_ps(-0.5f));
    yc = _mm256_fmadd_ps(yc, z, _ps256_1());

    __m256 ys = _mm256_set1_ps(-1.9515295891E-4f);
    ys = _mm256_fmadd_ps(ys, z, _mm256_set1_ps(8.3321608736E-3f));
    ys = _mm256_fmadd_ps(ys, z, _mm256_set1_ps(-1.6666654611E-1f));
    ys = _mm256_fmadd_ps(_mm256_mul_ps(ys, z), r, r);

    // odd quadrant -> cos polynomial, quadrants 2 and 3 -> negate
    const __m256 use_cos = _mm256_castsi256_ps(_mm256_slli_epi32(quadrant, 31));
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_srli_epi32(quadrant, 1), 31));
    __m256 y = _mm256_xor_ps(_mm256_blendv_ps(ys, yc, use_cos), sign);

    // Large arguments (the reduction above is no longer exact), inf and NaN: libm per lane.
    const int hard = _mm256_movemask_ps(_mm256_cmp_ps(
        _mm256_and_ps(input, abs_mask), _mm256_set1_ps(8192.0f), _CMP_NLE_UQ));
    if (hard) {
        alignas(32) float in[8], out[8];
        _mm256_store_ps(in, input);
        _mm256_store_ps(out, y);
        for (int i = 0; i < 8; ++i)
            if (hard & (1 << i)) out[i] = Cos ? std::cos(in[i]) : std::sin(in[i]);
        y = _mm256_load_ps(out);
    }
    return y;
}

static inline __m256 sin256_ps(__m256 x) { return sincos256_ps<false>(x); }
static inline __m256 cos256_ps(__m256 x) { return sincos256_ps<true>(x); }

// ============================================================================
// AVX2 tanh(x) — minimax rational x*P(x^2)/Q(x^2) (the Eigen coefficients). The previous
// 1 - 2/(1 + exp(2x)) cancelled near zero: tanh(1e-10) was 0.
// ============================================================================
static inline __m256 tanh256_ps(__m256 input) {
    const __m256 limit = _mm256_set1_ps(7.90531110763549805f);
    const __m256 x = _mm256_max_ps(_mm256_set1_ps(-7.90531110763549805f), _mm256_min_ps(limit, input));
    const __m256 z = _mm256_mul_ps(x, x);

    __m256 p = _mm256_set1_ps(-2.76076847742355e-16f);
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(2.00018790482477e-13f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-8.60467152213735e-11f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(5.12229709037114e-08f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.48572235717979e-05f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(6.37261928875436e-04f));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(4.89352455891786e-03f));

    __m256 q = _mm256_set1_ps(1.19825839466702e-06f);
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(1.18534705686654e-04f));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(2.26843463243900e-03f));
    q = _mm256_fmadd_ps(q, z, _mm256_set1_ps(4.89352518554385e-03f));

    __m256 y = _mm256_div_ps(_mm256_mul_ps(x, p), q);
    // To float precision tanh(x) is x below 4e-4 and +-1 above 9.
    const __m256 a = _mm256_and_ps(input, _ps256_abs_mask());
    const __m256 unit = _mm256_or_ps(_ps256_1(), _mm256_and_ps(input, _ps256_sign_mask()));
    y = _mm256_blendv_ps(y, unit, _mm256_cmp_ps(a, _mm256_set1_ps(9.0f), _CMP_GT_OQ));
    return _mm256_blendv_ps(y, input, _mm256_cmp_ps(a, _mm256_set1_ps(0.0004f), _CMP_LT_OQ));
}

// ============================================================================
// AVX2 sigmoid(x) = 1 / (1 + exp(-x)); exp saturates to 0 / inf by itself
// ============================================================================
static inline __m256 sigmoid256_ps(__m256 x) {
    const __m256 one = _ps256_1();
    const __m256 ex = exp256_ps(_mm256_xor_ps(x, _ps256_sign_mask()));
    return _mm256_div_ps(one, _mm256_add_ps(one, ex));
}

// ============================================================================
// Vectorized apply: process array with AVX2 function + scalar tail
// ============================================================================
template<typename AVXFunc, typename ScalarFunc>
static inline void vectorized_apply(const float* in, float* out, int64_t n,
                                     AVXFunc avx_fn, ScalarFunc scalar_fn) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        _mm256_storeu_ps(out + i, avx_fn(v));
    }
    for (; i < n; ++i) {
        out[i] = scalar_fn(in[i]);
    }
}

// Binary variant
template<typename AVXFunc, typename ScalarFunc>
static inline void vectorized_binary(const float* a, const float* b, float* out, int64_t n,
                                      AVXFunc avx_fn, ScalarFunc scalar_fn) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, avx_fn(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = scalar_fn(a[i], b[i]);
    }
}

// Fill variant
static inline void vectorized_fill(float* out, float val, int64_t n) {
    __m256 v = _mm256_set1_ps(val);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm256_storeu_ps(out + i,      v);
        _mm256_storeu_ps(out + i + 8,  v);
        _mm256_storeu_ps(out + i + 16, v);
        _mm256_storeu_ps(out + i + 24, v);
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, v);
    }
    for (; i < n; ++i) {
        out[i] = val;
    }
}

// ============================================================================
// AVX2 Reduction helpers
// ============================================================================
static inline float vectorized_sum(const float* data, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(data + i));
        acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(data + i + 8));
        acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(data + i + 16));
        acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(data + i + 24));
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float total = hsum_avx2(acc0);
    for (; i < n; ++i) total += data[i];
    return total;
}

// NaN if any element is NaN (PyTorch).
static inline float vectorized_max(const float* data, int64_t n) {
    __m256 a0 = _mm256_set1_ps(-INFINITY), a1 = a0, a2 = a0, a3 = a0;
    __m256 nan = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(data + i),      v1 = _mm256_loadu_ps(data + i + 8);
        const __m256 v2 = _mm256_loadu_ps(data + i + 16), v3 = _mm256_loadu_ps(data + i + 24);
        nan = _mm256_or_ps(nan, _mm256_or_ps(_mm256_cmp_ps(v0, v1, _CMP_UNORD_Q),
                                             _mm256_cmp_ps(v2, v3, _CMP_UNORD_Q)));
        a0 = _mm256_max_ps(a0, v0);
        a1 = _mm256_max_ps(a1, v1);
        a2 = _mm256_max_ps(a2, v2);
        a3 = _mm256_max_ps(a3, v3);
    }
    if (_mm256_movemask_ps(nan)) return std::numeric_limits<float>::quiet_NaN();
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));
    float result = -INFINITY;
    for (float v : lanes) if (v > result) result = v;
    for (; i < n; ++i) {
        if (std::isnan(data[i])) return data[i];
        if (data[i] > result) result = data[i];
    }
    return result;
}

// NaN if any element is NaN (PyTorch).
static inline float vectorized_min(const float* data, int64_t n) {
    __m256 a0 = _mm256_set1_ps(INFINITY), a1 = a0, a2 = a0, a3 = a0;
    __m256 nan = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(data + i),      v1 = _mm256_loadu_ps(data + i + 8);
        const __m256 v2 = _mm256_loadu_ps(data + i + 16), v3 = _mm256_loadu_ps(data + i + 24);
        nan = _mm256_or_ps(nan, _mm256_or_ps(_mm256_cmp_ps(v0, v1, _CMP_UNORD_Q),
                                             _mm256_cmp_ps(v2, v3, _CMP_UNORD_Q)));
        a0 = _mm256_min_ps(a0, v0);
        a1 = _mm256_min_ps(a1, v1);
        a2 = _mm256_min_ps(a2, v2);
        a3 = _mm256_min_ps(a3, v3);
    }
    if (_mm256_movemask_ps(nan)) return std::numeric_limits<float>::quiet_NaN();
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_min_ps(_mm256_min_ps(a0, a1), _mm256_min_ps(a2, a3)));
    float result = INFINITY;
    for (float v : lanes) if (v < result) result = v;
    for (; i < n; ++i) {
        if (std::isnan(data[i])) return data[i];
        if (data[i] < result) result = data[i];
    }
    return result;
}

} // namespace vec
} // namespace native
} // namespace at

#endif // defined(__AVX2__) || defined(__AVX__) || defined(_MSC_VER)
