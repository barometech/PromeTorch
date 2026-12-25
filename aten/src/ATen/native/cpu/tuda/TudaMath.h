#pragma once
// ============================================================================
// TudaMath.h — Vectorized transcendental math for all TUDA architectures
// ============================================================================
// Provides exp, log, sin, cos, tanh, sigmoid, etc. using the VecF abstraction.
// AVX2: uses existing Cephes implementations from VectorizedOps.h
// NEON: Cephes polynomial with NEON intrinsics
// E2K/NMC4/Scalar: std::math (LCC optimizes to packed FMA on Elbrus)
// ============================================================================

#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"

#if defined(TUDA_AVX2)
#include "aten/src/ATen/native/cpu/VectorizedOps.h"
#endif

#include <cmath>
#include <algorithm>

namespace at {
namespace native {
namespace tuda {

// ============================================================================
// exp
// ============================================================================

static inline VecF exp_vec(VecF x) {
#if defined(TUDA_AVX2)
    return VecF(vec::exp256_ps(x.val));
#elif defined(TUDA_NEON)
    // Cephes exp: same algorithm as AVX2, NEON intrinsics
    const float32x4_t exp_hi = vdupq_n_f32(100.0f);
    const float32x4_t exp_lo = vdupq_n_f32(-110.0f);
    const float32x4_t log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t c1     = vdupq_n_f32(0.693359375f);
    const float32x4_t c2     = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t p0 = vdupq_n_f32(1.9875691500E-4f);
    const float32x4_t p1 = vdupq_n_f32(1.3981999507E-3f);
    const float32x4_t p2 = vdupq_n_f32(8.3334519073E-3f);
    const float32x4_t p3 = vdupq_n_f32(4.1665795894E-2f);
    const float32x4_t p4 = vdupq_n_f32(1.6666665459E-1f);
    const float32x4_t p5 = vdupq_n_f32(5.0000001201E-1f);
    const float32x4_t one = vdupq_n_f32(1.0f);

    float32x4_t v = x.val;
    v = vminq_f32(v, exp_hi);
    v = vmaxq_f32(v, exp_lo);

    float32x4_t fx = vmulq_f32(v, log2e);
    fx = vrndnq_f32(fx); // round to nearest

    v = vsubq_f32(v, vmulq_f32(fx, c1));
    v = vsubq_f32(v, vmulq_f32(fx, c2));

    float32x4_t y = p0;
    y = vfmaq_f32(p1, y, v);
    y = vfmaq_f32(p2, y, v);
    y = vfmaq_f32(p3, y, v);
    y = vfmaq_f32(p4, y, v);
    y = vfmaq_f32(p5, y, v);
    y = vfmaq_f32(vaddq_f32(v, one), y, vmulq_f32(v, v));

    // 2^n in two halves (see vec::exp256_ps)
    const int32x4_t n  = vcvtnq_s32_f32(fx);
    const int32x4_t n1 = vshrq_n_s32(n, 1);
    const int32x4_t n2 = vsubq_s32(n, n1);
    const int32x4_t bias = vdupq_n_s32(0x7f);
    y = vmulq_f32(y, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, bias), 23)));
    return VecF(vmulq_f32(y, vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, bias), 23))));
#else
    // E2K / Scalar: element-wise std::exp
    VecF result;
#if defined(TUDA_E2K) || defined(TUDA_NMC4)
    result.v[0] = std::exp(x.v[0]); result.v[1] = std::exp(x.v[1]);
    result.v[2] = std::exp(x.v[2]); result.v[3] = std::exp(x.v[3]);
#else
    result = VecF(std::exp(x.val));
#endif
    return result;
#endif
}

// ============================================================================
// log
// ============================================================================

static inline VecF log_vec(VecF x) {
#if defined(TUDA_AVX2)
    return VecF(vec::log256_ps(x.val));
#elif defined(TUDA_E2K) || defined(TUDA_NMC4)
    VecF r;
    r.v[0] = std::log(x.v[0]); r.v[1] = std::log(x.v[1]);
    r.v[2] = std::log(x.v[2]); r.v[3] = std::log(x.v[3]);
    return r;
#elif defined(TUDA_NEON)
    // Simplified: use element-wise for NEON (can optimize later)
    float tmp[4];
    vst1q_f32(tmp, x.val);
    tmp[0] = std::log(tmp[0]); tmp[1] = std::log(tmp[1]);
    tmp[2] = std::log(tmp[2]); tmp[3] = std::log(tmp[3]);
    return VecF(vld1q_f32(tmp));
#else
    return VecF(std::log(x.val));
#endif
}

// ============================================================================
// sin, cos
// ============================================================================

static inline VecF sin_vec(VecF x) {
#if defined(TUDA_AVX2)
    return VecF(vec::sin256_ps(x.val));
#elif defined(TUDA_E2K) || defined(TUDA_NMC4)
    VecF r;
    r.v[0] = std::sin(x.v[0]); r.v[1] = std::sin(x.v[1]);
    r.v[2] = std::sin(x.v[2]); r.v[3] = std::sin(x.v[3]);
    return r;
#elif defined(TUDA_NEON)
    float tmp[4];
    vst1q_f32(tmp, x.val);
    tmp[0] = std::sin(tmp[0]); tmp[1] = std::sin(tmp[1]);
    tmp[2] = std::sin(tmp[2]); tmp[3] = std::sin(tmp[3]);
    return VecF(vld1q_f32(tmp));
#else
    return VecF(std::sin(x.val));
#endif
}

static inline VecF cos_vec(VecF x) {
#if defined(TUDA_AVX2)
    return VecF(vec::cos256_ps(x.val));
#elif defined(TUDA_E2K) || defined(TUDA_NMC4)
    VecF r;
    r.v[0] = std::cos(x.v[0]); r.v[1] = std::cos(x.v[1]);
    r.v[2] = std::cos(x.v[2]); r.v[3] = std::cos(x.v[3]);
    return r;
#elif defined(TUDA_NEON)
    float tmp[4];
    vst1q_f32(tmp, x.val);
    tmp[0] = std::cos(tmp[0]); tmp[1] = std::cos(tmp[1]);
    tmp[2] = std::cos(tmp[2]); tmp[3] = std::cos(tmp[3]);
    return VecF(vld1q_f32(tmp));
#else
    return VecF(std::cos(x.val));
#endif
}

// ============================================================================
// tanh
// ============================================================================

static inline VecF tanh_vec(VecF x) {
#if defined(TUDA_AVX2)
    return VecF(vec::tanh256_ps(x.val));
#else
    float v[VecF::width];
    x.store(v);
    for (float& e : v) e = std::tanh(e);
    return VecF::load(v);
#endif
}

// ============================================================================
// sigmoid = 1 / (1 + exp(-x))
// ============================================================================

static inline VecF sigmoid_vec(VecF x) {
#if defined(TUDA_AVX2)
    return VecF(vec::sigmoid256_ps(x.val));
#else
    VecF one = VecF::broadcast(1.0f);
    VecF negx = VecF::zero() - x;
    VecF ex = exp_vec(negx);
    return one / (one + ex);
#endif
}

// ============================================================================
// Simple unary ops via VecF
// ============================================================================

static inline VecF neg_vec(VecF v) { return v.neg(); }
static inline VecF abs_vec(VecF v) { return v.abs(); }
static inline VecF sqrt_vec(VecF v) { return v.sqrt(); }
static inline VecF rsqrt_vec(VecF v) { return v.rsqrt(); }
static inline VecF reciprocal_vec(VecF v) { return v.reciprocal(); }

// max/min return the second operand when one is NaN: keep the data second, so
// that NaN reaches the output instead of becoming a bound.
static inline VecF relu_vec(VecF v) {
    return VecF::zero().max(v);
}

static inline VecF silu_vec(VecF v) {
    return v * sigmoid_vec(v);
}

static inline VecF gelu_vec(VecF v) {
    // GELU approx: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    VecF half = VecF::broadcast(0.5f);
    VecF one = VecF::broadcast(1.0f);
    VecF c = VecF::broadcast(0.044715f);
    VecF sqrt2pi = VecF::broadcast(0.7978845608028654f); // sqrt(2/pi)
    VecF x3 = v * v * v;
    VecF inner = sqrt2pi * (v + c * x3);
    return half * v * (one + tanh_vec(inner));
}

static inline VecF leaky_relu_vec(VecF v, float alpha = 0.01f) {
    VecF pos = VecF::zero().max(v);
    VecF neg_part = v.min(VecF::zero()) * VecF::broadcast(alpha);
    return pos + neg_part;
}

static inline VecF clamp_vec(VecF v, float lo, float hi) {
    return VecF::broadcast(hi).min(VecF::broadcast(lo).max(v));
}

static inline VecF square_vec(VecF v) {
    return v * v;
}

static inline VecF ceil_vec(VecF v) { return v.ceil(); }
static inline VecF floor_vec(VecF v) { return v.floor(); }
static inline VecF round_vec(VecF v) { return v.round(); }

static inline VecF tan_vec(VecF v) {
    return sin_vec(v) / cos_vec(v);
}

static inline VecF log2_vec(VecF v) {
    return log_vec(v) * VecF::broadcast(1.4426950408889634f); // 1/ln(2)
}

static inline VecF log10_vec(VecF v) {
    return log_vec(v) * VecF::broadcast(0.4342944819032518f); // 1/ln(10)
}

static inline VecF sign_vec(VecF v) {
#if defined(TUDA_AVX2)
    __m256 zero = _mm256_setzero_ps();
    __m256 pos = _mm256_and_ps(_mm256_cmp_ps(v.val, zero, _CMP_GT_OS), _mm256_set1_ps(1.0f));
    __m256 neg = _mm256_and_ps(_mm256_cmp_ps(v.val, zero, _CMP_LT_OS), _mm256_set1_ps(-1.0f));
    return VecF(_mm256_or_ps(pos, neg));
#elif defined(TUDA_E2K) || defined(TUDA_NMC4)
    VecF r;
    for (int i = 0; i < 4; ++i) r.v[i] = (v.v[i] > 0.0f) ? 1.0f : ((v.v[i] < 0.0f) ? -1.0f : 0.0f);
    return r;
#elif defined(TUDA_NEON)
    float tmp[4];
    vst1q_f32(tmp, v.val);
    for (int i = 0; i < 4; ++i) tmp[i] = (tmp[i] > 0.0f) ? 1.0f : ((tmp[i] < 0.0f) ? -1.0f : 0.0f);
    return VecF(vld1q_f32(tmp));
#else
    return VecF((v.val > 0.0f) ? 1.0f : ((v.val < 0.0f) ? -1.0f : 0.0f));
#endif
}

// ============================================================================
// Reduction helpers
// ============================================================================

static inline float vec_max(const float* data, int64_t n) {
#if defined(TUDA_AVX2)
    return vec::vectorized_max(data, n);
#else
    float result = -INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) return data[i];
        if (data[i] > result) result = data[i];
    }
    return result;
#endif
}

static inline float vec_min(const float* data, int64_t n) {
#if defined(TUDA_AVX2)
    return vec::vectorized_min(data, n);
#else
    float result = INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        if (std::isnan(data[i])) return data[i];
        if (data[i] < result) result = data[i];
    }
    return result;
#endif
}

} // namespace tuda
} // namespace native
} // namespace at
