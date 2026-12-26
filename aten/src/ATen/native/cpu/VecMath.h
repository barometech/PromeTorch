#pragma once

// ============================================================================
// Scalar math the compiler can vectorize
// ============================================================================
// Branch-free float versions of functions that appear inside element-wise lambdas
// (map_elements): called in a loop they compile to SIMD on every target, unlike libm.
// Relative error below 3e-7 over the whole range. Double goes to libm.

#include <cmath>
#include <cstdint>
#include <cstring>

#include "aten/src/ATen/native/cpu/tuda/FastMath.h"

namespace at {
namespace native {
namespace vmath {

namespace bits {
inline int32_t of(float x) { int32_t i; std::memcpy(&i, &x, sizeof(i)); return i; }
inline float to(int32_t i) { float x; std::memcpy(&x, &i, sizeof(x)); return x; }
// mask is all ones (a) or zero (b)
inline float select(int32_t mask, float a, float b) { return to((of(a) & mask) | (of(b) & ~mask)); }
}  // namespace bits

// Selections use bit masks: without -fno-trapping-math GCC keeps a branch around floating-point
// operations that only one side needs, and one branch keeps the whole loop scalar.
inline double exp(double x) { return std::exp(x); }

#if defined(__e2k__)
// LCC -ffast may reassociate the two-constant reduction below; FastMath.h reduces in double.
inline float exp(float x) { return tuda::fast::exp(x); }
#else
inline float exp(float x) {
    const int32_t u = bits::of(x), mag = u & 0x7fffffff;
    const float c = bits::to((u - mag) | (mag < 0x42d00000 ? mag : 0x42d00000));   // |x| <= 104
    const float scaled = c * 1.44269504088896341f;
    const int32_t n = static_cast<int32_t>(scaled + std::copysign(0.5f, scaled));
    const float f = static_cast<float>(n);
    const float r = (c - f * 0.693359375f) + f * 2.12194440e-4f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.66666667e-1f + r * (4.16666667e-2f +
                    r * (8.33333333e-3f + r * (1.38888889e-3f + r * 1.98412698e-4f))))));
    // 2^n in two factors: n runs over -150..150, beyond the exponent range on both sides.
    const int32_t half = n >> 1;
    const float y = p * bits::to((half + 127) << 23) * bits::to((n - half + 127) << 23);
    return bits::select(-static_cast<int32_t>(mag > 0x7f800000), x, y);   // NaN stays NaN
}
#endif

template <typename T>
inline T sigmoid(T x) { return T(1) / (T(1) + vmath::exp(-x)); }

// Standard normal distribution function: 0.5 * erfc(-x / sqrt(2)), accurate in the left tail.
inline double normal_cdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); }

inline float normal_cdf(float x) {
    // erfc(z) for z >= 0: Chebyshev fit from Numerical Recipes, relative error 1.2e-7.
    const float z = std::fabs(x) * 0.70710678118654752440f;
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float q = 0.5f * t * vmath::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f +
        t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
        t * (-0.82215223f + t * 0.17087277f)))))))));
    return bits::select(-static_cast<int32_t>(bits::of(x) < 0), q, 1.0f - q);
}

}  // namespace vmath
}  // namespace native
}  // namespace at
