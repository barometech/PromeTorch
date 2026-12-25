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

namespace at {
namespace native {
namespace vmath {

inline double exp(double x) { return std::exp(x); }

inline float exp(float x) {
    const float c = x > 89.0f ? 89.0f : (x < -104.0f ? -104.0f : x);   // keeps NaN
    const float scaled = c * 1.44269504088896341f;
    const float finite = scaled == scaled ? scaled : 0.0f;
    const int32_t n = static_cast<int32_t>(finite + (finite < 0.0f ? -0.5f : 0.5f));
    const float f = static_cast<float>(n);
    const float r = (c - f * 0.693359375f) + f * 2.12194440e-4f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.66666667e-1f + r * (4.16666667e-2f +
                    r * (8.33333333e-3f + r * (1.38888889e-3f + r * 1.98412698e-4f))))));
    // 2^n in two factors: n reaches 128 and the subnormal range.
    const int32_t half = n >> 1;
    const uint32_t a = static_cast<uint32_t>(half + 127) << 23, b = static_cast<uint32_t>(n - half + 127) << 23;
    float fa, fb;
    std::memcpy(&fa, &a, sizeof(fa));
    std::memcpy(&fb, &b, sizeof(fb));
    return p * fa * fb;
}

template <typename T>
inline T sigmoid(T x) { return T(1) / (T(1) + vmath::exp(-x)); }

// Standard normal distribution function: 0.5 * erfc(-x / sqrt(2)), accurate in the left tail.
inline double normal_cdf(double x) { return 0.5 * std::erfc(-x * 0.70710678118654752440); }

inline float normal_cdf(float x) {
    // erfc(z) for z >= 0: Chebyshev fit from Numerical Recipes, relative error 1.2e-7.
    const float z = (x < 0.0f ? -x : x) * 0.70710678118654752440f;
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float q = 0.5f * t * vmath::exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f +
        t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
        t * (-0.82215223f + t * 0.17087277f)))))))));
    return x < 0.0f ? q : 1.0f - q;
}

}  // namespace vmath
}  // namespace native
}  // namespace at
