#pragma once
// ============================================================================
// FastMath.h — float32 exp/log/sin/cos/tanh/sigmoid in plain, branch-free C++
// ============================================================================
// For targets without the AVX2 kernels of VectorizedOps.h (E2K, NEON, NMC4, scalar). A libm call
// inside a loop keeps the compiler from pipelining it: on Elbrus E2S std::exp costs 88 ns per
// element, exp() below 9 ns. Same Cephes/Eigen polynomials as the AVX2 versions, full float range
// (0, denormals, inf, NaN). Argument reduction and scaling are done in double: the split-constant
// float tricks fall apart when the build allows reassociation (LCC -ffast). sin/cos reduce up to
// |x| = 8192: see trig_in_range().
// ============================================================================

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

// The iterations of the next loop do not depend on each other through memory.
#if defined(__e2k__)
#define PT_IVDEP _Pragma("ivdep")
#elif defined(__clang__)
#define PT_IVDEP _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define PT_IVDEP _Pragma("GCC ivdep")
#elif defined(_MSC_VER)
#define PT_IVDEP __pragma(loop(ivdep))
#else
#define PT_IVDEP
#endif
// Visual Studio 2022 rejects __pragma(loop(...)) inside a lambda body (C2059, C3925); 2019 accepts it.
#if defined(_MSC_VER) && !defined(__clang__)
#define PT_IVDEP_IN_LAMBDA
#else
#define PT_IVDEP_IN_LAMBDA PT_IVDEP
#endif

namespace at {
namespace native {
namespace tuda {
namespace fast {

inline float from_bits(int32_t i) { float f; std::memcpy(&f, &i, 4); return f; }
// 2^n for any n an exp() result can need.
inline double pow2(int32_t n) {
    const int64_t bits = static_cast<int64_t>(n + 1023) << 52;
    double d;
    std::memcpy(&d, &bits, 8);
    return d;
}
inline int32_t to_bits(float f) { int32_t i; std::memcpy(&i, &f, 4); return i; }

// Nearest integer, |x| < 2^30; halves go away from zero.
inline int32_t nearest(float x) { return static_cast<int32_t>(x + (x < 0.0f ? -0.5f : 0.5f)); }

inline float exp(float input) {
    // The bounds let the result reach inf / 0 by itself.
    float x = input > 100.0f ? 100.0f : input;
    x = x < -110.0f ? -110.0f : x;
    x = input != input ? 0.0f : x;
    const int32_t n = nearest(x * 1.44269504088896341f);
    x = static_cast<float>(static_cast<double>(x) - n * 0.6931471805599453);
    float y = 1.9875691500E-4f;
    y = y * x + 1.3981999507E-3f;
    y = y * x + 8.3334519073E-3f;
    y = y * x + 4.1665795894E-2f;
    y = y * x + 1.6666665459E-1f;
    y = y * x + 5.0000001201E-1f;
    y = y * (x * x) + (x + 1.0f);
    y = static_cast<float>(static_cast<double>(y) * pow2(n));
    return input != input ? input : y;
}

inline float log(float input) {
    const bool tiny = input < 1.17549435e-38f;               // denormals: scale by 2^25
    const float scaled = tiny ? input * 33554432.0f : input;
    const int32_t bits = to_bits(scaled);
    float e = static_cast<float>(((bits >> 23) & 0xff) - 126 - (tiny ? 25 : 0));
    float x = from_bits((bits & 0x007fffff) | 0x3f000000);   // [0.5, 1)
    const bool low = x < 0.707106781186547524f;
    e = low ? e - 1.0f : e;
    x = low ? x + x - 1.0f : x - 1.0f;
    const float z = x * x;
    float y = 7.0376836292E-2f;
    y = y * x - 1.1514610310E-1f;
    y = y * x + 1.1676998740E-1f;
    y = y * x - 1.2420140846E-1f;
    y = y * x + 1.4249322787E-1f;
    y = y * x - 1.6668057665E-1f;
    y = y * x + 2.0000714765E-1f;
    y = y * x - 2.4999993993E-1f;
    y = y * x + 3.3333331174E-1f;
    y = y * x * z;
    y = y + e * -2.12194440e-4f;
    y = y - 0.5f * z;
    float r = x + y + e * 0.693359375f;
    r = input == 0.0f ? -std::numeric_limits<float>::infinity() : r;
    r = input < 0.0f ? std::numeric_limits<float>::quiet_NaN() : r;
    r = input == std::numeric_limits<float>::infinity() ? input : r;
    return input != input ? input : r;
}

// q * pi/2 keeps float precision here even next to a zero of the function; larger arguments, inf and NaN go to libm.
inline bool trig_in_range(float x) { return x >= -8192.0f && x <= 8192.0f; }

template <bool Cos>
inline float sincos_reduced(float input) {
    const float bounded = trig_in_range(input) ? input : 0.0f;
    const int32_t q = nearest(bounded * 0.636619772367581343f);
    const float r = static_cast<float>(static_cast<double>(bounded) - q * 1.5707963267948966);
    const int32_t quadrant = Cos ? q + 1 : q;
    const float z = r * r;
    float c = 2.443315711809948E-005f;
    c = c * z - 1.388731625493765E-003f;
    c = c * z + 4.166664568298827E-002f;
    c = c * z - 0.5f;
    c = c * z + 1.0f;
    float s = -1.9515295891E-4f;
    s = s * z + 8.3321608736E-3f;
    s = s * z - 1.6666654611E-1f;
    s = s * z * r + r;
    const float y = (quadrant & 1) ? c : s;
    return (quadrant & 2) ? -y : y;
}

inline float sin(float x) {
    return trig_in_range(x) ? (x == 0.0f ? x : sincos_reduced<false>(x)) : std::sin(x);
}
inline float cos(float x) { return trig_in_range(x) ? sincos_reduced<true>(x) : std::cos(x); }

inline float tanh(float input) {
    const float limit = 7.90531110763549805f;
    float x = input > limit ? limit : input;
    x = x < -limit ? -limit : x;
    const float z = x * x;
    float p = -2.76076847742355e-16f;
    p = p * z + 2.00018790482477e-13f;
    p = p * z - 8.60467152213735e-11f;
    p = p * z + 5.12229709037114e-08f;
    p = p * z + 1.48572235717979e-05f;
    p = p * z + 6.37261928875436e-04f;
    p = p * z + 4.89352455891786e-03f;
    float q = 1.19825839466702e-06f;
    q = q * z + 1.18534705686654e-04f;
    q = q * z + 2.26843463243900e-03f;
    q = q * z + 4.89352518554385e-03f;
    float y = x * p / q;
    // To float precision tanh(x) is x below 4e-4 and +-1 above 9.
    y = input > 9.0f ? 1.0f : y;
    y = input < -9.0f ? -1.0f : y;
    return (input < 0.0004f && input > -0.0004f) || input != input ? input : y;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

}  // namespace fast
}  // namespace tuda
}  // namespace native
}  // namespace at
