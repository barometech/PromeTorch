#pragma once
// ============================================================================
// PromeTorch Python bindings — NaN / Inf classification that survives
// -ffast-math / -ffinite-math-only.
// ----------------------------------------------------------------------------
// The E2K build compiles every translation unit with LCC `-ffast`
// (CMakeLists.txt, E2K block), which implies -ffinite-math-only. Under that
// flag the compiler may assume no NaN/Inf exists and fold std::isnan /
// std::isinf / std::isfinite to constants: g++ 13 -O2 -ffast-math gives
// std::isnan(NaN) == 0 and std::isfinite(NaN) == 1 (audit PT-AUDIT-A07-031,
// audit/1fe1c4a/logs/A07/isnan_fastmath.log). Checks in the bindings that
// must hold on every target classify the IEEE-754 bit pattern instead.
// C++17 only (GCC / MSVC / LCC).
// ============================================================================

#include <cstdint>
#include <cstring>

namespace pyfp {

inline uint64_t bits(double v) {
    uint64_t u;
    std::memcpy(&u, &v, sizeof u);
    return u;
}
inline bool is_nonfinite(double v) { return ((bits(v) >> 52) & 0x7ffu) == 0x7ffu; }
inline bool is_nan(double v) { return is_nonfinite(v) && (bits(v) & 0xfffffffffffffULL) != 0; }
inline bool is_inf(double v) { return is_nonfinite(v) && (bits(v) & 0xfffffffffffffULL) == 0; }
inline bool is_finite(double v) { return !is_nonfinite(v); }

}  // namespace pyfp
