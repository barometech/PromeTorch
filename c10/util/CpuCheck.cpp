// Stops with a message on an x86 processor without AVX2/FMA instead of dying later with
// "Illegal instruction". This file alone is compiled without AVX (see CMakeLists.txt).
#include <cstdio>
#include <cstdlib>

#if defined(PT_REQUIRES_AVX2) && defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
static bool cpu_is_enough() {
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = r[2] & (1 << 12), osxsave = r[2] & (1 << 27);
    if (!fma || !osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] & (1 << 5)) != 0;
}
#define PT_CPU_CHECK 1
#elif defined(PT_REQUIRES_AVX2) && defined(__x86_64__)
static bool cpu_is_enough() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#define PT_CPU_CHECK 1
#endif

#ifdef PT_CPU_CHECK
namespace {
struct CpuCheck {
    CpuCheck() {
        if (cpu_is_enough()) return;
        std::fputs("PromeTorch: this build needs a processor with AVX2 and FMA. "
                   "Rebuild with -DPT_USE_AVX=OFF -DPT_USE_AVX2=OFF for this machine.\n", stderr);
        std::_Exit(1);
    }
};
}  // namespace
#ifdef _MSC_VER
#pragma warning(disable : 4073)
#pragma init_seg(lib)
static CpuCheck check;
#else
static CpuCheck check __attribute__((init_priority(101)));
#endif
#endif
