#pragma once

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/VectorizedOps.h"
#include "aten/src/ATen/native/cpu/tuda/TudaVec.h"
#include "aten/src/ATen/native/cpu/tuda/TudaMath.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include "aten/src/ATen/native/cpu/ReduceLoops.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <algorithm>
#include <numeric>

// Threading via c10::ThreadPool (hot_loops.cpp handles parallelism for float)
// Non-float fallback paths run serially.

namespace at {
namespace native {

// ============================================================================
// Reduction Operations
// ============================================================================

// A02: PyTorch accumulates integral reductions (sum/prod/cumsum/cumprod) in int64 and
// returns Int64. Accumulating in the input dtype overflowed silently (300 ones in uint8 summed
// to 44; int32 sums past 2^31 were signed-overflow UB). Unsigned arithmetic gives the same
// two's-complement wrap as PyTorch for int64 overflow without UB.
namespace detail {

// max/min treat NaN as the extreme value, like PyTorch: the first NaN wins and stays.
inline double nan_max(double a, double b) { return max_improves(b, a) ? b : a; }
inline double nan_min(double a, double b) { return min_improves(b, a) ? b : a; }
inline c10::ScalarType reduction_out_dtype(c10::ScalarType in) {
    return c10::isIntegralType(in, /*include_bool=*/true) ? c10::ScalarType::Long : in;
}
inline int64_t wrap_add(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline int64_t wrap_mul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}

// Accumulator of sum/prod/cumsum/cumprod.
template <typename T>
using acc_type = typename std::conditional<std::is_integral<T>::value, int64_t, T>::type;
struct AddStep {
    int64_t operator()(int64_t a, int64_t b) const { return wrap_add(a, b); }
    template <typename T> T operator()(T a, T b) const { return a + b; }
};
struct MulStep {
    int64_t operator()(int64_t a, int64_t b) const { return wrap_mul(a, b); }
    template <typename T> T operator()(T a, T b) const { return a * b; }
};
// Extreme of a non-empty run; float has a SIMD kernel.
template <typename T>
T run_max(const T* p, int64_t n) { return fold_run<T>(p, n, p[0], [](T a, T v) { return max_improves(v, a) ? v : a; }); }
template <typename T>
T run_min(const T* p, int64_t n) { return fold_run<T>(p, n, p[0], [](T a, T v) { return min_improves(v, a) ? v : a; }); }
inline float run_max(const float* p, int64_t n) { return tuda::vec_max(p, n); }
inline float run_min(const float* p, int64_t n) { return tuda::vec_min(p, n); }
struct MaxImproves { template <typename T> bool operator()(T v, T best) const { return max_improves(v, best); } };
struct MinImproves { template <typename T> bool operator()(T v, T best) const { return min_improves(v, best); } };
} // namespace detail
PT_OPS_API Tensor sum(const Tensor& self);
PT_OPS_API Tensor sum(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor mean(const Tensor& self);
PT_OPS_API Tensor mean(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor prod(const Tensor& self);
PT_OPS_API Tensor max(const Tensor& self);
PT_OPS_API std::tuple<Tensor, Tensor> max(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor min(const Tensor& self);
PT_OPS_API std::tuple<Tensor, Tensor> min(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor argmax(const Tensor& self);
PT_OPS_API Tensor argmin(const Tensor& self);
PT_OPS_API Tensor argmax(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor argmin(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor var(const Tensor& self_in, bool unbiased = true);
PT_OPS_API Tensor std(const Tensor& self, bool unbiased = true);
PT_OPS_API Tensor norm(const Tensor& self_in, Scalar p = 2);
PT_OPS_API Tensor norm(const Tensor& self, Scalar p, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor var(const Tensor& self, int64_t dim, bool unbiased = true, bool keepdim = false);
PT_OPS_API Tensor std(const Tensor& self, int64_t dim, bool unbiased = true, bool keepdim = false);
PT_OPS_API Tensor prod(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API bool all(const Tensor& self);
PT_OPS_API bool any(const Tensor& self);
PT_OPS_API std::tuple<Tensor, Tensor> sort(const Tensor& self, int64_t dim = -1, bool descending = false);
PT_OPS_API Tensor argsort(const Tensor& self, int64_t dim = -1, bool descending = false);
PT_OPS_API std::tuple<Tensor, Tensor> topk(const Tensor& self, int64_t k, int64_t dim = -1,
                                         bool largest = true, bool sorted = true);
PT_OPS_API Tensor cumsum(const Tensor& self, int64_t dim);
PT_OPS_API Tensor logsumexp(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor logsumexp(const Tensor& self);
PT_OPS_API Tensor cumprod(const Tensor& self, int64_t dim);

} // namespace native
} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/ReduceOps-inl.h"
#endif
