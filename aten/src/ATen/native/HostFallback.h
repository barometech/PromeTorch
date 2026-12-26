#pragma once

// ============================================================================
// Running a native (CPU) operator on CUDA tensors
// ============================================================================
// Native operators read tensor memory directly, so a device tensor must never reach their
// loops. Each of them therefore starts with PT_HOST_FALLBACK(op, args...): when any argument
// lives on a GPU, the arguments are downloaded, the same operator runs on the host, and tensor
// results go back to that GPU. Ops with a real kernel are dispatched earlier (Tensor methods in
// ATen.h, at::cuda_ops) and get here only for a dtype, shape or layout the kernel lacks.
//
// The same entry point covers Half and BFloat16: the loops are instantiated for Float and
// Double only, so 16-bit arguments are widened to Float, the operator runs, and floating
// results are rounded back (each result is the correctly rounded Float result, as in PyTorch).

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/cuda/CUDADispatch.h"

#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace at { namespace detail {

// For kernels written over raw host memory: a dense CPU copy of `t` ...
inline Tensor host_dense(const Tensor& t) {
#ifdef PT_USE_CUDA
    if (t.defined() && t.is_cuda()) return at::to_cpu(t);
#endif
    return t.defined() ? t.contiguous() : t;
}
// ... and their result back on the device of `ref`.
inline Tensor on_device_of(const Tensor& t, const Tensor& ref) {
#ifdef PT_USE_CUDA
    if (t.defined() && ref.defined() && ref.is_cuda()) return at::to_cuda_like(t, ref);
#endif
    return t;
}

// 16-bit floating arguments of one call and the dtype of its floating results.
struct ReducedScan {
    bool found = false;          // at least one Half/BFloat16 argument
    bool wide = false;           // a dimensioned Float/Double/Complex argument: result keeps its dtype
    c10::ScalarType dtype = c10::ScalarType::Float;

    static bool is_reduced(const Tensor& t) {
        return t.defined() && (t.dtype() == c10::ScalarType::Half || t.dtype() == c10::ScalarType::BFloat16);
    }
    void add(const Tensor& t) {
        if (is_reduced(t)) {
            if (found && dtype != t.dtype()) dtype = c10::ScalarType::Float;   // Half with BFloat16
            else dtype = t.dtype();
            found = true;
        } else if (t.defined() && t.dim() > 0 && !c10::isIntegralType(t.dtype(), /*includeBool=*/true)) {
            wide = true;
        }
    }
    void add(const std::vector<Tensor>& ts) { for (const Tensor& t : ts) add(t); }
    void add(const std::optional<Tensor>& t) { if (t) add(*t); }
    template<typename T> void add(const T&) {}

    template<typename... Args>
    static ReducedScan of(const Args&... args) {
        ReducedScan scan;
        (scan.add(args), ...);
        if (scan.wide) scan.dtype = c10::ScalarType::Float;
        return scan;
    }
};

inline Tensor widen(const Tensor& t) { return ReducedScan::is_reduced(t) ? t.to(c10::ScalarType::Float) : t; }
inline std::vector<Tensor> widen(const std::vector<Tensor>& ts) {
    std::vector<Tensor> out;
    for (const Tensor& t : ts) out.push_back(widen(t));
    return out;
}
inline std::optional<Tensor> widen(const std::optional<Tensor>& t) {
    return t ? std::optional<Tensor>(widen(*t)) : t;
}
template<typename T> const T& widen(const T& x) { return x; }

// Float results become `dtype`; structs of tensors keep the Float they were computed in.
inline Tensor narrow_result(const Tensor& t, c10::ScalarType dtype) {
    return t.defined() && t.dtype() == c10::ScalarType::Float && dtype != t.dtype() ? t.to(dtype) : t;
}
inline std::vector<Tensor> narrow_result(const std::vector<Tensor>& ts, c10::ScalarType dtype) {
    std::vector<Tensor> out;
    for (const Tensor& t : ts) out.push_back(narrow_result(t, dtype));
    return out;
}
template<typename... Ts>
std::tuple<Ts...> narrow_result(const std::tuple<Ts...>& r, c10::ScalarType dtype) {
    return std::apply([&](const Ts&... t) { return std::tuple<Ts...>(narrow_result(t, dtype)...); }, r);
}
template<typename T> T narrow_result(T x, c10::ScalarType) { return x; }

template<typename Op, typename... Args>
auto run_widened(c10::ScalarType dtype, Op&& op, const Args&... args) {
    return narrow_result(op(widen(args)...), dtype);
}
template<typename Op, typename... Args>
Tensor& run_widened_(Op&& op, Tensor& self, const Args&... args) {
    if (!ReducedScan::is_reduced(self)) {
        op(self, widen(args)...);
        return self;
    }
    Tensor wide = self.to(c10::ScalarType::Float);
    op(wide, widen(args)...);
    return self.copy_(wide);
}

}}  // namespace at::detail

#define PT_WIDEN_REDUCED(op, ...)                                                                \
    if (const auto pt_reduced_ = ::at::detail::ReducedScan::of(__VA_ARGS__); pt_reduced_.found)  \
        return ::at::detail::run_widened(pt_reduced_.dtype,                                      \
            [](const auto&... pt_args_) { return op(pt_args_...); }, __VA_ARGS__)

#define PT_WIDEN_REDUCED_INPLACE(op, ...)                                                        \
    if (::at::detail::ReducedScan::of(__VA_ARGS__).found)                                        \
        return ::at::detail::run_widened_(                                                       \
            [](Tensor& pt_self_, const auto&... pt_args_) { op(pt_self_, pt_args_...); }, __VA_ARGS__)

#ifdef PT_USE_CUDA

namespace at {
namespace detail {

// Which devices the arguments of one call live on.
struct DeviceScan {
    int cuda = -1;
    bool cpu = false;

    void add(const Tensor& t) {
        if (!t.defined()) return;
        if (t.is_cuda()) {
            const int index = t.device().index() >= 0 ? t.device().index() : 0;
            PT_CHECK_MSG(cuda < 0 || cuda == index,
                "Expected all tensors to be on the same device, but found at least two devices, cuda:",
                cuda, " and cuda:", index);
            cuda = index;
        } else if (t.dim() > 0 && c10::isFloatingType(t.dtype())) {
            // As in PyTorch, a 0-dim tensor or an index/mask on the CPU may accompany a CUDA tensor.
            cpu = true;
        }
    }
    void add(const std::vector<Tensor>& ts) { for (const Tensor& t : ts) add(t); }
    void add(const std::optional<Tensor>& t) { if (t) add(*t); }
    template<typename T> void add(const T&) {}

    template<typename... Args>
    static int cuda_index(const Args&... args) {
        DeviceScan scan;
        (scan.add(args), ...);
        PT_CHECK_MSG(scan.cuda < 0 || !scan.cpu,
            "Expected all tensors to be on the same device, but found at least two devices, cuda:",
            scan.cuda, " and cpu");
        return scan.cuda;
    }
};

inline Tensor on_host(const Tensor& t) { return t.defined() ? at::to_cpu(t) : t; }
inline std::vector<Tensor> on_host(const std::vector<Tensor>& ts) {
    std::vector<Tensor> out;
    for (const Tensor& t : ts) out.push_back(on_host(t));
    return out;
}
inline std::optional<Tensor> on_host(const std::optional<Tensor>& t) {
    return t ? std::optional<Tensor>(on_host(*t)) : t;
}
template<typename T> const T& on_host(const T& x) { return x; }

// Results: tensors go to the GPU; structs of tensors provide their own to_device_result (ADL).
inline Tensor to_device_result(const Tensor& t, int device) {
    return t.defined() ? at::to_cuda(t, device) : t;
}
inline std::vector<Tensor> to_device_result(const std::vector<Tensor>& ts, int device) {
    std::vector<Tensor> out;
    for (const Tensor& t : ts) out.push_back(to_device_result(t, device));
    return out;
}
template<typename... Ts>
std::tuple<Ts...> to_device_result(const std::tuple<Ts...>& r, int device) {
    return std::apply([&](const Ts&... t) { return std::tuple<Ts...>(to_device_result(t, device)...); }, r);
}
template<typename T, std::enable_if_t<std::is_arithmetic<T>::value, int> = 0>
T to_device_result(T x, int) { return x; }

template<typename Op, typename... Args>
auto run_on_host(int device, Op&& op, const Args&... args) {
    return to_device_result(op(on_host(args)...), device);
}

template<typename Op, typename... Args>
Tensor& run_on_host_(Op&& op, Tensor& self, const Args&... args) {
    PT_CHECK_MSG(self.is_cuda(), "in-place operation on a CPU tensor with a CUDA argument");
    Tensor host = at::to_cpu(self);
    op(host, on_host(args)...);
    at::cuda_copy_(self, host);
    return self;
}

} // namespace detail
} // namespace at

#define PT_HOST_FALLBACK(op, ...)                                                                \
    if (const int pt_cuda_index_ = ::at::detail::DeviceScan::cuda_index(__VA_ARGS__);            \
        pt_cuda_index_ >= 0)                                                                     \
        return ::at::detail::run_on_host(pt_cuda_index_,                                         \
            [](const auto&... pt_args_) { return op(pt_args_...); }, __VA_ARGS__);               \
    PT_WIDEN_REDUCED(op, __VA_ARGS__)

#define PT_HOST_FALLBACK_INPLACE(op, ...)                                                        \
    if (::at::detail::DeviceScan::cuda_index(__VA_ARGS__) >= 0)                                  \
        return ::at::detail::run_on_host_(                                                       \
            [](Tensor& pt_self_, const auto&... pt_args_) { op(pt_self_, pt_args_...); }, __VA_ARGS__); \
    PT_WIDEN_REDUCED_INPLACE(op, __VA_ARGS__)

#else

#define PT_HOST_FALLBACK(op, ...) PT_WIDEN_REDUCED(op, __VA_ARGS__)
#define PT_HOST_FALLBACK_INPLACE(op, ...) PT_WIDEN_REDUCED_INPLACE(op, __VA_ARGS__)

#endif

// PT_TRY_CUDA(try_op, args...): return the result of a GPU kernel when one fits these arguments.
#ifdef PT_CUDA_INDEXING
#define PT_TRY_CUDA(op, ...)                                                                     \
    if (Tensor pt_out_; ::at::cuda_ops::op(__VA_ARGS__, pt_out_)) return pt_out_
#else
#define PT_TRY_CUDA(op, ...) static_cast<void>(0)
#endif
