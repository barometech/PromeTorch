#pragma once

// ============================================================================
// CUDA Dispatch Layer for PromeTorch
// ============================================================================
// This file provides device dispatch - operations automatically route to
// CPU or CUDA implementations based on tensor device

#if defined(PT_USE_CUDA) && !defined(PT_USE_ROCM)
#define PT_CUDA_INDEXING 1   // CUDAIndexing.cu is part of this build
#endif

#include "aten/src/ATen/core/Tensor.h"
#include "c10/core/Device.h"

#ifdef PT_USE_CUDA
#include "c10/cuda/CUDAAllocator.h"
#include "aten/src/ATen/cuda/CUDAOps.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif

namespace at {

// ============================================================================
// Device Transfer Functions
// ============================================================================

#ifdef PT_USE_CUDA

// Create a tensor on CUDA device
inline Tensor empty_cuda(c10::IntArrayRef sizes, c10::ScalarType dtype = c10::ScalarType::Float, int device = 0) {
    // Calculate total size (A02/R14: checked — negative dims / int64 / size_t overflow)
    size_t nbytes = c10::checked_storage_nbytes(sizes, dtype);

    // Allocate on CUDA
    auto& allocator = c10::cuda::CUDACachingAllocator::get();
    c10::DataPtr data_ptr = allocator.allocate(nbytes, device, nullptr);

    // Create storage
    auto* storage_impl = new c10::StorageImpl(nbytes, std::move(data_ptr), &allocator, false);
    c10::Storage storage(storage_impl);

    // Create TensorImpl
    std::vector<int64_t> sizes_vec(sizes.begin(), sizes.end());
    auto impl = std::make_shared<c10::TensorImpl>(
        storage,
        dtype,
        sizes_vec
    );

    return Tensor(impl);
}

namespace detail {

// Bytes between the first and the last element of a view, last element included.
inline size_t span_nbytes(const Tensor& t) {
    if (t.numel() == 0) return 0;
    int64_t last = 0;
    for (int64_t d = 0; d < t.dim(); ++d) last += (t.size(d) - 1) * t.stride(d);
    return static_cast<size_t>(last + 1) * t.itemsize();
}

// A CPU tensor with the sizes, strides and memory image of a CUDA view.
inline Tensor download_span(const Tensor& t) {
    const size_t nbytes = span_nbytes(t);
    c10::Storage storage = c10::Storage::create(nbytes, c10::kCPU);
    Tensor host(std::make_shared<c10::TensorImpl>(std::move(storage), t.dtype(), t.sizes(), t.strides(), 0));
    if (nbytes > 0) c10::cuda::cuda_memcpy_d2h(host.data_ptr(), t.data_ptr(), nbytes);
    return host;
}

inline void upload_span(Tensor& t, const Tensor& host) {
    const size_t nbytes = span_nbytes(t);
    if (nbytes > 0) c10::cuda::cuda_memcpy_h2d(t.data_ptr(), host.data_ptr(), nbytes);
}

} // namespace detail

#ifdef PT_CUDA_INDEXING
namespace cuda_ops { inline bool try_strided_copy(const Tensor& dst, const Tensor& src); }
#endif

// Copy tensor to CPU: the elements in logical order, whatever the strides of `src`.
inline Tensor to_cpu(const Tensor& src) {
    if (!src.is_cuda()) return src;
    if (!src.is_contiguous()) {
#ifdef PT_CUDA_INDEXING
        Tensor dense = empty_cuda(src.sizes(), src.dtype(), std::max<int>(src.device().index(), 0));
        if (cuda_ops::try_strided_copy(dense, src)) return to_cpu(dense);
#endif
        return detail::download_span(src).contiguous();
    }
    Tensor dst = empty(src.sizes(), TensorOptions().dtype(src.dtype()));
    if (src.nbytes() > 0) c10::cuda::cuda_memcpy_d2h(dst.data_ptr(), src.data_ptr(), src.nbytes());
    return dst;
}

// Copy tensor to CUDA
inline Tensor to_cuda(const Tensor& src, int device = 0) {
    if (src.is_cuda() && src.device().index() == device) {
        return src;  // Already on the right device
    }
    const Tensor host = to_cpu(src).contiguous();   // another GPU is reached through the host
    Tensor dst = empty_cuda(host.sizes(), host.dtype(), device);
    if (host.nbytes() > 0) c10::cuda::cuda_memcpy_h2d(dst.data_ptr(), host.data_ptr(), host.nbytes());

    // IMPORTANT: Preserve autograd metadata from source tensor
    // This ensures proper gradient tracking across device transfers
    auto* src_meta = src.autograd_meta();
    if (src_meta && src_meta->requires_grad_) {
        dst.set_requires_grad(true);
        auto* dst_meta = dst.autograd_meta();
        if (dst_meta) {
            // Copy key metadata fields
            dst_meta->is_leaf_ = src_meta->is_leaf_;
            dst_meta->output_nr_ = src_meta->output_nr_;
            dst_meta->retains_grad_ = src_meta->retains_grad_;
        }
    }
    return dst;
}

// `t` on the GPU that holds `ref`.
inline Tensor to_cuda_like(const Tensor& t, const Tensor& ref) { return to_cuda(t, ref.device().index()); }
inline Tensor empty_cuda_like(c10::IntArrayRef sizes, const Tensor& ref) {
    return empty_cuda(sizes, c10::ScalarType::Float, ref.device().index());
}

// dst[...] = src[...] when at least one side is on CUDA; same shape, any dtype and strides.
inline void cuda_copy_(Tensor& dst, const Tensor& src_) {
    PT_CHECK_MSG(dst.sizes() == src_.sizes(), "copy_: shapes of source and destination differ");
    const Tensor src = src_.dtype() == dst.dtype() ? src_ : src_.to(dst.dtype());
    if (dst.numel() == 0) return;
    if (dst.is_cuda() && src.is_cuda() && dst.device() == src.device() &&
        dst.is_contiguous() && src.is_contiguous()) {
        const char* d = static_cast<const char*>(dst.data_ptr());
        const char* s = static_cast<const char*>(src.data_ptr());
        const size_t n = dst.nbytes();
        if (d == s) return;
        if (d >= s + n || s >= d + n) {
            const c10::cuda::CUDAGuard guard(dst.device().index());
            c10::cuda::cuda_memcpy_d2d(dst.data_ptr(), s, n);
            return;
        }
    }
#ifdef PT_CUDA_INDEXING
    if (dst.is_cuda() && cuda_ops::try_strided_copy(dst, src)) return;
#endif
    const Tensor host = to_cpu(src);
    if (!dst.is_cuda()) {
        dst.copy_(host);
    } else if (dst.is_contiguous()) {
        const Tensor dense = host.contiguous();
        c10::cuda::cuda_memcpy_h2d(dst.data_ptr(), dense.data_ptr(), dst.nbytes());
    } else {
#ifdef PT_CUDA_INDEXING
        if (cuda_ops::try_strided_copy(dst, to_cuda(host, std::max<int>(dst.device().index(), 0)))) return;
#endif
        Tensor image = detail::download_span(dst);
        image.copy_(host);
        detail::upload_span(dst, image);
    }
}

// Copy tensor to specified device
inline Tensor to_device(const Tensor& src, c10::Device device) {
    if (device.is_cpu()) {
        return to_cpu(src);
    } else if (device.is_cuda()) {
        return to_cuda(src, device.index() >= 0 ? device.index() : 0);
    }
    PT_CHECK_MSG(false, "Unsupported device type");
    return Tensor();
}

#else

// Stub implementations when CUDA is not enabled
inline Tensor to_cuda(const Tensor& src, int device = 0) {
    PT_CHECK_MSG(false, "CUDA not enabled. Build with -DPT_USE_CUDA=ON");
    return Tensor();
}

inline Tensor to_cpu(const Tensor& src) {
    return src;  // Already on CPU
}

inline Tensor to_device(const Tensor& src, c10::Device device) {
    if (device.is_cpu()) {
        return src;
    }
    PT_CHECK_MSG(false, "CUDA not enabled. Build with -DPT_USE_CUDA=ON");
    return Tensor();
}

#endif

// ============================================================================
// High-Level CUDA Operations
// ============================================================================

namespace cuda_ops {

#ifdef PT_USE_CUDA

// Can a GPU kernel take these operands as they are? The kernels are float32 (`Half`: plus fp16)
// and element-wise over equal shapes; anything else goes to the native operator, which falls
// back to the host (native/HostFallback.h).
template<bool Half = false>
inline bool usable(const Tensor& self) {
    return self.is_cuda() && self.numel() > 0 &&
           (self.dtype() == c10::ScalarType::Float || (Half && self.dtype() == c10::ScalarType::Half));
}
template<bool Half = false, typename... Rest>
inline bool usable(const Tensor& self, const Rest&... rest) {
    return usable<Half>(self) &&
           ((rest.is_cuda() && rest.device() == self.device() && rest.dtype() == self.dtype() &&
             rest.sizes() == self.sizes()) && ...);
}
// The same for operands of different shapes (mm, bias addition, ...).
template<bool Half = false, typename... Rest>
inline bool usable_any_shape(const Tensor& self, const Rest&... rest) {
    return usable<Half>(self) &&
           ((usable<Half>(rest) && rest.device() == self.device() && rest.dtype() == self.dtype()) && ...);
}

// A kernel reads `numel()` consecutive floats: give it exactly that or refuse.
inline Tensor kernel_input(const Tensor& t, const Tensor& first, const char* op, bool half = false) {
    if (!t.defined()) return t;   // optional operand
    PT_CHECK_MSG(t.is_cuda() && t.device() == first.device(),
        "cuda_ops::", op, ": operands must be on the same CUDA device");
    PT_CHECK_MSG(t.dtype() == c10::ScalarType::Float || (half && t.dtype() == c10::ScalarType::Half),
        "cuda_ops::", op, ": no GPU kernel for dtype ", c10::toString(t.dtype()));
    return t.contiguous();
}

// Comparison kernels write 0.0f/1.0f; comparisons return Bool on every device.
inline Tensor to_bool(const Tensor& mask) {
    Tensor out = empty_cuda(mask.sizes(), c10::ScalarType::Bool, mask.device().index());
    at::cuda::launch_float_to_bool(mask.data_ptr<float>(), out.mutable_data_ptr<bool>(), mask.numel(), nullptr);
    return out;
}


// Element-wise operations
inline Tensor neg(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "neg");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_neg(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    return output;
}

inline Tensor abs(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "abs");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_abs(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    return output;
}

inline Tensor sqrt(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "sqrt");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_sqrt(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    return output;
}

inline Tensor rsqrt(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "rsqrt");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_rsqrt(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    return output;
}

inline Tensor exp(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "exp");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_exp(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    return output;
}

inline Tensor log(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "log");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_log(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    return output;
}

inline Tensor tanh(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "tanh", /*half=*/true);
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    if (input.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_tanh_fp16(
            reinterpret_cast<const __half*>(input.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            input.numel(), nullptr);
    } else {
        at::cuda::launch_tanh(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    }
    return output;
}

inline Tensor sigmoid(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "sigmoid", /*half=*/true);
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    if (input.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_sigmoid_fp16(
            reinterpret_cast<const __half*>(input.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            input.numel(), nullptr);
    } else {
        at::cuda::launch_sigmoid(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    }
    return output;
}

inline Tensor relu(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "relu", /*half=*/true);
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    if (input.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_relu_fp16(
            reinterpret_cast<const __half*>(input.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            input.numel(), nullptr);
    } else {
        at::cuda::launch_relu(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    }
    return output;
}

inline Tensor silu(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "silu", /*half=*/true);
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    if (input.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_silu_fp16(
            reinterpret_cast<const __half*>(input.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            input.numel(), nullptr);
    } else {
        at::cuda::launch_silu(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    }
    return output;
}

inline Tensor gelu(const Tensor& input_, bool tanh_approximation = false) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "gelu", /*half=*/true);
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    if (input.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_gelu_fp16(
            reinterpret_cast<const __half*>(input.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            input.numel(), nullptr);
    } else {
        (tanh_approximation ? at::cuda::launch_gelu : at::cuda::launch_gelu_exact)(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);
    }
    return output;
}

// Additional unary operations
inline Tensor log2(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "log2");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_log2(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor log10(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "log10");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_log10(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor tan(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "tan");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_tan(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor ceil(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "ceil");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_ceil(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor floor(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "floor");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_floor(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor round(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "round");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_round(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor sign(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "sign");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_sign(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor reciprocal(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "reciprocal");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_reciprocal(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

// Binary operations
// IMPORTANT: All element-wise CUDA ops read data_ptr sequentially, so inputs
// MUST be contiguous. Non-contiguous tensors (e.g., transposed views from t())
// have different physical vs logical layout and would produce wrong results.
inline Tensor add(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "add", /*half=*/true);
    const Tensor b = kernel_input(b_, a_, "add", /*half=*/true);
    PT_CHECK_MSG(a.numel() == b.numel(), "Tensors must have same number of elements");
    PT_CHECK_MSG(a.dtype() == b.dtype(), "add: dtype mismatch");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    if (ac.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_add_fp16(
            reinterpret_cast<const __half*>(ac.data_ptr<c10::Half>()),
            reinterpret_cast<const __half*>(bc.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            ac.numel(), nullptr);
    } else {
        at::cuda::launch_add(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    }
    return output;
}

inline Tensor sub(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "sub", /*half=*/true);
    const Tensor b = kernel_input(b_, a_, "sub", /*half=*/true);
    PT_CHECK_MSG(a.numel() == b.numel(), "Tensors must have same number of elements");
    PT_CHECK_MSG(a.dtype() == b.dtype(), "sub: dtype mismatch");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    if (ac.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_sub_fp16(
            reinterpret_cast<const __half*>(ac.data_ptr<c10::Half>()),
            reinterpret_cast<const __half*>(bc.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            ac.numel(), nullptr);
    } else {
        at::cuda::launch_sub(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    }
    return output;
}

inline Tensor mul(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "mul", /*half=*/true);
    const Tensor b = kernel_input(b_, a_, "mul", /*half=*/true);
    PT_CHECK_MSG(a.numel() == b.numel(), "Tensors must have same number of elements");
    PT_CHECK_MSG(a.dtype() == b.dtype(), "mul: dtype mismatch");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    if (ac.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_mul_fp16(
            reinterpret_cast<const __half*>(ac.data_ptr<c10::Half>()),
            reinterpret_cast<const __half*>(bc.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            ac.numel(), nullptr);
    } else {
        at::cuda::launch_mul(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    }
    return output;
}

inline Tensor div(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "div", /*half=*/true);
    const Tensor b = kernel_input(b_, a_, "div", /*half=*/true);
    PT_CHECK_MSG(a.numel() == b.numel(), "Tensors must have same number of elements");
    PT_CHECK_MSG(a.dtype() == b.dtype(), "div: dtype mismatch");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    if (ac.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_div_fp16(
            reinterpret_cast<const __half*>(ac.data_ptr<c10::Half>()),
            reinterpret_cast<const __half*>(bc.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            ac.numel(), nullptr);
    } else {
        at::cuda::launch_div(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    }
    return output;
}

inline Tensor mul_scalar(const Tensor& a_, float scalar) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "mul_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_mul_scalar(ac.data_ptr<float>(), scalar, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

inline Tensor add_scalar(const Tensor& a_, float scalar) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "add_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_add_scalar(ac.data_ptr<float>(), scalar, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

// Broadcasting mul: [outer, inner] * [outer, 1] or [outer, inner] * [inner]
inline Tensor mul_broadcast(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "mul_broadcast");
    const Tensor b = kernel_input(b_, a_, "mul_broadcast");
    // a is [outer, inner], b can be [outer, 1] or [inner]
    PT_CHECK_MSG(a.dim() == 2, "mul_broadcast: first tensor must be 2D");

    int64_t outer = a.size(0);
    int64_t inner = a.size(1);

    auto output = empty_cuda(a.sizes().vec(), a.dtype(), a.device().index());

    if (b.dim() == 2 && b.size(0) == outer && b.size(1) == 1) {
        // [outer, inner] * [outer, 1] -> broadcast row
        at::cuda::launch_mul_broadcast_row(
            a.data_ptr<float>(), b.data_ptr<float>(), output.mutable_data_ptr<float>(),
            outer, inner, nullptr);
    } else if (b.dim() == 1 && b.size(0) == inner) {
        // [outer, inner] * [inner] -> broadcast col
        at::cuda::launch_mul_broadcast_col(
            a.data_ptr<float>(), b.data_ptr<float>(), output.mutable_data_ptr<float>(),
            outer, inner, nullptr);
    } else {
        PT_CHECK_MSG(false, "mul_broadcast: unsupported shapes");
    }

    return output;
}

// Broadcasting add: [outer, inner] + [inner] (for bias addition)
inline Tensor add_broadcast(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "add_broadcast", /*half=*/true);
    const Tensor b = kernel_input(b_, a_, "add_broadcast", /*half=*/true);
    // a is [outer, inner], b is [inner] (bias vector)
    PT_CHECK_MSG(a.dim() == 2, "add_broadcast: first tensor must be 2D");
    PT_CHECK_MSG(b.dim() == 1 && b.size(0) == a.size(1), "add_broadcast: second tensor must be 1D with size matching last dim");

    int64_t outer = a.size(0);
    int64_t inner = a.size(1);

    auto output = empty_cuda(a.sizes().vec(), a.dtype(), a.device().index());
    if (a.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_add_broadcast_fp16(
            reinterpret_cast<const __half*>(a.data_ptr<c10::Half>()),
            reinterpret_cast<const __half*>(b.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            outer, inner, nullptr);
    } else {
        at::cuda::launch_add_broadcast_col(
            a.data_ptr<float>(), b.data_ptr<float>(), output.mutable_data_ptr<float>(),
            outer, inner, nullptr);
    }

    return output;
}

// Reductions
inline Tensor sum(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "sum");
    auto output = empty_cuda({}, input.dtype(), input.device().index());
    at::cuda::launch_sum(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);

    return output;
}

inline Tensor mean(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "mean");
    auto output = empty_cuda({}, input.dtype(), input.device().index());
    at::cuda::launch_mean(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);

    return output;
}

inline Tensor max(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "max");
    auto output = empty_cuda({}, input.dtype(), input.device().index());
    at::cuda::launch_max(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);

    return output;
}

inline Tensor min(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "min");
    auto output = empty_cuda({}, input.dtype(), input.device().index());
    at::cuda::launch_min(input.data_ptr<float>(), output.mutable_data_ptr<float>(), input.numel(), nullptr);

    return output;
}

// Dimensional reduction: sum over one dimension
#ifdef PT_CUDA_INDEXING
inline bool reduce(at::cuda::ReduceOp op, const Tensor& self, const int64_t* dim, bool keepdim, Tensor* values, Tensor* indices);
#endif

inline Tensor sum_dim(const Tensor& input_, int64_t dim, bool keepdim = false) {
#ifdef PT_CUDA_INDEXING
    if (Tensor out; reduce(at::cuda::ReduceOp::Sum, input_, &dim, keepdim, &out, nullptr)) return out;
#endif
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "sum_dim");
    auto sizes = input.sizes().vec();
    int64_t ndim = static_cast<int64_t>(sizes.size());
    if (dim < 0) dim += ndim;
    PT_CHECK_MSG(dim >= 0 && dim < ndim, "Dimension out of range");

    // Compute outer_size, reduce_size, inner_size
    int64_t outer_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= sizes[i];
    int64_t reduce_size = sizes[dim];
    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= sizes[i];

    // Output shape
    std::vector<int64_t> output_sizes;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) output_sizes.push_back(1);
        } else {
            output_sizes.push_back(sizes[i]);
        }
    }

    auto output = empty_cuda(output_sizes, input.dtype(), input.device().index());
    at::cuda::launch_sum_dim(input.data_ptr<float>(), output.mutable_data_ptr<float>(),
                             outer_size, reduce_size, inner_size, nullptr);

    return output;
}

// Helper to check if tensor is transposed (row-major vs col-major)
inline bool is_transposed_2d(const Tensor& t) {
    if (t.dim() != 2) return false;
    // Transposed: stride[0] == 1, stride[1] == size[0]
    // Normal:     stride[0] == size[1], stride[1] == 1
    return t.stride(0) == 1 && t.stride(1) == t.size(0);
}

// Matrix multiplication - use contiguous for now
// TODO: Add GEMM transpose detection to avoid CPU roundtrip
// A matrix (or a batch of them) for cuBLAS: a dense operand or a dense operand seen transposed goes in
// as it is, anything else is copied into a dense one.
struct GemmOperand { Tensor t; bool transposed; };
inline GemmOperand gemm_operand(const Tensor& t, const Tensor& first, const char* op) {
    const int64_t d = t.dim();
    if (d >= 2 && !t.is_contiguous() && t.stride(d - 2) == 1 && t.stride(d - 1) == t.size(d - 2) &&
        (d == 2 || t.stride(0) == t.size(1) * t.size(2)) && usable_any_shape(first, t)) return {t, true};
    return {kernel_input(t, first, op), false};
}

inline Tensor mm(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    PT_CHECK_MSG(a_.dim() == 2 && b_.dim() == 2, "mm expects 2D tensors");
    PT_CHECK_MSG(a_.size(1) == b_.size(0), "Matrix dimensions incompatible for multiplication");
    const GemmOperand a = gemm_operand(a_, a_, "mm"), b = gemm_operand(b_, a_, "mm");
    const int M = static_cast<int>(a_.size(0)), K = static_cast<int>(a_.size(1)), N = static_cast<int>(b_.size(1));

    auto output = empty_cuda({M, N}, a_.dtype(), a_.device().index());
    at::cuda::launch_gemm(a.t.data_ptr<float>(), b.t.data_ptr<float>(), output.mutable_data_ptr<float>(),
                          M, N, K, 1.0f, 0.0f, a.transposed, b.transposed, nullptr);
    // No sync needed: all ops on default stream, CUDA guarantees ordered execution.
    // Sync happens implicitly in to_cpu() when results are needed on host.
    return output;
}

// Batched matrix multiplication
inline Tensor bmm(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    PT_CHECK_MSG(a_.dim() == 3 && b_.dim() == 3, "bmm expects 3D tensors");
    PT_CHECK_MSG(a_.size(0) == b_.size(0), "Batch sizes must match");
    PT_CHECK_MSG(a_.size(2) == b_.size(1), "Matrix dimensions incompatible");
    const GemmOperand a = gemm_operand(a_, a_, "bmm"), b = gemm_operand(b_, a_, "bmm");
    const int batch = static_cast<int>(a_.size(0)), M = static_cast<int>(a_.size(1));
    const int K = static_cast<int>(a_.size(2)), N = static_cast<int>(b_.size(2));

    auto output = empty_cuda({batch, M, N}, a_.dtype(), a_.device().index());
    at::cuda::launch_batched_gemm(a.t.data_ptr<float>(), b.t.data_ptr<float>(), output.mutable_data_ptr<float>(),
                                  batch, M, N, K, 1.0f, 0.0f, a.transposed, b.transposed, nullptr);
    return output;
}

// Matrix-vector multiplication
inline Tensor mv(const Tensor& mat_, const Tensor& vec_) {
    const c10::cuda::CUDAGuard guard(mat_.device().index());
    const Tensor mat = kernel_input(mat_, mat_, "mv");
    const Tensor vec = kernel_input(vec_, mat_, "mv");
    PT_CHECK_MSG(mat.dim() == 2 && vec.dim() == 1, "mv expects 2D matrix and 1D vector");
    PT_CHECK_MSG(mat.size(1) == vec.size(0), "Matrix and vector dimensions incompatible");

    // IMPORTANT: CUDA kernels require contiguous memory layout!
    Tensor mat_contig = mat;
    Tensor vec_contig = vec;

    int M = mat_contig.size(0);
    int N = mat_contig.size(1);

    auto output = empty_cuda({M}, mat_contig.dtype(), mat_contig.device().index());
    at::cuda::launch_gemv(mat_contig.data_ptr<float>(), vec_contig.data_ptr<float>(), output.mutable_data_ptr<float>(), M, N, nullptr);
    return output;
}

// Fill tensor
inline void fill_(Tensor& tensor, float value) {
    if (tensor.numel() == 0) return;
    if (tensor.is_contiguous() && tensor.dtype() == c10::ScalarType::Float) {
        const c10::cuda::CUDAGuard guard(tensor.device().index());
        at::cuda::launch_fill(tensor.mutable_data_ptr<float>(), value, tensor.numel(), nullptr);
        return;
    }
    Tensor host = detail::download_span(tensor);
    host.fill_(static_cast<double>(value));
    detail::upload_span(tensor, host);
}

// Copy data
inline void copy_(Tensor& dst, const Tensor& src) { at::cuda_copy_(dst, src); }

// Softmax
inline Tensor softmax(const Tensor& input_, int dim) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "softmax", /*half=*/true);
    auto sizes = input.sizes().vec();
    int64_t ndim = input.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK_MSG(dim >= 0 && dim < ndim, "Dimension out of range");

    int64_t outer_size = 1;
    for (int64_t i = 0; i < dim; ++i) outer_size *= sizes[i];

    int64_t dim_size = sizes[dim];

    int64_t inner_size = 1;
    for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= sizes[i];

    auto output = empty_cuda(sizes, input.dtype(), input.device().index());
    if (input.dtype() == c10::ScalarType::Half) {
        at::cuda::launch_softmax_fp16(
            reinterpret_cast<const __half*>(input.data_ptr<c10::Half>()),
            reinterpret_cast<__half*>(output.mutable_data_ptr<c10::Half>()),
            outer_size, dim_size, inner_size, nullptr);
    } else {
        at::cuda::launch_softmax(input.data_ptr<float>(), output.mutable_data_ptr<float>(),
                                 outer_size, dim_size, inner_size, nullptr);
    }
    return output;
}

// Conv2d forward
inline Tensor conv2d_forward(
    const Tensor& input_,
    const Tensor& weight_,
    const Tensor& bias_,  // can be empty
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "conv2d_forward");
    const Tensor weight = kernel_input(weight_, input_, "conv2d_forward");
    const Tensor bias = kernel_input(bias_, input_, "conv2d_forward");
    int64_t batch_size = input.size(0);
    int64_t in_channels = input.size(1);
    int64_t in_height = input.size(2);
    int64_t in_width = input.size(3);

    int64_t out_channels = weight.size(0);
    int64_t kernel_h = weight.size(2);
    int64_t kernel_w = weight.size(3);

    int64_t out_height = (in_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int64_t out_width = (in_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = empty_cuda({batch_size, out_channels, out_height, out_width}, input.dtype(), input.device().index());

    const float* bias_ptr = bias.defined() ? bias.data_ptr<float>() : nullptr;

    at::cuda::launch_conv2d_forward(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias_ptr,
        output.mutable_data_ptr<float>(),
        static_cast<int>(batch_size),
        static_cast<int>(in_channels),
        static_cast<int>(in_height),
        static_cast<int>(in_width),
        static_cast<int>(out_channels),
        static_cast<int>(out_height),
        static_cast<int>(out_width),
        static_cast<int>(kernel_h),
        static_cast<int>(kernel_w),
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        nullptr
    );

    return output;
}

// MaxPool2d forward
inline Tensor max_pool2d_forward(
    const Tensor& input_,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w
) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "max_pool2d_forward");
    int64_t batch_size = input.size(0);
    int64_t channels = input.size(1);
    int64_t in_height = input.size(2);
    int64_t in_width = input.size(3);

    int64_t out_height = (in_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int64_t out_width = (in_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = empty_cuda({batch_size, channels, out_height, out_width}, input.dtype(), input.device().index());

    at::cuda::launch_max_pool2d_forward(
        input.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        static_cast<int>(batch_size),
        static_cast<int>(channels),
        static_cast<int>(in_height),
        static_cast<int>(in_width),
        static_cast<int>(out_height),
        static_cast<int>(out_width),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        nullptr
    );

    return output;
}

// AvgPool2d forward
inline Tensor avg_pool2d_forward(
    const Tensor& input_,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    bool count_include_pad = true
) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "avg_pool2d_forward");
    int64_t batch_size = input.size(0);
    int64_t channels = input.size(1);
    int64_t in_height = input.size(2);
    int64_t in_width = input.size(3);

    int64_t out_height = (in_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int64_t out_width = (in_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = empty_cuda({batch_size, channels, out_height, out_width}, input.dtype(), input.device().index());

    at::cuda::launch_avg_pool2d_forward(
        input.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        static_cast<int>(batch_size),
        static_cast<int>(channels),
        static_cast<int>(in_height),
        static_cast<int>(in_width),
        static_cast<int>(out_height),
        static_cast<int>(out_width),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        count_include_pad,
        nullptr
    );

    return output;
}

// AdaptiveAvgPool2d forward
inline Tensor adaptive_avg_pool2d_forward(
    const Tensor& input_,
    int out_height, int out_width
) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "adaptive_avg_pool2d_forward");
    int64_t batch_size = input.size(0);
    int64_t channels = input.size(1);
    int64_t in_height = input.size(2);
    int64_t in_width = input.size(3);

    auto output = empty_cuda({batch_size, channels, out_height, out_width}, input.dtype(), input.device().index());

    at::cuda::launch_adaptive_avg_pool2d_forward(
        input.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        static_cast<int>(batch_size),
        static_cast<int>(channels),
        static_cast<int>(in_height),
        static_cast<int>(in_width),
        out_height, out_width,
        nullptr
    );

    return output;
}

// BatchNorm2d forward (inference mode)
inline Tensor batch_norm2d_forward(
    const Tensor& input_,
    const Tensor& gamma_,
    const Tensor& beta_,
    const Tensor& running_mean_,
    const Tensor& running_var_,
    float eps
) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "batch_norm2d_forward");
    const Tensor gamma = kernel_input(gamma_, input_, "batch_norm2d_forward");
    const Tensor beta = kernel_input(beta_, input_, "batch_norm2d_forward");
    const Tensor running_mean = kernel_input(running_mean_, input_, "batch_norm2d_forward");
    const Tensor running_var = kernel_input(running_var_, input_, "batch_norm2d_forward");
    int64_t batch_size = input.size(0);
    int64_t channels = input.size(1);
    int64_t height = input.size(2);
    int64_t width = input.size(3);

    auto output = empty_cuda({batch_size, channels, height, width}, input.dtype(), input.device().index());

    at::cuda::launch_batch_norm2d_forward(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        static_cast<int>(batch_size),
        static_cast<int>(channels),
        static_cast<int>(height),
        static_cast<int>(width),
        eps,
        nullptr
    );

    return output;
}

// LeakyReLU
inline Tensor leaky_relu(const Tensor& input_, float alpha) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "leaky_relu");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_leaky_relu(input.data_ptr<float>(), output.mutable_data_ptr<float>(), alpha, input.numel(), nullptr);
    return output;
}

// Clamp (for ReLU6 etc)
inline Tensor clamp(const Tensor& input_, float min_val, float max_val) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "clamp");
    auto output = empty_cuda(input.sizes().vec(), input.dtype(), input.device().index());
    at::cuda::launch_clamp(input.data_ptr<float>(), output.mutable_data_ptr<float>(), min_val, max_val, input.numel(), nullptr);
    return output;
}

// Cross Entropy Loss
// Input: logits (batch_size, num_classes)
// Target: (batch_size,) class indices as float
// reduction: 0=None, 1=Mean, 2=Sum
inline Tensor cross_entropy_loss(const Tensor& logits_, const Tensor& targets_, int reduction = 1) {
    const c10::cuda::CUDAGuard guard(logits_.device().index());
    const Tensor logits = kernel_input(logits_, logits_, "cross_entropy_loss");
    const Tensor targets = kernel_input(targets_, logits_, "cross_entropy_loss");
    PT_CHECK_MSG(logits.dim() == 2, "cross_entropy_loss: logits must be 2D (batch_size, num_classes)");
    PT_CHECK_MSG(targets.dim() == 1, "cross_entropy_loss: targets must be 1D (batch_size,)");

    int batch_size = logits.size(0);
    int num_classes = logits.size(1);

    // Output shape depends on reduction
    std::vector<int64_t> output_shape;
    if (reduction == 0) {
        output_shape = {batch_size};  // None: per-sample loss
    } else {
        output_shape = {};  // Mean or Sum: scalar
    }

    auto output = empty_cuda(output_shape, logits.dtype(), logits.device().index());

    at::cuda::launch_cross_entropy_loss(
        logits.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        num_classes,
        reduction,
        nullptr
    );


    return output;
}

// NLL Loss
inline Tensor nll_loss(const Tensor& log_probs_, const Tensor& targets_, int reduction = 1) {
    const c10::cuda::CUDAGuard guard(log_probs_.device().index());
    const Tensor log_probs = kernel_input(log_probs_, log_probs_, "nll_loss");
    const Tensor targets = kernel_input(targets_, log_probs_, "nll_loss");
    PT_CHECK_MSG(log_probs.dim() == 2, "nll_loss: log_probs must be 2D (batch_size, num_classes)");
    PT_CHECK_MSG(targets.dim() == 1, "nll_loss: targets must be 1D (batch_size,)");

    int batch_size = log_probs.size(0);
    int num_classes = log_probs.size(1);

    std::vector<int64_t> output_shape;
    if (reduction == 0) {
        output_shape = {batch_size};
    } else {
        output_shape = {};
    }

    auto output = empty_cuda(output_shape, log_probs.dtype(), log_probs.device().index());

    at::cuda::launch_nll_loss(
        log_probs.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        num_classes,
        reduction,
        nullptr
    );


    return output;
}

// Unary: sin, cos, square
inline Tensor sin(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "sin");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_sin(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor cos(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "cos");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_cos(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

inline Tensor square(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "square");
    Tensor ic = input;
    auto output = empty_cuda(ic.sizes().vec(), ic.dtype(), ic.device().index());
    at::cuda::launch_square(ic.data_ptr<float>(), output.mutable_data_ptr<float>(), ic.numel(), nullptr);
    return output;
}

// Binary: pow, pow_scalar, maximum, minimum
inline Tensor pow(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "pow");
    const Tensor b = kernel_input(b_, a_, "pow");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_pow(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

inline Tensor pow_scalar(const Tensor& a_, float exp) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "pow_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_pow_scalar(ac.data_ptr<float>(), exp, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

inline Tensor maximum(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "maximum");
    const Tensor b = kernel_input(b_, a_, "maximum");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_maximum(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

inline Tensor minimum(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "minimum");
    const Tensor b = kernel_input(b_, a_, "minimum");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_minimum(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

// Reduction: dot, argmax, argmin
inline Tensor dot(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "dot");
    const Tensor b = kernel_input(b_, a_, "dot");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda({}, ac.dtype(), ac.device().index());
    at::cuda::launch_dot(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return output;
}

inline Tensor argmax(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "argmax");
    Tensor ic = input;
    auto output = empty_cuda({}, c10::ScalarType::Long, ic.device().index());
    at::cuda::launch_argmax(ic.data_ptr<float>(), output.mutable_data_ptr<int64_t>(), ic.numel(), nullptr);
    return output;
}

inline Tensor argmin(const Tensor& input_) {
    const c10::cuda::CUDAGuard guard(input_.device().index());
    const Tensor input = kernel_input(input_, input_, "argmin");
    Tensor ic = input;
    auto output = empty_cuda({}, c10::ScalarType::Long, ic.device().index());
    at::cuda::launch_argmin(ic.data_ptr<float>(), output.mutable_data_ptr<int64_t>(), ic.numel(), nullptr);
    return output;
}

// Comparison operations (tensor vs tensor, float-returning)
inline Tensor eq(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "eq");
    const Tensor b = kernel_input(b_, a_, "eq");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_eq(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor ne(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "ne");
    const Tensor b = kernel_input(b_, a_, "ne");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_ne(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor lt(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "lt");
    const Tensor b = kernel_input(b_, a_, "lt");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_lt(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor le(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "le");
    const Tensor b = kernel_input(b_, a_, "le");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_le(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor gt(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "gt");
    const Tensor b = kernel_input(b_, a_, "gt");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_gt(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor ge(const Tensor& a_, const Tensor& b_) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "ge");
    const Tensor b = kernel_input(b_, a_, "ge");
    Tensor ac = a;
    Tensor bc = b;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_ge(ac.data_ptr<float>(), bc.data_ptr<float>(), output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

// Scalar comparison operations
inline Tensor eq_scalar(const Tensor& a_, float val) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "eq_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_eq_scalar(ac.data_ptr<float>(), val, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor ne_scalar(const Tensor& a_, float val) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "ne_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_ne_scalar(ac.data_ptr<float>(), val, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor lt_scalar(const Tensor& a_, float val) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "lt_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_lt_scalar(ac.data_ptr<float>(), val, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor le_scalar(const Tensor& a_, float val) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "le_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_le_scalar(ac.data_ptr<float>(), val, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor gt_scalar(const Tensor& a_, float val) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "gt_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_gt_scalar(ac.data_ptr<float>(), val, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

inline Tensor ge_scalar(const Tensor& a_, float val) {
    const c10::cuda::CUDAGuard guard(a_.device().index());
    const Tensor a = kernel_input(a_, a_, "ge_scalar");
    Tensor ac = a;
    auto output = empty_cuda(ac.sizes().vec(), ac.dtype(), ac.device().index());
    at::cuda::launch_ge_scalar(ac.data_ptr<float>(), val, output.mutable_data_ptr<float>(), ac.numel(), nullptr);
    return to_bool(output);
}

// Fused operations
inline Tensor addcmul(const Tensor& self_, const Tensor& t1_, const Tensor& t2_, float value) {
    const c10::cuda::CUDAGuard guard(self_.device().index());
    const Tensor self = kernel_input(self_, self_, "addcmul");
    const Tensor t1 = kernel_input(t1_, self_, "addcmul");
    const Tensor t2 = kernel_input(t2_, self_, "addcmul");
    Tensor sc = self;
    Tensor t1c = t1;
    Tensor t2c = t2;
    auto output = empty_cuda(sc.sizes().vec(), sc.dtype(), sc.device().index());
    at::cuda::launch_addcmul(sc.data_ptr<float>(), t1c.data_ptr<float>(), t2c.data_ptr<float>(), value, output.mutable_data_ptr<float>(), sc.numel(), nullptr);
    return output;
}

inline Tensor addcdiv(const Tensor& self_, const Tensor& t1_, const Tensor& t2_, float value) {
    const c10::cuda::CUDAGuard guard(self_.device().index());
    const Tensor self = kernel_input(self_, self_, "addcdiv");
    const Tensor t1 = kernel_input(t1_, self_, "addcdiv");
    const Tensor t2 = kernel_input(t2_, self_, "addcdiv");
    Tensor sc = self;
    Tensor t1c = t1;
    Tensor t2c = t2;
    auto output = empty_cuda(sc.sizes().vec(), sc.dtype(), sc.device().index());
    at::cuda::launch_addcdiv(sc.data_ptr<float>(), t1c.data_ptr<float>(), t2c.data_ptr<float>(), value, output.mutable_data_ptr<float>(), sc.numel(), nullptr);
    return output;
}

// self + alpha * other when a GPU kernel fits (same shape, or [N, M] + [M]); false otherwise.
inline bool try_add(const Tensor& self, const Tensor& other, double alpha, Tensor& out) {
    const bool same = usable</*Half=*/true>(self, other);
    const bool bias = !same && usable_any_shape</*Half=*/true>(self, other) &&
                      self.dim() == 2 && other.dim() == 1 && other.size(0) == self.size(1);
    if (!same && !bias) return false;
    if (alpha != 1.0 && self.dtype() != c10::ScalarType::Float) return false;
    if (same && alpha == -1.0) { out = sub(self, other); return true; }
    const Tensor scaled = alpha == 1.0 ? other : mul_scalar(other, static_cast<float>(alpha));
    out = same ? add(self, scaled) : add_broadcast(self, scaled);
    return true;
}

#else

// Stub implementations when CUDA is disabled
inline Tensor neg(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor abs(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sqrt(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor rsqrt(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor exp(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor log(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor tanh(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sigmoid(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor relu(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor silu(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor gelu(const Tensor&, bool = false) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor add(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor add_broadcast(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sub(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor mul(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor div(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor mul_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor add_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sum(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sum_dim(const Tensor&, int64_t, bool = false) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor mean(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor max(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor min(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor mm(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor bmm(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor mv(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline void fill_(Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); }
inline void copy_(Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); }
inline Tensor softmax(const Tensor&, int) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor conv2d_forward(const Tensor&, const Tensor&, const Tensor&, int, int, int, int, int, int, int) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor max_pool2d_forward(const Tensor&, int, int, int, int, int, int) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor avg_pool2d_forward(const Tensor&, int, int, int, int, int, int, bool = true) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor adaptive_avg_pool2d_forward(const Tensor&, int, int) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor batch_norm2d_forward(const Tensor&, const Tensor&, const Tensor&, const Tensor&, const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor leaky_relu(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor clamp(const Tensor&, float, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor cross_entropy_loss(const Tensor&, const Tensor&, int = 1) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor nll_loss(const Tensor&, const Tensor&, int = 1) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sin(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor cos(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor square(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor pow(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor pow_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor maximum(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor minimum(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor dot(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor argmax(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor argmin(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
// Additional unary stubs
inline Tensor log2(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor log10(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor tan(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor ceil(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor floor(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor round(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor sign(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor reciprocal(const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
// Comparison stubs (tensor vs tensor)
inline Tensor eq(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor ne(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor lt(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor le(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor gt(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor ge(const Tensor&, const Tensor&) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
// Scalar comparison stubs
inline Tensor eq_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor ne_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor lt_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor le_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor gt_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor ge_scalar(const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
// Fused ops stubs
inline Tensor addcmul(const Tensor&, const Tensor&, const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }
inline Tensor addcdiv(const Tensor&, const Tensor&, const Tensor&, float) { PT_CHECK_MSG(false, "CUDA not enabled"); return Tensor(); }

#endif

} // namespace cuda_ops

} // namespace at

#ifdef PT_CUDA_INDEXING
#include "aten/src/ATen/cuda/CUDAIndexing.h"
#endif
