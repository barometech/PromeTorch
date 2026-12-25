#pragma once

// ============================================================================
// ATen - A Tensor Library for PromeTorch
// ============================================================================

// Core
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

// Native CPU Operations
#include "aten/src/ATen/native/cpu/MathOps.h"

// CUDA Operations (when enabled)
#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDADispatch.h"
#endif

// NMCard Operations (when enabled)
#ifdef PT_USE_NMCARD
#include "aten/src/ATen/nmcard/NMCardDispatch.h"
#endif

// LinQ Operations (when enabled)
#ifdef PT_USE_LINQ
#include "aten/src/ATen/linq/LinQDispatch.h"
#endif
#include "aten/src/ATen/native/cpu/ReduceOps.h"
#include "aten/src/ATen/native/cpu/LinearAlgebra.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"
#include "aten/src/ATen/native/cpu/IndexOps.h"
#include "aten/src/ATen/native/cpu/FFTOps.h"
#include "aten/src/ATen/native/cpu/Einsum.h"
#include "aten/src/ATen/native/cpu/OpsExpansion.h"

// Autograd support for Tensor binary ops (add/sub/mul/div)
#include "torch/csrc/autograd/grad_mode.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/node_pool.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/autograd.h"  // for Node::add_input_metadata definition
#include "torch/csrc/autograd/functions/grad_ops.h"

// ---------------------------------------------------------------------------
// Lightweight backward nodes for Tensor::add/sub/mul/div
// Defined here (not in MathBackward.h) to avoid circular includes.
// These use native:: functions for the backward compute, avoiding dependency
// on Tensor inline methods that are defined later in this file.
// ---------------------------------------------------------------------------
namespace torch {
namespace autograd {

struct TensorAddBackward : public Node {
    at::Scalar alpha_;
    std::vector<int64_t> self_sizes_;
    std::vector<int64_t> other_sizes_;

    TensorAddBackward(at::Scalar alpha, c10::IntArrayRef self_sizes, c10::IntArrayRef other_sizes)
        : alpha_(alpha), self_sizes_(self_sizes.vec()), other_sizes_(other_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            return {dbl::reduce_to(grad, self_sizes_),
                    dbl::reduce_to(dbl::mul(grad, alpha_), other_sizes_)};
        }
        at::Tensor grad_self = grad;
        at::Tensor grad_other = at::native::mul(grad, alpha_);
        grad_self = reduce_grad(grad_self, self_sizes_);
        grad_other = reduce_grad(grad_other, other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorAddBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

struct TensorSubBackward : public Node {
    at::Scalar alpha_;
    std::vector<int64_t> self_sizes_;
    std::vector<int64_t> other_sizes_;

    TensorSubBackward(at::Scalar alpha, c10::IntArrayRef self_sizes, c10::IntArrayRef other_sizes)
        : alpha_(alpha), self_sizes_(self_sizes.vec()), other_sizes_(other_sizes.vec()) {}

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            return {dbl::reduce_to(grad, self_sizes_),
                    dbl::reduce_to(dbl::mul(grad, at::Scalar(-alpha_.toDouble())), other_sizes_)};
        }
        at::Tensor grad_self = grad;
        at::Tensor neg_alpha = at::native::mul(grad, at::Scalar(-alpha_.toDouble()));
        at::Tensor grad_other = neg_alpha;
        grad_self = reduce_grad(grad_self, self_sizes_);
        grad_other = reduce_grad(grad_other, other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorSubBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

struct TensorMulBackward : public Node {
    at::Tensor saved_self_;
    at::Tensor saved_other_;
    std::vector<int64_t> self_sizes_, other_sizes_;

    TensorMulBackward(const at::Tensor& self, const at::Tensor& other)
        : saved_self_(self), saved_other_(other),
          self_sizes_(self.sizes().vec()), other_sizes_(other.sizes().vec()) {}

    void release_saved_tensors() override {
        saved_self_ = at::Tensor();
        saved_other_ = at::Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            return {dbl::reduce_to(dbl::mul(grad, saved_other_), self_sizes_),
                    dbl::reduce_to(dbl::mul(grad, saved_self_), other_sizes_)};
        }
        at::Tensor grad_self = reduce_grad(at::native::mul(grad, saved_other_), self_sizes_);
        at::Tensor grad_other = reduce_grad(at::native::mul(grad, saved_self_), other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorMulBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

struct TensorDivBackward : public Node {
    at::Tensor saved_self_;
    at::Tensor saved_other_;
    std::vector<int64_t> self_sizes_, other_sizes_;

    TensorDivBackward(const at::Tensor& self, const at::Tensor& other)
        : saved_self_(self), saved_other_(other),
          self_sizes_(self.sizes().vec()), other_sizes_(other.sizes().vec()) {}

    void release_saved_tensors() override {
        saved_self_ = at::Tensor();
        saved_other_ = at::Tensor();
    }

    variable_list apply(variable_list&& grads) override {
        auto& grad = grads[0];
        if (!grad.defined()) return {at::Tensor(), at::Tensor()};
        if (dbl::on()) {
            at::Tensor gs = dbl::div(grad, saved_other_);
            at::Tensor go = dbl::neg(dbl::div(dbl::mul(grad, saved_self_), dbl::square(saved_other_)));
            return {dbl::reduce_to(gs, self_sizes_), dbl::reduce_to(go, other_sizes_)};
        }
        at::Tensor grad_self = reduce_grad(at::native::div(grad, saved_other_), self_sizes_);
        at::Tensor other_sq = at::native::mul(saved_other_, saved_other_);
        at::Tensor grad_other = reduce_grad(at::native::mul(
            at::native::div(at::native::mul(grad, saved_self_), other_sq),
            at::Scalar(-1.0)), other_sizes_);
        return {grad_self, grad_other};
    }

    std::string name() const override { return "TensorDivBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }

private:
    at::Tensor reduce_grad(const at::Tensor& grad, const std::vector<int64_t>& shape) {
        if (grad.sizes().vec() == shape) return grad;
        at::Tensor result = grad;
        int64_t orig_dim = static_cast<int64_t>(shape.size());
        while (result.dim() > orig_dim) result = at::native::sum(result, 0, false);
        for (int64_t i = 0; i < orig_dim; ++i) {
            if (shape[i] == 1 && result.size(i) != 1)
                result = at::native::sum(result, i, true);
        }
        return result;
    }
};

} // namespace autograd
} // namespace torch

namespace at {

// ============================================================================
// Tensor Method Implementations
// ============================================================================

// These implementations use the native functions defined above

inline Scalar Tensor::item() const {
    PT_CHECK_MSG(numel() == 1, "item() requires tensor with single element");

#ifdef PT_USE_CUDA
    if (is_cuda()) return to_cpu(*this).item();
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        // Emulator: data is host RAM, can read directly
        Scalar result;
        PT_DISPATCH_ALL_TYPES_AND_BOOL(dtype(), "item", [&] {
            result = Scalar(static_cast<double>(data_ptr<scalar_t>()[0]));
        });
        return result;
    }
#endif

    Scalar result;
    PT_DISPATCH_ALL_TYPES_AND_BOOL(dtype(), "item", [&] {
        // A02: integral values go through the int64 Scalar — routing them through double
        // lost precision above 2^53 (item() of 2^53+1 returned 2^53).
        if constexpr (std::is_integral<scalar_t>::value) {
            result = Scalar(static_cast<int64_t>(data_ptr<scalar_t>()[0]));
        } else {
            result = Scalar(static_cast<double>(data_ptr<scalar_t>()[0]));
        }
    });
    return result;
}

// Autograd-related accessors
inline Tensor Tensor::grad() const {
    auto* meta = autograd_meta();
    if (!meta || !meta->grad_) {
        return Tensor();  // undefined tensor
    }
    return Tensor(meta->grad_);
}

inline void Tensor::set_grad(const Tensor& grad) {
    auto* meta = autograd_meta();
    if (!meta) {
        // Create autograd metadata if it doesn't exist
        impl_->set_autograd_meta(std::make_unique<c10::AutogradMeta>());
        meta = autograd_meta();
    }
    if (grad.defined()) {
        meta->grad_ = grad.getIntrusivePtr();
    } else {
        meta->grad_ = nullptr;
    }
}

// Clone and copy operations
inline Tensor Tensor::clone() const {
    return native::clone(*this);
}

inline Tensor Tensor::detach() const {
    return native::detach(*this);
}

inline Tensor Tensor::contiguous() const {
    return native::contiguous(*this);
}

inline Tensor Tensor::contiguous(c10::MemoryFormat memory_format) const {
    return native::contiguous(*this, memory_format);
}

inline Tensor Tensor::to(c10::MemoryFormat memory_format) const {
    return native::contiguous(*this, memory_format);
}

inline Tensor& Tensor::copy_(const Tensor& src) {
    PT_CHECK(defined() && src.defined());
    // Like PyTorch, the source is broadcast and converted to the destination.
    if (sizes() != src.sizes()) return copy_(src.expand(sizes()));
#ifdef PT_USE_CUDA
    if (is_cuda() || src.is_cuda()) {
        at::cuda_copy_(*this, src);
        return *this;
    }
#endif
    if (dtype() != src.dtype()) return copy_(src.to(dtype()));

    if (src.is_contiguous() && is_contiguous()) {
        // A02: std::memcpy on overlapping ranges is undefined behaviour (ASan:
        // memcpy-param-overlap). A copy onto the identical view (x.copy_(x), e.g. cat's
        // `dst.copy_(dst.contiguous())`) is a no-op; a partial overlap is refused like PyTorch.
        if (nbytes() != 0 &&
            storage().unsafeGetStorageImpl() == src.storage().unsafeGetStorageImpl()) {
            const char* d = static_cast<const char*>(data_ptr());
            const char* s = static_cast<const char*>(src.data_ptr());
            const size_t nb = nbytes();
            if (d == s) return *this;
            PT_CHECK_MSG(!(d < s + nb && s < d + nb),
                "unsupported operation: some elements of the input tensor and the written-to "
                "tensor refer to a single memory location. Please clone() the tensor before "
                "performing the operation.");
        }
        if (nbytes() != 0) std::memcpy(data_ptr(), src.data_ptr(), nbytes());   // A02: empty -> null data
    } else {
        // Stride-aware copy. It only moves bytes, so any dtype of a given width will do.
        const size_t item = c10::elementSize(dtype());
        auto run = [&](auto unit) {
            using T = decltype(unit);
            const Tensor from = storage().unsafeGetStorageImpl() == src.storage().unsafeGetStorageImpl()
                ? src.clone() : src;   // overlapping views
            T* d = static_cast<T*>(data_ptr());
            const T* s = static_cast<const T*>(from.data_ptr());
            const auto sz = sizes(), ds = strides(), ss = from.strides();
            const int64_t nd = dim();
            const int64_t inner = nd ? sz[nd - 1] : 1;
            const int64_t di = nd ? ds[nd - 1] : 0, si = nd ? ss[nd - 1] : 0;
            std::vector<int64_t> idx(static_cast<size_t>(nd), 0);
            for (int64_t left = numel(); left > 0; left -= inner) {
                for (int64_t k = 0; k < inner; ++k) d[k * di] = s[k * si];
                for (int64_t k = nd - 2; k >= 0; --k) {
                    d += ds[k]; s += ss[k];
                    if (++idx[k] < sz[k]) break;
                    d -= ds[k] * sz[k]; s -= ss[k] * sz[k];
                    idx[k] = 0;
                }
            }
        };
        struct Wide { uint64_t v[2]; };
        switch (item) {
            case 1:  run(uint8_t()); break;
            case 2:  run(uint16_t()); break;
            case 4:  run(uint32_t()); break;
            case 8:  run(uint64_t()); break;
            case 16: run(Wide()); break;
            default: PT_ERROR("copy_: unsupported dtype ", c10::toString(dtype()));
        }
    }
    return *this;
}

// Device transfer operations
inline Tensor Tensor::to(c10::Device device) const {
#ifdef PT_USE_NMCARD
    if (device.is_nmcard()) {
        if (is_nmcard()) return *this;
        return at::to_nmcard(*this, device.index() >= 0 ? device.index() : 0);
    }
    if (device.is_cpu() && is_nmcard()) {
        return at::nmcard_to_cpu(*this);
    }
#endif
#ifdef PT_USE_LINQ
    if (device.is_linq()) {
        if (this->device().is_linq()) return *this;
        return at::to_linq(*this, device.index() >= 0 ? device.index() : 0);
    }
    if (device.is_cpu() && this->device().is_linq()) {
        return at::linq_to_cpu(*this);
    }
#endif
#ifdef PT_USE_CUDA
    if (device.is_cpu()) {
        return at::to_cpu(*this);
    } else if (device.is_cuda()) {
        return at::to_cuda(*this, device.index() >= 0 ? device.index() : 0);
    }
#else
    if (device.is_cpu()) {
        if (is_cpu()) return *this;
#ifdef PT_USE_NMCARD
        if (is_nmcard()) return at::nmcard_to_cpu(*this);
#endif
#ifdef PT_USE_LINQ
        if (this->device().is_linq()) return at::linq_to_cpu(*this);
#endif
        return *this;
    }
#endif
    PT_CHECK_MSG(false, "Unsupported device type");
    return Tensor();
}

// Shape operations
inline Tensor Tensor::view(c10::IntArrayRef sizes) const {
    return native::view(*this, sizes);
}

inline Tensor Tensor::reshape(c10::IntArrayRef sizes) const {
    return native::reshape(*this, sizes);
}

inline Tensor Tensor::flatten(int64_t start_dim, int64_t end_dim) const {
    return native::flatten(*this, start_dim, end_dim);
}

inline Tensor Tensor::squeeze() const {
    return native::squeeze(*this);
}

inline Tensor Tensor::squeeze(int64_t dim) const {
    return native::squeeze(*this, dim);
}

inline Tensor Tensor::unsqueeze(int64_t dim) const {
    return native::unsqueeze(*this, dim);
}

inline Tensor Tensor::transpose(int64_t dim0, int64_t dim1) const {
    return native::transpose(*this, dim0, dim1);
}

inline Tensor Tensor::permute(c10::IntArrayRef dims) const {
    return native::permute(*this, dims);
}

inline Tensor Tensor::t() const {
    return native::t(*this);
}

inline Tensor Tensor::expand(c10::IntArrayRef sizes) const {
    return native::expand(*this, sizes);
}

inline Tensor Tensor::repeat(c10::IntArrayRef repeats) const {
    return native::repeat(*this, repeats);
}

inline std::vector<Tensor> Tensor::split(int64_t split_size, int64_t dim) const {
    return native::split(*this, split_size, dim);
}

inline std::vector<Tensor> Tensor::chunk(int64_t chunks, int64_t dim) const {
    return native::chunk(*this, chunks, dim);
}

// Indexing
inline Tensor Tensor::operator[](int64_t index) const {
    return native::index(*this, index);
}

inline Tensor Tensor::select(int64_t dim, int64_t index) const {
    return native::select(*this, dim, index);
}

inline Tensor Tensor::narrow(int64_t dim, int64_t start, int64_t length) const {
    return native::narrow(*this, dim, start, length);
}

inline Tensor Tensor::slice(int64_t dim, int64_t start, int64_t end, int64_t step) const {
    return native::slice(*this, dim, start, end, step);
}

// Unary operations with device dispatch
inline Tensor Tensor::neg() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::neg(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::neg(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::neg(*this); }
#endif
    return native::neg(*this);
}
inline Tensor Tensor::abs() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::abs(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::abs(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::abs(*this); }
#endif
    return native::abs(*this);
}
inline Tensor Tensor::sqrt() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::sqrt(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::sqrt(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::sqrt(*this); }
#endif
    return native::sqrt(*this);
}
inline Tensor Tensor::rsqrt() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::rsqrt(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::rsqrt(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::rsqrt(*this); }
#endif
    return native::rsqrt(*this);
}
inline Tensor Tensor::square() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::square(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::square(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::square(*this); }
#endif
    return native::square(*this);
}
inline Tensor Tensor::exp() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::exp(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::exp(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::exp(*this); }
#endif
    return native::exp(*this);
}
inline Tensor Tensor::log() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::log(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::log(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::log(*this); }
#endif
    return native::log(*this);
}
inline Tensor Tensor::log2() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::log2(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::log2(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::log2(*this); }
#endif
    return native::log2(*this);
}
inline Tensor Tensor::log10() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::log10(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::log10(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::log10(*this); }
#endif
    return native::log10(*this);
}
inline Tensor Tensor::sin() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::sin(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::sin(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::sin(*this); }
#endif
    return native::sin(*this);
}
inline Tensor Tensor::cos() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::cos(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::cos(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::cos(*this); }
#endif
    return native::cos(*this);
}
inline Tensor Tensor::tan() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::tan(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::tan(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::tan(*this); }
#endif
    return native::tan(*this);
}
inline Tensor Tensor::tanh() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::tanh(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::tanh(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this)) { return cuda_ops::tanh(*this); }
#endif
    return native::tanh(*this);
}
inline Tensor Tensor::sigmoid() const {
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::sigmoid(*this); }
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::sigmoid(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this)) { return cuda_ops::sigmoid(*this); }
#endif
    return native::sigmoid(*this);
}
inline Tensor Tensor::relu() const {
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::relu(*this); }
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::relu(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this)) { return cuda_ops::relu(*this); }
#endif
    return native::relu(*this);
}
inline Tensor Tensor::ceil() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::ceil(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::ceil(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::ceil(*this); }
#endif
    return native::ceil(*this);
}
inline Tensor Tensor::floor() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::floor(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::floor(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::floor(*this); }
#endif
    return native::floor(*this);
}
inline Tensor Tensor::round() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::round(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::round(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::round(*this); }
#endif
    return native::round(*this);
}
inline Tensor Tensor::sign() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::sign(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::sign(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::sign(*this); }
#endif
    return native::sign(*this);
}
inline Tensor Tensor::reciprocal() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::reciprocal(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::reciprocal(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::reciprocal(*this); }
#endif
    return native::reciprocal(*this);
}
inline Tensor Tensor::clamp(Scalar min_val, Scalar max_val) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::clamp(*this, min_val.to<float>(), max_val.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::clamp(*this, min_val.to<float>(), max_val.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::clamp(*this, min_val.to<float>(), max_val.to<float>()); }
#endif
    return native::clamp(*this, min_val, max_val);
}
inline Tensor Tensor::clamp(std::optional<Scalar> min, std::optional<Scalar> max) const { return native::clamp(*this, min, max); }
inline Tensor& Tensor::clamp_(Scalar min_val, Scalar max_val) { return native::clamp_(*this, min_val, max_val); }
inline Tensor Tensor::clamp_min(Scalar min_val) const { return native::clamp_min(*this, min_val); }
inline Tensor Tensor::clamp_max(Scalar max_val) const { return native::clamp_max(*this, max_val); }
inline Tensor Tensor::triu(int64_t diagonal) const { return native::triu(*this, diagonal); }
inline Tensor Tensor::tril(int64_t diagonal) const { return native::tril(*this, diagonal); }
inline Tensor Tensor::diag(int64_t diagonal) const { return native::diag(*this, diagonal); }

// In-place unary
inline Tensor& Tensor::neg_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, neg());
        return *this;
    }
#endif
    return native::neg_(*this);
}
inline Tensor& Tensor::abs_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, abs());
        return *this;
    }
#endif
    return native::abs_(*this);
}
inline Tensor& Tensor::sqrt_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, sqrt());
        return *this;
    }
#endif
    return native::sqrt_(*this);
}
inline Tensor& Tensor::exp_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, exp());
        return *this;
    }
#endif
    return native::exp_(*this);
}
inline Tensor& Tensor::log_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, log());
        return *this;
    }
#endif
    return native::log_(*this);
}
inline Tensor& Tensor::sin_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, sin());
        return *this;
    }
#endif
    return native::sin_(*this);
}
inline Tensor& Tensor::cos_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, cos());
        return *this;
    }
#endif
    return native::cos_(*this);
}
inline Tensor& Tensor::tanh_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, tanh());
        return *this;
    }
#endif
    return native::tanh_(*this);
}
inline Tensor& Tensor::sigmoid_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, sigmoid());
        return *this;
    }
#endif
    return native::sigmoid_(*this);
}
inline Tensor& Tensor::relu_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, relu());
        return *this;
    }
#endif
    return native::relu_(*this);
}
inline Tensor& Tensor::ceil_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, ceil());
        return *this;
    }
#endif
    return native::ceil_(*this);
}
inline Tensor& Tensor::floor_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, floor());
        return *this;
    }
#endif
    return native::floor_(*this);
}
inline Tensor& Tensor::round_() {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, round());
        return *this;
    }
#endif
    return native::round_(*this);
}
inline Tensor& Tensor::zero_() {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        nmc_ops::fill_(*this, 0.0f);
        return *this;
    }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) {
        linq_dispatch::zero_(*this);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (is_cuda()) {
        cuda_ops::fill_(*this, 0.0f);
        return *this;
    }
#endif
    return native::zero_(*this);
}
inline Tensor& Tensor::fill_(Scalar value) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        nmc_ops::fill_(*this, static_cast<float>(value.toDouble()));
        return *this;
    }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) {
        linq_dispatch::fill_(*this, static_cast<float>(value.toDouble()));
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (is_cuda()) {
        cuda_ops::fill_(*this, static_cast<float>(value.toDouble()));
        return *this;
    }
#endif
    return native::fill_(*this, value);
}

// Binary operations with device dispatch + autograd
inline Tensor Tensor::add(const Tensor& other, Scalar alpha) const {
    Tensor result;
#ifdef PT_USE_LINQ
    if (device().is_linq()) { result = linq_dispatch::add(*this, alpha.toDouble() == 1.0 ? other : linq_dispatch::mul_scalar(other, alpha.to<float>())); }
    else
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        const Tensor scaled = alpha.toDouble() == 1.0 ? other : nmc_ops::mul_scalar(other, alpha.to<float>());
        if (numel() != other.numel() && dim() == 2 && other.dim() == 1 && other.size(0) == size(1)) {
            result = nmc_ops::add_broadcast(*this, scaled);
        } else {
            result = nmc_ops::add(*this, scaled);
        }
    } else
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::try_add(*this, other, alpha.toDouble(), result)) {
    } else
#endif
    { result = native::add(*this, other, alpha); }

    // Wire autograd backward
    if (torch::autograd::GradMode::is_enabled() &&
        torch::autograd::compute_requires_grad(*this, other)) {
        auto grad_fn = torch::autograd::NodePool<torch::autograd::TensorAddBackward>::make_shared(
            alpha, sizes(), other.sizes());
        grad_fn->add_input_metadata(*this);
        grad_fn->add_input_metadata(other);
        torch::autograd::set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}
inline Tensor Tensor::sub(const Tensor& other, Scalar alpha) const {
    Tensor result;
#ifdef PT_USE_LINQ
    if (device().is_linq()) { result = linq_dispatch::sub(*this, alpha.toDouble() == 1.0 ? other : linq_dispatch::mul_scalar(other, alpha.to<float>())); }
    else
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { result = nmc_ops::sub(*this, alpha.toDouble() == 1.0 ? other : nmc_ops::mul_scalar(other, alpha.to<float>())); }
    else
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::try_add(*this, other, -alpha.toDouble(), result)) {}
    else
#endif
    { result = native::sub(*this, other, alpha); }

    // Wire autograd backward
    if (torch::autograd::GradMode::is_enabled() &&
        torch::autograd::compute_requires_grad(*this, other)) {
        auto grad_fn = torch::autograd::NodePool<torch::autograd::TensorSubBackward>::make_shared(
            alpha, sizes(), other.sizes());
        grad_fn->add_input_metadata(*this);
        grad_fn->add_input_metadata(other);
        torch::autograd::set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}
inline Tensor Tensor::mul(const Tensor& other) const {
    Tensor result;
#ifdef PT_USE_LINQ
    if (device().is_linq()) { result = linq_dispatch::mul(*this, other); }
    else
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { result = nmc_ops::mul(*this, other); }
    else
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this, other)) { result = cuda_ops::mul(*this, other); }
    else
#endif
    { result = native::mul(*this, other); }

    // Wire autograd backward
    if (torch::autograd::GradMode::is_enabled() &&
        torch::autograd::compute_requires_grad(*this, other)) {
        auto grad_fn = torch::autograd::NodePool<torch::autograd::TensorMulBackward>::make_shared(*this, other);
        grad_fn->add_input_metadata(*this);
        grad_fn->add_input_metadata(other);
        torch::autograd::set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}
inline Tensor Tensor::mul_broadcast(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::mul_broadcast(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::mul_broadcast(*this, other); }
#endif
    return native::mul(*this, other);
}
inline Tensor Tensor::div(const Tensor& other) const {
    Tensor result;
#ifdef PT_USE_LINQ
    if (device().is_linq()) { result = linq_dispatch::div(*this, other); }
    else
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { result = nmc_ops::div(*this, other); }
    else
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this, other)) { result = cuda_ops::div(*this, other); }
    else
#endif
    { result = native::div(*this, other); }

    // Wire autograd backward
    if (torch::autograd::GradMode::is_enabled() &&
        torch::autograd::compute_requires_grad(*this, other)) {
        auto grad_fn = torch::autograd::NodePool<torch::autograd::TensorDivBackward>::make_shared(*this, other);
        grad_fn->add_input_metadata(*this);
        grad_fn->add_input_metadata(other);
        torch::autograd::set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}
inline Tensor Tensor::pow(const Tensor& exponent) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::pow(*this, exponent); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, exponent)) { return cuda_ops::pow(*this, exponent); }
#endif
    return native::pow(*this, exponent);
}
inline Tensor Tensor::pow(Scalar exponent) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::pow_scalar(*this, exponent.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::pow_scalar(*this, exponent.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::pow_scalar(*this, exponent.to<float>()); }
#endif
    return native::pow(*this, exponent);
}
inline Tensor Tensor::fmod(const Tensor& other) const {
    return native::fmod(*this, other);
}
inline Tensor Tensor::remainder(const Tensor& other) const {
    return native::remainder(*this, other);
}

inline Tensor Tensor::add(Scalar other, Scalar alpha) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        float val = other.to<float>() * alpha.to<float>();
        return nmc_ops::add_scalar(*this, val);
    }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) {
        float val = other.to<float>() * alpha.to<float>();
        return linq_dispatch::add_scalar(*this, val);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        float val = other.to<float>() * alpha.to<float>();
        return cuda_ops::add_scalar(*this, val);
    }
#endif
    return native::add(*this, other, alpha);
}
inline Tensor Tensor::sub(Scalar other, Scalar alpha) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        float val = -(other.to<float>() * alpha.to<float>());
        return nmc_ops::add_scalar(*this, val);
    }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) {
        float val = -(other.to<float>() * alpha.to<float>());
        return linq_dispatch::add_scalar(*this, val);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        float val = -(other.to<float>() * alpha.to<float>());
        return cuda_ops::add_scalar(*this, val);
    }
#endif
    return native::sub(*this, other, alpha);
}
inline Tensor Tensor::mul(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::mul_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::mul_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::mul_scalar(*this, other.to<float>()); }
#endif
    return native::mul(*this, other);
}
inline Tensor Tensor::div(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::mul_scalar(*this, 1.0f / other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::mul_scalar(*this, 1.0f / other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::mul_scalar(*this, 1.0f / other.to<float>()); }
#endif
    return native::div(*this, other);
}

// In-place binary (with device dispatch)
inline Tensor& Tensor::add_(const Tensor& other, Scalar alpha) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor other_c = nmc_ops::ensure_contiguous_nmcard(other);
        Tensor self_c = is_contiguous() ? *this : nmc_ops::ensure_contiguous_nmcard(*this);
        Tensor scaled = (alpha.toDouble() != 1.0)
            ? nmc_ops::mul_scalar(other_c, static_cast<float>(alpha.toDouble()))
            : other_c;
        if (numel() != scaled.numel() && dim() == 2 && scaled.dim() == 1 && scaled.size(0) == size(1)) {
            Tensor result = nmc_ops::add_broadcast(self_c, scaled);
            nmc_ops::copy_(*this, result);
        } else {
            Tensor result = nmc_ops::add(self_c, scaled);
            nmc_ops::copy_(*this, result);
        }
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (Tensor result; cuda_ops::try_add(*this, other, alpha.toDouble(), result)) {
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::add_(*this, other, alpha);
}
inline Tensor& Tensor::sub_(const Tensor& other, Scalar alpha) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor other_c = nmc_ops::ensure_contiguous_nmcard(other);
        Tensor self_c = is_contiguous() ? *this : nmc_ops::ensure_contiguous_nmcard(*this);
        Tensor scaled = (alpha.toDouble() != 1.0)
            ? nmc_ops::mul_scalar(other_c, static_cast<float>(alpha.toDouble()))
            : other_c;
        Tensor result = nmc_ops::sub(self_c, scaled);
        nmc_ops::copy_(*this, result);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (Tensor result; cuda_ops::try_add(*this, other, -alpha.toDouble(), result)) {
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::sub_(*this, other, alpha);
}
inline Tensor& Tensor::mul_(const Tensor& other) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor other_c = nmc_ops::ensure_contiguous_nmcard(other);
        Tensor self_c = is_contiguous() ? *this : nmc_ops::ensure_contiguous_nmcard(*this);
        Tensor result = nmc_ops::mul(self_c, other_c);
        nmc_ops::copy_(*this, result);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this, other)) {
        const Tensor result = cuda_ops::mul(*this, other);
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::mul_(*this, other);
}
inline Tensor& Tensor::div_(const Tensor& other) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor other_c = nmc_ops::ensure_contiguous_nmcard(other);
        Tensor self_c = is_contiguous() ? *this : nmc_ops::ensure_contiguous_nmcard(*this);
        Tensor result = nmc_ops::div(self_c, other_c);
        nmc_ops::copy_(*this, result);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable<true>(*this, other)) {
        const Tensor result = cuda_ops::div(*this, other);
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::div_(*this, other);
}
inline Tensor& Tensor::add_(Scalar other, Scalar alpha) {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, add(other, alpha));
        return *this;
    }
#endif
    return native::add_(*this, other, alpha);
}
inline Tensor& Tensor::sub_(Scalar other, Scalar alpha) {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, sub(other, alpha));
        return *this;
    }
#endif
    return native::sub_(*this, other, alpha);
}
inline Tensor& Tensor::mul_(Scalar other) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor result = nmc_ops::mul_scalar(*this, other.to<float>());
        nmc_ops::copy_(*this, result);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        const Tensor result = cuda_ops::mul_scalar(*this, other.to<float>());
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::mul_(*this, other);
}
inline Tensor& Tensor::div_(Scalar other) {
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        at::cuda_copy_(*this, div(other));
        return *this;
    }
#endif
    return native::div_(*this, other);
}

// Fused operations
inline Tensor Tensor::addcmul(const Tensor& tensor1, const Tensor& tensor2, Scalar value) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::addcmul(*this, tensor1, tensor2, value.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::addcmul(*this, tensor1, tensor2, value.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, tensor1, tensor2)) { return cuda_ops::addcmul(*this, tensor1, tensor2, value.to<float>()); }
#endif
    return native::addcmul(*this, tensor1, tensor2, value);
}
inline Tensor& Tensor::addcmul_(const Tensor& tensor1, const Tensor& tensor2, Scalar value) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor result = nmc_ops::addcmul(*this, tensor1, tensor2, value.to<float>());
        nmc_ops::copy_(*this, result);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, tensor1, tensor2)) {
        const Tensor result = cuda_ops::addcmul(*this, tensor1, tensor2, value.to<float>());
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::addcmul_(*this, tensor1, tensor2, value);
}
inline Tensor Tensor::addcdiv(const Tensor& tensor1, const Tensor& tensor2, Scalar value) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::addcdiv(*this, tensor1, tensor2, value.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::addcdiv(*this, tensor1, tensor2, value.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, tensor1, tensor2)) { return cuda_ops::addcdiv(*this, tensor1, tensor2, value.to<float>()); }
#endif
    return native::addcdiv(*this, tensor1, tensor2, value);
}
inline Tensor& Tensor::addcdiv_(const Tensor& tensor1, const Tensor& tensor2, Scalar value) {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor result = nmc_ops::addcdiv(*this, tensor1, tensor2, value.to<float>());
        nmc_ops::copy_(*this, result);
        return *this;
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, tensor1, tensor2)) {
        const Tensor result = cuda_ops::addcdiv(*this, tensor1, tensor2, value.to<float>());
        at::cuda_copy_(*this, result);
        return *this;
    }
#endif
    return native::addcdiv_(*this, tensor1, tensor2, value);
}

// Element-wise maximum/minimum (free functions for optimizers)
inline Tensor maximum(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_NMCARD
    if (a.is_nmcard()) { return nmc_ops::maximum(a, b); }
#endif
#ifdef PT_USE_LINQ
    if (a.device().is_linq()) { return linq_dispatch::maximum(a, b); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(a, b)) { return cuda_ops::maximum(a, b); }
#endif
    return native::maximum(a, b);
}

inline Tensor minimum(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_NMCARD
    if (a.is_nmcard()) { return nmc_ops::minimum(a, b); }
#endif
#ifdef PT_USE_LINQ
    if (a.device().is_linq()) { return linq_dispatch::minimum(a, b); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(a, b)) { return cuda_ops::minimum(a, b); }
#endif
    return native::minimum(a, b);
}

// Comparison operations (tensor vs tensor)
inline Tensor Tensor::eq(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::eq(*this, other); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::eq(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::eq(*this, other); }
#endif
    return native::eq(*this, other);
}
inline Tensor Tensor::ne(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::ne(*this, other); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::ne(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::ne(*this, other); }
#endif
    return native::ne(*this, other);
}
inline Tensor Tensor::lt(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::lt(*this, other); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::lt(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::lt(*this, other); }
#endif
    return native::lt(*this, other);
}
inline Tensor Tensor::le(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::le(*this, other); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::le(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::le(*this, other); }
#endif
    return native::le(*this, other);
}
inline Tensor Tensor::gt(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::gt(*this, other); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::gt(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::gt(*this, other); }
#endif
    return native::gt(*this, other);
}
inline Tensor Tensor::ge(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::ge(*this, other); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::ge(*this, other); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this, other)) { return cuda_ops::ge(*this, other); }
#endif
    return native::ge(*this, other);
}

// Comparison operations (tensor vs scalar)
inline Tensor Tensor::eq(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::eq_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::eq_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::eq_scalar(*this, other.to<float>()); }
#endif
    return native::eq(*this, other);
}
inline Tensor Tensor::ne(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::ne_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::ne_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::ne_scalar(*this, other.to<float>()); }
#endif
    return native::ne(*this, other);
}
inline Tensor Tensor::lt(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::lt_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::lt_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::lt_scalar(*this, other.to<float>()); }
#endif
    return native::lt(*this, other);
}
inline Tensor Tensor::le(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::le_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::le_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::le_scalar(*this, other.to<float>()); }
#endif
    return native::le(*this, other);
}
inline Tensor Tensor::gt(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::gt_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::gt_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::gt_scalar(*this, other.to<float>()); }
#endif
    return native::gt(*this, other);
}
inline Tensor Tensor::ge(Scalar other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::ge_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::ge_scalar(*this, other.to<float>()); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::ge_scalar(*this, other.to<float>()); }
#endif
    return native::ge(*this, other);
}

// Reduction operations
inline Tensor Tensor::sum() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::sum(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::sum(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::sum(*this); }
#endif
    return native::sum(*this);
}
inline Tensor Tensor::sum(int64_t dim, bool keepdim) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::sum_dim(*this, dim, keepdim); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::sum_dim(*this, dim, keepdim); }
#endif
    return native::sum(*this, dim, keepdim);
}
inline Tensor Tensor::mean() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::mean(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::mean(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::mean(*this); }
#endif
    return native::mean(*this);
}
inline Tensor Tensor::mean(int64_t dim, bool keepdim) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        Tensor s = nmc_ops::sum_dim(*this, dim, keepdim);
        int64_t actual_dim = dim < 0 ? dim + this->dim() : dim;
        float reduce_size = static_cast<float>(this->size(actual_dim));
        return nmc_ops::mul_scalar(s, 1.0f / reduce_size);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) {
        Tensor s = cuda_ops::sum_dim(*this, dim, keepdim);
        int64_t actual_dim = dim < 0 ? dim + this->dim() : dim;
        float reduce_size = static_cast<float>(this->size(actual_dim));
        return cuda_ops::mul_scalar(s, 1.0f / reduce_size);
    }
#endif
    return native::mean(*this, dim, keepdim);
}
inline Tensor Tensor::prod() const { return native::prod(*this); }
inline Tensor Tensor::prod(int64_t dim, bool keepdim) const { return native::prod(*this, dim, keepdim); }
inline Tensor Tensor::max() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::max(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::max(*this); }
#endif
    return native::max(*this);
}
inline std::tuple<Tensor, Tensor> Tensor::max(int64_t dim, bool keepdim) const {
    return native::max(*this, dim, keepdim);
}
inline Tensor Tensor::min() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::min(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::min(*this); }
#endif
    return native::min(*this);
}
inline std::tuple<Tensor, Tensor> Tensor::min(int64_t dim, bool keepdim) const {
    return native::min(*this, dim, keepdim);
}
inline Tensor Tensor::argmax() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::argmax(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::argmax(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::argmax(*this); }
#endif
    return native::argmax(*this);
}
inline Tensor Tensor::argmax(int64_t dim, bool keepdim) const { return native::argmax(*this, dim, keepdim); }
inline Tensor Tensor::argmin() const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) { return nmc_ops::argmin(*this); }
#endif
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::argmin(*this); }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable(*this)) { return cuda_ops::argmin(*this); }
#endif
    return native::argmin(*this);
}
inline Tensor Tensor::argmin(int64_t dim, bool keepdim) const { return native::argmin(*this, dim, keepdim); }
inline Tensor Tensor::var(bool unbiased) const { return native::var(*this, unbiased); }
inline Tensor Tensor::var(int64_t dim, bool unbiased, bool keepdim) const { return native::var(*this, dim, unbiased, keepdim); }
inline Tensor Tensor::std(bool unbiased) const { return native::std(*this, unbiased); }
inline Tensor Tensor::std(int64_t dim, bool unbiased, bool keepdim) const { return native::std(*this, dim, unbiased, keepdim); }
inline Tensor Tensor::norm(Scalar p) const { return native::norm(*this, p); }
inline Tensor Tensor::norm(Scalar p, int64_t dim, bool keepdim) const { return native::norm(*this, p, dim, keepdim); }
inline bool Tensor::all() const { return native::all(*this); }
inline bool Tensor::any() const { return native::any(*this); }
inline std::tuple<Tensor, Tensor> Tensor::sort(int64_t dim, bool descending) const { return native::sort(*this, dim, descending); }
inline Tensor Tensor::argsort(int64_t dim, bool descending) const { return native::argsort(*this, dim, descending); }
inline std::tuple<Tensor, Tensor> Tensor::topk(int64_t k, int64_t dim, bool largest, bool sorted) const { return native::topk(*this, k, dim, largest, sorted); }
inline Tensor Tensor::cumsum(int64_t dim) const { return native::cumsum(*this, dim); }
inline Tensor Tensor::cumprod(int64_t dim) const { return native::cumprod(*this, dim); }

// Linear algebra
inline Tensor Tensor::matmul(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        if (dim() == 2 && other.dim() == 2) return mm(other);
        if (dim() == 2 && other.dim() == 1) return mv(other);
        if (dim() >= 3 && other.dim() >= 3) return bmm(other);
    }
#endif
#ifdef PT_USE_CUDA
    if (is_cuda()) {
        if (dim() == 2 && other.dim() == 2) return mm(other);
        if (dim() == 2 && other.dim() == 1) return mv(other);
        if (dim() == 3 && other.dim() == 3 && size(0) == other.size(0)) return bmm(other);
    }
#endif
    return native::matmul(*this, other);
}
inline Tensor Tensor::mm(const Tensor& other) const {
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::mm(*this, other); }
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        return nmc_ops::mm(*this, other);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable_any_shape(*this, other)) { return cuda_ops::mm(*this, other); }
#endif
    return native::mm(*this, other);
}
inline Tensor Tensor::mv(const Tensor& vec) const {
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::mv(*this, vec); }
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        return nmc_ops::mv(*this, vec);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable_any_shape(*this, vec)) { return cuda_ops::mv(*this, vec); }
#endif
    return native::mv(*this, vec);
}
inline Tensor Tensor::bmm(const Tensor& other) const {
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        return nmc_ops::bmm(*this, other);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable_any_shape(*this, other)) { return cuda_ops::bmm(*this, other); }
#endif
    return native::bmm(*this, other);
}
inline Tensor Tensor::dot(const Tensor& other) const {
#ifdef PT_USE_LINQ
    if (device().is_linq()) { return linq_dispatch::dot(*this, other); }
#endif
#ifdef PT_USE_NMCARD
    if (is_nmcard()) {
        return nmc_ops::dot(*this, other);
    }
#endif
#ifdef PT_USE_CUDA
    if (cuda_ops::usable_any_shape(*this, other)) { return cuda_ops::dot(*this, other); }
#endif
    return native::dot(*this, other);
}
inline Tensor Tensor::outer(const Tensor& other) const {
    return native::outer(*this, other);
}
inline Tensor Tensor::addmm(const Tensor& mat1, const Tensor& mat2, Scalar beta, Scalar alpha) const {
    return native::addmm(*this, mat1, mat2, beta, alpha);
}

// Type conversion
namespace detail_to {
inline bool is_reduced_float(c10::ScalarType t) {
    return t == c10::ScalarType::Half || t == c10::ScalarType::BFloat16;
}

// Visit the elements of `t` in logical row-major order: f(i, off), where i is the logical index
// and off the element offset from t.data_ptr() through t's strides.
template <typename F>
inline void for_each_strided_offset(const Tensor& t, F&& f) {
    const int64_t n = t.numel();
    if (n == 0) return;
    if (t.is_contiguous()) {
        for (int64_t i = 0; i < n; ++i) f(i, i);
        return;
    }
    const int64_t nd = t.dim();
    std::vector<int64_t> idx(static_cast<size_t>(nd), 0);
    int64_t off = 0;
    for (int64_t i = 0; i < n; ++i) {
        f(i, off);
        for (int64_t d = nd - 1; d >= 0; --d) {
            if (++idx[static_cast<size_t>(d)] < t.size(d)) { off += t.stride(d); break; }
            off -= (t.size(d) - 1) * t.stride(d);
            idx[static_cast<size_t>(d)] = 0;
        }
    }
}

// A02: Half / BFloat16 <-> real dtype conversion (CPU). As in PyTorch 2.6 every source goes
// through float32 first (Double -> Float -> Half: the same two roundings PyTorch does), then
// float32 -> Half / BFloat16 rounds to nearest even (c10::detail::fp32_to_*_bits_rne);
// Half / BFloat16 -> wider types is exact. The source is read through its strides.
inline void convert_reduced_float(const Tensor& src, Tensor& dst) {
    const c10::ScalarType st = src.dtype();
    const c10::ScalarType dt = dst.dtype();
    PT_CHECK_MSG(!c10::isComplexType(st) && !c10::isComplexType(dt),
        "to(): conversion from ", c10::toString(st), " to ", c10::toString(dt), " is not supported");
    auto run = [&](auto&& read) {
        if (is_reduced_float(dt)) {
            uint16_t* out = static_cast<uint16_t*>(dst.mutable_data_ptr());
            if (dt == c10::ScalarType::Half) {
                for_each_strided_offset(src, [&](int64_t i, int64_t off) {
                    out[i] = c10::detail::fp32_to_fp16_bits_rne(read(off));
                });
            } else {
                for_each_strided_offset(src, [&](int64_t i, int64_t off) {
                    out[i] = c10::detail::fp32_to_bf16_bits_rne(read(off));
                });
            }
        } else {
            PT_DISPATCH_ALL_TYPES_AND_BOOL(dt, "to_from_reduced_float", [&] {
                scalar_t* out = dst.mutable_data_ptr<scalar_t>();
                for_each_strided_offset(src, [&](int64_t i, int64_t off) {
                    out[i] = static_cast<scalar_t>(read(off));
                });
            });
        }
    };
    if (st == c10::ScalarType::Half) {
        const c10::Half* p = static_cast<const c10::Half*>(src.data_ptr());
        run([p](int64_t off) { return static_cast<float>(p[off]); });
    } else if (st == c10::ScalarType::BFloat16) {
        const c10::BFloat16* p = static_cast<const c10::BFloat16*>(src.data_ptr());
        run([p](int64_t off) { return static_cast<float>(p[off]); });
    } else {
        PT_DISPATCH_ALL_TYPES_AND_BOOL(st, "to_reduced_float", [&] {
            const scalar_t* p = src.data_ptr<scalar_t>();
            run([p](int64_t off) { return static_cast<float>(p[off]); });
        });
    }
}
} // namespace detail_to

inline Tensor Tensor::to(c10::ScalarType dtype) const {
    if (this->dtype() == dtype) {
        return *this;
    }

    // A02: Half / BFloat16. PT_DISPATCH_ALL_TYPES covers neither, so to(Half), to(BFloat16) and
    // to(Float) of a Half tensor threw "Unsupported dtype" (to_autograd / CPU autocast aborted).
    // The conversion runs on host memory, so it is limited to non-CUDA tensors (the generic path
    // below has the same host-pointer loop; see the A02 report for CUDA).
    const bool reduced_float = detail_to::is_reduced_float(dtype) ||
                               detail_to::is_reduced_float(this->dtype());
#ifdef PT_USE_CUDA
    if (is_cuda()) {
        Tensor converted = at::to_cuda(at::to_cpu(*this).to(dtype), this->device().index());
        if (requires_grad()) converted.set_requires_grad(true);
        return converted;
    }
#endif

    Tensor result = empty(sizes(), TensorOptions().dtype(dtype).device(device()));

    if (reduced_float) {
        detail_to::convert_reduced_float(*this, result);
        if (requires_grad()) {
            result.set_requires_grad(true);
        }
        return result;
    }

    // A02 fix: the conversion loop reads src[i] linearly, so a non-contiguous source
    // (transpose/slice/expand view) was read in physical order and produced transposed
    // /garbage values. Materialize a contiguous source first so element i of the row-major
    // result corresponds to element i of the (row-major) source.
    const Tensor src_c = is_contiguous() ? *this : this->contiguous();
    const int64_t n = src_c.numel();

    if (c10::isComplexType(dtype) || c10::isComplexType(src_c.dtype())) {
        // A02: real <-> complex conversions, needed so that a real operand can be promoted to a
        // complex result dtype (binary ops used to reinterpret a float buffer as complex:
        // 2x out-of-bounds read). complex -> real keeps the real part (like torch .to()).
        if (c10::isComplexType(dtype) && c10::isComplexType(src_c.dtype())) {
            PT_DISPATCH_COMPLEX_TYPES(src_c.dtype(), "to_csrc", [&] {
                using src_t = scalar_t;
                PT_DISPATCH_COMPLEX_TYPES(dtype, "to_cdst", [&] {
                    using dst_t = scalar_t;
                    const src_t* src = src_c.data_ptr<src_t>();
                    dst_t* dst = result.mutable_data_ptr<dst_t>();
                    for (int64_t i = 0; i < n; ++i) dst[i] = dst_t(src[i]);
                });
            });
        } else if (c10::isComplexType(dtype)) {
            PT_DISPATCH_ALL_TYPES_AND_BOOL(src_c.dtype(), "to_rsrc", [&] {
                using src_t = scalar_t;
                PT_DISPATCH_COMPLEX_TYPES(dtype, "to_cdst", [&] {
                    using dst_t = scalar_t;
                    using real_t = decltype(dst_t().re);
                    const src_t* src = src_c.data_ptr<src_t>();
                    dst_t* dst = result.mutable_data_ptr<dst_t>();
                    for (int64_t i = 0; i < n; ++i)
                        dst[i] = dst_t(static_cast<real_t>(src[i]), real_t(0));
                });
            });
        } else {
            PT_DISPATCH_COMPLEX_TYPES(src_c.dtype(), "to_csrc", [&] {
                using src_t = scalar_t;
                PT_DISPATCH_ALL_TYPES_AND_BOOL(dtype, "to_rdst", [&] {
                    using dst_t = scalar_t;
                    const src_t* src = src_c.data_ptr<src_t>();
                    dst_t* dst = result.mutable_data_ptr<dst_t>();
                    for (int64_t i = 0; i < n; ++i) dst[i] = static_cast<dst_t>(src[i].re);
                });
            });
        }
    } else {
    // Copy with type conversion
    PT_DISPATCH_ALL_TYPES_AND_BOOL(src_c.dtype(), "to_src", [&] {
        using src_t = scalar_t;
        PT_DISPATCH_ALL_TYPES_AND_BOOL(dtype, "to_dst", [&] {
            using dst_t = scalar_t;
            const src_t* src = src_c.data_ptr<src_t>();
            dst_t* dst = result.mutable_data_ptr<dst_t>();
            for (int64_t i = 0; i < n; ++i) {
                dst[i] = static_cast<dst_t>(src[i]);
            }
        });
    });
    }

    if (requires_grad()) {
        result.set_requires_grad(true);
    }

    return result;
}

inline Tensor Tensor::to(c10::Device device, c10::ScalarType dtype) const {
    return to(device).to(dtype);
}

inline Tensor Tensor::to(const TensorOptions& options) const {
    return to(options.device(), options.dtype());
}

// Print
inline void Tensor::print(std::ostream& os) const {
    if (!defined()) {
        os << "Tensor(undefined)";
        return;
    }

    os << "Tensor(";

    // Print shape
    os << "[";
    for (int64_t i = 0; i < dim(); ++i) {
        if (i > 0) os << ", ";
        os << size(i);
    }
    os << "], ";

    // Print dtype
    os << c10::toString(dtype()) << ", ";

    // Print device
    os << device().str();

    if (requires_grad()) {
        os << ", requires_grad=True";
    }

    os << ")\n";

    // Print data (limited)
    if (numel() <= 20) {
        // A02: print in logical order; a linear read of a view printed physical order and, for
        // a zero-stride expanded tensor, read past its storage.
        const Tensor printable = (is_cuda() ? to_cpu(*this) : *this).contiguous();
        PT_DISPATCH_ALL_TYPES_AND_BOOL(dtype(), "print", [&] {
            const scalar_t* data = printable.data_ptr<scalar_t>();
            os << "[";
            for (int64_t i = 0; i < numel(); ++i) {
                if (i > 0) os << ", ";
                os << data[i];
            }
            os << "]";
        });
    } else {
        os << "[... " << numel() << " elements ...]";
    }
}

// Shape / factory forwards inside namespace at — callable as at::cat, at::stack, etc.
inline Tensor cat(const std::vector<Tensor>& tensors, int64_t dim = 0) {
    return ::at::native::cat(tensors, dim);
}
inline Tensor stack(const std::vector<Tensor>& tensors, int64_t dim = 0) {
    return ::at::native::stack(tensors, dim);
}

} // namespace at

// ============================================================================
// Functional API (torch namespace)
// ============================================================================

namespace torch {

// Import factory functions
using at::empty;
using at::zeros;
using at::ones;
using at::full;
using at::rand;
using at::randn;
using at::randint;
using at::arange;
using at::linspace;
using at::eye;
using at::tensor;

// Functional versions of operations with device dispatch
inline Tensor add(const Tensor& a, const Tensor& b, Scalar alpha = 1) {
#ifdef PT_USE_CUDA
    if (Tensor r; at::cuda_ops::try_add(a, b, alpha.toDouble(), r)) { return r; }
#endif
    return at::native::add(a, b, alpha);
}
inline Tensor sub(const Tensor& a, const Tensor& b, Scalar alpha = 1) {
#ifdef PT_USE_CUDA
    if (Tensor r; at::cuda_ops::try_add(a, b, -alpha.toDouble(), r)) { return r; }
#endif
    return at::native::sub(a, b, alpha);
}
inline Tensor mul(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(a, b)) { return at::cuda_ops::mul(a, b); }
#endif
    return at::native::mul(a, b);
}
inline Tensor div(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(a, b)) { return at::cuda_ops::div(a, b); }
#endif
    return at::native::div(a, b);
}

// Activation functions with device dispatch
inline Tensor relu(const Tensor& input) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(input)) { return at::cuda_ops::relu(input); }
#endif
    return at::native::relu(input);
}

inline Tensor sigmoid(const Tensor& input) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(input)) { return at::cuda_ops::sigmoid(input); }
#endif
    return at::native::sigmoid(input);
}

inline Tensor tanh(const Tensor& input) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(input)) { return at::cuda_ops::tanh(input); }
#endif
    return at::native::tanh(input);
}

inline Tensor silu(const Tensor& input) {
#ifdef PT_USE_LINQ
    if (input.device().is_linq()) { return at::linq_dispatch::silu(input); }
#endif
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(input)) { return at::cuda_ops::silu(input); }
#endif
    // CPU SiLU: x * sigmoid(x)
    return at::native::mul(input, at::native::sigmoid(input));
}

inline Tensor gelu(const Tensor& input) {
#ifdef PT_USE_LINQ
    if (input.device().is_linq()) { return at::linq_dispatch::gelu(input); }
#endif
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable<true>(input)) { return at::cuda_ops::gelu(input); }
#endif
    // A02 fix: the CPU path returned x * sigmoid(x) — that is SiLU, not GELU
    // (gelu(1) came out 0.731 instead of 0.8413, ~13% error). Exact GELU, PyTorch's default
    // (approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2))).
    PT_HOST_FALLBACK(gelu, input);
    Tensor x = input.is_contiguous() ? input : input.contiguous();
    Tensor out = at::empty_like(x);
    PT_DISPATCH_FLOATING_TYPES(x.dtype(), "gelu", [&] {
        const scalar_t* in = x.data_ptr<scalar_t>();
        scalar_t* o = out.mutable_data_ptr<scalar_t>();
        const int64_t n = x.numel();
        const scalar_t inv_sqrt2 = static_cast<scalar_t>(0.70710678118654752440);
        for (int64_t i = 0; i < n; ++i)
            o[i] = static_cast<scalar_t>(0.5) * in[i] *
                   (static_cast<scalar_t>(1) + std::erf(in[i] * inv_sqrt2));
    });
    return out;
}

inline Tensor matmul(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_LINQ
    if (a.device().is_linq()) { return at::linq_dispatch::mm(a, b); }
#endif
#ifdef PT_USE_CUDA
    if (a.is_cuda()) { return a.matmul(b); }
#endif
    return at::native::matmul(a, b);
}
inline Tensor mm(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_LINQ
    if (a.device().is_linq()) { return at::linq_dispatch::mm(a, b); }
#endif
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable_any_shape(a, b)) { return at::cuda_ops::mm(a, b); }
#endif
    return at::native::mm(a, b);
}
inline Tensor bmm(const Tensor& a, const Tensor& b) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable_any_shape(a, b)) { return at::cuda_ops::bmm(a, b); }
#endif
    return at::native::bmm(a, b);
}

// Reduction functions with device dispatch
inline Tensor sum(const Tensor& t) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable(t)) { return at::cuda_ops::sum(t); }
#endif
    return at::native::sum(t);
}
inline Tensor mean(const Tensor& t) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable(t)) { return at::cuda_ops::mean(t); }
#endif
    return at::native::mean(t);
}
inline Tensor max(const Tensor& t) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable(t)) { return at::cuda_ops::max(t); }
#endif
    return at::native::max(t);
}
inline Tensor min(const Tensor& t) {
#ifdef PT_USE_CUDA
    if (at::cuda_ops::usable(t)) { return at::cuda_ops::min(t); }
#endif
    return at::native::min(t);
}

// Shape functions
inline Tensor cat(const std::vector<Tensor>& tensors, int64_t dim = 0) {
    return at::native::cat(tensors, dim);
}
inline Tensor stack(const std::vector<Tensor>& tensors, int64_t dim = 0) {
    return at::native::stack(tensors, dim);
}
inline Tensor squeeze(const Tensor& t) {
    return at::native::squeeze(t);
}
inline Tensor unsqueeze(const Tensor& t, int64_t dim) {
    return at::native::unsqueeze(t, dim);
}
inline Tensor transpose(const Tensor& t, int64_t dim0, int64_t dim1) {
    return at::native::transpose(t, dim0, dim1);
}

// Index functions
inline Tensor where(const Tensor& condition, const Tensor& x, const Tensor& y) {
    return at::native::where(condition, x, y);
}
inline Tensor nonzero(const Tensor& t) {
    return at::native::nonzero(t);
}

// Sort, argsort, topk, cumsum, cumprod
inline std::tuple<Tensor, Tensor> sort(const Tensor& t, int64_t dim = -1, bool descending = false) {
    return at::native::sort(t, dim, descending);
}
inline Tensor argsort(const Tensor& t, int64_t dim = -1, bool descending = false) {
    return at::native::argsort(t, dim, descending);
}
inline std::tuple<Tensor, Tensor> topk(const Tensor& t, int64_t k, int64_t dim = -1, bool largest = true, bool sorted = true) {
    return at::native::topk(t, k, dim, largest, sorted);
}
inline Tensor cumsum(const Tensor& t, int64_t dim) {
    return at::native::cumsum(t, dim);
}
inline Tensor cumprod(const Tensor& t, int64_t dim) {
    return at::native::cumprod(t, dim);
}

// Clamp, triu, tril, diag
inline Tensor clamp(const Tensor& t, Scalar min_val, Scalar max_val) {
    return at::native::clamp(t, min_val, max_val);
}
inline Tensor triu(const Tensor& t, int64_t diagonal = 0) {
    return at::native::triu(t, diagonal);
}
inline Tensor tril(const Tensor& t, int64_t diagonal = 0) {
    return at::native::tril(t, diagonal);
}
inline Tensor diag(const Tensor& t, int64_t diagonal = 0) {
    return at::native::diag(t, diagonal);
}

// Einsum
inline Tensor einsum(const std::string& equation, const std::vector<Tensor>& tensors) {
    return at::native::einsum(equation, tensors);
}

// Linalg functions
inline Tensor inverse(const Tensor& t) { return at::native::inverse(t); }
inline Tensor det(const Tensor& t) { return at::native::det(t); }
inline Tensor trace(const Tensor& t) { return at::native::trace(t); }
inline Tensor cholesky(const Tensor& t, bool upper = false) { return at::native::cholesky(t, upper); }
inline Tensor solve(const Tensor& A, const Tensor& b) { return at::native::solve(A, b); }
inline Tensor cross(const Tensor& a, const Tensor& b, int64_t dim = -1) { return at::native::cross(a, b, dim); }
inline Tensor matrix_norm(const Tensor& t, double ord = 2.0) { return at::native::matrix_norm(t, ord); }

inline Tensor lstsq(const Tensor& A, const Tensor& b) { return at::native::lstsq(A, b); }
inline at::native::SVDResult svd(const Tensor& t, bool full = true) { return at::native::svd(t, full); }
inline Tensor pinverse(const Tensor& t, double rcond = 1e-15) { return at::native::pinverse(t, rcond); }
inline at::native::EigResult eig(const Tensor& t) { return at::native::eig(t); }

// Index ops
inline Tensor& scatter_reduce_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src, const std::string& reduce) {
    return at::native::scatter_reduce_(self, dim, index, src, reduce);
}
inline Tensor searchsorted(const Tensor& sorted, const Tensor& values, bool right = false) {
    return at::native::searchsorted(sorted, values, right);
}

namespace linalg {
    inline at::native::LUResult lu(const Tensor& t) { return at::native::lu(t); }
    inline Tensor inv(const Tensor& t) { return at::native::inverse(t); }
    inline Tensor solve(const Tensor& A, const Tensor& b) { return at::native::solve(A, b); }
    inline Tensor det(const Tensor& t) { return at::native::det(t); }
    inline Tensor cholesky(const Tensor& t, bool upper = false) { return at::native::cholesky(t, upper); }
    inline at::native::QRResult qr(const Tensor& t) { return at::native::qr(t); }
    inline at::native::SVDResult svd(const Tensor& t, bool full = true) { return at::native::svd(t, full); }
    inline at::native::EigResult eig(const Tensor& t) { return at::native::eig(t); }
    inline Tensor lstsq(const Tensor& A, const Tensor& b) { return at::native::lstsq(A, b); }
    inline Tensor pinverse(const Tensor& t, double rcond = 1e-15) { return at::native::pinverse(t, rcond); }
    inline Tensor matrix_norm(const Tensor& t, double ord = 2.0) { return at::native::matrix_norm(t, ord); }
    inline Tensor cross(const Tensor& a, const Tensor& b, int64_t dim = -1) { return at::native::cross(a, b, dim); }
}

// New tensor ops
inline Tensor flip(const Tensor& t, c10::IntArrayRef dims) { return at::native::flip(t, dims); }
inline Tensor roll(const Tensor& t, c10::IntArrayRef shifts, c10::IntArrayRef dims) { return at::native::roll(t, shifts, dims); }
inline std::vector<Tensor> meshgrid(const std::vector<Tensor>& tensors, const std::string& indexing = "ij") { return at::native::meshgrid(tensors, indexing); }
inline Tensor repeat_interleave(const Tensor& t, int64_t repeats, int64_t dim = 0) { return at::native::repeat_interleave(t, repeats, dim); }
inline std::tuple<Tensor, Tensor, Tensor> unique(const Tensor& t, bool sorted = true, bool return_inverse = false, bool return_counts = false) { return at::native::unique(t, sorted, return_inverse, return_counts); }
inline Tensor tril_indices(int64_t row, int64_t col, int64_t offset = 0) { return at::native::tril_indices(row, col, offset); }
inline Tensor triu_indices(int64_t row, int64_t col, int64_t offset = 0) { return at::native::triu_indices(row, col, offset); }

// FFT namespace
namespace fft {
    inline Tensor fft(const Tensor& t, int64_t n = -1, int64_t dim = -1) { return at::native::fft(t, n, dim); }
    inline Tensor ifft(const Tensor& t, int64_t n = -1, int64_t dim = -1) { return at::native::ifft(t, n, dim); }
    inline Tensor rfft(const Tensor& t, int64_t n = -1, int64_t dim = -1) { return at::native::rfft(t, n, dim); }
    inline Tensor irfft(const Tensor& t, int64_t n = -1, int64_t dim = -1) { return at::native::irfft(t, n, dim); }
    inline Tensor fft2(const Tensor& t) { return at::native::fft2(t); }
    inline Tensor ifft2(const Tensor& t) { return at::native::ifft2(t); }
    inline Tensor fftfreq(int64_t n, double d = 1.0) { return at::native::fftfreq(n, d); }
    inline Tensor rfftfreq(int64_t n, double d = 1.0) { return at::native::rfftfreq(n, d); }
    inline Tensor fftshift(const Tensor& t, c10::IntArrayRef dims = {}) { return at::native::fftshift(t, dims); }
    inline Tensor ifftshift(const Tensor& t, c10::IntArrayRef dims = {}) { return at::native::ifftshift(t, dims); }
}

// ============================================================================
// OpsExpansion aliases — user-facing (torch::op_name)
// ============================================================================

// Shape / view
using at::native::squeeze_dim;
using at::native::unbind;
using at::native::movedim;
using at::native::permute_dims;
using at::native::view_as;
using at::native::reshape_as;
using at::native::expand_as;
using at::native::broadcast_to;
using at::native::split_sizes;
using at::native::pad;
using at::native::pad_constant;
using at::native::pad_reflect;
using at::native::pad_replicate;
using at::native::unfold_window;
using at::native::fold_window;
using at::native::tile;
using at::native::stack_along_dim;
using at::native::meshgrid_ij;
using at::native::cartesian_prod;

// Index
using at::native::gather_dim;
using at::native::scatter_dim;
using at::native::scatter_add_dim;
using at::native::index_add;
using at::native::index_copy;
using at::native::masked_scatter;

// Reduce
using at::native::argmax_dim;
using at::native::argmin_dim;
using at::native::topk_along_dim;
using at::native::all_reduce;
using at::native::any_reduce;

// Linalg
using at::native::diagonal;
using at::native::outer_product;
using at::native::kron;

// Logical
using at::native::logical_and;
using at::native::logical_or;
using at::native::logical_not;
using at::native::logical_xor;

// Float classification
using at::native::isfinite;
using at::native::isinf;
using at::native::isnan;
using at::native::isclose;

// Misc elementwise
using at::native::lerp;
using at::native::hypot;
using at::native::atan2;

// New ops (2026-04-18)
using at::native::logsumexp;
using at::native::one_hot;
using at::native::allclose;
using at::native::equal;
using at::native::floor_divide;

} // namespace torch
