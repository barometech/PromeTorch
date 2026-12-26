#pragma once
// ============================================================================
// CUDAIndexing.h — GPU paths of the structural operators (kernels: CUDAIndexing.cu)
// ============================================================================
// Every try_* returns false, without side effects, when no kernel fits (dtype, more than 8
// dimensions after merging, operands on different devices, invalid arguments); the caller then takes
// the host path, which also produces the error message for invalid arguments.
// ============================================================================

#include <algorithm>
#include <cstring>
#include <mutex>
#include <vector>

namespace at {
namespace cuda_ops {
namespace indexing {

inline int device_index(const Tensor& t) { return std::max<int>(t.device().index(), 0); }
inline bool same_device(const Tensor& a, const Tensor& b) { return a.is_cuda() && b.is_cuda() && device_index(a) == device_index(b); }

// Loop over `shape` with one stride row per operand; adjacent dimensions that every operand walks
// without a gap become one. Operands are broadcast to the shape.
inline bool make_loop(const std::vector<int64_t>& shape, const std::vector<std::vector<int64_t>>& strides, at::cuda::StridedLoop& loop) {
    loop = at::cuda::StridedLoop();
    loop.numel = 1;
    for (int64_t s : shape) loop.numel *= s;
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == 1) continue;
        if (loop.ndim > 0) {
            bool merge = true;
            for (size_t k = 0; k < strides.size(); ++k)
                merge = merge && loop.stride[k][loop.ndim - 1] == strides[k][d] * shape[d];
            if (merge) {
                loop.size[loop.ndim - 1] *= shape[d];
                for (size_t k = 0; k < strides.size(); ++k) loop.stride[k][loop.ndim - 1] = strides[k][d];
                continue;
            }
        }
        if (loop.ndim == at::cuda::StridedLoop::kMaxDims) return false;
        loop.size[loop.ndim] = shape[d];
        for (size_t k = 0; k < strides.size(); ++k) loop.stride[k][loop.ndim] = strides[k][d];
        ++loop.ndim;
    }
    return true;
}

// Strides of `t` seen with the (larger) broadcast shape; empty when it does not broadcast.
inline std::vector<int64_t> strides_as(const Tensor& t, const std::vector<int64_t>& shape) {
    const int64_t lead = static_cast<int64_t>(shape.size()) - t.dim();
    if (lead < 0) return {};
    std::vector<int64_t> out(shape.size(), 0);
    for (int64_t d = 0; d < t.dim(); ++d) {
        if (t.size(d) == shape[static_cast<size_t>(lead + d)]) out[static_cast<size_t>(lead + d)] = t.size(d) == 1 ? 0 : t.stride(d);
        else if (t.size(d) != 1) return {};
    }
    return out;
}

inline bool broadcast_to(std::vector<int64_t>& shape, const Tensor& t) {
    if (static_cast<int64_t>(shape.size()) < t.dim()) shape.insert(shape.begin(), static_cast<size_t>(t.dim()) - shape.size(), 1);
    const size_t lead = shape.size() - static_cast<size_t>(t.dim());
    for (int64_t d = 0; d < t.dim(); ++d) {
        int64_t& s = shape[lead + static_cast<size_t>(d)];
        if (s == 1) s = t.size(d);
        else if (t.size(d) != 1 && t.size(d) != s) return false;
    }
    return true;
}

// Bytes the view spans. Two views of one buffer whose spans meet are left to the host path.
inline bool overlap(const Tensor& a, const Tensor& b) {
    const char* p = static_cast<const char*>(a.data_ptr());
    const char* q = static_cast<const char*>(b.data_ptr());
    return p < q + at::detail::span_nbytes(b) && q < p + at::detail::span_nbytes(a);
}

inline bool index_in_range(const Tensor& index, int64_t low, int64_t high) {
    const int device = device_index(index);
    const Tensor dense = index.is_contiguous() ? index : index.contiguous();
    Tensor flag = empty_cuda({1}, c10::ScalarType::Int, device);
    int bad = 0;
    c10::cuda::cuda_memcpy_h2d(flag.data_ptr(), &bad, sizeof(bad));
    at::cuda::launch_index_range_check(dense.data_ptr<int64_t>(), dense.numel(), low, high, flag.mutable_data_ptr<int>(), nullptr);
    c10::cuda::cuda_memcpy_d2h(&bad, flag.data_ptr(), sizeof(bad));
    return bad == 0;
}

struct Lines { int64_t outer = 1, len = 1, inner = 1; };
inline Lines lines_of(const Tensor& t, int64_t dim) {
    Lines l;
    if (t.dim() == 0) return l;
    for (int64_t d = 0; d < dim; ++d) l.outer *= t.size(d);
    l.len = t.size(dim);
    for (int64_t d = dim + 1; d < t.dim(); ++d) l.inner *= t.size(d);
    return l;
}
inline bool wrap_dim(const Tensor& t, int64_t& dim) {
    if (dim < 0) dim += t.dim();
    return dim >= 0 && dim < t.dim();
}

}  // namespace indexing

// dst[...] = src[...]: equal shapes and dtypes on one GPU, any strides.
inline bool try_strided_copy(const Tensor& dst, const Tensor& src) {
    using namespace indexing;
    if (!same_device(dst, src) || dst.dtype() != src.dtype() || dst.numel() == 0 || overlap(dst, src)) return false;
    at::cuda::StridedLoop loop;
    if (!make_loop(dst.sizes().vec(), {dst.strides().vec(), src.strides().vec()}, loop)) return false;
    const c10::cuda::CUDAGuard guard(device_index(dst));
    return at::cuda::launch_strided_copy(loop, dst.data_ptr(), src.data_ptr(), static_cast<int>(dst.itemsize()), nullptr);
}

inline bool try_where(const Tensor& cond, const Tensor& a, const Tensor& b, Tensor& out) {
    using namespace indexing;
    if (!same_device(cond, a) || !same_device(a, b) || cond.dtype() != c10::ScalarType::Bool || a.dtype() != b.dtype()) return false;
    std::vector<int64_t> shape = cond.sizes().vec();
    if (!broadcast_to(shape, a) || !broadcast_to(shape, b)) return false;
    Tensor result = empty_cuda(shape, a.dtype(), device_index(a));
    if (result.numel() > 0) {
        at::cuda::StridedLoop loop;
        if (!make_loop(shape, {result.strides().vec(), strides_as(cond, shape), strides_as(a, shape), strides_as(b, shape)}, loop)) return false;
        const c10::cuda::CUDAGuard guard(device_index(a));
        if (!at::cuda::launch_where(loop, result.data_ptr(), cond.data_ptr<bool>(), a.data_ptr(), b.data_ptr(),
                                    static_cast<int>(a.itemsize()), nullptr)) return false;
    }
    out = result;
    return true;
}

inline bool try_masked_fill_(const Tensor& self, const Tensor& mask, Scalar value) {
    using namespace indexing;
    if (!same_device(self, mask) || mask.dtype() != c10::ScalarType::Bool || self.dtype() != c10::ScalarType::Float ||
        self.numel() == 0 || overlap(self, mask)) return false;
    const std::vector<int64_t> shape = self.sizes().vec(), m = strides_as(mask, shape);
    if (m.size() != shape.size()) return false;
    at::cuda::StridedLoop loop;
    if (!make_loop(shape, {self.strides().vec(), m, self.strides().vec()}, loop)) return false;
    const float v = value.to<float>();
    const c10::cuda::CUDAGuard guard(device_index(self));
    return at::cuda::launch_masked_fill(loop, self.data_ptr(), mask.data_ptr<bool>(), self.data_ptr(), &v, sizeof(v), nullptr);
}

inline bool try_gather(const Tensor& self, int64_t dim, const Tensor& index_, Tensor& out) {
    using namespace indexing;
    if (!self.is_cuda() || index_.dtype() != c10::ScalarType::Long || index_.dim() != self.dim() || !wrap_dim(self, dim)) return false;
    for (int64_t d = 0; d < self.dim(); ++d) if (d != dim && index_.size(d) > self.size(d)) return false;
    const Tensor index = index_.is_cuda() ? index_ : at::to_cuda_like(index_, self);
    if (!same_device(self, index)) return false;
    Tensor result = empty_cuda(index.sizes(), self.dtype(), device_index(self));
    if (result.numel() > 0) {
        std::vector<int64_t> from = self.strides().vec();
        from[static_cast<size_t>(dim)] = 0;
        at::cuda::StridedLoop loop;
        const c10::cuda::CUDAGuard guard(device_index(self));
        if (!make_loop(index.sizes().vec(), {result.strides().vec(), index.strides().vec(), from}, loop) ||
            !index_in_range(index, -self.size(dim), self.size(dim))) return false;
        if (!at::cuda::launch_gather(loop, result.data_ptr(), index.data_ptr<int64_t>(), self.data_ptr(), self.size(dim),
                                     self.stride(dim), static_cast<int>(self.itemsize()), nullptr)) return false;
    }
    out = result;
    return true;
}

inline bool try_index_select(const Tensor& self, int64_t dim, const Tensor& index_, Tensor& out) {
    using namespace indexing;
    if (!self.is_cuda() || index_.dtype() != c10::ScalarType::Long || index_.dim() != 1 || !wrap_dim(self, dim)) return false;
    const Tensor index = index_.is_cuda() ? index_ : at::to_cuda_like(index_, self);
    if (!same_device(self, index)) return false;
    std::vector<int64_t> shape = self.sizes().vec();
    shape[static_cast<size_t>(dim)] = index.size(0);
    Tensor result = empty_cuda(shape, self.dtype(), device_index(self));
    if (result.numel() > 0) {
        std::vector<int64_t> from = self.strides().vec(), at_index(shape.size(), 0);
        from[static_cast<size_t>(dim)] = 0;
        at_index[static_cast<size_t>(dim)] = index.stride(0);
        at::cuda::StridedLoop loop;
        const c10::cuda::CUDAGuard guard(device_index(self));
        if (!make_loop(shape, {result.strides().vec(), at_index, from}, loop) ||
            !index_in_range(index, -self.size(dim), self.size(dim))) return false;
        if (!at::cuda::launch_gather(loop, result.data_ptr(), index.data_ptr<int64_t>(), self.data_ptr(), self.size(dim),
                                     self.stride(dim), static_cast<int>(self.itemsize()), nullptr)) return false;
    }
    out = result;
    return true;
}

// self[..., index[...], ...] += src[...]; float32.
inline bool try_scatter_add_(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    using namespace indexing;
    if (!same_device(self, index) || !same_device(self, src) || self.dtype() != c10::ScalarType::Float || src.dtype() != self.dtype() ||
        index.dtype() != c10::ScalarType::Long || index.dim() != self.dim() || src.dim() != self.dim() || !wrap_dim(self, dim) ||
        index.numel() == 0 || overlap(self, src) || overlap(self, index)) return false;
    for (int64_t d = 0; d < self.dim(); ++d)
        if (index.size(d) > src.size(d) || (d != dim && index.size(d) > self.size(d))) return false;
    std::vector<int64_t> to = self.strides().vec();
    to[static_cast<size_t>(dim)] = 0;
    at::cuda::StridedLoop loop;
    const c10::cuda::CUDAGuard guard(device_index(self));
    if (!make_loop(index.sizes().vec(), {to, index.strides().vec(), src.strides().vec()}, loop) ||
        !index_in_range(index, 0, self.size(dim))) return false;
    at::cuda::launch_scatter_add(loop, static_cast<float*>(self.data_ptr()), index.data_ptr<int64_t>(), src.data_ptr<float>(),
                                 self.size(dim), self.stride(dim), nullptr);
    return true;
}

inline bool try_cat(const std::vector<Tensor>& tensors, int64_t dim, Tensor& out) {
    using namespace indexing;
    if (tensors.empty() || !tensors[0].is_cuda() || !wrap_dim(tensors[0], dim)) return false;
    const Tensor& first = tensors[0];
    std::vector<int64_t> shape = first.sizes().vec();
    shape[static_cast<size_t>(dim)] = 0;
    for (const Tensor& t : tensors) {
        if (!same_device(first, t) || t.dtype() != first.dtype() || t.dim() != first.dim()) return false;
        for (int64_t d = 0; d < t.dim(); ++d) if (d != dim && t.size(d) != first.size(d)) return false;
        shape[static_cast<size_t>(dim)] += t.size(dim);
    }
    Tensor result = empty_cuda(shape, first.dtype(), device_index(first));
    int64_t offset = 0;
    for (const Tensor& t : tensors) {
        if (t.numel() > 0 && !try_strided_copy(result.narrow(dim, offset, t.size(dim)), t)) return false;
        offset += t.size(dim);
    }
    out = result;
    return true;
}

inline bool try_sort(const Tensor& self, int64_t dim, bool descending, Tensor& values, Tensor& indices) {
    using namespace indexing;
    if (!usable(self) || !wrap_dim(self, dim) || self.numel() > 0x7FFFFFFFLL) return false;
    const c10::cuda::CUDAGuard guard(device_index(self));
    const Tensor in = self.contiguous();
    const Lines l = lines_of(in, dim);
    Tensor v = empty_cuda(self.sizes(), self.dtype(), device_index(self));
    Tensor i = empty_cuda(self.sizes(), c10::ScalarType::Long, device_index(self));
    const size_t bytes = at::cuda::sort_workspace_bytes(l.outer, l.len, l.inner);
    Tensor work = empty_cuda({static_cast<int64_t>(bytes)}, c10::ScalarType::Byte, device_index(self));
    if (at::cuda::launch_sort(in.data_ptr<float>(), v.mutable_data_ptr<float>(), i.mutable_data_ptr<int64_t>(),
                              l.outer, l.len, l.inner, descending, work.data_ptr(), bytes, nullptr) != 0) return false;
    values = v;
    indices = i;
    return true;
}

inline bool try_cumsum(const Tensor& self, int64_t dim, Tensor& out) {
    using namespace indexing;
    if (!usable(self) || !wrap_dim(self, dim)) return false;
    const c10::cuda::CUDAGuard guard(device_index(self));
    const Tensor in = self.contiguous();
    const Lines l = lines_of(in, dim);
    Tensor result = empty_cuda(self.sizes(), self.dtype(), device_index(self));
    at::cuda::launch_cumsum(in.data_ptr<float>(), result.mutable_data_ptr<float>(), l.outer, l.len, l.inner, nullptr);
    out = result;
    return true;
}

// values and / or indices over `dim`; dim == nullptr: over all elements.
inline bool reduce(at::cuda::ReduceOp op, const Tensor& self, const int64_t* dim_, bool keepdim, Tensor* values, Tensor* indices) {
    using namespace indexing;
    int64_t dim = dim_ ? *dim_ : 0;
    if (!usable(self) || self.dim() == 0 || !wrap_dim(self, dim)) return false;
    const c10::cuda::CUDAGuard guard(device_index(self));
    const Tensor in = self.contiguous();
    const Lines l = dim_ ? lines_of(in, dim) : Lines{1, in.numel(), 1};
    std::vector<int64_t> shape;
    for (int64_t d = 0; dim_ && d < self.dim(); ++d) {
        if (d != dim) shape.push_back(self.size(d));
        else if (keepdim) shape.push_back(1);
    }
    if (values) *values = empty_cuda(shape, self.dtype(), device_index(self));
    if (indices) *indices = empty_cuda(shape, c10::ScalarType::Long, device_index(self));
    auto scratch_for = [&] {
        const size_t bytes = at::cuda::reduce_scratch_bytes(l.outer, l.len, l.inner);
        return bytes ? empty_cuda({static_cast<int64_t>((bytes + 7) / 8)}, c10::ScalarType::Long, device_index(self)) : Tensor();
    };
    const Tensor scratch = scratch_for();
    void* sp = scratch.defined() ? scratch.data_ptr() : nullptr;
    Tensor centers;
    if (op == at::cuda::ReduceOp::SquaredDeviation) {
        centers = empty_cuda({l.outer * l.inner}, self.dtype(), device_index(self));
        at::cuda::launch_reduce(at::cuda::ReduceOp::Sum, in.data_ptr<float>(), nullptr, centers.mutable_data_ptr<float>(), nullptr,
                                l.outer, l.len, l.inner, sp, nullptr);
        at::cuda::launch_mul_scalar(centers.data_ptr<float>(), 1.0f / static_cast<float>(l.len), centers.mutable_data_ptr<float>(),
                                    centers.numel(), nullptr);
    }
    at::cuda::launch_reduce(op, in.data_ptr<float>(), centers.defined() ? centers.data_ptr<float>() : nullptr,
                            values ? values->mutable_data_ptr<float>() : nullptr, indices ? indices->mutable_data_ptr<int64_t>() : nullptr,
                            l.outer, l.len, l.inner, sp, nullptr);
    return true;
}

inline bool try_arg(const Tensor& self, int64_t dim, bool keepdim, bool largest, Tensor& out) {
    return reduce(largest ? at::cuda::ReduceOp::Max : at::cuda::ReduceOp::Min, self, &dim, keepdim, nullptr, &out);
}

inline bool try_var(const Tensor& self, const int64_t* dim, bool unbiased, bool keepdim, Tensor& out) {
    if (!usable(self) || self.dim() == 0) return false;
    int64_t d = dim ? *dim : 0;
    if (!indexing::wrap_dim(self, d)) return false;
    const int64_t dof = (dim ? self.size(d) : self.numel()) - (unbiased ? 1 : 0);
    if (dof <= 0 || !reduce(at::cuda::ReduceOp::SquaredDeviation, self, dim, keepdim, &out, nullptr)) return false;
    out = mul_scalar(out, 1.0f / static_cast<float>(dof));
    return true;
}

inline bool try_activation_grad(const Tensor& x_, const Tensor& g_, const char* name, double p0, double p1, Tensor& out) {
    static const char* const names[] = {"relu", "leaky_relu", "elu", "selu", "mish", "hardtanh", "hardsigmoid", "hardswish",
                                        "gelu_tanh", "gelu", "softplus"};   // in the order of ActivationGrad
    if (!usable(x_, g_)) return false;
    for (int i = 0; i < 11; ++i) {
        if (std::string(names[i]) + "_backward" != name) continue;
        const c10::cuda::CUDAGuard guard(indexing::device_index(x_));
        const Tensor x = x_.contiguous(), g = g_.contiguous();
        out = empty_cuda(x.sizes(), x.dtype(), indexing::device_index(x));
        at::cuda::launch_activation_grad(static_cast<at::cuda::ActivationGrad>(i), x.data_ptr<float>(), g.data_ptr<float>(),
                                         out.mutable_data_ptr<float>(), x.numel(), static_cast<float>(p0), static_cast<float>(p1), nullptr);
        return true;
    }
    return false;
}

inline bool try_softmax(const Tensor& self, int64_t dim, bool log, Tensor& out) {
    using namespace indexing;
    if (!usable(self) || !wrap_dim(self, dim)) return false;
    const c10::cuda::CUDAGuard guard(device_index(self));
    const Tensor in = self.contiguous();
    const Lines l = lines_of(in, dim);
    Tensor result = empty_cuda(self.sizes(), self.dtype(), device_index(self));
    at::cuda::launch_softmax_lines(in.data_ptr<float>(), result.mutable_data_ptr<float>(), l.outer, l.len, l.inner, log, nullptr);
    out = result;
    return true;
}

// a (op) b with broadcasting, float32, any strides.
inline bool try_binary(const Tensor& a, const Tensor& b, at::cuda::BinaryOp op, double alpha, Tensor& out) {
    using namespace indexing;
    if (!usable(a) || !usable(b) || !same_device(a, b)) return false;
    std::vector<int64_t> shape = a.sizes().vec();
    if (!broadcast_to(shape, b)) return false;
    const bool compares = static_cast<int>(op) >= static_cast<int>(at::cuda::BinaryOp::Eq);
    Tensor result = empty_cuda(shape, compares ? c10::ScalarType::Bool : c10::ScalarType::Float, device_index(a));
    at::cuda::StridedLoop loop;
    if (!make_loop(shape, {result.strides().vec(), strides_as(a, shape), strides_as(b, shape)}, loop)) return false;
    const c10::cuda::CUDAGuard guard(device_index(a));
    at::cuda::launch_binary(loop, op, result.data_ptr(), a.data_ptr<float>(), b.data_ptr<float>(), static_cast<float>(alpha), nullptr);
    out = result;
    return true;
}

// self = self (op) b. A `b` that shares memory with self is read before self is written.
inline bool try_binary_(const Tensor& self, const Tensor& b_, at::cuda::BinaryOp op, double alpha) {
    using namespace indexing;
    if (!usable(self) || !usable(b_) || !same_device(self, b_)) return false;
    const Tensor b = overlap(self, b_) ? b_.clone() : b_;
    const std::vector<int64_t> shape = self.sizes().vec(), sb = strides_as(b, shape);
    at::cuda::StridedLoop loop;
    if (sb.size() != shape.size() || !make_loop(shape, {self.strides().vec(), self.strides().vec(), sb}, loop)) return false;
    const c10::cuda::CUDAGuard guard(device_index(self));
    at::cuda::launch_binary(loop, op, self.data_ptr(), self.data_ptr<float>(), b.data_ptr<float>(), static_cast<float>(alpha), nullptr);
    return true;
}

inline bool try_convert(const Tensor& self, c10::ScalarType to, Tensor& out) {
    using namespace indexing;
    if (!self.is_cuda()) return false;
    const Tensor in = self.contiguous();
    Tensor result = empty_cuda(self.sizes(), to, device_index(self));
    const c10::cuda::CUDAGuard guard(device_index(self));
    if (in.numel() > 0 && !at::cuda::launch_convert(result.data_ptr(), to, in.data_ptr(), in.dtype(), in.numel(), nullptr)) return false;
    out = result;
    return true;
}

// Every value of an integer tensor lies in [low, high).
inline bool values_in_range(const Tensor& index, int64_t low, int64_t high) {
    if (index.numel() == 0) return true;
    const c10::cuda::CUDAGuard guard(indexing::device_index(index));
    return indexing::index_in_range(index.dtype() == c10::ScalarType::Long ? index : index.to(c10::ScalarType::Long), low, high);
}

// 0 with probability p, else 1/(1-p); the seed comes from the default generator (manual_seed).
inline Tensor dropout_mask(c10::IntArrayRef sizes, double p, const Tensor& ref) {
    uint64_t seed;
    {
        auto& rng = at::Generator::getDefault();
        std::lock_guard<std::mutex> lock(rng.mutex());
        seed = (static_cast<uint64_t>(rng.engine()()) << 32) ^ static_cast<uint64_t>(rng.engine()());
    }
    const c10::cuda::CUDAGuard guard(indexing::device_index(ref));
    Tensor mask = empty_cuda(sizes, c10::ScalarType::Float, indexing::device_index(ref));
    if (mask.numel() > 0) at::cuda::launch_dropout_mask(mask.mutable_data_ptr<float>(), mask.numel(), p, seed, nullptr);
    return mask;
}

}  // namespace cuda_ops
}  // namespace at
