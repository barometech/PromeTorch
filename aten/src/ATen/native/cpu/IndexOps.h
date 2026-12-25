#pragma once

#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

namespace at {
namespace native {

// ============================================================================
// Select - Select a single index along a dimension
// ============================================================================

inline Tensor select(const Tensor& self, int64_t dim, int64_t index) {
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    int64_t dim_size = self.size(dim);
    if (index < 0) index += dim_size;
    PT_CHECK_MSG(index >= 0 && index < dim_size,
        "select: index ", index, " out of range for dimension ", dim, " with size ", dim_size);

    // Result has one fewer dimension
    std::vector<int64_t> new_sizes;
    std::vector<int64_t> new_strides;

    for (int64_t i = 0; i < ndim; ++i) {
        if (i != dim) {
            new_sizes.push_back(self.size(i));
            new_strides.push_back(self.stride(i));
        }
    }

    // Compute new storage offset
    int64_t new_offset = self.storage_offset() + index * self.stride(dim);

    auto impl = std::make_shared<c10::TensorImpl>(
        self.storage(),
        self.dtype(),
        new_sizes,
        new_strides,
        new_offset
    );

    if (self.requires_grad()) {
        impl->set_requires_grad(true);
    }

    return Tensor(std::move(impl));
}

// ============================================================================
// Narrow - Select a range along a dimension
// ============================================================================

inline Tensor narrow(const Tensor& self, int64_t dim, int64_t start, int64_t length) {
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    int64_t dim_size = self.size(dim);
    if (start < 0) start += dim_size;
    PT_CHECK_MSG(start >= 0 && start < dim_size,
        "narrow: start ", start, " out of range");
    // A02 / R14: `start + length` overflowed int64 for a huge length (UB) and could pass the
    // bound, producing a view far larger than the storage. Compare without adding.
    PT_CHECK_MSG(length >= 0 && length <= dim_size - start,
        "narrow: length ", length, " out of range");

    // Same dimensions, but size along dim is reduced
    std::vector<int64_t> new_sizes(self.sizes().begin(), self.sizes().end());
    new_sizes[dim] = length;

    // Strides remain the same
    std::vector<int64_t> new_strides(self.strides().begin(), self.strides().end());

    // Compute new storage offset
    int64_t new_offset = self.storage_offset() + start * self.stride(dim);

    auto impl = std::make_shared<c10::TensorImpl>(
        self.storage(),
        self.dtype(),
        new_sizes,
        new_strides,
        new_offset
    );

    if (self.requires_grad()) {
        impl->set_requires_grad(true);
    }

    return Tensor(std::move(impl));
}

// ============================================================================
// Slice - General slicing with step
// ============================================================================

inline Tensor slice(const Tensor& self, int64_t dim, int64_t start, int64_t end, int64_t step = 1) {
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(step > 0, "slice step must be positive");

    int64_t dim_size = self.size(dim);

    // Handle negative indices and clamp
    if (start < 0) start += dim_size;
    if (end < 0) end += dim_size;

    start = std::max(int64_t(0), std::min(start, dim_size));
    end = std::max(int64_t(0), std::min(end, dim_size));

    if (start >= end) {
        // Empty tensor
        std::vector<int64_t> new_sizes(self.sizes().begin(), self.sizes().end());
        new_sizes[dim] = 0;
        return empty(new_sizes, TensorOptions().dtype(self.dtype()).device(self.device()));
    }

    // A02 / R14: `end - start + step - 1` overflowed int64 for a huge step (UB; yielded size 0
    // instead of 1). end > start here, so this form cannot overflow.
    int64_t new_dim_size = (end - start - 1) / step + 1;

    std::vector<int64_t> new_sizes(self.sizes().begin(), self.sizes().end());
    new_sizes[dim] = new_dim_size;

    std::vector<int64_t> new_strides(self.strides().begin(), self.strides().end());
    // A single-element dim never uses its stride; avoid the stride*step overflow for huge steps.
    new_strides[dim] = (new_dim_size == 1) ? self.stride(dim) : self.stride(dim) * step;

    int64_t new_offset = self.storage_offset() + start * self.stride(dim);

    auto impl = std::make_shared<c10::TensorImpl>(
        self.storage(),
        self.dtype(),
        new_sizes,
        new_strides,
        new_offset
    );

    if (self.requires_grad()) {
        impl->set_requires_grad(true);
    }

    return Tensor(std::move(impl));
}

// ============================================================================
// Index operator [] - Select along first dimension
// ============================================================================

inline Tensor index(const Tensor& self, int64_t index) {
    return select(self, 0, index);
}

// ============================================================================
// Index Select - Select specific indices along a dimension
// ============================================================================

inline Tensor index_select(const Tensor& self, int64_t dim, const Tensor& index) {
    PT_HOST_FALLBACK(index_select, self, dim, index);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dim() == 1, "index_select: index must be 1D");
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "index_select: index must be LongTensor");

    // Force contiguous input — the general stride walk below is already a full
    // multi-dim index composition, so making self contiguous costs one copy but
    // guarantees correctness for any stride pattern (views, transposes, slices).
    const Tensor self_c = self.is_contiguous() ? self : self.contiguous();

    int64_t num_indices = index.size(0);

    // Result shape: same as self but with dim size replaced by num_indices
    std::vector<int64_t> result_shape(self_c.sizes().begin(), self_c.sizes().end());
    result_shape[dim] = num_indices;

    Tensor result = empty(result_shape, TensorOptions().dtype(self_c.dtype()).device(self_c.device()));

    // A02: idx_data[idx] is read linearly — a strided/expanded 1-D index was read in physical
    // order (silently wrong; past the storage for a zero-stride index). Use a contiguous copy.
    const Tensor index_c = index.is_contiguous() ? index : index.contiguous();
    const int64_t* idx_data = index_c.data_ptr<int64_t>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), "index_select", [&] {
        const scalar_t* src = self_c.data_ptr<scalar_t>();
        scalar_t* dst = result.mutable_data_ptr<scalar_t>();

        int64_t outer_size = 1;
        for (int64_t i = 0; i < dim; ++i) outer_size *= self_c.size(i);
        int64_t inner_size = 1;
        for (int64_t i = dim + 1; i < ndim; ++i) inner_size *= self_c.size(i);

        const int64_t src_dim_stride = self_c.stride(dim);
        const int64_t dst_dim_stride = result.stride(dim);

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            // Decompose outer linear index into per-dim offsets honoring strides.
            int64_t src_outer_off = 0, dst_outer_off = 0;
            {
                int64_t t = outer;
                for (int64_t d = dim - 1; d >= 0; --d) {
                    src_outer_off += (t % self_c.size(d)) * self_c.stride(d);
                    dst_outer_off += (t % result.size(d)) * result.stride(d);
                    t /= self_c.size(d);
                }
            }
            for (int64_t idx = 0; idx < num_indices; ++idx) {
                int64_t src_idx = idx_data[idx];
                PT_CHECK_MSG(src_idx >= 0 && src_idx < self_c.size(dim),
                    "index_select: index out of bounds");
                // Inner dims: walk inner linear index → proper stride offset.
                for (int64_t inner = 0; inner < inner_size; ++inner) {
                    int64_t src_inner_off = 0, dst_inner_off = 0;
                    int64_t t = inner;
                    for (int64_t d = ndim - 1; d > dim; --d) {
                        src_inner_off += (t % self_c.size(d)) * self_c.stride(d);
                        dst_inner_off += (t % result.size(d)) * result.stride(d);
                        t /= self_c.size(d);
                    }
                    int64_t src_offset = src_outer_off + src_idx * src_dim_stride + src_inner_off;
                    int64_t dst_offset = dst_outer_off + idx * dst_dim_stride + dst_inner_off;
                    dst[dst_offset] = src[src_offset];
                }
            }
        }
    });

    return result;
}

// ============================================================================
// Masked Select - Select elements where mask is true
// ============================================================================

inline Tensor masked_select(const Tensor& self, const Tensor& mask) {
    PT_HOST_FALLBACK(masked_select, self, mask);
    PT_CHECK_MSG(mask.dtype() == c10::ScalarType::Bool,
        "masked_select: mask must be BoolTensor");
    // A02 fix: PyTorch broadcasts self and mask. The kernel used to iterate over mask.numel()
    // and read self linearly (src[i]): a mask with more elements than self read past self's
    // storage (OOB read), one with fewer silently dropped elements. Broadcast both to the
    // common shape (non-broadcastable shapes raise from broadcast_shapes).
    const std::vector<int64_t> shape = detail::broadcast_shapes(self.sizes(), mask.sizes());
    const c10::IntArrayRef shape_ref(shape);
    Tensor self_c = (self.sizes() == shape_ref && self.is_contiguous())
                        ? self : self.expand(shape_ref).contiguous();

    // Materialize the (possibly broadcast / strided) Bool mask with a stride walk — contiguous()
    // has no Bool kernel.
    int64_t n = 1;
    for (int64_t s : shape) n *= s;
    std::vector<uint8_t> mask_flat(static_cast<size_t>(n));
    const bool* mask_src = mask.data_ptr<bool>();
    int64_t count = 0;
    for (int64_t i = 0; i < n; ++i) {
        const bool m = mask_src[detail::broadcast_index(i, shape_ref, mask.sizes(), mask.strides())];
        mask_flat[static_cast<size_t>(i)] = m ? 1 : 0;
        if (m) ++count;
    }
    const uint8_t* mask_data = mask_flat.data();

    Tensor result = empty({count}, TensorOptions().dtype(self.dtype()).device(self.device()));

    if (count == 0) {
        return result;
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), "masked_select", [&] {
        const scalar_t* src = self_c.data_ptr<scalar_t>();
        scalar_t* dst = result.mutable_data_ptr<scalar_t>();

        int64_t dst_idx = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (mask_data[i]) {
                dst[dst_idx++] = src[i];
            }
        }
    });

    return result;
}

// ============================================================================
// Masked Fill - Fill elements where mask is true
// ============================================================================

inline Tensor& masked_fill_(Tensor& self, const Tensor& mask, Scalar value) {
    PT_HOST_FALLBACK_INPLACE(masked_fill_, self, mask, value);
    PT_CHECK_MSG(mask.dtype() == c10::ScalarType::Bool,
        "masked_fill_: mask must be BoolTensor");
    PT_CHECK_MSG(self.sizes() == mask.sizes(),
        "masked_fill_: mask and tensor must have same shape");

    // Ensure contiguous for sequential data[i] access
    Tensor mask_c = mask.is_contiguous() ? mask : mask.contiguous();
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    const bool* mask_data = mask_c.data_ptr<bool>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), "masked_fill_", [&] {
        scalar_t* data = self_c.mutable_data_ptr<scalar_t>();
        scalar_t fill_val = value.to<scalar_t>();
        int64_t n = self_c.numel();

        for (int64_t i = 0; i < n; ++i) {
            if (mask_data[i]) {
                data[i] = fill_val;
            }
        }
    });

    if (!self.is_contiguous()) {
        self.copy_(self_c);
    }

    return self;
}

inline Tensor masked_fill(const Tensor& self, const Tensor& mask, Scalar value) {
    Tensor result = self.clone();
    masked_fill_(result, mask, value);
    return result;
}

// ============================================================================
// Where - Conditional selection
// ============================================================================

inline Tensor where(const Tensor& condition, const Tensor& self, const Tensor& other) {
    PT_HOST_FALLBACK(where, condition, self, other);
    PT_CHECK_MSG(condition.dtype() == c10::ScalarType::Bool,
        "where: condition must be BoolTensor");

    // Broadcasting
    auto result_shape = detail::broadcast_shapes(
        detail::broadcast_shapes(condition.sizes(), self.sizes()),
        other.sizes()
    );

    c10::ScalarType result_dtype = c10::promoteTypes(self.dtype(), other.dtype());
    Tensor result = empty(result_shape, TensorOptions().dtype(result_dtype).device(self.device()));

    // A02 fix: the kernel reads self/other as `result_dtype`. When self or other has a
    // different (narrower) dtype than the promoted result — e.g. Float + Double — reading a
    // Float buffer through a double* both produced garbage AND read past the buffer
    // (heap-buffer-overflow). Cast each operand to the result dtype first (a no-op when the
    // dtype already matches), matching PyTorch type-promotion. .to() preserves sizes, so the
    // broadcast stride-walk below stays valid.
    Tensor self_p  = (self.dtype()  == result_dtype) ? self  : self.to(result_dtype);
    Tensor other_p = (other.dtype() == result_dtype) ? other : other.to(result_dtype);

    const bool* cond_data = condition.data_ptr<bool>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(result_dtype, "where", [&] {
        const scalar_t* self_data = self_p.data_ptr<scalar_t>();
        const scalar_t* other_data = other_p.data_ptr<scalar_t>();
        scalar_t* out = result.mutable_data_ptr<scalar_t>();

        int64_t n = result.numel();

        // Fast path: all three inputs same shape AND all contiguous → linear indexing.
        // The previous check only compared shapes and silently miscomputed when any input
        // was a non-contig view (transpose / slice).
        const bool same_shape = (condition.sizes() == self_p.sizes() && self_p.sizes() == other_p.sizes());
        const bool all_contig = condition.is_contiguous() && self_p.is_contiguous() && other_p.is_contiguous();
        if (same_shape && all_contig) {
            for (int64_t i = 0; i < n; ++i) {
                out[i] = cond_data[i] ? self_data[i] : other_data[i];
            }
        } else {
            // Broadcasting / non-contiguous case: resolve each element via stride walk.
            for (int64_t i = 0; i < n; ++i) {
                int64_t cond_idx = detail::broadcast_index(i, result.sizes(), condition.sizes(), condition.strides());
                int64_t self_idx = detail::broadcast_index(i, result.sizes(), self_p.sizes(), self_p.strides());
                int64_t other_idx = detail::broadcast_index(i, result.sizes(), other_p.sizes(), other_p.strides());
                out[i] = cond_data[cond_idx] ? self_data[self_idx] : other_data[other_idx];
            }
        }
    });

    return result;
}

// ============================================================================
// Nonzero - Return indices of nonzero elements
// ============================================================================

inline Tensor nonzero(const Tensor& self) {
    PT_HOST_FALLBACK(nonzero, self);
    // Ensure contiguous for sequential data[i] access
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();

    // First count nonzero elements
    int64_t count = 0;

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), "nonzero_count", [&] {
        const scalar_t* data = self_c.data_ptr<scalar_t>();
        int64_t n = self_c.numel();

        for (int64_t i = 0; i < n; ++i) {
            if (data[i] != static_cast<scalar_t>(0)) {
                ++count;
            }
        }
    });

    int64_t ndim = self.dim();
    Tensor result = empty({count, ndim}, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    if (count == 0) {
        return result;
    }

    int64_t* out = result.mutable_data_ptr<int64_t>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), "nonzero", [&] {
        const scalar_t* data = self_c.data_ptr<scalar_t>();
        int64_t n = self_c.numel();
        int64_t out_idx = 0;

        for (int64_t i = 0; i < n; ++i) {
            if (data[i] != static_cast<scalar_t>(0)) {
                // Convert linear index to multi-dimensional
                int64_t remaining = i;
                for (int64_t d = ndim - 1; d >= 0; --d) {
                    out[out_idx * ndim + d] = remaining % self_c.size(d);
                    remaining /= self_c.size(d);
                }
                ++out_idx;
            }
        }
    });

    return result;
}

// ============================================================================
// Gather - Gather values along an axis
// ============================================================================

inline Tensor gather(const Tensor& self, int64_t dim, const Tensor& index) {
    PT_HOST_FALLBACK(gather, self, dim, index);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "gather: index must be LongTensor");
    PT_CHECK_MSG(index.dim() == ndim,
        "gather: index must have same number of dimensions as input");
    // A02 fix: without this bound, coords along non-gather dims (taken from index.size(d))
    // index into self via self.stride(d) and read past self's storage (OOB read).
    for (int64_t d = 0; d < ndim; ++d) {
        if (d != dim) {
            PT_CHECK_MSG(index.size(d) <= self.size(d),
                "gather: index.size(", d, ")=", index.size(d),
                " exceeds self.size(", d, ")=", self.size(d));
        }
    }

    Tensor result = empty(index.sizes(), TensorOptions().dtype(self.dtype()).device(self.device()));

    // A02 fix: idx_data[i] is read linearly, so a non-contiguous index view was read in
    // physical order (silent wrong). Materialize a contiguous index.
    const Tensor index_c = index.is_contiguous() ? index : index.contiguous();
    const int64_t* idx_data = index_c.data_ptr<int64_t>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "gather", [&] {
        const scalar_t* src = self.data_ptr<scalar_t>();
        scalar_t* dst = result.mutable_data_ptr<scalar_t>();

        int64_t n = index.numel();

        for (int64_t i = 0; i < n; ++i) {
            // Convert linear index to multi-dimensional for index tensor
            int64_t remaining = i;
            std::vector<int64_t> idx_coords(ndim);

            for (int64_t d = ndim - 1; d >= 0; --d) {
                idx_coords[d] = remaining % index.size(d);
                remaining /= index.size(d);
            }

            // Get the index value for gather dimension
            int64_t gather_idx = idx_data[i];
            PT_CHECK_MSG(gather_idx >= 0 && gather_idx < self.size(dim),
                "gather: index out of bounds");

            // Compute source index
            int64_t src_idx = 0;
            for (int64_t d = 0; d < ndim; ++d) {
                int64_t coord = (d == dim) ? gather_idx : idx_coords[d];
                src_idx += coord * self.stride(d);
            }

            dst[i] = src[src_idx];
        }
    });

    return result;
}

// ============================================================================
// Scatter - Scatter values along an axis
// ============================================================================

// A02 fix: shared operand validation for the scatter family. Without it the loops below
//   * write dst_idx = sum(coord * self.stride(d)) where coord (for d != dim) is taken from
//     index.size(d): if index.size(d) > self.size(d) this writes past self (OOB WRITE,
//     reachable from IndexBackward), and
//   * read src_data[i]/idx_data[i] linearly for i in [0, index.numel()): if src is smaller
//     than index, or index/src are non-contiguous views, this reads out of range / in the
//     wrong physical order.
// Returns a contiguous index (read linearly). `src` is read at the SAME coordinates as the index
// element (PyTorch semantics: self[index[i][j]][j] = src[i][j] for dim 0), via src's strides —
// so a src larger than index, or a non-contiguous src, is read correctly. (An earlier revision
// of this fix still read src linearly, which is silently wrong when src is larger than index
// with a different shape: scatter_(0, idx[2,2], src[4,4]) must take src[1][0], not src[0][2].)
inline void check_and_prepare_scatter(const char* op, const Tensor& self, int64_t dim,
                                      const Tensor& index, const Tensor& src,
                                      Tensor& index_c) {
    PT_CHECK_MSG(src.dtype() == self.dtype(), op, ": src dtype must match self dtype");
    PT_CHECK_MSG(index.dim() == self.dim(), op, ": index must have the same ndim as self");
    PT_CHECK_MSG(src.dim() == self.dim(), op, ": src must have the same ndim as self");
    for (int64_t d = 0; d < self.dim(); ++d) {
        if (d != dim) {
            PT_CHECK_MSG(index.size(d) <= self.size(d),
                op, ": index.size(", d, ")=", index.size(d),
                " exceeds self.size(", d, ")=", self.size(d));
        }
        PT_CHECK_MSG(index.size(d) <= src.size(d),
            op, ": index.size(", d, ")=", index.size(d),
            " exceeds src.size(", d, ")=", src.size(d));
    }
    index_c = index.is_contiguous() ? index : index.contiguous();
}

// Offset of the src element that corresponds to index coordinates `coords`.
inline int64_t scatter_src_offset(const std::vector<int64_t>& coords, const Tensor& src) {
    int64_t off = 0;
    for (size_t d = 0; d < coords.size(); ++d) off += coords[d] * src.stride(static_cast<int64_t>(d));
    return off;
}

inline Tensor& scatter_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    PT_HOST_FALLBACK_INPLACE(scatter_, self, dim, index, src);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "scatter_: index must be LongTensor");

    Tensor index_cc;
    check_and_prepare_scatter("scatter_", self, dim, index, src, index_cc);
    const int64_t* idx_data = index_cc.data_ptr<int64_t>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "scatter_", [&] {
        scalar_t* dst = self.mutable_data_ptr<scalar_t>();
        const scalar_t* src_data = src.data_ptr<scalar_t>();

        int64_t n = index.numel();

        for (int64_t i = 0; i < n; ++i) {
            int64_t remaining = i;
            std::vector<int64_t> idx_coords(ndim);

            for (int64_t d = ndim - 1; d >= 0; --d) {
                idx_coords[d] = remaining % index.size(d);
                remaining /= index.size(d);
            }

            int64_t scatter_idx = idx_data[i];
            PT_CHECK_MSG(scatter_idx >= 0 && scatter_idx < self.size(dim),
                "scatter_: index out of bounds");

            int64_t dst_idx = 0;
            for (int64_t d = 0; d < ndim; ++d) {
                int64_t coord = (d == dim) ? scatter_idx : idx_coords[d];
                dst_idx += coord * self.stride(d);
            }

            dst[dst_idx] = src_data[scatter_src_offset(idx_coords, src)];
        }
    });

    return self;
}

inline Tensor scatter(const Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    Tensor result = self.clone();
    scatter_(result, dim, index, src);
    return result;
}

// ============================================================================
// Scatter Add - Scatter values with addition (needed for index backward)
// ============================================================================

inline Tensor& scatter_add_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& src) {
    PT_HOST_FALLBACK_INPLACE(scatter_add_, self, dim, index, src);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "scatter_add_: index must be LongTensor");

    Tensor index_cc;
    check_and_prepare_scatter("scatter_add_", self, dim, index, src, index_cc);
    const int64_t* idx_data = index_cc.data_ptr<int64_t>();

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "scatter_add_", [&] {
        scalar_t* dst = self.mutable_data_ptr<scalar_t>();
        const scalar_t* src_data = src.data_ptr<scalar_t>();

        int64_t n = index.numel();

        for (int64_t i = 0; i < n; ++i) {
            int64_t remaining = i;
            std::vector<int64_t> idx_coords(ndim);

            for (int64_t d = ndim - 1; d >= 0; --d) {
                idx_coords[d] = remaining % index.size(d);
                remaining /= index.size(d);
            }

            int64_t scatter_idx = idx_data[i];
            PT_CHECK_MSG(scatter_idx >= 0 && scatter_idx < self.size(dim),
                "scatter_add_: index out of bounds");

            int64_t dst_idx = 0;
            for (int64_t d = 0; d < ndim; ++d) {
                int64_t coord = (d == dim) ? scatter_idx : idx_coords[d];
                dst_idx += coord * self.stride(d);
            }

            dst[dst_idx] += src_data[scatter_src_offset(idx_coords, src)];
        }
    });

    return self;
}

// ============================================================================
// Index with Tensor (fancy indexing) — self[LongTensor] along dim 0
// ============================================================================

inline Tensor index_with_tensor(const Tensor& self, int64_t dim, const Tensor& index) {
    PT_HOST_FALLBACK(index_with_tensor, self, dim, index);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "index_with_tensor: index must be LongTensor");

    // index can be any shape — output replaces dim with index.sizes()
    auto idx_sizes = index.sizes().vec();
    int64_t idx_numel = index.numel();
    // A02: read the index through a contiguous copy (linear read of a strided index was wrong).
    const Tensor index_c = index.is_contiguous() ? index : index.contiguous();
    const int64_t* idx_data = index_c.data_ptr<int64_t>();

    // Build result shape: self.sizes[:dim] + index.sizes + self.sizes[dim+1:]
    std::vector<int64_t> result_sizes;
    for (int64_t d = 0; d < dim; ++d) result_sizes.push_back(self.size(d));
    for (auto s : idx_sizes) result_sizes.push_back(s);
    for (int64_t d = dim + 1; d < ndim; ++d) result_sizes.push_back(self.size(d));

    Tensor result = empty(result_sizes, TensorOptions().dtype(self.dtype()).device(self.device()));

    // Inner size = product of dims after dim
    int64_t inner_size = 1;
    for (int64_t d = dim + 1; d < ndim; ++d) inner_size *= self.size(d);

    // Outer size = product of dims before dim
    int64_t outer_size = 1;
    for (int64_t d = 0; d < dim; ++d) outer_size *= self.size(d);

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "index_with_tensor", [&] {
        Tensor self_c = self.contiguous();
        const scalar_t* src = self_c.data_ptr<scalar_t>();
        scalar_t* dst = result.mutable_data_ptr<scalar_t>();

        int64_t src_dim_size = self.size(dim);
        int64_t src_dim_stride = inner_size; // contiguous stride along dim

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            for (int64_t ii = 0; ii < idx_numel; ++ii) {
                int64_t src_idx = idx_data[ii];
                if (src_idx < 0) src_idx += src_dim_size;
                PT_CHECK_MSG(src_idx >= 0 && src_idx < src_dim_size,
                    "index_with_tensor: index out of bounds");

                if (inner_size == 0) continue;   // A02: empty rows -> null data pointers
                const scalar_t* src_slice = src + outer * src_dim_size * inner_size + src_idx * inner_size;
                scalar_t* dst_slice = dst + outer * idx_numel * inner_size + ii * inner_size;

                std::memcpy(dst_slice, src_slice, inner_size * sizeof(scalar_t));
            }
        }
    });

    return result;
}

// ============================================================================
// Index Put — self[LongTensor] = values along dim 0
// ============================================================================

inline Tensor& index_put_(Tensor& self, int64_t dim, const Tensor& index, const Tensor& values) {
    PT_HOST_FALLBACK_INPLACE(index_put_, self, dim, index, values);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "index_put_: index must be LongTensor");
    // A02 fix: dst offsets are computed as outer*S*inner + dst_idx*inner assuming a
    // contiguous self; a non-contiguous self would corrupt neighbouring storage (OOB write).
    PT_CHECK_MSG(self.is_contiguous(), "index_put_: self must be contiguous");
    PT_CHECK_MSG(values.dtype() == self.dtype(),
        "index_put_: values dtype must match self dtype");

    int64_t idx_numel = index.numel();
    // A02 fix: idx_data[ii] is read linearly; materialize a contiguous index.
    const Tensor index_c = index.is_contiguous() ? index : index.contiguous();
    const int64_t* idx_data = index_c.data_ptr<int64_t>();

    int64_t inner_size = 1;
    for (int64_t d = dim + 1; d < ndim; ++d) inner_size *= self.size(d);

    int64_t outer_size = 1;
    for (int64_t d = 0; d < dim; ++d) outer_size *= self.size(d);

    // A02 fix: the loop reads values as outer*idx_numel*inner contiguous elements; without
    // this bound a too-small values tensor is read out of range (OOB read / heap disclosure).
    PT_CHECK_MSG(values.numel() >= outer_size * idx_numel * inner_size,
        "index_put_: values has ", values.numel(), " elements, need at least ",
        outer_size * idx_numel * inner_size);

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "index_put_", [&] {
        scalar_t* dst = self.mutable_data_ptr<scalar_t>();
        Tensor vals_c = values.contiguous();
        const scalar_t* src = vals_c.data_ptr<scalar_t>();

        int64_t src_dim_size = self.size(dim);

        for (int64_t outer = 0; outer < outer_size; ++outer) {
            for (int64_t ii = 0; ii < idx_numel; ++ii) {
                int64_t dst_idx = idx_data[ii];
                if (dst_idx < 0) dst_idx += src_dim_size;
                PT_CHECK_MSG(dst_idx >= 0 && dst_idx < src_dim_size,
                    "index_put_: index out of bounds");

                if (inner_size == 0) continue;   // A02: empty rows -> null data pointers
                scalar_t* dst_slice = dst + outer * src_dim_size * inner_size + dst_idx * inner_size;
                const scalar_t* src_slice = src + outer * idx_numel * inner_size + ii * inner_size;

                std::memcpy(dst_slice, src_slice, inner_size * sizeof(scalar_t));
            }
        }
    });

    return self;
}

// ============================================================================
// Boolean Index — self[BoolTensor] -> 1D result
// ============================================================================

inline Tensor boolean_index(const Tensor& self, const Tensor& mask) {
    PT_HOST_FALLBACK(boolean_index, self, mask);
    PT_CHECK_MSG(mask.dtype() == c10::ScalarType::Bool,
        "boolean_index: mask must be BoolTensor");
    PT_CHECK_MSG(mask.dim() <= self.dim(), "boolean_index: mask has more dims than self");
    for (int64_t d = 0; d < mask.dim(); ++d) {
        PT_CHECK_MSG(mask.size(d) == self.size(d),
            "boolean_index: mask shape must match self's leading dims (dim ", d, ")");
    }
    if (mask.dim() == self.dim()) {
        return masked_select(self, mask);           // full-shape mask: flat result
    }
    // A02 fix: x[mask] with a mask over the LEADING dims selects whole sub-tensors (PyTorch:
    // x[4,3][mask[4]] -> [k,3]). The old code ran a flat masked_select, returning k scalars
    // taken from the first mask.numel() elements of x (silently wrong).
    int64_t lead = 1;
    for (int64_t d = 0; d < mask.dim(); ++d) lead *= self.size(d);
    int64_t inner = 1;
    std::vector<int64_t> out_shape{0};
    for (int64_t d = mask.dim(); d < self.dim(); ++d) { inner *= self.size(d); out_shape.push_back(self.size(d)); }
    std::vector<int64_t> picked;
    const bool* m = mask.data_ptr<bool>();
    for (int64_t i = 0; i < lead; ++i) {
        if (m[detail::broadcast_index(i, mask.sizes(), mask.sizes(), mask.strides())]) picked.push_back(i);
    }
    out_shape[0] = static_cast<int64_t>(picked.size());
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    Tensor result = empty(out_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    const size_t es = c10::elementSize(self.dtype());
    const char* src = static_cast<const char*>(self_c.data_ptr());
    char* dst = static_cast<char*>(result.mutable_data_ptr());
    for (size_t k = 0; inner > 0 && k < picked.size(); ++k) {   // inner == 0: null data pointers
        std::memcpy(dst + k * inner * es, src + picked[k] * inner * es, static_cast<size_t>(inner) * es);
    }
    return result;
}

// ============================================================================
// Boolean Index Put — self[BoolTensor] = values
// ============================================================================

inline Tensor& boolean_index_put_(Tensor& self, const Tensor& mask, const Tensor& values) {
    PT_HOST_FALLBACK_INPLACE(boolean_index_put_, self, mask, values);
    PT_CHECK_MSG(mask.dtype() == c10::ScalarType::Bool,
        "boolean_index_put_: mask must be BoolTensor");
    PT_CHECK_MSG(self.sizes() == mask.sizes(),
        "boolean_index_put_: mask and tensor must have same shape");
    PT_CHECK_MSG(values.dtype() == self.dtype(),
        "boolean_index_put_: values dtype must match self dtype");

    // A02 fix: dst[i]/mask_data[i] are read linearly, so a non-contiguous self/mask was
    // written/read in physical order (silent wrong). Operate on contiguous buffers and
    // copy back into a non-contiguous self.
    Tensor mask_c = mask.is_contiguous() ? mask : mask.contiguous();
    Tensor self_c = self.is_contiguous() ? self : self.contiguous();
    Tensor vals_c = values.is_contiguous() ? values : values.contiguous();
    const bool* mask_data = mask_c.data_ptr<bool>();

    // A02 fix: count selected slots and require values to supply at least that many, else
    // src[src_idx++] reads past values (OOB read / heap disclosure).
    int64_t need = 0;
    for (int64_t i = 0, n = mask_c.numel(); i < n; ++i) if (mask_data[i]) ++need;
    PT_CHECK_MSG(vals_c.numel() >= need,
        "boolean_index_put_: values has ", vals_c.numel(), " elements, need at least ", need);

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self_c.dtype(), "boolean_index_put_", [&] {
        scalar_t* dst = self_c.mutable_data_ptr<scalar_t>();
        const scalar_t* src = vals_c.data_ptr<scalar_t>();
        int64_t n = self_c.numel();
        int64_t src_idx = 0;

        for (int64_t i = 0; i < n; ++i) {
            if (mask_data[i]) {
                dst[i] = src[src_idx++];
            }
        }
    });

    if (!self.is_contiguous()) self.copy_(self_c);
    return self;
}

// ============================================================================
// Scatter Reduce — scatter with reduction (sum, mean, amax, amin, prod)
// ============================================================================

inline Tensor& scatter_reduce_(Tensor& self, int64_t dim, const Tensor& index,
                                const Tensor& src, const std::string& reduce) {
    PT_HOST_FALLBACK_INPLACE(scatter_reduce_, self, dim, index, src, reduce);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK_MSG(index.dtype() == c10::ScalarType::Long,
        "scatter_reduce_: index must be LongTensor");
    // A02 fix: reject unknown reduce mode instead of silently doing nothing.
    PT_CHECK_MSG(reduce == "sum" || reduce == "add" || reduce == "prod" ||
                 reduce == "amax" || reduce == "amin" || reduce == "mean",
        "scatter_reduce_: unsupported reduce '", reduce, "'");

    Tensor index_cc;
    check_and_prepare_scatter("scatter_reduce_", self, dim, index, src, index_cc);
    const int64_t* idx_data = index_cc.data_ptr<int64_t>();

    // For "mean" we track counts in a buffer indexed by the SAME strided dst_idx as self.
    // A02 fix: that buffer must have self's strides, else a non-contiguous self makes dst_idx
    // run past a contiguous counts buffer (OOB) and the final divide walks the wrong slots.
    PT_CHECK_MSG(reduce != "mean" || self.is_contiguous(),
        "scatter_reduce_: reduce='mean' requires a contiguous self");
    Tensor counts;
    if (reduce == "mean") {
        counts = at::zeros(self.sizes(), TensorOptions().dtype(c10::ScalarType::Long));
    }

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "scatter_reduce_", [&] {
        scalar_t* dst = self.mutable_data_ptr<scalar_t>();
        const scalar_t* src_data = src.data_ptr<scalar_t>();
        int64_t* cnt_data = (reduce == "mean") ? counts.mutable_data_ptr<int64_t>() : nullptr;

        int64_t n = index.numel();

        for (int64_t i = 0; i < n; ++i) {
            int64_t remaining = i;
            std::vector<int64_t> idx_coords(ndim);

            for (int64_t d = ndim - 1; d >= 0; --d) {
                idx_coords[d] = remaining % index.size(d);
                remaining /= index.size(d);
            }

            int64_t scatter_idx = idx_data[i];
            PT_CHECK_MSG(scatter_idx >= 0 && scatter_idx < self.size(dim),
                "scatter_reduce_: index out of bounds");

            int64_t dst_idx = 0;
            for (int64_t d = 0; d < ndim; ++d) {
                int64_t coord = (d == dim) ? scatter_idx : idx_coords[d];
                dst_idx += coord * self.stride(d);
            }

            scalar_t val = src_data[scatter_src_offset(idx_coords, src)];

            if (reduce == "sum" || reduce == "add") {
                dst[dst_idx] += val;
            } else if (reduce == "prod") {
                dst[dst_idx] *= val;
            } else if (reduce == "amax") {
                dst[dst_idx] = std::max(dst[dst_idx], val);
            } else if (reduce == "amin") {
                dst[dst_idx] = std::min(dst[dst_idx], val);
            } else if (reduce == "mean") {
                dst[dst_idx] += val;
                cnt_data[dst_idx] += 1;
            }
        }

        // For mean, divide by counts.
        // A02 fix: PyTorch's default include_self=True averages the original self value
        // together with the scattered values: (self + sum) / (1 + count). Dividing by count
        // alone returned (10 + 1 + 1) / 2 = 6 instead of 4 for self=10, src=[1,1].
        if (reduce == "mean") {
            int64_t total = self.numel();
            for (int64_t j = 0; j < total; ++j) {
                if (cnt_data[j] > 0) {
                    dst[j] /= static_cast<scalar_t>(cnt_data[j] + 1);
                }
            }
        }
    });

    return self;
}

// ============================================================================
// Search Sorted — binary search on sorted sequence
// ============================================================================

inline Tensor searchsorted(const Tensor& sorted_sequence, const Tensor& values, bool right = false) {
    PT_HOST_FALLBACK(searchsorted, sorted_sequence, values, right);
    PT_CHECK_MSG(sorted_sequence.dim() == 1, "searchsorted: sorted_sequence must be 1D");

    Tensor result = at::empty(values.sizes(), TensorOptions().dtype(c10::ScalarType::Long));

    // A02: values were read through the boundaries' scalar_t (Float values under Double
    // boundaries: 2x out-of-bounds read + garbage). PyTorch 2.6 compares in the common dtype.
    const c10::ScalarType ct = c10::promoteTypes(sorted_sequence.dtype(), values.dtype());
    Tensor seq = sorted_sequence.dtype() == ct ? sorted_sequence.contiguous() : sorted_sequence.to(ct);
    Tensor vals = values.dtype() == ct ? values.contiguous() : values.to(ct);

    PT_DISPATCH_FLOATING_TYPES(ct, "searchsorted", [&] {
        const scalar_t* seq_data = seq.data_ptr<scalar_t>();
        const scalar_t* val_data = vals.data_ptr<scalar_t>();
        int64_t* out_data = result.mutable_data_ptr<int64_t>();
        int64_t seq_len = sorted_sequence.size(0);
        int64_t n = values.numel();

        for (int64_t i = 0; i < n; ++i) {
            scalar_t v = val_data[i];
            int64_t lo = 0, hi = seq_len;

            while (lo < hi) {
                int64_t mid = lo + (hi - lo) / 2;
                if (right ? (seq_data[mid] <= v) : (seq_data[mid] < v)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            out_data[i] = lo;
        }
    });

    return result;
}

} // namespace native
} // namespace at
