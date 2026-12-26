#pragma once

#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/FftLoops.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"
#include <cmath>
#include <vector>
#include <algorithm>

namespace at {
namespace native {

namespace fft_detail {

// self is [..., 2] unless in_form is Real; dim counts the dimensions without the pair.
inline Tensor run(const Tensor& self, Form in_form, int64_t dim, int64_t n, int64_t n_out, bool inverse, bool complex_out) {
    const Tensor x = (self.dtype() == c10::ScalarType::Double ? self : self.to(c10::ScalarType::Float)).contiguous();
    std::vector<int64_t> shape = x.sizes().vec();
    if (in_form != Form::Real) shape.pop_back();
    const int64_t n_in = shape[static_cast<size_t>(dim)];
    PT_CHECK_MSG(n >= 1, "fft: invalid number of data points (", n, ") specified");
    int64_t outer = 1, inner = 1;
    for (int64_t d = 0; d < static_cast<int64_t>(shape.size()); ++d) {
        if (d < dim) outer *= shape[static_cast<size_t>(d)];
        if (d > dim) inner *= shape[static_cast<size_t>(d)];
    }
    shape[static_cast<size_t>(dim)] = n_out;
    if (complex_out) shape.push_back(2);
    Tensor out = at::empty(shape, TensorOptions().dtype(x.dtype()));
    if (out.numel() == 0) return out;
    PT_DISPATCH_FLOATING_TYPES(x.dtype(), "fft", [&] {
        transform<scalar_t>(x.data_ptr<scalar_t>(), in_form, outer, n_in, inner, n, inverse,
                            out.mutable_data_ptr<scalar_t>(), n_out, complex_out);
    });
    return out;
}

// -1 is the last data dimension; other negative values count the dimensions of the tensor itself.
inline int64_t data_dim(const Tensor& t, int64_t dim, bool pair) {
    const int64_t data = t.dim() - (pair ? 1 : 0);
    if (dim == -1) dim = data - 1;
    else if (dim < 0) dim += t.dim();
    PT_CHECK_MSG(dim >= 0 && dim < data, "fft: dimension out of range");
    return dim;
}

inline bool is_pair(const Tensor& t) { return t.dim() >= 2 && t.size(-1) == 2; }

} // namespace fft_detail

// Complex numbers are pairs in the last dimension: [..., N, 2]. Any length n is transformed exactly;
// the input is cut or zero-padded to n.

// ============================================================================
// fft / ifft: complex to complex. A tensor whose last dimension is not 2 is taken as real.
// ============================================================================

inline Tensor fft(const Tensor& self, int64_t n = -1, int64_t dim = -1) {
    PT_HOST_FALLBACK(fft, self, n, dim);
    const bool pair = fft_detail::is_pair(self);
    dim = fft_detail::data_dim(self, dim, pair);
    if (n < 0) n = self.size(dim);
    return fft_detail::run(self, pair ? fft_detail::Form::Complex : fft_detail::Form::Real, dim, n, n, false, true);
}

inline Tensor ifft(const Tensor& self, int64_t n = -1, int64_t dim = -1) {
    PT_HOST_FALLBACK(ifft, self, n, dim);
    PT_CHECK_MSG(fft_detail::is_pair(self), "ifft requires complex input [..., 2]");
    dim = fft_detail::data_dim(self, dim, true);
    if (n < 0) n = self.size(dim);
    return fft_detail::run(self, fft_detail::Form::Complex, dim, n, n, true, true);
}

// ============================================================================
// rfft: real [..., N] -> [..., N/2+1, 2];  irfft: [..., N/2+1, 2] -> real [..., N]
// ============================================================================

inline Tensor rfft(const Tensor& self, int64_t n = -1, int64_t dim = -1) {
    PT_HOST_FALLBACK(rfft, self, n, dim);
    dim = fft_detail::data_dim(self, dim, false);
    if (n < 0) n = self.size(dim);
    return fft_detail::run(self, fft_detail::Form::Real, dim, n, n / 2 + 1, false, true);
}

inline Tensor irfft(const Tensor& self, int64_t n = -1, int64_t dim = -1) {
    PT_HOST_FALLBACK(irfft, self, n, dim);
    PT_CHECK_MSG(fft_detail::is_pair(self), "irfft requires complex input [..., 2]");
    dim = fft_detail::data_dim(self, dim, true);
    if (n < 0) n = 2 * (self.size(dim) - 1);
    return fft_detail::run(self, fft_detail::Form::Half, dim, n, n, true, false);
}

// ============================================================================
// fft2 / ifft2: the last two data dimensions of [..., H, W, 2] (fft2 also takes real [..., H, W])
// ============================================================================

inline Tensor fft2(const Tensor& self) {
    const bool pair = self.dim() >= 3 && self.size(-1) == 2;
    PT_CHECK_MSG(self.dim() >= 2, "fft2 requires at least two data dimensions");
    const Tensor x = pair ? self : at::native::stack({self, at::zeros_like(self)}, -1);
    return fft(fft(x, -1, -2), -1, -3);
}

inline Tensor ifft2(const Tensor& self) {
    return ifft(ifft(self, -1, -2), -1, -3);
}

// ============================================================================
// fftfreq / rfftfreq: frequency bins
// ============================================================================

inline Tensor fftfreq(int64_t n, double d = 1.0, const TensorOptions& options = TensorOptions()) {
    Tensor result = empty({n}, options);
    float* data = result.mutable_data_ptr<float>();

    double val = 1.0 / (n * d);
    for (int64_t i = 0; i < (n + 1) / 2; ++i) {
        data[i] = static_cast<float>(i * val);
    }
    for (int64_t i = (n + 1) / 2; i < n; ++i) {
        data[i] = static_cast<float>((i - n) * val);
    }

    return result;
}

inline Tensor rfftfreq(int64_t n, double d = 1.0, const TensorOptions& options = TensorOptions()) {
    int64_t out_n = n / 2 + 1;
    Tensor result = empty({out_n}, options);
    float* data = result.mutable_data_ptr<float>();

    double val = 1.0 / (n * d);
    for (int64_t i = 0; i < out_n; ++i) {
        data[i] = static_cast<float>(i * val);
    }

    return result;
}

// ============================================================================
// fftshift / ifftshift: shift zero-frequency to center
// ============================================================================

inline Tensor fftshift(const Tensor& self, c10::IntArrayRef dims = {}) {
    std::vector<int64_t> shift_dims;
    if (dims.empty()) {
        // All dims except last (complex dim)
        for (int64_t d = 0; d < self.dim() - 1; ++d) {
            shift_dims.push_back(d);
        }
    } else {
        shift_dims = dims.vec();
    }

    std::vector<int64_t> shifts;
    for (auto d : shift_dims) {
        int64_t actual_dim = d < 0 ? d + self.dim() : d;
        shifts.push_back(self.size(actual_dim) / 2);
    }

    return roll(self, shifts, shift_dims);
}

inline Tensor ifftshift(const Tensor& self, c10::IntArrayRef dims = {}) {
    std::vector<int64_t> shift_dims;
    if (dims.empty()) {
        for (int64_t d = 0; d < self.dim() - 1; ++d) {
            shift_dims.push_back(d);
        }
    } else {
        shift_dims = dims.vec();
    }

    std::vector<int64_t> shifts;
    for (auto d : shift_dims) {
        int64_t actual_dim = d < 0 ? d + self.dim() : d;
        shifts.push_back(-(self.size(actual_dim) / 2));
    }

    return roll(self, shifts, shift_dims);
}

} // namespace native
} // namespace at
