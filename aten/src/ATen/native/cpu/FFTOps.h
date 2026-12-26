#pragma once

#include "aten/src/ATen/OpsApi.h"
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
PT_OPS_API Tensor run(const Tensor& self, Form in_form, int64_t dim, int64_t n, int64_t n_out, bool inverse, bool complex_out);
PT_OPS_API int64_t data_dim(const Tensor& t, int64_t dim, bool pair);
PT_OPS_API bool is_pair(const Tensor& t);

} // namespace fft_detail
PT_OPS_API Tensor fft(const Tensor& self, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor ifft(const Tensor& self, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor rfft(const Tensor& self, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor irfft(const Tensor& self, int64_t n = -1, int64_t dim = -1);
PT_OPS_API Tensor fft2(const Tensor& self);
PT_OPS_API Tensor ifft2(const Tensor& self);
PT_OPS_API Tensor fftfreq(int64_t n, double d = 1.0, const TensorOptions& options = TensorOptions());
PT_OPS_API Tensor rfftfreq(int64_t n, double d = 1.0, const TensorOptions& options = TensorOptions());
PT_OPS_API Tensor fftshift(const Tensor& self, c10::IntArrayRef dims = {});
PT_OPS_API Tensor ifftshift(const Tensor& self, c10::IntArrayRef dims = {});

} // namespace native
} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/FFTOps-inl.h"
#endif
