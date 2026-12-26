#pragma once

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/cpu/StridedCopy.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include <numeric>
#include <algorithm>
#include <array>
#include <string>

// Threading via c10::ThreadPool — parallelism in hot_loops.cpp

#ifdef PT_USE_CUDA
#include "aten/src/ATen/cuda/CUDAOps.h"
#include "c10/cuda/CUDAAllocator.h"
#endif

namespace at {
namespace native {
PT_OPS_API Tensor view(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor reshape(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor flatten(const Tensor& self, int64_t start_dim = 0, int64_t end_dim = -1);
PT_OPS_API Tensor squeeze(const Tensor& self);
PT_OPS_API Tensor squeeze(const Tensor& self, int64_t dim);
PT_OPS_API Tensor unsqueeze(const Tensor& self, int64_t dim);
PT_OPS_API Tensor transpose(const Tensor& self, int64_t dim0, int64_t dim1);
PT_OPS_API Tensor t(const Tensor& self);
PT_OPS_API Tensor permute(const Tensor& self, c10::IntArrayRef dims);
PT_OPS_API Tensor expand(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor repeat(const Tensor& self, c10::IntArrayRef repeats);
PT_OPS_API Tensor contiguous(const Tensor& self);
PT_OPS_API Tensor contiguous(const Tensor& self, c10::MemoryFormat memory_format);
PT_OPS_API Tensor clone(const Tensor& self);
PT_OPS_API Tensor detach(const Tensor& self);
PT_OPS_API std::vector<Tensor> split(const Tensor& self, int64_t split_size, int64_t dim = 0);
PT_OPS_API std::vector<Tensor> chunk(const Tensor& self, int64_t chunks, int64_t dim = 0);
PT_OPS_API Tensor cat(const std::vector<Tensor>& tensors, int64_t dim = 0);
PT_OPS_API Tensor stack(const std::vector<Tensor>& tensors, int64_t dim = 0);
PT_OPS_API Tensor flip(const Tensor& self, c10::IntArrayRef dims);
PT_OPS_API Tensor roll(const Tensor& self, c10::IntArrayRef shifts, c10::IntArrayRef dims);
PT_OPS_API std::vector<Tensor> meshgrid(const std::vector<Tensor>& tensors, const std::string& indexing = "ij");
PT_OPS_API Tensor repeat_interleave(const Tensor& self, int64_t repeats, int64_t dim = 0);
PT_OPS_API std::tuple<Tensor, Tensor, Tensor> unique(
    const Tensor& self,
    bool sorted = true,
    bool return_inverse = false,
    bool return_counts = false
);
PT_OPS_API Tensor tril_indices(int64_t row, int64_t col, int64_t offset = 0);
PT_OPS_API Tensor triu_indices(int64_t row, int64_t col, int64_t offset = 0);
PT_OPS_API Tensor unfold_im2col(const Tensor& input,
                            std::array<int64_t, 2> kernel_size,
                            std::array<int64_t, 2> dilation = {1, 1},
                            std::array<int64_t, 2> padding = {0, 0},
                            std::array<int64_t, 2> stride = {1, 1});
PT_OPS_API Tensor fold_col2im(const Tensor& input,
                          std::array<int64_t, 2> output_size,
                          std::array<int64_t, 2> kernel_size,
                          std::array<int64_t, 2> dilation = {1, 1},
                          std::array<int64_t, 2> padding = {0, 0},
                          std::array<int64_t, 2> stride = {1, 1});

} // namespace native
} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/ShapeOps-inl.h"
#endif
