#pragma once
// ============================================================================
// FastOps.h -- Zero-overhead float32 fast paths for Elbrus E8C2
// ============================================================================
// These functions skip ALL runtime dispatch:
//   - No PT_DISPATCH_ALL_TYPES / PT_DISPATCH_FLOATING_TYPES switch
//   - No dtype check (caller guarantees float32)
//   - No contiguous check (caller guarantees contiguous)
//   - No device check (caller guarantees CPU)
//
// On Elbrus VLIW, eliminating dispatch overhead matters because:
//   1. Branch mispredictions stall the wide VLIW pipeline
//   2. Switch statements prevent LCC from scheduling VLIW bundles
//   3. For small tensors (batch=32, hidden=128), dispatch = 50% of op time
//
// All functions are inline so LCC can fold them into the caller's VLIW schedule.
// On x86, the compiler can similarly inline and eliminate call overhead.
// ============================================================================

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"

namespace at {
namespace native {
namespace fast {
PT_OPS_API Tensor mm_f32(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor mm_nt_f32(const Tensor& a, const Tensor& b);

// ============================================================================
// Bias addition: out[i,j] += bias[j] for all rows
// Operates in-place on the output buffer.
// ============================================================================
inline void add_bias_f32(float* out, const float* bias, int64_t M, int64_t N) {
    hot::add_broadcast_loop(out, bias, out, M, N, 1.0f);
}

// ============================================================================
// ReLU in-place: data[i] = max(data[i], 0)
// ============================================================================
inline void relu_inplace_f32(float* data, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        if (data[i] < 0.0f) data[i] = 0.0f;
}
PT_OPS_API Tensor fused_linear_f32(const Tensor& x, const Tensor& W, const Tensor& bias);
PT_OPS_API Tensor fused_linear_relu_f32(const Tensor& x, const Tensor& W, const Tensor& bias);
PT_OPS_API Tensor fused_linear_nobias_f32(const Tensor& x, const Tensor& W);
PT_OPS_API Tensor fused_linear_relu_nobias_f32(const Tensor& x, const Tensor& W);
PT_OPS_API Tensor add_f32(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor sub_f32(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor mul_f32(const Tensor& a, const Tensor& b);
PT_OPS_API Tensor relu_f32(const Tensor& a);
PT_OPS_API Tensor neg_f32(const Tensor& a);
PT_OPS_API Tensor exp_f32(const Tensor& a);
PT_OPS_API Tensor log_f32(const Tensor& a);
PT_OPS_API Tensor tanh_f32(const Tensor& a);
PT_OPS_API Tensor sigmoid_f32(const Tensor& a);
PT_OPS_API float sum_f32(const Tensor& a);

} // namespace fast
} // namespace native
} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/FastOps-inl.h"
#endif
