#pragma once

// Function bodies of FastOps.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "aten/src/ATen/native/cpu/FastOps.h"

namespace at {
namespace native {
namespace fast {

// ============================================================================
// Matrix multiply: C = A[M,K] @ B[K,N]
// Caller guarantees: float32, contiguous, 2D, compatible shapes.
// ============================================================================
PT_OPS_API Tensor mm_f32(const Tensor& a, const Tensor& b) {
    const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
    Tensor c = at::empty({M, N});
    hot::sgemm(M, K, N, 1.0f,
               a.data_ptr<float>(), K,
               b.data_ptr<float>(), N,
               0.0f, c.mutable_data_ptr<float>(), N);
    return c;
}

// ============================================================================
// Matrix multiply with B transposed: C = A[M,K] @ B^T, B stored as [N,K]
// This is the Linear layer pattern: x[M,K] @ W^T where W is [N,K].
// ============================================================================
PT_OPS_API Tensor mm_nt_f32(const Tensor& a, const Tensor& b) {
    const int64_t M = a.size(0), K = a.size(1), N = b.size(0);
    Tensor c = at::empty({M, N});
    hot::sgemm_nt(M, K, N, 1.0f,
                  a.data_ptr<float>(), K,
                  b.data_ptr<float>(), K,
                  0.0f, c.mutable_data_ptr<float>(), N);
    return c;
}

// ============================================================================
// Fused linear + bias: out = x[M,K] @ W^T[K,N] + bias[N]
// ONE tensor allocation, ONE sgemm call, ONE bias pass.
// ============================================================================
PT_OPS_API Tensor fused_linear_f32(const Tensor& x, const Tensor& W, const Tensor& bias) {
    const int64_t M = x.size(0), K = x.size(1), N = W.size(0);
    Tensor out = at::empty({M, N});
    float* out_data = out.mutable_data_ptr<float>();

    hot::sgemm_nt(M, K, N, 1.0f,
                  x.data_ptr<float>(), K,
                  W.data_ptr<float>(), K,
                  0.0f, out_data, N);

    const float* b = bias.data_ptr<float>();
    hot::add_broadcast_loop(out_data, b, out_data, M, N, 1.0f);
    return out;
}

// ============================================================================
// Fused linear + bias + relu: out = relu(x[M,K] @ W^T[K,N] + bias[N])
// ONE tensor allocation, ZERO intermediate tensors.
// Bias and relu fused into a single pass over the output.
// ============================================================================
PT_OPS_API Tensor fused_linear_relu_f32(const Tensor& x, const Tensor& W, const Tensor& bias) {
    const int64_t M = x.size(0), K = x.size(1), N = W.size(0);
    Tensor out = at::empty({M, N});
    float* out_data = out.mutable_data_ptr<float>();

    hot::sgemm_nt(M, K, N, 1.0f,
                  x.data_ptr<float>(), K,
                  W.data_ptr<float>(), K,
                  0.0f, out_data, N);

    // Fused bias + relu in single pass (better cache locality than two passes)
    const float* b = bias.data_ptr<float>();
    for (int64_t i = 0; i < M; ++i) {
        float* row = out_data + i * N;
        for (int64_t j = 0; j < N; ++j) {
            float v = row[j] + b[j];
            row[j] = v > 0.0f ? v : 0.0f;
        }
    }
    return out;
}

// ============================================================================
// Fused linear (no bias): out = x[M,K] @ W^T[K,N]
// For layers without bias — skip the bias loop entirely.
// ============================================================================
PT_OPS_API Tensor fused_linear_nobias_f32(const Tensor& x, const Tensor& W) {
    return mm_nt_f32(x, W);
}

// ============================================================================
// Fused linear (no bias) + relu: out = relu(x[M,K] @ W^T[K,N])
// ============================================================================
PT_OPS_API Tensor fused_linear_relu_nobias_f32(const Tensor& x, const Tensor& W) {
    const int64_t M = x.size(0), K = x.size(1), N = W.size(0);
    Tensor out = at::empty({M, N});
    float* out_data = out.mutable_data_ptr<float>();

    hot::sgemm_nt(M, K, N, 1.0f,
                  x.data_ptr<float>(), K,
                  W.data_ptr<float>(), K,
                  0.0f, out_data, N);

    relu_inplace_f32(out_data, M * N);
    return out;
}

// ============================================================================
// Fast element-wise ops (skip contiguous check + dtype dispatch)
// ============================================================================

// out = a + b (same shape, contiguous, float32)
PT_OPS_API Tensor add_f32(const Tensor& a, const Tensor& b) {
    Tensor out = at::empty(a.sizes());
    hot::add_loop(a.data_ptr<float>(), b.data_ptr<float>(),
                  out.mutable_data_ptr<float>(), a.numel(), 1.0f);
    return out;
}

// out = a - b
PT_OPS_API Tensor sub_f32(const Tensor& a, const Tensor& b) {
    Tensor out = at::empty(a.sizes());
    hot::sub_loop(a.data_ptr<float>(), b.data_ptr<float>(),
                  out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = a * b (element-wise)
PT_OPS_API Tensor mul_f32(const Tensor& a, const Tensor& b) {
    Tensor out = at::empty(a.sizes());
    hot::mul_loop(a.data_ptr<float>(), b.data_ptr<float>(),
                  out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = relu(a)
PT_OPS_API Tensor relu_f32(const Tensor& a) {
    Tensor out = at::empty(a.sizes());
    hot::relu_loop(a.data_ptr<float>(), out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = neg(a)
PT_OPS_API Tensor neg_f32(const Tensor& a) {
    Tensor out = at::empty(a.sizes());
    hot::neg_loop(a.data_ptr<float>(), out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = exp(a)
PT_OPS_API Tensor exp_f32(const Tensor& a) {
    Tensor out = at::empty(a.sizes());
    hot::exp_loop(a.data_ptr<float>(), out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = log(a)
PT_OPS_API Tensor log_f32(const Tensor& a) {
    Tensor out = at::empty(a.sizes());
    hot::log_loop(a.data_ptr<float>(), out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = tanh(a)
PT_OPS_API Tensor tanh_f32(const Tensor& a) {
    Tensor out = at::empty(a.sizes());
    hot::tanh_loop(a.data_ptr<float>(), out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// out = sigmoid(a)
PT_OPS_API Tensor sigmoid_f32(const Tensor& a) {
    Tensor out = at::empty(a.sizes());
    hot::sigmoid_loop(a.data_ptr<float>(), out.mutable_data_ptr<float>(), a.numel());
    return out;
}

// scalar = sum(a)
PT_OPS_API float sum_f32(const Tensor& a) {
    return hot::sum_loop(a.data_ptr<float>(), a.numel());
}
} // namespace fast
} // namespace native
} // namespace at
