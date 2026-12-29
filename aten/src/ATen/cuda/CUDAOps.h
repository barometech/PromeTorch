#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include "c10/macros/Macros.h"

// ============================================================================
// CUDA Operation Declarations for PromeTorch
// ============================================================================
// These functions launch CUDA kernels - include this header in C++ code
// to dispatch operations to GPU

// Export/Import macro for aten_cuda library
// ATEN_CUDA_EXPORTS is defined only when building aten_cuda.dll
#if defined(PT_PLATFORM_WINDOWS)
    #if defined(ATEN_CUDA_EXPORTS)
        #define ATEN_CUDA_API __declspec(dllexport)
    #else
        #define ATEN_CUDA_API __declspec(dllimport)
    #endif
#else
    #define ATEN_CUDA_API __attribute__((visibility("default")))
#endif

namespace c10 { enum class ScalarType : int8_t; }

namespace at {
namespace cuda {

// ============================================================================
// Element-wise Unary Operations
// ============================================================================

ATEN_CUDA_API void launch_neg(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_abs(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sqrt(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_rsqrt(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_square(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_exp(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_log(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sin(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_cos(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_tanh(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sigmoid(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_relu(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_leaky_relu(const float* input, float* output, float alpha, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_silu(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_gelu_exact(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_gelu(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);

// Additional unary operations
ATEN_CUDA_API void launch_log2(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_log10(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_tan(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_ceil(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_floor(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_round(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sign(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_reciprocal(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Element-wise Binary Operations
// ============================================================================

ATEN_CUDA_API void launch_add(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_add_scalar(const float* a, float scalar, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sub(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_mul(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_mul_scalar(const float* a, float scalar, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_mul_broadcast_row(const float* a, const float* b, float* out, int64_t outer_size, int64_t inner_size, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_mul_broadcast_col(const float* a, const float* b, float* out, int64_t outer_size, int64_t inner_size, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_add_broadcast_col(const float* a, const float* b, float* out, int64_t outer_size, int64_t inner_size, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_div(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_div_scalar(const float* a, float scalar, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_pow(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_pow_scalar(const float* a, float exp, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_maximum(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_minimum(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Fill and Copy
// ============================================================================

ATEN_CUDA_API void launch_fill(float* data, float value, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_copy(const float* src, float* dst, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Comparison Operations (float-returning: 0.0f or 1.0f)
// ============================================================================

// Tensor vs tensor comparisons
ATEN_CUDA_API void launch_eq(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_ne(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_lt(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_le(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_gt(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_ge(const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);

// Scalar comparisons
ATEN_CUDA_API void launch_float_to_bool(const float* input, bool* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_eq_scalar(const float* a, float val, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_ne_scalar(const float* a, float val, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_lt_scalar(const float* a, float val, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_le_scalar(const float* a, float val, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_gt_scalar(const float* a, float val, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_ge_scalar(const float* a, float val, float* out, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Fused Operations
// ============================================================================

ATEN_CUDA_API void launch_addcmul(const float* self, const float* t1, const float* t2, float value, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_addcdiv(const float* self, const float* t1, const float* t2, float value, float* out, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Conditional Operations
// ============================================================================

ATEN_CUDA_API void launch_clamp(const float* input, float* output, float min_val, float max_val, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_where(const bool* cond, const float* a, const float* b, float* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_masked_fill(float* data, const bool* mask, float value, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Softmax
// ============================================================================

ATEN_CUDA_API void launch_softmax(const float* input, float* output, int64_t outer_size, int64_t dim_size, int64_t inner_size, cudaStream_t stream = nullptr);

// ============================================================================
// Reduction Operations
// ============================================================================

ATEN_CUDA_API void launch_sum(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sum_dim(const float* input, float* output, int64_t outer_size, int64_t reduce_size, int64_t inner_size, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_mean(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_mean_dim(const float* input, float* output, int64_t outer_size, int64_t reduce_size, int64_t inner_size, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_max(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_max_dim(const float* input, float* output, int64_t* indices, int64_t outer_size, int64_t reduce_size, int64_t inner_size, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_min(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_min_dim(const float* input, float* output, int64_t* indices, int64_t outer_size, int64_t reduce_size, int64_t inner_size, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_l1_norm(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_l2_norm(const float* input, float* output, int64_t n, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_argmax(const float* input, int64_t* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_argmin(const float* input, int64_t* output, int64_t n, cudaStream_t stream = nullptr);

// Embedding lookup from GPU table using device token_id pointer (CUDA Graph compatible)
ATEN_CUDA_API void launch_embedding_lookup(
    const float* emb_table, float* output,
    const int* d_token_id, int hidden_size,
    cudaStream_t stream = nullptr);

// ============================================================================
// Linear Algebra / BLAS Operations
// ============================================================================

// General matrix multiplication: C = alpha * op(A) @ op(B) + beta * C
// trans_a: if true, A is transposed
// trans_b: if true, B is transposed
// float32 matmul precision, as torch.set_float32_matmul_precision:
//   0 "highest" — true float32 (default, same as PyTorch);
//   1 "high"    — TF32 tensor cores on Ampere+ (10-bit mantissa);
//   2 "medium"  — also bfloat16 tensor cores for large GEMMs (8-bit mantissa).
// Default can be set with env PT_FLOAT32_MATMUL_PRECISION; PT_NO_BF16=1 caps it at "high".
ATEN_CUDA_API void set_float32_matmul_precision(int level);
ATEN_CUDA_API int float32_matmul_precision();

ATEN_CUDA_API void launch_gemm(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta,
    bool trans_a, bool trans_b,
    cudaStream_t stream = nullptr
);

// Native tiled GEMM — no cuBLAS, uses hand-written kernels from CUDABlas.cu.
// Slower than launch_gemm (cuBLAS) but works without cuBLAS at link time.
ATEN_CUDA_API void launch_gemm_native(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta,
    bool trans_a, bool trans_b,
    cudaStream_t stream = nullptr
);

// Batched GEMM: batch matrix multiplications
ATEN_CUDA_API void launch_batched_gemm(
    const float* A, const float* B, float* C,
    int batch, int M, int N, int K,
    float alpha, float beta,
    bool trans_a, bool trans_b,
    cudaStream_t stream = nullptr
);

// Matrix-vector: y = A @ x
ATEN_CUDA_API void launch_gemv(
    const float* A, const float* x, float* y,
    int M, int N,
    cudaStream_t stream = nullptr
);

// Vector dot product
ATEN_CUDA_API void launch_dot(
    const float* a, const float* b, float* result,
    int64_t n,
    cudaStream_t stream = nullptr
);

// Outer product: C = a @ b^T
ATEN_CUDA_API void launch_outer(
    const float* a, const float* b, float* C,
    int M, int N,
    cudaStream_t stream = nullptr
);

// Matrix transpose
ATEN_CUDA_API void launch_transpose(
    const float* input, float* output,
    int rows, int cols,
    cudaStream_t stream = nullptr
);

// Addmm: C = beta * C + alpha * A @ B
ATEN_CUDA_API void launch_addmm(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    float alpha, float beta,
    bool trans_a, bool trans_b,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Convolution Operations
// ============================================================================

ATEN_CUDA_API void launch_conv2d_forward(
    const float* input,
    const float* weight,
    const float* bias,  // can be nullptr
    float* output,
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Pooling Operations
// ============================================================================

ATEN_CUDA_API void launch_max_pool2d_forward(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int in_height,
    int in_width,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    cudaStream_t stream = nullptr
);

ATEN_CUDA_API void launch_avg_pool2d_forward(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int in_height,
    int in_width,
    int out_height,
    int out_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    bool count_include_pad,
    cudaStream_t stream = nullptr
);

ATEN_CUDA_API void launch_adaptive_avg_pool2d_forward(
    const float* input,
    float* output,
    int batch_size,
    int channels,
    int in_height,
    int in_width,
    int out_height,
    int out_width,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Batch Normalization
// ============================================================================

ATEN_CUDA_API void launch_batch_norm2d_forward(
    const float* input,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float* output,
    int batch_size,
    int channels,
    int height,
    int width,
    float eps,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Loss Functions
// ============================================================================

// Cross entropy loss: -log(softmax(logits)[target])
// logits: (batch_size, num_classes)
// targets: (batch_size,) - class indices as float
// output: scalar (Mean/Sum reduction) or (batch_size,) for None reduction
// reduction: 0=None, 1=Mean, 2=Sum
ATEN_CUDA_API void launch_cross_entropy_loss(
    const float* logits,
    const float* targets,
    float* output,
    int batch_size,
    int num_classes,
    int reduction,
    cudaStream_t stream = nullptr
);

// NLL loss: -log_probs[target]
// log_probs: (batch_size, num_classes) - already log softmax
// targets: (batch_size,) - class indices as float
ATEN_CUDA_API void launch_nll_loss(
    const float* log_probs,
    const float* targets,
    float* output,
    int batch_size,
    int num_classes,
    int reduction,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Convenience aliases for common operations
// ============================================================================

// Matrix multiplication: C = A @ B (no transpose, alpha=1, beta=0)
inline void launch_mm(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    cudaStream_t stream = nullptr
) {
    launch_gemm(A, B, C, M, N, K, 1.0f, 0.0f, false, false, stream);
}

// Batched matrix multiplication
inline void launch_bmm(
    const float* A, const float* B, float* C,
    int batch, int M, int N, int K,
    cudaStream_t stream = nullptr
) {
    launch_batched_gemm(A, B, C, batch, M, N, K, 1.0f, 0.0f, false, false, stream);
}

// ============================================================================
// Inference Kernels (LLM: RMSNorm, RoPE, Causal Attention)
// ============================================================================

ATEN_CUDA_API void launch_rms_norm(
    const float* input, const float* weight, float* output,
    int rows, int hidden, float eps, bool add_one,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_per_head_rms_norm(
    float* data, const float* weight,
    int rows, int n_heads, int head_dim, float eps, bool add_one,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_rope(
    float* data, int seq_len, int n_heads, int head_dim,
    int position_offset, float freq_base, bool neox = false,
    cudaStream_t stream = nullptr, float rope_scale = 1.0f);  // theta = pos / rope_scale * freq

ATEN_CUDA_API void launch_causal_attention(
    const float* Q, const float* K, const float* V, float* output,
    int seq_len, int total_seq,
    int n_heads, int n_kv_heads, int head_dim,
    int past_len, float scale,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_concat(
    const float* a, const float* b, float* output,
    int64_t a_rows, int64_t b_rows, int64_t cols,
    cudaStream_t stream = nullptr);

// Write new KV rows into pre-allocated cache at offset position
ATEN_CUDA_API void launch_kv_cache_write(
    const float* src, float* dst_cache,
    int64_t num_new_rows, int64_t cols, int64_t offset_row,
    cudaStream_t stream = nullptr);

// Fused SiLU(gate) * up: out[i] = silu(gate[i]) * up[i]
ATEN_CUDA_API void launch_silu_mul(
    const float* gate, const float* up, float* output,
    int64_t n, bool gelu = false, cudaStream_t stream = nullptr);

// Inference GEMV: y[n] = sum_k x[k] * W[k * N + n], for [1,K] @ [K,N] = [1,N]
// W is row-major [K, N] (pre-transposed weights)
ATEN_CUDA_API void launch_inference_gemv(
    const float* x, const float* W, float* y,
    int K, int N, cudaStream_t stream = nullptr);

// Fused Q4_K_M dequant-GEMV: y[n] = sum_k dequant(W_q4km[n,k]) * x[k]
ATEN_CUDA_API void launch_q4km_gemv(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Persistent Q4_K_M GEMV: one block per SM, grid-stride over rows.
// Loads x into shared memory ONCE, then processes all rows.
// Reduces kernel launch overhead by ~4x for large N.
ATEN_CUDA_API void launch_q4km_persistent_gemv(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Q4_K_M GEMV v2: llama.cpp-style hand-tuned variant.
// - Bulk 16-byte (uint4) header load via __ldg (d, dmin, 12 scale bytes)
// - NROWS=2: each warp handles 2 output rows, amortizing Q8_1 smem reads
// - Produces byte-identical results to launch_q4km_persistent_gemv at T=0
// Expected +30-50% on A100 vs v1 for large N/K GEMV shapes.
ATEN_CUDA_API void launch_q4km_persistent_gemv_v2(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Fused multi-GEMV: runs gate+up projections in a single kernel launch.
// Writes gate output to y_gate[0..N_gate-1] and up output to y_up[0..N_up-1].
// Both weight matrices must be Q4_K with the same K (input dim).
ATEN_CUDA_API void launch_q4km_fused_gate_up_gemv(
    const void* w_gate, const void* w_up,
    const float* x, float* y_gate, float* y_up,
    int K, int N_gate, int N_up,
    int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Quantize float32 x vector to Q8_1 (int8) for dp4a GEMV
// y_q8 must point to (K/32) * 36 bytes of GPU memory
ATEN_CUDA_API void launch_quantize_q8_1(
    const float* x, void* y_q8, int K,
    cudaStream_t stream = nullptr);

// Q4_K × Q8_1 dp4a GEMV: x pre-quantized to Q8_1, 4x faster than float GEMV
ATEN_CUDA_API void launch_q4km_q8_gemv(
    const void* weights, const void* x_q8, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Fused dp4a gate+up: 1 warp/row grid-stride + dp4a (для большого N=gate_up).
ATEN_CUDA_API void launch_q4km_q8_fused_gate_up(
    const void* x_q8, const void* w_gate, const void* w_up,
    float* y_gate, float* y_up,
    int K, int N_gate, int N_up, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Pre-initialize kernel shared memory attributes for CUDA Graph compatibility.
// Must be called ONCE before any graph capture. Pass model's max hidden and intermediate dims.
ATEN_CUDA_API void init_cuda_kernel_smem_attributes(int max_K, int max_inter);

// Dequantize Q4_K_M weights to FP16 (one-time at load)
ATEN_CUDA_API void launch_dequant_q4k_to_fp16(
    const void* weights, void* out_fp16,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// cuBLAS Hgemm GEMV: FP16 weights × FP32 vector → FP32 output
// Requires FP16 scratch buffers for x and y conversion
ATEN_CUDA_API void launch_cublas_hgemv(
    const void* W_fp16, const float* x, float* y,
    int K, int N,
    void* x_fp16_buf, void* y_fp16_buf,
    cudaStream_t stream = nullptr,
    bool row_major = false);

// Phase 5: cuBLAS HGEMM для prefill (M>1) — tensor cores. FP16 W × FP16 x → FP32.
ATEN_CUDA_API void launch_cublas_hgemm(
    const void* W_fp16, const float* x, float* y,
    int M, int K, int N,
    void* x_fp16_buf, cudaStream_t stream = nullptr);

// FP16 dequant GEMV: y[n] = sum_k fp16_to_fp32(W[n,k]) * x[k]
// W is [N, K] row-major FP16 (GGML layout: ne[0]=K contiguous)
ATEN_CUDA_API void launch_fp16_gemv(
    const void* W_fp16, const float* x, float* y,
    int K, int N, cudaStream_t stream = nullptr);

// Fused Q6_K dequant-GEMV: y[n] = sum_k dequant(W_q6k[n,k]) * x[k]
ATEN_CUDA_API void launch_q6k_gemv(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Fused Q4_0 dequant-GEMV: y[n] = sum_k dequant(W_q4_0[n,k]) * x[k]
ATEN_CUDA_API void launch_q8_0_gemv(const void* weights, const float* x, float* y,
                                   int K, int N, int64_t row_stride_bytes, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_q4_0_gemv(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// Fused Q5_K dequant-GEMV: y[n] = sum_k dequant(W_q5k[n,k]) * x[k]
ATEN_CUDA_API void launch_q5k_gemv(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// ============================================================================
// PIR Operations (Parallel Scan for Recurrent Networks)
// ============================================================================

// Parallel recurrent scan: h[t] = gate[t] * h[t-1] + x[t]
// Runs on GPU without CPU transfer
ATEN_CUDA_API void launch_parallel_scan(
    const float* x,           // [B, T, D] input
    const float* gate_logits, // [B, T, D] gate logits
    const float* base_decay,  // [D] base decay values
    float* output,            // [B, T, D] output
    float* gates,             // [B, T, D] computed gates (for backward)
    int64_t B, int64_t T, int64_t D,
    cudaStream_t stream = nullptr
);

// Rotary positional embedding application
ATEN_CUDA_API void launch_rotary_embedding(
    const float* x,           // [B, T, D] input
    const float* cos_cache,   // [max_seq, D] precomputed cos
    const float* sin_cache,   // [max_seq, D] precomputed sin
    float* output,            // [B, T, D] output
    int64_t B, int64_t T, int64_t D, int64_t cache_dim,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Training backward kernels (device-side replacements for the CPU round-trip
// paths in MathBackward.h — see PIR GPU training)
// ============================================================================

ATEN_CUDA_API void launch_parallel_scan_backward(
    const float* grad_out, const float* gates, const float* gate_logits,
    const float* base_decay, const float* hidden,
    float* grad_x, float* grad_gate_logits,
    int64_t B, int64_t T, int64_t D, cudaStream_t stream = nullptr);

// Fused sigmoid-gating scan: input is RAW values; kernel computes v*sigmoid(gl)
// inline (removes 2 elementwise kernels + 2 autograd nodes per PIR layer).
ATEN_CUDA_API void launch_parallel_scan_fused(
    const float* values, const float* gate_logits, const float* base_decay,
    float* output, float* gates,
    int64_t B, int64_t T, int64_t D, cudaStream_t stream = nullptr,
    const float* resets = nullptr);

ATEN_CUDA_API void launch_parallel_scan_backward_fused(
    const float* grad_out, const float* gates, const float* gate_logits,
    const float* base_decay, const float* hidden, const float* values,
    float* grad_values, float* grad_gate_logits,
    int64_t B, int64_t T, int64_t D, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_silu_backward(
    const float* grad_out, const float* input, const float* sigmoid_saved,
    float* grad_in, int64_t n, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_rmsnorm_backward(
    const float* grad_out, const float* input, const float* weight,
    const float* inv_rms, float* grad_in, float* grad_w,
    int64_t outer, int64_t D, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_rotary_backward(
    const float* grad_out, const float* cos_cache, const float* sin_cache,
    float* grad_in, int64_t B, int64_t S, int64_t D, int64_t cache_dim,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_embedding_backward(
    const float* grad_out, const float* indices, float* grad_weight,
    int64_t N, int64_t D, int64_t V, int64_t padding_idx, int has_padding,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_cross_entropy_forward(
    const float* logits, const float* targets, float* softmax_out,
    float* losses, float* valid, int64_t N, int64_t V,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_cross_entropy_backward(
    const float* softmax_saved, const float* targets, float* grad_in,
    float scale, int64_t N, int64_t V, int64_t ignore_index,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_sumsq_accumulate(
    const float* x, float* result, int64_t n, cudaStream_t stream = nullptr);

// ============================================================================
// Flash-Decoding (parallel decode attention across KV splits)
// ============================================================================

// Flash-decode: split KV cache across thread blocks for parallel attention.
// Requires scratch buffers: partial_O [num_splits * n_heads * head_dim],
//   partial_lse [num_splits * n_heads], partial_max [num_splits * n_heads].
// Use flash_decode_num_splits() to compute num_splits for buffer allocation.
ATEN_CUDA_API void launch_flash_decode(
    const float* Q, const float* K_cache, const float* V_cache,
    float* O,
    float* partial_O, float* partial_lse, float* partial_max,
    int n_heads, int n_kv_heads, int head_dim,
    int total_seq, float scale,
    cudaStream_t stream = nullptr);

// Query helpers for scratch buffer sizing
ATEN_CUDA_API int flash_decode_num_splits(int total_seq);
ATEN_CUDA_API int flash_decode_kv_chunk_size();

// ============================================================================
// Fused Decode Kernels (reduce kernel launch count)
// ============================================================================

// Fused QK-norm + RoPE + KV cache write (replaces 6 separate launches)
// Q and K are modified in-place (QK-norm + RoPE applied).
// K and V are written to their respective caches at cache_offset_row.
// q_norm_w/k_norm_w can be nullptr to skip QK-norm.
ATEN_CUDA_API void launch_fused_qknorm_rope_kvwrite(
    float* Q, float* K, const float* V,
    const float* q_norm_w, const float* k_norm_w,
    float* K_cache, float* V_cache,
    int n_heads, int n_kv_heads, int head_dim,
    int position, float rope_freq_base, float eps, bool add_one,
    int64_t cache_offset_row, bool neox = false,
    cudaStream_t stream = nullptr, float rope_scale = 1.0f);

// ============================================================================
// Fused QKV GEMV — Three projections (Q, K, V) in a single kernel launch
// ============================================================================
// Loads x into shared memory ONCE, then computes Q, K, V outputs.
// Saves 2 kernel launches + 2 shared memory loads of x per layer.
// All three weight matrices must be Q4_K with the same K and row_stride.
ATEN_CUDA_API void launch_q4km_fused_qkv_gemv(
    const void* w_q, const void* w_k, const void* w_v,
    const float* x, float* out_q, float* out_k, float* out_v,
    int K, int N_q, int N_k, int N_v,
    int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// ============================================================================
// Fused RMSNorm + GEMV — Normalize x in shared memory, then compute GEMV
// ============================================================================
// Eliminates separate RMSNorm kernel + global memory round-trip.
ATEN_CUDA_API void launch_q4km_fused_rmsnorm_gemv(
    const float* x, const float* norm_weight,
    const void* weights, float* y,
    int K, int N, int64_t row_stride_bytes,
    float eps, bool add_one,
    cudaStream_t stream = nullptr);

// ============================================================================
// Fused RMSNorm + QKV GEMV — Single kernel: normalize x → Q, K, V projections
// ============================================================================
// Combines RMSNorm + fused QKV: saves 4 kernel launches per layer.
ATEN_CUDA_API void launch_q4km_fused_rmsnorm_qkv_gemv(
    const float* x, const float* norm_weight,
    const void* w_q, const void* w_k, const void* w_v,
    float* out_q, float* out_k, float* out_v,
    int K, int N_q, int N_k, int N_v,
    int64_t row_stride_bytes,
    float eps, bool add_one,
    cudaStream_t stream = nullptr);

// ============================================================================
// GEMV with accumulate (beta=1): y[n] += W@x (fused residual add)
// ============================================================================
// Used for output_proj and down_proj to fold residual_add into GEMV.
ATEN_CUDA_API void launch_q4km_persistent_gemv_accumulate(
    const void* weights, const float* x, float* y,
    int K, int N, int64_t row_stride_bytes,
    cudaStream_t stream = nullptr);

// ============================================================================
// Fused RMSNorm + Gate+Up GEMV — Single kernel: normalize → gate, up
// ============================================================================
ATEN_CUDA_API void launch_q4km_fused_rmsnorm_gate_up_gemv(
    const float* x, const float* norm_weight,
    const void* w_gate, const void* w_up,
    float* y_gate, float* y_up,
    int K, int N_gate, int N_up,
    int64_t row_stride_bytes,
    float eps, bool add_one,
    cudaStream_t stream = nullptr);

// ============================================================================
// FP16 KV Cache Operations
// ============================================================================

// Write FP32 K/V to FP16 cache (conversion on the fly)
ATEN_CUDA_API void launch_fp16_kv_cache_write(
    const float* src, void* dst_cache_fp16,
    int64_t num_new_rows, int64_t cols, int64_t offset_row,
    cudaStream_t stream = nullptr);

// Flash-decode with FP16 KV cache — halves memory bandwidth for attention
ATEN_CUDA_API void launch_flash_decode_fp16(
    const float* Q, const void* K_cache_fp16, const void* V_cache_fp16,
    float* O,
    float* partial_O, float* partial_lse, float* partial_max,
    int n_heads, int n_kv_heads, int head_dim,
    int total_seq, float scale,
    cudaStream_t stream = nullptr);

// ============================================================================
// CUDA Graph Compatible Kernels (past_len via Device Pointer)
// ============================================================================

ATEN_CUDA_API void launch_fused_qknorm_rope_kvwrite_graph(
    float* Q, float* K, const float* V,
    const float* q_norm_w, const float* k_norm_w,
    float* K_cache, float* V_cache,
    int n_heads, int n_kv_heads, int head_dim,
    const int64_t* d_past_len, float rope_freq_base, float eps, bool add_one,
    bool neox = false, cudaStream_t stream = nullptr, float rope_scale = 1.0f);

ATEN_CUDA_API void launch_flash_decode_graph(
    const float* Q, const float* K_cache, const float* V_cache,
    float* O, float* partial_O, float* partial_lse, float* partial_max,
    int n_heads, int n_kv_heads, int head_dim,
    const int64_t* d_past_len, int max_seq, float scale,
    cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_flash_decode_fp16_graph(
    const float* Q, const void* K_cache_fp16, const void* V_cache_fp16,
    float* O, float* partial_O, float* partial_lse, float* partial_max,
    int n_heads, int n_kv_heads, int head_dim,
    const int64_t* d_past_len, int max_seq, float scale,
    cudaStream_t stream = nullptr);

// ============================================================================
// FP16 Kernels (AMP / Automatic Mixed Precision)
// ============================================================================
// These mirror the float32 elementwise/activation/norm launchers above but
// operate on __half storage with FP32 accumulation. Used when a tensor's
// dtype == c10::ScalarType::Half under AutocastGuard.

// Element-wise binary
ATEN_CUDA_API void launch_add_fp16(const __half* a, const __half* b, __half* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sub_fp16(const __half* a, const __half* b, __half* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_mul_fp16(const __half* a, const __half* b, __half* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_div_fp16(const __half* a, const __half* b, __half* out, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_add_broadcast_fp16(
    const __half* a, const __half* b, __half* out,
    int64_t outer_size, int64_t inner_size,
    cudaStream_t stream = nullptr);

// Activations
ATEN_CUDA_API void launch_relu_fp16(const __half* input, __half* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_sigmoid_fp16(const __half* input, __half* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_tanh_fp16(const __half* input, __half* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_gelu_fp16(const __half* input, __half* output, int64_t n, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_silu_fp16(const __half* input, __half* output, int64_t n, cudaStream_t stream = nullptr);

// Fused softmax (max + exp + sum + normalize in one kernel, FP32 accumulate)
ATEN_CUDA_API void launch_softmax_fp16(
    const __half* input, __half* output,
    int64_t outer_size, int64_t dim_size, int64_t inner_size,
    cudaStream_t stream = nullptr);

// LayerNorm: input [rows, hidden]; gamma/beta may be nullptr for affine=false
ATEN_CUDA_API void launch_layernorm_fp16(
    const __half* input,
    const __half* gamma,
    const __half* beta,
    __half* output,
    int rows, int hidden, float eps,
    cudaStream_t stream = nullptr);

// RMSNorm: input [rows, hidden]; weight may be nullptr (use identity)
ATEN_CUDA_API void launch_rmsnorm_fp16(
    const __half* input,
    const __half* weight,
    __half* output,
    int rows, int hidden, float eps, bool add_one,
    cudaStream_t stream = nullptr);

// Device-side inf/nan check. `found_device` must point to an int on device;
// caller zeroes it before launch and copies back afterwards to host.
ATEN_CUDA_API void launch_check_inf_nan_fp32(
    const float* data, int64_t n, int* found_device,
    cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_check_inf_nan_fp16(
    const __half* data, int64_t n, int* found_device,
    cudaStream_t stream = nullptr);

// ============================================================================
// Structural operators (CUDAIndexing.cu; dispatch in CUDAIndexing.h). Not part of the HIP build.
// ============================================================================

// Row-major loop over size[0..ndim) with one row of element strides per operand.
struct StridedLoop {
    static constexpr int kMaxDims = 8;
    int ndim = 0;
    int64_t numel = 0;
    int64_t size[kMaxDims] = {};
    int64_t stride[4][kMaxDims] = {};
};

// `bytes` is the element size; false when it is not 1, 2, 4, 8 or 16.
ATEN_CUDA_API bool launch_strided_copy(const StridedLoop& l, void* dst, const void* src, int bytes, cudaStream_t stream = nullptr);
ATEN_CUDA_API bool launch_where(const StridedLoop& l, void* dst, const bool* cond, const void* a, const void* b, int bytes, cudaStream_t stream = nullptr);
ATEN_CUDA_API bool launch_masked_fill(const StridedLoop& l, void* dst, const bool* mask, const void* src, const void* value, int bytes, cudaStream_t stream = nullptr);
ATEN_CUDA_API bool launch_gather(const StridedLoop& l, void* dst, const int64_t* index, const void* src, int64_t dim_size, int64_t dim_stride, int bytes, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_scatter_add(const StridedLoop& l, float* dst, const int64_t* index, const float* src, int64_t dim_size, int64_t dim_stride, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_index_range_check(const int64_t* index, int64_t n, int64_t low, int64_t high, int* bad, cudaStream_t stream = nullptr);

// Along the middle dimension of an (outer, len, inner) array.
ATEN_CUDA_API void launch_softmax_lines(const float* in, float* out, int64_t outer, int64_t len, int64_t inner, bool log, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_cumsum(const float* in, float* out, int64_t outer, int64_t len, int64_t inner, cudaStream_t stream = nullptr);
ATEN_CUDA_API size_t sort_workspace_bytes(int64_t outer, int64_t len, int64_t inner);
ATEN_CUDA_API int launch_sort(const float* in, float* values, int64_t* indices, int64_t outer, int64_t len, int64_t inner,
                              bool descending, void* workspace, size_t workspace_bytes, cudaStream_t stream = nullptr);

// Broadcasting element-wise operators, float32. Comparisons write bool.
enum class BinaryOp { Add, Mul, Div, Max, Min, Eq, Ne, Lt, Le, Gt, Ge };   // Add: a + alpha * b
ATEN_CUDA_API void launch_binary(const StridedLoop& l, BinaryOp op, void* dst, const float* a, const float* b, float alpha,
                                 cudaStream_t stream = nullptr);

// Conversion of n consecutive elements; false for a dtype without a kernel.
ATEN_CUDA_API bool launch_convert(void* dst, c10::ScalarType to, const void* src, c10::ScalarType from, int64_t n,
                                  cudaStream_t stream = nullptr);

// Normalises each of `lines` rows of `len` elements. mean / rstd: one value per row, for the backward pass, which
// writes the gradient of the input and (when asked) grad * normalised input, whose column sum is the gradient of w.
ATEN_CUDA_API void launch_layer_norm(const float* x, const float* w, const float* b, float* y, float* mean, float* rstd,
                                     int64_t lines, int64_t len, float eps, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_layer_norm_backward(const float* g, const float* x, const float* w, const float* mean, const float* rstd,
                                              float* gx, float* g_hat, int64_t lines, int64_t len, cudaStream_t stream = nullptr);

// Reduction of the middle dimension of an (outer, len, inner) array. `values` and `indices` hold outer * inner
// elements and may be null. Ties give the smallest index; a NaN wins over any number. SquaredDeviation: the sum
// of (x - centers[line])^2. `scratch`: reduce_scratch_bytes() bytes of device memory.
enum class ReduceOp { Sum, SquaredDeviation, Max, Min };
ATEN_CUDA_API size_t reduce_scratch_bytes(int64_t outer, int64_t len, int64_t inner);
ATEN_CUDA_API void launch_reduce(ReduceOp op, const float* in, const float* centers, float* values, int64_t* indices,
                                 int64_t outer, int64_t len, int64_t inner, void* scratch, cudaStream_t stream = nullptr);

// Gradient of an activation: out[i] = g[i] * f'(x[i]).
enum class ActivationGrad { Relu, LeakyRelu, Elu, Selu, Mish, Hardtanh, Hardsigmoid, Hardswish, GeluTanh, Gelu, Softplus };
ATEN_CUDA_API void launch_activation_grad(ActivationGrad op, const float* x, const float* g, float* out, int64_t n,
                                          float p0, float p1, cudaStream_t stream = nullptr);

ATEN_CUDA_API void launch_dropout_mask(float* out, int64_t n, double p, uint64_t seed, cudaStream_t stream = nullptr);

// ============================================================================
// Батчевый декод GGUF (BatchDecode.cu): один шаг генерации для B запросов,
// у каждого своя ячейка KV-кэша (slot) и позиция. d_k_tab/d_v_tab — таблицы
// указателей на кэш ячеек данного слоя [число ячеек].
// ============================================================================
ATEN_CUDA_API bool batched_quant_supported(uint32_t qtype, int64_t K);
ATEN_CUDA_API int batched_quant_max_batch();
ATEN_CUDA_API void batched_quant_init();
// true, если карта поддерживает ядро умножения на mma.sync (sm_80+)
ATEN_CUDA_API bool batched_quant_mma_available();
// X fp32 [B, K] → fp16 [ceil(B/16)*16, K] (лишние строки — нули).
ATEN_CUDA_API void launch_batch_x_to_half(const float* x, void* xh, int B, int K,
                                          cudaStream_t stream = nullptr);
// Размер workspace умножения. Первые 1024 слова — счётчики плиток split-K:
// после выделения workspace их надо обнулить (cudaMemset), дальше ядро само
// возвращает их в ноль.
ATEN_CUDA_API int64_t batched_quant_workspace_floats(int B, int64_t K, int64_t N);
// Y[b, n] (=|+=) W[n, :] · X[b, :]; false — тип или размер не поддержан (ничего не запущено).
ATEN_CUDA_API bool launch_batched_quant_matmul(
    uint32_t qtype, const void* W, int64_t row_stride_bytes,
    const void* xh, float* Y, float* workspace, int64_t workspace_floats,
    int B, int K, int N, bool accumulate, cudaStream_t stream = nullptr);
// Y[b, n] = R[b, n] + W[n, :] · X[b, :]; R — nullptr (без остатка) или любой
// буфер [B, N], в том числе Y.
ATEN_CUDA_API bool launch_batched_quant_matmul_res(
    uint32_t qtype, const void* W, int64_t row_stride_bytes,
    const void* xh, float* Y, const float* R, float* workspace, int64_t workspace_floats,
    int B, int K, int N, cudaStream_t stream = nullptr);
// Один поток: Y0 = W0·x и Y1 = W1·x одним запуском (две матрицы одного типа и
// формы [N, K], x — fp16 из launch_batch_x_to_half / launch_batch_rms_norm_half),
// каждый выход побитово как у launch_batched_quant_matmul_res с B = 1;
// workspace — тот же, что у него (по нему выбирается число частей split-K).
// false — тип не поддержан (ничего не запущено).
ATEN_CUDA_API bool launch_quant_gemv1_pair(uint32_t qtype, const void* W0, const void* W1, int64_t row_stride_bytes,
                                           const void* xh, float* Y0, float* Y1, const float* workspace,
                                           int64_t workspace_floats, int K, int N, cudaStream_t stream = nullptr);
// То же, и ещё S = act(Y0) * Y1 (act — SiLU, gelu — GELU) с fp16-копией Sh: каждый
// выход побитово как у пары и launch_batch_silu_mul_half (B = 1). Sh не должен
// совпадать с xh (xh читают до конца запуска). false — не поддержано.
ATEN_CUDA_API bool launch_quant_gemv1_pair_silu(uint32_t qtype, const void* W0, const void* W1,
                                                int64_t row_stride_bytes, const void* xh, float* Y0, float* Y1,
                                                float* S, void* Sh, bool gelu, const float* workspace,
                                                int64_t workspace_floats, int K, int N, cudaStream_t stream = nullptr);
// Тип «Q6_K, суперблок 212 байт» (копия весов для декода: слова выровнены по 4,
// значения и арифметика те же, что у Q6_K — результат побитово тот же).
constexpr uint32_t kQuantTypeQ6KPadded = 78;
// Q6_K [rows, nsb суперблоков, src_stride байт на строку] → копия dst с
// суперблоком 212 байт (строка — nsb * 212 байт). dst — rows * nsb * 212 байт.
ATEN_CUDA_API void launch_q6k_pad(const void* src, int64_t src_stride, void* dst, int64_t rows, int nsb,
                                  cudaStream_t stream = nullptr);
// Префилл: веса GGML (типы batched_quant_supported) → fp16 [N, K] построчно; false — тип не поддержан.
ATEN_CUDA_API bool launch_dequant_rows_to_fp16(uint32_t qtype, const void* W, int64_t row_stride_bytes,
                                               void* out_fp16, int K, int N, cudaStream_t stream = nullptr);
// y[M, N] = x[M, K] · W^T на тензорных ядрах (cuBLAS), W — fp16 [N, K] построчно; x_fp16_buf >= M*K half.
// x_ready — x_fp16_buf уже содержит x в fp16 (перевод пропускается).
ATEN_CUDA_API void launch_hgemm_wrows(const void* W_fp16, const float* x, float* y, int M, int K, int N,
                                      void* x_fp16_buf, cudaStream_t stream = nullptr, bool x_ready = false);
// launch_rms_norm для B строк (побитово тот же fp32) + fp16 в xh [ceil(B/16)*16, H].
ATEN_CUDA_API void launch_batch_rms_norm_half(const float* input, const float* weight, float* output, void* xh,
                                              int B, int hidden, float eps, bool add_one,
                                              cudaStream_t stream = nullptr);
// launch_silu_mul для B строк по n (побитово тот же fp32) + fp16 в xh [ceil(B/16)*16, n].
ATEN_CUDA_API void launch_batch_silu_mul_half(const float* gate, const float* up, float* output, void* xh, int B,
                                              int64_t n, bool gelu, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_batch_embedding(const float* emb, float* out, const int* d_tokens,
                                          int B, int H, cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_batch_bias_add(float* y, const float* bias, int B, int N,
                                         cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_batch_qknorm_rope_kvwrite(
    float* Q, float* K, const float* V, const float* q_norm_w, const float* k_norm_w,
    float* const* d_k_tab, float* const* d_v_tab, const int* d_slots, const int* d_pos,
    int B, int n_heads, int n_kv_heads, int head_dim, float rope_freq_base, float eps,
    bool add_one, bool neox, float rope_scale, cudaStream_t stream = nullptr);
ATEN_CUDA_API int batch_flash_num_splits(int max_seq);
// false — head_dim > 256 или B < 1 (ничего не запущено).
ATEN_CUDA_API bool launch_batch_flash_decode(
    const float* Q, const float* const* d_k_tab, const float* const* d_v_tab,
    const int* d_slots, const int* d_pos, float* O, float* pO, float* pL, float* pM,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, float scale,
    cudaStream_t stream = nullptr);
// То же, и выход ещё в fp16 в xh [B, n_heads * head_dim] (вход следующего
// умножения: отдельный перевод не нужен); xh = nullptr — как launch_batch_flash_decode.
ATEN_CUDA_API bool launch_batch_flash_decode_xh(
    const float* Q, const float* const* d_k_tab, const float* const* d_v_tab,
    const int* d_slots, const int* d_pos, float* O, float* pO, float* pL, float* pM,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, float scale, void* xh,
    cudaStream_t stream = nullptr);
// Внимание префилла на тензорных ядрах (cuBLAS): Q [S, nh*hd], K/V [T, nkv*hd]
// (строки 0..T-1, последние S — промпт), past = T - S; swa > 0 — скользящее окно.
// ws/ws_cap — рабочая память вызывающего (растёт по мере надобности).
// false — не запущено (вызывающий считает прежним ядром).
ATEN_CUDA_API bool launch_prefill_attention(const float* Q, const float* K, const float* V, float* O,
                                            int S, int T, int n_heads, int n_kv_heads, int head_dim,
                                            int past, float scale, int swa, void** ws, size_t* ws_cap,
                                            cudaStream_t stream = nullptr);
ATEN_CUDA_API void launch_batch_penalty_argmax(float* logits, int B, int V, const int* d_pen_tok,
                                               const int* d_pen_cnt, const float* d_pen,
                                               int pen_max, int* d_out, cudaStream_t stream = nullptr);

} // namespace cuda
} // namespace at
