#pragma once

// ============================================================================
// Autograd - Automatic Differentiation System
// ============================================================================
// This is the main header for the autograd system. It provides:
// - Computational graph (Node, Edge)
// - Gradient metadata (AutogradMeta)
// - Backward engine (Engine)
// - Backward functions for all differentiable operations

// Core components
#include "aten/src/ATen/OpsApi.h"
#include "torch/csrc/autograd/edge.h"
#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/node_pool.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/engine.h"
#include "torch/csrc/autograd/hooks.h"
#include "torch/csrc/autograd/anomaly_mode.h"

// Compiled inner loops for LTO on Elbrus
#include "aten/src/ATen/native/cpu/hot_loops.h"

// Zero-overhead float32 fast paths (skip dispatch for Elbrus E8C2)
#include "aten/src/ATen/native/cpu/FastOps.h"

// For graph cleanup
#include <queue>
#include <unordered_set>

#include "aten/src/ATen/native/Attention.h"

namespace torch {
namespace autograd {

using at::Tensor;
using at::Scalar;
PT_OPS_API bool should_compute_grad(const Tensor& t);
PT_OPS_API bool should_compute_grad(const Tensor& a, const Tensor& b);

namespace detail {
PT_OPS_API Tensor saved_output_alias(const Tensor& out);
} // namespace detail

// Debug counter for weak_ptr failures
inline std::atomic<int64_t> g_weak_ptr_hit{0};
inline std::atomic<int64_t> g_weak_ptr_miss{0};
inline std::atomic<int64_t> g_weak_ptr_upgrade{0};

inline void print_weak_ptr_stats() {
    std::cout << "[WEAK PTR] hit=" << g_weak_ptr_hit.load()
              << " miss=" << g_weak_ptr_miss.load()
              << " upgrade=" << g_weak_ptr_upgrade.load()
              << std::endl;
}
PT_OPS_API std::shared_ptr<Node> get_grad_accumulator(const Tensor& tensor);

// ============================================================================
// Autograd-Aware Operations
// ============================================================================
// These wrap the native operations and set up the computational graph

namespace {

// Helper to create result with grad_fn
// Uses NodePool to recycle backward node objects (avoids malloc on Elbrus E2K)
template<typename BackwardT, typename... SavedArgs>
Tensor make_result_with_grad(
    Tensor result,
    const Tensor& input,
    SavedArgs&&... saved
) {
    if (compute_requires_grad(input)) {
        auto grad_fn = NodePool<BackwardT>::make_shared(std::forward<SavedArgs>(saved)...);
        grad_fn->add_input_metadata(input);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

template<typename BackwardT, typename... SavedArgs>
Tensor make_result_with_grad2(
    Tensor result,
    const Tensor& input1,
    const Tensor& input2,
    SavedArgs&&... saved
) {
    if (compute_requires_grad(input1, input2)) {
        auto grad_fn = NodePool<BackwardT>::make_shared(std::forward<SavedArgs>(saved)...);
        grad_fn->add_input_metadata(input1);
        grad_fn->add_input_metadata(input2);
        set_grad_fn(result, grad_fn);
        result.set_requires_grad(true);
    }
    return result;
}

} // anonymous namespace
PT_OPS_API Tensor neg_autograd(const Tensor& self);
PT_OPS_API Tensor abs_autograd(const Tensor& self);
PT_OPS_API Tensor sqrt_autograd(const Tensor& self);
PT_OPS_API Tensor exp_autograd(const Tensor& self);
PT_OPS_API Tensor log_autograd(const Tensor& self);
PT_OPS_API Tensor sin_autograd(const Tensor& self);
PT_OPS_API Tensor cos_autograd(const Tensor& self);
PT_OPS_API Tensor tanh_autograd(const Tensor& self);
PT_OPS_API Tensor sigmoid_autograd(const Tensor& self);
PT_OPS_API Tensor relu_autograd(const Tensor& self);
PT_OPS_API Tensor tan_autograd(const Tensor& self);
PT_OPS_API Tensor rsqrt_autograd(const Tensor& self);
PT_OPS_API Tensor square_autograd(const Tensor& self);
PT_OPS_API Tensor reciprocal_autograd(const Tensor& self);
PT_OPS_API Tensor log2_autograd(const Tensor& self);
PT_OPS_API Tensor log10_autograd(const Tensor& self);
PT_OPS_API Tensor leaky_relu_autograd(const Tensor& self, double negative_slope = 0.01);
PT_OPS_API Tensor elu_autograd(const Tensor& self, double alpha = 1.0);
PT_OPS_API Tensor selu_autograd(const Tensor& self);
PT_OPS_API Tensor mish_autograd(const Tensor& self);
PT_OPS_API Tensor hardtanh_autograd(const Tensor& self, double min_val = -1.0, double max_val = 1.0);
PT_OPS_API Tensor hardsigmoid_autograd(const Tensor& self);
PT_OPS_API Tensor hardswish_autograd(const Tensor& self);
PT_OPS_API Tensor silu_autograd(const Tensor& self);
PT_OPS_API Tensor gelu_autograd(const Tensor& self, bool approximate = false);
PT_OPS_API Tensor softplus_autograd(const Tensor& self, double beta = 1.0, double threshold = 20.0);
PT_OPS_API Tensor add_autograd(const Tensor& self, const Tensor& other, Scalar alpha = 1);
PT_OPS_API Tensor sub_autograd(const Tensor& self, const Tensor& other, Scalar alpha = 1);
PT_OPS_API Tensor mul_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor div_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor pow_autograd(const Tensor& self, const Tensor& exponent);
PT_OPS_API Tensor add_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor sub_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor mul_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor div_scalar_autograd(const Tensor& self, Scalar other);
PT_OPS_API Tensor rsub_scalar_autograd(Scalar scalar, const Tensor& self);
PT_OPS_API Tensor rdiv_scalar_autograd(Scalar scalar, const Tensor& self);
PT_OPS_API Tensor pow_autograd(const Tensor& self, Scalar exponent);
PT_OPS_API Tensor sum_autograd(const Tensor& self);
PT_OPS_API Tensor sum_autograd(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor mean_autograd(const Tensor& self);
PT_OPS_API Tensor mean_autograd(const Tensor& self, int64_t dim, bool keepdim = false);
PT_OPS_API Tensor clamp_autograd(const Tensor& self, Scalar min_val, Scalar max_val);
PT_OPS_API Tensor triu_autograd(const Tensor& self, int64_t diagonal = 0);
PT_OPS_API Tensor tril_autograd(const Tensor& self, int64_t diagonal = 0);
PT_OPS_API Tensor diag_autograd(const Tensor& self, int64_t diagonal = 0);
PT_OPS_API Tensor cumsum_autograd(const Tensor& self, int64_t dim);
PT_OPS_API Tensor cumprod_autograd(const Tensor& self, int64_t dim);
PT_OPS_API std::tuple<Tensor, Tensor> sort_autograd(const Tensor& self, int64_t dim = -1, bool descending = false);
PT_OPS_API std::tuple<Tensor, Tensor> topk_autograd(const Tensor& self, int64_t k, int64_t dim = -1, bool largest = true, bool sorted = true);
PT_OPS_API Tensor mm_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor mv_autograd(const Tensor& self, const Tensor& vec);
PT_OPS_API Tensor bmm_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor matmul_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor dot_autograd(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor einsum_autograd(const std::string& equation, const std::vector<Tensor>& tensors);
PT_OPS_API Tensor view_autograd(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor reshape_autograd(const Tensor& self, c10::IntArrayRef sizes);
PT_OPS_API Tensor squeeze_autograd(const Tensor& self);
PT_OPS_API Tensor squeeze_autograd(const Tensor& self, int64_t dim);
PT_OPS_API Tensor unsqueeze_autograd(const Tensor& self, int64_t dim);
PT_OPS_API Tensor transpose_autograd(const Tensor& self, int64_t dim0, int64_t dim1);
PT_OPS_API Tensor t_autograd(const Tensor& self);
PT_OPS_API Tensor narrow_autograd(const Tensor& self, int64_t dim, int64_t start, int64_t length);
PT_OPS_API std::vector<Tensor> chunk_autograd(const Tensor& self, int64_t chunks, int64_t dim = 0);
PT_OPS_API Tensor select_autograd(const Tensor& self, int64_t dim, int64_t index);
PT_OPS_API Tensor index_with_tensor_autograd(const Tensor& self, int64_t dim, const Tensor& index);
PT_OPS_API Tensor boolean_index_autograd(const Tensor& self, const Tensor& mask);
PT_OPS_API Tensor where_autograd(const Tensor& condition,
                             const Tensor& x, const Tensor& y);
PT_OPS_API Tensor masked_fill_autograd(const Tensor& self,
                                   const Tensor& mask, Scalar value);
PT_OPS_API Tensor gather_autograd(const Tensor& self, int64_t dim,
                              const Tensor& index);
PT_OPS_API Tensor scatter_add_autograd(const Tensor& self, int64_t dim,
                                   const Tensor& index, const Tensor& src);
PT_OPS_API Tensor norm_autograd(const Tensor& self, Scalar p,
                            int64_t dim, bool keepdim = false);

// ============================================================================
// Fused Linear Operations with Autograd
// ============================================================================
// These fuse multiple ops into a single forward computation and a single
// backward node, reducing tensor allocations by ~40% for MLP training.

// Fused: output = input @ weight^T + bias
// Creates 1 output tensor and 1 backward node (instead of 2+2 from mm+add)
namespace detail {
PT_OPS_API bool fused_linear_supported(const Tensor& input, const Tensor& weight,
                                   const Tensor& bias, bool has_bias);
PT_OPS_API Tensor unfused_linear(const Tensor& input, const Tensor& weight,
                             const Tensor& bias, bool has_bias);
} // namespace detail
PT_OPS_API Tensor fused_linear_autograd(const Tensor& input, const Tensor& weight,
                                     const Tensor& bias, bool has_bias);
PT_OPS_API Tensor fused_linear_relu_autograd(const Tensor& input, const Tensor& weight,
                                          const Tensor& bias, bool has_bias);
PT_OPS_API Tensor low_rank_linear_autograd(const Tensor& input, const Tensor& A,
                                        const Tensor& B, const Tensor& bias,
                                        bool has_bias);
PT_OPS_API Tensor to_autograd(const Tensor& t, c10::ScalarType dtype);
PT_OPS_API void tensor_backward(const Tensor& self, const Tensor& gradient = Tensor(),
                             bool retain_graph = false, bool create_graph = false);
PT_OPS_API void clear_autograd_graph(Tensor& tensor);
PT_OPS_API void clear_autograd_graph(std::vector<Tensor>& tensors);
PT_OPS_API void clear_gradient_graph(Tensor& grad);
PT_OPS_API Tensor inverse_autograd(const Tensor& self);
PT_OPS_API Tensor det_autograd(const Tensor& self);
PT_OPS_API Tensor cholesky_autograd(const Tensor& self, bool upper = false);
PT_OPS_API Tensor trace_autograd(const Tensor& self);
PT_OPS_API Tensor flip_autograd(const Tensor& self, c10::IntArrayRef dims);
PT_OPS_API Tensor roll_autograd(const Tensor& self, c10::IntArrayRef shifts, c10::IntArrayRef dims);
PT_OPS_API Tensor repeat_interleave_autograd(const Tensor& self, int64_t repeats, int64_t dim = 0);
PT_OPS_API Tensor cat_autograd(const std::vector<Tensor>& tensors, int64_t dim);
PT_OPS_API Tensor scaled_dot_product_attention_autograd(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const Tensor& attn_mask = Tensor(),
    float dropout_p = 0.0f,
    bool is_causal = false,
    float scale = -1.0f);

} // namespace autograd
} // namespace torch

// Backward functions
#include "torch/csrc/autograd/functions/MathBackward.h"
#include "torch/csrc/autograd/functions/ReduceBackward.h"
#include "torch/csrc/autograd/functions/LinearAlgebraBackward.h"
#include "torch/csrc/autograd/functions/ShapeBackward.h"
#include "torch/csrc/autograd/functions/IndexBackward.h"
#include "torch/csrc/autograd/functions/FusedBackward.h"
#include "torch/csrc/autograd/functions/ConvBackward.h"
#include "torch/csrc/autograd/functions/AttentionBackward.h"
#include "torch/csrc/autograd/functions/ToBackward.h"

#if !defined(PT_PREBUILT_OPS)
#include "torch/csrc/autograd/autograd-inl.h"
#endif
