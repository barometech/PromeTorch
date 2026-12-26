#pragma once

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/ReduceOps.h"
#include "aten/src/ATen/native/cpu/MathOps.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"
#include "aten/src/ATen/native/cpu/PromeBLAS.h"
#include "aten/src/ATen/native/cpu/LuLoops.h"
#include "aten/src/ATen/native/cpu/SvdLoops.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#ifdef PT_USE_NMQUAD
#include "aten/src/ATen/nmquad/NMQuadOps.h"
#endif
#include <cmath>
#include <map>
#include <algorithm>
#include <numeric>

namespace at {
namespace native {

namespace detail {
PT_OPS_API void check_same_dtype(const char* op, const Tensor& a, const Tensor& b);
}  // namespace detail
PT_OPS_API Tensor mm(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor mv(const Tensor& self, const Tensor& vec);
PT_OPS_API Tensor bmm(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor dot(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor matmul(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor outer(const Tensor& self, const Tensor& other);
PT_OPS_API Tensor addmm(
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    Scalar beta = 1,
    Scalar alpha = 1
);

// ============================================================================
// Einstein Summation (einsum)
// ============================================================================

namespace einsum_detail {

struct EinsumParsed {
    std::vector<std::string> input_subscripts;
    std::string output_subscript;
    std::vector<char> all_labels;           // unique labels in order
    std::vector<char> contraction_labels;   // labels NOT in output
    std::vector<char> free_labels;          // labels IN output
};

inline EinsumParsed parse_einsum(const std::string& equation) {
    EinsumParsed result;

    // Split on "->"
    size_t arrow = equation.find("->");
    std::string lhs, rhs;
    if (arrow != std::string::npos) {
        lhs = equation.substr(0, arrow);
        rhs = equation.substr(arrow + 2);
    } else {
        lhs = equation;
        // Implicit output: sorted free indices
        // (indices that appear exactly once)
        rhs = ""; // will compute below
    }

    // Remove spaces
    lhs.erase(std::remove(lhs.begin(), lhs.end(), ' '), lhs.end());
    rhs.erase(std::remove(rhs.begin(), rhs.end(), ' '), rhs.end());

    // Split input subscripts on ","
    std::string current;
    for (char c : lhs) {
        if (c == ',') {
            result.input_subscripts.push_back(current);
            current.clear();
        } else {
            current += c;
        }
    }
    result.input_subscripts.push_back(current);

    // Collect all unique labels
    std::map<char, int> label_count;
    for (const auto& sub : result.input_subscripts) {
        for (char c : sub) {
            label_count[c]++;
            if (std::find(result.all_labels.begin(), result.all_labels.end(), c) == result.all_labels.end()) {
                result.all_labels.push_back(c);
            }
        }
    }

    // Compute implicit output if needed
    if (arrow == std::string::npos) {
        std::vector<char> sorted_labels;
        for (char c : result.all_labels) {
            if (label_count[c] == 1) {
                sorted_labels.push_back(c);
            }
        }
        std::sort(sorted_labels.begin(), sorted_labels.end());
        rhs = std::string(sorted_labels.begin(), sorted_labels.end());
    }

    result.output_subscript = rhs;

    // Contraction labels = all_labels - output labels
    for (char c : result.all_labels) {
        if (rhs.find(c) != std::string::npos) {
            result.free_labels.push_back(c);
        } else {
            result.contraction_labels.push_back(c);
        }
    }

    return result;
}
PT_OPS_API void validate_einsum(const EinsumParsed& p, const std::vector<Tensor>& tensors);
PT_OPS_API bool two_operand_simple_contraction(const EinsumParsed& p, const Tensor& a, const Tensor& b);

} // namespace einsum_detail

// Forward declaration of the full-featured einsum implementation
// (defined in Einsum.h, which must be included after LinearAlgebra.h).
PT_OPS_API Tensor einsum_impl(const std::string& equation, const std::vector<Tensor>& operands);
PT_OPS_API Tensor einsum(const std::string& equation, const std::vector<Tensor>& tensors);

// ============================================================================
// LU Decomposition with partial pivoting
// Returns L (lower triangular, unit diagonal), U (upper triangular), P (permutation)
// ============================================================================

struct LUResult {
    Tensor L, U, P;
};
#ifdef PT_USE_CUDA
inline LUResult to_device_result(LUResult r, int device) {
    for (Tensor* t : {&r.L, &r.U, &r.P}) if (t->defined()) *t = at::to_cuda(*t, device);
    return r;
}
#endif
PT_OPS_API LUResult lu(const Tensor& self);

// ============================================================================
// Matrix Inverse via LU decomposition
// A^{-1} = solve(A, I)
// ============================================================================

PT_OPS_API Tensor solve(const Tensor& A, const Tensor& b);
PT_OPS_API Tensor inverse(const Tensor& self);
PT_OPS_API Tensor solve(const Tensor& A, const Tensor& b);
PT_OPS_API Tensor det(const Tensor& self);
PT_OPS_API Tensor cholesky(const Tensor& self, bool upper = false);

// ============================================================================
// QR decomposition via Householder reflections
// A = Q @ R
// ============================================================================

struct QRResult {
    Tensor Q, R;
};
#ifdef PT_USE_CUDA
inline QRResult to_device_result(QRResult r, int device) {
    for (Tensor* t : {&r.Q, &r.R}) if (t->defined()) *t = at::to_cuda(*t, device);
    return r;
}
#endif
PT_OPS_API QRResult qr(const Tensor& self);
PT_OPS_API Tensor trace(const Tensor& self);
PT_OPS_API Tensor cross(const Tensor& self, const Tensor& other, int64_t dim = -1);
PT_OPS_API Tensor matrix_norm(const Tensor& self, double ord = 2.0);

// ============================================================================
// Least Squares (lstsq) — solve min ||Ax - b||_2 via QR
// ============================================================================

PT_OPS_API Tensor pinverse(const Tensor& self, double rcond);   // defined below (used by lstsq)
PT_OPS_API Tensor lstsq(const Tensor& A, const Tensor& b);

// ============================================================================
// SVD — Singular Value Decomposition via Jacobi one-sided method
// A = U @ diag(S) @ Vh
// ============================================================================

struct SVDResult {
    Tensor U, S, Vh;
};
#ifdef PT_USE_CUDA
inline SVDResult to_device_result(SVDResult r, int device) {
    for (Tensor* t : {&r.U, &r.S, &r.Vh}) if (t->defined()) *t = at::to_cuda(*t, device);
    return r;
}
#endif
PT_OPS_API SVDResult svd(const Tensor& self, bool full_matrices = true);
PT_OPS_API Tensor pinverse(const Tensor& self, double rcond = 1e-15);

// ============================================================================
// Eigenvalue decomposition (eig) — symmetric matrices via Jacobi rotation
// Returns (eigenvalues, eigenvectors)
// ============================================================================

struct EigResult {
    Tensor eigenvalues;
    Tensor eigenvectors;
};
#ifdef PT_USE_CUDA
inline EigResult to_device_result(EigResult r, int device) {
    for (Tensor* t : {&r.eigenvalues, &r.eigenvectors}) if (t->defined()) *t = at::to_cuda(*t, device);
    return r;
}
#endif
PT_OPS_API EigResult eig(const Tensor& self);
PT_OPS_API SVDResult randomized_svd(const Tensor& self, int64_t k,
                                int64_t oversampling = 10, int64_t n_iter = 2);
PT_OPS_API SVDResult lanczos_svd(const Tensor& self, int64_t k,
                             int64_t max_iter = 100, double tol = 1e-6);

// ============================================================================
// Fast SVD dispatch — automatically selects the best algorithm
//   method="auto"       : randomized if k < min(m,n)/4, else full Jacobi
//   method="randomized" : Halko-Martinsson-Tropp randomized SVD
//   method="lanczos"    : Lanczos bidiagonalization
//   method="full"       : existing Jacobi rotation (O(n^3))
// ============================================================================

inline SVDResult svd_fast(const Tensor& self, int64_t k = -1,
                          const std::string& method = "auto") {
    PT_CHECK_MSG(self.dim() == 2, "svd_fast requires 2D tensor");

    int64_t m = self.size(0);
    int64_t n = self.size(1);
    int64_t min_mn = std::min(m, n);

    if (k < 0) k = min_mn;  // full SVD
    PT_CHECK_MSG(k <= min_mn,
        "svd_fast: k=", k, " exceeds min(m,n)=", min_mn);

    if (method == "randomized" || (method == "auto" && k < min_mn / 4)) {
        return randomized_svd(self, k);
    } else if (method == "lanczos") {
        return lanczos_svd(self, k);
    } else {
        // Full Jacobi SVD, then truncate to k if needed
        auto result = svd(self, false);
        if (k < min_mn) {
            return {
                result.U.narrow(1, 0, k).contiguous(),
                result.S.narrow(0, 0, k).contiguous(),
                result.Vh.narrow(0, 0, k).contiguous()
            };
        }
        return result;
    }
}
PT_OPS_API Tensor low_rank_approx(const Tensor& self, int64_t k);

// ============================================================================
// Weight compression via SVD — replace W[m,n] with {A[m,r], B[r,n]}
// Forward: input[batch, n] @ B^T @ A^T — two smaller matmuls
// When rank << min(m,n), inference is significantly faster.
// ============================================================================

struct CompressedWeight {
    Tensor A;  // [m, rank]
    Tensor B;  // [rank, n]

    // Apply compressed weight: input[batch, n] -> output[batch, m]
    // Equivalent to input @ W^T where W ≈ A @ B
    Tensor forward(const Tensor& input) const {
        PT_CHECK_MSG(input.dim() == 2, "CompressedWeight::forward requires 2D input");
        // input @ B^T @ A^T = input @ (A @ B)^T
        Tensor tmp = mm(input, B.t());  // [batch, rank]
        return mm(tmp, A.t());          // [batch, m]
    }

    // Reconstruct the approximate weight matrix W ≈ A @ B
    Tensor reconstruct() const {
        return mm(A, B);  // [m, n]
    }
};
#ifdef PT_USE_CUDA
inline CompressedWeight to_device_result(CompressedWeight r, int device) {
    for (Tensor* t : {&r.A, &r.B}) if (t->defined()) *t = at::to_cuda(*t, device);
    return r;
}
#endif
PT_OPS_API CompressedWeight compress_weight(const Tensor& W, int64_t rank);

} // namespace native
} // namespace at

// Pull in the full einsum implementation AFTER LinearAlgebra.h defines bmm /
// permute etc. Forward-declared `einsum_impl` above resolves to this inline
// definition. Included here (not at the top) to avoid a circular dependency:
// Einsum.h itself needs bmm/mm/permute from this file.
#include "aten/src/ATen/native/cpu/Einsum.h"

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/LinearAlgebra-inl.h"
#endif
