#pragma once
// ============================================================================
// NMQuadOps.h — Tensor operations dispatched to NM QUAD hardware
// ============================================================================
// Host-side: prepares data, DMA to chip DDR, executes dispatcher, reads back.
// Supports multi-chip parallelism for matmul (column split across chips).
//
// Device contract: nmc_programs/dispatcher_nmquad.cpp (DDR-polling dispatcher,
// float32).  Per-op argument layout (cmd block words 1..n):
//   OP_MATMUL : M, K, N, addr_A, addr_B, addr_C      (C[M,N] = A[M,K] @ B[K,N])
//   OP_ADD    : count, addr_a, addr_b, addr_out
//   OP_RELU   : count, addr_x, addr_y
// See NMQuadHardware::execute() for the command/completion protocol.

#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/nmquad/NMQuadHardware.h"
#include "c10/nmquad/NMQuadAllocator.h"

#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace at {
namespace nmquad {

// ============================================================================
// Dispatcher opcodes (values of nmc_programs/dispatcher_nmquad.cpp)
// ============================================================================
enum NMQuadOpcode : uint32_t {
    OP_NOP           = 0,
    OP_MATMUL        = 1,   // C = A * B (float32)
    OP_ADD           = 2,   // C = A + B
    OP_MUL           = 3,   // C = A * B (element-wise)
    OP_RELU          = 4,   // Y = max(0, X)
    OP_SOFTMAX       = 6,   // Y = softmax(X) (rows)
    OP_RMSNORM       = 7,   // Y = rmsnorm(X) * gamma
    OP_ELEM_SUB      = 8,   // C = A - B
    OP_SCALE         = 9,   // Y = alpha * X
    OP_DONE          = 0xFF // OP_EXIT: dispatcher shutdown
};

// Command block as the dispatcher sees it (32 words per core in DDR)
struct CmdBlock {
    uint32_t opcode;                  // word 0: written last, triggers execution
    uint32_t args[CMD_MAX_ARGS];      // words 1..29: op arguments (layout per op)
    uint32_t status;                  // word 30: 0 busy, 1 done, 2 unknown opcode
    uint32_t watchdog;                // word 31: dispatcher heartbeat
};
static_assert(sizeof(CmdBlock) == CMD_WORDS_PER_CORE * sizeof(uint32_t),
              "CmdBlock must match the 32-word dispatcher command block");

// ============================================================================
// Tensor creation on NM QUAD
// ============================================================================

inline Tensor empty_nmquad(const std::vector<int64_t>& sizes,
                           c10::ScalarType dtype = c10::ScalarType::Float,
                           int chip_id = 0) {
    auto& alloc = c10::nmquad::NMQuadAllocator::get();
    auto opts = TensorOptions()
        .dtype(dtype)
        .device(c10::Device(c10::DeviceType::PrivateUse3, static_cast<c10::DeviceIndex>(chip_id)));
    return at::empty(sizes, opts);
}

// ============================================================================
// Data transfer: host <-> chip DDR (float32 tensors, sizes in 32-bit words)
// ============================================================================

// Upload tensor data to chip DDR, returns DDR word address
inline uint32_t upload_to_chip(const Tensor& t, int chip_id) {
    auto& hw = NMQuadHardware::get();
    Tensor contig = t.contiguous();
    PT_CHECK_MSG(contig.nbytes() % sizeof(uint32_t) == 0,
                 "NM QUAD: tensor byte size must be a multiple of 4, got ", contig.nbytes());
    const size_t words = contig.nbytes() / sizeof(uint32_t);
    const uint32_t addr = hw.alloc_ddr(chip_id, words);
    if (words > 0 && !hw.write_ddr(chip_id, contig.data_ptr(), addr, words)) {
        throw std::runtime_error("NM QUAD: PL_WriteMemBlock failed on chip " +
                                 std::to_string(chip_id));
    }
    return addr;
}

// Download data from chip DDR to host tensor (t must be contiguous)
inline void download_from_chip(Tensor& t, int chip_id, uint32_t addr) {
    auto& hw = NMQuadHardware::get();
    PT_CHECK_MSG(t.is_contiguous(), "NM QUAD: download target must be contiguous");
    PT_CHECK_MSG(t.nbytes() % sizeof(uint32_t) == 0,
                 "NM QUAD: tensor byte size must be a multiple of 4, got ", t.nbytes());
    const size_t words = t.nbytes() / sizeof(uint32_t);
    if (words > 0 && !hw.read_ddr(chip_id, t.mutable_data_ptr(), addr, words)) {
        throw std::runtime_error("NM QUAD: PL_ReadMemBlock failed on chip " +
                                 std::to_string(chip_id));
    }
}

// ============================================================================
// Dispatch operation to chip
// ============================================================================

// Execute one dispatcher command (opcode + args) and wait for completion.
inline void dispatch_op(int chip_id, uint32_t opcode, const uint32_t* args, int nargs) {
    NMQuadHardware::get().execute(chip_id, opcode, args, nargs);
}

// ============================================================================
// Host-side helpers (pure, no hardware): argument checks, column split/gather
// ============================================================================

inline uint32_t checked_u32(int64_t v, const char* what) {
    PT_CHECK_MSG(v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                 "NM QUAD: ", what, " = ", v, " does not fit the 32-bit command block");
    return static_cast<uint32_t>(v);
}

// The dispatcher computes float32 C[M,N] = A[M,K] @ B[K,N].
inline void check_matmul_args(const Tensor& A, const Tensor& B) {
    PT_CHECK_MSG(A.defined() && B.defined(), "NM QUAD matmul: undefined tensor");
    PT_CHECK_MSG(A.dim() == 2 && B.dim() == 2,
                 "NM QUAD matmul: expected 2-D tensors, got ", A.dim(), "-D and ", B.dim(), "-D");
    PT_CHECK_MSG(A.dtype() == c10::ScalarType::Float && B.dtype() == c10::ScalarType::Float,
                 "NM QUAD matmul: only float32 is supported by the dispatcher");
    PT_CHECK_MSG(A.size(1) == B.size(0), "NM QUAD matmul: shapes cannot be multiplied (",
                 A.size(0), "x", A.size(1), " and ", B.size(0), "x", B.size(1), ")");
    checked_u32(A.size(0), "M");
    checked_u32(A.size(1), "K");
    checked_u32(B.size(1), "N");
}

// Column range [col_start, col_start + n_cols) of B / C handled by one chip.
struct ColumnShard {
    int64_t col_start = 0;
    int64_t n_cols = 0;
};

// ceil(N / chips) columns per chip; trailing chips may get fewer or zero columns.
inline std::vector<ColumnShard> plan_column_shards(int64_t N, int chips) {
    PT_CHECK_MSG(chips >= 1, "NM QUAD: chip count must be >= 1, got ", chips);
    PT_CHECK_MSG(N >= 0, "NM QUAD: negative column count ", N);
    std::vector<ColumnShard> shards(static_cast<size_t>(chips));
    const int64_t per_chip = (N + chips - 1) / chips;
    for (int i = 0; i < chips; ++i) {
        const int64_t start = std::min<int64_t>(static_cast<int64_t>(i) * per_chip, N);
        const int64_t end = std::min<int64_t>(start + per_chip, N);
        shards[static_cast<size_t>(i)] = ColumnShard{start, end - start};
    }
    return shards;
}

// Row-major K x n_cols copy of B[:, col_start : col_start + n_cols].
inline Tensor slice_columns(const Tensor& B, int64_t col_start, int64_t n_cols) {
    PT_CHECK_MSG(B.dim() == 2 && B.dtype() == c10::ScalarType::Float,
                 "NM QUAD: slice_columns expects a 2-D float32 tensor");
    const int64_t K = B.size(0), N = B.size(1);
    PT_CHECK_MSG(col_start >= 0 && n_cols >= 0 && col_start + n_cols <= N,
                 "NM QUAD: column slice [", col_start, ", ", col_start + n_cols,
                 ") out of range for N = ", N);
    Tensor Bc = B.contiguous();
    Tensor out = at::empty({K, n_cols}, TensorOptions().dtype(c10::ScalarType::Float));
    const float* src = Bc.data_ptr<float>();
    float* dst = out.mutable_data_ptr<float>();
    for (int64_t k = 0; k < K && n_cols > 0; ++k) {
        std::memcpy(dst + k * n_cols, src + k * N + col_start,
                    static_cast<size_t>(n_cols) * sizeof(float));
    }
    return out;
}

// C[:, col_start : col_start + n] = C_shard (C is row-major M x N, C_shard M x n).
inline void gather_columns(Tensor& C, const Tensor& C_shard, int64_t col_start) {
    PT_CHECK_MSG(C.dim() == 2 && C_shard.dim() == 2 && C.is_contiguous(),
                 "NM QUAD: gather_columns expects 2-D tensors and a contiguous output");
    PT_CHECK_MSG(C.dtype() == c10::ScalarType::Float &&
                 C_shard.dtype() == c10::ScalarType::Float,
                 "NM QUAD: gather_columns expects float32");
    const int64_t M = C.size(0), N = C.size(1), n = C_shard.size(1);
    PT_CHECK_MSG(C_shard.size(0) == M && col_start >= 0 && col_start + n <= N,
                 "NM QUAD: shard ", C_shard.size(0), "x", n, " at column ", col_start,
                 " does not fit output ", M, "x", N);
    Tensor Sc = C_shard.contiguous();
    const float* src = Sc.data_ptr<float>();
    float* dst = C.mutable_data_ptr<float>();
    for (int64_t r = 0; r < M && n > 0; ++r) {
        std::memcpy(dst + r * N + col_start, src + r * n, static_cast<size_t>(n) * sizeof(float));
    }
}

// Column-parallel C = A @ B: chip i gets A and the K x n_i slice of B, returns the
// M x n_i block of C, which is copied into columns [start_i, start_i + n_i) of C.
// `chip_matmul(chip, A, B_slice) -> Tensor` is the device (or a host model of it).
template <typename ChipMatmul>
inline Tensor matmul_column_sharded(const Tensor& A, const Tensor& B, int chips,
                                    ChipMatmul&& chip_matmul) {
    check_matmul_args(A, B);
    const int64_t M = A.size(0);
    const int64_t N = B.size(1);
    Tensor C = at::empty({M, N}, TensorOptions().dtype(c10::ScalarType::Float).device(A.device()));
    const std::vector<ColumnShard> shards = plan_column_shards(N, chips);
    for (int i = 0; i < chips; ++i) {
        const ColumnShard& s = shards[static_cast<size_t>(i)];
        if (s.n_cols == 0) continue;
        Tensor B_slice = slice_columns(B, s.col_start, s.n_cols);
        Tensor C_shard = chip_matmul(i, A, B_slice);
        PT_CHECK_MSG(C_shard.dim() == 2 && C_shard.size(0) == M && C_shard.size(1) == s.n_cols,
                     "NM QUAD: chip ", i, " returned a wrong block shape");
        gather_columns(C, C_shard, s.col_start);
    }
    return C;
}

// ============================================================================
// High-level operations
// ============================================================================

// Matrix multiply on single chip
inline Tensor matmul_nmquad(const Tensor& A, const Tensor& B, int chip_id = 0) {
    auto& hw = NMQuadHardware::get();
    if (!hw.is_initialized()) {
        throw std::runtime_error("NM QUAD not initialized");
    }
    check_matmul_args(A, B);

    const int64_t M = A.size(0);
    const int64_t K = A.size(1);
    const int64_t N = B.size(1);

    // Reset DDR allocator for this operation (synchronous: nothing else lives there)
    hw.reset_ddr(chip_id);

    // Upload A and B
    uint32_t a_addr = upload_to_chip(A, chip_id);
    uint32_t b_addr = upload_to_chip(B, chip_id);

    // Allocate output
    uint32_t c_addr = hw.alloc_ddr(chip_id, static_cast<size_t>(M) * static_cast<size_t>(N));

    // Dispatch: dispatcher_nmquad.cpp op_matmul reads [M, K, N, A, B, C]
    const uint32_t args[6] = {
        checked_u32(M, "M"), checked_u32(K, "K"), checked_u32(N, "N"),
        a_addr, b_addr, c_addr
    };
    dispatch_op(chip_id, OP_MATMUL, args, 6);

    // Download result
    Tensor C = at::empty({M, N}, TensorOptions().dtype(c10::ScalarType::Float).device(A.device()));
    download_from_chip(C, chip_id, c_addr);

    return C;
}

// Multi-chip matmul: split the columns of B (and C) across chips.
// Chips are driven one after another: every call reuses the chip's DDR from
// DATA_AREA_BASE, so this stays correct even if several "chips" share one DDR.
inline Tensor matmul_multi_chip(const Tensor& A, const Tensor& B) {
    auto& hw = NMQuadHardware::get();
    int chips = hw.num_chips();
    if (chips <= 1) return matmul_nmquad(A, B, 0);
    return matmul_column_sharded(A, B, chips,
        [](int chip, const Tensor& A_full, const Tensor& B_slice) {
            return matmul_nmquad(A_full, B_slice, chip);
        });
}

// Element-wise add on chip
inline Tensor add_nmquad(const Tensor& A, const Tensor& B, int chip_id = 0) {
    auto& hw = NMQuadHardware::get();
    PT_CHECK_MSG(A.dtype() == c10::ScalarType::Float && B.dtype() == c10::ScalarType::Float,
                 "NM QUAD add: only float32 is supported by the dispatcher");
    PT_CHECK_MSG(A.numel() == B.numel(), "NM QUAD add: element count mismatch (",
                 A.numel(), " vs ", B.numel(), ")");
    hw.reset_ddr(chip_id);

    uint32_t a_addr = upload_to_chip(A, chip_id);
    uint32_t b_addr = upload_to_chip(B, chip_id);
    size_t words = A.nbytes() / sizeof(uint32_t);
    uint32_t c_addr = hw.alloc_ddr(chip_id, words);

    // op_add reads [count, a, b, out]
    const uint32_t args[4] = { checked_u32(A.numel(), "count"), a_addr, b_addr, c_addr };
    dispatch_op(chip_id, OP_ADD, args, 4);

    Tensor C = at::empty(A.sizes(), TensorOptions().dtype(A.dtype()).device(A.device()));
    download_from_chip(C, chip_id, c_addr);
    return C;
}

// ReLU on chip
inline Tensor relu_nmquad(const Tensor& X, int chip_id = 0) {
    auto& hw = NMQuadHardware::get();
    PT_CHECK_MSG(X.dtype() == c10::ScalarType::Float,
                 "NM QUAD relu: only float32 is supported by the dispatcher");
    hw.reset_ddr(chip_id);

    uint32_t x_addr = upload_to_chip(X, chip_id);
    size_t words = X.nbytes() / sizeof(uint32_t);
    uint32_t y_addr = hw.alloc_ddr(chip_id, words);

    // op_relu reads [count, x, y]
    const uint32_t args[3] = { checked_u32(X.numel(), "count"), x_addr, y_addr };
    dispatch_op(chip_id, OP_RELU, args, 3);

    Tensor Y = at::empty(X.sizes(), TensorOptions().dtype(X.dtype()).device(X.device()));
    download_from_chip(Y, chip_id, y_addr);
    return Y;
}

} // namespace nmquad
} // namespace at
