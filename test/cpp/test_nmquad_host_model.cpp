// ============================================================================
// test_nmquad_host_model.cpp — NM QUAD host code without hardware
// ============================================================================
// 1) Pure column split / gather used by the multi-chip matmul (all platforms).
// 2) End-to-end NMQuadOps (matmul_nmquad, matmul_multi_chip, add, relu) against a
//    host model of the board + dispatcher_nmquad.cpp (non-Windows; see
//    nmquad_fake_board.h).  Real-board validation is a separate, manual step.
//
// Data are small integers, so every product and sum is exact in float32 and the
// device result must equal the FP64 reference bit-for-bit; every column of B is
// distinct, so a misplaced or duplicated column cannot pass.

#include <gtest/gtest.h>

#include "aten/src/ATen/ATen.h"
#include "aten/src/ATen/nmquad/NMQuadOps.h"
#include "nmquad_fake_board.h"

#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace nq = at::nmquad;

namespace {

at::Tensor make_A(int64_t M, int64_t K) {
    at::Tensor t = at::empty({M, K});
    float* p = t.mutable_data_ptr<float>();
    for (int64_t i = 0; i < M; ++i)
        for (int64_t k = 0; k < K; ++k)
            p[i * K + k] = static_cast<float>(((i * 7 + k * 3) % 11) - 5);
    return t;
}

// Column j carries an offset 32*j, so all columns differ.
at::Tensor make_B(int64_t K, int64_t N) {
    at::Tensor t = at::empty({K, N});
    float* p = t.mutable_data_ptr<float>();
    for (int64_t k = 0; k < K; ++k)
        for (int64_t j = 0; j < N; ++j)
            p[k * N + j] = static_cast<float>(((k * 5 + j * 13) % 17) - 8 + 32 * j);
    return t;
}

std::vector<double> ref_matmul(const at::Tensor& A, const at::Tensor& B) {
    const int64_t M = A.size(0), K = A.size(1), N = B.size(1);
    at::Tensor Ac = A.contiguous(), Bc = B.contiguous();
    const float* a = Ac.data_ptr<float>();
    const float* b = Bc.data_ptr<float>();
    std::vector<double> c(static_cast<size_t>(M * N), 0.0);
    for (int64_t i = 0; i < M; ++i)
        for (int64_t j = 0; j < N; ++j) {
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) s += double(a[i * K + k]) * double(b[k * N + j]);
            c[static_cast<size_t>(i * N + j)] = s;
        }
    return c;
}

// Exact comparison (inputs are exactly representable): returns #mismatches, also
// rejects non-finite values explicitly.
int64_t count_mismatches(const at::Tensor& C, const std::vector<double>& ref) {
    EXPECT_EQ(C.numel(), static_cast<int64_t>(ref.size()));
    at::Tensor Cc = C.contiguous();
    const float* c = Cc.data_ptr<float>();
    int64_t bad = 0;
    for (int64_t i = 0; i < C.numel(); ++i) {
        if (!std::isfinite(c[i]) || double(c[i]) != ref[static_cast<size_t>(i)]) ++bad;
    }
    return bad;
}

} // namespace

// ----------------------------------------------------------------------------
// 1) Pure helpers
// ----------------------------------------------------------------------------

TEST(NMQuadColumnSplit, PlanCoversAllColumnsOnce) {
    for (int chips = 1; chips <= 4; ++chips) {
        for (int64_t N : {0, 1, 2, 3, 4, 5, 7, 8, 13, 16, 17}) {
            auto shards = nq::plan_column_shards(N, chips);
            ASSERT_EQ(static_cast<int>(shards.size()), chips);
            const int64_t per_chip = (N + chips - 1) / chips;
            int64_t next = 0;
            for (const auto& s : shards) {
                EXPECT_EQ(s.col_start, next) << "N=" << N << " chips=" << chips;
                EXPECT_GE(s.n_cols, 0);
                EXPECT_LE(s.n_cols, per_chip);
                next = s.col_start + s.n_cols;
            }
            EXPECT_EQ(next, N) << "N=" << N << " chips=" << chips;
        }
    }
    auto s = nq::plan_column_shards(7, 4);   // 2,2,2,1
    EXPECT_EQ(s[3].col_start, 6);
    EXPECT_EQ(s[3].n_cols, 1);
    auto t = nq::plan_column_shards(2, 4);   // 1,1,0,0
    EXPECT_EQ(t[1].n_cols, 1);
    EXPECT_EQ(t[2].n_cols, 0);
    EXPECT_EQ(t[3].n_cols, 0);
}

TEST(NMQuadColumnSplit, SliceColumnsIsRowMajorKxN_i) {
    at::Tensor B = make_B(3, 7);
    at::Tensor S = nq::slice_columns(B, 2, 3);
    ASSERT_EQ(S.size(0), 3);
    ASSERT_EQ(S.size(1), 3);
    const float* b = B.data_ptr<float>();
    const float* s = S.data_ptr<float>();
    for (int64_t k = 0; k < 3; ++k)
        for (int64_t j = 0; j < 3; ++j)
            EXPECT_EQ(s[k * 3 + j], b[k * 7 + 2 + j]);
    // non-contiguous input (transposed view)
    at::Tensor Bt = make_B(7, 3).t();                  // 3 x 7 view
    at::Tensor St = nq::slice_columns(Bt, 4, 3);
    at::Tensor Btc = Bt.contiguous();
    for (int64_t k = 0; k < 3; ++k)
        for (int64_t j = 0; j < 3; ++j)
            EXPECT_EQ(St.data_ptr<float>()[k * 3 + j], Btc.data_ptr<float>()[k * 7 + 4 + j]);
    EXPECT_ANY_THROW(nq::slice_columns(B, 6, 2));      // past the last column
}

TEST(NMQuadColumnSplit, GatherReassemblesEveryColumn) {
    at::Tensor full = make_B(5, 9);
    at::Tensor out = at::zeros({5, 9});
    for (const auto& s : nq::plan_column_shards(9, 4)) {
        if (s.n_cols == 0) continue;
        nq::gather_columns(out, nq::slice_columns(full, s.col_start, s.n_cols), s.col_start);
    }
    for (int64_t i = 0; i < 45; ++i)
        EXPECT_EQ(out.data_ptr<float>()[i], full.data_ptr<float>()[i]) << "flat index " << i;
    EXPECT_ANY_THROW(nq::gather_columns(out, at::zeros({4, 2}), 0));   // wrong rows
    EXPECT_ANY_THROW(nq::gather_columns(out, at::zeros({5, 2}), 8));   // past the end
}

// Column-sharded orchestration with a CPU "chip": checks what every chip receives
// and that the gathered output equals A @ B for 1..4 chips and ragged N.
TEST(NMQuadColumnSplit, ShardedMatmulMatchesReferenceOnCpuChips) {
    for (int chips = 1; chips <= 4; ++chips) {
        for (int64_t N : {1, 2, 3, 5, 7, 8, 13}) {
            const int64_t M = 4, K = 6;
            at::Tensor A = make_A(M, K), B = make_B(K, N);
            std::vector<nq::ColumnShard> seen(static_cast<size_t>(chips), nq::ColumnShard{-1, 0});
            auto cpu_chip = [&](int chip, const at::Tensor& A_full, const at::Tensor& B_slice) {
                EXPECT_EQ(B_slice.size(0), K);
                // record the slice by locating its first column in B (columns are unique)
                const float first = B_slice.data_ptr<float>()[0];
                for (int64_t j = 0; j < N; ++j)
                    if (B.data_ptr<float>()[j] == first) seen[static_cast<size_t>(chip)] = {j, B_slice.size(1)};
                auto r = ref_matmul(A_full, B_slice);
                at::Tensor C = at::empty({A_full.size(0), B_slice.size(1)});
                for (size_t i = 0; i < r.size(); ++i) C.mutable_data_ptr<float>()[i] = static_cast<float>(r[i]);
                return C;
            };
            at::Tensor C = nq::matmul_column_sharded(A, B, chips, cpu_chip);
            EXPECT_EQ(count_mismatches(C, ref_matmul(A, B)), 0) << "chips=" << chips << " N=" << N;
            auto plan = nq::plan_column_shards(N, chips);
            for (int i = 0; i < chips; ++i) {
                if (plan[static_cast<size_t>(i)].n_cols == 0) continue;
                EXPECT_EQ(seen[static_cast<size_t>(i)].col_start, plan[static_cast<size_t>(i)].col_start);
                EXPECT_EQ(seen[static_cast<size_t>(i)].n_cols, plan[static_cast<size_t>(i)].n_cols);
            }
        }
    }
}

TEST(NMQuadColumnSplit, RejectsInvalidMatmulArguments) {
    auto never = [](int, const at::Tensor&, const at::Tensor&) -> at::Tensor {
        ADD_FAILURE() << "chip must not be called";
        return at::Tensor();
    };
    EXPECT_ANY_THROW(nq::matmul_column_sharded(make_A(2, 3), make_B(4, 5), 2, never));   // K mismatch
    EXPECT_ANY_THROW(nq::matmul_column_sharded(at::zeros({2, 3, 1}), make_B(3, 5), 2, never));
    at::Tensor Ad = at::zeros({2, 3}, at::TensorOptions().dtype(c10::ScalarType::Double));
    EXPECT_ANY_THROW(nq::matmul_column_sharded(Ad, make_B(3, 5), 2, never));             // dtype
}

// ----------------------------------------------------------------------------
// 2) Host model of the board (dispatcher_nmquad.cpp protocol)
// ----------------------------------------------------------------------------
#ifndef _WIN32

namespace {

using nmquad_fake::Protocol;
using nmquad_fake::Topology;

// Fresh board + NMQuadHardware with `chips` chips, dispatcher loaded on each.
void boot(int chips, Topology topo) {
    auto& hw = nq::NMQuadHardware::get();
    hw.shutdown();
    nmquad_fake::board().reset(topo, Protocol::Dispatcher);
    ASSERT_TRUE(hw.init(chips));
    ASSERT_EQ(hw.num_chips(), chips);
    for (int i = 0; i < chips; ++i) ASSERT_TRUE(hw.load_dispatcher(i, "dispatcher_nmquad.abs"));
}

} // namespace

TEST(NMQuadHostModel, SingleChipMatmulUsesDispatcherLayout) {
    boot(1, Topology::SharedDDR);
    at::Tensor A = make_A(5, 7), B = make_B(7, 6);
    at::Tensor C = nq::matmul_nmquad(A, B, 0);
    EXPECT_EQ(count_mismatches(C, ref_matmul(A, B)), 0);
    auto& b = nmquad_fake::board();
    ASSERT_EQ(b.log.size(), 1u);
    EXPECT_EQ(b.log[0].op, 1u);
    EXPECT_EQ(b.log[0].w[0], 5u);   // M
    EXPECT_EQ(b.log[0].w[1], 7u);   // K
    EXPECT_EQ(b.log[0].w[2], 6u);   // N
    EXPECT_EQ(b.sync_calls, 0) << "completion must come from the status word, not PL_Sync";
    EXPECT_EQ(b.faults, 0);
}

TEST(NMQuadHostModel, MultiChipMatmulFullOutputAllTopologies) {
    for (Topology topo : {Topology::SharedDDR, Topology::PerClusterWindow}) {
        for (int chips = 2; chips <= 4; ++chips) {
            for (int64_t N : {2, 3, 7, 8, 13}) {
                boot(chips, topo);
                const int64_t M = 3, K = 5;
                at::Tensor A = make_A(M, K), B = make_B(K, N);
                at::Tensor C = nq::matmul_multi_chip(A, B);
                ASSERT_EQ(C.size(0), M);
                ASSERT_EQ(C.size(1), N);
                EXPECT_EQ(count_mismatches(C, ref_matmul(A, B)), 0)
                    << "topology=" << int(topo) << " chips=" << chips << " N=" << N;
                // every chip with columns got exactly its K x N_i slice
                auto plan = nq::plan_column_shards(N, chips);
                auto& log = nmquad_fake::board().log;
                size_t cmd = 0;
                for (int i = 0; i < chips; ++i) {
                    if (plan[static_cast<size_t>(i)].n_cols == 0) continue;
                    ASSERT_LT(cmd, log.size());
                    EXPECT_EQ(log[cmd].cluster, i);                       // chip i's dispatcher
                    EXPECT_EQ(log[cmd].w[0], static_cast<uint32_t>(M));
                    EXPECT_EQ(log[cmd].w[1], static_cast<uint32_t>(K));
                    EXPECT_EQ(log[cmd].w[2], static_cast<uint32_t>(plan[static_cast<size_t>(i)].n_cols));
                    ++cmd;
                }
                EXPECT_EQ(cmd, log.size());
                EXPECT_EQ(nmquad_fake::board().faults, 0);
            }
        }
    }
}

TEST(NMQuadHostModel, TransposedInputAndElementwiseOps) {
    boot(2, Topology::SharedDDR);
    at::Tensor A = make_A(4, 3);
    at::Tensor Bt = make_B(5, 3).t();                    // 3 x 5 non-contiguous
    EXPECT_EQ(count_mismatches(nq::matmul_multi_chip(A, Bt), ref_matmul(A, Bt)), 0);

    at::Tensor x = make_A(3, 4), y = make_B(3, 4);
    at::Tensor s = nq::add_nmquad(x, y, 1);
    at::Tensor r = nq::relu_nmquad(x, 1);
    for (int64_t i = 0; i < 12; ++i) {
        EXPECT_EQ(s.data_ptr<float>()[i], x.data_ptr<float>()[i] + y.data_ptr<float>()[i]);
        EXPECT_EQ(r.data_ptr<float>()[i], std::max(0.0f, x.data_ptr<float>()[i]));
    }
}

TEST(NMQuadHostModel, DeviceErrorsAreReportedNotSilent) {
    boot(1, Topology::SharedDDR);
    const uint32_t args[1] = {0};
    EXPECT_ANY_THROW(nq::NMQuadHardware::get().execute(0, 5 /* no such op */, args, 1, 200));

    boot(1, Topology::SharedDDR);
    nmquad_fake::board().hang = true;                     // dispatcher never completes
    EXPECT_ANY_THROW(nq::NMQuadHardware::get().execute(0, nq::OP_MATMUL, args, 1, 50));

    boot(1, Topology::SharedDDR);
    at::Tensor big = at::zeros({1u << 11, 1u << 10});     // 2M words > 1M-word model window
    EXPECT_ANY_THROW(nq::matmul_nmquad(big, make_B(1u << 10, 1), 0));
}

TEST(NMQuadHostModel, DdrAllocatorRejectsOverflowWithoutMovingPointer) {
    nq::ChipState chip;
    const uint32_t before = chip.data_ptr;
    EXPECT_ANY_THROW(chip.alloc_ddr(static_cast<size_t>(nq::DDR_END)));          // too big
    EXPECT_ANY_THROW(chip.alloc_ddr(static_cast<size_t>(0xFFFFFFFFull) + 16));   // > 32 bit
    EXPECT_EQ(chip.data_ptr, before);
    EXPECT_EQ(chip.alloc_ddr(16), before);
    EXPECT_EQ(chip.data_ptr, before + 16);
}

#endif // !_WIN32
