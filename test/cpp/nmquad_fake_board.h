#pragma once
// ============================================================================
// nmquad_fake_board.h — host-side model of an NM QUAD board for tests
// ============================================================================
// Stands in for libnm_quad_load (PL_* API) on non-Windows hosts, so that
// aten/src/ATen/nmquad/NMQuadOps.h can be exercised without hardware.
// Include in exactly ONE translation unit of an executable (defines the
// extern "C" PL_* functions that NMQuadHardware.h declares on Linux).
//
// Device model = nmc_programs/dispatcher_nmquad.cpp:
//   * each running core polls its 32-word command block at
//     DDR_START + ((cluster << 2) + nm_id) * 32; word 0 = opcode, words 1.. =
//     args, word 30 = status (0 busy, 1 done, 2 unknown opcode), word 31 = watchdog;
//   * OP_MATMUL args [M, K, N, A, B, C]: C[M,N] = A[M,K] @ B[K,N] (float32);
//     OP_ADD [count, a, b, out]; OP_RELU [count, x, y]; others -> status 2;
//   * the dispatcher never calls ncl_hostSync, so PL_Sync only times out.
// The model executes a command synchronously right after the host writes the
// opcode word (an infinitely fast device).
//
// Topologies (the repo is ambiguous about how "chips" map to PL handles):
//   SharedDDR        — all clusters of the board see one DDR (journal 2026-03-24);
//   PerClusterWindow — each cluster sees its own DDR window at the same addresses.
// Protocol IdealLibrary models the device the pre-fix host code assumed (its
// CmdBlock layout at CMD_BLOCK_BASE, completion via PL_Sync) — used only to show
// the split/gather defect in isolation.
// ============================================================================

#ifndef _WIN32

#include "aten/src/ATen/nmquad/NMQuadHardware.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

struct PL_Board { int id; };
struct PL_Access { int cluster; int core; };

namespace nmquad_fake {

enum class Topology { SharedDDR, PerClusterWindow };
enum class Protocol { Dispatcher, IdealLibrary };

struct Command {            // one command as the device decoded it
    int cluster, core;
    uint32_t op;
    uint32_t w[7];          // words 1..7 of the block
};

struct Board {
    static constexpr uint32_t kBase = at::nmquad::DDR_START;
    static constexpr uint32_t kWords = 1u << 20;   // 4 MB DDR window per domain
    Topology topology = Topology::SharedDDR;
    Protocol protocol = Protocol::Dispatcher;
    bool hang = false;                 // dispatcher never completes
    std::vector<uint32_t> mem[4];      // [domain]
    bool running[4][4] = {};           // [cluster][nm_id]
    int sync_calls = 0;
    int faults = 0;                    // device touched memory outside the window
    std::vector<Command> log;
    PL_Board handle{0};

    void reset(Topology t, Protocol p) {
        topology = t; protocol = p; hang = false;
        for (auto& m : mem) m.assign(kWords, 0u);
        std::memset(running, 0, sizeof(running));
        sync_calls = 0; faults = 0; log.clear();
    }
    std::vector<uint32_t>& domain(int cluster) {
        return topology == Topology::SharedDDR ? mem[0] : mem[cluster];
    }
    bool in_window(uint32_t addr, uint64_t words) const {
        return addr >= kBase && static_cast<uint64_t>(addr - kBase) + words <= kWords;
    }
    float getf(std::vector<uint32_t>& m, uint32_t addr) {
        float f; std::memcpy(&f, &m[addr - kBase], 4); return f;
    }
    void setf(std::vector<uint32_t>& m, uint32_t addr, float f) {
        std::memcpy(&m[addr - kBase], &f, 4);
    }

    // op_matmul / op_add / op_relu of dispatcher_nmquad.cpp; false = memory fault
    bool run_op(std::vector<uint32_t>& m, uint32_t op, uint32_t M, uint32_t K, uint32_t N,
                uint32_t A, uint32_t B, uint32_t C) {
        if (M == 0 || N == 0) return true;             // nothing is touched
        if ((K > 0 && (!in_window(A, uint64_t(M) * K) || !in_window(B, uint64_t(K) * N))) ||
            !in_window(C, uint64_t(M) * N)) return false;
        for (uint32_t i = 0; i < M; ++i)
            for (uint32_t j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k)
                    acc += getf(m, A + i * K + k) * getf(m, B + k * N + j);
                setf(m, C + i * N + j, acc);
            }
        (void)op;
        return true;
    }
    bool run_elementwise(std::vector<uint32_t>& m, uint32_t op, uint32_t count,
                         uint32_t x, uint32_t y, uint32_t out) {
        if (count == 0) return true;
        if (!in_window(x, count) || !in_window(out, count) ||
            (op == 2 && !in_window(y, count))) return false;
        for (uint32_t i = 0; i < count; ++i) {
            if (op == 2) setf(m, out + i, getf(m, x + i) + getf(m, y + i));
            else { float v = getf(m, x + i); setf(m, out + i, v > 0.0f ? v : 0.0f); }
        }
        return true;
    }

    // Device reaction to a host write into `cluster`'s view of DDR.
    void step(int cluster) {
        if (hang) return;
        for (int cl = 0; cl < 4; ++cl) {
            if (&domain(cl) != &domain(cluster)) continue;
            for (int co = 0; co < 4; ++co) {
                if (!running[cl][co]) continue;
                std::vector<uint32_t>& m = domain(cl);
                const uint32_t blk = (protocol == Protocol::Dispatcher)
                    ? kBase + static_cast<uint32_t>((cl << 2) + co) * 32u
                    : at::nmquad::CMD_BLOCK_BASE;
                uint32_t* w = &m[blk - kBase];
                if (w[0] == 0) continue;
                if (protocol == Protocol::IdealLibrary && w[1] != 0) continue;  // already done
                Command c{cl, co, w[0], {w[1], w[2], w[3], w[4], w[5], w[6], w[7]}};
                log.push_back(c);
                bool ok = true;
                if (protocol == Protocol::Dispatcher) {
                    w[30] = 0;                                   // busy
                    switch (w[0]) {
                        case 1: ok = run_op(m, 1, w[1], w[2], w[3], w[4], w[5], w[6]); break;
                        case 2: ok = run_elementwise(m, 2, w[1], w[2], w[3], w[4]); break;
                        case 4: ok = run_elementwise(m, 4, w[1], w[2], 0, w[3]); break;
                        default: w[30] = 2; w[0] = 0; continue;  // unknown opcode
                    }
                    if (!ok) { ++faults; w[30] = 2; w[0] = 0; continue; }
                    w[30] = 1;                                   // done
                    w[0] = 0;                                    // ready for next
                } else {
                    // pre-fix host layout: {opcode, status, a, b, c, M, N, K, alpha}
                    if (w[0] == 1) ok = run_op(m, 1, w[5], w[7], w[6], w[2], w[3], w[4]);
                    else if (w[0] == 2) ok = run_elementwise(m, 2, w[5], w[2], w[3], w[4]);
                    else if (w[0] == 4) ok = run_elementwise(m, 4, w[5], w[2], 0, w[4]);
                    if (!ok) ++faults;
                    w[1] = 2;                                    // "done" in that layout
                    w[0] = 0;
                }
            }
        }
    }
};

inline Board& board() {
    static Board b;
    return b;
}

} // namespace nmquad_fake

extern "C" {
int PL_GetBoardCount(unsigned int* n) { *n = 1; return 0; }
int PL_GetBoardDesc(unsigned int idx, PL_Board** b) {
    if (idx != 0) return 1;
    *b = &nmquad_fake::board().handle;
    return 0;
}
int PL_CloseBoardDesc(PL_Board*) { return 0; }
int PL_ResetBoard(PL_Board*) {
    std::memset(nmquad_fake::board().running, 0, sizeof(nmquad_fake::board().running));
    return 0;
}
int PL_LoadInitCode(PL_Board*) { return 0; }
int PL_GetAccess(PL_Board*, PL_CoreNo_t* core, PL_Access** a) {
    if (core->cluster_id < 0 || core->cluster_id > 3 || core->nm_id < 0 || core->nm_id > 3) return 1;
    *a = new PL_Access{core->cluster_id, core->nm_id};
    return 0;
}
int PL_CloseAccess(PL_Access* a) { delete a; return 0; }
int PL_LoadProgramFile(PL_Access* a, const char*) {
    auto& b = nmquad_fake::board();
    b.running[a->cluster][a->core] = true;
    // dispatcher main(): mem[STATUS]=1, mem[WATCHDOG]=0, mem[0]=OP_NOP
    auto& m = b.domain(a->cluster);
    const uint32_t blk = (b.protocol == nmquad_fake::Protocol::Dispatcher)
        ? nmquad_fake::Board::kBase + static_cast<uint32_t>((a->cluster << 2) + a->core) * 32u
        : at::nmquad::CMD_BLOCK_BASE;
    m[blk - nmquad_fake::Board::kBase + 30] = 1;
    m[blk - nmquad_fake::Board::kBase + 31] = 0;
    m[blk - nmquad_fake::Board::kBase + 0] = 0;
    return 0;
}
int PL_ReadMemBlock(PL_Access* a, PL_Word* buf, PL_Addr addr, uint32_t len) {
    auto& b = nmquad_fake::board();
    if (!b.in_window(addr, len)) return 4;  // PL_BADADDRESS
    std::memcpy(buf, &b.domain(a->cluster)[addr - nmquad_fake::Board::kBase], size_t(len) * 4);
    return 0;
}
int PL_WriteMemBlock(PL_Access* a, const PL_Word* buf, PL_Addr addr, uint32_t len) {
    auto& b = nmquad_fake::board();
    if (!b.in_window(addr, len)) return 4;  // PL_BADADDRESS
    std::memcpy(&b.domain(a->cluster)[addr - nmquad_fake::Board::kBase], buf, size_t(len) * 4);
    b.step(a->cluster);
    return 0;
}
int PL_Sync(PL_Access*, int, int*) {
    auto& b = nmquad_fake::board();
    ++b.sync_calls;
    // dispatcher_nmquad.cpp never calls ncl_hostSync: the host side times out.
    return b.protocol == nmquad_fake::Protocol::IdealLibrary ? 0 : 2 /* PL_TIMEOUT */;
}
int PL_SyncArray(PL_Access*, int, PL_Addr, PL_Word, int*, PL_Addr*, PL_Word*) { return 2; }
int PL_SetTimeout(uint32_t) { return 0; }
int PL_GetStatus(PL_Access*, PL_Word* s) { *s = 0; return 0; }
int PL_GetResult(PL_Access*, PL_Word* r) { *r = 0; return 0; }
}

#endif // !_WIN32
