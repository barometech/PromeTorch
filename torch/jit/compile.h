#pragma once
// ============================================================================
// torch::jit — torch.compile-style tracing JIT for PromeTorch (CPU prototype)
// ============================================================================
//
// Approach (Option A: IR-less replay):
//   1. trace: A function f: Tensor -> Tensor is invoked exactly once with an
//      example input. Inside f the user must call jit::traced_* variants of
//      ops (e.g. jit::traced_add, jit::traced_mul). Those record an OpRecord
//      onto a thread-local Recorder while still computing the eager result so
//      the trace produces a valid output.
//   2. fuse: After tracing we scan for chains of element-wise ops (add/sub/
//      mul/div/relu/sigmoid/tanh/exp/log) and merge them into a single
//      FUSED_EWISE record that carries a list of micro-ops. Fused records
//      avoid intermediate buffer allocations and execute as one OMP loop.
//   3. execute: On replay we walk the (post-fusion) trace. Each call returns
//      its own output tensor; a CompiledFn may be called from several threads.
//
// Supported ops (traced_*): add, sub, mul, div, mm, matmul, relu, sigmoid,
// tanh, exp, log, softmax, linear (= mm + bias add).
//
// Limitations:
//   * f must be straight-line (single Tensor -> Tensor). No control flow.
//   * Inference only: a call that would need a gradient throws.
//   * CPU and float32 only, and only the traced input shape: anything else
//     throws. compile() replays the trace on a second input and throws when f
//     used untraced ops or its control flow depends on the data.
//   * mm/matmul/softmax are NOT fused with element-wise neighbours.
//   * The user must call jit::traced_* helpers; raw Tensor operators are not
//     hooked. This keeps the prototype small and avoids modifying Tensor.h.
// ============================================================================

// NOTE: Include "aten/src/ATen/ATen.h" (or torch/nn/nn.h) BEFORE this header.
// We rely on at::Tensor methods (add/mul/relu/...) being declared/defined.
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"

#include "torch/csrc/autograd/grad_mode.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Threshold (element count) above which CompiledFn tries the codegen path.
// Can be overridden at compile time or at runtime via PROMETORCH_JIT_THRESH.
#ifndef PROMETORCH_JIT_CODEGEN_THRESHOLD
    #define PROMETORCH_JIT_CODEGEN_THRESHOLD 100000
#endif

namespace torch {
namespace jit {

// ============================================================================
// Op tag
// ============================================================================
enum class Op : uint8_t {
    // Element-wise (fusable)
    ADD_T,    // out = a + b   (tensor, tensor)
    SUB_T,    // out = a - b
    MUL_T,    // out = a * b
    DIV_T,    // out = a / b
    ADD_S,    // out = a + s   (tensor, scalar)
    SUB_S,    // out = a - s
    MUL_S,    // out = a * s
    DIV_S,    // out = a / s
    RELU,
    SIGMOID,
    TANH,
    EXP,
    LOG,

    // Non-fusable
    MM,        // a @ b  (2D)
    MATMUL,    // alias of MM for 2D in this prototype
    SOFTMAX,   // softmax along last dim
    LINEAR,    // x @ W^T + b

    // Synthetic
    FUSED_EWISE
};

inline bool is_unary_ewise(Op o) {
    return o == Op::RELU || o == Op::SIGMOID || o == Op::TANH ||
           o == Op::EXP  || o == Op::LOG;
}
inline bool is_scalar_ewise(Op o) {
    return o == Op::ADD_S || o == Op::SUB_S || o == Op::MUL_S || o == Op::DIV_S;
}
inline bool is_binary_tensor_ewise(Op o) {
    return o == Op::ADD_T || o == Op::SUB_T || o == Op::MUL_T || o == Op::DIV_T;
}
inline bool is_fusable(Op o) {
    return is_unary_ewise(o) || is_scalar_ewise(o) || is_binary_tensor_ewise(o);
}

// ============================================================================
// Op record
// ============================================================================
struct MicroOp {
    Op op;
    float scalar = 0.0f;     // for *_S ops
    int64_t rhs_value_id = -1; // for *_T ops, id of the second tensor input
};

// ----------------------------------------------------------------------------
// Runtime hook for the C++ codegen backend. torch/jit/codegen_cpp.h registers
// itself here on first inclusion so compile.h has no hard dependency on the
// codegen implementation (which needs dlopen / filesystem / subprocess).
//
// The hook takes a chain and returns a compiled kernel function pointer or
// nullptr on failure (interpreter fallback will be used).
// ----------------------------------------------------------------------------
using CodegenFusedKernelFn = void (*)(const float** inputs, int num_inputs,
                                      float* output, int64_t n);
using CodegenHookFn = CodegenFusedKernelFn (*)(const std::vector<MicroOp>&);

inline CodegenHookFn& codegen_hook() {
    static CodegenHookFn hook = nullptr;
    return hook;
}

// Decide whether codegen is allowed at runtime. Controlled by env var
// PROMETORCH_JIT (on/off) and minimum tensor size PROMETORCH_JIT_THRESH.
inline bool codegen_enabled(int64_t n) {
    static const bool s_off = [](){
        const char* v = std::getenv("PROMETORCH_JIT");
        return v && (std::strcmp(v, "0") == 0 ||
                     std::strcmp(v, "off") == 0 ||
                     std::strcmp(v, "OFF") == 0);
    }();
    if (s_off) return false;
    static const int64_t s_thresh = [](){
        const char* v = std::getenv("PROMETORCH_JIT_THRESH");
        if (!v || !*v) return int64_t(PROMETORCH_JIT_CODEGEN_THRESHOLD);
        char* end = nullptr;
        long long x = std::strtoll(v, &end, 10);
        return (end && *end == '\0' && x > 0)
            ? int64_t(x) : int64_t(PROMETORCH_JIT_CODEGEN_THRESHOLD);
    }();
    return n >= s_thresh && codegen_hook() != nullptr;
}

struct OpRecord {
    Op op;
    std::vector<int64_t> input_ids;  // value-ids of inputs
    int64_t output_id;               // value-id of output
    float scalar = 0.0f;             // for *_S ops
    std::vector<int64_t> out_shape;  // shape of the output

    // For FUSED_EWISE: chain of micro-ops applied left-to-right.
    // The base input (input_ids[0]) flows through each micro-op; for *_T
    // micro-ops, the second operand is identified via micro.rhs_value_id and
    // also appears in input_ids (so the executor can resolve it).
    std::vector<MicroOp> chain;
};

// ============================================================================
// Recorder (thread-local active tracer)
// ============================================================================
class Recorder {
public:
    int64_t next_id = 0;
    std::vector<OpRecord> records;

    // Map from value-id to its captured shape during tracing.
    std::vector<std::vector<int64_t>> shape_of;

    // For inputs that are NOT produced by ops (e.g. captured constants like
    // weight matrices), we keep a direct Tensor reference so replay can use
    // them.
    std::vector<at::Tensor> external_tensors;
    std::vector<bool> is_external;  // parallel to value-ids

    int64_t input_id = -1;   // value-id of the traced input
    int64_t output_id = -1;  // value-id of the traced output

    int64_t new_id(const std::vector<int64_t>& shape, bool external,
                   const at::Tensor& t = at::Tensor()) {
        int64_t id = next_id++;
        shape_of.push_back(shape);
        is_external.push_back(external);
        external_tensors.push_back(external ? t : at::Tensor());
        return id;
    }
};

inline Recorder*& current_recorder() {
    thread_local Recorder* rec = nullptr;
    return rec;
}

inline bool tracing_active() { return current_recorder() != nullptr; }

// ============================================================================
// TracedTensor — thin wrapper that carries a value-id alongside an eager
// Tensor. Returned by traced_* helpers. Convertible to at::Tensor for
// passing into eager ops or for the user's final return.
// ============================================================================
struct TracedTensor {
    at::Tensor value;     // eager-computed value (used during trace)
    int64_t id = -1;      // value-id in the recorder

    TracedTensor() = default;
    TracedTensor(at::Tensor v, int64_t i) : value(std::move(v)), id(i) {}

    // Implicit conversion so `return x;` from f works when f returns Tensor.
    operator at::Tensor() const { return value; }
};

// Wrap a raw tensor as a "constant" tracer value (for closed-over weights).
inline TracedTensor traced_const(const at::Tensor& t) {
    PT_CHECK_MSG(t.defined() && t.is_cpu() && t.dtype() == c10::ScalarType::Float,
                 "jit: captured tensors must be float32 CPU tensors");
    auto* rec = current_recorder();
    if (!rec) return TracedTensor(t, -1);
    int64_t id = rec->new_id(std::vector<int64_t>(t.sizes().begin(),
                                                  t.sizes().end()),
                             /*external=*/true, t);
    return TracedTensor(t, id);
}

// Mark the input value. Called by compile() before invoking f.
inline TracedTensor traced_input(const at::Tensor& t) {
    auto* rec = current_recorder();
    int64_t id = rec->new_id(std::vector<int64_t>(t.sizes().begin(),
                                                  t.sizes().end()),
                             /*external=*/false);
    rec->input_id = id;
    return TracedTensor(t, id);
}

// ============================================================================
// Helpers to record an op with one or two TracedTensor inputs.
// ============================================================================
namespace detail {

inline int64_t resolve_id(const TracedTensor& t) {
    if (t.id >= 0) return t.id;
    // Tensor came from outside the trace — register as a constant.
    return traced_const(t.value).id;
}

inline TracedTensor record(Op op, at::Tensor result,
                           std::vector<int64_t> in_ids,
                           float scalar = 0.0f) {
    auto* rec = current_recorder();
    std::vector<int64_t> out_shape(result.sizes().begin(), result.sizes().end());
    int64_t out_id = rec->new_id(out_shape, /*external=*/false);
    OpRecord r;
    r.op = op;
    r.input_ids = std::move(in_ids);
    r.output_id = out_id;
    r.scalar = scalar;
    r.out_shape = std::move(out_shape);
    rec->records.push_back(std::move(r));
    return TracedTensor(std::move(result), out_id);
}

} // namespace detail

// ============================================================================
// traced_* op API
// ============================================================================
inline TracedTensor traced_add(const TracedTensor& a, const TracedTensor& b) {
    if (!tracing_active()) return TracedTensor(a.value.add(b.value), -1);
    int64_t aid = detail::resolve_id(a), bid = detail::resolve_id(b);
    return detail::record(Op::ADD_T, a.value.add(b.value), {aid, bid});
}
inline TracedTensor traced_sub(const TracedTensor& a, const TracedTensor& b) {
    if (!tracing_active()) return TracedTensor(a.value.sub(b.value), -1);
    int64_t aid = detail::resolve_id(a), bid = detail::resolve_id(b);
    return detail::record(Op::SUB_T, a.value.sub(b.value), {aid, bid});
}
inline TracedTensor traced_mul(const TracedTensor& a, const TracedTensor& b) {
    if (!tracing_active()) return TracedTensor(a.value.mul(b.value), -1);
    int64_t aid = detail::resolve_id(a), bid = detail::resolve_id(b);
    return detail::record(Op::MUL_T, a.value.mul(b.value), {aid, bid});
}
inline TracedTensor traced_div(const TracedTensor& a, const TracedTensor& b) {
    if (!tracing_active()) return TracedTensor(a.value.div(b.value), -1);
    int64_t aid = detail::resolve_id(a), bid = detail::resolve_id(b);
    return detail::record(Op::DIV_T, a.value.div(b.value), {aid, bid});
}

inline TracedTensor traced_add(const TracedTensor& a, float s) {
    if (!tracing_active()) return TracedTensor(a.value.add(at::Scalar(s)), -1);
    return detail::record(Op::ADD_S, a.value.add(at::Scalar(s)),
                          {detail::resolve_id(a)}, s);
}
inline TracedTensor traced_sub(const TracedTensor& a, float s) {
    if (!tracing_active()) return TracedTensor(a.value.sub(at::Scalar(s)), -1);
    return detail::record(Op::SUB_S, a.value.sub(at::Scalar(s)),
                          {detail::resolve_id(a)}, s);
}
inline TracedTensor traced_mul(const TracedTensor& a, float s) {
    if (!tracing_active()) return TracedTensor(a.value.mul(at::Scalar(s)), -1);
    return detail::record(Op::MUL_S, a.value.mul(at::Scalar(s)),
                          {detail::resolve_id(a)}, s);
}
inline TracedTensor traced_div(const TracedTensor& a, float s) {
    if (!tracing_active()) return TracedTensor(a.value.div(at::Scalar(s)), -1);
    return detail::record(Op::DIV_S, a.value.div(at::Scalar(s)),
                          {detail::resolve_id(a)}, s);
}

inline TracedTensor traced_relu(const TracedTensor& a) {
    if (!tracing_active()) return TracedTensor(a.value.relu(), -1);
    return detail::record(Op::RELU, a.value.relu(), {detail::resolve_id(a)});
}
inline TracedTensor traced_sigmoid(const TracedTensor& a) {
    if (!tracing_active()) return TracedTensor(a.value.sigmoid(), -1);
    return detail::record(Op::SIGMOID, a.value.sigmoid(),
                          {detail::resolve_id(a)});
}
inline TracedTensor traced_tanh(const TracedTensor& a) {
    if (!tracing_active()) return TracedTensor(a.value.tanh(), -1);
    return detail::record(Op::TANH, a.value.tanh(), {detail::resolve_id(a)});
}
inline TracedTensor traced_exp(const TracedTensor& a) {
    if (!tracing_active()) return TracedTensor(a.value.exp(), -1);
    return detail::record(Op::EXP, a.value.exp(), {detail::resolve_id(a)});
}
inline TracedTensor traced_log(const TracedTensor& a) {
    if (!tracing_active()) return TracedTensor(a.value.log(), -1);
    return detail::record(Op::LOG, a.value.log(), {detail::resolve_id(a)});
}

inline TracedTensor traced_mm(const TracedTensor& a, const TracedTensor& b) {
    if (!tracing_active()) return TracedTensor(a.value.mm(b.value), -1);
    return detail::record(Op::MM, a.value.mm(b.value),
                          {detail::resolve_id(a), detail::resolve_id(b)});
}
inline TracedTensor traced_matmul(const TracedTensor& a, const TracedTensor& b) {
    if (!tracing_active()) return TracedTensor(a.value.matmul(b.value), -1);
    return detail::record(Op::MATMUL, a.value.matmul(b.value),
                          {detail::resolve_id(a), detail::resolve_id(b)});
}

// Softmax along last dim.
inline TracedTensor traced_softmax(const TracedTensor& a) {
    // Eager fallback compute via exp/sum/div on last dim.
    auto x = a.value.contiguous();
    auto m = std::get<0>(x.max(x.dim() - 1, /*keepdim=*/true));
    auto e = (x.sub(m)).exp();
    auto s = e.sum(x.dim() - 1, /*keepdim=*/true);
    auto y = e.div(s);
    if (!tracing_active()) return TracedTensor(y, -1);
    return detail::record(Op::SOFTMAX, y, {detail::resolve_id(a)});
}

// linear(x, W, b): x @ W^T + b
inline TracedTensor traced_linear(const TracedTensor& x, const TracedTensor& W,
                                  const TracedTensor& b) {
    auto y = x.value.mm(W.value.t().contiguous()).add(b.value);
    if (!tracing_active()) return TracedTensor(y, -1);
    return detail::record(Op::LINEAR, y,
                          {detail::resolve_id(x), detail::resolve_id(W),
                           detail::resolve_id(b)});
}

// ============================================================================
// Fusion pass: collapse maximal runs of fusable ops that form a linear chain
// (output of op[i] is the sole consumer's input on op[i+1]).
// ============================================================================
// A chain runs as one flat loop, so every operand must have the output's shape;
// ops that broadcast stay separate and are replayed by the eager kernels.
inline std::vector<OpRecord> fuse(const std::vector<OpRecord>& in,
                                  int64_t output_id,
                                  const std::vector<std::vector<int64_t>>& shape_of) {
    auto fusable = [&](const OpRecord& r) {
        if (!is_fusable(r.op)) return false;
        for (auto id : r.input_ids) if (shape_of[id] != r.out_shape) return false;
        return true;
    };
    // Count consumer references for each value-id.
    int64_t max_id = 0;
    for (const auto& r : in) {
        for (auto i : r.input_ids) max_id = std::max(max_id, i);
        max_id = std::max(max_id, r.output_id);
    }
    std::vector<int> use_count(max_id + 1, 0);
    for (const auto& r : in) for (auto i : r.input_ids) use_count[i]++;
    if (output_id >= 0) use_count[output_id]++; // pin the final output

    std::vector<OpRecord> out;
    out.reserve(in.size());

    size_t i = 0;
    while (i < in.size()) {
        const auto& r0 = in[i];
        if (!fusable(r0)) { out.push_back(r0); ++i; continue; }

        // Start a fused chain seeded by r0. base value-id = r0.input_ids[0].
        OpRecord fused;
        fused.op = Op::FUSED_EWISE;
        fused.input_ids.push_back(r0.input_ids[0]);
        if (is_binary_tensor_ewise(r0.op)) {
            fused.input_ids.push_back(r0.input_ids[1]);
        }
        MicroOp m0; m0.op = r0.op; m0.scalar = r0.scalar;
        if (is_binary_tensor_ewise(r0.op)) m0.rhs_value_id = r0.input_ids[1];
        fused.chain.push_back(m0);
        fused.output_id = r0.output_id;
        fused.out_shape = r0.out_shape;

        // Try to extend.
        size_t j = i + 1;
        while (j < in.size()) {
            const auto& rj = in[j];
            if (!fusable(rj)) break;
            // The chain-head value (current output) must feed rj as its
            // FIRST input, and must have only one consumer (this op), AND
            // shape must be unchanged.
            int64_t head = fused.output_id;
            if (rj.input_ids.empty() || rj.input_ids[0] != head) break;
            if (use_count[head] != 1) break;
            if (rj.out_shape != fused.out_shape) break;

            MicroOp mj; mj.op = rj.op; mj.scalar = rj.scalar;
            if (is_binary_tensor_ewise(rj.op)) {
                mj.rhs_value_id = rj.input_ids[1];
                fused.input_ids.push_back(rj.input_ids[1]);
            }
            fused.chain.push_back(mj);
            fused.output_id = rj.output_id;
            ++j;
        }

        out.push_back(std::move(fused));
        i = j;
    }
    return out;
}

// ============================================================================
// Run a whole fused chain in a single OMP parallel region. Each thread walks
// its slice of the output through every micro-op, so intermediates stay in
// L1/registers — no per-op kernel launch, no per-op memory round-trip.
// ============================================================================
// Encode each micro-op as a small POD so the inner loop reads just 16 bytes
// per op and the compiler has a chance to predict / unroll.
struct CompiledMicro {
    uint8_t op;            // matches Op enum (cast)
    float scalar;          // scalar payload (also used as zero for unaries)
    const float* rhs;      // null for non-binary ops
};

inline void run_fused_chain(const std::vector<CompiledMicro>& chain,
                            const float* __restrict__ base,
                            float* __restrict__ out, int64_t n) {
    const size_t L = chain.size();
    const CompiledMicro* __restrict__ ops = chain.data();

    auto kernel = [&](int64_t start, int64_t end) {
        for (int64_t k = start; k < end; ++k) {
            float v = base[k];
            for (size_t i = 0; i < L; ++i) {
                const CompiledMicro& m = ops[i];
                switch (static_cast<Op>(m.op)) {
                    case Op::ADD_T: v = v + m.rhs[k]; break;
                    case Op::SUB_T: v = v - m.rhs[k]; break;
                    case Op::MUL_T: v = v * m.rhs[k]; break;
                    case Op::DIV_T: v = v / m.rhs[k]; break;
                    case Op::ADD_S: v = v + m.scalar; break;
                    case Op::SUB_S: v = v - m.scalar; break;
                    case Op::MUL_S: v = v * m.scalar; break;
                    case Op::DIV_S: v = v / m.scalar; break;
                    case Op::RELU: v = v < 0.0f ? 0.0f : v; break;   // NaN stays NaN
                    case Op::SIGMOID: v = 1.0f / (1.0f + std::exp(-v)); break;
                    case Op::TANH: v = std::tanh(v); break;
                    case Op::EXP: v = std::exp(v); break;
                    case Op::LOG: v = std::log(v); break;
                    default: break;
                }
            }
            out[k] = v;
        }
    };

    // OMP only pays off for large n; serial for small.
#ifdef _OPENMP
    if (n >= 4096) {
        #pragma omp parallel
        {
            int nth = omp_get_num_threads();
            int tid = omp_get_thread_num();
            int64_t chunk = (n + nth - 1) / nth;
            int64_t s = tid * chunk;
            int64_t e = std::min<int64_t>(s + chunk, n);
            if (s < e) kernel(s, e);
        }
        return;
    }
#endif
    kernel(0, n);
}

// ============================================================================
// CompiledFn — owns the (post-fusion) trace and replays it.
// ============================================================================
class CompiledFn {
public:
    CompiledFn() = default;

    // Internal state populated by compile().
    std::vector<OpRecord> program;
    std::vector<at::Tensor> externals;        // by value-id
    std::vector<bool> is_external;            // by value-id
    std::vector<std::vector<int64_t>> shapes; // by value-id
    int64_t input_id = -1;
    int64_t output_id = -1;
    int64_t value_count = 0;
    size_t original_trace_len = 0;

    // Per-record native kernel, resolved once by compile(): 1 = kernel loaded,
    // 0 = the interpreter is used (small tensor, no codegen, compiler failed).
    std::vector<int8_t> codegen_state;
    std::vector<CodegenFusedKernelFn> codegen_kernels;

    size_t trace_len() const { return program.size(); }
    size_t raw_trace_len() const { return original_trace_len; }

    at::Tensor operator()(const at::Tensor& input) const {
        PT_CHECK_MSG(input.defined() && input.is_cpu() && input.dtype() == c10::ScalarType::Float,
                     "jit: input must be a float32 CPU tensor");
        PT_CHECK_MSG(input.sizes().vec() == shapes[input_id],
                     "jit: input shape differs from the traced one; compile() again for this shape");
        if (torch::autograd::GradMode::is_enabled()) {
            bool tracked = input.requires_grad();
            for (int64_t i = 0; i < value_count; ++i)
                tracked = tracked || (is_external[i] && externals[i].requires_grad());
            PT_CHECK_MSG(!tracked, "jit: compiled functions are inference only and record no gradient; "
                                   "call under torch::autograd::NoGradGuard");
        }

        std::vector<at::Tensor> values(value_count);   // by value-id
        for (int64_t i = 0; i < value_count; ++i) {
            if (is_external[i]) values[i] = externals[i];
        }
        values[input_id] = input;

        for (size_t pi = 0; pi < program.size(); ++pi) {
            const auto& r = program[pi];
            auto in = [&](size_t k) -> const at::Tensor& { return values[r.input_ids[k]]; };
            switch (r.op) {
                case Op::FUSED_EWISE: {
                    at::Tensor out = at::empty(r.out_shape);
                    const int64_t n = out.numel();
                    // ins[0] = base, then the rhs of each binary micro-op in chain order
                    std::vector<at::Tensor> hold;
                    std::vector<const float*> ins;
                    auto operand = [&](int64_t id) {
                        hold.push_back(values[id].is_contiguous() ? values[id] : values[id].contiguous());
                        ins.push_back(hold.back().data_ptr<float>());
                    };
                    operand(r.input_ids[0]);
                    for (const auto& m : r.chain)
                        if (is_binary_tensor_ewise(m.op)) operand(m.rhs_value_id);

                    if (codegen_state[pi] == 1 && codegen_kernels[pi]) {
                        codegen_kernels[pi](ins.data(), static_cast<int>(ins.size()),
                                            out.mutable_data_ptr<float>(), n);
                    } else {
                        std::vector<CompiledMicro> chain(r.chain.size());
                        size_t next = 1;
                        for (size_t i = 0; i < r.chain.size(); ++i) {
                            const auto& m = r.chain[i];
                            chain[i] = {static_cast<uint8_t>(m.op), m.scalar,
                                        is_binary_tensor_ewise(m.op) ? ins[next++] : nullptr};
                        }
                        run_fused_chain(chain, ins[0], out.mutable_data_ptr<float>(), n);
                    }
                    values[r.output_id] = out;
                    break;
                }
                case Op::ADD_T: values[r.output_id] = in(0).add(in(1)); break;
                case Op::SUB_T: values[r.output_id] = in(0).sub(in(1)); break;
                case Op::MUL_T: values[r.output_id] = in(0).mul(in(1)); break;
                case Op::DIV_T: values[r.output_id] = in(0).div(in(1)); break;
                case Op::MM: {
                    values[r.output_id] = values[r.input_ids[0]]
                        .mm(values[r.input_ids[1]]);
                    break;
                }
                case Op::MATMUL: {
                    values[r.output_id] = values[r.input_ids[0]]
                        .matmul(values[r.input_ids[1]]);
                    break;
                }
                case Op::SOFTMAX: {
                    auto x = values[r.input_ids[0]].contiguous();
                    auto m = std::get<0>(x.max(x.dim() - 1, true));
                    auto e = x.sub(m).exp();
                    auto s = e.sum(x.dim() - 1, true);
                    values[r.output_id] = e.div(s);
                    break;
                }
                case Op::LINEAR: {
                    auto& x = values[r.input_ids[0]];
                    auto& W = values[r.input_ids[1]];
                    auto& b = values[r.input_ids[2]];
                    values[r.output_id] = x.mm(W.t().contiguous()).add(b);
                    break;
                }
                default:
                    // unary and scalar ops never broadcast, so they are always fused
                    PT_ERROR("jit: unsupported op in replay");
            }
        }
        return values[output_id];
    }
};

// ============================================================================
// Top-level compile() entry point.
// ============================================================================
namespace detail {

// Restores the previous recorder even when the traced function throws.
struct RecorderScope {
    Recorder* prev;
    explicit RecorderScope(Recorder* rec) : prev(current_recorder()) { current_recorder() = rec; }
    ~RecorderScope() { current_recorder() = prev; }
    RecorderScope(const RecorderScope&) = delete;
    RecorderScope& operator=(const RecorderScope&) = delete;
};

inline bool same_values(const at::Tensor& a0, const at::Tensor& b0) {
    if (a0.sizes().vec() != b0.sizes().vec()) return false;
    at::Tensor a = a0.contiguous(), b = b0.contiguous();
    const float *x = a.data_ptr<float>(), *y = b.data_ptr<float>();
    float scale = 1.0f;
    for (int64_t i = 0; i < a.numel(); ++i)
        if (std::isfinite(y[i])) scale = std::max(scale, std::fabs(y[i]));
    for (int64_t i = 0; i < a.numel(); ++i) {
        if (x[i] == y[i] || (std::isnan(x[i]) && std::isnan(y[i]))) continue;
        if (!(std::fabs(x[i] - y[i]) <= 1e-4f * scale)) return false;
    }
    return true;
}

} // namespace detail

inline CompiledFn compile(std::function<TracedTensor(TracedTensor)> f,
                          const at::Tensor& example_input) {
    PT_CHECK_MSG(example_input.defined() && example_input.is_cpu() &&
                 example_input.dtype() == c10::ScalarType::Float,
                 "jit: example input must be a float32 CPU tensor");
    torch::autograd::NoGradGuard no_grad;
    Recorder rec;
    {
        detail::RecorderScope scope(&rec);
        TracedTensor y = f(traced_input(example_input.contiguous()));
        PT_CHECK_MSG(y.id >= 0, "jit: the traced function returned a tensor that no traced_* op produced");
        rec.output_id = y.id;
    }

    CompiledFn cf;
    cf.original_trace_len = rec.records.size();
    cf.program = fuse(rec.records, rec.output_id, rec.shape_of);
    cf.externals = std::move(rec.external_tensors);
    cf.is_external = std::move(rec.is_external);
    cf.shapes = std::move(rec.shape_of);
    cf.input_id = rec.input_id;
    cf.output_id = rec.output_id;
    cf.value_count = rec.next_id;
    cf.codegen_state.assign(cf.program.size(), 0);
    cf.codegen_kernels.assign(cf.program.size(), nullptr);
    for (size_t i = 0; i < cf.program.size(); ++i) {
        const auto& r = cf.program[i];
        int64_t n = 1;
        for (auto d : r.out_shape) n *= d;
        if (r.op == Op::FUSED_EWISE && codegen_enabled(n)) {
            cf.codegen_kernels[i] = codegen_hook()(r.chain);
            cf.codegen_state[i] = cf.codegen_kernels[i] ? 1 : 0;
        }
    }

    // Check the trace on other data (the example in reverse order, then negated):
    // an untraced op or a data-dependent branch freezes a value of the example.
    at::Tensor probe = example_input.contiguous().clone();
    float* p = probe.mutable_data_ptr<float>();
    std::reverse(p, p + probe.numel());
    for (int pass = 0; pass < 2; ++pass) {
        PT_CHECK_MSG(detail::same_values(cf(probe), f(TracedTensor(probe, -1)).value),
                     "jit: the compiled trace differs from the function on another input; "
                     "use only traced_* ops and no data-dependent control flow");
        for (int64_t i = 0; i < probe.numel(); ++i) p[i] = -p[i];
    }
    return cf;
}

} // namespace jit
} // namespace torch
