#pragma once
// MLIR text export for PromeTorch. Emits func/arith/linalg/tosa/math dialect
// text — pure string output, no MLIR C++ API, CPU-only, Elbrus-clean.
// Supported: nested Sequential, Linear, ReLU, Sigmoid, Tanh, GELU, Conv2d
// (groups, padding, dilation), MaxPool2d, AvgPool2d, BatchNorm2d with running
// statistics, Flatten, Identity, Dropout in eval mode; anything else throws.
// The module is self-contained: weights are embedded bit-exactly.

#include "torch/nn/modules/container.h"
#include "torch/nn/modules/linear.h"
#include "torch/nn/modules/activation.h"
#include "torch/nn/modules/conv.h"
#include "torch/nn/modules/pooling.h"
#include "torch/nn/modules/normalization.h"

#include "torch/nn/modules/dropout.h"
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cstdint>
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace torch {
namespace mlir {

namespace detail {

using Shape = std::vector<int64_t>;

[[noreturn]] inline void fail(const std::string& msg) { throw std::runtime_error("mlir::export_mlir: " + msg); }

inline std::string shape_str(const Shape& shape, const char* dtype = "f32") {
    std::string s = "tensor<";
    for (auto d : shape) s += std::to_string(d) + "x";
    return s + dtype + ">";
}

inline int64_t numel(const Shape& s) {
    int64_t n = 1;
    for (auto d : s) n *= d;
    return n;
}

inline std::string hex(const void* data, size_t bytes) {
    static const char* digits = "0123456789ABCDEF";
    const auto* p = static_cast<const unsigned char*>(data);
    std::string s = "0x";
    s.reserve(2 + 2 * bytes);
    for (size_t i = 0; i < bytes; ++i) { s += digits[p[i] >> 4]; s += digits[p[i] & 15]; }
    return s;
}

// Scalar f32 literal as its exact bit pattern (also covers inf and nan).
inline std::string f32(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned>(bits));
    return buf;
}

// State carried through emission: rolling SSA index + current value/shape.
struct EmitCtx {
    std::ostringstream body;
    int next_ssa = 0;
    std::string cur_val;   // %arg0 / %3 / etc.
    Shape cur_shape;       // current tensor shape

    std::string fresh() { return "%v" + std::to_string(next_ssa++); }

    // `%new = <text>` as one line of the body
    std::string emit(const std::string& text) {
        const std::string id = fresh();
        body << "    " << id << " = " << text << "\n";
        return id;
    }
};

// All values are embedded, exactly, as the raw little-endian bytes of the tensor.
inline std::string constant(EmitCtx& ctx, const float* data, const Shape& shape) {
    return ctx.emit("arith.constant dense<\"" + hex(data, static_cast<size_t>(numel(shape)) * sizeof(float)) +
                    "\"> : " + shape_str(shape));
}

inline std::string constant(EmitCtx& ctx, const at::Tensor& t0, const Shape& shape) {
    at::Tensor t = t0.is_cpu() ? t0 : t0.cpu();
    if (t.dtype() != c10::ScalarType::Float) t = t.to(c10::ScalarType::Float);
    t = t.contiguous();
    if (t.numel() != numel(shape)) fail("a weight has an unexpected size");
    return constant(ctx, t.data_ptr<float>(), shape);
}

inline std::string filled(EmitCtx& ctx, const Shape& shape, float value) {
    const std::string t = shape_str(shape);
    const std::string init = ctx.emit("tensor.empty() : " + t);
    const std::string v = ctx.emit("arith.constant " + f32(value) + " : f32");
    return ctx.emit("linalg.fill ins(" + v + " : f32) outs(" + init + " : " + t + ") -> " + t);
}

// affine_map<(d0, ..) -> (dims)>
inline std::string affine(size_t rank, const std::vector<size_t>& dims) {
    std::string s = "affine_map<(";
    for (size_t i = 0; i < rank; ++i) s += (i ? ", d" : "d") + std::to_string(i);
    s += ") -> (";
    for (size_t i = 0; i < dims.size(); ++i) s += (i ? ", d" : "d") + std::to_string(dims[i]);
    return s + ")>";
}

struct Operand { std::string ssa; Shape shape; std::vector<size_t> dims; };

// Element-wise linalg.generic over the current value and broadcast operands.
// Inside `body` the current value is %x, the operands are %p0, %p1, ..., the
// result must be %r.
inline void elementwise(EmitCtx& ctx, const std::string& body, const std::vector<Operand>& extra = {}) {
    const size_t rank = ctx.cur_shape.size();
    const std::string t = shape_str(ctx.cur_shape);
    std::vector<size_t> id(rank);
    std::string iters;
    for (size_t i = 0; i < rank; ++i) { id[i] = i; iters += i ? ", \"parallel\"" : "\"parallel\""; }
    std::string maps = affine(rank, id), vals = ctx.cur_val, types = t, args = "%x: f32";
    for (size_t k = 0; k < extra.size(); ++k) {
        maps += ", " + affine(rank, extra[k].dims);
        vals += ", " + extra[k].ssa;
        types += ", " + shape_str(extra[k].shape);
        args += ", %p" + std::to_string(k) + ": f32";
    }
    const std::string out = ctx.emit("tensor.empty() : " + t);
    ctx.cur_val = ctx.emit("linalg.generic {indexing_maps = [" + maps + ", " + affine(rank, id) +
                           "], iterator_types = [" + iters + "]} ins(" + vals + " : " + types + ") outs(" + out +
                           " : " + t + ") {\n    ^bb0(" + args + ", %unused: f32):\n      " + body +
                           "\n      linalg.yield %r : f32\n    } -> " + t);
}

// Same elements, other shape: collapse to 1-D, then expand.
inline void reshape(EmitCtx& ctx, const Shape& to) {
    if (to == ctx.cur_shape) return;
    auto all = [](size_t n) {
        std::string s = "[[";
        for (size_t i = 0; i < n; ++i) s += (i ? ", " : "") + std::to_string(i);
        return s + "]]";
    };
    const Shape flat = {numel(to)};
    if (ctx.cur_shape.size() != 1)
        ctx.cur_val = ctx.emit("tensor.collapse_shape " + ctx.cur_val + " " + all(ctx.cur_shape.size()) + " : " +
                               shape_str(ctx.cur_shape) + " into " + shape_str(flat));
    if (to.size() != 1) {
        std::string dims;
        for (size_t i = 0; i < to.size(); ++i) dims += (i ? ", " : "") + std::to_string(to[i]);
        ctx.cur_val = ctx.emit("tensor.expand_shape " + ctx.cur_val + " " + all(to.size()) + " output_shape [" +
                               dims + "] : " + shape_str(flat) + " into " + shape_str(to));
    }
    ctx.cur_shape = to;
}

// Constant padding of H and W of the current NCHW value.
inline void pad_hw(EmitCtx& ctx, const std::array<int64_t, 2>& lo, const std::array<int64_t, 2>& hi, float value) {
    if (lo[0] == 0 && lo[1] == 0 && hi[0] == 0 && hi[1] == 0) return;
    Shape to = ctx.cur_shape;
    to[2] += lo[0] + hi[0];
    to[3] += lo[1] + hi[1];
    const std::string v = ctx.emit("arith.constant " + f32(value) + " : f32");
    auto idx = [](const std::array<int64_t, 2>& p) {
        return "[0, 0, " + std::to_string(p[0]) + ", " + std::to_string(p[1]) + "]";
    };
    ctx.cur_val = ctx.emit("tensor.pad " + ctx.cur_val + " low" + idx(lo) + " high" + idx(hi) +
                           " {\n    ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):\n      tensor.yield " + v +
                           " : f32\n    } : " + shape_str(ctx.cur_shape) + " to " + shape_str(to));
    ctx.cur_shape = to;
}

inline std::string window_attrs(const std::array<int64_t, 2>& st, const std::array<int64_t, 2>& dl) {
    auto pair = [](const std::array<int64_t, 2>& p) {
        return "dense<[" + std::to_string(p[0]) + ", " + std::to_string(p[1]) + "]> : tensor<2xi64>";
    };
    return "{strides = " + pair(st) + ", dilations = " + pair(dl) + "}";
}

inline void need_4d(const EmitCtx& ctx, const char* what) {
    if (ctx.cur_shape.size() != 4) fail(std::string(what) + ": input is not 4D");
}

// ---- Op emitters ----

inline void emit_linear(EmitCtx& ctx, nn::Linear* lin) {
    const int64_t K = lin->in_features(), N = lin->out_features();
    if (ctx.cur_shape.empty() || ctx.cur_shape.back() != K) fail("Linear: wrong input size");
    Shape out_shape = ctx.cur_shape;
    out_shape.back() = N;
    const int64_t M = numel(ctx.cur_shape) / K;
    reshape(ctx, {M, K});   // linalg.matmul is 2-D

    // Linear weight is [N, K]; linalg.matmul wants [K, N].
    const std::string W = constant(ctx, lin->get_parameter("weight")->data().t(), {K, N});
    const std::string acc = filled(ctx, {M, N}, 0.0f);
    ctx.cur_val = ctx.emit("linalg.matmul ins(" + ctx.cur_val + ", " + W + " : " + shape_str({M, K}) + ", " +
                           shape_str({K, N}) + ") outs(" + acc + " : " + shape_str({M, N}) + ") -> " +
                           shape_str({M, N}));
    ctx.cur_shape = {M, N};
    auto* b = lin->get_parameter("bias");
    if (b && b->defined()) {
        const std::string B = constant(ctx, b->data(), {N});
        elementwise(ctx, "%r = arith.addf %x, %p0 : f32", {{B, {N}, {1}}});
    }
    reshape(ctx, out_shape);
}

inline void emit_relu(EmitCtx& ctx) {
    elementwise(ctx, "%z = arith.constant 0.0 : f32\n      %r = arith.maximumf %x, %z : f32");
}
inline void emit_sigmoid(EmitCtx& ctx) {
    elementwise(ctx,
        "%n = arith.negf %x : f32\n      "
        "%e = math.exp %n : f32\n      "
        "%o = arith.constant 1.0 : f32\n      "
        "%d = arith.addf %o, %e : f32\n      "
        "%r = arith.divf %o, %d : f32");
}
inline void emit_tanh(EmitCtx& ctx) { elementwise(ctx, "%r = math.tanh %x : f32"); }

inline void emit_gelu(EmitCtx& ctx, nn::GELU* g) {
    std::string inner;   // %t: erf(x/sqrt2) or its tanh approximation
    if (g->approximate() == "tanh") {
        inner = "%k = arith.constant " + f32(0.044715f) + " : f32\n      "
                "%c = arith.constant " + f32(0.7978845608028654f) + " : f32\n      "
                "%x2 = arith.mulf %x, %x : f32\n      "
                "%x3 = arith.mulf %x2, %x : f32\n      "
                "%kx = arith.mulf %k, %x3 : f32\n      "
                "%s = arith.addf %x, %kx : f32\n      "
                "%a = arith.mulf %c, %s : f32\n      "
                "%t = math.tanh %a : f32";
    } else {
        inner = "%c = arith.constant " + f32(0.70710678118654752f) + " : f32\n      "
                "%a = arith.mulf %x, %c : f32\n      "
                "%t = math.erf %a : f32";
    }
    elementwise(ctx, inner + "\n      "
        "%o = arith.constant 1.0 : f32\n      "
        "%h = arith.constant 0.5 : f32\n      "
        "%p = arith.addf %o, %t : f32\n      "
        "%hx = arith.mulf %h, %x : f32\n      "
        "%r = arith.mulf %hx, %p : f32");
}

inline void emit_conv2d(EmitCtx& ctx, nn::Conv2d* c) {
    need_4d(ctx, "Conv2d");
    const auto ks = c->kernel_size(), st = c->stride(), pd = c->padding(), dl = c->dilation();
    const int64_t G = c->groups(), Cin = c->in_channels(), Cout = c->out_channels(), N = ctx.cur_shape[0];
    if (ctx.cur_shape[1] != Cin) fail("Conv2d: wrong number of input channels");
    pad_hw(ctx, pd, pd, 0.0f);
    const int64_t H = ctx.cur_shape[2], W = ctx.cur_shape[3];
    const int64_t Ho = (H - dl[0] * (ks[0] - 1) - 1) / st[0] + 1, Wo = (W - dl[1] * (ks[1] - 1) - 1) / st[1] + 1;
    if (H < dl[0] * (ks[0] - 1) + 1 || W < dl[1] * (ks[1] - 1) + 1) fail("Conv2d: kernel larger than the input");

    const int64_t gi = Cin / G, go = Cout / G;
    const Shape in_g = {N, gi, H, W}, w_g = {go, gi, ks[0], ks[1]}, out_g = {N, go, Ho, Wo}, out = {N, Cout, Ho, Wo};
    const std::string src = ctx.cur_val, src_t = shape_str(ctx.cur_shape);
    const at::Tensor weight = c->get_parameter("weight")->data();
    std::string acc = G == 1 ? "" : filled(ctx, out, 0.0f);
    auto slice = [](int64_t off, const Shape& s) {
        return "[0, " + std::to_string(off) + ", 0, 0] [" + std::to_string(s[0]) + ", " + std::to_string(s[1]) + ", " +
               std::to_string(s[2]) + ", " + std::to_string(s[3]) + "] [1, 1, 1, 1]";
    };
    for (int64_t g = 0; g < G; ++g) {
        const std::string x = G == 1 ? src
            : ctx.emit("tensor.extract_slice " + src + slice(g * gi, in_g) + " : " + src_t + " to " + shape_str(in_g));
        const std::string w = constant(ctx, G == 1 ? weight : weight.narrow(0, g * go, go), w_g);
        const std::string init = filled(ctx, out_g, 0.0f);
        const std::string y = ctx.emit("linalg.conv_2d_nchw_fchw " + window_attrs(st, dl) + " ins(" + x + ", " + w +
                                       " : " + shape_str(in_g) + ", " + shape_str(w_g) + ") outs(" + init + " : " +
                                       shape_str(out_g) + ") -> " + shape_str(out_g));
        acc = G == 1 ? y : ctx.emit("tensor.insert_slice " + y + " into " + acc + slice(g * go, out_g) + " : " +
                                    shape_str(out_g) + " into " + shape_str(out));
    }
    ctx.cur_val = acc;
    ctx.cur_shape = out;
    auto* b = c->get_parameter("bias");
    if (b && b->defined()) {
        const std::string B = constant(ctx, b->data(), {Cout});
        elementwise(ctx, "%r = arith.addf %x, %p0 : f32", {{B, {Cout}, {1}}});
    }
}

inline void emit_pool2d(EmitCtx& ctx, bool is_max, const std::array<int64_t, 2>& ks, const std::array<int64_t, 2>& st,
                        const std::array<int64_t, 2>& pd, const std::array<int64_t, 2>& dl, bool ceil_mode,
                        bool count_include_pad) {
    need_4d(ctx, "Pool2d");
    std::array<int64_t, 2> out{}, hi{};
    std::vector<float> count[2];   // average: elements per window along H and W
    for (int i = 0; i < 2; ++i) {
        const int64_t in = ctx.cur_shape[2 + i], span = in + 2 * pd[i] - dl[i] * (ks[i] - 1) - 1;
        if (span < 0) fail("Pool2d: window larger than the input");
        out[i] = (span + (ceil_mode ? st[i] - 1 : 0)) / st[i] + 1;
        // the last window must start inside the input or the left padding
        if (ceil_mode && (out[i] - 1) * st[i] >= in + pd[i]) --out[i];
        // ceil_mode may need more cells on the right than the declared padding
        hi[i] = std::max(pd[i], (out[i] - 1) * st[i] + dl[i] * (ks[i] - 1) + 1 - in - pd[i]);
        for (int64_t o = 0; o < out[i]; ++o) {
            const int64_t a = o * st[i] - pd[i], b = std::min(a + ks[i], in + pd[i]);
            count[i].push_back(static_cast<float>(count_include_pad ? b - a : std::min(b, in) - std::max<int64_t>(a, 0)));
        }
    }
    pad_hw(ctx, pd, hi, is_max ? -std::numeric_limits<float>::infinity() : 0.0f);
    const Shape window = {ks[0], ks[1]}, to = {ctx.cur_shape[0], ctx.cur_shape[1], out[0], out[1]};
    const std::string w = ctx.emit("tensor.empty() : " + shape_str(window));
    const std::string init = filled(ctx, to, is_max ? -std::numeric_limits<float>::infinity() : 0.0f);
    ctx.cur_val = ctx.emit(std::string(is_max ? "linalg.pooling_nchw_max " : "linalg.pooling_nchw_sum ") +
                           window_attrs(st, dl) + " ins(" + ctx.cur_val + ", " + w + " : " +
                           shape_str(ctx.cur_shape) + ", " + shape_str(window) + ") outs(" + init + " : " +
                           shape_str(to) + ") -> " + shape_str(to));
    ctx.cur_shape = to;
    if (!is_max) {
        const std::string h = constant(ctx, count[0].data(), {out[0]}), c = constant(ctx, count[1].data(), {out[1]});
        elementwise(ctx, "%n = arith.mulf %p0, %p1 : f32\n      %r = arith.divf %x, %n : f32",
                    {{h, {out[0]}, {2}}, {c, {out[1]}, {3}}});
    }
}

inline void emit_batchnorm2d(EmitCtx& ctx, nn::BatchNorm2d* bn) {
    need_4d(ctx, "BatchNorm2d");
    auto *mean = bn->get_buffer("running_mean"), *var = bn->get_buffer("running_var");
    if (!bn->track_running_stats() || !mean || !var)
        fail("BatchNorm2d without running statistics normalises by the batch and has no inference form");
    const int64_t C = ctx.cur_shape[1];
    std::vector<Operand> ops = {{constant(ctx, mean->data(), {C}), {C}, {1}}, {constant(ctx, var->data(), {C}), {C}, {1}}};
    std::string body = "%eps = arith.constant " + f32(static_cast<float>(bn->eps())) + " : f32\n      "
                       "%ve = arith.addf %p1, %eps : f32\n      "
                       "%sd = math.sqrt %ve : f32\n      "
                       "%d = arith.subf %x, %p0 : f32\n      ";
    auto *g = bn->get_parameter("weight"), *b = bn->get_parameter("bias");
    if (g && g->defined() && b && b->defined()) {
        ops.push_back({constant(ctx, g->data(), {C}), {C}, {1}});
        ops.push_back({constant(ctx, b->data(), {C}), {C}, {1}});
        body += "%nm = arith.divf %d, %sd : f32\n      "
                "%sc = arith.mulf %nm, %p2 : f32\n      "
                "%r = arith.addf %sc, %p3 : f32";
    } else {
        body += "%r = arith.divf %d, %sd : f32";
    }
    elementwise(ctx, body, ops);
}

inline void emit_flatten(EmitCtx& ctx, nn::Flatten* f) {
    const int64_t rank = static_cast<int64_t>(ctx.cur_shape.size());
    const int64_t a = f->start_dim() < 0 ? f->start_dim() + rank : f->start_dim();
    const int64_t b = f->end_dim() < 0 ? f->end_dim() + rank : f->end_dim();
    if (!(0 <= a && a <= b && b < rank)) fail("Flatten: bad dimensions");
    Shape to(ctx.cur_shape.begin(), ctx.cur_shape.begin() + a);
    int64_t prod = 1;
    for (int64_t i = a; i <= b; ++i) prod *= ctx.cur_shape[i];
    to.push_back(prod);
    to.insert(to.end(), ctx.cur_shape.begin() + b + 1, ctx.cur_shape.end());
    reshape(ctx, to);
}

// Dispatch one module by RTTI. A module without an emitter is an error: the
// exported program would compute something else.
inline void emit_module(EmitCtx& ctx, nn::Module* m) {
    ctx.body << "    // " << m->name() << "\n";
    if (auto* x = dynamic_cast<nn::Sequential*>(m)) {
        for (size_t i = 0; i < x->size(); ++i) if ((*x)[i]) emit_module(ctx, (*x)[i].get());
        return;
    }
    if (auto* x = dynamic_cast<nn::Linear*>(m)) {
        emit_linear(ctx, x);
        if (x->fused_relu()) emit_relu(ctx);
        return;
    }
    if (dynamic_cast<nn::ReLU*>(m))                  { emit_relu(ctx); return; }
    if (dynamic_cast<nn::Sigmoid*>(m))               { emit_sigmoid(ctx); return; }
    if (dynamic_cast<nn::Tanh*>(m))                  { emit_tanh(ctx); return; }
    if (auto* x = dynamic_cast<nn::GELU*>(m))        { emit_gelu(ctx, x); return; }
    if (dynamic_cast<nn::Identity*>(m))              { return; }
    if (dynamic_cast<nn::Dropout*>(m) && !m->is_training()) { return; }
    if (auto* x = dynamic_cast<nn::Conv2d*>(m))      { emit_conv2d(ctx, x); return; }
    if (auto* x = dynamic_cast<nn::MaxPool2d*>(m)) {
        emit_pool2d(ctx, true, x->kernel_size(), x->stride(), x->padding(), x->dilation(), x->ceil_mode(), true);
        return;
    }
    if (auto* x = dynamic_cast<nn::AvgPool2d*>(m)) {
        emit_pool2d(ctx, false, x->kernel_size(), x->stride(), x->padding(), {1, 1}, x->ceil_mode(),
                    x->count_include_pad());
        return;
    }
    if (auto* x = dynamic_cast<nn::BatchNorm2d*>(m)) { emit_batchnorm2d(ctx, x); return; }
    if (auto* x = dynamic_cast<nn::Flatten*>(m))     { emit_flatten(ctx, x); return; }
    fail("unsupported module " + m->name());
}

} // namespace detail

// =============================================================================
// Public API
// =============================================================================
//
// Serialize a Sequential (inference form, float32) to MLIR text and return it.
// If `path` is non-empty, also writes the text there. Weights are embedded.
// Throws when a module cannot be represented or the file cannot be written.
//
inline std::string export_mlir(const nn::Sequential& model, const std::vector<int64_t>& input_shape,
                               const std::string& path = "")
{
    detail::EmitCtx ctx;
    ctx.cur_val = "%arg0";
    ctx.cur_shape = input_shape;
    detail::emit_module(ctx, const_cast<nn::Sequential*>(&model));

    std::string text = "// MLIR generated by PromeTorch torch::mlir::export_mlir\nmodule {\n  func.func @forward(%arg0: " +
                       detail::shape_str(input_shape) + ") -> " + detail::shape_str(ctx.cur_shape) + " {\n" +
                       ctx.body.str() + "    return " + ctx.cur_val + " : " + detail::shape_str(ctx.cur_shape) +
                       "\n  }\n}\n";
    if (!path.empty()) {
        std::ofstream f(path, std::ios::binary);
        f << text;
        f.close();
        if (!f) detail::fail("cannot write " + path);
    }
    return text;
}

}} // namespace torch::mlir
