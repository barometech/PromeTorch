// ============================================================================
// test_gguf_inference.cpp — регрессионные тесты GGUF-инференса (аудит A13).
//
// Герметично: крошечные GGUF-модели пишутся самим тестом (случайные веса,
// фиксированный seed), логиты PromeTorch сверяются с независимым FP64-эталоном
// в этом файле (свой декодер fp16/bf16/Q8_0/Q4_0/Q5_0, свой forward LLaMA).
// Каждый тест падал на базе 1fe1c4a и проходит после правок ветки fix/A13.
// ============================================================================

#include <gtest/gtest.h>

#include "torch/io/gguf_model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#include "torch/distributed/ddp.h"
#endif

namespace tio = torch::io;

namespace {

// ---------------------------------------------------------------------------
// Числа: fp16 / bf16 (независимо от gguf_dequant.h)
// ---------------------------------------------------------------------------
float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
    double v;
    if (exp == 0) v = std::ldexp(static_cast<double>(man), -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp(static_cast<double>(man | 0x400u), static_cast<int>(exp) - 25);
    return static_cast<float>(sign ? -v : v);
}

uint16_t float_to_half(float f) {  // round-to-nearest-even, нормальный диапазон
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);  // тестовые масштабы не бывают субнормальными
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

float bf16_to_float(uint16_t b) {
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

uint16_t float_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    x += 0x7FFFu + ((x >> 16) & 1u);
    return static_cast<uint16_t>(x >> 16);
}

// ggml types
constexpr uint32_t T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q5_0 = 6, T_Q8_0 = 8, T_BF16 = 30;

// Квантует строку (длина кратна 32) и возвращает байты + деквантованные значения
// (эталон видит ровно то, что записано в файл).
std::vector<uint8_t> encode_row(uint32_t type, const float* x, int64_t n, std::vector<double>& deq) {
    std::vector<uint8_t> out;
    auto put = [&](const void* p, size_t k) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + k);
    };
    if (type == T_F32) {
        for (int64_t i = 0; i < n; ++i) { put(&x[i], 4); deq.push_back(x[i]); }
        return out;
    }
    if (type == T_F16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h = float_to_half(x[i]); put(&h, 2); deq.push_back(half_to_float(h));
        }
        return out;
    }
    if (type == T_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b = float_to_bf16(x[i]); put(&b, 2); deq.push_back(bf16_to_float(b));
        }
        return out;
    }
    for (int64_t b0 = 0; b0 < n; b0 += 32) {
        const float* xb = x + b0;
        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (std::fabs(xb[j]) > amax) { amax = std::fabs(xb[j]); vmax = xb[j]; }
        }
        if (type == T_Q8_0) {
            const uint16_t dh = float_to_half(amax / 127.0f);
            const float d = half_to_float(dh);
            put(&dh, 2);
            for (int j = 0; j < 32; ++j) {
                int q = d > 0 ? static_cast<int>(std::lround(xb[j] / d)) : 0;
                q = std::max(-127, std::min(127, q));
                int8_t qi = static_cast<int8_t>(q); put(&qi, 1);
                deq.push_back(static_cast<double>(d) * q);
            }
        } else if (type == T_Q4_0) {
            const uint16_t dh = float_to_half(vmax / -8.0f);
            const float d = half_to_float(dh);
            put(&dh, 2);
            int q[32];
            for (int j = 0; j < 32; ++j) {
                int v = d != 0.0f ? static_cast<int>(std::floor(xb[j] / d + 8.5f)) : 8;
                q[j] = std::max(0, std::min(15, v));
            }
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = static_cast<uint8_t>(q[j] | (q[j + 16] << 4)); put(&byte, 1);
            }
            std::vector<double> blk(32);
            for (int j = 0; j < 32; ++j) blk[j] = static_cast<double>(d) * (q[j] - 8);
            deq.insert(deq.end(), blk.begin(), blk.end());
        } else if (type == T_Q5_0) {
            const uint16_t dh = float_to_half(vmax / -16.0f);
            const float d = half_to_float(dh);
            put(&dh, 2);
            int q[32];
            for (int j = 0; j < 32; ++j) {
                int v = d != 0.0f ? static_cast<int>(std::floor(xb[j] / d + 16.5f)) : 16;
                q[j] = std::max(0, std::min(31, v));
            }
            uint32_t qh = 0;
            for (int j = 0; j < 16; ++j) {
                qh |= static_cast<uint32_t>((q[j] >> 4) & 1) << j;
                qh |= static_cast<uint32_t>((q[j + 16] >> 4) & 1) << (j + 16);
            }
            put(&qh, 4);
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = static_cast<uint8_t>((q[j] & 0xF) | ((q[j + 16] & 0xF) << 4)); put(&byte, 1);
            }
            for (int j = 0; j < 32; ++j) deq.push_back(static_cast<double>(d) * (q[j] - 16));
        } else {
            throw std::runtime_error("encode_row: unsupported type");
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Минимальный писатель GGUF v3 (alignment 32)
// ---------------------------------------------------------------------------
class GgufWriter {
public:
    void u32(const std::string& k, uint32_t v) { key(k, 4); put(&v, 4); }
    void i32(const std::string& k, int32_t v) { key(k, 5); put(&v, 4); }
    void f32(const std::string& k, float v) { key(k, 6); put(&v, 4); }
    void boolean(const std::string& k, bool v) { key(k, 7); uint8_t b = v ? 1 : 0; put(&b, 1); }
    void str(const std::string& k, const std::string& v) { key(k, 8); gstr(v); }
    void str_arr(const std::string& k, const std::vector<std::string>& v) {
        key(k, 9); uint32_t et = 8; put(&et, 4); uint64_t n = v.size(); put(&n, 8);
        for (const auto& s : v) gstr(s);
    }
    void f32_arr(const std::string& k, const std::vector<float>& v) {
        key(k, 9); uint32_t et = 6; put(&et, 4); uint64_t n = v.size(); put(&n, 8);
        put(v.data(), v.size() * 4);
    }
    void i32_arr(const std::string& k, const std::vector<int32_t>& v) {
        key(k, 9); uint32_t et = 5; put(&et, 4); uint64_t n = v.size(); put(&n, 8);
        put(v.data(), v.size() * 4);
    }
    // ne — порядок GGUF (ne[0] = длина строки).
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type, std::vector<uint8_t> bytes) {
        tensors_.push_back({name, std::move(ne), type, std::move(bytes)});
    }
    // truncate_tail: отрезать столько байт с конца файла (данные последнего тензора).
    void write(const std::string& path, uint64_t truncate_tail = 0) const {
        std::vector<uint8_t> f;
        auto app = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p); f.insert(f.end(), b, b + n);
        };
        const uint32_t magic = 0x46554747u, ver = 3;
        const uint64_t nt = tensors_.size();
        app(&magic, 4); app(&ver, 4); app(&nt, 8); app(&n_kv_, 8);
        app(kv_.data(), kv_.size());
        uint64_t off = 0;
        std::vector<uint64_t> offs;
        for (const auto& t : tensors_) {
            offs.push_back(off);
            off += t.bytes.size();
            off = (off + 31) / 32 * 32;
        }
        for (size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            uint64_t n = t.name.size(); app(&n, 8); app(t.name.data(), n);
            uint32_t nd = static_cast<uint32_t>(t.ne.size()); app(&nd, 4);
            for (uint64_t d : t.ne) app(&d, 8);
            app(&t.type, 4); app(&offs[i], 8);
        }
        while (f.size() % 32) f.push_back(0);
        const size_t base = f.size();
        for (size_t i = 0; i < tensors_.size(); ++i) {
            f.resize(base + offs[i], 0);
            app(tensors_[i].bytes.data(), tensors_[i].bytes.size());
        }
        if (truncate_tail > 0 && truncate_tail < f.size()) f.resize(f.size() - truncate_tail);
        std::ofstream o(path, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(f.size()));
        if (!o) throw std::runtime_error("GgufWriter: cannot write " + path);
    }

private:
    struct T { std::string name; std::vector<uint64_t> ne; uint32_t type; std::vector<uint8_t> bytes; };
    void put(const void* p, size_t n) { const uint8_t* b = static_cast<const uint8_t*>(p); kv_.insert(kv_.end(), b, b + n); }
    void gstr(const std::string& s) { uint64_t n = s.size(); put(&n, 8); put(s.data(), n); }
    void key(const std::string& k, uint32_t type) { gstr(k); put(&type, 4); ++n_kv_; }
    std::vector<uint8_t> kv_;
    uint64_t n_kv_ = 0;
    std::vector<T> tensors_;
};

std::string temp_path(const std::string& tag) {
    const char* d = std::getenv("TMPDIR");
#ifdef _WIN32
    if (!d) d = std::getenv("TEMP");
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif
    std::string dir = d ? d : "/tmp";
    static int counter = 0;
    return dir + sep + "pt_a13_" + tag + "_" + std::to_string(static_cast<long long>(std::rand())) + "_" +
           std::to_string(++counter) + ".gguf";
}

// ---------------------------------------------------------------------------
// Крошечная LLaMA-подобная модель + FP64-эталон (NORM RoPE, GQA, SwiGLU)
// ---------------------------------------------------------------------------
struct Spec {
    std::string arch = "llama";
    int H = 64, L = 2, nh = 4, nkv = 2, hd = 16, inter = 128, V = 64;
    uint32_t wtype = T_F32;     // тип всех 2D-матриц слоёв и output
    bool rope_freqs = false;    // LLaMA-3.1 rope_freqs.weight
    int ctx = 4096;
    uint32_t seed = 1234;
    int bad_attn_k_rows = 0;    // != 0: attn_k с неверным числом строк
};

struct Mat { int rows = 0, cols = 0; std::vector<double> w; };

struct RefModel {
    Spec s;
    std::vector<double> emb;  // [V, H]
    std::vector<double> out_norm;
    Mat out;
    std::vector<double> rope_ff;
    struct Layer { std::vector<double> attn_norm, ffn_norm; Mat q, k, v, o, gate, up, down; };
    std::vector<Layer> layers;
};

Mat add_matrix(GgufWriter& g, std::mt19937& rng, const std::string& name, int rows, int cols,
               uint32_t type, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(rows) * cols);
    for (auto& v : x) v = nd(rng) * scale;
    Mat m; m.rows = rows; m.cols = cols;
    std::vector<uint8_t> bytes;
    for (int r = 0; r < rows; ++r) {
        auto rb = encode_row(type, x.data() + static_cast<size_t>(r) * cols, cols, m.w);
        bytes.insert(bytes.end(), rb.begin(), rb.end());
    }
    g.tensor(name, {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)}, type, std::move(bytes));
    return m;
}

std::vector<double> add_vector(GgufWriter& g, std::mt19937& rng, const std::string& name, int n,
                               float mean, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(n);
    for (auto& v : x) v = mean + nd(rng) * scale;
    std::vector<double> deq;
    auto b = encode_row(T_F32, x.data(), n, deq);
    g.tensor(name, {static_cast<uint64_t>(n)}, T_F32, std::move(b));
    return deq;
}

void add_vocab(GgufWriter& g, int V) {
    std::vector<std::string> toks = {"<unk>", "<s>", "</s>"};
    std::vector<float> scores = {0, 0, 0};
    std::vector<int32_t> types = {2, 3, 3};
    for (int i = 3; i < V; ++i) {
        toks.push_back("\xE2\x96\x81t" + std::to_string(i));
        scores.push_back(-static_cast<float>(i));
        types.push_back(1);
    }
    g.str("tokenizer.ggml.model", "llama");
    g.str_arr("tokenizer.ggml.tokens", toks);
    g.f32_arr("tokenizer.ggml.scores", scores);
    g.i32_arr("tokenizer.ggml.token_type", types);
    g.u32("tokenizer.ggml.bos_token_id", 1);
    g.u32("tokenizer.ggml.eos_token_id", 2);
}

RefModel write_llama(const Spec& s, const std::string& path) {
    RefModel m; m.s = s;
    GgufWriter g;
    const std::string a = s.arch;
    g.str("general.architecture", a);
    g.u32(a + ".context_length", static_cast<uint32_t>(s.ctx));
    g.u32(a + ".embedding_length", static_cast<uint32_t>(s.H));
    g.u32(a + ".block_count", static_cast<uint32_t>(s.L));
    g.u32(a + ".feed_forward_length", static_cast<uint32_t>(s.inter));
    g.u32(a + ".attention.head_count", static_cast<uint32_t>(s.nh));
    g.u32(a + ".attention.head_count_kv", static_cast<uint32_t>(s.nkv));
    g.u32(a + ".rope.dimension_count", static_cast<uint32_t>(s.hd));
    g.f32(a + ".rope.freq_base", 10000.0f);
    g.f32(a + ".attention.layer_norm_rms_epsilon", 1e-5f);
    add_vocab(g, s.V);

    std::mt19937 rng(s.seed);
    const int q_dim = s.nh * s.hd, kv_dim = s.nkv * s.hd;
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> e(static_cast<size_t>(s.V) * s.H);
        for (auto& v : e) v = nd(rng);
        auto b = encode_row(T_F32, e.data(), static_cast<int64_t>(e.size()), m.emb);
        g.tensor("token_embd.weight", {static_cast<uint64_t>(s.H), static_cast<uint64_t>(s.V)}, T_F32, std::move(b));
    }
    m.out_norm = add_vector(g, rng, "output_norm.weight", s.H, 1.0f, 0.1f);
    m.out = add_matrix(g, rng, "output.weight", s.V, s.H, s.wtype, 1.0f / std::sqrt(static_cast<float>(s.H)));
    if (s.rope_freqs) {
        std::vector<float> ff(s.hd / 2);
        for (int i = 0; i < s.hd / 2; ++i) ff[i] = 1.0f + 0.9f * i;  // заметно != 1
        std::vector<double> deq;
        auto b = encode_row(T_F32, ff.data(), static_cast<int64_t>(ff.size()), deq);
        g.tensor("rope_freqs.weight", {static_cast<uint64_t>(ff.size())}, T_F32, std::move(b));
        m.rope_ff = deq;
    }
    const float ws = 1.0f / std::sqrt(static_cast<float>(s.H));
    for (int l = 0; l < s.L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        RefModel::Layer L;
        L.attn_norm = add_vector(g, rng, p + "attn_norm.weight", s.H, 1.0f, 0.1f);
        L.ffn_norm = add_vector(g, rng, p + "ffn_norm.weight", s.H, 1.0f, 0.1f);
        L.q = add_matrix(g, rng, p + "attn_q.weight", q_dim, s.H, s.wtype, ws);
        L.k = add_matrix(g, rng, p + "attn_k.weight", s.bad_attn_k_rows ? s.bad_attn_k_rows : kv_dim, s.H, s.wtype, ws);
        L.v = add_matrix(g, rng, p + "attn_v.weight", kv_dim, s.H, s.wtype, ws);
        L.o = add_matrix(g, rng, p + "attn_output.weight", s.H, q_dim, s.wtype, 1.0f / std::sqrt(static_cast<float>(q_dim)));
        L.gate = add_matrix(g, rng, p + "ffn_gate.weight", s.inter, s.H, s.wtype, ws);
        L.up = add_matrix(g, rng, p + "ffn_up.weight", s.inter, s.H, s.wtype, ws);
        L.down = add_matrix(g, rng, p + "ffn_down.weight", s.H, s.inter, s.wtype, 1.0f / std::sqrt(static_cast<float>(s.inter)));
        m.layers.push_back(std::move(L));
    }
    g.write(path);
    return m;
}

void rmsnorm(const std::vector<double>& x, const std::vector<double>& w, double eps, std::vector<double>& y) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double r = 1.0 / std::sqrt(ss / static_cast<double>(x.size()) + eps);
    y.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * r * w[i];
}

void matvec(const Mat& m, const std::vector<double>& x, std::vector<double>& y) {
    y.assign(m.rows, 0.0);
    for (int r = 0; r < m.rows; ++r) {
        double acc = 0;
        const double* w = m.w.data() + static_cast<size_t>(r) * m.cols;
        for (int c = 0; c < m.cols; ++c) acc += w[c] * x[c];
        y[r] = acc;
    }
}

// Инкрементальный FP64-эталон: logits для каждого токена последовательности.
class RefRunner {
public:
    explicit RefRunner(const RefModel& m) : m_(m), kc_(m.s.L), vc_(m.s.L) {}
    std::vector<double> step(int token) {
        const auto& s = m_.s;
        const int q_dim = s.nh * s.hd, kv_dim = s.nkv * s.hd;
        std::vector<double> x(m_.emb.begin() + static_cast<size_t>(token) * s.H,
                              m_.emb.begin() + static_cast<size_t>(token + 1) * s.H);
        std::vector<double> h, q, k, v, att(q_dim), o, g, u, f;
        for (int l = 0; l < s.L; ++l) {
            const auto& L = m_.layers[l];
            rmsnorm(x, L.attn_norm, 1e-5, h);
            matvec(L.q, h, q); matvec(L.k, h, k); matvec(L.v, h, v);
            for (int d = 0; d < s.hd / 2; ++d) {
                double freq = std::pow(10000.0, -2.0 * d / s.hd);
                if (!m_.rope_ff.empty()) freq /= m_.rope_ff[d];
                const double th = static_cast<double>(pos_) * freq, c = std::cos(th), sn = std::sin(th);
                for (int hh = 0; hh < s.nh; ++hh) {
                    double* p = q.data() + hh * s.hd + 2 * d;
                    const double a = p[0], b = p[1];
                    p[0] = a * c - b * sn; p[1] = a * sn + b * c;
                }
                for (int hh = 0; hh < s.nkv; ++hh) {
                    double* p = k.data() + hh * s.hd + 2 * d;
                    const double a = p[0], b = p[1];
                    p[0] = a * c - b * sn; p[1] = a * sn + b * c;
                }
            }
            kc_[l].insert(kc_[l].end(), k.begin(), k.end());
            vc_[l].insert(vc_[l].end(), v.begin(), v.end());
            const int T = pos_ + 1, grp = s.nh / s.nkv;
            const double scale = 1.0 / std::sqrt(static_cast<double>(s.hd));
            std::vector<double> sc(T);
            for (int hh = 0; hh < s.nh; ++hh) {
                const int kh = hh / grp;
                double mx = -1e300;
                for (int t = 0; t < T; ++t) {
                    double dot = 0;
                    for (int d = 0; d < s.hd; ++d) dot += q[hh * s.hd + d] * kc_[l][static_cast<size_t>(t) * kv_dim + kh * s.hd + d];
                    sc[t] = dot * scale; mx = std::max(mx, sc[t]);
                }
                double se = 0;
                for (int t = 0; t < T; ++t) { sc[t] = std::exp(sc[t] - mx); se += sc[t]; }
                for (int d = 0; d < s.hd; ++d) {
                    double acc = 0;
                    for (int t = 0; t < T; ++t) acc += sc[t] * vc_[l][static_cast<size_t>(t) * kv_dim + kh * s.hd + d];
                    att[hh * s.hd + d] = acc / se;
                }
            }
            matvec(L.o, att, o);
            for (int i = 0; i < s.H; ++i) x[i] += o[i];
            rmsnorm(x, L.ffn_norm, 1e-5, h);
            matvec(L.gate, h, g); matvec(L.up, h, u);
            for (int i = 0; i < s.inter; ++i) g[i] = g[i] / (1.0 + std::exp(-g[i])) * u[i];
            matvec(L.down, g, f);
            for (int i = 0; i < s.H; ++i) x[i] += f[i];
        }
        rmsnorm(x, m_.out_norm, 1e-5, h);
        std::vector<double> logits;
        matvec(m_.out, h, logits);
        ++pos_;
        return logits;
    }

private:
    const RefModel& m_;
    std::vector<std::vector<double>> kc_, vc_;
    int pos_ = 0;
};

// Допуск: вычисления PromeTorch в FP32 по тем же деквантованным весам.
// Сначала finite, затем max|Δ| <= 1e-3 * max(1, max|ref|) (как в матрице A13).
void expect_logits_close(const float* got, const std::vector<double>& ref, const std::string& where) {
    double amax = 1.0;
    for (double r : ref) amax = std::max(amax, std::fabs(r));
    double worst = 0; size_t worst_i = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << where << ": non-finite logit at " << i;
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        if (d > worst) { worst = d; worst_i = i; }
    }
    EXPECT_LE(worst, 1e-3 * amax) << where << ": max|dlogit|=" << worst << " at " << worst_i
                                  << " (got " << got[worst_i] << ", ref " << ref[worst_i] << ")";
}

const std::vector<int> kTokens = {5, 17, 42, 3, 7, 60, 33, 12, 1, 9, 30, 44};

void run_decode_vs_reference(const Spec& s, const std::string& tag) {
    const std::string path = temp_path(tag);
    RefModel ref = write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    m.kv_cache.allocate(m.config.num_layers, 64, m.config.num_kv_heads * m.config.head_dim, false);
    RefRunner rr(ref);
    for (size_t i = 0; i < kTokens.size(); ++i) {
        at::Tensor lg = m.forward_decode_cpu(kTokens[i]);
        const auto want = rr.step(kTokens[i]);
        expect_logits_close(lg.data_ptr<float>(), want, tag + " pos " + std::to_string(i));
        if (::testing::Test::HasFailure()) break;
    }
    std::remove(path.c_str());
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Типы весов без CPU-ядра / без отображения: раньше decode молча пропускал
//    GEMV (в буфере оставались данные предыдущего слоя/токена).
// ---------------------------------------------------------------------------
TEST(GgufInference, DecodeF32WeightsMatchReference) {
    Spec s; s.wtype = T_F32;
    run_decode_vs_reference(s, "f32");
}

TEST(GgufInference, DecodeBF16WeightsMatchReference) {
    Spec s; s.wtype = T_BF16;
    run_decode_vs_reference(s, "bf16");
}

TEST(GgufInference, DecodeQ4_0WeightsMatchReference) {
    Spec s; s.wtype = T_Q4_0;
    run_decode_vs_reference(s, "q4_0");
}

// Q5_0 — фолбэк llama-quantize в Q4_K_M; раньше модель не загружалась.
TEST(GgufInference, DecodeQ5_0WeightsMatchReference) {
    Spec s; s.wtype = T_Q5_0;
    run_decode_vs_reference(s, "q5_0");
}

// Контроль: Q8_0 работал и на базе.
TEST(GgufInference, DecodeQ8_0WeightsMatchReference) {
    Spec s; s.wtype = T_Q8_0;
    run_decode_vs_reference(s, "q8_0");
}

// ---------------------------------------------------------------------------
// 2. LLaMA-3.1 rope_freqs.weight: раньше не читался GGUF-загрузчиком.
//    Проверяются и prefill (forward с кэшем), и decode.
// ---------------------------------------------------------------------------
TEST(GgufInference, RopeFreqsAppliedInPrefillAndDecode) {
    Spec s; s.wtype = T_Q8_0; s.rope_freqs = true;
    const std::string path = temp_path("rope_freqs");
    RefModel ref = write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    m.kv_cache.allocate(m.config.num_layers, 64, m.config.num_kv_heads * m.config.head_dim, false);
    RefRunner rr(ref);
    const size_t P = 6;
    std::vector<int64_t> prompt(kTokens.begin(), kTokens.begin() + P);
    std::vector<double> want;
    for (size_t i = 0; i < P; ++i) want = rr.step(kTokens[i]);
    at::Tensor lg = m.forward(prompt, true);
    expect_logits_close(lg.data_ptr<float>(), want, "rope_freqs prefill");
    for (size_t i = P; i < kTokens.size() && !::testing::Test::HasFailure(); ++i) {
        at::Tensor d = m.forward_decode_cpu(kTokens[i]);
        expect_logits_close(d.data_ptr<float>(), rr.step(kTokens[i]), "rope_freqs decode " + std::to_string(i));
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// 3. KV-кэш: запись за буфер при переполнении (раньше — без проверки в
//    decode и «обрезка» с продолжением в append()).
// ---------------------------------------------------------------------------
TEST(GgufInference, DecodeBeyondKvCapacityThrows) {
    Spec s; s.wtype = T_Q8_0;
    const std::string path = temp_path("kv_cap");
    write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    m.kv_cache.allocate(m.config.num_layers, 4, m.config.num_kv_heads * m.config.head_dim, false);
    for (int i = 0; i < 4; ++i) EXPECT_NO_THROW(m.forward_decode_cpu(kTokens[i]));
    EXPECT_THROW(m.forward_decode_cpu(kTokens[4]), std::runtime_error);
    EXPECT_EQ(m.kv_cache.seq_len, 4);
    // prefill поверх полного кэша тоже отказывает, а не пишет за буфер
    std::vector<int64_t> more = {1, 2};
    EXPECT_THROW(m.forward(more, true), std::runtime_error);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Батчевый декод по ячейкам (PromeServe, одновременные запросы): на процессоре
// шаг идёт тем же одиночным декодом по ячейкам, поэтому логиты и токены трёх
// запросов, вошедших в батч в разное время, побитово равны последовательному
// прогону каждого по отдельности. Проверяет ячейки, позиции и подмену кэша.
// ---------------------------------------------------------------------------
namespace {
int argmax_row(const float* p, int64_t n) {
    int64_t b = 0;
    for (int64_t i = 1; i < n; ++i) if (p[i] > p[b]) b = i;
    return static_cast<int>(b);
}

at::Tensor step_serial(tio::GGUFModel& m, int64_t tok) {
    if (m.use_quant_gemv_) return m.forward_decode_cpu(tok);
    std::vector<int64_t> one = {tok};
    return m.forward(one, true);
}

std::vector<float> last_row(const at::Tensor& t, int64_t V) {
    at::Tensor c = t.contiguous();
    const float* p = c.data_ptr<float>() + (c.numel() - V);
    return std::vector<float>(p, p + V);
}
}  // namespace

TEST(GgufInference, BatchedSlotsMatchSerialDecode) {
    Spec s; s.wtype = T_Q8_0;
    const std::string path = temp_path("batch_slots");
    write_llama(s, path);
    const std::vector<std::vector<int64_t>> prompts = {{1, 5, 9, 13}, {1, 40, 7}, {1, 22, 23, 24, 25, 26}};
    const int steps = 10;
    const int64_t V = s.V;

    // последовательно: каждый запрос со своим чистым кэшем
    std::vector<std::vector<int>> want(prompts.size());
    std::vector<std::vector<float>> want_first(prompts.size());
    {
        tio::GGUFModel m;
        m.load(path);
        for (size_t r = 0; r < prompts.size(); ++r) {
            m.kv_cache.allocate(m.config.num_layers, 64, m.config.num_kv_heads * m.config.head_dim, false);
            at::Tensor lg;
            if (m.use_quant_gemv_) for (int64_t t : prompts[r]) lg = m.forward_decode_cpu(t);
            else lg = m.forward(prompts[r], true);
            std::vector<float> row = last_row(lg, V);
            int tok = argmax_row(row.data(), V);
            want[r].push_back(tok);
            for (int i = 1; i < steps; ++i) {
                row = last_row(step_serial(m, tok), V);
                if (i == 1) want_first[r] = row;
                tok = argmax_row(row.data(), V);
                want[r].push_back(tok);
            }
        }
    }

    // батч: запрос 2 входит, когда 0 и 1 уже идут; ячейки не по порядку
    tio::GGUFModel m;
    m.load(path);
    ASSERT_TRUE(m.batch_decode_supported());
    ASSERT_EQ(m.batch_init(3, 64), 3);
    const int slot_of[3] = {2, 0, 1};
    std::vector<std::vector<int>> got(prompts.size());
    std::vector<int> pending(prompts.size(), -1);
    auto admit = [&](int r) {
        at::Tensor lg = m.batch_prefill(slot_of[r], prompts[r]);
        EXPECT_EQ(m.batch_slot_len(slot_of[r]), static_cast<int64_t>(prompts[r].size()));
        int tok = argmax_row(lg.data_ptr<float>(), V);
        got[r].push_back(tok);
        pending[r] = tok;
    };
    admit(0);
    admit(1);
    int step_no = 0;
    while (true) {
        std::vector<int> rows;
        for (int r = 0; r < 3; ++r)
            if (pending[r] >= 0 && static_cast<int>(got[r].size()) < steps) rows.push_back(r);
        if (rows.empty()) break;
        std::vector<int> toks, slots;
        for (int r : rows) { toks.push_back(pending[r]); slots.push_back(slot_of[r]); }
        const int B = static_cast<int>(rows.size());
        m.batch_decode(toks.data(), slots.data(), B);
        std::vector<int> out(B);
        m.batch_argmax(B, std::vector<std::vector<int32_t>>(B), std::vector<float>(B, 1.0f), out.data());
        for (int b = 0; b < B; ++b) {
            const int r = rows[b];
            at::Tensor row = m.batch_logits_row(b);
            if (got[r].size() == 1) {
                for (int64_t i = 0; i < V; ++i)
                    ASSERT_EQ(row.data_ptr<float>()[i], want_first[r][i]) << "request " << r << " logit " << i;
            }
            EXPECT_EQ(out[b], argmax_row(row.data_ptr<float>(), V));
            got[r].push_back(out[b]);
            pending[r] = out[b];
        }
        if (++step_no == 3) admit(2);
    }
    for (size_t r = 0; r < prompts.size(); ++r) EXPECT_EQ(got[r], want[r]) << "request " << r;

    // ячейка освобождается и переиспользуется с нуля
    m.batch_slot_reset(slot_of[0]);
    EXPECT_EQ(m.batch_slot_len(slot_of[0]), 0);
    // ячейка не переполняется: 64 позиции
    std::vector<int64_t> long_prompt(64, 5);
    EXPECT_NO_THROW(m.batch_prefill(slot_of[0], long_prompt));
    const int tok = 3, slot = slot_of[0];
    EXPECT_THROW(m.batch_decode(&tok, &slot, 1), std::runtime_error);
    // повтор ячейки в одном шаге — отказ
    const int toks2[2] = {3, 4}, slots2[2] = {1, 1};
    EXPECT_THROW(m.batch_decode(toks2, slots2, 2), std::runtime_error);
    std::remove(path.c_str());
}

TEST(GgufInference, KvCacheAppendBeyondCapacityThrows) {
    tio::KVCache kv;
    kv.allocate(1, 4, 8, false);
    at::Tensor k = at::zeros({3, 8}), v = at::zeros({3, 8});
    EXPECT_NO_THROW(kv.append(0, k, v, false));
    kv.seq_len = 3;
    EXPECT_THROW(kv.append(0, k, v, false), std::runtime_error);
}

// ---------------------------------------------------------------------------
// 4. Контекст > 4096: все головы параллельно писали в ОДИН scores_buf
//    (гонка) — внимание считалось неверно.
// ---------------------------------------------------------------------------
TEST(GgufInference, LongContextAttentionMatchesReference) {
    Spec s; s.wtype = T_F32; s.H = 32; s.L = 1; s.nh = 4; s.nkv = 2; s.hd = 8; s.inter = 32; s.V = 32;
    s.ctx = 8192;
    const std::string path = temp_path("long_ctx");
    RefModel ref = write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    const int N = 4100;
    m.kv_cache.allocate(m.config.num_layers, N + 4, m.config.num_kv_heads * m.config.head_dim, false);
    RefRunner rr(ref);
    std::vector<double> want;
    at::Tensor lg;
    for (int i = 0; i < N; ++i) {
        const int t = 3 + (i * 7) % (s.V - 3);
        lg = m.forward_decode_cpu(t);
        want = rr.step(t);
        if (i >= N - 3) expect_logits_close(lg.data_ptr<float>(), want, "pos " + std::to_string(i));
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// 5. Неподдерживаемое — явный отказ при загрузке, а не «generic LLaMA».
// ---------------------------------------------------------------------------
TEST(GgufInference, UnsupportedArchitectureIsRejected) {
    Spec s; s.arch = "falcon"; s.wtype = T_Q8_0;
    const std::string path = temp_path("arch");
    write_llama(s, path);
    tio::GGUFModel m;
    EXPECT_THROW(m.load(path), std::runtime_error);
    std::remove(path.c_str());
}

TEST(GgufInference, TensorShapeMismatchIsRejected) {
    Spec s; s.wtype = T_Q8_0; s.bad_attn_k_rows = 64;  // config: kv_dim = 2*16 = 32
    const std::string path = temp_path("shape");
    write_llama(s, path);
    tio::GGUFModel m;
    EXPECT_THROW(m.load(path), std::runtime_error);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// 6. Данные тензора за концом файла в mmap-пути: раньше проверялось только
//    начало интервала (at_offset), указатель отдавался в decode.
//    MLA-веса (deepseek2) не читаются load_weights(), только отображаются.
// ---------------------------------------------------------------------------
TEST(GgufInference, MappedTensorBeyondEofIsRejected) {
    GgufWriter g;
    const int H = 32, V = 32;
    g.str("general.architecture", "deepseek2");
    g.u32("deepseek2.context_length", 256);
    g.u32("deepseek2.embedding_length", H);
    g.u32("deepseek2.block_count", 1);
    g.u32("deepseek2.feed_forward_length", 64);
    g.u32("deepseek2.attention.head_count", 2);
    g.u32("deepseek2.attention.head_count_kv", 2);
    g.u32("deepseek2.attention.kv_lora_rank", 16);
    g.u32("deepseek2.attention.key_length", 24);
    g.u32("deepseek2.attention.value_length", 16);
    g.u32("deepseek2.attention.key_length_mla", 24);
    g.u32("deepseek2.attention.value_length_mla", 16);
    g.u32("deepseek2.rope.dimension_count", 8);
    g.u32("deepseek2.leading_dense_block_count", 1);
    g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-5f);
    add_vocab(g, V);
    std::mt19937 rng(7);
    std::vector<float> e(static_cast<size_t>(V) * H, 0.01f);
    std::vector<double> deq;
    g.tensor("token_embd.weight", {H, V}, T_F32, encode_row(T_F32, e.data(), static_cast<int64_t>(e.size()), deq));
    add_vector(g, rng, "output_norm.weight", H, 1.0f, 0.1f);
    add_matrix(g, rng, "output.weight", V, H, T_F32, 0.1f);
    add_vector(g, rng, "blk.0.attn_norm.weight", H, 1.0f, 0.1f);
    add_vector(g, rng, "blk.0.attn_kv_a_norm.weight", 16, 1.0f, 0.1f);
    add_vector(g, rng, "blk.0.ffn_norm.weight", H, 1.0f, 0.1f);
    add_matrix(g, rng, "blk.0.attn_q.weight", 2 * 24, H, T_Q8_0, 0.1f);  // последний тензор
    const std::string path = temp_path("eof");
    g.write(path, /*truncate_tail=*/100);  // 100 байт данных attn_q отрезаны
    tio::GGUFModel m;
    EXPECT_THROW(m.load(path), std::runtime_error);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// 7. deepseek2 (MLA + MoE), F32: раньше attn_k_b читался как Q5_0 (F32 ->
//    чтение за тензором), RoPE q_pe/k_pe был NeoX вместо NORM (llama.cpp),
//    роутер: всегда sigmoid + нормировка без exp_probs_b/weights_scale,
//    а BOOL-ключ expert_weights_norm читался как «нет». FP64-эталон ниже.
// ---------------------------------------------------------------------------
namespace {
struct Ds2Dims {
    int H = 32, V = 32, L = 2, nh = 2, kvl = 16, nope = 8, rope = 4, vhd = 8;
    int FF = 32, E = 4, used = 2, EFF = 16;
    float wscale = 2.5f;
    int hk() const { return nope + rope; }
};

struct Ds2Ref {
    Ds2Dims d;
    std::vector<double> emb, out_norm;
    Mat out;
    struct Layer {
        std::vector<double> attn_norm, kv_norm, ffn_norm, probs_b;
        Mat q, kva, o, gate, up, down, gate_inp, sh_gate, sh_up, sh_down;
        std::vector<Mat> kb, vb, eg, eu, ed;  // по головам / экспертам
    };
    std::vector<Layer> layers;
};

std::vector<Mat> add_tensor3(GgufWriter& g, std::mt19937& rng, const std::string& name, int n, int rows,
                             int cols, float scale) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<Mat> out(n);
    std::vector<uint8_t> bytes;
    for (int s = 0; s < n; ++s) {
        out[s].rows = rows; out[s].cols = cols;
        std::vector<float> x(static_cast<size_t>(rows) * cols);
        for (auto& v : x) v = nd(rng) * scale;
        auto b = encode_row(T_F32, x.data(), static_cast<int64_t>(x.size()), out[s].w);
        bytes.insert(bytes.end(), b.begin(), b.end());
    }
    g.tensor(name, {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), static_cast<uint64_t>(n)},
             T_F32, std::move(bytes));
    return out;
}

Ds2Ref write_deepseek2(const std::string& path) {
    Ds2Ref r;
    const Ds2Dims& d = r.d;
    GgufWriter g;
    g.str("general.architecture", "deepseek2");
    g.u32("deepseek2.context_length", 256);
    g.u32("deepseek2.embedding_length", d.H);
    g.u32("deepseek2.block_count", d.L);
    g.u32("deepseek2.feed_forward_length", d.FF);
    g.u32("deepseek2.attention.head_count", d.nh);
    g.u32("deepseek2.attention.head_count_kv", 1);  // узкая llama-формула KV у вызывающих
    g.u32("deepseek2.attention.kv_lora_rank", d.kvl);
    g.u32("deepseek2.attention.key_length", d.kvl + d.rope);
    g.u32("deepseek2.attention.value_length", d.kvl);
    g.u32("deepseek2.attention.key_length_mla", d.hk());
    g.u32("deepseek2.attention.value_length_mla", d.vhd);
    g.u32("deepseek2.rope.dimension_count", d.rope);
    g.f32("deepseek2.rope.freq_base", 10000.0f);
    g.f32("deepseek2.attention.layer_norm_rms_epsilon", 1e-5f);
    g.u32("deepseek2.leading_dense_block_count", 1);
    g.u32("deepseek2.expert_count", d.E);
    g.u32("deepseek2.expert_used_count", d.used);
    g.u32("deepseek2.expert_shared_count", 1);
    g.u32("deepseek2.expert_feed_forward_length", d.EFF);
    g.f32("deepseek2.expert_weights_scale", d.wscale);
    g.boolean("deepseek2.expert_weights_norm", true);
    g.u32("deepseek2.expert_gating_func", 2);  // sigmoid
    add_vocab(g, d.V);
    std::mt19937 rng(99);
    {
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> e(static_cast<size_t>(d.V) * d.H);
        for (auto& v : e) v = nd(rng);
        g.tensor("token_embd.weight", {static_cast<uint64_t>(d.H), static_cast<uint64_t>(d.V)}, T_F32,
                 encode_row(T_F32, e.data(), static_cast<int64_t>(e.size()), r.emb));
    }
    r.out_norm = add_vector(g, rng, "output_norm.weight", d.H, 1.0f, 0.1f);
    r.out = add_matrix(g, rng, "output.weight", d.V, d.H, T_F32, 0.2f);
    const float ws = 1.0f / std::sqrt(static_cast<float>(d.H));
    for (int l = 0; l < d.L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Ds2Ref::Layer L;
        L.attn_norm = add_vector(g, rng, p + "attn_norm.weight", d.H, 1.0f, 0.1f);
        L.q = add_matrix(g, rng, p + "attn_q.weight", d.nh * d.hk(), d.H, T_F32, ws);
        L.kva = add_matrix(g, rng, p + "attn_kv_a_mqa.weight", d.kvl + d.rope, d.H, T_F32, ws);
        L.kv_norm = add_vector(g, rng, p + "attn_kv_a_norm.weight", d.kvl, 1.0f, 0.1f);
        L.kb = add_tensor3(g, rng, p + "attn_k_b.weight", d.nh, d.kvl, d.nope, 0.25f);
        L.vb = add_tensor3(g, rng, p + "attn_v_b.weight", d.nh, d.vhd, d.kvl, 0.25f);
        L.o = add_matrix(g, rng, p + "attn_output.weight", d.H, d.nh * d.vhd, T_F32, 0.3f);
        L.ffn_norm = add_vector(g, rng, p + "ffn_norm.weight", d.H, 1.0f, 0.1f);
        if (l == 0) {
            L.gate = add_matrix(g, rng, p + "ffn_gate.weight", d.FF, d.H, T_F32, ws);
            L.up = add_matrix(g, rng, p + "ffn_up.weight", d.FF, d.H, T_F32, ws);
            L.down = add_matrix(g, rng, p + "ffn_down.weight", d.H, d.FF, T_F32, 0.2f);
        } else {
            L.gate_inp = add_matrix(g, rng, p + "ffn_gate_inp.weight", d.E, d.H, T_F32, 3.0f * ws);
            L.probs_b = add_vector(g, rng, p + "exp_probs_b.bias", d.E, 0.0f, 0.3f);
            L.eg = add_tensor3(g, rng, p + "ffn_gate_exps.weight", d.E, d.EFF, d.H, ws);
            L.eu = add_tensor3(g, rng, p + "ffn_up_exps.weight", d.E, d.EFF, d.H, ws);
            L.ed = add_tensor3(g, rng, p + "ffn_down_exps.weight", d.E, d.H, d.EFF, 0.25f);
            L.sh_gate = add_matrix(g, rng, p + "ffn_gate_shexp.weight", d.EFF, d.H, T_F32, ws);
            L.sh_up = add_matrix(g, rng, p + "ffn_up_shexp.weight", d.EFF, d.H, T_F32, ws);
            L.sh_down = add_matrix(g, rng, p + "ffn_down_shexp.weight", d.H, d.EFF, T_F32, 0.25f);
        }
        r.layers.push_back(std::move(L));
    }
    g.write(path);
    return r;
}

std::vector<double> swiglu(const Mat& gate, const Mat& up, const Mat& down, const std::vector<double>& x) {
    std::vector<double> gv, uv, y;
    matvec(gate, x, gv); matvec(up, x, uv);
    for (size_t i = 0; i < gv.size(); ++i) gv[i] = gv[i] / (1.0 + std::exp(-gv[i])) * uv[i];
    matvec(down, gv, y);
    return y;
}

class Ds2Runner {
public:
    explicit Ds2Runner(const Ds2Ref& r) : r_(r), kc_(r.d.L), vc_(r.d.L) {}
    std::vector<double> step(int token) {
        const Ds2Dims& d = r_.d;
        const int hk = d.hk();
        std::vector<double> x(r_.emb.begin() + static_cast<size_t>(token) * d.H,
                              r_.emb.begin() + static_cast<size_t>(token + 1) * d.H);
        std::vector<double> h, q, kvp, kv, att(d.nh * d.vhd), o;
        for (int l = 0; l < d.L; ++l) {
            const auto& L = r_.layers[l];
            rmsnorm(x, L.attn_norm, 1e-5, h);
            matvec(L.q, h, q);
            matvec(L.kva, h, kvp);
            std::vector<double> lat(kvp.begin(), kvp.begin() + d.kvl), kpe(kvp.begin() + d.kvl, kvp.end());
            rmsnorm(lat, L.kv_norm, 1e-5, kv);
            // NORM RoPE (пары 2i, 2i+1) на k_pe и на q_pe каждой головы
            auto rope = [&](double* v) {
                for (int i = 0; i < d.rope / 2; ++i) {
                    const double th = pos_ * std::pow(10000.0, -2.0 * i / d.rope);
                    const double c = std::cos(th), s = std::sin(th), a = v[2 * i], b = v[2 * i + 1];
                    v[2 * i] = a * c - b * s; v[2 * i + 1] = a * s + b * c;
                }
            };
            rope(kpe.data());
            for (int hh = 0; hh < d.nh; ++hh) rope(q.data() + hh * hk + d.nope);
            std::vector<double> krow(d.nh * hk), vrow(d.nh * d.vhd);
            for (int hh = 0; hh < d.nh; ++hh) {
                for (int c = 0; c < d.nope; ++c) {
                    double acc = 0;
                    for (int rr = 0; rr < d.kvl; ++rr) acc += kv[rr] * L.kb[hh].w[static_cast<size_t>(rr) * d.nope + c];
                    krow[hh * hk + c] = acc;
                }
                for (int c = 0; c < d.rope; ++c) krow[hh * hk + d.nope + c] = kpe[c];
                std::vector<double> vv;
                matvec(L.vb[hh], kv, vv);
                for (int c = 0; c < d.vhd; ++c) vrow[hh * d.vhd + c] = vv[c];
            }
            kc_[l].push_back(krow); vc_[l].push_back(vrow);
            const int T = pos_ + 1;
            for (int hh = 0; hh < d.nh; ++hh) {
                std::vector<double> sc(T);
                double mx = -1e300;
                for (int t = 0; t < T; ++t) {
                    double dot = 0;
                    for (int c = 0; c < hk; ++c) dot += q[hh * hk + c] * kc_[l][t][hh * hk + c];
                    sc[t] = dot / std::sqrt(static_cast<double>(hk)); mx = std::max(mx, sc[t]);
                }
                double se = 0;
                for (int t = 0; t < T; ++t) { sc[t] = std::exp(sc[t] - mx); se += sc[t]; }
                for (int c = 0; c < d.vhd; ++c) {
                    double acc = 0;
                    for (int t = 0; t < T; ++t) acc += sc[t] * vc_[l][t][hh * d.vhd + c];
                    att[hh * d.vhd + c] = acc / se;
                }
            }
            matvec(L.o, att, o);
            for (int i = 0; i < d.H; ++i) x[i] += o[i];
            rmsnorm(x, L.ffn_norm, 1e-5, h);
            std::vector<double> f;
            if (l == 0) {
                f = swiglu(L.gate, L.up, L.down, h);
            } else {
                std::vector<double> lg;
                matvec(L.gate_inp, h, lg);
                std::vector<double> pr(d.E), sel(d.E);
                for (int e = 0; e < d.E; ++e) { pr[e] = 1.0 / (1.0 + std::exp(-lg[e])); sel[e] = pr[e] + L.probs_b[e]; }
                std::vector<int> idx(d.E);
                for (int e = 0; e < d.E; ++e) idx[e] = e;
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sel[a] > sel[b]; });
                double wsum = 0;
                for (int k = 0; k < d.used; ++k) wsum += pr[idx[k]];
                f.assign(d.H, 0.0);
                for (int k = 0; k < d.used; ++k) {
                    const int e = idx[k];
                    const double w = pr[e] / std::max(wsum, 6.103515625e-5) * d.wscale;
                    const auto y = swiglu(L.eg[e], L.eu[e], L.ed[e], h);
                    for (int i = 0; i < d.H; ++i) f[i] += w * y[i];
                }
                const auto ys = swiglu(L.sh_gate, L.sh_up, L.sh_down, h);
                for (int i = 0; i < d.H; ++i) f[i] += ys[i];
            }
            for (int i = 0; i < d.H; ++i) x[i] += f[i];
        }
        rmsnorm(x, r_.out_norm, 1e-5, h);
        std::vector<double> logits;
        matvec(r_.out, h, logits);
        ++pos_;
        return logits;
    }

private:
    const Ds2Ref& r_;
    std::vector<std::vector<std::vector<double>>> kc_, vc_;
    int pos_ = 0;
};
}  // namespace

TEST(GgufInference, Deepseek2MlaMoeMatchesReference) {
    const std::string path = temp_path("ds2");
    Ds2Ref ref = write_deepseek2(path);
    tio::GGUFModel m;
    m.load(path);
    // KV как у generate()/PromeServe до правки: n_kv_heads*head_dim (узко для MLA).
    m.kv_cache.allocate(m.config.num_layers, 32, m.config.num_kv_heads * m.config.head_dim, false);
    Ds2Runner rr(ref);
    for (size_t i = 0; i < kTokens.size() && !::testing::Test::HasFailure(); ++i) {
        const int t = kTokens[i] % ref.d.V;
        at::Tensor lg = m.forward_decode_cpu(t);
        expect_logits_close(lg.data_ptr<float>(), rr.step(t), "deepseek2 pos " + std::to_string(i));
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// 8. Токенизатор (эталон — правила llama.cpp; ожидаемые ID следуют из
//    конструкции словаря). Словари пишутся тестом, 0 тензоров.
// ---------------------------------------------------------------------------
namespace {
std::string gpt2_byte_str(uint8_t b) {  // GPT-2 bytes_to_unicode
    uint32_t cp;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) cp = b;
    else if (b <= 32) cp = 0x100u + b;
    else if (b <= 160) cp = 0x121u + (b - 127u);
    else cp = 0x143u;
    std::string s;
    if (cp < 0x80) s += static_cast<char>(cp);
    else { s += static_cast<char>(0xC0 | (cp >> 6)); s += static_cast<char>(0x80 | (cp & 0x3F)); }
    return s;
}

struct VocabBuilder {
    std::vector<std::string> toks;
    std::vector<int32_t> types;
    std::vector<float> scores;
    int32_t add(const std::string& t, int32_t type = 1, float score = 0.0f) {
        toks.push_back(t); types.push_back(type); scores.push_back(score);
        return static_cast<int32_t>(toks.size() - 1);
    }
};

tio::GGUFTokenizer load_tok(GgufWriter& g, const std::string& tag) {
    const std::string path = temp_path(tag);
    g.write(path);
    tio::gguf::GGUFReader r;
    r.open(path);
    tio::GGUFTokenizer tok;
    tok.load(r);
    std::remove(path.c_str());
    return tok;
}

// Byte-level BPE: 256 байтовых токенов + слияния (ранг = порядок).
struct Bpe {
    VocabBuilder v;
    std::vector<std::string> merges;
    int32_t byte_id[256];
    Bpe() { for (int b = 0; b < 256; ++b) byte_id[b] = v.add(gpt2_byte_str(static_cast<uint8_t>(b))); }
    int32_t merge(const std::string& a, const std::string& b) {
        merges.push_back(a + " " + b);
        return v.add(a + b);
    }
    tio::GGUFTokenizer load(const std::string& pre, const std::string& tag) {
        GgufWriter g;
        g.str("general.architecture", "llama");
        g.str("tokenizer.ggml.model", "gpt2");
        g.str("tokenizer.ggml.pre", pre);
        g.str_arr("tokenizer.ggml.tokens", v.toks);
        g.i32_arr("tokenizer.ggml.token_type", v.types);
        g.str_arr("tokenizer.ggml.merges", merges);
        g.u32("tokenizer.ggml.bos_token_id", 0);
        g.u32("tokenizer.ggml.eos_token_id", 0);
        return load_tok(g, tag);
    }
};

using Ids = std::vector<int32_t>;
}  // namespace

// Qwen2-претокенизатор: \s*[\r\n]+ держит "\n\n" одним словом (слияние "Ċ Ċ"),
// [^\r\n\p{L}\p{N}]?\p{L}+ прикрепляет апостроф к буквам ("'all").
TEST(GgufTokenizer, Qwen2PreTokenizerNewlinesAndPunctuation) {
    Bpe b;
    const std::string NL = gpt2_byte_str('\n');
    const int32_t nl2 = b.merge(NL, NL);
    const int32_t q_a = b.merge("'", "a");
    const int32_t q_al = b.merge("'a", "l");
    const int32_t q_all = b.merge("'al", "l");
    auto tok = b.load("qwen2", "tok_qwen2");
    EXPECT_EQ(tok.encode("a\n\nb", false), (Ids{b.byte_id['a'], nl2, b.byte_id['b']}));
    EXPECT_EQ(tok.encode("y'all", false), (Ids{b.byte_id['y'], q_all}));
    (void)q_a; (void)q_al;
}

// LLaMA-3: цифры группами по 3 слева (\p{N}{1,3}), затем BPE внутри группы.
TEST(GgufTokenizer, Llama3DigitGroupsOfThree) {
    Bpe b;
    const int32_t t12 = b.merge("1", "2");
    const int32_t t34 = b.merge("3", "4");    // ранг выше "12 3": без групп вышло бы 12|34|5
    const int32_t t123 = b.merge("12", "3");
    const int32_t t45 = b.merge("4", "5");
    auto tok = b.load("llama-bpe", "tok_llama3");
    EXPECT_EQ(tok.encode("12345", false), (Ids{t123, t45}));
    (void)t12; (void)t34;
}

// Спецтокены — по token_type (CONTROL/USER_DEFINED), а не по имени "<...>":
// обычный токен "<unk>" в тексте остаётся текстом.
TEST(GgufTokenizer, SpecialTokensByTypeNotByName) {
    Bpe b;
    const int32_t lt_u = b.merge("<", "u");
    const int32_t lt_un = b.merge("<u", "n");
    const int32_t lt_unk = b.merge("<un", "k");
    const int32_t plain_unk = b.merge("<unk", ">");       // NORMAL-токен "<unk>"
    const int32_t ctrl = b.v.add("<|im_start|>", 3);      // CONTROL
    auto tok = b.load("qwen2", "tok_special");
    const Ids got = tok.encode("<unk><|im_start|>x", false);
    // Qwen2-претокенизатор делит "<unk>" на "<unk" и ">" (как HF: " <", "unk", ">").
    EXPECT_EQ(got, (Ids{lt_unk, b.byte_id['>'], ctrl, b.byte_id['x']}));
    EXPECT_EQ(std::count(got.begin(), got.end(), plain_unk), 0) << "NORMAL token '<unk>' treated as special";
    (void)lt_u; (void)lt_un;
}

// Некорректный UTF-8 -> U+FFFD (контракт llama.cpp unicode_cpts_from_utf8).
TEST(GgufTokenizer, InvalidUtf8BecomesReplacementCharacter) {
    Bpe b;
    auto tok = b.load("qwen2", "tok_utf8");
    EXPECT_EQ(tok.encode("\xff", false), (Ids{b.byte_id[0xEF], b.byte_id[0xBF], b.byte_id[0xBD]}));
}

// SentencePiece: пробел-префикс, пробелы -> "▁" без схлопывания, '\t' — byte-fallback,
// слияние по score (llama.cpp llm_tokenizer_spm).
TEST(GgufTokenizer, SentencePieceKeepsWhitespace) {
    VocabBuilder v;
    v.add("<unk>", 2); v.add("<s>", 3); v.add("</s>", 3);
    int32_t byte_tok[256];
    for (int i = 0; i < 256; ++i) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", i);
        byte_tok[i] = v.add(buf, 6);
    }
    const std::string U = "\xE2\x96\x81";  // ▁
    const int32_t sp = v.add(U, 1, -1.0f);
    v.add(U + U, 1, -20.0f);
    const int32_t sp_a = v.add(U + "a", 1, -2.0f);
    const int32_t sp_b = v.add(U + "b", 1, -2.0f);
    const int32_t sp_h = v.add(U + "h", 1, -3.0f);
    const int32_t sp_he = v.add(U + "he", 1, -2.9f);
    v.add(U + "hel", 1, -2.8f);
    v.add(U + "hell", 1, -2.7f);
    const int32_t sp_hello = v.add(U + "hello", 1, -2.6f);
    for (const char* c : {"a", "b", "e", "h", "l", "o"}) v.add(c, 1, -10.0f);
    GgufWriter g;
    g.str("general.architecture", "llama");
    g.str("tokenizer.ggml.model", "llama");
    g.str_arr("tokenizer.ggml.tokens", v.toks);
    g.i32_arr("tokenizer.ggml.token_type", v.types);
    g.f32_arr("tokenizer.ggml.scores", v.scores);
    g.u32("tokenizer.ggml.bos_token_id", 1);
    g.u32("tokenizer.ggml.eos_token_id", 2);
    auto tok = load_tok(g, "tok_spm");
    EXPECT_EQ(tok.encode(" hello", false), (Ids{sp, sp_hello}));
    EXPECT_EQ(tok.encode("a  b", false), (Ids{sp_a, sp, sp_b}));
    const int32_t b_id = tok.encode("xb", false).back();  // "b" как токен словаря
    EXPECT_EQ(tok.encode("a\tb", false), (Ids{sp_a, byte_tok['\t'], b_id}));
    (void)sp_h; (void)sp_he;
}

// ---------------------------------------------------------------------------
// 9. Сэмплинг: NaN в logits[0] замораживал argmax (все сравнения ложны) — жадный
//    выбор молча давал токен 0; при NaN/-inf во всех логитах возвращался 0/vocab-1.
// ---------------------------------------------------------------------------
TEST(GgufSampling, NonFiniteLogitsHandledExplicitly) {
    tio::GGUFModel m;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float ninf = -std::numeric_limits<float>::infinity();
    at::Tensor lg = at::empty({1, 8});
    float* p = lg.mutable_data_ptr<float>();
    const float v1[8] = {nan, 0.1f, 0.2f, 0.3f, 0.4f, 2.0f, 0.5f, 0.6f};
    std::memcpy(p, v1, sizeof(v1));
    EXPECT_EQ(m.sample_token(lg, 0.0f, 0, 1.0f), 5);        // NaN не выбирается
    for (int i = 0; i < 8; ++i) p[i] = nan;
    EXPECT_THROW(m.sample_token(lg, 0.0f, 0, 1.0f), std::runtime_error);
    EXPECT_THROW(m.sample_token(lg, 0.7f, 40, 0.9f), std::runtime_error);
    for (int i = 0; i < 8; ++i) p[i] = ninf;
    EXPECT_THROW(m.sample_token(lg, 0.7f, 0, 1.0f), std::runtime_error);
    std::memcpy(p, v1, sizeof(v1));
    for (int r = 0; r < 20; ++r) {                            // NaN не сэмплируется
        const int32_t t = m.sample_token(lg, 1.0f, 0, 1.0f);
        EXPECT_NE(t, 0);
        EXPECT_GE(t, 0);
        EXPECT_LT(t, 8);
    }
}

#ifndef _WIN32
// ---------------------------------------------------------------------------
// 7. TP: K-срез attn_output по квант-блокам не совпадал с головами ранга
//    (q_dim/nprocs не кратно блоку) — молча неверные логиты. Q8_0, 4 головы
//    по 8 → q_dim_local = 16 < блока 32. Ранг 1 — отдельный процесс (exec).
// ---------------------------------------------------------------------------
namespace {
Spec tp_spec() {
    Spec s; s.wtype = T_Q8_0; s.H = 32; s.L = 2; s.nh = 4; s.nkv = 2; s.hd = 8; s.inter = 256; s.V = 64;
    return s;
}
int run_tp_rank(int rank, const std::string& path, int port, std::vector<std::vector<float>>* out) {
    torch::distributed::DDPConfig cfg;
    cfg.rank = rank; cfg.world_size = 2;
    cfg.master_addr = "127.0.0.1"; cfg.master_port = port; cfg.timeout_sec = 60;
    torch::distributed::init_process_group(cfg);
    tio::GGUFModel m;
    m.load(path);
    if (!m.init_tensor_parallel(rank, 2)) return 3;
    m.tp_allocate_kv_cache(32);
    for (int t : kTokens) {
        at::Tensor lg = m.forward_decode_cpu_tp(t);
        if (out) out->emplace_back(lg.data_ptr<float>(), lg.data_ptr<float>() + m.config.vocab_size);
    }
    torch::distributed::destroy_process_group();
    return 0;
}
}  // namespace

// Вспомогательный «тест» ранга 1: запускается только из TP-теста через exec.
TEST(GgufInferenceTpHelper, DISABLED_Rank1) {
    const char* p = std::getenv("PT_A13_TP_MODEL");
    const char* port = std::getenv("PT_A13_TP_PORT");
    ASSERT_TRUE(p && port);
    ASSERT_EQ(run_tp_rank(1, p, std::atoi(port), nullptr), 0);
}

TEST(GgufInference, TensorParallelUnalignedHeadsMatchReference) {
    const Spec s = tp_spec();
    const std::string path = temp_path("tp");
    RefModel ref = write_llama(s, path);
    const int port = 29000 + static_cast<int>(getpid() % 2000);
    char exe[4096];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    ASSERT_GT(n, 0);
    exe[n] = 0;
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        setenv("PT_A13_TP_MODEL", path.c_str(), 1);
        setenv("PT_A13_TP_PORT", std::to_string(port).c_str(), 1);
        execl(exe, exe, "--gtest_filter=GgufInferenceTpHelper.DISABLED_Rank1",
              "--gtest_also_run_disabled_tests", static_cast<char*>(nullptr));
        _exit(127);
    }
    std::vector<std::vector<float>> logits;
    int rc = -1;
    try {
        rc = run_tp_rank(0, path, port, &logits);
    } catch (const std::exception& e) {
        ADD_FAILURE() << "rank 0: " << e.what();
    }
    int st = 0;
    waitpid(child, &st, 0);
    ASSERT_EQ(rc, 0);
    ASSERT_TRUE(WIFEXITED(st) && WEXITSTATUS(st) == 0) << "rank 1 failed, status " << st;
    RefRunner rr(ref);
    ASSERT_EQ(logits.size(), kTokens.size());
    for (size_t i = 0; i < kTokens.size() && !::testing::Test::HasFailure(); ++i) {
        expect_logits_close(logits[i].data(), rr.step(kTokens[i]), "tp pos " + std::to_string(i));
    }
    std::remove(path.c_str());
}
#endif

// Кэш префиксов ячейки: продолжение диалога (промпт = прежний промпт + поданные
// при декоде токены + новое) считает только хвост, логиты побитово как у
// чистой ячейки; расходящийся промпт переиспользует только общее начало.
TEST(GgufInference, BatchPrefixCacheMatchesFreshSlot) {
    Spec s; s.wtype = T_Q8_0;
    const std::string path = temp_path("batch_prefix");
    write_llama(s, path);
    const int64_t V = s.V;
    tio::GGUFModel m;
    m.load(path);
    ASSERT_TRUE(m.batch_decode_supported());
    ASSERT_EQ(m.batch_init(2, 64), 2);
    auto fresh = [&](const std::vector<int64_t>& p) {
        m.batch_slot_reset(1);
        EXPECT_EQ(m.batch_prefix_len(1, p), 0);
        at::Tensor lg = m.batch_prefill(1, p);
        EXPECT_EQ(m.batch_last_prefill_reused(), 0);
        return std::vector<float>(lg.data_ptr<float>(), lg.data_ptr<float>() + V);
    };

    const std::vector<int64_t> A = {1, 5, 9, 13};
    at::Tensor lg = m.batch_prefill(0, A);
    std::vector<int64_t> fed;
    int tok = argmax_row(lg.data_ptr<float>(), V);
    for (int i = 0; i < 3; ++i) {
        const int slot = 0;
        m.batch_decode(&tok, &slot, 1);
        fed.push_back(tok);
        int out = -1;
        m.batch_argmax(1, std::vector<std::vector<int32_t>>(1), std::vector<float>(1, 1.0f), &out);
        tok = out;
    }
    ASSERT_EQ(m.batch_slot_len(0), 7);

    // продолжение: всё, что лежит в ячейке, + два новых токена
    std::vector<int64_t> P2 = A;
    P2.insert(P2.end(), fed.begin(), fed.end());
    P2.push_back(7);
    P2.push_back(8);
    EXPECT_EQ(m.batch_prefix_len(0, P2), 7);
    lg = m.batch_prefill(0, P2);
    EXPECT_EQ(m.batch_last_prefill_reused(), 7);
    EXPECT_EQ(m.batch_slot_len(0), static_cast<int64_t>(P2.size()));
    std::vector<float> cached(lg.data_ptr<float>(), lg.data_ptr<float>() + V);
    std::vector<float> want = fresh(P2);
    ASSERT_EQ(std::memcmp(cached.data(), want.data(), V * sizeof(float)), 0) << "continuation";

    // тот же промпт ещё раз: пересчитывается только последний токен
    EXPECT_EQ(m.batch_prefix_len(0, P2), static_cast<int64_t>(P2.size()) - 1);
    lg = m.batch_prefill(0, P2);
    ASSERT_EQ(std::memcmp(lg.data_ptr<float>(), want.data(), V * sizeof(float)), 0) << "same prompt";

    // расходится после двух токенов
    const std::vector<int64_t> P3 = {1, 5, 44, 45, 46};
    EXPECT_EQ(m.batch_prefix_len(0, P3), 2);
    lg = m.batch_prefill(0, P3);
    EXPECT_EQ(m.batch_last_prefill_reused(), 2);
    cached.assign(lg.data_ptr<float>(), lg.data_ptr<float>() + V);
    want = fresh(P3);
    ASSERT_EQ(std::memcmp(cached.data(), want.data(), V * sizeof(float)), 0) << "divergent";

    // сброс ячейки стирает кэш
    m.batch_slot_reset(0);
    EXPECT_EQ(m.batch_prefix_len(0, P3), 0);
}

// Префилл кусками (batch_prefill_part) — логиты побитово как у префилла целиком;
// продолжение с неверной позиции отклоняется.
TEST(GgufInference, BatchPrefillInPartsMatchesWhole) {
    Spec s; s.wtype = T_Q8_0;
    const std::string path = temp_path("batch_parts");
    write_llama(s, path);
    const int64_t V = s.V;
    tio::GGUFModel m;
    m.load(path);
    ASSERT_TRUE(m.batch_decode_supported());
    ASSERT_EQ(m.batch_init(2, 64), 2);
    const std::vector<int64_t> P = {1, 5, 9, 13, 21, 34, 2, 7, 11};
    at::Tensor whole = m.batch_prefill(1, P);
    std::vector<float> want(whole.data_ptr<float>(), whole.data_ptr<float>() + V);
    for (int64_t lim : {1, 2, 4, 8}) {
        m.batch_slot_reset(0);
        at::Tensor lg;
        int64_t pos = 0;
        int parts = 0;
        do {
            pos = m.batch_prefill_part(0, P, pos, lim, &lg);
            ++parts;
            EXPECT_EQ(m.batch_slot_len(0), pos);
        } while (pos < static_cast<int64_t>(P.size()));
        EXPECT_EQ(parts, static_cast<int>((P.size() + lim - 1) / lim)) << "limit " << lim;
        ASSERT_EQ(std::memcmp(lg.data_ptr<float>(), want.data(), V * sizeof(float)), 0) << "limit " << lim;
    }
    m.batch_slot_reset(0);
    at::Tensor lg;
    EXPECT_EQ(m.batch_prefill_part(0, P, 0, 3, &lg), 3);
    EXPECT_THROW(m.batch_prefill_part(0, P, 5, 3, &lg), std::runtime_error);   // в ячейке 3, не 5
}

#ifdef PT_GGUF_TESTS_ON_CUDA
// ============================================================================
// Те же сценарии кэша префиксов и префилла кусками — путями видеокарты (сборка
// gguf_inference_cuda_tests). Там префилл считает куски матрично, и ответ не
// должен зависеть от того, как промпт порезан: кэшем префиксов (остался один
// последний токен или хвост), кусками при декоде соседей или целиком. Размеры
// модели — кратные 256, чтобы шли батчевые ядра. Без видеокарты — пропуск.
// ============================================================================
namespace {
bool have_cuda_device() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}
Spec cuda_spec() {
    Spec s;
    s.wtype = T_Q8_0;
    s.H = 256; s.nh = 4; s.nkv = 2; s.hd = 64; s.inter = 512; s.V = 256;
    return s;
}
std::vector<float> row_of(const at::Tensor& lg, int64_t V) {   // логиты префилла — на процессоре
    return std::vector<float>(lg.data_ptr<float>(), lg.data_ptr<float>() + V);
}
}  // namespace

// Тот же промпт ещё раз: кэш оставляет один последний токен — логиты побитово
// как у префилла целиком; расходящийся промпт (общее начало 6 токенов) — тоже.
TEST(GgufInferenceOnCuda, PrefixCacheMatchesFreshSlot) {
    if (!have_cuda_device()) GTEST_SKIP() << "no CUDA device";
    const Spec s = cuda_spec();
    const std::string path = temp_path("cuda_prefix");
    write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    m.to_cuda();
    m.load_quantized_to_cuda();
    ASSERT_TRUE(m.batch_decode_supported());
    ASSERT_EQ(m.batch_init(2, 64), 2);
    auto fresh = [&](const std::vector<int64_t>& p) {
        m.batch_slot_reset(1);
        at::Tensor lg = m.batch_prefill(1, p);
        EXPECT_EQ(m.batch_last_prefill_reused(), 0);
        return row_of(lg, s.V);
    };
    const std::vector<int64_t> P = {1, 5, 9, 13, 21, 34, 2, 7, 11, 40, 3, 17};
    const std::vector<float> want = fresh(P);
    m.batch_prefill(0, P);
    EXPECT_EQ(m.batch_prefix_len(0, P), static_cast<int64_t>(P.size()) - 1);
    at::Tensor lg = m.batch_prefill(0, P);
    EXPECT_EQ(m.batch_last_prefill_reused(), static_cast<int64_t>(P.size()) - 1);
    ASSERT_EQ(std::memcmp(row_of(lg, s.V).data(), want.data(), s.V * sizeof(float)), 0) << "same prompt";

    const std::vector<int64_t> P2 = {1, 5, 9, 13, 21, 34, 50, 51, 52, 53, 54, 55, 56, 57};
    EXPECT_EQ(m.batch_prefix_len(0, P2), 6);
    lg = m.batch_prefill(0, P2);
    EXPECT_EQ(m.batch_last_prefill_reused(), 6);
    ASSERT_EQ(std::memcmp(row_of(lg, s.V).data(), fresh(P2).data(), s.V * sizeof(float)), 0) << "divergent";
    std::remove(path.c_str());
}

// Префилл кусками по 1, 2, 3, 5 и 8 токенов — логиты побитово как у префилла целиком.
TEST(GgufInferenceOnCuda, PrefillInPartsMatchesWhole) {
    if (!have_cuda_device()) GTEST_SKIP() << "no CUDA device";
    const Spec s = cuda_spec();
    const std::string path = temp_path("cuda_parts");
    write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    m.to_cuda();
    m.load_quantized_to_cuda();
    ASSERT_TRUE(m.batch_decode_supported());
    ASSERT_EQ(m.batch_init(2, 64), 2);
    std::vector<int64_t> P;
    for (int i = 0; i < 40; ++i) P.push_back((i * 37 + 11) % s.V);
    const std::vector<float> want = row_of(m.batch_prefill(1, P), s.V);
    for (int64_t lim : {1, 2, 3, 5, 8}) {
        m.batch_slot_reset(0);
        at::Tensor lg;
        int64_t pos = 0;
        do pos = m.batch_prefill_part(0, P, pos, lim, &lg);
        while (pos < static_cast<int64_t>(P.size()));
        ASSERT_EQ(std::memcmp(row_of(lg, s.V).data(), want.data(), s.V * sizeof(float)), 0) << "limit " << lim;
    }
    std::remove(path.c_str());
}

// Длинный промпт (куски больше 64 токенов): целиком и кусками по 40 и 70 —
// побитово одинаково, только если префилл любой длины идёт батчевым ядром
// (PT_BATCH_PREFILL_ALL=1); по умолчанию куски больше 64 идут HGEMM, чьи строки
// зависят от размера куска, — тогда тест пропускается (PT_TEST_LONG_PREFILL=1 —
// всё равно проверить).
TEST(GgufInferenceOnCuda, LongPrefillInPartsMatchesWhole) {
    if (!have_cuda_device()) GTEST_SKIP() << "no CUDA device";
    auto on = [](const char* n) { const char* e = std::getenv(n); return e && e[0] == '1'; };
    if (!on("PT_BATCH_PREFILL_ALL") && !on("PT_TEST_LONG_PREFILL"))
        GTEST_SKIP() << "prompts > 64 tokens go through HGEMM (PT_BATCH_PREFILL_ALL=0)";
    const Spec s = cuda_spec();
    const std::string path = temp_path("cuda_long");
    write_llama(s, path);
    tio::GGUFModel m;
    m.load(path);
    m.to_cuda();
    m.load_quantized_to_cuda();
    ASSERT_TRUE(m.batch_decode_supported());
    ASSERT_EQ(m.batch_init(2, 256), 2);
    std::vector<int64_t> P;
    for (int i = 0; i < 150; ++i) P.push_back((i * 53 + 7) % s.V);
    const std::vector<float> want = row_of(m.batch_prefill(1, P), s.V);
    for (int64_t lim : {40, 70}) {
        m.batch_slot_reset(0);
        at::Tensor lg;
        int64_t pos = 0;
        do pos = m.batch_prefill_part(0, P, pos, lim, &lg);
        while (pos < static_cast<int64_t>(P.size()));
        ASSERT_EQ(std::memcmp(row_of(lg, s.V).data(), want.data(), s.V * sizeof(float)), 0) << "limit " << lim;
    }
    std::remove(path.c_str());
}

// Только тесты на видеокарте (остальные идут в gguf_inference_tests); свой
// --gtest_filter сильнее.
int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    bool has_filter = false;
    for (int i = 1; i < argc; ++i) has_filter = has_filter || std::strncmp(argv[i], "--gtest_filter", 14) == 0;
    if (!has_filter) ::testing::GTEST_FLAG(filter) = "GgufInferenceOnCuda.*";
    return RUN_ALL_TESTS();
}
#endif  // PT_GGUF_TESTS_ON_CUDA
