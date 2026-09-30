#pragma once
// ============================================================================
// deepseek2_forward.h — MLA + MoE forward kernels for GigaChat3 / DeepSeek-V2/V3
// ============================================================================
//
// Implements Multi-head Latent Attention (MLA) and Mixture-of-Experts (MoE)
// forward passes for the deepseek2 architecture. The full GigaChat3.1-10B-A1.8B
// inference uses these in place of the standard llama-family GQA attention and
// dense FFN. Both functions are decode-only (single token, position `pos`).
//
// Layout reminder (GigaChat3.1):
//   hidden_size H = 1536          n_heads = 32        kv_lora_rank = 512
//   key_length_mla = 192          key_length_rope = 64
//   value_length_mla = 192        head_dim_full = 256 (= 192 + 64)
//   expert_count = 64             expert_used_count = 4
//   expert_shared_count = 1       expert_FF = 1280
//
// MLA cache layout (uncompressed, one entry per generated token):
//   K_cache_layer[T, n_heads, 256] — concat of k_nope (192) + k_pe (shared 64)
//   V_cache_layer[T, n_heads, 192] — per-head V
// We could store kv_compressed (512+64) once and re-expand each step, saving
// 4× cache memory; that optimization belongs to a later phase.
//
// Both functions assume scratch is at least:
//   MLA  : n_heads*256 + 576 + n_heads*192 + n_heads*192 + n_heads*192 floats
//   MoE  : 2*expert_FF (gate+up) + H (down out) + expert_count (router) +
//          expert_used_count*H (per-expert outs) + H (shared expert out) floats
//
// References: llama.cpp src/models/deepseek2.cpp (MIT) for tensor shapes &
// math. Kernels here are independent CPU implementations targeting the same
// numerical contract.
// ============================================================================

#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>

#include "torch/io/cpu_quant_gemv.h"
#include "torch/io/gguf_dequant.h"
#include "torch/io/gguf_model.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"

namespace torch {
namespace io {

// ----------------------------------------------------------------------------
// Transposed Q5_0 GEMV — for deepseek2 attn_k_b layout.
//
// attn_k_b GGUF storage is [n_heads, kv_lora, qk_nope] with qk_nope INNERMOST
// (per-head matrix M[r=kv_lora][c=qk_nope]). Standard row-major GEMV expects
// W[N=output, K=reduction] → cannot be applied directly here because the
// "output" dimension (qk_nope) is the inner one in M.
//
// We compute y[c] = sum_r M[r, c] * x[r] for r in 0..K_rows, c in 0..N_cols
// by walking M row-by-row (cache-friendly) and accumulating into y.
//
// Per Q5_0: each block = 32 elements packed as 2B FP16 scale + 4B qh + 16B qs.
// row size in bytes = (N_cols / 32) * 22.
//
// Inputs:
//   data           — pointer to start of one head slice
//   x              — input vector [K_rows]
//   y              — output vector [N_cols], MUST be zeroed (we accumulate)
//   K_rows         — reduction (e.g. 512 for kv_lora_rank)
//   N_cols         — output (e.g. 128 for qk_nope_head_dim), must be % 32 == 0
// ----------------------------------------------------------------------------
inline void cpu_quant_transposed_gemv_q5_0(
    const uint8_t* data,
    const float*   x,
    float*         y,
    int64_t        K_rows,
    int64_t        N_cols
) {
    const int64_t blocks_per_row = N_cols / 32;
    const int64_t row_bytes      = blocks_per_row * 22;
    std::memset(y, 0, N_cols * sizeof(float));
    for (int64_t r = 0; r < K_rows; ++r) {
        const uint8_t* row = data + r * row_bytes;
        const float    xr  = x[r];
        for (int64_t blk = 0; blk < blocks_per_row; ++blk) {
            const uint8_t* block = row + blk * 22;
            uint16_t scale_h;
            std::memcpy(&scale_h, block, 2);
            uint32_t qh;
            std::memcpy(&qh, block + 2, 4);
            const uint8_t* qs = block + 6;
            const float scale = gguf::fp16_to_fp32(scale_h);
            const float xs    = xr * scale;
            float* yblk       = y + blk * 32;
            for (int j = 0; j < 16; ++j) {
                int low0  = qs[j] & 0x0F;
                int low1  = qs[j] >> 4;
                int high0 = (qh >> j) & 1;
                int high1 = (qh >> (j + 16)) & 1;
                int q0 = (low0 | (high0 << 4)) - 16;
                int q1 = (low1 | (high1 << 4)) - 16;
                yblk[j]      += xs * static_cast<float>(q0);
                yblk[j + 16] += xs * static_cast<float>(q1);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Общие помощники MLA/MoE decode (аудит A13).
// Раньше: GEMV вызывался без проверки веса (невалидный тип -> cpu_quant_gemv на
// nullptr: крэш или молча мусор), attn_k_b всегда читался как Q5_0 (F32/F16/Q8_0
// -> чтение за тензором, segfault), RoPE q_pe/k_pe был NeoX, хотя llama.cpp для
// deepseek2 использует NORM (интерливный), YaRN-масштаб kq и cos/sin не совпадал
// с llama.cpp, роутер игнорировал expert_gating_func / exp_probs_b /
// expert_weights_norm / expert_weights_scale / группы экспертов.
// ----------------------------------------------------------------------------
namespace mla_detail {

inline void check_weight(const QuantizedWeight& w, int64_t K, int64_t N, const char* name) {
    if (!w.valid || !w.cpu_data) {
        throw std::runtime_error(std::string("deepseek2: weight ") + name +
                                 " is unavailable (missing tensor or unsupported GGML type)");
    }
    if (w.cols != K || w.rows != N) {
        throw std::runtime_error(std::string("deepseek2: weight ") + name + " has shape [" +
                                 std::to_string(w.rows) + ", " + std::to_string(w.cols) +
                                 "], expected [" + std::to_string(N) + ", " + std::to_string(K) + "]");
    }
}

inline void gemv(const QuantizedWeight& w, const float* x, float* y, int64_t K, int64_t N, const char* name) {
    check_weight(w, K, N, name);
    cpu_quant::cpu_quant_gemv(w.quant_type, w.cpu_data, x, y, K, N, w.row_stride_bytes, nullptr);
}

inline void gemv_slice(const QuantizedWeight& w, int64_t slice, const float* x, float* y,
                       int64_t K, int64_t N, const char* name) {
    check_weight(w, K, N, name);
    cpu_quant::cpu_quant_gemv_3d_indexed(w.quant_type, w.cpu_data, x, y, K, N, 0, slice,
                                         w.row_stride_bytes, nullptr);
}

// y[c] = sum_r M[r, c] * x[r], M: K_rows x N_cols, строки подряд, любой деквантуемый тип.
inline void transposed_gemv_any(uint32_t type, const uint8_t* data, const float* x, float* y,
                                int64_t K_rows, int64_t N_cols, std::vector<float>& tmp) {
    if (type == gguf::GGML_TYPE_Q5_0) {
        cpu_quant_transposed_gemv_q5_0(data, x, y, K_rows, N_cols);
        return;
    }
    const auto t = static_cast<gguf::GGMLType>(type);
    const int64_t bs = gguf::ggml_block_size(t);
    const int64_t rb = N_cols / bs * gguf::ggml_type_block_bytes(t);
    tmp.resize(N_cols);
    std::memset(y, 0, N_cols * sizeof(float));
    for (int64_t r = 0; r < K_rows; ++r) {
        gguf::dequantize(t, data + r * rb, tmp.data(), N_cols);
        const float xr = x[r];
        for (int64_t c = 0; c < N_cols; ++c) y[c] += xr * tmp[c];
    }
}

// cos/sin как ggml rope_yarn (ggml-cpu): theta_i = pos * base^(-2i/n_dims),
// смесь interp/extrap по рампе corr_dims, mscale = attn_factor * (1 + 0.1 ln(1/freq_scale)).
inline void rope_cos_sin_yarn(float* cos_out, float* sin_out, int64_t pos, int64_t n_dims,
                              float base, float freq_scale, float ext_factor, float attn_factor,
                              float corr0, float corr1) {
    for (int64_t i = 0; i < n_dims / 2; ++i) {
        const double theta_extrap = static_cast<double>(pos) *
                                    std::pow(static_cast<double>(base), -2.0 * i / n_dims);
        const double theta_interp = freq_scale * theta_extrap;
        double theta = theta_interp;
        double mscale = attn_factor;
        if (ext_factor != 0.0f) {
            const double y = (i - corr0) / std::max(0.001, static_cast<double>(corr1 - corr0));
            const double ramp_mix = (1.0 - std::min(1.0, std::max(0.0, y))) * ext_factor;
            theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            mscale *= 1.0 + 0.1 * std::log(1.0 / freq_scale);
        }
        cos_out[i] = static_cast<float>(std::cos(theta) * mscale);
        sin_out[i] = static_cast<float>(std::sin(theta) * mscale);
    }
}

// NORM (интерливный) RoPE: пары (2d, 2d+1).
inline void rope_apply_norm(float* v, const float* c, const float* s, int64_t n_dims) {
    for (int64_t d = 0; d < n_dims / 2; ++d) {
        const float x0 = v[2 * d], x1 = v[2 * d + 1];
        v[2 * d]     = x0 * c[d] - x1 * s[d];
        v[2 * d + 1] = x0 * s[d] + x1 * c[d];
    }
}

}  // namespace mla_detail

// ----------------------------------------------------------------------------
// MLA attention forward — decode (single token at position `pos`)
// ----------------------------------------------------------------------------
//   x_norm [H] (attn_norm применён), K/V кэш слоя: строки по cache_stride floats,
//   K-строка = n_heads * key_length_mla ([k_nope ; k_pe] на голову), V-строка =
//   n_heads * value_length_mla. y_out [H] = attn_output @ attn.
inline void mla_attention_forward_decode(
    const float*               x_norm,
    const TransformerLayer&    layer,
    const TransformerConfig&   config,
    float*                     K_cache_layer,
    float*                     V_cache_layer,
    int64_t                    pos,
    float*                     y_out,
    float*                     /*scratch (не используется)*/,
    int64_t                    cache_stride = 0
) {
    const int64_t H         = config.hidden_size;
    const int64_t n_heads   = config.num_heads;
    const int64_t head_full = config.key_length_mla;      // qk_nope + qk_rope
    const int64_t rope_dim  = config.key_length_rope;     // qk_rope (rope.dimension_count)
    const int64_t no_rope   = head_full - rope_dim;
    const int64_t kvla      = config.kv_lora_rank;
    const int64_t v_dim     = config.value_length_mla;
    const int64_t T         = pos + 1;
    const int64_t k_stride  = n_heads * head_full;
    const int64_t v_stride  = n_heads * v_dim;
    const int64_t k_phys = (cache_stride > 0) ? cache_stride : k_stride;
    const int64_t v_phys = (cache_stride > 0) ? cache_stride : v_stride;

    static thread_local std::vector<float> q_full, kv_c, k_nope_all, v_all, attn_out, tmp, scores;
    q_full.resize(n_heads * head_full);
    kv_c.resize(kvla + rope_dim);
    k_nope_all.resize(n_heads * no_rope);
    v_all.resize(n_heads * v_dim);
    attn_out.resize(n_heads * v_dim);
    scores.resize(T);

    // 1. Q: [n_heads * head_full] = attn_q @ x_norm
    mla_detail::gemv(layer.q_attn_q, x_norm, q_full.data(), H, n_heads * head_full, "attn_q");
    // 2. Сжатое KV + k_pe: [kvla + rope] = attn_kv_a_mqa @ x_norm
    mla_detail::gemv(layer.q_attn_kv_a_mqa, x_norm, kv_c.data(), H, kvla + rope_dim, "attn_kv_a_mqa");
    float* k_pe = kv_c.data() + kvla;
    // 3. RMSNorm латента (attn_kv_a_norm)
    {
        if (!layer.attn_kv_a_norm.defined() || layer.attn_kv_a_norm.numel() != kvla) {
            throw std::runtime_error("deepseek2: attn_kv_a_norm is missing or has a wrong size");
        }
        const float* gamma = layer.attn_kv_a_norm.data_ptr<float>();
        double ss = 0;
        for (int64_t j = 0; j < kvla; ++j) ss += static_cast<double>(kv_c[j]) * kv_c[j];
        const float rms = 1.0f / std::sqrt(static_cast<float>(ss / kvla) + config.rms_norm_eps);
        for (int64_t j = 0; j < kvla; ++j) kv_c[j] = kv_c[j] * rms * gamma[j];
    }
    // 4. K_nope по головам: attn_k_b[h] хранится [kv_lora, qk_nope] (qk_nope внутри).
    {
        const QuantizedWeight& kb = layer.q_attn_k_b;
        if (!kb.valid || !kb.cpu_data || kb.rows != kvla || kb.cols != no_rope) {
            throw std::runtime_error("deepseek2: attn_k_b is unavailable or has a wrong shape");
        }
        const int64_t slice_bytes = kb.rows * kb.row_stride_bytes;
        const uint8_t* base = static_cast<const uint8_t*>(kb.cpu_data);
        for (int64_t h = 0; h < n_heads; ++h) {
            mla_detail::transposed_gemv_any(kb.quant_type, base + h * slice_bytes, kv_c.data(),
                                            k_nope_all.data() + h * no_rope, kvla, no_rope, tmp);
        }
    }
    // 5. V по головам: attn_v_b[h] = [v_dim, kv_lora]
    for (int64_t h = 0; h < n_heads; ++h) {
        mla_detail::gemv_slice(layer.q_attn_v_b, h, kv_c.data(), v_all.data() + h * v_dim,
                               kvla, v_dim, "attn_v_b");
    }
    // 6. RoPE (NORM, как llama.cpp LLAMA_ROPE_TYPE_NORM для deepseek2) на k_pe и q_pe.
    std::vector<float> cosv(rope_dim / 2), sinv(rope_dim / 2);
    float kq_mscale = 1.0f;
    if (config.rope_yarn && config.yarn_factor > 0.0f) {
        const float factor = config.yarn_factor;
        const float freq_scale = 1.0f / factor;
        const double pi = 3.14159265358979323846;
        auto corr_dim = [&](float n_rot) {
            return rope_dim * std::log(static_cast<double>(config.yarn_orig_ctx) / (n_rot * 2 * pi)) /
                   (2 * std::log(static_cast<double>(config.rope_freq_base)));
        };
        const float c0 = static_cast<float>(std::max(0.0, std::floor(corr_dim(config.yarn_beta_fast))));
        const float c1 = static_cast<float>(std::min(static_cast<double>(rope_dim - 1),
                                                     std::ceil(corr_dim(config.yarn_beta_slow))));
        // llama.cpp deepseek2: attn_factor = 1/(1 + 0.1 ln(1/freq_scale)) компенсирует
        // mscale внутри rope_yarn (cos/sin без масштаба), а масштаб YaRN уходит в kq:
        // mscale = 1 + yarn_log_multiplier * ln(1/freq_scale).
        const float rope_attn = 1.0f / (1.0f + 0.1f * std::log(1.0f / freq_scale));
        mla_detail::rope_cos_sin_yarn(cosv.data(), sinv.data(), pos, rope_dim, config.rope_freq_base,
                                      freq_scale, 1.0f, rope_attn, c0, c1);
        kq_mscale = 1.0f + config.yarn_log_multiplier * std::log(1.0f / freq_scale);
    } else {
        mla_detail::rope_cos_sin_yarn(cosv.data(), sinv.data(), pos, rope_dim, config.rope_freq_base,
                                      1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    }
    mla_detail::rope_apply_norm(k_pe, cosv.data(), sinv.data(), rope_dim);
    for (int64_t h = 0; h < n_heads; ++h) {
        mla_detail::rope_apply_norm(q_full.data() + h * head_full + no_rope, cosv.data(), sinv.data(), rope_dim);
    }
    // 7. Кэш текущей позиции: K[h] = [k_nope[h] ; k_pe (общий)], V[h].
    {
        float* K_pos = K_cache_layer + pos * k_phys;
        float* V_pos = V_cache_layer + pos * v_phys;
        for (int64_t h = 0; h < n_heads; ++h) {
            std::memcpy(K_pos + h * head_full, k_nope_all.data() + h * no_rope, no_rope * sizeof(float));
            std::memcpy(K_pos + h * head_full + no_rope, k_pe, rope_dim * sizeof(float));
            std::memcpy(V_pos + h * v_dim, v_all.data() + h * v_dim, v_dim * sizeof(float));
        }
    }
    // 8. softmax(Q.K * kq_scale) . V по головам; kq_scale = mscale^2 / sqrt(key_length_mla).
    const float scale = (kq_mscale * kq_mscale) / std::sqrt(static_cast<float>(head_full));
    for (int64_t h = 0; h < n_heads; ++h) {
        const float* q_ptr = q_full.data() + h * head_full;
        float mx = -INFINITY;
        for (int64_t t = 0; t < T; ++t) {
            const float* k_ptr = K_cache_layer + t * k_phys + h * head_full;
            float dot = 0;
            for (int64_t d = 0; d < head_full; ++d) dot += q_ptr[d] * k_ptr[d];
            scores[t] = dot * scale;
            mx = std::max(mx, scores[t]);
        }
        float sum = 0;
        for (int64_t t = 0; t < T; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
        const float inv = 1.0f / sum;
        float* out_h = attn_out.data() + h * v_dim;
        std::memset(out_h, 0, v_dim * sizeof(float));
        for (int64_t t = 0; t < T; ++t) {
            const float w = scores[t] * inv;
            const float* v_ptr = V_cache_layer + t * v_phys + h * v_dim;
            for (int64_t d = 0; d < v_dim; ++d) out_h[d] += w * v_ptr[d];
        }
    }
    // 9. y_out[H] = attn_output @ attn_out
    mla_detail::gemv(layer.q_attn_output, attn_out.data(), y_out, n_heads * v_dim, H, "attn_output");
}

// ----------------------------------------------------------------------------
// MoE FFN forward — decode (single token), x_norm = ffn_norm(x).
// Маршрутизация как llama.cpp build_moe_ffn (deepseek2):
//   probs = softmax(logits) | sigmoid(logits) (expert_gating_func 0/1 | 2)
//   sel   = probs + exp_probs_b (если есть); группы: сумма top-2 sel в группе,
//           оставить top expert_group_used_count групп, остальные -inf
//   top-k по sel; веса = probs[top]; norm: w /= max(sum w, 6.1035e-5);
//   scale: w *= expert_weights_scale (если != 0 и != 1); + shared experts.
// ----------------------------------------------------------------------------
inline void moe_ffn_forward_decode(
    const float*               x_norm,
    const TransformerLayer&    layer,
    const TransformerConfig&   config,
    float*                     y_out,
    float*                     /*scratch (не используется)*/
) {
    const int64_t H    = config.hidden_size;
    const int64_t E    = config.expert_count;
    const int64_t TOPK = config.expert_used_count;
    const int64_t E_FF = config.expert_feed_forward_length;
    static const bool ds2_no_shexp = []{ const char* e = std::getenv("PT_DS2_NO_SHEXP"); return e && e[0] == '1'; }();

    static thread_local std::vector<float> logits, probs, sel, gate_buf, up_buf, down_buf, acc;
    logits.resize(E); probs.resize(E); sel.resize(E);
    acc.assign(H, 0.0f); down_buf.resize(H);

    // 1. Роутер
    mla_detail::gemv(layer.q_ffn_gate_inp, x_norm, logits.data(), H, E, "ffn_gate_inp");
    if (config.expert_gating_func == 2) {
        for (int64_t e = 0; e < E; ++e) probs[e] = 1.0f / (1.0f + std::exp(-logits[e]));
    } else {
        float mx = -INFINITY;
        for (int64_t e = 0; e < E; ++e) mx = std::max(mx, logits[e]);
        float s = 0;
        for (int64_t e = 0; e < E; ++e) { probs[e] = std::exp(logits[e] - mx); s += probs[e]; }
        for (int64_t e = 0; e < E; ++e) probs[e] /= s;
    }
    const float* bias = nullptr;
    if (layer.ffn_exp_probs_b.defined()) {
        if (layer.ffn_exp_probs_b.numel() != E) throw std::runtime_error("deepseek2: exp_probs_b has a wrong size");
        bias = layer.ffn_exp_probs_b.data_ptr<float>();
    }
    for (int64_t e = 0; e < E; ++e) sel[e] = probs[e] + (bias ? bias[e] : 0.0f);

    // 2. Group-limited routing
    const int64_t G = config.expert_group_count, GU = config.expert_group_used_count;
    if (G > 1 && GU > 0 && GU < G) {
        const int64_t per = E / G;
        std::vector<std::pair<float, int64_t>> gs(G);
        for (int64_t g = 0; g < G; ++g) {
            float b1 = -INFINITY, b2 = -INFINITY;
            for (int64_t j = 0; j < per; ++j) {
                const float v = sel[g * per + j];
                if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) { b2 = v; }
            }
            gs[g] = {per >= 2 ? b1 + b2 : b1, g};
        }
        std::stable_sort(gs.begin(), gs.end(), [](const std::pair<float, int64_t>& a,
                                                  const std::pair<float, int64_t>& b) { return a.first > b.first; });
        std::vector<char> keep(G, 0);
        for (int64_t k = 0; k < GU; ++k) keep[gs[k].second] = 1;
        for (int64_t g = 0; g < G; ++g) {
            if (!keep[g]) for (int64_t j = 0; j < per; ++j) sel[g * per + j] = -INFINITY;
        }
    }

    // 3. top-k по sel (при равенстве — меньший индекс)
    std::vector<int64_t> idx(E);
    for (int64_t e = 0; e < E; ++e) idx[e] = e;
    std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) { return sel[a] > sel[b]; });
    std::vector<float> w(TOPK);
    float wsum = 0;
    for (int64_t k = 0; k < TOPK; ++k) { w[k] = probs[idx[k]]; wsum += w[k]; }
    if (config.expert_weights_norm) {
        const float d = std::max(wsum, 6.103515625e-5f);
        for (auto& v : w) v /= d;
    }
    if (config.expert_weights_scale != 0.0f && config.expert_weights_scale != 1.0f) {
        for (auto& v : w) v *= config.expert_weights_scale;
    }

    // 4. Эксперты
    gate_buf.resize(E_FF); up_buf.resize(E_FF);
    for (int64_t k = 0; k < TOPK; ++k) {
        const int64_t e = idx[k];
        mla_detail::gemv_slice(layer.q_ffn_gate_exps, e, x_norm, gate_buf.data(), H, E_FF, "ffn_gate_exps");
        mla_detail::gemv_slice(layer.q_ffn_up_exps,   e, x_norm, up_buf.data(),   H, E_FF, "ffn_up_exps");
        for (int64_t j = 0; j < E_FF; ++j) {
            const float g = gate_buf[j];
            gate_buf[j] = g / (1.0f + std::exp(-g)) * up_buf[j];
        }
        mla_detail::gemv_slice(layer.q_ffn_down_exps, e, gate_buf.data(), down_buf.data(), E_FF, H, "ffn_down_exps");
        for (int64_t j = 0; j < H; ++j) acc[j] += w[k] * down_buf[j];
    }

    // 5. Shared experts (ширина = expert_feed_forward_length * expert_shared_count)
    if (config.expert_shared_count > 0 && !ds2_no_shexp) {
        const int64_t SF = E_FF * config.expert_shared_count;
        gate_buf.resize(SF); up_buf.resize(SF);
        mla_detail::gemv(layer.q_ffn_gate_shexp, x_norm, gate_buf.data(), H, SF, "ffn_gate_shexp");
        mla_detail::gemv(layer.q_ffn_up_shexp,   x_norm, up_buf.data(),   H, SF, "ffn_up_shexp");
        for (int64_t j = 0; j < SF; ++j) {
            const float g = gate_buf[j];
            gate_buf[j] = g / (1.0f + std::exp(-g)) * up_buf[j];
        }
        mla_detail::gemv(layer.q_ffn_down_shexp, gate_buf.data(), down_buf.data(), SF, H, "ffn_down_shexp");
        for (int64_t j = 0; j < H; ++j) acc[j] += down_buf[j];
    }
    std::memcpy(y_out, acc.data(), H * sizeof(float));
}

// ----------------------------------------------------------------------------
// Dense FFN forward (leading_dense_block_count первых блоков): SwiGLU.
// ----------------------------------------------------------------------------
inline void dense_ffn_forward_decode(
    const float*               x_norm,
    const TransformerLayer&    layer,
    const TransformerConfig&   config,
    float*                     y_out,
    float*                     /*scratch (не используется)*/
) {
    const int64_t H     = config.hidden_size;
    const int64_t INTER = config.intermediate_size;
    static thread_local std::vector<float> gate, up;
    gate.resize(INTER); up.resize(INTER);
    mla_detail::gemv(layer.q_ffn_gate, x_norm, gate.data(), H, INTER, "ffn_gate");
    mla_detail::gemv(layer.q_ffn_up,   x_norm, up.data(),   H, INTER, "ffn_up");
    for (int64_t j = 0; j < INTER; ++j) {
        const float g = gate[j];
        gate[j] = g / (1.0f + std::exp(-g)) * up[j];
    }
    mla_detail::gemv(layer.q_ffn_down, gate.data(), y_out, INTER, H, "ffn_down");
}

}  // namespace io
}  // namespace torch
