#pragma once

#include "torch/io/gguf_loader.h"
#include "torch/io/unicode_flags.h"
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <sstream>
#include <iostream>
#include <regex>

namespace torch {
namespace io {

// ============================================================================
// BPE Tokenizer loaded from GGUF metadata
//
// Supports:
//   - SentencePiece BPE (Llama, Gemma, Qwen)
//   - GPT-2 style BPE
// Uses tokenizer.ggml.tokens, tokenizer.ggml.scores, tokenizer.ggml.merges
// ============================================================================

class GGUFTokenizer {
public:
    std::vector<std::string> vocab;                           // token_id → string
    std::vector<float> scores;                                // token_id → score
    std::unordered_map<std::string, int32_t> token_to_id;     // string → token_id
    std::vector<std::pair<std::string, std::string>> merges;  // BPE merge pairs

    int32_t bos_id = 1;
    int32_t eos_id = 2;
    int32_t pad_id = -1;
    int32_t unk_id = 0;
    bool add_bos = true;
    std::string model_type;  // "llama" (SentencePiece), "gpt2" (byte-level BPE)
    std::string pre_type;    // tokenizer.ggml.pre (BPE-претокенизатор)
    bool add_space_prefix = true;           // SPM: пробел перед первым фрагментом и после спецтокена
    std::vector<int32_t> token_types;       // tokenizer.ggml.token_type (1 NORMAL .. 6 BYTE)

    // ========================================================================
    // Load from GGUF metadata
    // ========================================================================

    void load(const gguf::GGUFReader& reader) {
        model_type = reader.get_string("tokenizer.ggml.model", "llama");
        // Поддерживаются SentencePiece ("llama") и byte-level BPE ("gpt2"); прочие
        // (bert/WPM, t5/UGM, rwkv, ...) раньше молча кодировались «как llama».
        if (model_type != "llama" && model_type != "gpt2") {
            throw std::runtime_error("GGUFTokenizer: unsupported tokenizer model '" + model_type + "'");
        }
        pre_type = reader.get_string("tokenizer.ggml.pre", "default");
        pre_kind_ = pre_kind_for(pre_type);
        if (model_type == "gpt2" && pre_kind_ == PreKind::GPT2_APPROX) {
            std::cerr << "[Tokenizer] WARNING: pre-tokenizer '" << pre_type
                      << "' is approximated by GPT-2 rules (token ids may differ from llama.cpp)"
                      << std::endl;
        }
        if (reader.has_metadata("tokenizer.ggml.add_space_prefix")) {
            add_space_prefix = reader.get_metadata("tokenizer.ggml.add_space_prefix").as_bool();
        }
        ignore_merges_ = (pre_kind_ == PreKind::LLAMA3);
        token_types.clear();
        if (reader.has_metadata("tokenizer.ggml.token_type")) {
            const auto& tt = reader.get_metadata("tokenizer.ggml.token_type").as_array();
            token_types.reserve(tt.size());
            for (const auto& t : tt) token_types.push_back(static_cast<int32_t>(t.i64 != 0 ? t.i64 : static_cast<int64_t>(t.u64)));
        }

        // Load vocab tokens
        if (reader.has_metadata("tokenizer.ggml.tokens")) {
            const auto& tokens_arr = reader.get_metadata("tokenizer.ggml.tokens").as_array();
            vocab.reserve(tokens_arr.size());
            for (const auto& t : tokens_arr) {
                vocab.push_back(t.str);
            }
        }

        // Build reverse mapping
        for (size_t i = 0; i < vocab.size(); ++i) {
            token_to_id[vocab[i]] = static_cast<int32_t>(i);
        }

        // Load scores
        if (reader.has_metadata("tokenizer.ggml.scores")) {
            const auto& scores_arr = reader.get_metadata("tokenizer.ggml.scores").as_array();
            scores.reserve(scores_arr.size());
            for (const auto& s : scores_arr) {
                scores.push_back(s.as_float());
            }
        }

        // Load BPE merges
        if (reader.has_metadata("tokenizer.ggml.merges")) {
            const auto& merges_arr = reader.get_metadata("tokenizer.ggml.merges").as_array();
            merges.reserve(merges_arr.size());
            for (const auto& m : merges_arr) {
                std::string merge_str = m.str;
                size_t space = merge_str.find(' ');
                if (space != std::string::npos) {
                    merges.push_back({
                        merge_str.substr(0, space),
                        merge_str.substr(space + 1)
                    });
                }
            }
        }

        // Special token IDs
        bos_id = static_cast<int32_t>(reader.get_int("tokenizer.ggml.bos_token_id", 1));
        eos_id = static_cast<int32_t>(reader.get_int("tokenizer.ggml.eos_token_id", 2));
        pad_id = static_cast<int32_t>(reader.get_int("tokenizer.ggml.padding_token_id", -1));
        unk_id = static_cast<int32_t>(reader.get_int("tokenizer.ggml.unknown_token_id", 0));

        // Whether to add BOS token
        if (reader.has_metadata("tokenizer.ggml.add_bos_token")) {
            add_bos = reader.get_metadata("tokenizer.ggml.add_bos_token").as_bool();
        }

        // Build merge rank map for fast lookup
        for (size_t i = 0; i < merges.size(); ++i) {
            merge_rank_[merges[i].first + " " + merges[i].second] = static_cast<int32_t>(i);
        }

        // Спецтокены, разбираемые в тексте до BPE/SPM, — по типу токена, как в llama.cpp
        // (CONTROL | USER_DEFINED | UNKNOWN, parse_special=true). Раньше — по имени
        // вида <...>: обычные BPE-токены вроде "<unk>"/"<s>" в словаре Qwen3 превращались
        // в спецтокены прямо из пользовательского текста.
        special_tokens_.clear();
        const bool have_types = token_types.size() == vocab.size();
        for (size_t i = 0; i < vocab.size(); ++i) {
            const auto& tok = vocab[i];
            if (tok.empty()) continue;
            if (have_types) {
                const int32_t t = token_types[i];
                if (t == 2 || t == 3 || t == 4) special_tokens_.push_back({tok, static_cast<int32_t>(i)});
            } else if (tok.size() >= 3 && tok[0] == '<' && tok.back() == '>' &&
                       (tok.size() > 4 || tok[1] != '0')) {
                // Словарь без token_type: прежняя эвристика по имени.
                special_tokens_.push_back({tok, static_cast<int32_t>(i)});
            }
        }
        // Sort by length descending so longer tokens match first
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) {
                      return a.first.size() > b.first.size();
                  });

        std::cout << "[Tokenizer] Loaded: model=" << model_type
                  << ", vocab=" << vocab.size()
                  << ", merges=" << merges.size()
                  << ", bos=" << bos_id << ", eos=" << eos_id
                  << ", special=" << special_tokens_.size() << std::endl;
    }

    // ========================================================================
    // Encode text → token IDs
    // ========================================================================

    std::vector<int32_t> encode(const std::string& text, bool use_bos = true) const {
        std::vector<int32_t> tokens;

        if (use_bos && add_bos && bos_id >= 0) {
            tokens.push_back(bos_id);
        }

        if (text.empty()) return tokens;

        // Split text by special tokens first, then BPE-encode non-special parts
        std::vector<std::pair<std::string, int32_t>> segments;  // text,-1 or "",token_id
        split_special_tokens(text, segments);

        bool prev_special = true;  // SPM: пробел-префикс у первого фрагмента и после спецтокена
        for (const auto& seg : segments) {
            if (seg.second >= 0) {
                // Special token — add directly
                tokens.push_back(seg.second);
                prev_special = true;
            } else if (!seg.first.empty()) {
                if (model_type == "llama") {
                    encode_spm(seg.first, prev_special, tokens);
                } else {
                    // byte-level BPE (без слияний — байтовые токены); раньше словарь
                    // без merges уходил в жадный SPM-подобный longest-match с "▁".
                    encode_bpe(seg.first, tokens);
                }
                prev_special = false;
            }
        }

        return tokens;
    }

    // ========================================================================
    // Decode token IDs → text
    // ========================================================================

    std::string decode(const std::vector<int32_t>& tokens, bool skip_special = true) const {
        std::string result;

        for (int32_t id : tokens) {
            if (skip_special && (id == bos_id || id == eos_id || id == pad_id)) {
                continue;
            }
            if (id >= 0 && id < static_cast<int32_t>(vocab.size())) {
                std::string token = vocab[id];
                result += decode_token(token);
            }
        }

        return result;
    }

    std::string decode_token(int32_t id) const {
        if (id >= 0 && id < static_cast<int32_t>(vocab.size())) {
            return decode_token(vocab[id]);
        }
        return "";
    }

    int32_t vocab_size() const {
        return static_cast<int32_t>(vocab.size());
    }

private:
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;  // sorted by length desc

    // Split text into alternating segments: regular text (id=-1) and special tokens (id>=0)
    void split_special_tokens(const std::string& text,
                              std::vector<std::pair<std::string, int32_t>>& segments) const {
        if (special_tokens_.empty()) {
            segments.push_back({text, -1});
            return;
        }

        size_t pos = 0;
        while (pos < text.size()) {
            // Try to match a special token at current position
            bool found = false;
            for (const auto& st : special_tokens_) {
                const auto& tok_str = st.first;
                if (pos + tok_str.size() <= text.size() &&
                    text.compare(pos, tok_str.size(), tok_str) == 0) {
                    // Found special token
                    segments.push_back({"", st.second});
                    pos += tok_str.size();
                    found = true;
                    break;
                }
            }
            if (!found) {
                // Find next special token or end of string
                size_t next_special = text.size();
                for (const auto& st : special_tokens_) {
                    size_t p = text.find(st.first, pos);
                    if (p != std::string::npos && p < next_special) {
                        next_special = p;
                    }
                }
                // Add regular text segment
                segments.push_back({text.substr(pos, next_special - pos), -1});
                pos = next_special;
            }
        }
    }

    // ========================================================================
    // BPE encoding with merges
    // ========================================================================

    // ========================================================================
    // Претокенизация BPE (порт llama.cpp src/unicode.cpp unicode_regex_split_custom_*).
    // Классы \p{L}/\p{N}/\p{M}/\s — по таблицам Unicode llama.cpp (unicode_flags.h).
    // Раньше был один GPT-2-сканер с приближением «любой байт >= 0xC2 — буква»:
    // для Qwen2/3 и LLaMA-3 не работали правила [^\r\n\p{L}\p{N}]?\p{L}+ ("'all",
    // "(x", "<div"), \s*[\r\n]+ ("\n\n" -> 271), \p{N}{1,3} и \p{N} для "½".
    // ========================================================================
public:
    enum class PreKind { GPT2, LLAMA3, QWEN2, QWEN35, GPT2_APPROX };

    // Соответствие tokenizer.ggml.pre -> регекс llama.cpp (llama-vocab.cpp):
    // точные сканеры для gpt2/llama3/qwen2/qwen35-семейств; остальное — GPT-2-приближение.
    static PreKind pre_kind_for(const std::string& pre) {
        static const char* const llama3[] = {"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1",
                                             "pixtral", "midm-2.0", "lfm2", "jina-v5-nano", "dbrx", "smaug-bpe"};
        static const char* const qwen2[] = {"qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "stablelm2",
                                            "hunyuan", "solar-open"};
        static const char* const gpt2[] = {"gpt-2", "phi-2", "jina-es", "jina-de", "gigachat", "jina-v2-es",
                                           "jina-v2-de", "a.x-4.0", "mellum", "modern-bert", "mpt", "olmo",
                                           "jais", "trillion", "granite-docling"};
        for (const char* n : llama3) if (pre == n) return PreKind::LLAMA3;
        for (const char* n : qwen2) if (pre == n) return PreKind::QWEN2;
        if (pre == "qwen35") return PreKind::QWEN35;
        for (const char* n : gpt2) if (pre == n) return PreKind::GPT2;
        return PreKind::GPT2_APPROX;
    }

    // UTF-8 -> кодовые точки как llama.cpp unicode_cpts_from_utf8: некорректная
    // последовательность -> U+FFFD за каждый проблемный байт.
    static std::vector<uint32_t> utf8_to_cpts(const std::string& s) {
        std::vector<uint32_t> out;
        out.reserve(s.size());
        const size_t n = s.size();
        size_t i = 0;
        auto cont = [&](size_t k) { return k < n && (static_cast<unsigned char>(s[k]) & 0xC0) == 0x80; };
        while (i < n) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (!(c & 0x80)) { out.push_back(c); i += 1; continue; }
            if (!(c & 0x40)) { out.push_back(0xFFFD); i += 1; continue; }
            if (!(c & 0x20)) {
                if (cont(i + 1)) {
                    out.push_back(((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu));
                    i += 2;
                } else { out.push_back(0xFFFD); i += 1; }
                continue;
            }
            if (!(c & 0x10)) {
                if (cont(i + 1) && cont(i + 2)) {
                    out.push_back(((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                                  (static_cast<unsigned char>(s[i + 2]) & 0x3Fu));
                    i += 3;
                } else { out.push_back(0xFFFD); i += 1; }
                continue;
            }
            if (!(c & 0x08)) {
                if (cont(i + 1) && cont(i + 2) && cont(i + 3)) {
                    out.push_back(((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                                  ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
                                  (static_cast<unsigned char>(s[i + 3]) & 0x3Fu));
                    i += 4;
                } else { out.push_back(0xFFFD); i += 1; }
                continue;
            }
            out.push_back(0xFFFD);
            i += 1;
        }
        return out;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7F) {
            dst += static_cast<char>(cp);
        } else if (cp <= 0x7FF) {
            dst += static_cast<char>(0xC0 | (cp >> 6));
            dst += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp <= 0xFFFF) {
            dst += static_cast<char>(0xE0 | (cp >> 12));
            dst += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            dst += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            dst += static_cast<char>(0xF0 | (cp >> 18));
            dst += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            dst += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            dst += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    // Длины слов (в кодовых точках) по регексу pre-токенизатора.
    static std::vector<size_t> pretokenize(const std::vector<uint32_t>& cpts, PreKind kind) {
        struct F { bool in = false, letter = false, number = false, ws = false, mark = false; };
        const size_t N = cpts.size();
        constexpr uint32_t kOutOfRange = 0xFFFFFFFFu;
        auto cpt_at = [&](size_t p) -> uint32_t { return p < N ? cpts[p] : kOutOfRange; };
        auto fl = [&](size_t p) -> F {
            F f;
            if (p >= N) return f;
            const uint8_t u = unicode::cpt_flags(cpts[p]);
            f.in = true;
            f.letter = (u & unicode::LETTER) != 0;
            f.number = (u & unicode::NUMBER) != 0;
            f.mark = (u & unicode::ACCENT_MARK) != 0;
            f.ws = unicode::is_whitespace(cpts[p]);
            return f;
        };
        auto lower = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };
        std::vector<size_t> out;
        size_t prev_end = 0;
        auto add = [&](size_t end) -> size_t {
            const size_t len = end - prev_end;
            if (len > 0) out.push_back(len);
            prev_end = end;
            return len;
        };
        const bool gpt2 = (kind == PreKind::GPT2 || kind == PreKind::GPT2_APPROX);
        const bool marks = (kind == PreKind::QWEN35);
        for (size_t pos = 0; pos < N;) {
            const uint32_t cpt = cpt_at(pos);
            const F f = fl(pos);
            // (?i:'s|'t|'re|'ve|'m|'ll|'d)  (GPT-2: только строчные)
            if (cpt == '\'' && pos + 1 < N) {
                const uint32_t n1 = gpt2 ? cpt_at(pos + 1) : lower(cpt_at(pos + 1));
                if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') { pos += add(pos + 2); continue; }
                if (pos + 2 < N) {
                    const uint32_t n2 = gpt2 ? cpt_at(pos + 2) : lower(cpt_at(pos + 2));
                    if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                        pos += add(pos + 3);
                        continue;
                    }
                }
            }
            if (gpt2) {
                // <space>?\p{L}+ | <space>?\p{N}+ | <space>?[^\s\p{L}\p{N}]+
                F f2 = (cpt == ' ') ? fl(pos + 1) : f;
                if (f2.letter) {
                    pos += (cpt == ' ');
                    while (f2.letter) f2 = fl(++pos);
                    add(pos);
                    continue;
                }
                if (f2.number) {
                    pos += (cpt == ' ');
                    while (f2.number) f2 = fl(++pos);
                    add(pos);
                    continue;
                }
                if (!(f2.ws || f2.letter || f2.number) && f2.in) {
                    pos += (cpt == ' ');
                    while (!(f2.ws || f2.letter || f2.number) && f2.in) f2 = fl(++pos);
                    add(pos);
                    continue;
                }
                size_t nws = 0;
                while (fl(pos + nws).ws) ++nws;
                if (nws > 1 && cpt_at(pos + nws) != kOutOfRange) { pos += nws - 1; add(pos); continue; }  // \s+(?!\S)
                if (nws > 0) { pos += nws; add(pos); continue; }                                  // \s+
                add(++pos);
                continue;
            }
            // [^\r\n\p{L}\p{N}]?\p{L}+   (qwen35: [\p{L}\p{M}]+)
            if (!(cpt == '\r' || cpt == '\n' || f.number)) {
                const F n1 = fl(pos + 1);
                const bool starts = marks ? (f.letter || f.mark || n1.letter || n1.mark) : (f.letter || n1.letter);
                if (starts) {
                    ++pos;
                    while (marks ? (fl(pos).letter || fl(pos).mark) : fl(pos).letter) ++pos;
                    add(pos);
                    continue;
                }
            }
            if (f.number) {
                if (kind == PreKind::LLAMA3) {  // \p{N}{1,3}
                    size_t ini = pos;
                    while (fl(pos).number) {
                        if (++pos - ini >= 3) { add(pos); ini = pos; }
                    }
                    add(pos);
                } else {                         // \p{N}
                    add(++pos);
                }
                continue;
            }
            // <space>?[^\s\p{L}\p{N}]+[\r\n]*   (qwen35: также без \p{M})
            F f2 = (cpt == ' ') ? fl(pos + 1) : f;
            auto other = [&](const F& g) { return !(g.ws || g.letter || g.number || (marks && g.mark)) && g.in; };
            if (!(f2.ws || f2.letter || f2.number || (marks && f2.mark)) && f.in) {
                pos += (cpt == ' ');
                while (other(f2)) f2 = fl(++pos);
                uint32_t c2 = cpt_at(pos);
                while (c2 == '\r' || c2 == '\n') c2 = cpt_at(++pos);
                add(pos);
                continue;
            }
            size_t nws = 0, last_rn = 0;
            while (fl(pos + nws).ws) {
                const uint32_t c2 = cpt_at(pos + nws);
                if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
                ++nws;
            }
            if (last_rn > 0) { pos = last_rn; add(pos); continue; }                           // \s*[\r\n]+
            if (nws > 1 && cpt_at(pos + nws) != kOutOfRange) { pos += nws - 1; add(pos); continue; }   // \s+(?!\S)
            if (nws > 0) { pos += nws; add(pos); continue; }                                    // \s+
            add(++pos);
        }
        return out;
    }

private:
    PreKind pre_kind_ = PreKind::GPT2_APPROX;
    bool ignore_merges_ = false;

    // GPT-2 bytes_to_unicode: байт -> кодовая точка "печатного" символа.
    static uint32_t byte_to_unicode(uint8_t b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174)) return b;
        if (b <= 32) return 0x100u + b;
        if (b >= 127 && b <= 160) return 0x121u + (b - 127u);
        return 0x143u;  // 173
    }

    void encode_bpe(const std::string& text, std::vector<int32_t>& tokens) const {
        const std::vector<uint32_t> cpts = utf8_to_cpts(text);
        const std::vector<size_t> lens = pretokenize(cpts, pre_kind_);
        size_t start = 0;
        std::string word, gpt2_word;
        for (size_t len : lens) {
            word.clear();
            for (size_t k = start; k < start + len; ++k) append_utf8(word, cpts[k]);
            start += len;
            gpt2_word.clear();
            for (unsigned char c : word) append_utf8(gpt2_word, byte_to_unicode(c));
            if (ignore_merges_) {  // llama.cpp: ignore_merges (LLaMA-3) — слово целиком, если есть в словаре
                auto it = token_to_id.find(gpt2_word);
                if (it != token_to_id.end()) { tokens.push_back(it->second); continue; }
            }
            encode_bpe_piece(gpt2_word, tokens);
        }
    }

    // ========================================================================
    // SentencePiece (tokenizer.ggml.model == "llama") — порт llm_tokenizer_spm
    // llama.cpp: пробел-префикс (add_space_prefix) у первого фрагмента и после
    // спецтокена, ' ' -> U+2581, слияние соседних символов по наибольшему score
    // (при равенстве — левее), неизвестные символы — byte-fallback <0xXX>.
    // Раньше: жадный longest-match, пробелы схлопывались, ведущие пробелы и '\t'
    // терялись (" Hello" -> "▁Hello" вместо "▁", "▁Hello").
    // ========================================================================
    void encode_spm(const std::string& raw, bool space_prefix, std::vector<int32_t>& out) const {
        std::string text;
        if (add_space_prefix && space_prefix) text = " ";
        text += raw;
        std::string esc;
        esc.reserve(text.size() + 16);
        for (char c : text) {
            if (c == ' ') esc += "\xe2\x96\x81"; else esc += c;
        }
        struct Sym { int prev, next; size_t off, n; };
        std::vector<Sym> sy;
        for (size_t off = 0; off < esc.size();) {
            const size_t len = std::min(esc.size() - off, utf8_char_len(static_cast<unsigned char>(esc[off])));
            const int idx = static_cast<int>(sy.size());
            sy.push_back({idx - 1, off + len == esc.size() ? -1 : idx + 1, off, len});
            off += len;
        }
        struct Bigram { int left, right; float score; size_t size; };
        struct Cmp {
            bool operator()(const Bigram& l, const Bigram& r) const {
                return (l.score < r.score) || (l.score == r.score && l.left > r.left);
            }
        };
        std::priority_queue<Bigram, std::vector<Bigram>, Cmp> q;
        auto try_add = [&](int left, int right) {
            if (left == -1 || right == -1) return;
            const std::string t = esc.substr(sy[left].off, sy[left].n + sy[right].n);
            auto it = token_to_id.find(t);
            if (it == token_to_id.end() || it->second < 0 || it->second >= static_cast<int32_t>(vocab.size())) return;
            const float sc = it->second < static_cast<int32_t>(scores.size()) ? scores[it->second] : 0.0f;
            q.push({left, right, sc, t.size()});
        };
        for (int i = 1; i < static_cast<int>(sy.size()); ++i) try_add(i - 1, i);
        while (!q.empty()) {
            const Bigram b = q.top();
            q.pop();
            Sym& L = sy[b.left];
            Sym& R = sy[b.right];
            if (L.n == 0 || R.n == 0 || L.n + R.n != b.size) continue;  // устаревшая пара
            L.n += R.n;
            R.n = 0;
            L.next = R.next;
            if (R.next >= 0) sy[R.next].prev = b.left;
            try_add(L.prev, b.left);
            try_add(b.left, L.next);
        }
        for (int i = sy.empty() ? -1 : 0; i != -1; i = sy[i].next) {
            const std::string t = esc.substr(sy[i].off, sy[i].n);
            auto it = token_to_id.find(t);
            if (it != token_to_id.end()) {
                out.push_back(it->second);
            } else {
                for (unsigned char c : t) encode_byte_fallback(c, out);
            }
        }
    }

    // BPE encode a single piece (after pre-tokenization)
    void encode_bpe_piece(const std::string& piece, std::vector<int32_t>& tokens) const {
        // Initialize: each UTF-8 character (or byte) as a separate symbol
        std::vector<std::string> symbols;
        size_t i = 0;
        while (i < piece.size()) {
            size_t char_len = utf8_char_len(piece[i]);
            if (i + char_len > piece.size()) char_len = 1;
            symbols.push_back(piece.substr(i, char_len));
            i += char_len;
        }

        // Apply BPE merges iteratively
        while (symbols.size() >= 2) {
            // Find the merge with lowest rank (highest priority)
            int best_rank = INT32_MAX;
            size_t best_pos = SIZE_MAX;

            for (size_t j = 0; j + 1 < symbols.size(); ++j) {
                std::string pair = symbols[j] + " " + symbols[j + 1];
                auto it = merge_rank_.find(pair);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_pos = j;
                }
            }

            if (best_pos == SIZE_MAX) break;  // No more merges applicable

            // Apply the merge
            symbols[best_pos] = symbols[best_pos] + symbols[best_pos + 1];
            symbols.erase(symbols.begin() + best_pos + 1);
        }

        // Convert symbols to token IDs
        for (const auto& sym : symbols) {
            auto it = token_to_id.find(sym);
            if (it != token_to_id.end()) {
                tokens.push_back(it->second);
            } else {
                // Try byte fallback
                encode_bytes_fallback(sym, tokens);
            }
        }
    }

    // ========================================================================
    // Greedy longest-match encoding (fallback when no merges)
    // ========================================================================

    void encode_greedy(const std::string& text, std::vector<int32_t>& tokens) const {
        // Prepend space separator
        std::string processed;
        bool at_start = true;
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == ' ') {
                at_start = true;
                continue;
            }
            if (at_start) {
                processed += "\xe2\x96\x81";  // ▁
                at_start = false;
            }
            processed += text[i];
        }

        size_t i = 0;
        while (i < processed.size()) {
            // Find longest matching token
            int32_t best_id = unk_id;
            size_t best_len = 0;

            // Try decreasing lengths
            size_t max_len = (std::min)(processed.size() - i, size_t(64));
            for (size_t len = max_len; len >= 1; --len) {
                std::string candidate = processed.substr(i, len);
                auto it = token_to_id.find(candidate);
                if (it != token_to_id.end()) {
                    best_id = it->second;
                    best_len = len;
                    break;
                }
            }

            if (best_len > 0) {
                tokens.push_back(best_id);
                i += best_len;
            } else {
                // Byte fallback: encode as <0xNN>
                uint8_t byte = static_cast<uint8_t>(processed[i]);
                encode_byte_fallback(byte, tokens);
                i += 1;
            }
        }
    }

    // ========================================================================
    // Byte fallback encoding
    // ========================================================================

    void encode_bytes_fallback(const std::string& s, std::vector<int32_t>& tokens) const {
        for (unsigned char c : s) {
            encode_byte_fallback(c, tokens);
        }
    }

    void encode_byte_fallback(uint8_t byte, std::vector<int32_t>& tokens) const {
        // Try <0xNN> format (SentencePiece style)
        char buf[8];
        snprintf(buf, sizeof(buf), "<0x%02X>", byte);
        auto it = token_to_id.find(std::string(buf));
        if (it != token_to_id.end()) {
            tokens.push_back(it->second);
        } else {
            tokens.push_back(unk_id);
        }
    }

    // ========================================================================
    // Decode token string (handle special encodings)
    // ========================================================================

    std::string decode_token(const std::string& token) const {
        // Handle byte tokens: <0xNN>
        if (token.size() == 6 && token[0] == '<' && token[1] == '0' && token[2] == 'x' && token[5] == '>') {
            char byte = static_cast<char>(std::stoi(token.substr(3, 2), nullptr, 16));
            return std::string(1, byte);
        }

        // Handle space markers
        std::string result = token;

        // SentencePiece: ▁ (U+2581) → space
        const std::string sp_marker = "\xe2\x96\x81";
        size_t pos = 0;
        while ((pos = result.find(sp_marker, pos)) != std::string::npos) {
            result.replace(pos, sp_marker.size(), " ");
            pos += 1;
        }
        // SentencePiece pieces are plain UTF-8: the GPT-2 byte mapping below must not touch
        // them. It used to, and turned «, », ±, é ... (code points U+00A1..U+00FF) into
        // single invalid bytes for Gemma, Phi-3, Mistral, Llama 2.
        if (model_type == "llama") return result;

        // GPT-2: Ġ (U+0120, UTF-8: 0xC4 0xA0) → space
        const std::string gpt2_space = "\xc4\xa0";
        pos = 0;
        while ((pos = result.find(gpt2_space, pos)) != std::string::npos) {
            result.replace(pos, gpt2_space.size(), " ");
            pos += 1;
        }

        // GPT-2: Ċ (U+010A, UTF-8: 0xC4 0x8A) → newline
        const std::string gpt2_newline = "\xc4\x8a";
        pos = 0;
        while ((pos = result.find(gpt2_newline, pos)) != std::string::npos) {
            result.replace(pos, gpt2_newline.size(), "\n");
            pos += 1;
        }

        // GPT-2: ĉ (U+0109, UTF-8: 0xC4 0x89) → tab
        const std::string gpt2_tab = "\xc4\x89";
        pos = 0;
        while ((pos = result.find(gpt2_tab, pos)) != std::string::npos) {
            result.replace(pos, gpt2_tab.size(), "\t");
            pos += 1;
        }

        // BUG-7 fix: GPT-2 byte-to-unicode reverse mapping для cyrillic +
        // других не-ASCII bytes. qwen3, llama3, mistral используют
        // bytes_to_unicode() encoder где каждый byte 0-255 mapped в
        // "printable" unicode codepoint. На decode нужна обратная операция,
        // иначе русский (UTF-8 multi-byte) выходит как latin-1 garbage
        // ("å¤ĸ è¯Ĩ" вместо "Привет").
        std::string byte_decoded;
        byte_decoded.reserve(result.size());
        size_t bi = 0;
        while (bi < result.size()) {
            unsigned char c = (unsigned char)result[bi];
            size_t clen = utf8_char_len(c);
            if (clen == 1) {
                byte_decoded += result[bi];
                bi++;
                continue;
            }
            if (bi + clen > result.size()) {
                byte_decoded += result[bi];
                bi++;
                continue;
            }
            // Decode codepoint
            uint32_t cp = 0;
            if (clen == 2) {
                cp = ((c & 0x1F) << 6) | ((unsigned char)result[bi+1] & 0x3F);
            } else if (clen == 3) {
                cp = ((c & 0x0F) << 12) |
                     (((unsigned char)result[bi+1] & 0x3F) << 6) |
                     ((unsigned char)result[bi+2] & 0x3F);
            } else if (clen == 4) {
                cp = ((c & 0x07) << 18) |
                     (((unsigned char)result[bi+1] & 0x3F) << 12) |
                     (((unsigned char)result[bi+2] & 0x3F) << 6) |
                     ((unsigned char)result[bi+3] & 0x3F);
            }
            // Check if cp is in GPT-2 byte-level mapping range
            bool mapped = false;
            uint8_t raw = 0;
            if (cp >= 161 && cp <= 172)        { mapped = true; raw = (uint8_t)cp; }
            else if (cp >= 174 && cp <= 255)   { mapped = true; raw = (uint8_t)cp; }
            else if (cp >= 0x100 && cp <= 0x120) { mapped = true; raw = (uint8_t)(cp - 0x100); }       // bytes 0-32
            else if (cp >= 0x121 && cp <= 0x142) { mapped = true; raw = (uint8_t)(127 + (cp - 0x121)); } // bytes 127-160
            else if (cp == 0x143)                { mapped = true; raw = 173; }
            if (mapped) {
                byte_decoded += (char)raw;
            } else {
                byte_decoded.append(result, bi, clen);
            }
            bi += clen;
        }

        return byte_decoded;
    }

    // ========================================================================
    // UTF-8 helpers
    // ========================================================================

    static size_t utf8_char_len(unsigned char c) {
        if ((c & 0x80) == 0) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }
};

} // namespace io
} // namespace torch
