#pragma once

// ============================================================================
// PromeServe — Ollama-Compatible API Handlers
//
// Implements REST endpoints matching Ollama's API format so existing clients
// (Open WebUI, LangChain, etc.) work out of the box.
//
// Endpoints:
//   POST /api/generate  — text completion (streaming NDJSON)
//   POST /api/chat      — chat completion (streaming NDJSON)
//   GET  /api/tags      — list available models
//   POST /api/show      — model info
//   GET  /api/version   — server version
//   GET  /               — health check
// ============================================================================

#include "promeserve/http_server.h"
#include "promeserve/model_manager.h"
#include "promeserve/tool_call.h"
#include "promeserve/mcp_client.h"
#include "promeserve/web_assets.h"
#include "promeserve/think_split.h"

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <sstream>
#include <ctime>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <tuple>
#include <deque>
#include <functional>
#include <shared_mutex>

namespace promeserve {

// ============================================================================
// Minimal JSON Parser (hand-written, no external deps)
// ============================================================================

namespace json {

// Skip whitespace
inline size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r'))
        ++pos;
    return pos;
}

// Parse a JSON string value (assumes pos points to opening '"')
inline std::string parse_string(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '"') return "";
    ++pos; // skip opening quote
    std::string result;
    while (pos < s.size() && s[pos] != '"') {
        if (s[pos] == '\\' && pos + 1 < s.size()) {
            ++pos;
            switch (s[pos]) {
                case '"':  result += '"';  break;
                case '\\': result += '\\'; break;
                case '/':  result += '/';  break;
                case 'b':  result += '\b'; break;
                case 'f':  result += '\f'; break;
                case 'n':  result += '\n'; break;
                case 'r':  result += '\r'; break;
                case 't':  result += '\t'; break;
                case 'u': {
                    // Parse 4 hex digits for Unicode escape
                    if (pos + 4 < s.size()) {
                        std::string hex = s.substr(pos + 1, 4);
                        unsigned int codepoint = 0;
                        for (char c : hex) {
                            codepoint <<= 4;
                            if (c >= '0' && c <= '9') codepoint |= (c - '0');
                            else if (c >= 'a' && c <= 'f') codepoint |= (c - 'a' + 10);
                            else if (c >= 'A' && c <= 'F') codepoint |= (c - 'A' + 10);
                        }
                        // Simple ASCII range handling
                        if (codepoint < 0x80) {
                            result += static_cast<char>(codepoint);
                        } else if (codepoint < 0x800) {
                            result += static_cast<char>(0xC0 | (codepoint >> 6));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        } else {
                            result += static_cast<char>(0xE0 | (codepoint >> 12));
                            result += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
                            result += static_cast<char>(0x80 | (codepoint & 0x3F));
                        }
                        pos += 4;
                    }
                    break;
                }
                default: result += s[pos]; break;
            }
        } else {
            result += s[pos];
        }
        ++pos;
    }
    if (pos < s.size()) ++pos; // skip closing quote
    return result;
}

// Parse a JSON number (integer or float) as string
inline std::string parse_number(const std::string& s, size_t& pos) {
    size_t start = pos;
    if (pos < s.size() && s[pos] == '-') ++pos;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    }
    return s.substr(start, pos - start);
}

// Skip a JSON value (string, number, object, array, bool, null)
inline void skip_value(const std::string& s, size_t& pos) {
    pos = skip_ws(s, pos);
    if (pos >= s.size()) return;

    if (s[pos] == '"') {
        parse_string(s, pos);
    } else if (s[pos] == '{') {
        int depth = 1;
        ++pos;
        while (pos < s.size() && depth > 0) {
            if (s[pos] == '{') ++depth;
            else if (s[pos] == '}') --depth;
            else if (s[pos] == '"') parse_string(s, pos);
            if (depth > 0) ++pos;
        }
        if (pos < s.size()) ++pos;
    } else if (s[pos] == '[') {
        int depth = 1;
        ++pos;
        while (pos < s.size() && depth > 0) {
            if (s[pos] == '[') ++depth;
            else if (s[pos] == ']') --depth;
            else if (s[pos] == '"') parse_string(s, pos);
            if (depth > 0) ++pos;
        }
        if (pos < s.size()) ++pos;
    } else {
        // number, bool, null — read until delimiter
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']'
               && s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t')
            ++pos;
    }
}

// Represents a parsed JSON value
struct JsonValue {
    enum Type { NONE, STRING, NUMBER, BOOL, OBJECT, ARRAY, NUL };
    Type type = NONE;
    std::string str_val;
    double num_val = 0.0;
    bool bool_val = false;
    std::map<std::string, JsonValue> obj;
    std::vector<JsonValue> arr;

    bool is_string() const { return type == STRING; }
    bool is_number() const { return type == NUMBER; }
    bool is_bool() const { return type == BOOL; }
    bool is_object() const { return type == OBJECT; }
    bool is_array() const { return type == ARRAY; }
    bool is_null() const { return type == NUL; }

    std::string as_string(const std::string& def = "") const {
        return (type == STRING) ? str_val : def;
    }
    double as_number(double def = 0.0) const {
        return (type == NUMBER) ? num_val : def;
    }
    int as_int(int def = 0) const {
        return (type == NUMBER) ? static_cast<int>(num_val) : def;
    }
    bool as_bool(bool def = false) const {
        return (type == BOOL) ? bool_val : def;
    }

    bool has(const std::string& key) const {
        return type == OBJECT && obj.count(key) > 0;
    }

    const JsonValue& operator[](const std::string& key) const {
        static JsonValue empty;
        if (type != OBJECT) return empty;
        auto it = obj.find(key);
        return (it != obj.end()) ? it->second : empty;
    }
};

// SECURITY (A14/E24): максимальная глубина вложенности. Без неё
// `[[[[...` (десятки тысяч уровней) переполняет стек рекурсией parse_value ->
// parse_array -> parse_value. При превышении значение пропускается
// итеративным skip_value (без рекурсии) и трактуется как null.
static constexpr int JSON_MAX_DEPTH = 200;

// Forward declaration
inline JsonValue parse_value(const std::string& s, size_t& pos, int depth = 0);

inline JsonValue parse_object(const std::string& s, size_t& pos, int depth) {
    JsonValue val;
    val.type = JsonValue::OBJECT;
    ++pos; // skip '{'
    pos = skip_ws(s, pos);
    while (pos < s.size() && s[pos] != '}') {
        pos = skip_ws(s, pos);
        if (pos >= s.size() || s[pos] != '"') break;
        std::string key = parse_string(s, pos);
        pos = skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ':') ++pos;
        pos = skip_ws(s, pos);
        val.obj[key] = parse_value(s, pos, depth + 1);
        pos = skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') ++pos;
    }
    if (pos < s.size()) ++pos; // skip '}'
    return val;
}

inline JsonValue parse_array(const std::string& s, size_t& pos, int depth) {
    JsonValue val;
    val.type = JsonValue::ARRAY;
    ++pos; // skip '['
    pos = skip_ws(s, pos);
    while (pos < s.size() && s[pos] != ']') {
        size_t before = pos;  // progress guard (A14/E24): invalid token не должен
                              // зациклить парсер и раздуть arr до OOM.
        val.arr.push_back(parse_value(s, pos, depth + 1));
        pos = skip_ws(s, pos);
        if (pos < s.size() && s[pos] == ',') { ++pos; pos = skip_ws(s, pos); continue; }
        if (pos < s.size() && s[pos] == ']') break;
        if (pos <= before) { ++pos; }  // гарантия прогресса на мусоре
    }
    if (pos < s.size()) ++pos; // skip ']'
    return val;
}

inline JsonValue parse_value(const std::string& s, size_t& pos, int depth) {
    pos = skip_ws(s, pos);
    if (pos >= s.size()) return JsonValue{};

    // Ограничение глубины — против stack-overflow на глубоко вложенном JSON.
    if (depth > JSON_MAX_DEPTH) {
        skip_value(s, pos);   // итеративно, без рекурсии
        return JsonValue{};   // NUL
    }

    JsonValue val;
    if (s[pos] == '"') {
        val.type = JsonValue::STRING;
        val.str_val = parse_string(s, pos);
    } else if (s[pos] == '{') {
        return parse_object(s, pos, depth);
    } else if (s[pos] == '[') {
        return parse_array(s, pos, depth);
    } else if (s[pos] == 't' && s.substr(pos, 4) == "true") {
        val.type = JsonValue::BOOL;
        val.bool_val = true;
        pos += 4;
    } else if (s[pos] == 'f' && s.substr(pos, 5) == "false") {
        val.type = JsonValue::BOOL;
        val.bool_val = false;
        pos += 5;
    } else if (s[pos] == 'n' && s.substr(pos, 4) == "null") {
        val.type = JsonValue::NUL;
        pos += 4;
    } else if (s[pos] == '-' || (s[pos] >= '0' && s[pos] <= '9')) {
        // Number — guard against malformed input (empty/non-numeric → throw).
        // Без try/catch стороннее JSON с битыми числами роняет весь сервер.
        val.type = JsonValue::NUMBER;
        std::string num_str = parse_number(s, pos);
        if (num_str.empty()) { ++pos; return JsonValue{}; }  // прогресс на мусоре
        try {
            val.num_val = std::stod(num_str);
        } catch (const std::invalid_argument&) {
            val.num_val = 0.0;  // graceful fallback
        } catch (const std::out_of_range&) {
            val.num_val = 0.0;
        }
    } else {
        // SECURITY (A14/E24): невалидный токен (например '@', 'x', 'tru').
        // Раньше он уходил в number-ветку, parse_number не двигал pos ->
        // бесконечный цикл в parse_array (worker hang + OOM). Гарантируем
        // прогресс: пропускаем один байт и возвращаем NUL.
        ++pos;
        return JsonValue{};
    }
    return val;
}

inline JsonValue parse(const std::string& s) {
    size_t pos = 0;
    return parse_value(s, pos, 0);
}

}  // namespace json

// ============================================================================
// JSON Serialization helpers
// ============================================================================

// ============================================================================
// UTF-8 stream assembler (audit A15).
//
// Byte-level BPE tokens (GPT-2/Qwen/Llama-3 vocabularies) routinely carry a
// FRACTION of a multi-byte character ("Ж" = D0 96 may come as two tokens).
// Emitting each token as its own NDJSON line produced lines that are not valid
// UTF-8 → strict JSON clients fail and the Web UI shows U+FFFD. feed() returns
// only complete, valid sequences and keeps an incomplete tail for the next
// token; invalid bytes become U+FFFD; flush() terminates a truncated tail.
// ============================================================================

class Utf8Stream {
public:
    std::string feed(const std::string& bytes) {
        pending_ += bytes;
        return drain_(false);
    }
    std::string flush() { return drain_(true); }

private:
    std::string drain_(bool final_flush) {
        static const char kRepl[] = "\xEF\xBF\xBD";
        std::string out;
        const size_t n = pending_.size();
        size_t i = 0;
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(pending_[i]);
            if (c < 0x80) { out += static_cast<char>(c); ++i; continue; }
            size_t len = 0;
            unsigned char lo = 0x80, hi = 0xBF;  // allowed range of 2nd byte
            if (c >= 0xC2 && c <= 0xDF) {
                len = 2;
            } else if (c >= 0xE0 && c <= 0xEF) {
                len = 3;
                if (c == 0xE0) lo = 0xA0;       // no overlongs
                if (c == 0xED) hi = 0x9F;       // no surrogates
            } else if (c >= 0xF0 && c <= 0xF4) {
                len = 4;
                if (c == 0xF0) lo = 0x90;       // no overlongs
                if (c == 0xF4) hi = 0x8F;       // <= U+10FFFF
            } else {
                out += kRepl; ++i; continue;     // stray continuation / invalid lead
            }
            bool bad = false;
            for (size_t k = 1; k < len && i + k < n; ++k) {
                unsigned char cc = static_cast<unsigned char>(pending_[i + k]);
                unsigned char l = (k == 1) ? lo : 0x80, h = (k == 1) ? hi : 0xBF;
                if (cc < l || cc > h) { bad = true; break; }
            }
            if (bad) { out += kRepl; ++i; continue; }
            if (i + len > n) {                   // incomplete so far
                if (final_flush) { out += kRepl; i = n; }
                break;
            }
            out.append(pending_, i, len);
            i += len;
        }
        pending_.erase(0, i);
        return out;
    }

    std::string pending_;
};

inline std::string sanitize_utf8(const std::string& s) {
    Utf8Stream u;
    std::string out = u.feed(s);
    out += u.flush();
    return out;
}

// JSON string escape. Output is always valid UTF-8 (invalid input bytes →
// U+FFFD) so every JSON document/NDJSON line we emit is parseable by strict
// clients.
inline std::string json_escape(const std::string& raw) {
    const std::string s = sanitize_utf8(raw);
    std::string result;
    result.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '"':  result += "\\\""; break;
            case '\\': result += "\\\\"; break;
            case '\b': result += "\\b";  break;
            case '\f': result += "\\f";  break;
            case '\n': result += "\\n";  break;
            case '\r': result += "\\r";  break;
            case '\t': result += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    // Control character — encode as \u00XX
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    result += buf;
                } else {
                    result += c;
                }
        }
    }
    return result;
}

inline std::string iso8601_now() {
    auto now = std::chrono::system_clock::now();
    auto time_t_now = std::chrono::system_clock::to_time_t(now);
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;

    struct tm tm_buf;
#ifdef _WIN32
    gmtime_s(&tm_buf, &time_t_now);
#else
    gmtime_r(&time_t_now, &tm_buf);
#endif

    char buf[64];
    snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
             tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
             tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec,
             static_cast<int>(ms.count()));
    return std::string(buf);
}

inline std::string duration_ns_str(double seconds) {
    // Ollama reports durations in nanoseconds as integers
    int64_t ns = static_cast<int64_t>(seconds * 1e9);
    return std::to_string(ns);
}

// ============================================================================
// Generation options (Ollama `options`)
// ============================================================================

struct GenOptions {
    int max_tokens = 128;        // num_predict; < 0 → until the KV capacity (Ollama -1/-2)
    float temperature = 0.7f;
    int top_k = 40;
    float top_p = 0.9f;
    float repeat_penalty = 1.05f;
    int repeat_last_n = 64;      // Ollama default; 0 = off, -1 = whole generation
    bool ignore_eos = false;     // vLLM: не останавливаться на EOS / стоп-токене
};

// double → int without UB for out-of-range JSON numbers (1e20, -1e20).
inline int clamp_to_int(double v, int lo, int hi) {
    if (!(v == v)) return lo;  // NaN
    if (v < static_cast<double>(lo)) return lo;
    if (v > static_cast<double>(hi)) return hi;
    return static_cast<int>(v);
}

// Repetition penalty over the last `repeat_last_n` generated tokens, each
// DISTINCT token penalised once (llama.cpp/Ollama semantics). The previous
// loop divided a logit once per OCCURRENCE over the whole generation, i.e.
// penalty^count — exponential decay that wrecked long outputs.
inline void apply_repeat_penalty(float* logits, int64_t vocab,
                                 const std::vector<int32_t>& generated,
                                 const GenOptions& opt) {
    if (opt.repeat_penalty <= 1.0f || generated.empty() || opt.repeat_last_n == 0) return;
    size_t n = generated.size();
    size_t start = (opt.repeat_last_n < 0 || static_cast<size_t>(opt.repeat_last_n) >= n)
                       ? 0 : n - static_cast<size_t>(opt.repeat_last_n);
    std::vector<int32_t> window(generated.begin() + static_cast<std::ptrdiff_t>(start),
                                generated.end());
    std::sort(window.begin(), window.end());
    window.erase(std::unique(window.begin(), window.end()), window.end());
    for (int32_t prev : window) {
        if (prev < 0 || prev >= vocab) continue;
        float& l = logits[prev];
        if (l > 0) l /= opt.repeat_penalty;
        else l *= opt.repeat_penalty;
    }
}

// ============================================================================
// API Handlers
// ============================================================================

class ApiHandlers {
public:
    ApiHandlers(ModelManager& models)
        : models_(models),
          server_timeout_ms_(60000),
          shared_tool_registry_(std::make_shared<ToolRegistry>()),
          mcp_manager_(MCPManager::create(shared_tool_registry_)) {
        // Поднять MCP-сервера из ~/.promeserve/mcp.json в фоне — не блокировать
        // startup. Любой fail в одном сервере — изолирован.
        //
        // Нить ВЛАДЕЕТ менеджером (shared_ptr), а не захватывает `this`:
        // раньше разрушение ApiHandlers во время медленного start_all()
        // (SIGTERM при зависшем MCP-handshake) оставляло нить работать на
        // освобождённой памяти и порождать MCP-процессы уже после shutdown.
        // Теперь shutdown() прерывает handshake, а нить видит shutting_down
        // и выходит, ничего не запуская (audit A15, E25).
        std::shared_ptr<MCPManager> mgr = mcp_manager_;
        std::thread([mgr]() {
            try {
                mgr->start_all();
            } catch (const std::exception& e) {
                std::cerr << "[MCP] start_all error: " << e.what() << std::endl;
            } catch (...) {
                std::cerr << "[MCP] start_all unknown error" << std::endl;
            }
        }).detach();
    }

    ~ApiHandlers() {
        if (mcp_manager_) mcp_manager_->shutdown();
    }

    // Set per-request generation timeout (milliseconds). 0 = no timeout.
    void set_timeout_ms(int ms) { server_timeout_ms_ = ms; }
    int timeout_ms() const { return server_timeout_ms_; }

    // Доступ к глобальному tool registry / MCP manager (для tests + MCP server).
    ToolRegistry& tool_registry() { return *shared_tool_registry_; }
    MCPManager& mcp_manager() { return *mcp_manager_; }

    // Register all routes on the given server
    void register_routes(HttpServer& server) {
        // Pick up timeout from server config so the CLI only needs to set it once.
        server_timeout_ms_ = server.server_timeout_ms();
        // Graceful shutdown: long generations poll this flag and stop.
        stopping_ = &server.stopping_flag();
        // A tool call waits for its MCP server for up to 30 s; shutdown() interrupts it.
        server.set_on_stopping([mgr = mcp_manager_]() { mgr->shutdown(); });

        // Health check
        server.route("GET", "/", [this](const HttpRequest& req) -> HttpResponse {
            return handle_health(req);
        });

        // Статика Web UI, которую подключает index.html (<script src="mcp.js">).
        // Раньше маршрута не было — браузер получал 404 и MCP-панель UI не работала.
        server.route("GET", "/mcp.js", [](const HttpRequest&) -> HttpResponse {
            return serve_web_asset("mcp.js");
        });
        {
            std::string body, ctype, where;
            if (web_assets::load("index.html", body, ctype, &where)) {
                std::cout << "[PromeServe] Web UI: " << where << std::endl;
            } else {
                std::cout << "[PromeServe] Web UI не найден ($PROMESERVE_WEB_DIR, "
                             "<bin>/../share/promeserve/web, <bin>/web, ./promeserve/web) — "
                             "GET / отдаёт текстовый health-ответ" << std::endl;
            }
        }

        // Version
        server.route("GET", "/api/version", [this](const HttpRequest& req) -> HttpResponse {
            return handle_version(req);
        });

        // List models
        server.route("GET", "/api/tags", [this](const HttpRequest& req) -> HttpResponse {
            return handle_tags(req);
        });

        // Show model info
        server.route("POST", "/api/show", [this](const HttpRequest& req) -> HttpResponse {
            return handle_show(req);
        });

        // Generate (streaming)
        server.route_stream("POST", "/api/generate",
            [this](const HttpRequest& req, StreamWriter& writer) -> HttpResponse {
                return handle_generate(req, writer);
            });

        // Chat (streaming)
        server.route_stream("POST", "/api/chat",
            [this](const HttpRequest& req, StreamWriter& writer) -> HttpResponse {
                return handle_chat(req, writer);
            });

        // OpenAI-совместимый API
        server.route("GET", "/v1/models", [this](const HttpRequest& req) -> HttpResponse {
            return handle_openai_models(req);
        });
        server.route_stream("POST", "/v1/chat/completions",
            [this](const HttpRequest& req, StreamWriter& writer) -> HttpResponse {
                return handle_openai(req, writer, /*chat=*/true);
            });
        server.route_stream("POST", "/v1/completions",
            [this](const HttpRequest& req, StreamWriter& writer) -> HttpResponse {
                return handle_openai(req, writer, /*chat=*/false);
            });

        // Embeddings stub — 501 Not Implemented (better than 404)
        server.route("POST", "/api/embeddings", [this](const HttpRequest& req) -> HttpResponse {
            return handle_embeddings(req);
        });
        server.route("GET", "/api/embeddings", [this](const HttpRequest& req) -> HttpResponse {
            return handle_embeddings(req);
        });

        // ====================================================================
        // MCP integration endpoints (Этап 2)
        // ====================================================================
        server.route("GET", "/api/mcp/servers", [this](const HttpRequest& req) -> HttpResponse {
            return handle_mcp_servers(req);
        });
        server.route("GET", "/api/mcp/tools", [this](const HttpRequest& req) -> HttpResponse {
            return handle_mcp_tools(req);
        });
        server.route("POST", "/api/mcp/reconnect", [this](const HttpRequest& req) -> HttpResponse {
            return handle_mcp_reconnect(req);
        });
        server.route("POST", "/api/mcp/call", [this](const HttpRequest& req) -> HttpResponse {
            return handle_mcp_call(req);
        });
        server.route("GET", "/api/mcp/audit", [this](const HttpRequest& req) -> HttpResponse {
            return handle_mcp_audit(req);
        });
    }

private:
    // ========================================================================
    // SECURITY (A14/R09): trust-boundary guard для исполняющих/мутирующих
    // маршрутов (tool execution, MCP reconnect, audit-leak). Закрывает
    // browser-to-localhost и DNS-rebinding:
    //   * Origin присутствует и НЕ loopback  -> 403 (cross-site fetch из вкладки);
    //   * Host не loopback и не PROMESERVE_ALLOW_REMOTE_TOOLS -> 403 (rebinding).
    // CLI/curl (Origin отсутствует, Host=127.0.0.1) и same-origin Web UI —
    // проходят. Ответы этих маршрутов идут без ACAO:* (suppress_cors).
    // ========================================================================
    static std::string strip_port_and_lower_(std::string h) {
        if (!h.empty() && h[0] == '[') {                 // [::1]:port
            auto rb = h.find(']');
            h = (rb == std::string::npos) ? h.substr(1) : h.substr(1, rb - 1);
        } else {
            auto colon = h.find(':');
            // single-colon host:port (не IPv6 без скобок)
            if (colon != std::string::npos && h.find(':', colon + 1) == std::string::npos)
                h = h.substr(0, colon);
        }
        std::transform(h.begin(), h.end(), h.begin(),
                       [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        return h;
    }
    static bool host_is_loopback_(const std::string& hostval) {
        std::string h = strip_port_and_lower_(hostval);
        if (h == "localhost" || h == "::1" || h == "ip6-localhost" ||
            h == "ip6-loopback") return true;
        return h.rfind("127.", 0) == 0;   // 127.0.0.0/8
    }
    static bool origin_is_loopback_(const std::string& origin) {
        auto p = origin.find("://");
        if (p == std::string::npos) return false;
        return host_is_loopback_(origin.substr(p + 3));
    }
    // Предикат: запрос НЕ локальный (cross-origin из браузера ИЛИ non-loopback
    // Host без opt-in) — используется и для не-стримовых executing-маршрутов
    // (deny_nonlocal_), и для tools-режима стримового /api/chat.
    bool request_is_nonlocal_(const HttpRequest& req) {
        std::string origin = req.get_header("origin", "");
        if (!origin.empty() && !origin_is_loopback_(origin)) return true;
        const char* allow_remote = std::getenv("PROMESERVE_ALLOW_REMOTE_TOOLS");
        bool remote_ok = allow_remote && (allow_remote[0] == '1' || allow_remote[0] == 't' ||
                                          allow_remote[0] == 'T' || allow_remote[0] == 'y');
        std::string host = req.get_header("host", "");
        if (!remote_ok && !host.empty() && !host_is_loopback_(host)) return true;
        return false;
    }
    // Возвращает true и заполняет `deny`, если запрос надо отклонить.
    bool deny_nonlocal_(const HttpRequest& req, HttpResponse& deny) {
        std::string origin = req.get_header("origin", "");
        if (!origin.empty() && !origin_is_loopback_(origin)) {
            deny.status = 403;
            deny.set_json("{\"error\":\"cross-origin request denied (executing route)\"}");
            deny.suppress_cors = true;
            return true;
        }
        const char* allow_remote = std::getenv("PROMESERVE_ALLOW_REMOTE_TOOLS");
        bool remote_ok = allow_remote && (allow_remote[0] == '1' || allow_remote[0] == 't' ||
                                          allow_remote[0] == 'T' || allow_remote[0] == 'y');
        std::string host = req.get_header("host", "");
        if (!remote_ok && !host.empty() && !host_is_loopback_(host)) {
            deny.status = 403;
            deny.set_json("{\"error\":\"non-loopback Host denied (DNS-rebinding guard); "
                          "set PROMESERVE_ALLOW_REMOTE_TOOLS=1 to allow\"}");
            deny.suppress_cors = true;
            return true;
        }
        return false;
    }

    // ========================================================================
    // GET / — serve Web UI (index.html) or health check
    // ========================================================================
    HttpResponse handle_health(const HttpRequest& req) {
        (void)req;
        HttpResponse resp;
        resp.status = 200;

        // Web UI: index.html ищется относительно бинаря/префикса установки
        // (см. promeserve/web_assets.h), а не только относительно CWD.
        std::string ctype;
        if (web_assets::load("index.html", resp.body, ctype)) {
            resp.headers["Content-Type"] = ctype;
            return resp;
        }

        // Fallback: plain text health check
        resp.body = "PromeServe is running";
        resp.headers["Content-Type"] = "text/plain";
        return resp;
    }

    // Статический ассет Web UI из белого списка web_assets (404, если не найден).
    static HttpResponse serve_web_asset(const std::string& name) {
        HttpResponse resp;
        std::string ctype;
        if (web_assets::load(name, resp.body, ctype)) {
            resp.status = 200;
            resp.headers["Content-Type"] = ctype;
        } else {
            resp.status = 404;
            resp.set_json("{\"error\":\"not found\"}");
        }
        return resp;
    }

    // ========================================================================
    // GET /api/version
    // ========================================================================
    HttpResponse handle_version(const HttpRequest&) {
        HttpResponse resp;
        resp.set_json("{\"version\":\"0.1.0-promeserve\"}");
        return resp;
    }

    // ========================================================================
    // GET /api/tags — list available models
    // ========================================================================
    HttpResponse handle_tags(const HttpRequest&) {
        auto model_list = models_.list_models();

        std::ostringstream oss;
        oss << "{\"models\":[";
        bool first = true;
        for (auto& m : model_list) {
            if (!first) oss << ",";
            first = false;
            oss << "{\"name\":\"" << json_escape(m.name) << "\""
                << ",\"model\":\"" << json_escape(m.name) << "\""
                << ",\"modified_at\":\"" << iso8601_now() << "\""
                << ",\"size\":" << m.size_bytes
                << ",\"digest\":\"" << json_escape(m.digest) << "\""
                << ",\"details\":{\"family\":\"" << json_escape(m.family) << "\""
                << ",\"format\":\"gguf\""
                << ",\"parameter_size\":\"" << json_escape(m.tag) << "\""
                << "}}";
        }
        oss << "]}";

        HttpResponse resp;
        resp.set_json(oss.str());
        return resp;
    }

    // ========================================================================
    // POST /api/show — model information
    // ========================================================================
    HttpResponse handle_show(const HttpRequest& req) {
        auto body = json::parse(req.body);
        std::string model_name = body["name"].as_string(body["model"].as_string());

        if (model_name.empty()) {
            HttpResponse resp;
            resp.status = 400;
            resp.set_json("{\"error\":\"model name required\"}");
            return resp;
        }

        if (!models_.has_model(model_name)) {
            HttpResponse resp;
            resp.status = 404;
            resp.set_json("{\"error\":\"model not found: " + json_escape(model_name) + "\"}");
            return resp;
        }

        auto info = models_.get_model_info(model_name);

        std::ostringstream oss;
        oss << "{\"modelfile\":\"FROM " << json_escape(model_name) << "\""
            << ",\"parameters\":\"\""
            << ",\"template\":\"\""
            << ",\"details\":{"
            << "\"family\":\"" << json_escape(info.family) << "\""
            << ",\"format\":\"gguf\""
            << ",\"parameter_size\":\"" << json_escape(info.tag) << "\""
            << "}"
            << ",\"model_info\":{"
            << "\"general.architecture\":\"" << json_escape(info.architecture) << "\""
            << ",\"general.file_size\":" << info.size_bytes
            << "}}";

        HttpResponse resp;
        resp.set_json(oss.str());
        return resp;
    }

    // ========================================================================
    // POST /api/embeddings — not implemented (stub returns 501)
    // ========================================================================
    HttpResponse handle_embeddings(const HttpRequest&) {
        HttpResponse resp;
        resp.status = 501;
        resp.set_json("{\"error\":\"embeddings not implemented\"}");
        return resp;
    }

    // ========================================================================
    // GET /api/mcp/servers — list MCP servers with status + tool counts
    // ========================================================================
    HttpResponse handle_mcp_servers(const HttpRequest&) {
        HttpResponse resp;
        auto statuses = mcp_manager_->list_status();
        std::ostringstream oss;
        oss << "{\"config_path\":\"" << json_escape(mcp_manager_->config_path()) << "\","
            << "\"servers\":[";
        bool first = true;
        for (auto& s : statuses) {
            if (!first) oss << ",";
            first = false;
            oss << "{\"name\":\"" << json_escape(s.name) << "\","
                << "\"available\":" << (s.available ? "true" : "false") << ","
                << "\"tool_count\":" << s.tool_count << ","
                << "\"command\":\"" << json_escape(s.command) << "\","
                << "\"last_error\":\"" << json_escape(s.last_error) << "\"}";
        }
        oss << "]}";
        resp.set_json(oss.str());
        return resp;
    }

    // ========================================================================
    // GET /api/mcp/tools — full tool catalog (built-in + MCP)
    // ========================================================================
    HttpResponse handle_mcp_tools(const HttpRequest&) {
        HttpResponse resp;
        std::ostringstream oss;
        oss << "{\"tools\":[";
        bool first = true;
        for (auto& t : shared_tool_registry_->list_all()) {
            if (!first) oss << ",";
            first = false;
            const char* kind =
                t.kind == ToolKind::MCP ? "mcp" :
                t.kind == ToolKind::EXTERNAL ? "external" : "builtin";
            oss << "{\"name\":\"" << json_escape(t.name) << "\","
                << "\"description\":\"" << json_escape(t.description) << "\","
                << "\"kind\":\"" << kind << "\"";
            if (t.kind == ToolKind::MCP) {
                oss << ",\"server\":\"" << json_escape(t.mcp_route.server_name) << "\","
                    << "\"remote_name\":\"" << json_escape(t.mcp_route.remote_tool_name) << "\"";
            }
            oss << "}";
        }
        oss << "]}";
        resp.set_json(oss.str());
        return resp;
    }

    // ========================================================================
    // POST /api/mcp/reconnect — body {"server":"name"} — force reconnect
    // ========================================================================
    HttpResponse handle_mcp_reconnect(const HttpRequest& req) {
        HttpResponse resp;
        if (deny_nonlocal_(req, resp)) return resp;   // A14 trust-boundary guard
        resp.suppress_cors = true;
        auto body = json::parse(req.body);
        std::string name = body["server"].as_string();
        if (name.empty()) {
            resp.status = 400;
            resp.set_json("{\"error\":\"server name required\"}");
            return resp;
        }
        bool ok = mcp_manager_->reconnect(name);
        std::ostringstream oss;
        oss << "{\"ok\":" << (ok ? "true" : "false")
            << ",\"server\":\"" << json_escape(name) << "\"}";
        resp.set_json(oss.str());
        return resp;
    }

    // ========================================================================
    // POST /api/mcp/call — debug: execute a tool directly. Body:
    //   {"name":"mcp__filesystem__read_file","arguments":{"path":"/x"}}
    // ========================================================================
    HttpResponse handle_mcp_call(const HttpRequest& req) {
        HttpResponse resp;
        if (deny_nonlocal_(req, resp)) return resp;   // A14 trust-boundary guard
        resp.suppress_cors = true;                     // no ACAO:* on executing route
        auto body = json::parse(req.body);
        std::string name = body["name"].as_string();
        if (name.empty()) {
            resp.status = 400;
            resp.set_json("{\"error\":\"name required\"}");
            return resp;
        }
        // Сериализуем arguments как JSON-строку:
        std::string args_json = "{}";
        if (body.has("arguments")) {
            // мы не имеем serialize JsonValue в этом файле — используем
            // подложенный raw substring через query: body содержит arguments
            // в исходном req.body, найдём и извлечём.
            args_json = extract_arguments_field_(req.body);
            if (args_json.empty()) args_json = "{}";
        }
        std::string result = shared_tool_registry_->execute(name, args_json);
        resp.set_json("{\"result\":" + result + "}");
        return resp;
    }

    // ========================================================================
    // GET /api/mcp/audit?n=50 — last N audit log entries
    // ========================================================================
    HttpResponse handle_mcp_audit(const HttpRequest& req) {
        HttpResponse resp;
        if (deny_nonlocal_(req, resp)) return resp;   // A14: audit может утекать
                                                       // содержимое прошлых tool-вызовов
        resp.suppress_cors = true;
        int n = 50;
        // Parse query string ?n=NN
        if (!req.query_string.empty()) {
            size_t p = req.query_string.find("n=");
            if (p != std::string::npos) {
                try { n = std::stoi(req.query_string.substr(p + 2)); } catch (...) {}
                if (n < 1) n = 1;
                if (n > 1000) n = 1000;
            }
        }
        auto entries = AuditLog::instance().tail(n);
        std::ostringstream oss;
        oss << "{\"entries\":[";
        bool first = true;
        for (auto& line : entries) {
            if (!first) oss << ",";
            first = false;
            oss << line;
        }
        oss << "]}";
        resp.set_json(oss.str());
        return resp;
    }

    // Helper: вытащить raw JSON-substring "arguments":{...} из body. Минимум
    // дублирования; полноценный round-trip parse+serialize не доступен в этом
    // мини-парсере, так что вырезаем substring по brace-matching.
    static std::string extract_arguments_field_(const std::string& body) {
        size_t p = body.find("\"arguments\"");
        if (p == std::string::npos) return "";
        size_t lb = body.find('{', p);
        if (lb == std::string::npos) return "";
        int depth = 1;
        size_t i = lb + 1;
        while (i < body.size() && depth > 0) {
            char c = body[i];
            if (c == '{') depth++;
            else if (c == '}') depth--;
            else if (c == '"') {
                // skip string literal
                i++;
                while (i < body.size() && body[i] != '"') {
                    if (body[i] == '\\' && i + 1 < body.size()) i++;
                    i++;
                }
            }
            i++;
        }
        if (depth != 0) return "";
        return body.substr(lb, i - lb);
    }

    // ========================================================================
    // POST /api/generate — text generation (streaming NDJSON)
    // ========================================================================
    //
    // Request lifetime (audit A15):
    //   1. validate the body (400 before anything is sent);
    //   2. wait for the generation slot — generation is explicitly serialized
    //      (one model instance, one KV cache); the wait is bounded by
    //      --timeout-ms (503) and abandoned when the client disconnects or the
    //      server stops;
    //   3. load the requested model (404 not found / 500 load failure);
    //   4. prefill + decode under the generation deadline (--timeout-ms from
    //      the end of the load, as before, but now also covering prefill and
    //      the tool loop), with cancellation on client disconnect/shutdown and
    //      a hard stop at the KV capacity (no writes past the KV cache);
    //   5. stream=true → NDJSON (headers sent with the first chunk);
    //      stream=false → one application/json object.
    HttpResponse handle_generate(const HttpRequest& req, StreamWriter& writer) {
#ifdef PT_DEBUG_HTTP
        std::cerr << "[Generate] Request body (" << req.body.size() << " bytes)" << std::endl;
#endif
        auto body = json::parse(req.body);
        std::string model_name = body["model"].as_string();
        std::string prompt = body["prompt"].as_string();
        bool stream = body.has("stream") ? body["stream"].as_bool(true) : true;
        GenOptions opt = parse_gen_options_(body);

        if (model_name.empty()) {
            return json_error_response(400, "{\"error\":\"model name required\"}");
        }

        RequestCtx ctx = make_ctx_(req, writer);
        // Lock FIRST, then ensure the model UNDER the lock. Otherwise a
        // concurrent request for a different model can swap the loaded model
        // between ensure_model_loaded() and get_loaded_model() → generation
        // runs on the wrong model (model-select race).
        GenGuard guard;
        double load_ms = 0.0;
        HttpResponse load_err;
        GenStatus ls = GenStatus::Ok;
        auto model = acquire_generation_(model_name, ctx, guard, load_ms, load_err, ls);
        if (!model) return ls != GenStatus::Ok ? fail_(ls, "", writer) : load_err;
        ctx.start_generation_clock();

#ifdef PT_DEBUG_HTTP
        std::cerr << "[Generate] Model ready: " << model_name
                  << " use_cuda=" << model->use_cuda_ << std::endl;
#endif

        // Auto-apply chat template if prompt doesn't already have one
        bool needs_template = (prompt.find("<|im_start|>") == std::string::npos &&
                               prompt.find("<s>") == std::string::npos &&
                               prompt.find("[INST]") == std::string::npos);
        std::string actual_prompt = needs_template ? model->apply_chat_template(prompt) : prompt;
        return complete_(model.get(), model_name, actual_prompt, /*chat=*/false, stream, opt,
                         ctx, writer, load_ms, body.has("think") && body["think"].as_bool(false));
    }

    // ========================================================================
    // POST /api/chat — chat completion (streaming NDJSON)
    // ========================================================================
    HttpResponse handle_chat(const HttpRequest& req, StreamWriter& writer) {
#ifdef PT_DEBUG_HTTP
        std::cerr << "[Chat] Request body (" << req.body.size() << " bytes)" << std::endl;
#endif
        auto body = json::parse(req.body);
        std::string model_name = body["model"].as_string();
        bool stream = body.has("stream") ? body["stream"].as_bool(true) : true;
        GenOptions opt = parse_gen_options_(body);

        // SECURITY (A14-008): tools[] включает серверное исполнение builtin-
        // инструментов (bash_safe/git/fetch_url/...). Этот путь — исполняющая
        // трастовая граница, как /api/mcp/call, поэтому cross-origin (браузер)
        // и non-loopback Host тут запрещены (prompt-injection из вкладки не
        // должен гонять builtins). Обычный чат (без tools[]) не затронут.
        // Заголовки стрима отправляются лениво (A15), поэтому отказ — обычный
        // 403 без ACAO:*, до загрузки модели и до какого-либо исполнения.
        const bool tools_mode_early = body.has("tools") && body["tools"].is_array();
        if (tools_mode_early && request_is_nonlocal_(req)) {
            HttpResponse deny = json_error_response(
                403, "{\"error\":\"cross-origin/non-loopback tool execution denied\"}");
            deny.suppress_cors = true;
            return deny;
        }

        if (model_name.empty()) {
            return json_error_response(400, "{\"error\":\"model name required\"}");
        }
        if (!body.has("messages") || !body["messages"].is_array()) {
            return json_error_response(400, "{\"error\":\"messages array required\"}");
        }

        RequestCtx ctx = make_ctx_(req, writer);
        // Lock FIRST, then ensure the model UNDER the lock (model-select race:
        // a concurrent request for a different model must not swap it between
        // ensure_model_loaded() and get_loaded_model()).
        GenGuard guard;
        double load_ms = 0.0;
        HttpResponse load_err;
        GenStatus ls = GenStatus::Ok;
        auto model = acquire_generation_(model_name, ctx, guard, load_ms, load_err, ls);
        if (!model) return ls != GenStatus::Ok ? fail_(ls, "", writer) : load_err;
        ctx.start_generation_clock();

        // Chat template of the REQUESTED model (now loaded). Formatting used to
        // happen before the lock with the architecture of whatever model was
        // loaded by the PREVIOUS request → after a model switch the prompt was
        // built with the other model's template (cross-request state leak).
        std::string formatted_prompt =
            format_chat_messages(body["messages"], model_name, model->config.architecture,
                                 chat_dialect_(model.get()),
                                 body.has("think") && !body["think"].as_bool(true));

#ifdef PT_DEBUG_HTTP
        std::cerr << "[Chat] Model ready: " << model_name
                  << " prompt_len=" << formatted_prompt.size() << std::endl;
#endif

        // BUG-12 / Item 11: tool-call loop. Если client передал `tools`
        // массив, переключаемся на tool-orchestration path. Loop:
        //   1) добавить format_system_prompt_with_tools() в prompt
        //   2) generate non-streaming до tool_call или EOS
        //   3) если tool_call — execute, append <tool_response>, повтор
        //   4) max_tool_iter() итераций, потом отдать final response
        //
        // Tools — array of {"name":"...","description":"...","parameters":...}
        // OR пустой [] (тогда используются built-in tools).
        const bool tools_mode = body.has("tools") && body["tools"].is_array();
        if (tools_mode) {
            return handle_chat_with_tools(model.get(), model_name, formatted_prompt, opt,
                                          stream, ctx, writer, load_ms);
        }
        return complete_(model.get(), model_name, formatted_prompt, /*chat=*/true, stream, opt,
                         ctx, writer, load_ms, body.has("think") && body["think"].as_bool(false));
    }

    // ========================================================================
    // Request context: deadlines, cancellation, generation slot
    // ========================================================================

    enum class GenStatus { Ok, Cancelled, Timeout, QueueTimeout, ShuttingDown, BadRequest, Failed };

    struct RequestCtx {
        StreamWriter* writer = nullptr;
        const std::atomic<bool>* stopping = nullptr;
        std::chrono::steady_clock::time_point received_at;
        int timeout_ms = 0;  // 0 = no timeout
        std::chrono::steady_clock::time_point gen_deadline =
            std::chrono::steady_clock::time_point::max();

        bool has_timeout() const { return timeout_ms > 0; }
        void start_generation_clock() {
            if (has_timeout()) {
                gen_deadline = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(timeout_ms);
            }
        }
        // Cheap (clock read); every 16th tick also probes the socket.
        GenStatus check(int64_t tick) const {
            if (stopping && stopping->load()) return GenStatus::ShuttingDown;
            if (has_timeout() && std::chrono::steady_clock::now() > gen_deadline)
                return GenStatus::Timeout;
            if ((tick & 15) == 0 && writer && writer->peer_gone()) return GenStatus::Cancelled;
            return GenStatus::Ok;
        }
    };

    RequestCtx make_ctx_(const HttpRequest& req, StreamWriter& writer) const {
        RequestCtx c;
        c.writer = &writer;
        c.stopping = stopping_;
        c.received_at = req.received_at;
        c.timeout_ms = server_timeout_ms_;
        return c;
    }

    // Блокировка генерации и модель. Модель с ячейками KV (батч) — общая
    // блокировка: такие запросы идут одновременно через движок. Загрузка и
    // смена модели, а также модели без батча — исключительная (как прежний
    // generate_mutex_: по одному). Ожидание ограничено --timeout-ms от прихода
    // запроса и прерывается обрывом соединения и остановкой сервера.
    // nullptr: status != Ok — отказ (503/400), иначе err — ответ загрузки (404/500).
    struct GenGuard {
        std::shared_lock<std::shared_timed_mutex> shared;
        std::unique_lock<std::shared_timed_mutex> excl;
    };

    std::shared_ptr<torch::io::GGUFModel> acquire_generation_(
        const std::string& model_name, const RequestCtx& ctx, GenGuard& guard, double& load_ms,
        HttpResponse& err, GenStatus& status) {
        status = GenStatus::Ok;
        load_ms = 0.0;
        const auto queue_deadline = ctx.received_at + std::chrono::milliseconds(ctx.timeout_ms);
        for (;;) {
            if (models_.is_loaded(model_name)) {
                std::shared_lock<std::shared_timed_mutex> sl(gen_lock_, std::defer_lock);
                if (sl.try_lock_for(std::chrono::milliseconds(50)) && models_.is_loaded(model_name)) {
                    auto m = models_.get_loaded_model();
                    if (batch_enabled_(m.get())) {
                        guard.shared = std::move(sl);
                        return m;
                    }
                }
            }
            {
                std::unique_lock<std::shared_timed_mutex> ul(gen_lock_, std::defer_lock);
                if (ul.try_lock_for(std::chrono::milliseconds(50))) {
                    double lm = 0.0;
                    auto m = acquire_model_(model_name, lm, err);
                    load_ms += lm;
                    if (!m) return nullptr;
                    if (batch_enabled_(m.get())) continue;   // дальше — общая блокировка
                    guard.excl = std::move(ul);
                    return m;
                }
            }
            if (ctx.stopping && ctx.stopping->load()) {
                status = GenStatus::ShuttingDown;
                return nullptr;
            }
            if (ctx.writer && ctx.writer->peer_gone()) {
                status = GenStatus::Cancelled;
                return nullptr;
            }
            if (ctx.has_timeout() && std::chrono::steady_clock::now() > queue_deadline) {
                status = GenStatus::QueueTimeout;
                return nullptr;
            }
        }
    }

    // Error → HTTP response while nothing was streamed yet, otherwise a
    // terminal NDJSON line (the status line of the stream is already 200).
    HttpResponse fail_(GenStatus s, const std::string& detail, StreamWriter& writer) {
        int status = 500;
        std::string msg;
        switch (s) {
            case GenStatus::QueueTimeout:
                status = 503;
                msg = "server busy: no generation slot within timeout (" +
                      std::to_string(server_timeout_ms_) + " ms)";
                break;
            case GenStatus::Timeout:
                status = 504;
                msg = "timeout";
                break;
            case GenStatus::ShuttingDown:
                status = 503;
                msg = "server shutting down";
                break;
            case GenStatus::Cancelled:
                status = 400;
                msg = "client disconnected";
                break;
            case GenStatus::BadRequest:
                status = 400;
                msg = detail;
                break;
            case GenStatus::Failed:
            default:
                status = 500;
                msg = detail.empty() ? std::string("internal error") : detail;
                break;
        }
        if (s == GenStatus::Cancelled) {
            std::cerr << "[Generate] cancelled: client disconnected" << std::endl;
        } else if (s == GenStatus::Timeout) {
            std::cerr << "[Generate] timeout after " << server_timeout_ms_ << " ms" << std::endl;
        }
        std::string line = "{\"error\":\"" + json_escape(msg) + "\",\"done\":true}";
        if (writer.started()) {
            if (!writer.is_closed()) {
                writer.write(line + "\n");
                writer.finish();
            }
            HttpResponse r;
            r.set_ndjson_streaming();
            return r;
        }
        HttpResponse r = json_error_response(status, "{\"error\":\"" + json_escape(msg) + "\"}");
        if (status == 503) r.headers["Retry-After"] = "1";
        return r;
    }

    // Load (if needed) the requested model. Must be called with the
    // generation slot held. On failure returns nullptr and fills `err`.
    std::shared_ptr<torch::io::GGUFModel> acquire_model_(const std::string& model_name,
                                                         double& load_ms, HttpResponse& err) {
        auto r = models_.ensure_loaded(model_name);
        if (r.status == ModelManager::LoadStatus::NotFound) {
            err = json_error_response(404, "{\"error\":\"model '" + json_escape(model_name) +
                                               "' not found\"}");
            return nullptr;
        }
        if (r.status != ModelManager::LoadStatus::Ok) {
            std::cerr << "[Generate] ERROR: failed to load model: " << model_name << std::endl;
            err = json_error_response(500, "{\"error\":\"" + json_escape(r.error) + "\"}");
            return nullptr;
        }
        load_ms = r.loaded_now ? r.load_ms : 0.0;
        auto model = models_.get_loaded_model();
        if (!model) {
            err = json_error_response(500, "{\"error\":\"model not loaded\"}");
        }
        return model;
    }

    static GenOptions parse_gen_options_(const json::JsonValue& body) {
        GenOptions o;
        if (body.has("options")) {
            auto& opts = body["options"];
            if (opts.has("num_predict"))
                o.max_tokens = clamp_to_int(opts["num_predict"].as_number(128), -1, 1 << 30);
            if (opts.has("temperature"))
                o.temperature = static_cast<float>(opts["temperature"].as_number(0.7));
            if (opts.has("top_k"))
                o.top_k = clamp_to_int(opts["top_k"].as_number(40), -1, 1 << 30);
            if (opts.has("top_p"))
                o.top_p = static_cast<float>(opts["top_p"].as_number(0.9));
            if (opts.has("repeat_penalty"))
                o.repeat_penalty = static_cast<float>(opts["repeat_penalty"].as_number(1.05));
            if (opts.has("repeat_last_n"))
                o.repeat_last_n = clamp_to_int(opts["repeat_last_n"].as_number(64), -1, 1 << 30);
        }
        return o;
    }

    // ========================================================================
    // KV cache capacity
    // ========================================================================

    // Fixed KV cache size for generate/chat (reallocation invalidates the CUDA
    // Graph) — unchanged policy: min(4096, context_length).
    static int64_t default_kv_capacity_(const torch::io::GGUFModel* model) {
        int64_t cap = 4096;
        if (model->config.context_length > 0 && cap > model->config.context_length)
            cap = model->config.context_length;
        return cap;
    }

    static void ensure_kv_capacity_(torch::io::GGUFModel* model, int64_t want) {
        if (!model->kv_cache.allocated || model->kv_cache.max_seq < want) {
            // Invalidate CUDA Graph — KV cache pointers will change
            model->invalidate_graph();
            int64_t kv_dim = model->config.num_kv_heads * model->config.head_dim;
            model->kv_cache.allocate(model->config.num_layers, want, kv_dim, model->use_cuda_);
        }
    }

    // ========================================================================
    // Generation core (prefill + decode) shared by generate / chat / tools
    // ========================================================================

    struct GenStats {
        int prompt_tokens = 0;
        double prompt_ms = 0.0;
        int eval_count = 0;
        double eval_ms = 0.0;
        std::string done_reason;   // "stop" | "length"
        std::string text;          // UTF-8-complete output
    };

    // ========================================================================
    // Непрерывный батчинг (continuous batching).
    //
    // Запросы к модели, у которой есть ячейки KV-кэша (GGUFModel::batch_init),
    // не ждут друг друга: обработчик кладёт задачу в очередь движка и ждёт её
    // кусков текста. Одна нить движка на каждом шаге: принимает новые задачи в
    // свободные ячейки (промпт — batch_prefill), затем делает один шаг декода
    // сразу для всех активных (batch_decode: веса читаются один раз на шаг),
    // выбирает токены (batch_argmax на карте, с температурой — на процессоре)
    // и раздаёт куски. Правила остановки, штраф повторов, UTF-8 — те же, что
    // в одиночном цикле run_generation_. Отмена, таймаут и остановка сервера
    // приходят от обработчика флагом cancel и снимаются на границе шага.
    // ========================================================================
    struct GenJob {
        torch::io::GGUFModel* model = nullptr;
        std::vector<int32_t> prompt;
        GenOptions opt;
        bool streaming = false;
        // движок → обработчик
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> pieces;
        bool done = false;
        GenStatus status = GenStatus::Ok;
        std::string err;
        GenStats st;
        // обработчик → движок: GenStatus + 1 (0 — нет)
        std::atomic<int> cancel{0};
        // только нить движка
        int slot = -1;
        int32_t pending = -1;
        std::vector<int32_t> generated;
        Utf8Stream utf8;
        int64_t step = 0;
        bool eval_started = false;
        std::chrono::high_resolution_clock::time_point t_eval;
        int64_t pf_pos = -1;   // идёт префилл: столько токенов промпта уже в ячейке; -1 — декод
        std::chrono::high_resolution_clock::time_point t_prefill;
    };

    class BatchEngine {
    public:
        ~BatchEngine() { stop(); }

        void submit(const std::shared_ptr<GenJob>& j) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!th_.joinable() && !stop_) th_ = std::thread([this] { loop_(); });
                queue_.push_back(j);
            }
            cv_.notify_all();
        }
        void wake() { cv_.notify_all(); }
        void stop() {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            if (th_.joinable()) th_.join();
        }

    private:
        using Clock = std::chrono::high_resolution_clock;

        void loop_() {
            std::vector<std::shared_ptr<GenJob>> active;
            std::deque<std::shared_ptr<GenJob>> waiting;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    if (active.empty() && waiting.empty() && queue_.empty() && !stop_)
                        cv_.wait_for(lk, std::chrono::milliseconds(50));
                    if (stop_) break;
                    while (!queue_.empty()) {
                        waiting.push_back(std::move(queue_.front()));
                        queue_.pop_front();
                    }
                }

                // отмены
                for (auto& j : active) {
                    const int c = j->cancel.load();
                    if (c) finish_(*j, static_cast<GenStatus>(c - 1), "");
                }
                drop_done_(active);
                for (auto& j : waiting) {
                    const int c = j->cancel.load();
                    if (c) finish_(*j, static_cast<GenStatus>(c - 1), "");
                }
                waiting.erase(std::remove_if(waiting.begin(), waiting.end(),
                                             [](const std::shared_ptr<GenJob>& j) { return j->done; }),
                              waiting.end());

                // модель: все задачи в работе — одной модели (смена модели ждёт,
                // пока обработчики отпустят общую блокировку)
                if (active.empty() && !waiting.empty()) {
                    model_ = waiting.front()->model;
                    used_.assign(static_cast<size_t>(model_->batch_slots()), 0);
                }

                // приём новых задач в свободные ячейки: ячейка с самым длинным
                // общим началом промпта (кэш префиксов), при равенстве — первая
                while (!waiting.empty() && waiting.front()->model == model_) {
                    int slot = -1;
                    int64_t best = -1;
                    const std::vector<int64_t> pt(waiting.front()->prompt.begin(), waiting.front()->prompt.end());
                    for (size_t s = 0; s < used_.size(); ++s) {
                        if (used_[s]) continue;
                        const int64_t l = model_->batch_prefix_len(static_cast<int>(s), pt);
                        if (l > best) { best = l; slot = static_cast<int>(s); }
                    }
                    if (slot < 0) break;
                    std::shared_ptr<GenJob> j = std::move(waiting.front());
                    waiting.pop_front();
                    admit_(*j, slot);
                    if (!j->done) active.push_back(std::move(j));
                }
                if (active.empty()) continue;

                // префилл: за проход — один кусок одной задачи. Если кто-то уже
                // декодирует, промпт идёт кусками по PT_PREFILL_CHUNK токенов (512):
                // длинный промпт не останавливает декод остальных на всё своё время.
                bool decoding = false;
                for (auto& j : active) decoding = decoding || (!j->done && j->pf_pos < 0);
                for (auto& j : active)
                    if (!j->done && j->pf_pos >= 0) {
                        prefill_step_(*j, decoding ? prefill_chunk_() : 0);
                        break;
                    }
                drop_done_(active);
                std::vector<std::shared_ptr<GenJob>> dec;
                for (auto& j : active)
                    if (!j->done && j->pf_pos < 0) dec.push_back(j);
                if (!dec.empty()) step_(dec);
                drop_done_(active);
            }
            // остановка сервера
            for (auto& j : active) finish_(*j, GenStatus::ShuttingDown, "");
            for (auto& j : waiting) finish_(*j, GenStatus::ShuttingDown, "");
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto& j : queue_) finish_(*j, GenStatus::ShuttingDown, "");
                queue_.clear();
            }
        }

        static void drop_done_(std::vector<std::shared_ptr<GenJob>>& v) {
            v.erase(std::remove_if(v.begin(), v.end(),
                                   [](const std::shared_ptr<GenJob>& j) { return j->done; }),
                    v.end());
        }

        void push_(GenJob& j, const std::string& piece) {
            if (!j.streaming || piece.empty()) return;
            {
                std::lock_guard<std::mutex> lk(j.mu);
                j.pieces.push_back(piece);
            }
            j.cv.notify_all();
        }

        void finish_(GenJob& j, GenStatus s, const std::string& err) {
            if (j.done) return;
            if (s == GenStatus::Ok) {
                std::string tail = j.utf8.flush();
                if (!tail.empty()) {
                    j.st.text += tail;
                    push_(j, tail);
                }
                if (j.st.done_reason.empty()) j.st.done_reason = "length";
            }
            if (j.eval_started)
                j.st.eval_ms = std::chrono::duration<double, std::milli>(Clock::now() - j.t_eval).count();
            j.st.eval_count = static_cast<int>(j.generated.size());
            if (j.slot >= 0) {
                // KV ячейки остаётся: следующий запрос с тем же началом его переиспользует
                if (j.slot < static_cast<int>(used_.size())) used_[j.slot] = 0;
                j.slot = -1;
            }
            {
                std::lock_guard<std::mutex> lk(j.mu);
                j.status = s;
                j.err = err;
                j.done = true;
            }
            j.cv.notify_all();
        }

        // Токен выбран: те же правила, что в run_generation_.
        void on_token_(GenJob& j, int32_t tok) {
            torch::io::GGUFModel* m = j.model;
            if (!j.opt.ignore_eos && (tok == m->tokenizer.eos_id || m->is_stop_token(tok))) {
                j.st.done_reason = "stop";
                finish_(j, GenStatus::Ok, "");
                return;
            }
            j.generated.push_back(tok);
            std::string piece = j.utf8.feed(m->tokenizer.decode_token(tok));
            if (!piece.empty()) {
                j.st.text += piece;
                push_(j, piece);
            }
            ++j.step;
            if (j.opt.max_tokens >= 0 && j.step >= j.opt.max_tokens) {
                j.st.done_reason = "length";
                finish_(j, GenStatus::Ok, "");
                return;
            }
            if (m->batch_slot_len(j.slot) >= m->batch_ctx()) {
                j.st.done_reason = "length";
                finish_(j, GenStatus::Ok, "");
                return;
            }
            j.pending = tok;
        }

        static int64_t prefill_chunk_() {
            static const int64_t c = [] {
                const char* e = std::getenv("PT_PREFILL_CHUNK");
                return e ? static_cast<int64_t>(std::atoll(e)) : int64_t(512);
            }();
            return c;
        }

        // задача получает ячейку; префилл идёт в prefill_step_ (кусками)
        void admit_(GenJob& j, int slot) {
            used_[slot] = 1;
            j.slot = slot;
            j.pf_pos = 0;
            j.t_prefill = Clock::now();
        }

        void prefill_step_(GenJob& j, int64_t limit) {
            torch::io::GGUFModel* m = j.model;
            at::Tensor logits;
            const bool first = j.pf_pos == 0;
            try {
                std::vector<int64_t> toks(j.prompt.begin(), j.prompt.end());
                j.pf_pos = m->batch_prefill_part(j.slot, toks, j.pf_pos, limit, &logits);
                if (first)
                    if (const int64_t r = m->batch_last_prefill_reused(); r > 0)
                        std::cout << "[PrefixCache] reused " << r << " of " << j.prompt.size() << " prompt tokens"
                                  << std::endl;
                if (j.pf_pos < static_cast<int64_t>(toks.size())) return;   // следующий кусок — в следующий проход
            } catch (const std::exception& e) {
                std::cerr << "[Generate] ERROR in prefill: " << e.what() << std::endl;
                j.pf_pos = -1;
                finish_(j, GenStatus::Failed, std::string("prefill failed: ") + e.what());
                return;
            }
            j.pf_pos = -1;
            j.st.prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - j.t_prefill).count();
            j.t_eval = Clock::now();
            j.eval_started = true;
            if (j.opt.max_tokens == 0) {
                j.st.done_reason = "length";
                finish_(j, GenStatus::Ok, "");
                return;
            }
            int32_t tok;
            try {
                tok = m->sample_token(logits, j.opt.temperature, j.opt.top_k, j.opt.top_p);
            } catch (const std::exception& e) {
                finish_(j, GenStatus::Failed, std::string("decode failed at step 0: ") + e.what());
                return;
            }
            on_token_(j, tok);
        }

        void step_(std::vector<std::shared_ptr<GenJob>>& active) {
            torch::io::GGUFModel* m = model_;
            const int B = static_cast<int>(active.size());
            std::vector<int> toks(B), slots(B), out(B, -1);
            for (int b = 0; b < B; ++b) {
                toks[b] = active[b]->pending;
                slots[b] = active[b]->slot;
            }
            std::vector<std::vector<int32_t>> pen(B);
            std::vector<float> penalty(B, 1.0f);
            for (int b = 0; b < B; ++b) {
                const GenJob& j = *active[b];
                const GenOptions& o = j.opt;
                if (o.repeat_penalty <= 1.0f || j.generated.empty() || o.repeat_last_n == 0) continue;
                const size_t n = j.generated.size();
                const size_t start = (o.repeat_last_n < 0 || static_cast<size_t>(o.repeat_last_n) >= n)
                                         ? 0 : n - static_cast<size_t>(o.repeat_last_n);
                pen[b].assign(j.generated.begin() + static_cast<std::ptrdiff_t>(start), j.generated.end());
                std::sort(pen[b].begin(), pen[b].end());
                pen[b].erase(std::unique(pen[b].begin(), pen[b].end()), pen[b].end());
                penalty[b] = o.repeat_penalty;
            }
            try {
                m->batch_decode(toks.data(), slots.data(), B);
                m->batch_argmax(B, pen, penalty, out.data());
            } catch (const std::exception& e) {
                std::cerr << "[Generate] ERROR in batched decode (" << B << " requests): " << e.what() << std::endl;
                for (auto& j : active)
                    finish_(*j, GenStatus::Failed,
                            "decode failed at step " + std::to_string(j->step) + ": " + e.what());
                return;
            }
            for (int b = 0; b < B; ++b) {
                GenJob& j = *active[b];
                int32_t tok = -1;
                try {
                    if (j.opt.temperature < 1e-6f) {
                        if (out[b] < 0)
                            throw std::runtime_error("all logits are NaN or -inf — cannot select a token");
                        tok = out[b];
                    } else {
                        at::Tensor row = m->batch_logits_row(b);
                        tok = m->sample_token(row, j.opt.temperature, j.opt.top_k, j.opt.top_p);
                    }
                } catch (const std::exception& e) {
                    finish_(j, GenStatus::Failed,
                            "decode failed at step " + std::to_string(j.step) + ": " + e.what());
                    continue;
                }
                on_token_(j, tok);
            }
        }

        std::mutex mu_;
        std::condition_variable cv_;
        std::deque<std::shared_ptr<GenJob>> queue_;
        std::thread th_;
        bool stop_ = false;
        torch::io::GGUFModel* model_ = nullptr;   // только нить движка
        std::vector<char> used_;                  // занятые ячейки model_
    };

    bool batch_enabled_(torch::io::GGUFModel* m) const { return m && m->batch_slots() > 0; }

    // Генерация через движок. Ожидание: куски текста → emit; раз в 50 мс —
    // таймаут, остановка сервера, обрыв соединения (флаг отмены движку).
    // Возврат — только когда движок закончил задачу и освободил ячейку.
    GenStatus run_batched_(torch::io::GGUFModel* model, const std::vector<int32_t>& input_tokens,
                           const GenOptions& opt, const RequestCtx& ctx,
                           const std::function<bool(const std::string&)>& emit,
                           GenStats& st, std::string& err) {
        const int64_t cap = model->batch_ctx();
        st.prompt_tokens = static_cast<int>(input_tokens.size());
        if (input_tokens.empty()) {
            err = "empty prompt after tokenization";
            return GenStatus::BadRequest;
        }
        if (static_cast<int64_t>(input_tokens.size()) > cap) {
            err = "prompt too long: " + std::to_string(input_tokens.size()) +
                  " tokens exceed the context capacity of " + std::to_string(cap) + " tokens";
            return GenStatus::BadRequest;
        }
        GenStatus c0 = ctx.check(0);
        if (c0 != GenStatus::Ok) return c0;

        auto j = std::make_shared<GenJob>();
        j->model = model;
        j->prompt = input_tokens;
        j->opt = opt;
        j->streaming = static_cast<bool>(emit);
        engine_.submit(j);

        int64_t tick = 1;
        bool emit_failed = false;
        for (;;) {
            std::deque<std::string> pieces;
            bool done = false;
            {
                std::unique_lock<std::mutex> lk(j->mu);
                j->cv.wait_for(lk, std::chrono::milliseconds(50),
                               [&] { return j->done || !j->pieces.empty(); });
                pieces.swap(j->pieces);
                done = j->done;
            }
            if (!emit_failed) {
                for (const auto& p : pieces) {
                    if (emit && !emit(p)) {
                        emit_failed = true;
                        j->cancel.store(static_cast<int>(GenStatus::Cancelled) + 1);
                        engine_.wake();
                        break;
                    }
                }
            }
            if (done) break;
            if (!emit_failed && j->cancel.load() == 0) {
                GenStatus c = ctx.check(tick++);
                if (c != GenStatus::Ok) {
                    j->cancel.store(static_cast<int>(c) + 1);
                    engine_.wake();
                }
            }
        }
        if (emit_failed) return GenStatus::Cancelled;
        const int pt = st.prompt_tokens;
        st = j->st;
        st.prompt_tokens = pt;
        err = j->err;
        return j->status;
    }

    // Runs on the currently allocated KV cache. Memory safety: the prompt must
    // fit the KV capacity (checked here → BadRequest) and decoding stops with
    // done_reason "length" when the cache is full — nothing is ever written
    // past kv_cache.max_seq (the old loop wrote past it: heap overflow).
    // `emit` receives UTF-8-complete pieces; returning false = client gone.
    GenStatus run_generation_(torch::io::GGUFModel* model,
                              const std::vector<int32_t>& input_tokens,
                              const GenOptions& opt, const RequestCtx& ctx,
                              const std::function<bool(const std::string&)>& emit,
                              GenStats& st, std::string& err) {
        if (batch_enabled_(model)) return run_batched_(model, input_tokens, opt, ctx, emit, st, err);
        const int64_t cap = model->kv_cache.max_seq;
        st.prompt_tokens = static_cast<int>(input_tokens.size());
        if (input_tokens.empty()) {
            err = "empty prompt after tokenization";
            return GenStatus::BadRequest;
        }
        if (static_cast<int64_t>(input_tokens.size()) > cap) {
            err = "prompt too long: " + std::to_string(input_tokens.size()) +
                  " tokens exceed the context capacity of " + std::to_string(cap) + " tokens";
            return GenStatus::BadRequest;
        }

        model->kv_cache.reset();

        // Prefill. On CPU with quant weights, use the zero-alloc optimized
        // per-token forward (forward_decode_cpu) — same fast path as CLI
        // test_gguf_inference; it is checked for deadline/cancel every 8
        // tokens. The generic model->forward() runs a batched dense path.
        at::Tensor logits;
        auto t_prompt_start = std::chrono::high_resolution_clock::now();
        try {
#ifdef PT_USE_CUDA
            if (model->use_cuda_) {
                GenStatus s = ctx.check(0);
                if (s != GenStatus::Ok) return s;
                std::vector<int64_t> tokens_i64(input_tokens.begin(), input_tokens.end());
                logits = model->forward(tokens_i64, true);
            } else
#endif
            if (model->use_quant_gemv_) {
                int64_t i = 0;
                for (int32_t t : input_tokens) {
                    if ((i & 7) == 0) {
                        GenStatus s = ctx.check(i);
                        if (s != GenStatus::Ok) return s;
                    }
                    ++i;
                    logits = model->forward_decode_cpu(static_cast<int64_t>(t));
                }
            } else {
                GenStatus s = ctx.check(0);
                if (s != GenStatus::Ok) return s;
                std::vector<int64_t> tokens_i64(input_tokens.begin(), input_tokens.end());
                logits = model->forward(tokens_i64, true);
            }
        } catch (const std::exception& e) {
            std::cerr << "[Generate] ERROR in prefill forward(): " << e.what() << std::endl;
            err = std::string("prefill failed: ") + e.what();
            return GenStatus::Failed;
        }
        auto t_prompt_end = std::chrono::high_resolution_clock::now();
        st.prompt_ms = std::chrono::duration<double, std::milli>(t_prompt_end - t_prompt_start).count();

        // Decode tokens one by one
        auto t_eval_start = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> generated;
        Utf8Stream utf8;
        const int64_t vocab = static_cast<int64_t>(model->tokenizer.vocab.size());
        int64_t step = 0;
        try {
            for (; opt.max_tokens < 0 || step < opt.max_tokens; ++step) {
                GenStatus s = ctx.check(step);
                if (s != GenStatus::Ok) return s;

                int64_t last_pos = logits.size(0) - 1;
                at::Tensor last_logits = model->get_row(logits, last_pos);
                apply_repeat_penalty(last_logits.mutable_data_ptr<float>(),
                                     std::min<int64_t>(vocab, last_logits.numel()),
                                     generated, opt);

                int32_t next_token = model->sample_token(last_logits, opt.temperature,
                                                         opt.top_k, opt.top_p);

                // Check stop conditions
                if (!opt.ignore_eos &&
                    (next_token == model->tokenizer.eos_id || model->is_stop_token(next_token))) {
                    st.done_reason = "stop";
                    break;
                }

                generated.push_back(next_token);
                std::string piece = utf8.feed(model->tokenizer.decode_token(next_token));
                if (!piece.empty()) {
                    st.text += piece;
                    if (emit && !emit(piece)) return GenStatus::Cancelled;  // client gone
                }

                // Budget / capacity: the sampled token is emitted, but it is
                // only forwarded (written into the KV cache) when another
                // token will be sampled and the cache has room for it.
                if (opt.max_tokens >= 0 && step + 1 >= opt.max_tokens) {
                    st.done_reason = "length";
                    ++step;
                    break;
                }
                if (model->kv_cache.seq_len >= cap) {
                    st.done_reason = "length";
                    ++step;
                    break;
                }

                // Next forward pass
#ifdef PT_USE_CUDA
                if (model->use_cuda_) {
                    logits = model->forward_decode(static_cast<int64_t>(next_token));
                } else
#endif
                if (model->use_quant_gemv_) {
                    // Zero-allocation optimized CPU decode path
                    logits = model->forward_decode_cpu(static_cast<int64_t>(next_token));
                } else {
                    std::vector<int64_t> next_input = {static_cast<int64_t>(next_token)};
                    logits = model->forward(next_input, true);
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "[Generate] ERROR at decode step " << step << ": " << e.what() << std::endl;
            err = "decode failed at step " + std::to_string(step) + ": " + e.what();
            return GenStatus::Failed;
        }
        if (st.done_reason.empty()) st.done_reason = "length";  // num_predict == 0

        std::string tail = utf8.flush();
        if (!tail.empty()) {
            st.text += tail;
            if (emit && !emit(tail)) return GenStatus::Cancelled;
        }

        auto t_eval_end = std::chrono::high_resolution_clock::now();
        st.eval_ms = std::chrono::duration<double, std::milli>(t_eval_end - t_eval_start).count();
        st.eval_count = static_cast<int>(generated.size());
        return GenStatus::Ok;
    }

    // Ollama-style metrics. total_duration = whole request lifetime (queue
    // wait + load + prompt + eval); prompt tokens are NOT part of eval_*.
    std::string metrics_json_(const GenStats& st, const RequestCtx& ctx, double load_ms) const {
        double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - ctx.received_at).count();
        std::ostringstream m;
        m << ",\"done_reason\":\"" << st.done_reason << "\""
          << ",\"total_duration\":" << duration_ns_str(total_ms / 1000.0)
          << ",\"load_duration\":" << duration_ns_str(load_ms / 1000.0)
          << ",\"prompt_eval_count\":" << st.prompt_tokens
          << ",\"prompt_eval_duration\":" << duration_ns_str(st.prompt_ms / 1000.0)
          << ",\"eval_count\":" << st.eval_count
          << ",\"eval_duration\":" << duration_ns_str(st.eval_ms / 1000.0);
        return m.str();
    }

    // generate/chat completion: stream=true → NDJSON chunks + final record;
    // stream=false → a single application/json object.
    HttpResponse complete_(torch::io::GGUFModel* model, const std::string& model_name,
                           const std::string& prompt_text, bool chat, bool stream,
                           const GenOptions& opt, const RequestCtx& ctx,
                           StreamWriter& writer, double load_ms, bool split_think = false) {
        std::string created_at = iso8601_now();
        try {
            if (!batch_enabled_(model))   // у батча свои ячейки; кэш модели не трогать
            ensure_kv_capacity_(model, default_kv_capacity_(model));
        } catch (const std::exception& e) {
            std::cerr << "[Generate] ERROR: KV cache allocation failed: " << e.what() << std::endl;
            return fail_(GenStatus::Failed, std::string("KV cache alloc failed: ") + e.what(), writer);
        }

        std::vector<int32_t> input_tokens = model->tokenizer.encode(prompt_text, true);
        const std::string head = "{\"model\":\"" + json_escape(model_name) + "\"" +
                                 ",\"created_at\":\"" + created_at + "\"";
        // "think": true — размышления <think>…</think> отдельно (как Ollama 0.9+):
        // message.thinking у /api/chat, thinking у /api/generate
        auto content_json = [chat](const std::string& text, const std::string& thinking = std::string()) {
            const std::string th = thinking.empty() ? std::string()
                                                    : ",\"thinking\":\"" + json_escape(thinking) + "\"";
            if (chat) return ",\"message\":{\"role\":\"assistant\",\"content\":\"" +
                             json_escape(text) + "\"" + th + "}";
            return ",\"response\":\"" + json_escape(text) + "\"" + th;
        };
        promeserve::ThinkSplit splitter;
        std::function<bool(const std::string&)> emit;
        if (stream) {
            emit = [&](const std::string& piece) {
                if (!split_think) return writer.write(head + content_json(piece) + ",\"done\":false}\n");
                const auto r = splitter.feed(piece);
                if (r.first.empty() && r.second.empty()) return true;
                return writer.write(head + content_json(r.second, r.first) + ",\"done\":false}\n");
            };
        }

        GenStats st;
        std::string err;
        GenStatus s = run_generation_(model, input_tokens, opt, ctx, emit, st, err);
        if (s != GenStatus::Ok) return fail_(s, err, writer);

        std::string final_text, final_think;
        if (!stream) {
            if (split_think) std::tie(final_think, final_text) = promeserve::ThinkSplit::split(st.text);
            else final_text = st.text;
        } else if (split_think) {
            const auto r = splitter.flush();
            if (!r.first.empty() || !r.second.empty())
                writer.write(head + content_json(r.second, r.first) + ",\"done\":false}\n");
        }
        std::string final_rec = head + content_json(final_text, final_think) +
                                ",\"done\":true" + metrics_json_(st, ctx, load_ms) + "}";
        double tok_per_sec = (st.eval_ms > 0) ? (st.eval_count / (st.eval_ms / 1000.0)) : 0;
        std::cout << (chat ? "[Chat] " : "[Generate] ") << st.eval_count << " tokens, "
                  << tok_per_sec << " tok/s" << std::endl;

        if (stream) {
            writer.write(final_rec + "\n");
            writer.finish();
            HttpResponse r;
            r.set_ndjson_streaming();
            return r;
        }
        HttpResponse r;
        r.set_json(final_rec);
        return r;
    }

    // ========================================================================
    // OpenAI-совместимый API: GET /v1/models, POST /v1/chat/completions,
    // POST /v1/completions.
    // ========================================================================
    // Та же генерация, что у /api/chat (батч, таймауты, отмена). Параметры
    // OpenAI: max_tokens | max_completion_tokens (нет — до конца контекста),
    // temperature (1.0), top_p (1.0), stream (SSE, в конце «data: [DONE]»),
    // stream_options.include_usage. Расширения vLLM: top_k, repetition_penalty,
    // ignore_eos, chat_template_kwargs.enable_thinking (false — без размышлений;
    // так же think=false). Штрафа повторов в OpenAI нет — по умолчанию выключен.
    // Не поддержаны: stop, n > 1, logprobs, tools (для инструментов — /api/chat).
    HttpResponse handle_openai_models(const HttpRequest&) {
        auto list = models_.list_models();
        const long long created = static_cast<long long>(std::time(nullptr));
        std::ostringstream o;
        o << "{\"object\":\"list\",\"data\":[";
        bool first = true;
        for (auto& m : list) {
            if (!first) o << ",";
            first = false;
            o << "{\"id\":\"" << json_escape(m.name) << "\",\"object\":\"model\",\"created\":" << created
              << ",\"owned_by\":\"promeserve\"}";
        }
        o << "]}";
        HttpResponse r;
        r.set_json(o.str());
        return r;
    }

    // content как массив частей [{"type":"text","text":...}] → одна строка.
    static json::JsonValue oai_messages_(const json::JsonValue& msgs) {
        json::JsonValue out = msgs;
        for (auto& m : out.arr) {
            if (!m.is_object()) continue;
            auto it = m.obj.find("content");
            if (it == m.obj.end() || !it->second.is_array()) continue;
            std::string t;
            for (const auto& part : it->second.arr)
                if (part["type"].as_string() == "text") t += part["text"].as_string();
            json::JsonValue v;
            v.type = json::JsonValue::STRING;
            v.str_val = t;
            it->second = v;
        }
        return out;
    }

    static HttpResponse oai_error_(int status, const std::string& msg,
                                   const char* type = "invalid_request_error") {
        HttpResponse r = json_error_response(status, "{\"error\":{\"message\":\"" + json_escape(msg) +
                                                         "\",\"type\":\"" + type + "\",\"code\":null}}");
        if (status == 503) r.headers["Retry-After"] = "1";
        return r;
    }

    HttpResponse oai_fail_(GenStatus s, const std::string& detail, StreamWriter& writer) {
        int status = 500;
        std::string msg = detail.empty() ? std::string("internal error") : detail;
        const char* type = "server_error";
        switch (s) {
            case GenStatus::QueueTimeout:
                status = 503;
                msg = "server busy: no generation slot within timeout (" + std::to_string(server_timeout_ms_) + " ms)";
                break;
            case GenStatus::Timeout: status = 504; msg = "timeout"; break;
            case GenStatus::ShuttingDown: status = 503; msg = "server shutting down"; break;
            case GenStatus::Cancelled: status = 400; msg = "client disconnected"; type = "invalid_request_error"; break;
            case GenStatus::BadRequest: status = 400; msg = detail; type = "invalid_request_error"; break;
            default: break;
        }
        if (writer.started()) {
            if (!writer.is_closed()) {
                writer.write("data: {\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + type +
                             "\",\"code\":null}}\n\ndata: [DONE]\n\n");
                writer.finish();
            }
            HttpResponse r;
            r.set_ndjson_streaming();
            return r;
        }
        return oai_error_(status, msg, type);
    }

    HttpResponse handle_openai(const HttpRequest& req, StreamWriter& writer, bool chat) {
        json::JsonValue body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception& e) {
            return oai_error_(400, std::string("invalid JSON body: ") + e.what());
        }
        const std::string model_name = body.has("model") ? body["model"].as_string() : std::string();
        if (model_name.empty()) return oai_error_(400, "model is required");
        if (chat && (!body.has("messages") || !body["messages"].is_array()))
            return oai_error_(400, "messages array is required");
        if (!chat && !body.has("prompt")) return oai_error_(400, "prompt is required");
        if (chat && body.has("tools")) return oai_error_(400, "tools are not supported on /v1; use /api/chat");
        if (body.has("n") && body["n"].as_number(1) != 1) return oai_error_(400, "only n = 1 is supported");

        GenOptions opt;
        opt.max_tokens = -1;
        opt.temperature = 1.0f;
        opt.top_k = -1;
        opt.top_p = 1.0f;
        opt.repeat_penalty = 1.0f;
        if (body.has("max_completion_tokens"))
            opt.max_tokens = clamp_to_int(body["max_completion_tokens"].as_number(-1), -1, 1 << 30);
        else if (body.has("max_tokens"))
            opt.max_tokens = clamp_to_int(body["max_tokens"].as_number(-1), -1, 1 << 30);
        if (body.has("temperature")) opt.temperature = static_cast<float>(body["temperature"].as_number(1.0));
        if (body.has("top_p")) opt.top_p = static_cast<float>(body["top_p"].as_number(1.0));
        if (body.has("top_k")) opt.top_k = clamp_to_int(body["top_k"].as_number(-1), -1, 1 << 30);
        if (body.has("repetition_penalty"))
            opt.repeat_penalty = static_cast<float>(body["repetition_penalty"].as_number(1.0));
        if (body.has("ignore_eos")) opt.ignore_eos = body["ignore_eos"].as_bool(false);
        bool no_think = false;
        if (body.has("chat_template_kwargs") && body["chat_template_kwargs"].has("enable_thinking"))
            no_think = !body["chat_template_kwargs"]["enable_thinking"].as_bool(true);
        if (body.has("think")) no_think = !body["think"].as_bool(true);
        const bool stream = body.has("stream") && body["stream"].as_bool(false);
        const bool include_usage = stream && body.has("stream_options") &&
                                   body["stream_options"].has("include_usage") &&
                                   body["stream_options"]["include_usage"].as_bool(false);

        RequestCtx ctx = make_ctx_(req, writer);
        GenGuard guard;
        double load_ms = 0.0;
        HttpResponse load_err;
        GenStatus ls = GenStatus::Ok;
        auto model = acquire_generation_(model_name, ctx, guard, load_ms, load_err, ls);
        if (!model) {
            if (ls != GenStatus::Ok) return oai_fail_(ls, "", writer);
            std::string m = load_err.body;
            try {
                m = json::parse(load_err.body)["error"].as_string();
            } catch (...) {
            }
            return oai_error_(load_err.status, m, load_err.status == 404 ? "invalid_request_error" : "server_error");
        }
        ctx.start_generation_clock();

        const std::string prompt =
            chat ? format_chat_messages(oai_messages_(body["messages"]), model_name, model->config.architecture,
                                        chat_dialect_(model.get()), no_think)
                 : body["prompt"].as_string();
        if (!batch_enabled_(model.get())) {
            try {
                ensure_kv_capacity_(model.get(), default_kv_capacity_(model.get()));
            } catch (const std::exception& e) {
                return oai_fail_(GenStatus::Failed, std::string("KV cache alloc failed: ") + e.what(), writer);
            }
        }
        std::vector<int32_t> tokens = model->tokenizer.encode(prompt, true);

        static std::atomic<uint64_t> seq{0};
        char idbuf[48];
        std::snprintf(idbuf, sizeof(idbuf), "%s-%llx%04llx", chat ? "chatcmpl" : "cmpl",
                      static_cast<unsigned long long>(std::time(nullptr)),
                      static_cast<unsigned long long>(seq.fetch_add(1) & 0xFFFF));
        const std::string id = idbuf;
        const std::string created = std::to_string(static_cast<long long>(std::time(nullptr)));
        const std::string head = "{\"id\":\"" + id + "\",\"object\":\"" +
                                 (chat ? std::string(stream ? "chat.completion.chunk" : "chat.completion")
                                       : std::string("text_completion")) +
                                 "\",\"created\":" + created + ",\"model\":\"" + json_escape(model_name) + "\"";
        // чат: размышления <think>…</think> — в reasoning_content (как vLLM с
        // разборщиком размышлений), в content — только ответ
        auto choice = [chat](const std::string& text, const char* finish, bool first_chunk, bool delta,
                             const std::string& reasoning = std::string()) {
            std::string c = "{\"index\":0,";
            if (chat) {
                c += delta ? "\"delta\":{" : "\"message\":{";
                if (first_chunk || !delta) c += "\"role\":\"assistant\",";
                if (!reasoning.empty()) c += "\"reasoning_content\":\"" + json_escape(reasoning) + "\",";
                c += "\"content\":\"" + json_escape(text) + "\"}";
            } else {
                c += "\"text\":\"" + json_escape(text) + "\",\"logprobs\":null";
            }
            c += std::string(",\"finish_reason\":") + (finish ? std::string("\"") + finish + "\"" : std::string("null"));
            return c + "}";
        };

        std::function<bool(const std::string&)> emit;
        bool first_chunk = true;
        promeserve::ThinkSplit splitter;
        if (stream) {
            writer.set_header("Content-Type", "text/event-stream");
            writer.set_header("Cache-Control", "no-cache");
            emit = [&](const std::string& piece) {
                std::string co = piece, re;
                if (chat) {
                    std::tie(re, co) = splitter.feed(piece);
                    if (re.empty() && co.empty()) return true;
                }
                const bool ok = writer.write("data: " + head + ",\"choices\":[" +
                                             choice(co, nullptr, first_chunk, true, re) + "]}\n\n");
                first_chunk = false;
                return ok;
            };
        }

        GenStats st;
        std::string err;
        GenStatus s = run_generation_(model.get(), tokens, opt, ctx, emit, st, err);
        if (s != GenStatus::Ok) return oai_fail_(s, err, writer);
        const char* finish = st.done_reason == "stop" ? "stop" : "length";
        const std::string usage = "\"usage\":{\"prompt_tokens\":" + std::to_string(st.prompt_tokens) +
                                  ",\"completion_tokens\":" + std::to_string(st.eval_count) +
                                  ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.eval_count) + "}";
        std::cout << "[OpenAI] " << st.eval_count << " tokens, "
                  << (st.eval_ms > 0 ? st.eval_count / (st.eval_ms / 1000.0) : 0.0) << " tok/s" << std::endl;
        if (stream) {
            if (chat) {
                const auto r = splitter.flush();
                if (!r.first.empty() || !r.second.empty()) {
                    writer.write("data: " + head + ",\"choices\":[" +
                                 choice(r.second, nullptr, first_chunk, true, r.first) + "]}\n\n");
                    first_chunk = false;
                }
            }
            writer.write("data: " + head + ",\"choices\":[" + choice("", finish, first_chunk, true) + "]}\n\n");
            if (include_usage) writer.write("data: " + head + ",\"choices\":[]," + usage + "}\n\n");
            writer.write("data: [DONE]\n\n");
            writer.finish();
            HttpResponse r;
            r.set_ndjson_streaming();
            return r;
        }
        HttpResponse r;
        std::string text = st.text, reasoning;
        if (chat) std::tie(reasoning, text) = promeserve::ThinkSplit::split(st.text);
        r.set_json(head + ",\"choices\":[" + choice(text, finish, true, false, reasoning) + "]," + usage + "}");
        return r;
    }

    // ========================================================================
    // Format chat messages into a prompt string
    // ========================================================================

    // ========================================================================
    // Tool-call loop (Item 11). Client передаёт `tools`, server делает
    // multi-step orchestration: parse <tool_call> в выводе, execute,
    // append <tool_response>, повторить max_tool_iter() итераций.
    //
    // A15: generation runs through the same bounded core as /api/chat
    // (deadline incl. prefill and every iteration, cancellation, KV capacity
    // check, no generated text dumped to the server log) instead of the
    // blocking GGUFModel::generate() that ignored --timeout-ms and wrote past
    // the KV cache on long tool transcripts.
    // ========================================================================
    HttpResponse handle_chat_with_tools(torch::io::GGUFModel* model,
                                        const std::string& model_name,
                                        const std::string& base_prompt,
                                        const GenOptions& opt, bool stream,
                                        const RequestCtx& ctx, StreamWriter& writer,
                                        double load_ms) {
        std::string created_at = iso8601_now();

        // Используем shared registry — built-ins + MCP tools уже зарегистрированы.
        // Создание fresh registry для каждого request'а добавило бы оверхед на
        // re-register builtins, и потеряло бы MCP-tools.
        ToolRegistry& registry = *shared_tool_registry_;

        // Inject tools description в system prompt:
        // build a fresh prompt с тем же arch chat-template, но первым
        // сообщением — system-prompt с описанием доступных tools.
        std::string arch = model->config.architecture;
        std::string system_text = format_system_prompt_with_tools("", registry);
        std::string sys_block;
        if (arch == "qwen3") {
            sys_block = "<|im_start|>system\n" + system_text + "<|im_end|>\n";
        } else if (arch == "llama") {
            sys_block = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                       + system_text + "<|eot_id|>";
        } else if (arch == "gemma3" || arch == "gemma2") {
            // Gemma не имеет system role; ставим как user prefix
            sys_block = "<start_of_turn>user\n[System: " + system_text + "]\n<end_of_turn>\n";
        }

        // base_prompt уже включает <|im_start|>user...<|im_end|>...<|im_start|>assistant\n
        // Префиксуем sys_block. Если model_name "llama" — base_prompt тоже
        // начинается с begin_of_text, удаляем дубль.
        std::string prompt = sys_block + base_prompt;
        if (arch == "llama") {
            // base_prompt начинается с <|begin_of_text|>; удаляем второй вхождение.
            const std::string bot = "<|begin_of_text|>";
            size_t first = prompt.find(bot);
            if (first != std::string::npos) {
                size_t second = prompt.find(bot, first + bot.size());
                if (second != std::string::npos) {
                    prompt.erase(second, bot.size());
                }
            }
        }

        const int max_iters = max_tool_iter();
        std::string final_text;
        std::string tool_log;  // accumulated tool exchanges for client visibility
        GenStats total;
        total.done_reason = "stop";

        for (int it = 0; it < max_iters; ++it) {
            GenStatus cs = ctx.check(0);
            if (cs != GenStatus::Ok) return fail_(cs, "", writer);

            // KV: grow with the transcript (up to context_length); a prompt
            // that does not fit is a clean 400, never an overflow.
            std::vector<int32_t> toks = model->tokenizer.encode(prompt, true);
            int64_t need = static_cast<int64_t>(toks.size()) +
                           (opt.max_tokens > 0 ? opt.max_tokens : 256) + 1;
            int64_t want = std::max<int64_t>(default_kv_capacity_(model), need);
            if (model->config.context_length > 0)
                want = std::min<int64_t>(want, model->config.context_length);
            try {
                if (!batch_enabled_(model))
                ensure_kv_capacity_(model, want);
            } catch (const std::exception& e) {
                return fail_(GenStatus::Failed, std::string("KV cache alloc failed: ") + e.what(),
                             writer);
            }

            GenStats st;
            std::string err;
            GenStatus s = run_generation_(model, toks, opt, ctx, nullptr, st, err);
            if (s != GenStatus::Ok) return fail_(s, err, writer);
            total.prompt_tokens += st.prompt_tokens;
            total.prompt_ms += st.prompt_ms;
            total.eval_count += st.eval_count;
            total.eval_ms += st.eval_ms;
            total.done_reason = st.done_reason;
            std::cout << "[Tools] iter " << it << ": " << st.eval_count << " tokens" << std::endl;

            const std::string& response = st.text;
            // Detect all <tool_call> blocks (parallel calls supported).
            auto calls = detect_all_tool_calls(response);
            if (calls.empty()) {
                // No tool call — финальный ответ модели.
                final_text = response;
                break;
            }

            // Если любой из tools — external (client-supplied), агент loop
            // не может его исполнить локально. Отдаём partial response + tool
            // call наружу и завершаем цикл.
            bool any_external = false;
            for (auto& c : calls) {
                if (registry.is_external(c.name)) { any_external = true; break; }
            }
            if (any_external) {
                final_text = response;  // отдаём как есть
                tool_log += "[iter " + std::to_string(it) + "] external tool — returning\n";
                break;
            }

            cs = ctx.check(0);
            if (cs != GenStatus::Ok) return fail_(cs, "", writer);

            // Parallel execute (max 4 in flight).
            auto results = parallel_execute(registry, calls, 4);

            // Tool execution itself is bounded by each tool's own timeout; the
            // request deadline is re-checked right after it.
            cs = ctx.check(0);
            if (cs != GenStatus::Ok) return fail_(cs, "", writer);

            // Текст до первого tool_call'а — это natural-language "комментарий"
            // модели; сохраняем как часть assistant turn.
            std::string tool_text = response.substr(0, calls.back().end_pos);

            // Лог
            for (size_t i = 0; i < calls.size(); i++) {
                tool_log += "[iter " + std::to_string(it) + "][" + std::to_string(i) + "] "
                          + results[i].name + " args=" + results[i].args_json
                          + " (" + std::to_string(static_cast<int>(results[i].duration_ms)) + "ms)"
                          + " result=" + results[i].result_json.substr(0, 200) + "\n";
            }

            // Сшиваем tool_response блок. Параллельные результаты — отдаём
            // как несколько подряд <tool_response> блоков в одном tool-turn.
            auto build_tool_responses = [&](const std::string& opener,
                                            const std::string& closer) {
                std::string out;
                for (auto& r : results) {
                    out += opener + r.result_json + closer;
                }
                return out;
            };

            std::string tool_response_block;
            if (arch == "qwen3") {
                tool_response_block = tool_text + "<|im_end|>\n"
                                    + "<|im_start|>tool\n"
                                    + build_tool_responses("<tool_response>\n", "\n</tool_response>\n")
                                    + "<|im_end|>\n"
                                    + "<|im_start|>assistant\n";
            } else if (arch == "llama") {
                tool_response_block = tool_text + "<|eot_id|>"
                                    + "<|start_header_id|>tool<|end_header_id|>\n\n"
                                    + build_tool_responses("<tool_response>\n", "\n</tool_response>")
                                    + "<|eot_id|>"
                                    + "<|start_header_id|>assistant<|end_header_id|>\n\n";
            } else {
                tool_response_block = tool_text + "\n"
                                    + build_tool_responses("<tool_response>", "</tool_response>\n");
            }
            prompt += tool_response_block;
        }

        // Single-shot final response (один объект; при stream=true — одна
        // NDJSON-строка, как и раньше).
        std::string body_json = "{\"model\":\"" + json_escape(model_name) + "\""
            + ",\"created_at\":\"" + created_at + "\""
            + ",\"message\":{\"role\":\"assistant\",\"content\":\""
            + json_escape(final_text) + "\"}"
            + ",\"tool_log\":\"" + json_escape(tool_log) + "\""
            + ",\"done\":true" + metrics_json_(total, ctx, load_ms) + "}";
        if (stream) {
            writer.write(body_json + "\n");
            writer.finish();
            HttpResponse r;
            r.set_ndjson_streaming();
            return r;
        }
        HttpResponse r;
        r.set_json(body_json);
        return r;
    }

    // `arch` — architecture of the model that will actually run the prompt.
    // Chat dialect of a loaded model. The GGUF architecture alone is not enough:
    // Mistral and Llama 3 are both "llama", DeepSeek-R1-Distill-Qwen is "qwen2"
    // but has its own turn markers. The tokenizer's special tokens decide.
    static std::string chat_dialect_(const torch::io::GGUFModel* model) {
        const auto& a = model->config.architecture;
        const auto& t = model->tokenizer.token_to_id;
        auto has = [&](const char* tok) { return t.count(tok) != 0; };
        if (has("<\xef\xbd\x9c" "User\xef\xbd\x9c>")) return "deepseek";
        if (a == "qwen2" || a == "qwen3" || has("<|im_start|>")) return "chatml";
        if (a == "gemma3" || a == "gemma2") return "gemma";
        if (a == "phi3" || a == "phi2") return "phi3";
        if (has("<|start_header_id|>")) return "llama3";
        if (has("[INST]") || a == "llama") return "mistral";
        return "plain";
    }

    // Ollama /api/chat prompt. no_think = request field "think": false; for Qwen3 it
    // is the official enable_thinking=False form (an empty think block).
    std::string format_chat_messages(const json::JsonValue& messages, const std::string& model_name,
                                     std::string arch = std::string(),
                                     std::string dialect = std::string(), bool no_think = false) {
        if (dialect.empty()) {
            if (arch.empty()) {
                if (model_name.find("qwen") != std::string::npos) arch = "qwen3";
                else if (model_name.find("gemma") != std::string::npos) arch = "gemma3";
                else if (model_name.find("llama") != std::string::npos) arch = "llama";
            }
            dialect = (arch == "qwen2" || arch == "qwen3") ? "chatml"
                    : (arch == "gemma3" || arch == "gemma2") ? "gemma"
                    : (arch == "phi3") ? "phi3" : (arch == "llama") ? "llama3" : "plain";
        }

        std::string result, pending_system;
        if (dialect == "llama3") result = "<|begin_of_text|>";
        for (auto& msg : messages.arr) {
            std::string role = msg["role"].as_string();
            std::string content = msg["content"].as_string();
            if (dialect == "chatml") {
                result += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
            } else if (dialect == "gemma") {
                if (role == "system") pending_system += content + "\n\n";
                else if (role == "assistant") result += "<start_of_turn>model\n" + content + "<end_of_turn>\n";
                else { result += "<start_of_turn>user\n" + pending_system + content + "<end_of_turn>\n"; pending_system.clear(); }
            } else if (dialect == "llama3") {
                result += "<|start_header_id|>" + role + "<|end_header_id|>\n\n" + content + "<|eot_id|>";
            } else if (dialect == "phi3") {
                result += "<|" + role + "|>\n" + content + "<|end|>\n";
            } else if (dialect == "mistral") {
                if (role == "system") pending_system += content + "\n\n";
                else if (role == "assistant") result += " " + content + "</s>";
                else { result += "[INST] " + pending_system + content + " [/INST]"; pending_system.clear(); }
            } else if (dialect == "deepseek") {
                if (role == "system") result += content;
                else if (role == "assistant") result += "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>" + content + "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>";
                else result += "<\xef\xbd\x9c" "User\xef\xbd\x9c>" + content;
            } else {
                result += role + ": " + content + "\n";
            }
        }

        if (dialect == "chatml") {
            result += "<|im_start|>assistant\n";
            if (no_think) result += "<think>\n\n</think>\n\n";
        } else if (dialect == "gemma") {
            result += "<start_of_turn>model\n";
        } else if (dialect == "llama3") {
            result += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        } else if (dialect == "phi3") {
            result += "<|assistant|>\n";
        } else if (dialect == "mistral") {
            if (!pending_system.empty()) result += "[INST] " + pending_system + "[/INST]";
            result = "<s>" + result;
        } else if (dialect == "deepseek") {
            result += "<\xef\xbd\x9c" "Assistant\xef\xbd\x9c>";
            if (no_think) result += "<think>\n\n</think>\n\n";
        } else {
            result += "assistant: ";
        }
        return result;
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    ModelManager& models_;
    // Генерация: общая блокировка — батч одной модели, исключительная —
    // загрузка/смена модели и модели без батча (см. acquire_generation_).
    std::shared_timed_mutex gen_lock_;
    int server_timeout_ms_;            // Per-request timeout (ms); 0 = none
    const std::atomic<bool>* stopping_ = nullptr;  // HttpServer shutdown flag

    // Shared tool registry — built-in tools + MCP-bridged tools (mcp__*).
    std::shared_ptr<ToolRegistry> shared_tool_registry_;
    // shared_ptr: the detached MCP init thread co-owns the manager (and the
    // manager co-owns the registry), so ApiHandlers can be destroyed while
    // start_all() is still running.
    std::shared_ptr<MCPManager> mcp_manager_;
    BatchEngine engine_;   // последним: останавливается первым
};

}  // namespace promeserve
