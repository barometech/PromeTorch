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

inline std::string json_escape(const std::string& s) {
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
// API Handlers
// ============================================================================

class ApiHandlers {
public:
    ApiHandlers(ModelManager& models)
        : models_(models),
          server_timeout_ms_(60000),
          shared_tool_registry_(std::make_shared<ToolRegistry>()),
          mcp_manager_(std::make_unique<MCPManager>(*shared_tool_registry_)) {
        // Поднять MCP-сервера из ~/.promeserve/mcp.json в фоне — не блокировать
        // startup. Любой fail в одном сервере — изолирован.
        std::thread([this]() {
            try {
                mcp_manager_->start_all();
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
    HttpResponse handle_generate(const HttpRequest& req, StreamWriter& writer) {
#ifdef PT_DEBUG_HTTP
        std::cerr << "[Generate] Request body (" << req.body.size() << " bytes): "
                  << req.body.substr(0, 200) << std::endl;
#endif
        auto body = json::parse(req.body);
        std::string model_name = body["model"].as_string();
        std::string prompt = body["prompt"].as_string();
        bool stream = body.has("stream") ? body["stream"].as_bool(true) : true;
#ifdef PT_DEBUG_HTTP
        std::cerr << "[Generate] Parsed: model=\"" << model_name
                  << "\" prompt=\"" << prompt.substr(0, 80)
                  << "\" stream=" << stream << std::endl;
#endif

        // Generation parameters (Ollama-compatible)
        int max_tokens = 128;
        float temperature = 0.7f;
        int top_k = 40;
        float top_p = 0.9f;
        float repeat_penalty = 1.05f;

        if (body.has("options")) {
            auto& opts = body["options"];
            if (opts.has("num_predict")) max_tokens = opts["num_predict"].as_int(128);
            if (opts.has("temperature")) temperature = static_cast<float>(opts["temperature"].as_number(0.7));
            if (opts.has("top_k")) top_k = opts["top_k"].as_int(40);
            if (opts.has("top_p")) top_p = static_cast<float>(opts["top_p"].as_number(0.9));
            if (opts.has("repeat_penalty")) repeat_penalty = static_cast<float>(opts["repeat_penalty"].as_number(1.05));
        }

        // NOTE: Server already sent 200 + streaming headers before calling us.
        // All responses must go through writer as NDJSON chunks.
        HttpResponse resp;
        resp.status = 200;
        resp.set_ndjson_streaming();

        if (model_name.empty()) {
            writer.write("{\"error\":\"model name required\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

        // Lock FIRST, then ensure the model UNDER the lock. Otherwise a
        // concurrent request for a different model can swap the loaded model
        // between ensure_model_loaded() and get_loaded_model() → generation
        // runs on the wrong model (model-select race).
        std::lock_guard<std::mutex> lock(generate_mutex_);

        // Load model if needed
        if (!ensure_model_loaded(model_name)) {
            std::cerr << "[Generate] ERROR: failed to load model: " << model_name << std::endl;
            writer.write("{\"error\":\"failed to load model: " + json_escape(model_name) + "\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

        auto t_total_start = std::chrono::high_resolution_clock::now();

        auto model = models_.get_loaded_model();
        if (!model) {
            std::cerr << "[Generate] ERROR: model pointer is null after load" << std::endl;
            writer.write("{\"error\":\"model not loaded\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

#ifdef PT_DEBUG_HTTP
        std::cerr << "[Generate] Model ready: " << model_name
                  << " use_cuda=" << model->use_cuda_
                  << " prompt=\"" << prompt.substr(0, 100) << "\"" << std::endl;
#endif

        // Auto-apply chat template if prompt doesn't already have one
        bool needs_template = (prompt.find("<|im_start|>") == std::string::npos &&
                               prompt.find("<s>") == std::string::npos &&
                               prompt.find("[INST]") == std::string::npos);

        try {
            generate_streaming(model.get(), model_name, prompt, needs_template,
                              max_tokens, temperature, top_k, top_p, repeat_penalty,
                              stream, writer, t_total_start);
        } catch (const std::exception& e) {
            std::cerr << "[Generate] ERROR: " << e.what() << std::endl;
            if (!writer.is_closed()) {
                writer.write("{\"error\":\"internal error: " + json_escape(e.what()) + "\",\"done\":true}\n");
                writer.finish();
            }
        } catch (...) {
            std::cerr << "[Generate] ERROR: unknown exception" << std::endl;
            if (!writer.is_closed()) {
                writer.write("{\"error\":\"internal error: unknown exception\",\"done\":true}\n");
                writer.finish();
            }
        }

        return resp;
    }

    // ========================================================================
    // POST /api/chat — chat completion (streaming NDJSON)
    // ========================================================================
    HttpResponse handle_chat(const HttpRequest& req, StreamWriter& writer) {
#ifdef PT_DEBUG_HTTP
        std::cerr << "[Chat] Request body (" << req.body.size() << " bytes): "
                  << req.body.substr(0, 200) << std::endl;
#endif
        auto body = json::parse(req.body);
        std::string model_name = body["model"].as_string();
        bool stream = body.has("stream") ? body["stream"].as_bool(true) : true;
#ifdef PT_DEBUG_HTTP
        std::cerr << "[Chat] Parsed: model=\"" << model_name
                  << "\" stream=" << stream << std::endl;
#endif

        // SECURITY (A14-008): tools[] включает серверное исполнение builtin-
        // инструментов (bash_safe/git/fetch_url/...). Этот путь — исполняющая
        // трастовая граница, как /api/mcp/call, поэтому cross-origin (браузер)
        // и non-loopback Host тут запрещены (prompt-injection из вкладки не
        // должен гонять builtins). Обычный чат (без tools[]) не затронут.
        // Стрим уже отправил 200-заголовки, поэтому отказ отдаём NDJSON-чанком.
        const bool tools_mode_early = body.has("tools") && body["tools"].is_array();
        if (tools_mode_early && request_is_nonlocal_(req)) {
            writer.write("{\"error\":\"cross-origin/non-loopback tool execution denied\","
                         "\"done\":true}\n");
            writer.finish();
            HttpResponse deny; deny.status = 200; deny.set_ndjson_streaming();
            return deny;
        }

        // Parse messages array
        std::string formatted_prompt;
        if (body.has("messages") && body["messages"].is_array()) {
            formatted_prompt = format_chat_messages(body["messages"], model_name);
        }

        // Generation parameters
        int max_tokens = 128;
        float temperature = 0.7f;
        int top_k = 40;
        float top_p = 0.9f;
        float repeat_penalty = 1.05f;

        if (body.has("options")) {
            auto& opts = body["options"];
            if (opts.has("num_predict")) max_tokens = opts["num_predict"].as_int(128);
            if (opts.has("temperature")) temperature = static_cast<float>(opts["temperature"].as_number(0.7));
            if (opts.has("top_k")) top_k = opts["top_k"].as_int(40);
            if (opts.has("top_p")) top_p = static_cast<float>(opts["top_p"].as_number(0.9));
            if (opts.has("repeat_penalty")) repeat_penalty = static_cast<float>(opts["repeat_penalty"].as_number(1.05));
        }

        HttpResponse resp;
        resp.status = 200;
        resp.set_ndjson_streaming();

        if (model_name.empty()) {
            writer.write("{\"error\":\"model name required\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

        if (formatted_prompt.empty()) {
            writer.write("{\"error\":\"messages array required\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

        // Lock FIRST, then ensure the model UNDER the lock (model-select race:
        // a concurrent request for a different model must not swap it between
        // ensure_model_loaded() and get_loaded_model()).
        std::lock_guard<std::mutex> lock(generate_mutex_);

        // Load model if needed
        if (!ensure_model_loaded(model_name)) {
            std::cerr << "[Chat] ERROR: failed to load model: " << model_name << std::endl;
            writer.write("{\"error\":\"failed to load model: " + json_escape(model_name) + "\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

        auto t_total_start = std::chrono::high_resolution_clock::now();

        auto model = models_.get_loaded_model();
        if (!model) {
            std::cerr << "[Chat] ERROR: model pointer is null after load" << std::endl;
            writer.write("{\"error\":\"model not loaded\",\"done\":true}\n");
            writer.finish();
            return resp;
        }

#ifdef PT_DEBUG_HTTP
        std::cerr << "[Chat] Model ready: " << model_name
                  << " use_cuda=" << model->use_cuda_
                  << " prompt_len=" << formatted_prompt.size() << std::endl;
#endif

        // BUG-12 / Item 11: tool-call loop. Если client передал `tools`
        // массив, переключаемся на tool-orchestration path. Loop:
        //   1) добавить format_system_prompt_with_tools() в prompt
        //   2) generate non-streaming до tool_call или EOS
        //   3) если tool_call — execute, append <tool_response>, повтор
        //   4) max 5 iterations, потом отдать final response
        //
        // Tools — array of {"name":"...","description":"...","parameters":...}
        // OR пустой [] (тогда используются built-in tools).
        const bool tools_mode = body.has("tools") && body["tools"].is_array();
        if (tools_mode) {
            try {
                handle_chat_with_tools(model.get(), model_name, body, formatted_prompt,
                                       max_tokens, temperature, top_k, top_p,
                                       repeat_penalty, writer, t_total_start);
            } catch (const std::exception& e) {
                std::cerr << "[Tools] ERROR: " << e.what() << std::endl;
                if (!writer.is_closed()) {
                    writer.write("{\"error\":\"tool-loop error: " + json_escape(e.what())
                                 + "\",\"done\":true}\n");
                    writer.finish();
                }
            }
            return resp;
        }

        // For chat, the prompt is already formatted with chat template
        try {
            generate_streaming_chat(model.get(), model_name, formatted_prompt,
                                   max_tokens, temperature, top_k, top_p, repeat_penalty,
                                   stream, writer, t_total_start);
        } catch (const std::exception& e) {
            std::cerr << "[Chat] ERROR: " << e.what() << std::endl;
            if (!writer.is_closed()) {
                writer.write("{\"error\":\"internal error: " + json_escape(e.what()) + "\",\"done\":true}\n");
                writer.finish();
            }
        } catch (...) {
            std::cerr << "[Chat] ERROR: unknown exception" << std::endl;
            if (!writer.is_closed()) {
                writer.write("{\"error\":\"internal error: unknown exception\",\"done\":true}\n");
                writer.finish();
            }
        }

        return resp;
    }

    // ========================================================================
    // Streaming generation core
    // ========================================================================

    void generate_streaming(torch::io::GGUFModel* model, const std::string& model_name,
                           const std::string& prompt, bool apply_template,
                           int max_tokens, float temperature, int top_k, float top_p,
                           float repeat_penalty, bool stream,
                           StreamWriter& writer,
                           std::chrono::high_resolution_clock::time_point t_total_start) {

        std::string created_at = iso8601_now();

#ifdef PT_DEBUG_HTTP
        std::cerr << "[Generate] START model=" << model_name
                  << " use_cuda=" << model->use_cuda_
                  << " prompt_len=" << prompt.size()
                  << " max_tokens=" << max_tokens
                  << " temp=" << temperature
                  << " stream=" << stream << std::endl;
#endif

        // Reset KV cache
        model->kv_cache.reset();
        int64_t kv_dim = model->config.num_kv_heads * model->config.head_dim;
        // Fixed KV cache size to avoid reallocation (which invalidates CUDA Graph)
        int64_t max_total_seq = 4096;
        if (max_total_seq > model->config.context_length)
            max_total_seq = model->config.context_length;

        if (!model->kv_cache.allocated || model->kv_cache.max_seq < max_total_seq) {
            // Invalidate CUDA Graph — KV cache pointers will change
            model->invalidate_graph();
            try {
                model->kv_cache.allocate(model->config.num_layers, max_total_seq, kv_dim,
                                         model->use_cuda_);
            } catch (const std::exception& e) {
                std::cerr << "[Generate] ERROR: KV cache allocation failed: " << e.what() << std::endl;
                std::string err = "{\"model\":\"" + json_escape(model_name) + "\""
                    + ",\"created_at\":\"" + created_at + "\""
                    + ",\"response\":\"\",\"done\":true"
                    + ",\"done_reason\":\"error: KV cache alloc failed: " + json_escape(e.what()) + "\"}\n";
                writer.write(err);
                writer.finish();
                return;
            }
        }

        // Encode prompt
        std::string actual_prompt = apply_template ? model->apply_chat_template(prompt) : prompt;
        auto input_tokens = model->tokenizer.encode(actual_prompt, true);
        int prompt_tokens = static_cast<int>(input_tokens.size());

        if (input_tokens.empty()) {
            std::string err = "{\"model\":\"" + json_escape(model_name) + "\""
                + ",\"created_at\":\"" + created_at + "\""
                + ",\"response\":\"\",\"done\":true"
                + ",\"done_reason\":\"error: empty prompt after tokenization\"}\n";
            writer.write(err);
            writer.finish();
            return;
        }

        // Prefill. On CPU with quant weights, use the zero-alloc optimized
        // per-token forward (forward_decode_cpu) — same fast path as CLI
        // test_gguf_inference. The generic model->forward() runs a slow
        // dense-tensor path that's ~20× slower on quantized models.
        at::Tensor logits;
        auto t_prompt_start = std::chrono::high_resolution_clock::now();
        try {
#ifdef PT_USE_CUDA
            if (model->use_cuda_) {
                std::vector<int64_t> tokens_i64(input_tokens.begin(), input_tokens.end());
                logits = model->forward(tokens_i64, true);
            } else
#endif
            if (model->use_quant_gemv_) {
                for (int t : input_tokens) {
                    logits = model->forward_decode_cpu(static_cast<int64_t>(t));
                }
            } else {
                std::vector<int64_t> tokens_i64(input_tokens.begin(), input_tokens.end());
                logits = model->forward(tokens_i64, true);
            }
        } catch (const std::exception& e) {
            std::cerr << "[Generate] ERROR in prefill forward(): " << e.what() << std::endl;
            std::string err = "{\"model\":\"" + json_escape(model_name) + "\""
                + ",\"created_at\":\"" + created_at + "\""
                + ",\"response\":\"\",\"done\":true"
                + ",\"done_reason\":\"error: prefill failed: " + json_escape(e.what()) + "\"}\n";
            writer.write(err);
            writer.finish();
            return;
        }
        auto t_prompt_end = std::chrono::high_resolution_clock::now();

        double prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prompt_end - t_prompt_start).count();

        // Decode tokens one by one
        auto t_eval_start = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> generated;
        std::string full_response;

        const int timeout_ms_local = server_timeout_ms_;
        bool timed_out = false;
        for (int step = 0; step < max_tokens; ++step) {
            // Request timeout check — cheap, once per decode step
            if (timeout_ms_local > 0) {
                auto now = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration<double, std::milli>(now - t_total_start).count();
                if (elapsed_ms > timeout_ms_local) {
                    writer.write("{\"error\":\"timeout\",\"done\":true}\n");
                    timed_out = true;
                    break;
                }
            }

            try {
                int64_t last_pos = logits.size(0) - 1;
                at::Tensor last_logits = model->get_row(logits, last_pos);

                // Apply repetition penalty on CPU
                if (repeat_penalty > 1.0f && !generated.empty()) {
                    float* logit_data = last_logits.mutable_data_ptr<float>();
                    for (int32_t prev : generated) {
                        if (prev >= 0 && prev < static_cast<int32_t>(model->tokenizer.vocab.size())) {
                            if (logit_data[prev] > 0) logit_data[prev] /= repeat_penalty;
                            else logit_data[prev] *= repeat_penalty;
                        }
                    }
                }

                int32_t next_token = model->sample_token(last_logits, temperature, top_k, top_p);

                // Check stop conditions
                if (next_token == model->tokenizer.eos_id || model->is_stop_token(next_token)) {
                    break;
                }

                generated.push_back(next_token);
                std::string token_str = model->tokenizer.decode_token(next_token);
                full_response += token_str;

                // Stream this token
                if (stream) {
                    std::ostringstream chunk;
                    chunk << "{\"model\":\"" << json_escape(model_name) << "\""
                          << ",\"created_at\":\"" << created_at << "\""
                          << ",\"response\":\"" << json_escape(token_str) << "\""
                          << ",\"done\":false}\n";
                    if (!writer.write(chunk.str())) {
                        return;  // Client gone, stop generating
                    }
                }

                // Next forward pass
#ifdef PT_USE_CUDA
                if (model->use_cuda_) {
                    logits = model->forward_decode(static_cast<int64_t>(next_token));
                } else
#endif
                if (model->use_quant_gemv_) {
                    // Zero-allocation optimized CPU decode path (13.5 tok/s)
                    logits = model->forward_decode_cpu(static_cast<int64_t>(next_token));
                } else {
                    std::vector<int64_t> next_input = {static_cast<int64_t>(next_token)};
                    logits = model->forward(next_input, true);
                }
            } catch (const std::exception& e) {
                std::cerr << "[Generate] ERROR at decode step " << step << ": " << e.what() << std::endl;
                // Send error in stream and break
                std::string err_chunk = "{\"model\":\"" + json_escape(model_name) + "\""
                    + ",\"created_at\":\"" + created_at + "\""
                    + ",\"response\":\"\",\"done\":true"
                    + ",\"done_reason\":\"error: decode failed at step " + std::to_string(step)
                    + ": " + json_escape(e.what()) + "\"}\n";
                writer.write(err_chunk);
                writer.finish();
                return;
            }
        }
        if (timed_out) {
            writer.finish();
            return;
        }

        auto t_eval_end = std::chrono::high_resolution_clock::now();
        double eval_ms = std::chrono::duration<double, std::milli>(t_eval_end - t_eval_start).count();
        auto t_total_end = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();

        int eval_count = static_cast<int>(generated.size());

        // Send final response with stats
        std::ostringstream final_chunk;
        final_chunk << "{\"model\":\"" << json_escape(model_name) << "\""
                    << ",\"created_at\":\"" << created_at << "\"";

        if (stream) {
            final_chunk << ",\"response\":\"\"";
        } else {
            final_chunk << ",\"response\":\"" << json_escape(full_response) << "\"";
        }

        final_chunk << ",\"done\":true"
                    << ",\"total_duration\":" << duration_ns_str(total_ms / 1000.0)
                    << ",\"load_duration\":0"
                    << ",\"prompt_eval_count\":" << prompt_tokens
                    << ",\"prompt_eval_duration\":" << duration_ns_str(prompt_eval_ms / 1000.0)
                    << ",\"eval_count\":" << eval_count
                    << ",\"eval_duration\":" << duration_ns_str(eval_ms / 1000.0)
                    << "}\n";
        writer.write(final_chunk.str());
        writer.finish();

        double tok_per_sec = (eval_ms > 0) ? (eval_count / (eval_ms / 1000.0)) : 0;
        std::cout << "[Generate] " << eval_count << " tokens, "
                  << tok_per_sec << " tok/s" << std::endl;
    }

    // ========================================================================
    // Streaming chat generation (messages already formatted)
    // ========================================================================

    void generate_streaming_chat(torch::io::GGUFModel* model, const std::string& model_name,
                                const std::string& formatted_prompt,
                                int max_tokens, float temperature, int top_k, float top_p,
                                float repeat_penalty, bool stream,
                                StreamWriter& writer,
                                std::chrono::high_resolution_clock::time_point t_total_start) {

        std::string created_at = iso8601_now();

#ifdef PT_DEBUG_HTTP
        std::cerr << "[Chat] START model=" << model_name
                  << " use_cuda=" << model->use_cuda_
                  << " prompt_len=" << formatted_prompt.size()
                  << " max_tokens=" << max_tokens
                  << " temp=" << temperature
                  << " stream=" << stream << std::endl;
#endif

        // Reset KV cache
        model->kv_cache.reset();
        int64_t kv_dim = model->config.num_kv_heads * model->config.head_dim;
        // Fixed KV cache size to avoid reallocation (which invalidates CUDA Graph)
        int64_t max_total_seq = 4096;
        if (max_total_seq > model->config.context_length)
            max_total_seq = model->config.context_length;

        if (!model->kv_cache.allocated || model->kv_cache.max_seq < max_total_seq) {
            model->invalidate_graph();
            try {
                model->kv_cache.allocate(model->config.num_layers, max_total_seq, kv_dim,
                                         model->use_cuda_);
            } catch (const std::exception& e) {
                std::cerr << "[Chat] ERROR: KV cache allocation failed: " << e.what() << std::endl;
                std::string err = "{\"model\":\"" + json_escape(model_name) + "\""
                    + ",\"created_at\":\"" + created_at + "\""
                    + ",\"message\":{\"role\":\"assistant\",\"content\":\"\"}"
                    + ",\"done\":true,\"done_reason\":\"error: KV cache alloc failed: " + json_escape(e.what()) + "\"}\n";
                writer.write(err);
                writer.finish();
                return;
            }
        }

        // Encode (already formatted)
        auto input_tokens = model->tokenizer.encode(formatted_prompt, true);
        int prompt_tokens = static_cast<int>(input_tokens.size());

        if (input_tokens.empty()) {
            std::string err = "{\"model\":\"" + json_escape(model_name) + "\""
                + ",\"created_at\":\"" + created_at + "\""
                + ",\"message\":{\"role\":\"assistant\",\"content\":\"\"}"
                + ",\"done\":true,\"done_reason\":\"error: empty prompt\"}\n";
            writer.write(err);
            writer.finish();
            return;
        }

        // Prefill. На CPU с quant weights — same fast per-token decode path
        // как в /api/generate. Generic model->forward() runs dense-tensor
        // path (~20× slower на quant). Task #60 — выровняли с generate_streaming.
        at::Tensor logits;
        auto t_prompt_start = std::chrono::high_resolution_clock::now();
        try {
#ifdef PT_USE_CUDA
            if (model->use_cuda_) {
                std::vector<int64_t> tokens_i64(input_tokens.begin(), input_tokens.end());
                logits = model->forward(tokens_i64, true);
            } else
#endif
            if (model->use_quant_gemv_) {
                for (int t : input_tokens) {
                    logits = model->forward_decode_cpu(static_cast<int64_t>(t));
                }
            } else {
                std::vector<int64_t> tokens_i64(input_tokens.begin(), input_tokens.end());
                logits = model->forward(tokens_i64, true);
            }
        } catch (const std::exception& e) {
            std::cerr << "[Chat] ERROR in prefill forward(): " << e.what() << std::endl;
            std::string err = "{\"model\":\"" + json_escape(model_name) + "\""
                + ",\"created_at\":\"" + created_at + "\""
                + ",\"message\":{\"role\":\"assistant\",\"content\":\"\"}"
                + ",\"done\":true,\"done_reason\":\"error: prefill failed: "
                + json_escape(e.what()) + "\"}\n";
            writer.write(err);
            writer.finish();
            return;
        }
        auto t_prompt_end = std::chrono::high_resolution_clock::now();
        double prompt_eval_ms = std::chrono::duration<double, std::milli>(t_prompt_end - t_prompt_start).count();

        // Decode
        auto t_eval_start = std::chrono::high_resolution_clock::now();
        std::vector<int32_t> generated;
        std::string full_response;

        const int timeout_ms_local = server_timeout_ms_;
        bool timed_out = false;
        for (int step = 0; step < max_tokens; ++step) {
            // Request timeout check
            if (timeout_ms_local > 0) {
                auto now = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration<double, std::milli>(now - t_total_start).count();
                if (elapsed_ms > timeout_ms_local) {
                    writer.write("{\"error\":\"timeout\",\"done\":true}\n");
                    timed_out = true;
                    break;
                }
            }

            try {
                int64_t last_pos = logits.size(0) - 1;
                at::Tensor last_logits = model->get_row(logits, last_pos);

                if (repeat_penalty > 1.0f && !generated.empty()) {
                    float* logit_data = last_logits.mutable_data_ptr<float>();
                    for (int32_t prev : generated) {
                        if (prev >= 0 && prev < static_cast<int32_t>(model->tokenizer.vocab.size())) {
                            if (logit_data[prev] > 0) logit_data[prev] /= repeat_penalty;
                            else logit_data[prev] *= repeat_penalty;
                        }
                    }
                }

                int32_t next_token = model->sample_token(last_logits, temperature, top_k, top_p);

                if (next_token == model->tokenizer.eos_id || model->is_stop_token(next_token)) {
                    break;
                }

                generated.push_back(next_token);
                std::string token_str = model->tokenizer.decode_token(next_token);
                full_response += token_str;

                // Chat streaming format: {"message":{"role":"assistant","content":"token"}}
                if (stream) {
                    std::ostringstream chunk;
                    chunk << "{\"model\":\"" << json_escape(model_name) << "\""
                          << ",\"created_at\":\"" << created_at << "\""
                          << ",\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(token_str) << "\"}"
                          << ",\"done\":false}\n";
                    if (!writer.write(chunk.str())) {
                        return;
                    }
                }

#ifdef PT_USE_CUDA
                if (model->use_cuda_) {
                    logits = model->forward_decode(static_cast<int64_t>(next_token));
                } else
#endif
                if (model->use_quant_gemv_) {
                    logits = model->forward_decode_cpu(static_cast<int64_t>(next_token));
                } else {
                    std::vector<int64_t> next_input = {static_cast<int64_t>(next_token)};
                    logits = model->forward(next_input, true);
                }
            } catch (const std::exception& e) {
                std::cerr << "[Chat] ERROR at decode step " << step << ": " << e.what() << std::endl;
                std::string err_chunk = "{\"model\":\"" + json_escape(model_name) + "\""
                    + ",\"created_at\":\"" + created_at + "\""
                    + ",\"message\":{\"role\":\"assistant\",\"content\":\"\"}"
                    + ",\"done\":true,\"done_reason\":\"error: decode failed at step "
                    + std::to_string(step) + ": " + json_escape(e.what()) + "\"}\n";
                writer.write(err_chunk);
                writer.finish();
                return;
            }
        }
        if (timed_out) {
            writer.finish();
            return;
        }

        auto t_eval_end = std::chrono::high_resolution_clock::now();
        double eval_ms = std::chrono::duration<double, std::milli>(t_eval_end - t_eval_start).count();
        auto t_total_end = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
        int eval_count = static_cast<int>(generated.size());

        // Final message
        std::ostringstream final_chunk;
        final_chunk << "{\"model\":\"" << json_escape(model_name) << "\""
                    << ",\"created_at\":\"" << created_at << "\"";

        if (stream) {
            final_chunk << ",\"message\":{\"role\":\"assistant\",\"content\":\"\"}";
        } else {
            final_chunk << ",\"message\":{\"role\":\"assistant\",\"content\":\""
                        << json_escape(full_response) << "\"}";
        }

        final_chunk << ",\"done\":true"
                    << ",\"total_duration\":" << duration_ns_str(total_ms / 1000.0)
                    << ",\"load_duration\":0"
                    << ",\"prompt_eval_count\":" << prompt_tokens
                    << ",\"prompt_eval_duration\":" << duration_ns_str(prompt_eval_ms / 1000.0)
                    << ",\"eval_count\":" << eval_count
                    << ",\"eval_duration\":" << duration_ns_str(eval_ms / 1000.0)
                    << "}\n";
        writer.write(final_chunk.str());
        writer.finish();

        double tok_per_sec = (eval_ms > 0) ? (eval_count / (eval_ms / 1000.0)) : 0;
        std::cout << "[Chat] " << eval_count << " tokens, "
                  << tok_per_sec << " tok/s" << std::endl;
    }

    // ========================================================================
    // Format chat messages into a prompt string
    // ========================================================================

    // ========================================================================
    // Tool-call loop (Item 11). Client передаёт `tools`, server делает
    // multi-step orchestration: parse <tool_call> в выводе, execute,
    // append <tool_response>, повторить max 5 итераций.
    // ========================================================================
    void handle_chat_with_tools(torch::io::GGUFModel* model,
                                const std::string& model_name,
                                const json::JsonValue& body,
                                const std::string& base_prompt,
                                int max_tokens, float temperature,
                                int top_k, float top_p, float repeat_penalty,
                                StreamWriter& writer,
                                std::chrono::high_resolution_clock::time_point /*t_total_start*/) {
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

        for (int it = 0; it < max_iters; ++it) {
            // Reset KV cache between iterations
            model->kv_cache.reset();
            int64_t kv_dim = model->config.num_kv_heads * model->config.head_dim;
            int64_t need_seq = (int64_t)prompt.size() / 2 + max_tokens + 256;
            if (need_seq > model->config.context_length) need_seq = model->config.context_length;
            if (!model->kv_cache.allocated || model->kv_cache.max_seq < need_seq) {
                model->invalidate_graph();
                model->kv_cache.allocate(model->config.num_layers, need_seq, kv_dim,
                                         model->use_cuda_);
            }

            // Blocking generate. model->generate() raw-prompt path
            // (НЕ применяет chat template — мы уже все формировали).
            std::string response;
            try {
                response = model->generate(prompt, max_tokens, temperature, top_k, top_p,
                                           repeat_penalty);
            } catch (const std::exception& e) {
                final_text = std::string("[error: ") + e.what() + "]";
                break;
            }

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

            // Parallel execute (max 4 in flight).
            auto results = parallel_execute(registry, calls, 4);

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

        // Stream single-shot final response в Ollama-style chunks (один chunk).
        std::string body_json = "{\"model\":\"" + json_escape(model_name) + "\""
            + ",\"created_at\":\"" + created_at + "\""
            + ",\"message\":{\"role\":\"assistant\",\"content\":\""
            + json_escape(final_text) + "\"}"
            + ",\"tool_log\":\"" + json_escape(tool_log) + "\""
            + ",\"done\":true,\"done_reason\":\"stop\"}\n";
        writer.write(body_json);
        writer.finish();
    }

    std::string format_chat_messages(const json::JsonValue& messages, const std::string& model_name) {
        // Determine architecture from loaded model or model name
        std::string arch;
        auto model = models_.get_loaded_model();
        if (model) {
            arch = model->config.architecture;
        } else {
            // Guess from model name
            if (model_name.find("qwen") != std::string::npos) arch = "qwen3";
            else if (model_name.find("gemma") != std::string::npos) arch = "gemma3";
            else if (model_name.find("llama") != std::string::npos) arch = "llama";
        }

        std::string result;

        for (auto& msg : messages.arr) {
            std::string role = msg["role"].as_string();
            std::string content = msg["content"].as_string();

            if (arch == "qwen3") {
                result += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
            } else if (arch == "gemma3" || arch == "gemma2") {
                if (role == "user") {
                    result += "<start_of_turn>user\n" + content + "<end_of_turn>\n";
                } else if (role == "assistant") {
                    result += "<start_of_turn>model\n" + content + "<end_of_turn>\n";
                } else if (role == "system") {
                    result += "<start_of_turn>user\n[System: " + content + "]\n<end_of_turn>\n";
                }
            } else if (arch == "llama") {
                if (role == "system") {
                    result += "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                              + content + "<|eot_id|>";
                } else if (role == "user") {
                    result += "<|start_header_id|>user<|end_header_id|>\n\n"
                              + content + "<|eot_id|>";
                } else if (role == "assistant") {
                    result += "<|start_header_id|>assistant<|end_header_id|>\n\n"
                              + content + "<|eot_id|>";
                }
            } else {
                // Generic fallback
                result += role + ": " + content + "\n";
            }
        }

        // Add assistant prompt suffix
        if (arch == "qwen3") {
            result += "<|im_start|>assistant\n";
        } else if (arch == "gemma3" || arch == "gemma2") {
            result += "<start_of_turn>model\n";
        } else if (arch == "llama") {
            result += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        } else {
            result += "assistant: ";
        }

        return result;
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    bool ensure_model_loaded(const std::string& model_name) {
        if (models_.loaded_model_name() == model_name && models_.get_loaded_model() != nullptr) {
            return true;
        }
        return models_.load_model(model_name);
    }

    ModelManager& models_;
    std::mutex generate_mutex_;  // Serialize generation (one at a time)
    int server_timeout_ms_;      // Per-request generation timeout (ms); 0 = none

    // Shared tool registry — built-in tools + MCP-bridged tools (mcp__*).
    // shared_ptr чтобы lifetime пережил детачнутую init-нить MCP.
    std::shared_ptr<ToolRegistry> shared_tool_registry_;
    std::unique_ptr<MCPManager> mcp_manager_;
};

}  // namespace promeserve
