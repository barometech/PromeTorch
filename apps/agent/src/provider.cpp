// Провайдеры моделей: OpenAI Chat Completions (в том числе PromeServe, vLLM, Ollama /v1)
// и Anthropic Messages. Оба — потоковые, сырой HTTP + SSE.

#include <chrono>
#include <cstdlib>
#include <map>
#include <thread>

#include "net.h"
#include "textproto.h"
#include "types.h"
#include "util.h"

namespace pa {

// ---------- Message <-> JSON (для сохранения сессии) ----------

Json Message::to_json() const {
    Json j = Json::object();
    j.set("role", role);
    j.set("content", content);
    if (!thinking.empty()) j.set("thinking", thinking);
    if (!tool_calls.empty()) {
        Json arr = Json::array();
        for (auto& c : tool_calls) {
            Json jc = Json::object();
            jc.set("id", c.id);
            jc.set("name", c.name);
            jc.set("args", c.args);
            if (!c.parse_error.empty()) jc.set("parse_error", c.parse_error);
            arr.push(jc);
        }
        j.set("tool_calls", arr);
    }
    if (!tool_call_id.empty()) j.set("tool_call_id", tool_call_id);
    if (!tool_name.empty()) j.set("tool_name", tool_name);
    if (is_error) j.set("is_error", true);
    if (synthetic) j.set("synthetic", true);
    if (!raw_text.empty()) j.set("raw_text", raw_text);
    if (!raw_blocks.is_null()) j.set("raw_blocks", raw_blocks);
    if (!raw_owner.empty()) j.set("raw_owner", raw_owner);
    return j;
}

Message Message::from_json(const Json& j) {
    Message m;
    m.role = j["role"].as_str();
    m.content = j["content"].as_str();
    m.thinking = j["thinking"].as_str();
    m.synthetic = j["synthetic"].as_bool(false);
    for (auto& jc : j["tool_calls"].items()) {
        ToolCall c;
        c.id = jc["id"].as_str();
        c.name = jc["name"].as_str();
        c.args = jc["args"].is_obj() ? jc["args"] : Json::object();
        c.parse_error = jc["parse_error"].as_str();
        m.tool_calls.push_back(c);
    }
    m.tool_call_id = j["tool_call_id"].as_str();
    m.tool_name = j["tool_name"].as_str();
    m.is_error = j["is_error"].as_bool();
    m.raw_text = j["raw_text"].as_str();
    m.raw_blocks = j["raw_blocks"];
    m.raw_owner = j["raw_owner"].as_str();
    return m;
}

namespace {

std::string env_or_empty(const std::string& name) {
    if (name.empty()) return std::string();
    const char* v = std::getenv(name.c_str());
    return v ? std::string(v) : std::string();
}

std::string join_url(const std::string& base, const std::string& path) {
    std::string b = base;
    while (!b.empty() && b.back() == '/') b.pop_back();
    return b + path;
}

// Достаёт человекочитаемую причину из тела ошибки.
std::string error_from_body(int status, const std::string& body) {
    std::string msg;
    Json j;
    if (Json::try_parse(body, j)) {
        if (j["error"].is_obj()) msg = j["error"]["message"].as_str();
        else if (j["error"].is_str()) msg = j["error"].as_str();
        if (msg.empty()) msg = j["message"].as_str();
    }
    if (msg.empty()) msg = trim(body.substr(0, 400));
    return "HTTP " + std::to_string(status) + (msg.empty() ? "" : ": " + msg);
}

bool retryable(const HttpResponse& r) {
    if (r.cancelled) return false;
    if (r.status == 0) return true;
    return r.status == 408 || r.status == 409 || r.status == 429 || r.status >= 500;
}

void apply_extra(Json& body, const Json& extra) {
    if (!extra.is_obj()) return;
    for (auto& m : extra.members()) body.set(m.first, m.second);
}

void apply_headers(HttpRequest& req, const Json& headers) {
    if (!headers.is_obj()) return;
    for (auto& m : headers.members())
        if (m.second.is_str()) req.headers.emplace_back(m.first, m.second.as_str());
}

// Отправка с повторами. Повтор возможен, пока клиенту ничего не отдано.
template <class Fn>
HttpResponse send_with_retry(const HttpRequest& req, const BodyFn& on_body, const std::atomic<bool>* cancel,
                             const bool& streamed_any, Fn reset) {
    HttpResponse res;
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (attempt) {
            reset();
            int wait_ms = attempt == 1 ? 700 : 2000;
            std::string ra = res.header("retry-after");
            if (!ra.empty()) {
                int s = std::atoi(ra.c_str());
                if (s > 0 && s <= 20) wait_ms = s * 1000;
            }
            for (int w = 0; w < wait_ms; w += 50) {
                if (cancel && cancel->load()) { res.cancelled = true; return res; }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        res = http_request(req, on_body, cancel);
        if (res.ok() && res.error.empty()) return res;
        if (streamed_any || !retryable(res)) return res;
    }
    return res;
}

// ======================= OpenAI Chat Completions =======================

class OpenAIProvider : public Provider {
public:
    explicit OpenAIProvider(ProviderConfig c) : cfg_(std::move(c)) {}
    const ProviderConfig& config() const override { return cfg_; }

    Json build_messages(const ChatRequest& req, bool text_mode) const {
        Json msgs = Json::array();
        std::string sys = req.system;
        if (text_mode && !req.tools.empty()) {
            if (!sys.empty()) sys += "\n\n";
            sys += tools_system_section(req.tools);
        }
        if (!sys.empty()) {
            Json m = Json::object();
            m.set("role", "system");
            m.set("content", sys);
            msgs.push(m);
        }
        std::string pending_tool_text;  // результаты инструментов, слитые в одно сообщение
        auto flush_tools = [&] {
            if (pending_tool_text.empty()) return;
            Json m = Json::object();
            m.set("role", cfg_.tool_result_role.empty() ? "user" : cfg_.tool_result_role);
            m.set("content", pending_tool_text);
            msgs.push(m);
            pending_tool_text.clear();
        };
        for (auto& msg : req.messages) {
            if (msg.role == "tool") {
                if (text_mode) {
                    if (!pending_tool_text.empty()) pending_tool_text += "\n";
                    pending_tool_text += render_tool_response(msg.content);
                } else {
                    Json m = Json::object();
                    m.set("role", "tool");
                    m.set("tool_call_id", msg.tool_call_id);
                    m.set("content", msg.content);
                    msgs.push(m);
                }
                continue;
            }
            flush_tools();
            Json m = Json::object();
            m.set("role", msg.role);
            if (msg.role == "assistant") {
                if (text_mode) {
                    std::string text = msg.content;
                    if (msg.raw_owner == "openai-text" && !msg.raw_text.empty()) {
                        text = msg.raw_text;
                    } else {
                        for (auto& c : msg.tool_calls) {
                            if (!text.empty()) text += "\n";
                            text += render_tool_call(c);
                        }
                    }
                    m.set("content", text);
                } else {
                    m.set("content", msg.content);
                    if (!msg.tool_calls.empty()) {
                        Json calls = Json::array();
                        for (auto& c : msg.tool_calls) {
                            Json fn = Json::object();
                            fn.set("name", c.name);
                            fn.set("arguments", c.args.dump());
                            Json jc = Json::object();
                            jc.set("id", c.id);
                            jc.set("type", "function");
                            jc.set("function", fn);
                            calls.push(jc);
                        }
                        m.set("tool_calls", calls);
                    }
                }
            } else {
                m.set("content", msg.content);
            }
            msgs.push(m);
        }
        flush_tools();
        return msgs;
    }

    ChatResult chat(const std::string& model, const ChatRequest& req, const StreamCallbacks& cb,
                    const std::atomic<bool>* cancel) override {
        ChatResult out;
        out.message.role = "assistant";
        const bool text_mode = cfg_.tool_mode == "text";

        Json body = Json::object();
        body.set("model", model);
        body.set("messages", build_messages(req, text_mode));
        body.set("stream", true);
        Json so = Json::object();
        so.set("include_usage", true);
        body.set("stream_options", so);
        int max_tokens = req.max_tokens > 0 ? req.max_tokens : cfg_.max_tokens;
        if (max_tokens > 0) body.set("max_tokens", max_tokens);
        double temp = req.temperature >= 0 ? req.temperature : cfg_.temperature;
        if (temp >= 0) body.set("temperature", temp);
        if (!text_mode && !req.tools.empty()) {
            Json tools = Json::array();
            for (auto& t : req.tools) {
                Json fn = Json::object();
                fn.set("name", t.name);
                fn.set("description", t.description);
                fn.set("parameters", t.schema);
                Json jt = Json::object();
                jt.set("type", "function");
                jt.set("function", fn);
                tools.push(jt);
            }
            body.set("tools", tools);
        }
        apply_extra(body, cfg_.extra_body);

        HttpRequest hr;
        hr.method = "POST";
        hr.url = join_url(cfg_.base_url, "/chat/completions");
        hr.headers.emplace_back("Content-Type", "application/json");
        hr.headers.emplace_back("Accept", "text/event-stream");
        hr.first_byte_timeout_ms = cfg_.first_byte_timeout_s * 1000;
        hr.idle_timeout_ms = std::max(1, cfg_.idle_timeout_s) * 1000;
        std::string key = env_or_empty(cfg_.api_key_env);
        if (!key.empty()) hr.headers.emplace_back("Authorization", "Bearer " + key);
        apply_headers(hr, cfg_.headers);
        hr.body = body.dump();

        // --- состояние приёма ---
        struct NativeCall { std::string id, name, args; };
        std::map<int, NativeCall> native;
        std::string raw_text, text, thinking, stream_error, finish;
        std::vector<ToolCall> text_calls;
        bool streamed_any = false;
        double t0 = now_ms();
        Usage usage;

        auto mark = [&] {
            if (!streamed_any) { streamed_any = true; usage.ttft_ms = now_ms() - t0; }
        };

        TextStreamFilter filter(text_mode);
        filter.on_text = [&](const std::string& s) {
            text += s;
            if (cb.on_text) cb.on_text(s);
        };
        filter.on_thinking = [&](const std::string& s) {
            thinking += s;
            if (cb.on_thinking) cb.on_thinking(s);
        };
        filter.on_tool_open = [&] { if (cb.on_tool_start) cb.on_tool_start(std::string()); };
        filter.on_tool_call = [&](const ToolCall& c) { text_calls.push_back(c); };

        SseParser sse;
        sse.on_event = [&](const std::string&, const std::string& data) {
            if (data == "[DONE]") return;
            Json j;
            if (!Json::try_parse(data, j)) return;
            if (j.has("error") && !j["error"].is_null()) {
                stream_error = j["error"].is_obj() ? j["error"]["message"].as_str() : j["error"].dump();
                if (stream_error.empty()) stream_error = "ошибка сервера в потоке";
                return;
            }
            if (j["usage"].is_obj()) {
                usage.prompt_tokens = j["usage"]["prompt_tokens"].as_int(usage.prompt_tokens);
                usage.completion_tokens = j["usage"]["completion_tokens"].as_int(usage.completion_tokens);
                usage.cached_tokens = j["usage"]["prompt_tokens_details"]["cached_tokens"].as_int(usage.cached_tokens);
            }
            const Json& choice = j["choices"].at(0);
            if (!choice.is_obj()) return;
            const Json& delta = choice["delta"];
            const std::string& rc = delta["reasoning_content"].is_str() ? delta["reasoning_content"].as_str()
                                                                        : delta["reasoning"].as_str();
            if (!rc.empty()) {
                mark();
                thinking += rc;
                if (cb.on_thinking) cb.on_thinking(rc);
            }
            const std::string& content = delta["content"].as_str();
            if (!content.empty()) {
                mark();
                raw_text += content;
                filter.feed(content);
            }
            for (auto& tc : delta["tool_calls"].items()) {
                mark();
                int idx = static_cast<int>(tc["index"].as_int(static_cast<long long>(native.size())));
                bool fresh = native.find(idx) == native.end();
                NativeCall& nc = native[idx];
                if (tc["id"].is_str() && !tc["id"].as_str().empty()) nc.id = tc["id"].as_str();
                const Json& fn = tc["function"];
                if (fn["name"].is_str() && !fn["name"].as_str().empty()) {
                    bool had = !nc.name.empty();
                    nc.name = fn["name"].as_str();
                    if (!had && cb.on_tool_start) cb.on_tool_start(nc.name);
                }
                (void)fresh;
                if (fn["arguments"].is_str()) nc.args += fn["arguments"].as_str();
                else if (fn["arguments"].is_obj()) nc.args = fn["arguments"].dump();
            }
            if (choice["finish_reason"].is_str()) finish = choice["finish_reason"].as_str();
        };

        auto reset = [&] {
            native.clear();
            raw_text.clear(); text.clear(); thinking.clear(); stream_error.clear(); finish.clear();
            text_calls.clear();
            filter = TextStreamFilter(text_mode);
            filter.on_text = [&](const std::string& s) { text += s; if (cb.on_text) cb.on_text(s); };
            filter.on_thinking = [&](const std::string& s) { thinking += s; if (cb.on_thinking) cb.on_thinking(s); };
            filter.on_tool_open = [&] { if (cb.on_tool_start) cb.on_tool_start(std::string()); };
            filter.on_tool_call = [&](const ToolCall& c) { text_calls.push_back(c); };
            SseParser fresh;
            fresh.on_event = sse.on_event;
            sse = fresh;
            t0 = now_ms();
        };

        HttpResponse res = send_with_retry(
            hr, [&](const char* d, size_t n) { sse.feed(d, n); }, cancel, streamed_any, reset);
        sse.finish();
        filter.finish();
        usage.total_ms = now_ms() - t0;
        out.usage = usage;
        out.http_status = res.status;
        out.cancelled = res.cancelled;

        out.message.content = text;
        out.message.thinking = thinking;
        if (text_mode) {
            out.message.tool_calls = text_calls;
            // Дословный текст ассистента без размышлений — его и вернём серверу в истории.
            std::string replay = raw_text;
            size_t te = replay.find("</think>");
            if (te != std::string::npos && replay.find("<think>") < te) {
                replay.erase(0, te + 8);
                size_t skip = 0;
                while (skip < replay.size() && (replay[skip] == '\n' || replay[skip] == '\r')) ++skip;
                replay.erase(0, skip);
            }
            out.message.raw_text = replay;
            out.message.raw_owner = "openai-text";
        } else {
            int seq = 0;
            for (auto& kv : native) {
                ToolCall c;
                c.id = kv.second.id.empty() ? "call_" + std::to_string(++seq) : kv.second.id;
                c.name = kv.second.name;
                std::string a = trim(kv.second.args);
                if (a.empty()) {
                    c.args = Json::object();
                } else {
                    std::string err;
                    Json parsed;
                    if (Json::try_parse(a, parsed, &err) && parsed.is_obj()) c.args = parsed;
                    else c.parse_error = "аргументы вызова не являются JSON-объектом" + (err.empty() ? "" : ": " + err);
                }
                out.message.tool_calls.push_back(c);
            }
        }
        out.stop_reason = !out.message.tool_calls.empty() ? "tool_calls" : (finish.empty() ? "stop" : finish);

        if (res.cancelled) {
            out.error = "отменено";
        } else if (!res.error.empty()) {
            out.error = res.error;
        } else if (!res.ok()) {
            out.error = error_from_body(res.status, res.body);
        } else if (!stream_error.empty()) {
            out.error = stream_error;
        }
        return out;
    }

private:
    ProviderConfig cfg_;
};

// ======================= Anthropic Messages =======================

class AnthropicProvider : public Provider {
public:
    explicit AnthropicProvider(ProviderConfig c) : cfg_(std::move(c)) {}
    const ProviderConfig& config() const override { return cfg_; }

    Json build_messages(const ChatRequest& req) const {
        Json msgs = Json::array();
        Json pending_results = Json::array();
        auto flush = [&] {
            if (pending_results.size() == 0) return;
            Json m = Json::object();
            m.set("role", "user");
            m.set("content", pending_results);
            msgs.push(m);
            pending_results = Json::array();
        };
        for (auto& msg : req.messages) {
            if (msg.role == "tool") {
                // Все результаты одного хода — в одном сообщении пользователя.
                Json b = Json::object();
                b.set("type", "tool_result");
                b.set("tool_use_id", msg.tool_call_id);
                b.set("content", msg.content);
                if (msg.is_error) b.set("is_error", true);
                pending_results.push(b);
                continue;
            }
            flush();
            Json m = Json::object();
            m.set("role", msg.role);
            if (msg.role == "assistant") {
                if (msg.raw_owner == "anthropic" && msg.raw_blocks.is_arr() && msg.raw_blocks.size() > 0) {
                    m.set("content", msg.raw_blocks);  // с блоками размышлений и подписями, без изменений
                } else {
                    Json blocks = Json::array();
                    if (!msg.content.empty()) {
                        Json b = Json::object();
                        b.set("type", "text");
                        b.set("text", msg.content);
                        blocks.push(b);
                    }
                    for (auto& c : msg.tool_calls) {
                        Json b = Json::object();
                        b.set("type", "tool_use");
                        b.set("id", c.id);
                        b.set("name", c.name);
                        b.set("input", c.args);
                        blocks.push(b);
                    }
                    if (blocks.size() == 0) {
                        Json b = Json::object();
                        b.set("type", "text");
                        b.set("text", "(пусто)");
                        blocks.push(b);
                    }
                    m.set("content", blocks);
                }
            } else {
                m.set("content", msg.content);
            }
            msgs.push(m);
        }
        flush();
        return msgs;
    }

    ChatResult chat(const std::string& model, const ChatRequest& req, const StreamCallbacks& cb,
                    const std::atomic<bool>* cancel) override {
        ChatResult out;
        out.message.role = "assistant";

        Json body = Json::object();
        body.set("model", model);
        int max_tokens = req.max_tokens > 0 ? req.max_tokens : (cfg_.max_tokens > 0 ? cfg_.max_tokens : 64000);
        body.set("max_tokens", max_tokens);
        body.set("stream", true);
        if (cfg_.prompt_cache) {
            Json cc = Json::object();
            cc.set("type", "ephemeral");
            body.set("cache_control", cc);
        }
        if (!req.system.empty()) body.set("system", req.system);
        if (!req.tools.empty()) {
            Json tools = Json::array();
            for (auto& t : req.tools) {
                Json jt = Json::object();
                jt.set("name", t.name);
                jt.set("description", t.description);
                jt.set("input_schema", t.schema);
                tools.push(jt);
            }
            body.set("tools", tools);
        }
        body.set("messages", build_messages(req));
        // temperature/top_p/top_k в версии API 2026-10-21 запрещены — не передаём.
        apply_extra(body, cfg_.extra_body);

        HttpRequest hr;
        hr.method = "POST";
        hr.url = join_url(cfg_.base_url, "/v1/messages");
        hr.headers.emplace_back("Content-Type", "application/json");
        hr.headers.emplace_back("Accept", "text/event-stream");
        hr.first_byte_timeout_ms = cfg_.first_byte_timeout_s * 1000;
        hr.idle_timeout_ms = std::max(1, cfg_.idle_timeout_s) * 1000;
        hr.headers.emplace_back("anthropic-version", cfg_.api_version.empty() ? "2026-10-21" : cfg_.api_version);
        std::string key = env_or_empty(cfg_.api_key_env);
        if (!key.empty()) hr.headers.emplace_back("x-api-key", key);
        apply_headers(hr, cfg_.headers);
        hr.body = body.dump();

        struct Block {
            Json start;            // content_block из content_block_start
            std::string type, text, thinking, signature, partial_json;
        };
        std::map<int, Block> blocks;
        std::string stream_error, stop_reason;
        bool streamed_any = false;
        double t0 = now_ms();
        Usage usage;
        auto mark = [&] {
            if (!streamed_any) { streamed_any = true; usage.ttft_ms = now_ms() - t0; }
        };

        SseParser sse;
        sse.on_event = [&](const std::string&, const std::string& data) {
            Json j;
            if (!Json::try_parse(data, j)) return;
            const std::string& type = j["type"].as_str();
            if (type == "message_start") {
                const Json& u = j["message"]["usage"];
                long long cr = u["cache_read_input_tokens"].as_int();
                long long cw = u["cache_creation_input_tokens"].as_int();
                usage.cached_tokens = cr;
                usage.prompt_tokens = u["input_tokens"].as_int() + cr + cw;
            } else if (type == "content_block_start") {
                int idx = static_cast<int>(j["index"].as_int());
                Block& b = blocks[idx];
                b.start = j["content_block"];
                b.type = b.start["type"].as_str();
                if (b.type == "text") b.text = b.start["text"].as_str();
                if (b.type == "thinking") {
                    b.thinking = b.start["thinking"].as_str();
                    b.signature = b.start["signature"].as_str();
                }
                if (b.type == "tool_use") {
                    mark();
                    if (cb.on_tool_start) cb.on_tool_start(b.start["name"].as_str());
                }
            } else if (type == "content_block_delta") {
                int idx = static_cast<int>(j["index"].as_int());
                Block& b = blocks[idx];
                const Json& d = j["delta"];
                const std::string& dt = d["type"].as_str();
                if (dt == "text_delta") {
                    mark();
                    b.text += d["text"].as_str();
                    if (cb.on_text) cb.on_text(d["text"].as_str());
                } else if (dt == "thinking_delta") {
                    mark();
                    b.thinking += d["thinking"].as_str();
                    if (cb.on_thinking) cb.on_thinking(d["thinking"].as_str());
                } else if (dt == "signature_delta") {
                    b.signature += d["signature"].as_str();
                } else if (dt == "input_json_delta") {
                    b.partial_json += d["partial_json"].as_str();
                }
            } else if (type == "message_delta") {
                if (j["delta"]["stop_reason"].is_str()) stop_reason = j["delta"]["stop_reason"].as_str();
                if (j["usage"]["output_tokens"].is_num())
                    usage.completion_tokens = j["usage"]["output_tokens"].as_int();
            } else if (type == "error") {
                stream_error = j["error"]["message"].as_str();
                if (stream_error.empty()) stream_error = "ошибка сервера в потоке";
            }
        };
        auto reset = [&] {
            blocks.clear();
            stream_error.clear();
            stop_reason.clear();
            SseParser fresh;
            fresh.on_event = sse.on_event;
            sse = fresh;
            t0 = now_ms();
        };

        HttpResponse res = send_with_retry(
            hr, [&](const char* d, size_t n) { sse.feed(d, n); }, cancel, streamed_any, reset);
        sse.finish();
        usage.total_ms = now_ms() - t0;
        out.usage = usage;
        out.http_status = res.status;
        out.cancelled = res.cancelled;

        Json raw = Json::array();
        for (auto& kv : blocks) {
            Block& b = kv.second;
            if (b.type == "text") {
                out.message.content += b.text;
                Json jb = Json::object();
                jb.set("type", "text");
                jb.set("text", b.text);
                if (!b.text.empty()) raw.push(jb);
            } else if (b.type == "thinking") {
                out.message.thinking += b.thinking;
                Json jb = Json::object();
                jb.set("type", "thinking");
                jb.set("thinking", b.thinking);
                jb.set("signature", b.signature);
                raw.push(jb);
            } else if (b.type == "tool_use") {
                ToolCall c;
                c.id = b.start["id"].as_str();
                c.name = b.start["name"].as_str();
                std::string pj = trim(b.partial_json);
                if (pj.empty()) {
                    c.args = b.start["input"].is_obj() ? b.start["input"] : Json::object();
                } else {
                    std::string err;
                    Json parsed;
                    if (Json::try_parse(pj, parsed, &err) && parsed.is_obj()) c.args = parsed;
                    else c.parse_error = "аргументы вызова не являются JSON-объектом" + (err.empty() ? "" : ": " + err);
                }
                out.message.tool_calls.push_back(c);
                Json jb = Json::object();
                jb.set("type", "tool_use");
                jb.set("id", c.id);
                jb.set("name", c.name);
                jb.set("input", c.args);
                raw.push(jb);
            } else if (b.start.is_obj()) {
                raw.push(b.start);  // неизвестный блок (например redacted_thinking) возвращаем как пришёл
            }
        }
        out.message.raw_blocks = raw;
        out.message.raw_owner = "anthropic";

        if (stop_reason == "tool_use") out.stop_reason = "tool_calls";
        else if (stop_reason == "max_tokens") out.stop_reason = "length";
        else if (stop_reason == "end_turn" || stop_reason.empty()) out.stop_reason = "stop";
        else out.stop_reason = stop_reason;
        // Вызовы исполняем только при stop_reason = tool_use: иначе аргументы могли оборваться.
        if (stop_reason != "tool_use" && !out.message.tool_calls.empty() && res.ok() && stream_error.empty()) {
            if (stop_reason == "max_tokens")
                for (auto& c : out.message.tool_calls)
                    if (c.parse_error.empty()) c.parse_error = "ответ оборван по лимиту токенов, вызов не выполнен";
        }

        if (res.cancelled) {
            out.error = "отменено";
        } else if (!res.error.empty()) {
            out.error = res.error;
        } else if (!res.ok()) {
            out.error = error_from_body(res.status, res.body);
        } else if (!stream_error.empty()) {
            out.error = stream_error;
        } else if (stop_reason == "refusal") {
            out.error = "модель отказалась отвечать на этот запрос";
        }
        return out;
    }

private:
    ProviderConfig cfg_;
};

}  // namespace

std::unique_ptr<Provider> make_provider(const ProviderConfig& cfg) {
    if (cfg.type == "anthropic") return std::unique_ptr<Provider>(new AnthropicProvider(cfg));
    return std::unique_ptr<Provider>(new OpenAIProvider(cfg));
}

}  // namespace pa
