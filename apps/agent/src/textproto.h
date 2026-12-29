#pragma once
// Текстовый протокол инструментов и разбор потока.
//
// Не каждый сервер умеет поле tools (PromeServe в /v1 его отклоняет). Тогда описание
// инструментов кладётся в системный промпт, модель пишет вызов в тексте:
//   <tool_call>
//   {"name": "...", "arguments": {...}}
//   </tool_call>
// а результат возвращается как <tool_response>…</tool_response>. Это формат, на котором
// обучены Qwen и модели семейства Hermes.
//
// TextStreamFilter режет поток на три русла: текст, размышления (<think>…</think>) и вызовы.

#include <functional>
#include <string>
#include <vector>

#include "json.h"
#include "types.h"
#include "util.h"

namespace pa {

inline std::string tools_system_section(const std::vector<ToolSpec>& tools) {
    if (tools.empty()) return std::string();
    std::string s =
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    for (auto& t : tools) {
        Json fn = Json::object();
        fn.set("name", t.name);
        fn.set("description", t.description);
        fn.set("parameters", t.schema);
        Json wrap = Json::object();
        wrap.set("type", "function");
        wrap.set("function", fn);
        s += "\n" + wrap.dump();
    }
    s += "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
         "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
         "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";
    return s;
}

inline std::string render_tool_call(const ToolCall& c) {
    Json j = Json::object();
    j.set("name", c.name);
    j.set("arguments", c.args);
    return "<tool_call>\n" + j.dump() + "\n</tool_call>";
}

inline std::string render_tool_response(const std::string& content) {
    return "<tool_response>\n" + content + "\n</tool_response>";
}

// Разбирает тело <tool_call>. Терпит аргументы строкой и мусор вокруг объекта.
inline ToolCall parse_tool_call_body(const std::string& body, int seq) {
    ToolCall c;
    c.id = "call_" + std::to_string(seq);
    std::string t = trim(body);
    size_t lb = t.find('{');
    size_t rb = t.rfind('}');
    Json j;
    std::string err;
    if (lb == std::string::npos || rb == std::string::npos || rb < lb ||
        !Json::try_parse(t.substr(lb, rb - lb + 1), j, &err) || !j.is_obj()) {
        c.parse_error = "вызов инструмента не является JSON-объектом" + (err.empty() ? "" : ": " + err);
        return c;
    }
    c.name = j["name"].as_str();
    if (c.name.empty() && j["function"].is_obj()) c.name = j["function"]["name"].as_str();
    const Json* args = j.find("arguments");
    if (!args) args = j.find("parameters");
    if (!args && j["function"].is_obj()) args = j["function"].find("arguments");
    if (args && args->is_str()) {
        Json inner;
        if (Json::try_parse(args->as_str(), inner) && inner.is_obj()) c.args = inner;
        else c.parse_error = "поле arguments — строка, а не JSON-объект";
    } else if (args && args->is_obj()) {
        c.args = *args;
    } else if (args && !args->is_null()) {
        c.parse_error = "поле arguments должно быть объектом";
    }
    if (c.name.empty()) c.parse_error = "в вызове инструмента нет поля name";
    return c;
}

class TextStreamFilter {
public:
    std::function<void(const std::string&)> on_text;
    std::function<void(const std::string&)> on_thinking;
    std::function<void(const ToolCall&)> on_tool_call;
    std::function<void()> on_tool_open;  // встретился <tool_call>, тело ещё идёт

    explicit TextStreamFilter(bool parse_tools) : parse_tools_(parse_tools) {}

    void feed(const std::string& delta) {
        buf_ += delta;
        pump(false);
    }
    void finish() { pump(true); }
    int tool_calls_seen() const { return seq_; }

private:
    enum State { Normal, Think, Tool };

    static size_t held_suffix(const std::string& s, const char* tag) {
        // Длина хвоста s, совпадающего с началом tag (но не со всем tag).
        size_t tl = std::char_traits<char>::length(tag);
        size_t max = s.size() < tl - 1 ? s.size() : tl - 1;
        for (size_t k = max; k > 0; --k)
            if (s.compare(s.size() - k, k, tag, k) == 0) return k;
        return 0;
    }
    void emit_text(const std::string& s) {
        if (!s.empty() && on_text) on_text(s);
    }
    void emit_think(const std::string& s) {
        if (!s.empty() && on_thinking) on_thinking(s);
    }

    void pump(bool final) {
        while (true) {
            if (state_ == Normal) {
                size_t pt = buf_.find("<think>");
                size_t pc = parse_tools_ ? buf_.find("<tool_call>") : std::string::npos;
                size_t first = pt < pc ? pt : pc;
                if (first == std::string::npos) {
                    size_t hold = 0;
                    if (!final) {
                        hold = held_suffix(buf_, "<think>");
                        if (parse_tools_) {
                            size_t h2 = held_suffix(buf_, "<tool_call>");
                            if (h2 > hold) hold = h2;
                        }
                    }
                    emit_text(buf_.substr(0, buf_.size() - hold));
                    buf_.erase(0, buf_.size() - hold);
                    return;
                }
                emit_text(buf_.substr(0, first));
                if (first == pt) {
                    buf_.erase(0, first + 7);
                    state_ = Think;
                } else {
                    buf_.erase(0, first + 11);
                    state_ = Tool;
                    if (on_tool_open) on_tool_open();
                }
            } else if (state_ == Think) {
                size_t pe = buf_.find("</think>");
                if (pe == std::string::npos) {
                    size_t hold = final ? 0 : held_suffix(buf_, "</think>");
                    emit_think(buf_.substr(0, buf_.size() - hold));
                    buf_.erase(0, buf_.size() - hold);
                    return;
                }
                emit_think(buf_.substr(0, pe));
                buf_.erase(0, pe + 8);
                // Перевод строки сразу после </think> к ответу не относится.
                size_t skip = 0;
                while (skip < buf_.size() && (buf_[skip] == '\n' || buf_[skip] == '\r')) ++skip;
                buf_.erase(0, skip);
                state_ = Normal;
            } else {  // Tool
                size_t pe = buf_.find("</tool_call>");
                if (pe == std::string::npos) {
                    if (!final) return;
                    // Модель не закрыла тег: пробуем разобрать то, что есть.
                    std::string body = buf_;
                    buf_.clear();
                    state_ = Normal;
                    ToolCall c = parse_tool_call_body(body, ++seq_);
                    if (on_tool_call) on_tool_call(c);
                    return;
                }
                std::string body = buf_.substr(0, pe);
                buf_.erase(0, pe + 12);
                state_ = Normal;
                ToolCall c = parse_tool_call_body(body, ++seq_);
                if (on_tool_call) on_tool_call(c);
            }
        }
    }

    bool parse_tools_;
    State state_ = Normal;
    std::string buf_;
    int seq_ = 0;
};

// Разбор Server-Sent Events: отдаёт пары (event, data) по мере прихода байт.
class SseParser {
public:
    std::function<void(const std::string& event, const std::string& data)> on_event;

    void feed(const char* d, size_t n) {
        buf_.append(d, n);
        size_t pos = 0;
        while (true) {
            size_t nl = buf_.find('\n', pos);
            if (nl == std::string::npos) break;
            size_t len = nl - pos;
            if (len && buf_[pos + len - 1] == '\r') --len;
            line(buf_.substr(pos, len));
            pos = nl + 1;
        }
        buf_.erase(0, pos);
    }
    void finish() {
        if (!buf_.empty()) { line(buf_); buf_.clear(); }
        dispatch();
    }

private:
    void line(const std::string& l) {
        if (l.empty()) { dispatch(); return; }
        if (l[0] == ':') return;
        size_t colon = l.find(':');
        std::string field = colon == std::string::npos ? l : l.substr(0, colon);
        std::string value = colon == std::string::npos ? std::string() : l.substr(colon + 1);
        if (!value.empty() && value[0] == ' ') value.erase(0, 1);
        if (field == "data") {
            if (has_data_) data_.push_back('\n');
            data_ += value;
            has_data_ = true;
        } else if (field == "event") {
            event_ = value;
        }
    }
    void dispatch() {
        if (has_data_ && on_event) on_event(event_, data_);
        data_.clear();
        event_.clear();
        has_data_ = false;
    }
    std::string buf_, data_, event_;
    bool has_data_ = false;
};

}  // namespace pa
