#pragma once
// JSON: значение, разбор, запись. Свой код, без внешних библиотек.
// Объект хранит ключи в порядке вставки — запросы к модели получаются побайтно
// одинаковыми от хода к ходу, и кэш префиксов на сервере не сбивается.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pa {

class Json {
public:
    enum Type { Null, Bool, Num, Str, Arr, Obj };
    using Member = std::pair<std::string, Json>;

    Json() : t_(Null) {}
    Json(std::nullptr_t) : t_(Null) {}
    Json(bool v) : t_(Bool), b_(v) {}
    Json(int v) : t_(Num), n_(v) {}
    Json(long v) : t_(Num), n_(static_cast<double>(v)) {}
    Json(long long v) : t_(Num), n_(static_cast<double>(v)) {}
    Json(unsigned v) : t_(Num), n_(v) {}
    Json(unsigned long v) : t_(Num), n_(static_cast<double>(v)) {}
    Json(unsigned long long v) : t_(Num), n_(static_cast<double>(v)) {}
    Json(double v) : t_(Num), n_(v) {}
    Json(const char* v) : t_(Str), s_(v) {}
    Json(const std::string& v) : t_(Str), s_(v) {}
    Json(std::string&& v) : t_(Str), s_(std::move(v)) {}

    static Json array() { Json j; j.t_ = Arr; return j; }
    static Json object() { Json j; j.t_ = Obj; return j; }

    Type type() const { return t_; }
    bool is_null() const { return t_ == Null; }
    bool is_bool() const { return t_ == Bool; }
    bool is_num() const { return t_ == Num; }
    bool is_str() const { return t_ == Str; }
    bool is_arr() const { return t_ == Arr; }
    bool is_obj() const { return t_ == Obj; }

    bool as_bool(bool def = false) const { return t_ == Bool ? b_ : def; }
    double as_num(double def = 0) const { return t_ == Num ? n_ : def; }
    long long as_int(long long def = 0) const { return t_ == Num ? static_cast<long long>(n_) : def; }
    const std::string& as_str() const {
        static const std::string empty;
        return t_ == Str ? s_ : empty;
    }
    std::string str_or(const std::string& def) const { return t_ == Str ? s_ : def; }

    // Массив
    const std::vector<Json>& items() const {
        static const std::vector<Json> empty;
        return t_ == Arr ? a_ : empty;
    }
    std::vector<Json>& items_mut() {
        if (t_ != Arr) { *this = array(); }
        return a_;
    }
    size_t size() const { return t_ == Arr ? a_.size() : t_ == Obj ? o_.size() : 0; }
    Json& push(Json v) {
        if (t_ != Arr) { *this = array(); }
        a_.push_back(std::move(v));
        return a_.back();
    }
    const Json& at(size_t i) const {
        static const Json null;
        return (t_ == Arr && i < a_.size()) ? a_[i] : null;
    }

    // Объект
    const std::vector<Member>& members() const {
        static const std::vector<Member> empty;
        return t_ == Obj ? o_ : empty;
    }
    bool has(const std::string& k) const { return find(k) != nullptr; }
    const Json* find(const std::string& k) const {
        if (t_ != Obj) return nullptr;
        for (auto& m : o_) if (m.first == k) return &m.second;
        return nullptr;
    }
    const Json& operator[](const std::string& k) const {
        static const Json null;
        const Json* p = find(k);
        return p ? *p : null;
    }
    const Json& operator[](const char* k) const { return (*this)[std::string(k)]; }
    Json& set(const std::string& k, Json v) {
        if (t_ != Obj) { *this = object(); }
        for (auto& m : o_) if (m.first == k) { m.second = std::move(v); return m.second; }
        o_.emplace_back(k, std::move(v));
        return o_.back().second;
    }
    // Изменяемый доступ: создаёт ключ, если его нет.
    Json& ref(const std::string& k) {
        if (t_ != Obj) { *this = object(); }
        for (auto& m : o_) if (m.first == k) return m.second;
        o_.emplace_back(k, Json());
        return o_.back().second;
    }

    bool operator==(const Json& r) const {
        if (t_ != r.t_) return false;
        switch (t_) {
            case Null: return true;
            case Bool: return b_ == r.b_;
            case Num: return n_ == r.n_;
            case Str: return s_ == r.s_;
            case Arr: return a_ == r.a_;
            case Obj: return o_ == r.o_;
        }
        return false;
    }
    bool operator!=(const Json& r) const { return !(*this == r); }

    // ---- запись ----
    static void escape_to(std::string& out, const std::string& s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out, int indent = -1, int depth = 0) const {
        switch (t_) {
            case Null: out += "null"; break;
            case Bool: out += b_ ? "true" : "false"; break;
            case Num: {
                if (!std::isfinite(n_)) { out += "null"; break; }
                double ip;
                if (std::modf(n_, &ip) == 0.0 && std::fabs(n_) < 9.0e15) {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(n_));
                    out += buf;
                } else {
                    char buf[40];
                    std::snprintf(buf, sizeof(buf), "%.17g", n_);
                    out += buf;
                }
                break;
            }
            case Str: escape_to(out, s_); break;
            case Arr: {
                if (a_.empty()) { out += "[]"; break; }
                out.push_back('[');
                for (size_t i = 0; i < a_.size(); ++i) {
                    if (i) out.push_back(',');
                    newline(out, indent, depth + 1);
                    a_[i].dump_to(out, indent, depth + 1);
                }
                newline(out, indent, depth);
                out.push_back(']');
                break;
            }
            case Obj: {
                if (o_.empty()) { out += "{}"; break; }
                out.push_back('{');
                for (size_t i = 0; i < o_.size(); ++i) {
                    if (i) out.push_back(',');
                    newline(out, indent, depth + 1);
                    escape_to(out, o_[i].first);
                    out.push_back(':');
                    if (indent >= 0) out.push_back(' ');
                    o_[i].second.dump_to(out, indent, depth + 1);
                }
                newline(out, indent, depth);
                out.push_back('}');
                break;
            }
        }
    }
    std::string dump(int indent = -1) const {
        std::string out;
        dump_to(out, indent);
        return out;
    }

    // ---- разбор ----
    static Json parse(const std::string& text) {
        Parser p{text.data(), text.data() + text.size(), text.data()};
        p.ws();
        Json v = p.value(0);
        p.ws();
        if (p.cur != p.end) p.fail("лишние символы после значения");
        return v;
    }
    // Без исключений: false при ошибке, текст ошибки в err.
    static bool try_parse(const std::string& text, Json& out, std::string* err = nullptr) {
        try {
            out = parse(text);
            return true;
        } catch (const std::exception& e) {
            if (err) *err = e.what();
            return false;
        }
    }

private:
    static void newline(std::string& out, int indent, int depth) {
        if (indent < 0) return;
        out.push_back('\n');
        out.append(static_cast<size_t>(indent) * static_cast<size_t>(depth), ' ');
    }

    struct Parser {
        const char* begin;
        const char* end;
        const char* cur;

        [[noreturn]] void fail(const char* what) const {
            throw std::runtime_error(std::string("JSON: ") + what + " (позиция " +
                                     std::to_string(cur - begin) + ")");
        }
        void ws() {
            while (cur != end && (*cur == ' ' || *cur == '\n' || *cur == '\r' || *cur == '\t')) ++cur;
        }
        bool lit(const char* s) {
            const char* p = cur;
            while (*s) {
                if (p == end || *p != *s) return false;
                ++p; ++s;
            }
            cur = p;
            return true;
        }
        static void put_utf8(std::string& out, uint32_t cp) {
            if (cp < 0x80) {
                out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
        uint32_t hex4() {
            if (end - cur < 4) fail("обрыв в \\u");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) {
                char c = *cur++;
                v <<= 4;
                if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
                else fail("плохая цифра в \\u");
            }
            return v;
        }
        std::string string() {
            if (cur == end || *cur != '"') fail("ожидалась строка");
            ++cur;
            std::string out;
            while (true) {
                if (cur == end) fail("строка не закрыта");
                char c = *cur++;
                if (c == '"') break;
                if (c != '\\') { out.push_back(c); continue; }
                if (cur == end) fail("обрыв после \\");
                char e = *cur++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'u': {
                        uint32_t cp = hex4();
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            if (end - cur >= 6 && cur[0] == '\\' && cur[1] == 'u') {
                                cur += 2;
                                uint32_t lo = hex4();
                                if (lo >= 0xDC00 && lo <= 0xDFFF)
                                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                else
                                    cp = 0xFFFD;
                            } else {
                                cp = 0xFFFD;
                            }
                        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                            cp = 0xFFFD;
                        }
                        put_utf8(out, cp);
                        break;
                    }
                    default: fail("неизвестная экранировка");
                }
            }
            return out;
        }
        Json value(int depth) {
            if (depth > 200) fail("слишком глубокая вложенность");
            if (cur == end) fail("неожиданный конец");
            char c = *cur;
            if (c == '{') {
                ++cur;
                Json obj = Json::object();
                ws();
                if (cur != end && *cur == '}') { ++cur; return obj; }
                while (true) {
                    ws();
                    std::string k = string();
                    ws();
                    if (cur == end || *cur != ':') fail("ожидалось ':'");
                    ++cur;
                    ws();
                    obj.o_.emplace_back(std::move(k), value(depth + 1));
                    ws();
                    if (cur == end) fail("объект не закрыт");
                    if (*cur == ',') { ++cur; continue; }
                    if (*cur == '}') { ++cur; break; }
                    fail("ожидалось ',' или '}'");
                }
                return obj;
            }
            if (c == '[') {
                ++cur;
                Json arr = Json::array();
                ws();
                if (cur != end && *cur == ']') { ++cur; return arr; }
                while (true) {
                    ws();
                    arr.a_.push_back(value(depth + 1));
                    ws();
                    if (cur == end) fail("массив не закрыт");
                    if (*cur == ',') { ++cur; continue; }
                    if (*cur == ']') { ++cur; break; }
                    fail("ожидалось ',' или ']'");
                }
                return arr;
            }
            if (c == '"') return Json(string());
            if (lit("true")) return Json(true);
            if (lit("false")) return Json(false);
            if (lit("null")) return Json();
            if (c == '-' || (c >= '0' && c <= '9')) {
                const char* s = cur;
                if (*cur == '-') ++cur;
                while (cur != end && ((*cur >= '0' && *cur <= '9') || *cur == '.' || *cur == 'e' ||
                                      *cur == 'E' || *cur == '+' || *cur == '-'))
                    ++cur;
                std::string num(s, cur);
                char* ep = nullptr;
                double v = std::strtod(num.c_str(), &ep);
                if (ep == num.c_str() || *ep != '\0') fail("плохое число");
                return Json(v);
            }
            fail("неожиданный символ");
        }
    };

    Type t_;
    bool b_ = false;
    double n_ = 0;
    std::string s_;
    std::vector<Json> a_;
    std::vector<Member> o_;
};

}  // namespace pa
