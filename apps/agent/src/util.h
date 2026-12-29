#pragma once
// Общие мелочи: строки, UTF-8, файлы, время.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace pa {

namespace fs = std::filesystem;

// ---------- время ----------
inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// ---------- строки ----------
inline bool starts_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}
inline bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}
inline std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) ++b;
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) --e;
    return s.substr(b, e - b);
}
inline std::string to_lower_ascii(std::string s) {
    for (auto& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}
inline std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t b = 0;
    while (true) {
        size_t e = s.find(sep, b);
        if (e == std::string::npos) { out.push_back(s.substr(b)); break; }
        out.push_back(s.substr(b, e - b));
        b = e + 1;
    }
    return out;
}
// Строки текста без завершающих \n и \r. Пустой хвост после последнего \n не считается строкой.
inline std::vector<std::string> split_lines(const std::string& s) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b < s.size()) {
        size_t e = s.find('\n', b);
        if (e == std::string::npos) e = s.size();
        size_t len = e - b;
        if (len && s[b + len - 1] == '\r') --len;
        out.push_back(s.substr(b, len));
        b = e + 1;
    }
    return out;
}
inline std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}
inline size_t count_occurrences(const std::string& s, const std::string& what) {
    if (what.empty()) return 0;
    size_t n = 0, pos = 0;
    while ((pos = s.find(what, pos)) != std::string::npos) { ++n; pos += what.size(); }
    return n;
}

// ---------- UTF-8 ----------
// Декодирует один символ с позиции i, сдвигает i. Битые байты → U+FFFD по одному.
inline uint32_t utf8_next(const std::string& s, size_t& i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; return c; }
    int need = (c >= 0xF0 && c < 0xF8) ? 3 : (c >= 0xE0 && c < 0xF0) ? 2 : (c >= 0xC0 && c < 0xE0) ? 1 : -1;
    if (need < 0 || i + static_cast<size_t>(need) >= s.size()) { ++i; return 0xFFFD; }
    uint32_t cp = (need == 3) ? (c & 0x07u) : (need == 2) ? (c & 0x0Fu) : (c & 0x1Fu);
    for (int k = 1; k <= need; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
        if ((cc & 0xC0) != 0x80) { ++i; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3Fu);
    }
    i += static_cast<size_t>(need) + 1;
    return cp;
}
inline void utf8_append(std::string& out, uint32_t cp) {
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
// Длина корректного UTF-8 префикса: хвост, обрывающийся посреди символа, не входит.
// Нужна при потоковом выводе, чтобы не печатать половину символа.
inline size_t utf8_complete_prefix(const std::string& s) {
    size_t n = s.size();
    size_t back = 0;
    while (back < 4 && back < n) {
        unsigned char c = static_cast<unsigned char>(s[n - 1 - back]);
        if ((c & 0xC0) == 0x80) { ++back; continue; }
        if (c < 0x80) return n;
        size_t need = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
        return (back + 1 >= need) ? n : n - 1 - back;
    }
    return n;
}
// Ширина символа в ячейках терминала: 0 — комбинируемые, 2 — широкие (CJK, эмодзи).
inline int cp_width(uint32_t cp) {
    if (cp == 0) return 0;
    if (cp < 0x20 || (cp >= 0x7F && cp < 0xA0)) return 0;
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x200B && cp <= 0x200F) || cp == 0xFEFF ||
        (cp >= 0xFE00 && cp <= 0xFE0F) || (cp >= 0x20D0 && cp <= 0x20FF))
        return 0;
    if ((cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0xA4CF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF) ||
        (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFF60) ||
        (cp >= 0xFFE0 && cp <= 0xFFE6) || (cp >= 0x1F300 && cp <= 0x1FAFF) ||
        (cp >= 0x20000 && cp <= 0x3FFFD))
        return 2;
    return 1;
}
// Ширина строки без учёта управляющих последовательностей ANSI.
inline int display_width(const std::string& s) {
    int w = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\x1b') {
            ++i;
            if (i < s.size() && s[i] == '[') {
                ++i;
                while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
                if (i < s.size()) ++i;
            } else if (i < s.size() && s[i] == ']') {
                while (i < s.size() && s[i] != '\x07') {
                    if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '\\') { ++i; break; }
                    ++i;
                }
                if (i < s.size()) ++i;
            } else if (i < s.size()) {
                ++i;
            }
            continue;
        }
        w += cp_width(utf8_next(s, i));
    }
    return w;
}

// ---------- файлы ----------
inline fs::path u8path(const std::string& s) { return fs::u8path(s); }
inline std::string path_str(const fs::path& p) {
    std::string s = p.u8string();
    for (auto& c : s) if (c == '\\') c = '/';
    return s;
}
inline bool read_file(const fs::path& p, std::string& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}
inline bool write_file(const fs::path& p, const std::string& data) {
    std::error_code ec;
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(f);
}
// Двоичный файл: в первых 8 КБ есть нулевой байт.
inline bool looks_binary(const std::string& data) {
    size_t n = data.size() < 8192 ? data.size() : 8192;
    for (size_t i = 0; i < n; ++i) if (data[i] == '\0') return true;
    return false;
}

inline std::string human_ms(double ms) {
    char buf[32];
    if (ms < 1000) {
        std::snprintf(buf, sizeof(buf), "%.0f мс", ms);
    } else if (ms < 60000) {
        // Десятичная запятая, как принято в русском тексте.
        int tenths = static_cast<int>(ms / 100.0 + 0.5);
        std::snprintf(buf, sizeof(buf), "%d,%d с", tenths / 10, tenths % 10);
    } else {
        std::snprintf(buf, sizeof(buf), "%d мин %d с", static_cast<int>(ms / 60000), static_cast<int>(ms / 1000) % 60);
    }
    return buf;
}

// «1 строка», «3 строки», «5 строк».
inline std::string plural_ru(long long n, const char* one, const char* few, const char* many) {
    long long a = n < 0 ? -n : n;
    long long d10 = a % 10, d100 = a % 100;
    const char* w = (d10 == 1 && d100 != 11) ? one : (d10 >= 2 && d10 <= 4 && (d100 < 12 || d100 > 14)) ? few : many;
    return std::to_string(n) + " " + w;
}

// Заменяет байты, не являющиеся UTF-8, на U+FFFD: вывод команд бывает в другой кодировке.
inline std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        int need = c < 0x80 ? 0 : (c >= 0xC2 && c <= 0xDF) ? 1 : (c >= 0xE0 && c <= 0xEF) ? 2 : (c >= 0xF0 && c <= 0xF4) ? 3 : -1;
        bool ok = need >= 0 && i + static_cast<size_t>(need) < s.size() + (need == 0 ? 1 : 0);
        if (ok)
            for (int k = 1; k <= need; ++k)
                if ((static_cast<unsigned char>(s[i + static_cast<size_t>(k)]) & 0xC0) != 0x80) { ok = false; break; }
        if (ok && need == 2) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c == 0xE0 && c1 < 0xA0) || (c == 0xED && c1 > 0x9F)) ok = false;  // overlong и суррогаты
        }
        if (ok && need == 3) {
            unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c == 0xF0 && c1 < 0x90) || (c == 0xF4 && c1 > 0x8F)) ok = false;
        }
        if (ok && (c >= 0x20 || c == '\n' || c == '\t' || c == '\r')) {
            out.append(s, i, static_cast<size_t>(need) + 1);
            i += static_cast<size_t>(need) + 1;
        } else if (ok) {
            ++i;  // прочие управляющие символы выбрасываем
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

}  // namespace pa
