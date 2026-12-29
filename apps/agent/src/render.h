#pragma once
// Отрисовка текста для терминала: тема, перенос строк с учётом стилей и ширины символов,
// упрощённая разметка Markdown, показ диффа. Только функции над строками — без ввода-вывода.

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "diff.h"
#include "util.h"

namespace pa {

struct Theme {
    bool color = true;
    bool truecolor = true;
    bool rich = true;  // можно ли рисовать символы за пределами базового набора консоли Windows

    std::string fg(int r, int g, int b) const {
        if (!color) return std::string();
        if (truecolor) return "\x1b[38;2;" + std::to_string(r) + ";" + std::to_string(g) + ";" + std::to_string(b) + "m";
        return "\x1b[38;5;" + std::to_string(cube(r, g, b)) + "m";
    }
    std::string bg(int r, int g, int b) const {
        if (!color) return std::string();
        if (truecolor) return "\x1b[48;2;" + std::to_string(r) + ";" + std::to_string(g) + ";" + std::to_string(b) + "m";
        return "\x1b[48;5;" + std::to_string(cube(r, g, b)) + "m";
    }
    static int cube(int r, int g, int b) {
        auto q = [](int v) { return v < 48 ? 0 : v < 115 ? 1 : (v - 35) / 40; };
        return 16 + 36 * q(r) + 6 * q(g) + q(b);
    }
    std::string sgr(const char* code) const { return color ? std::string("\x1b[") + code + "m" : std::string(); }

    std::string reset() const { return sgr("0"); }
    std::string bold() const { return sgr("1"); }
    std::string italic() const { return sgr("3"); }
    std::string underline() const { return sgr("4"); }
    std::string accent() const { return fg(255, 138, 48); }
    std::string accent2() const { return fg(255, 196, 84); }
    std::string dim() const { return fg(118, 126, 138); }
    std::string faint() const { return fg(78, 84, 94); }
    std::string text() const { return fg(222, 226, 232); }
    std::string green() const { return fg(96, 204, 128); }
    std::string red() const { return fg(240, 104, 104); }
    std::string blue() const { return fg(110, 170, 250); }
    std::string purple() const { return fg(178, 140, 255); }
    std::string cyan() const { return fg(92, 198, 214); }
    std::string code() const { return fg(236, 204, 140); }
    std::string bg_add() const { return bg(20, 46, 30); }
    std::string bg_del() const { return bg(58, 24, 28); }
    std::string bg_add_hl() const { return bg(34, 96, 54); }
    std::string bg_del_hl() const { return bg(124, 40, 46); }
    std::string bg_user() const { return bg(36, 38, 44); }

    const char* g_prompt() const { return rich ? "❯" : ">"; }
    const char* g_dot() const { return "●"; }
    const char* g_ok() const { return rich ? "✓" : "√"; }
    const char* g_fail() const { return rich ? "✗" : "x"; }
    const char* g_bullet() const { return "•"; }
    const char* g_bar() const { return "│"; }
    const char* g_ellipsis() const { return "…"; }
    const char* g_think() const { return rich ? "✻" : "*"; }
    const char* g_tl() const { return rich ? "╭" : "┌"; }
    const char* g_tr() const { return rich ? "╮" : "┐"; }
    const char* g_bl() const { return rich ? "╰" : "└"; }
    const char* g_br() const { return rich ? "╯" : "┘"; }
    const char* g_h() const { return "─"; }
    const char* spinner(size_t tick) const {
        static const char* rich_frames[] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
        static const char* plain_frames[] = {"|", "/", "-", "\\"};
        return rich ? rich_frames[tick % 10] : plain_frames[tick % 4];
    }
};

inline std::string repeat_str(const char* s, int n) {
    std::string out;
    for (int i = 0; i < n; ++i) out += s;
    return out;
}

// Убирает управляющие символы, которые могут сломать вывод, и разворачивает табуляцию.
inline std::string clean_line(const std::string& s, int tab = 4) {
    std::string out;
    int col = 0;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '\t') {
            int n = tab - (col % tab);
            out.append(static_cast<size_t>(n), ' ');
            col += n;
            ++i;
        } else if (c == 0x1b) {
            // Управляющая последовательность из чужого текста (цвета компилятора, заголовок окна)
            // убирается целиком: иначе на экране остаётся мусор вида «[31m».
            ++i;
            if (i >= s.size()) break;
            if (s[i] == '[') {
                ++i;
                while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7e)) ++i;
                if (i < s.size()) ++i;
            } else if (s[i] == ']') {
                ++i;
                while (i < s.size() && s[i] != '\x07' && !(s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '\\')) ++i;
                if (i < s.size()) i += s[i] == '\x07' ? 1 : 2;
            } else {
                ++i;
            }
        } else if (c < 0x20 || c == 0x7f) {
            ++i;
        } else {
            size_t j = i;
            uint32_t cp = utf8_next(s, j);
            out.append(s, i, j - i);
            col += cp_width(cp);
            i = j;
        }
    }
    return out;
}

// Обрезает строку до ширины, добавляя многоточие. Стили (SGR) сохраняются.
inline std::string truncate_to(const std::string& s, int width, const char* ellipsis = "…") {
    if (display_width(s) <= width) return s;
    if (width <= 1) return std::string();
    std::string out;
    int w = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\x1b') {
            size_t j = i + 1;
            if (j < s.size() && s[j] == '[') {
                ++j;
                while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7e)) ++j;
                if (j < s.size()) ++j;
            }
            out.append(s, i, j - i);
            i = j;
            continue;
        }
        size_t j = i;
        uint32_t cp = utf8_next(s, j);
        int cw = cp_width(cp);
        if (w + cw > width - 1) break;
        out.append(s, i, j - i);
        w += cw;
        i = j;
    }
    out += ellipsis;
    if (out.find('\x1b') != std::string::npos) out += "\x1b[0m";
    return out;
}

// Перенос по словам. Каждая строка результата не шире width; стили, действующие на границе,
// закрываются в конце строки и открываются заново в начале следующей.
// first_prefix / next_prefix — готовые (возможно, цветные) отступы первой и следующих строк.
inline std::vector<std::string> wrap_styled(const std::string& s, int width, const std::string& first_prefix = std::string(),
                                            const std::string& next_prefix = std::string()) {
    std::vector<std::string> out;
    if (width < 4) width = 4;
    struct Cell { std::string bytes; int w; bool space; std::string style_before; };
    std::vector<Cell> cells;
    std::string pending_style;
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '\x1b') {
            size_t j = i + 1;
            if (j < s.size() && s[j] == '[') {
                ++j;
                while (j < s.size() && !(s[j] >= 0x40 && s[j] <= 0x7e)) ++j;
                if (j < s.size()) ++j;
            }
            pending_style.append(s, i, j - i);
            i = j;
            continue;
        }
        size_t j = i;
        uint32_t cp = utf8_next(s, j);
        Cell c;
        c.bytes.assign(s, i, j - i);
        c.w = cp_width(cp);
        c.space = cp == ' ';
        c.style_before = pending_style;
        pending_style.clear();
        cells.push_back(c);
        i = j;
    }
    std::string active;  // стили, действующие в текущей точке
    auto apply = [&](const std::string& st) {
        if (st.empty()) return;
        // Сброс обнуляет накопленное; всё, что после него, копится заново.
        size_t r = st.rfind("\x1b[0m");
        if (r != std::string::npos) active = st.substr(r + 4);
        else active += st;
    };
    size_t pos = 0;
    bool first = true;
    while (pos < cells.size() || first) {
        const std::string& prefix = first ? first_prefix : next_prefix;
        int avail = width - display_width(prefix);
        if (avail < 2) avail = 2;
        // Сколько клеток помещается.
        size_t end = pos;
        int w = 0;
        size_t last_space = std::string::npos;
        while (end < cells.size() && w + cells[end].w <= avail) {
            if (cells[end].space) last_space = end;
            w += cells[end].w;
            ++end;
        }
        size_t brk = end, next = end;
        if (end < cells.size()) {
            if (cells[end].space) {
                next = end + 1;  // пробел на границе съедаем
            } else if (last_space != std::string::npos && last_space > pos) {
                brk = last_space;
                next = last_space + 1;
            }
            if (brk == pos && next == pos) { brk = pos + 1; next = pos + 1; }  // хоть один символ за шаг
        }
        std::string line = prefix + active;
        for (size_t k = pos; k < brk; ++k) {
            line += cells[k].style_before;
            apply(cells[k].style_before);
            line += cells[k].bytes;
        }
        for (size_t k = brk; k < next; ++k) apply(cells[k].style_before);
        if (next >= cells.size() && !pending_style.empty()) line += pending_style;
        if (line.find('\x1b') != std::string::npos) line += "\x1b[0m";
        out.push_back(line);
        pos = next;
        first = false;
        if (pos >= cells.size()) break;
    }
    return out;
}

// ---------- Markdown ----------

// Разметка внутри строки: `код`, **жирный**, *курсив*. base — стиль, к которому надо вернуться.
inline std::string md_inline(const std::string& s, const Theme& th, const std::string& base) {
    if (!th.color) return s;
    std::string out;
    size_t i = 0;
    auto restore = [&] { return th.reset() + base; };
    while (i < s.size()) {
        if (s[i] == '`') {
            size_t e = s.find('`', i + 1);
            if (e != std::string::npos && e > i + 1) {
                out += th.code() + s.substr(i + 1, e - i - 1) + restore();
                i = e + 1;
                continue;
            }
        }
        if (s.compare(i, 2, "**") == 0) {
            size_t e = s.find("**", i + 2);
            if (e != std::string::npos && e > i + 2 && s[i + 2] != ' ') {
                out += th.bold() + md_inline(s.substr(i + 2, e - i - 2), th, base + th.bold()) + restore();
                i = e + 2;
                continue;
            }
        }
        if (s[i] == '*' && i + 1 < s.size() && s[i + 1] != ' ' && s[i + 1] != '*' &&
            (i == 0 || s[i - 1] == ' ' || s[i - 1] == '(')) {
            size_t e = s.find('*', i + 1);
            if (e != std::string::npos && e > i + 1 && s[e - 1] != ' ') {
                out += th.italic() + s.substr(i + 1, e - i - 1) + restore();
                i = e + 1;
                continue;
            }
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

// Построчный разбор: помнит, открыт ли блок кода.
class MarkdownRenderer {
public:
    explicit MarkdownRenderer(const Theme& th) : th_(th) {}
    bool in_code() const { return in_code_; }

    // Превращает одну исходную строку в готовые строки экрана шириной не больше width.
    std::vector<std::string> line(const std::string& raw, int width) {
        std::string s = clean_line(raw);
        std::string t = trim(s);
        const std::string ind = "  ";
        if (starts_with(t, "```") || starts_with(t, "~~~")) {
            in_code_ = !in_code_;
            if (in_code_) {
                std::string lang = trim(t.substr(3));
                std::string head = ind + th_.faint() + th_.g_tl() + th_.g_h() + (lang.empty() ? "" : " " + lang + " ");
                int fill = width - display_width(head) - 1;
                return {head + repeat_str(th_.g_h(), fill > 0 ? (fill > 40 ? 40 : fill) : 0) + th_.reset()};
            }
            return {ind + th_.faint() + th_.g_bl() + repeat_str(th_.g_h(), 12) + th_.reset()};
        }
        if (in_code_) {
            std::string gutter = ind + th_.faint() + th_.g_bar() + th_.reset() + " ";
            return wrap_styled(th_.code() + s, width, gutter, gutter);
        }
        if (t.empty()) return {std::string()};
        // Заголовки.
        size_t hashes = 0;
        while (hashes < t.size() && t[hashes] == '#') ++hashes;
        if (hashes >= 1 && hashes <= 6 && hashes < t.size() && t[hashes] == ' ') {
            std::string style = th_.bold() + (hashes <= 2 ? th_.accent2() : th_.text());
            return wrap_styled(style + md_inline(trim(t.substr(hashes)), th_, style), width, ind, ind);
        }
        if (t == "---" || t == "***" || t == "___") {
            int n = width - 4;
            return {ind + th_.faint() + repeat_str(th_.g_h(), n > 48 ? 48 : (n > 0 ? n : 0)) + th_.reset()};
        }
        // Цитата.
        if (t[0] == '>') {
            std::string bar = ind + th_.faint() + th_.g_bar() + th_.reset() + " ";
            return wrap_styled(th_.dim() + md_inline(trim(t.substr(1)), th_, th_.dim()), width, bar, bar);
        }
        // Списки.
        size_t lead = 0;
        while (lead < s.size() && s[lead] == ' ') ++lead;
        std::string pad(lead, ' ');
        if (t.size() > 2 && (t[0] == '-' || t[0] == '*' || t[0] == '+') && t[1] == ' ') {
            std::string first = ind + pad + th_.accent() + th_.g_bullet() + th_.reset() + " ";
            return wrap_styled(md_inline(t.substr(2), th_, std::string()), width, first, ind + pad + "  ");
        }
        size_t digits = 0;
        while (digits < t.size() && t[digits] >= '0' && t[digits] <= '9') ++digits;
        if (digits > 0 && digits <= 3 && digits + 1 < t.size() && (t[digits] == '.' || t[digits] == ')') && t[digits + 1] == ' ') {
            std::string num = t.substr(0, digits + 1);
            std::string first = ind + pad + th_.accent() + num + th_.reset() + " ";
            return wrap_styled(md_inline(t.substr(digits + 2), th_, std::string()), width, first,
                               ind + pad + std::string(num.size() + 1, ' '));
        }
        return wrap_styled(md_inline(s, th_, std::string()), width, ind, ind);
    }

private:
    Theme th_;
    bool in_code_ = false;
};

// ---------- дифф ----------

inline std::vector<std::string> render_diff(const FileDiff& d, const Theme& th, int width, int max_lines) {
    std::vector<std::string> out;
    int total = 0;
    for (auto& h : d.hunks) total += static_cast<int>(h.lines.size());
    int max_no = 1;
    for (auto& h : d.hunks) max_no = std::max(max_no, std::max(h.old_start + h.old_count, h.new_start + h.new_count));
    int nw = static_cast<int>(std::to_string(max_no).size());
    int shown = 0;
    bool first_hunk = true;
    for (auto& h : d.hunks) {
        if (shown >= max_lines) break;
        if (!first_hunk) out.push_back("    " + th.faint() + std::string(static_cast<size_t>(nw), ' ') + " ⋮" + th.reset());
        first_hunk = false;
        for (auto& l : h.lines) {
            if (shown >= max_lines) break;
            ++shown;
            int no = l.op == '+' ? l.new_no : l.old_no;
            std::string num = std::to_string(no);
            num = std::string(static_cast<size_t>(nw) - num.size(), ' ') + num;
            std::string text = clean_line(l.text);
            int avail = width - 4 - nw - 4;
            if (avail < 10) avail = 10;
            std::string line = "    ";
            if (l.op == ' ') {
                line += th.faint() + num + "   " + th.reset() + th.dim() + truncate_to(text, avail) + th.reset();
            } else {
                bool add = l.op == '+';
                const std::string bgc = add ? th.bg_add() : th.bg_del();
                const std::string fgc = add ? th.green() : th.red();
                line += bgc + fgc + num + " " + (add ? "+" : "-") + " " + th.text();
                // Выделение изменившейся середины строки. Границы даны в байтах исходного текста;
                // clean_line мог его изменить, поэтому выделяем, только если он остался прежним.
                if (l.hl_from >= 0 && l.hl_to > l.hl_from && text == l.text && display_width(text) <= avail &&
                    static_cast<size_t>(l.hl_to) <= text.size()) {
                    line += text.substr(0, static_cast<size_t>(l.hl_from)) + (add ? th.bg_add_hl() : th.bg_del_hl()) +
                            text.substr(static_cast<size_t>(l.hl_from), static_cast<size_t>(l.hl_to - l.hl_from)) + bgc +
                            text.substr(static_cast<size_t>(l.hl_to));
                } else {
                    std::string cut = truncate_to(text, avail);
                    line += cut;
                    if (cut != text) line += bgc;
                }
                int used = display_width(line);
                if (th.color && used < width - 1) line += std::string(static_cast<size_t>(width - 1 - used), ' ');
                line += th.reset();
            }
            out.push_back(line);
        }
    }
    if (total > shown)
        out.push_back("    " + th.dim() + "… ещё " + plural_ru(total - shown, "строка", "строки", "строк") + " (/diff — показать целиком)" + th.reset());
    return out;
}

inline std::string fmt_count(long long n) {
    if (n < 1000) return std::to_string(n);
    char buf[32];
    if (n < 100000) std::snprintf(buf, sizeof(buf), "%.1fk", static_cast<double>(n) / 1000.0);
    else if (n < 1000000) std::snprintf(buf, sizeof(buf), "%lldk", n / 1000);
    else std::snprintf(buf, sizeof(buf), "%.1fM", static_cast<double>(n) / 1000000.0);
    return buf;
}

}  // namespace pa
