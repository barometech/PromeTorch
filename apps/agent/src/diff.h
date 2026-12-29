#pragma once
// Построчный дифф для показа правок: куски с контекстом и выделение изменений внутри строки.

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "util.h"

namespace pa {

struct DiffLine {
    char op = ' ';  // ' ' контекст, '-' удалено, '+' добавлено
    int old_no = 0;
    int new_no = 0;
    std::string text;
    // Для парных строк '-'/'+': границы изменившейся середины в байтах [from, to).
    int hl_from = -1, hl_to = -1;
};

struct Hunk {
    int old_start = 0, old_count = 0, new_start = 0, new_count = 0;
    std::vector<DiffLine> lines;
};

struct FileDiff {
    std::string path;
    bool created = false;
    bool deleted = false;
    int added = 0, removed = 0;
    std::vector<Hunk> hunks;
    bool empty() const { return added == 0 && removed == 0 && !created && !deleted; }
};

namespace detail {

// Операции над серединой (после срезания общего начала и конца): LCS-таблица,
// для очень больших кусков — «всё удалить, всё добавить».
inline void diff_middle(const std::vector<std::string>& a, size_t a0, size_t a1,
                        const std::vector<std::string>& b, size_t b0, size_t b1, std::vector<char>& ops) {
    size_t n = a1 - a0, m = b1 - b0;
    if (n == 0 || m == 0 || n * m > 6000000) {
        ops.insert(ops.end(), n, '-');
        ops.insert(ops.end(), m, '+');
        return;
    }
    std::vector<int> t((n + 1) * (m + 1), 0);
    auto at = [&](size_t i, size_t j) -> int& { return t[i * (m + 1) + j]; };
    for (size_t i = n; i-- > 0;)
        for (size_t j = m; j-- > 0;)
            at(i, j) = (a[a0 + i] == b[b0 + j]) ? at(i + 1, j + 1) + 1 : std::max(at(i + 1, j), at(i, j + 1));
    size_t i = 0, j = 0;
    while (i < n && j < m) {
        if (a[a0 + i] == b[b0 + j]) { ops.push_back(' '); ++i; ++j; }
        else if (at(i + 1, j) >= at(i, j + 1)) { ops.push_back('-'); ++i; }
        else { ops.push_back('+'); ++j; }
    }
    ops.insert(ops.end(), n - i, '-');
    ops.insert(ops.end(), m - j, '+');
}

// Общие начало и конец двух строк по границам символов UTF-8.
inline void mark_intraline(DiffLine& del, DiffLine& add) {
    const std::string& x = del.text;
    const std::string& y = add.text;
    size_t p = 0;
    size_t lim = std::min(x.size(), y.size());
    while (p < lim && x[p] == y[p]) ++p;
    while (p > 0 && p < x.size() && (static_cast<unsigned char>(x[p]) & 0xC0) == 0x80) --p;
    size_t s = 0;
    while (s < lim - p && x[x.size() - 1 - s] == y[y.size() - 1 - s]) ++s;
    while (s > 0 && (static_cast<unsigned char>(x[x.size() - s]) & 0xC0) == 0x80) --s;
    // Выделяем, только если общего достаточно: иначе строка просто другая.
    if (p + s < 3 || (p + s) * 3 < std::max(x.size(), y.size())) return;
    del.hl_from = static_cast<int>(p);
    del.hl_to = static_cast<int>(x.size() - s);
    add.hl_from = static_cast<int>(p);
    add.hl_to = static_cast<int>(y.size() - s);
}

}  // namespace detail

inline FileDiff make_diff(const std::string& path, const std::string& before, const std::string& after,
                          bool existed_before = true, int context = 3) {
    FileDiff d;
    d.path = path;
    d.created = !existed_before;
    std::vector<std::string> a = split_lines(before), b = split_lines(after);
    size_t pre = 0;
    while (pre < a.size() && pre < b.size() && a[pre] == b[pre]) ++pre;
    size_t suf = 0;
    while (suf < a.size() - pre && suf < b.size() - pre && a[a.size() - 1 - suf] == b[b.size() - 1 - suf]) ++suf;

    std::vector<char> ops(pre, ' ');
    detail::diff_middle(a, pre, a.size() - suf, b, pre, b.size() - suf, ops);
    ops.insert(ops.end(), suf, ' ');

    std::vector<DiffLine> all;
    all.reserve(ops.size());
    int ia = 0, ib = 0;
    for (char op : ops) {
        DiffLine l;
        l.op = op;
        if (op == ' ') { l.old_no = ++ia; l.new_no = ++ib; l.text = a[static_cast<size_t>(ia) - 1]; }
        else if (op == '-') { l.old_no = ++ia; l.text = a[static_cast<size_t>(ia) - 1]; ++d.removed; }
        else { l.new_no = ++ib; l.text = b[static_cast<size_t>(ib) - 1]; ++d.added; }
        all.push_back(std::move(l));
    }
    // Пары «k удалённых подряд, затем k добавленных» — выделяем изменения внутри строк.
    for (size_t i = 0; i < all.size();) {
        if (all[i].op != '-') { ++i; continue; }
        size_t ds = i;
        while (i < all.size() && all[i].op == '-') ++i;
        size_t as = i;
        while (i < all.size() && all[i].op == '+') ++i;
        if (as - ds == i - as)
            for (size_t k = 0; k < as - ds; ++k) detail::mark_intraline(all[ds + k], all[as + k]);
    }
    // Куски с контекстом.
    size_t i = 0;
    while (i < all.size()) {
        while (i < all.size() && all[i].op == ' ') ++i;
        if (i >= all.size()) break;
        size_t start = i > static_cast<size_t>(context) ? i - static_cast<size_t>(context) : 0;
        size_t end = i;
        size_t last_change = i;
        while (end < all.size()) {
            if (all[end].op != ' ') last_change = end;
            else if (end - last_change > static_cast<size_t>(context) * 2) break;
            ++end;
        }
        end = std::min(all.size(), last_change + static_cast<size_t>(context) + 1);
        Hunk h;
        for (size_t k = start; k < end; ++k) {
            const DiffLine& l = all[k];
            if (l.op != '+') { if (!h.old_count) h.old_start = l.old_no; ++h.old_count; }
            if (l.op != '-') { if (!h.new_count) h.new_start = l.new_no; ++h.new_count; }
            h.lines.push_back(l);
        }
        d.hunks.push_back(std::move(h));
        i = end;
    }
    return d;
}

// Текстовый вид (unified) — для журнала и для режима без терминала.
inline std::string diff_to_unified(const FileDiff& d) {
    std::string out = "--- " + (d.created ? std::string("/dev/null") : "a/" + d.path) + "\n+++ b/" + d.path + "\n";
    for (auto& h : d.hunks) {
        out += "@@ -" + std::to_string(h.old_start) + "," + std::to_string(h.old_count) + " +" +
               std::to_string(h.new_start) + "," + std::to_string(h.new_count) + " @@\n";
        for (auto& l : h.lines) {
            out.push_back(l.op);
            out += l.text;
            out.push_back('\n');
        }
    }
    return out;
}

}  // namespace pa
