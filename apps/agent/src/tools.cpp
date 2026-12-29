#include "tools.h"
#include "permissions.h"

#include <chrono>
#include <thread>
#include <algorithm>
#include <cstdio>
#include <regex>

#include "proc.h"

namespace pa {

// ---------- пути ----------

fs::path resolve_path(const fs::path& root, const std::string& p) {
    fs::path in = u8path(p.empty() ? std::string(".") : p);
    fs::path abs = in.is_absolute() ? in : root / in;
    return abs.lexically_normal();
}

static bool lexically_inside(const fs::path& root, const fs::path& p) {
    fs::path rel = p.lexically_normal().lexically_relative(root.lexically_normal());
    if (rel.empty()) return false;
    std::string s = path_str(rel);
    return !(s == ".." || starts_with(s, "../"));
}

bool path_inside(const fs::path& root, const fs::path& p) {
    if (!lexically_inside(root, p)) return false;
    // Ссылка внутри проекта может вести наружу: сверяем ещё и настоящие пути.
    std::error_code e1, e2;
    fs::path real_root = fs::weakly_canonical(root, e1);
    fs::path real_p = fs::weakly_canonical(p, e2);
    if (e1 || e2) return true;  // путь не удалось раскрыть (например, нет прав) — остаётся лексическая проверка
    return lexically_inside(real_root, real_p);
}

std::string display_path(const fs::path& root, const fs::path& p) {
    if (path_inside(root, p)) {
        std::string s = path_str(p.lexically_normal().lexically_relative(root.lexically_normal()));
        return s.empty() ? "." : s;
    }
    return path_str(p);
}

// ---------- шаблоны ----------

namespace {

bool match_here(const char* p, const char* s) {
    while (*p) {
        if (p[0] == '*' && p[1] == '*') {
            const char* rest = p + 2;
            if (*rest == '/') ++rest;
            if (!*rest) return true;
            for (const char* t = s;; ++t) {
                if ((t == s || t[-1] == '/') && match_here(rest, t)) return true;
                if (!*t) return false;
            }
        }
        if (*p == '*') {
            const char* rest = p + 1;
            for (const char* t = s;; ++t) {
                if (match_here(rest, t)) return true;
                if (!*t || *t == '/') return false;
            }
        }
        if (!*s) return false;
        if (*p == '?') {
            if (*s == '/') return false;
        } else if (*p == '[') {
            const char* q = p + 1;
            bool neg = (*q == '!' || *q == '^');
            if (neg) ++q;
            bool hit = false;
            const char* first = q;
            while (*q && (*q != ']' || q == first)) {
                if (q[1] == '-' && q[2] && q[2] != ']') {
                    if (*s >= q[0] && *s <= q[2]) hit = true;
                    q += 3;
                } else {
                    if (*s == *q) hit = true;
                    ++q;
                }
            }
            if (!*q) return false;  // незакрытая скобка
            if (hit == neg || *s == '/') return false;
            p = q;
        } else if (*p != *s) {
            return false;
        }
        ++p;
        ++s;
    }
    return !*s;
}

void expand_braces(const std::string& pat, std::vector<std::string>& out) {
    size_t lb = pat.find('{');
    if (lb == std::string::npos) { out.push_back(pat); return; }
    int depth = 0;
    size_t rb = std::string::npos;
    for (size_t i = lb; i < pat.size(); ++i) {
        if (pat[i] == '{') ++depth;
        else if (pat[i] == '}' && --depth == 0) { rb = i; break; }
    }
    if (rb == std::string::npos) { out.push_back(pat); return; }
    std::string pre = pat.substr(0, lb), post = pat.substr(rb + 1), body = pat.substr(lb + 1, rb - lb - 1);
    size_t start = 0;
    depth = 0;
    for (size_t i = 0; i <= body.size(); ++i) {
        if (i < body.size() && body[i] == '{') ++depth;
        else if (i < body.size() && body[i] == '}') --depth;
        if (i == body.size() || (body[i] == ',' && depth == 0)) {
            expand_braces(pre + body.substr(start, i - start) + post, out);
            start = i + 1;
        }
    }
}

std::string norm_case(std::string s) {
#ifdef _WIN32
    return to_lower_ascii(std::move(s));
#else
    return s;
#endif
}

}  // namespace

bool glob_match(const std::string& pattern, const std::string& path) {
    std::vector<std::string> alts;
    expand_braces(pattern, alts);
    std::string p = norm_case(path);
    for (auto& a : alts) {
        std::string pat = norm_case(a);
        while (starts_with(pat, "./")) pat.erase(0, 2);
        if (pat.find('/') == std::string::npos) pat = "**/" + pat;  // «*.cpp» — на любой глубине
        if (match_here(pat.c_str(), p.c_str())) return true;
    }
    return false;
}

// ---------- проверка аргументов ----------

std::string validate_args(const Json& schema, const Json& args) {
    if (!args.is_obj()) return "аргументы должны быть JSON-объектом";
    for (auto& r : schema["required"].items())
        if (!args.has(r.as_str()) || args[r.as_str()].is_null())
            return "нет обязательного аргумента \"" + r.as_str() + "\"";
    for (auto& m : args.members()) {
        const Json& prop = schema["properties"][m.first];
        if (!prop.is_obj()) continue;
        const std::string& t = prop["type"].as_str();
        const Json& v = m.second;
        bool ok = t.empty() || (t == "string" && v.is_str()) || (t == "boolean" && v.is_bool()) ||
                  ((t == "integer" || t == "number") && v.is_num()) || (t == "array" && v.is_arr()) ||
                  (t == "object" && v.is_obj());
        if (!ok) return "аргумент \"" + m.first + "\" должен иметь тип " + t;
    }
    return std::string();
}

namespace {

struct Param {
    const char* name;
    const char* type;
    const char* desc;
    bool required;
};

Json make_schema(std::initializer_list<Param> params) {
    Json props = Json::object();
    Json req = Json::array();
    for (auto& p : params) {
        Json j = Json::object();
        j.set("type", p.type);
        j.set("description", p.desc);
        props.set(p.name, j);
        if (p.required) req.push(p.name);
    }
    Json s = Json::object();
    s.set("type", "object");
    s.set("properties", props);
    s.set("required", req);
    return s;
}

ToolResult fail(const std::string& msg) {
    ToolResult r;
    r.is_error = true;
    r.content = msg;
    r.summary = msg;
    return r;
}

bool ignored_dir(const std::string& name) {
    static const char* names[] = {".git", "node_modules", ".promecode", "__pycache__", ".venv", "venv",
                                  ".hg", ".svn", ".idea", ".vs"};
    for (auto n : names) if (name == n) return true;
    return false;
}

// Обход дерева с пропуском служебных каталогов. fn(путь, относительный путь) → false, чтобы остановиться.
template <class Fn>
void walk(const fs::path& base, const std::atomic<bool>* cancel, Fn fn) {
    std::error_code ec;
    if (fs::is_regular_file(base, ec)) {
        fn(base, path_str(base.filename()));
        return;
    }
    fs::recursive_directory_iterator it(base, fs::directory_options::skip_permission_denied, ec), end;
    while (!ec && it != end) {
        if (cancel && cancel->load()) return;
        const fs::directory_entry& e = *it;
        std::error_code e2;
        if (e.is_directory(e2)) {
            if (ignored_dir(path_str(e.path().filename()))) it.disable_recursion_pending();
        } else if (e.is_regular_file(e2)) {
            if (!fn(e.path(), path_str(e.path().lexically_relative(base)))) return;
        }
        it.increment(ec);
    }
}

std::string arg_str(const Json& a, const char* k, const std::string& def = std::string()) {
    return a[k].is_str() ? a[k].as_str() : def;
}

// ---------- read_file ----------

ToolResult tool_read_file(const Json& a, ToolContext& ctx) {
    fs::path p = resolve_path(ctx.root, arg_str(a, "path"));
    std::error_code ec;
    if (fs::is_directory(p, ec)) return fail("это каталог, а не файл: " + display_path(ctx.root, p) + " — используй list_dir");
    std::string data;
    if (!read_file(p, data)) return fail("файл не найден: " + display_path(ctx.root, p));
    if (looks_binary(data)) return fail("двоичный файл, показать нельзя: " + display_path(ctx.root, p));
    std::vector<std::string> lines = split_lines(data);
    long long offset = a["offset"].as_int(1);
    long long limit = a["limit"].as_int(2000);
    if (offset < 1) offset = 1;
    if (limit < 1) limit = 2000;
    ToolResult r;
    if (lines.empty()) {
        r.content = "(файл пуст)";
        r.summary = "пустой файл";
        return r;
    }
    if (static_cast<size_t>(offset) > lines.size())
        return fail("в файле " + std::to_string(lines.size()) + " строк, offset " + std::to_string(offset) + " за концом");
    size_t from = static_cast<size_t>(offset) - 1;
    size_t to = std::min(lines.size(), from + static_cast<size_t>(limit));
    std::string out;
    char num[32];
    for (size_t i = from; i < to; ++i) {
        std::snprintf(num, sizeof(num), "%6zu\t", i + 1);
        out += num;
        if (lines[i].size() > 2000) out += lines[i].substr(0, utf8_complete_prefix(lines[i].substr(0, 2000))) + " …[строка обрезана]";
        else out += lines[i];
        out.push_back('\n');
        if (out.size() > ctx.max_result_chars * 9 / 10) { to = i + 1; break; }
    }
    if (to < lines.size())
        out += "[показаны строки " + std::to_string(from + 1) + "–" + std::to_string(to) + " из " +
               std::to_string(lines.size()) + "; дальше — offset=" + std::to_string(to + 1) + "]\n";
    r.content = out;
    r.summary = plural_ru(static_cast<long long>(to - from), "строка", "строки", "строк") +
                (to - from < lines.size() ? " из " + std::to_string(lines.size()) : "");
    return r;
}

// ---------- list_dir ----------

ToolResult tool_list_dir(const Json& a, ToolContext& ctx) {
    fs::path p = resolve_path(ctx.root, arg_str(a, "path", "."));
    std::error_code ec;
    if (!fs::is_directory(p, ec)) return fail("каталог не найден: " + display_path(ctx.root, p));
    std::vector<std::pair<std::string, std::string>> dirs, files;
    for (fs::directory_iterator it(p, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        std::string name = path_str(it->path().filename());
        if (it->is_directory(e2)) {
            dirs.emplace_back(name + "/", "");
        } else {
            auto sz = it->file_size(e2);
            files.emplace_back(name, e2 ? std::string() : std::to_string(static_cast<unsigned long long>(sz)));
        }
    }
    std::sort(dirs.begin(), dirs.end());
    std::sort(files.begin(), files.end());
    std::string out;
    size_t shown = 0, total = dirs.size() + files.size();
    for (auto& d : dirs) { if (shown++ >= 500) break; out += d.first + "\n"; }
    for (auto& f : files) { if (shown++ >= 500) break; out += f.first + (f.second.empty() ? "" : "  (" + f.second + " байт)") + "\n"; }
    if (total > 500) out += "[показано 500 из " + std::to_string(total) + "]\n";
    ToolResult r;
    r.content = out.empty() ? "(каталог пуст)" : out;
    r.summary = plural_ru(static_cast<long long>(dirs.size()), "каталог", "каталога", "каталогов") + ", " +
                plural_ru(static_cast<long long>(files.size()), "файл", "файла", "файлов");
    return r;
}

// ---------- glob ----------

ToolResult tool_glob(const Json& a, ToolContext& ctx) {
    std::string pattern = arg_str(a, "pattern");
    fs::path base = resolve_path(ctx.root, arg_str(a, "path", "."));
    std::error_code ec;
    if (!fs::exists(base, ec)) return fail("путь не найден: " + display_path(ctx.root, base));
    struct Hit { fs::file_time_type t; std::string rel; };
    std::vector<Hit> hits;
    size_t scanned = 0;
    walk(base, ctx.cancel, [&](const fs::path& full, const std::string& rel) {
        ++scanned;
        if (glob_match(pattern, rel)) {
            std::error_code e2;
            hits.push_back({fs::last_write_time(full, e2), display_path(ctx.root, full)});
        }
        return scanned < 200000;
    });
    std::sort(hits.begin(), hits.end(), [](const Hit& x, const Hit& y) { return x.t > y.t; });
    std::string out;
    size_t n = std::min<size_t>(hits.size(), 200);
    for (size_t i = 0; i < n; ++i) out += hits[i].rel + "\n";
    if (hits.size() > n) out += "[показано " + std::to_string(n) + " из " + std::to_string(hits.size()) + ", уточни шаблон]\n";
    ToolResult r;
    r.content = hits.empty() ? "ничего не найдено" : out;
    r.summary = plural_ru(static_cast<long long>(hits.size()), "файл", "файла", "файлов");
    return r;
}

// ---------- grep ----------

ToolResult tool_grep(const Json& a, ToolContext& ctx) {
    std::string pattern = arg_str(a, "pattern");
    fs::path base = resolve_path(ctx.root, arg_str(a, "path", "."));
    std::string file_glob = arg_str(a, "glob");
    bool icase = a["ignore_case"].as_bool(false);
    long long max_results = a["max_results"].as_int(100);
    if (max_results < 1) max_results = 100;
    if (max_results > 1000) max_results = 1000;
    std::error_code ec;
    if (!fs::exists(base, ec)) return fail("путь не найден: " + display_path(ctx.root, base));
    std::regex re;
    try {
        auto flags = std::regex::ECMAScript | std::regex::optimize;
        if (icase) flags |= std::regex::icase;
        re = std::regex(pattern, flags);
    } catch (const std::regex_error& e) {
        return fail(std::string("неверное регулярное выражение: ") + e.what());
    }
    std::string out;
    long long found = 0;
    size_t files_hit = 0, scanned = 0;
    bool more = false;
    walk(base, ctx.cancel, [&](const fs::path& full, const std::string& rel) {
        if (++scanned > 200000) return false;
        if (!file_glob.empty() && !glob_match(file_glob, rel)) return true;
        std::error_code e2;
        auto sz = fs::file_size(full, e2);
        if (e2 || sz > 4u * 1024 * 1024) return true;
        std::string data;
        if (!read_file(full, data) || looks_binary(data)) return true;
        bool any = false;
        size_t line_no = 0, pos = 0;
        while (pos < data.size()) {
            size_t nl = data.find('\n', pos);
            if (nl == std::string::npos) nl = data.size();
            ++line_no;
            size_t len = nl - pos;
            if (len && data[pos + len - 1] == '\r') --len;
            if (len <= 4000) {
                bool hit = false;
                try {
                    hit = std::regex_search(data.begin() + static_cast<std::ptrdiff_t>(pos),
                                            data.begin() + static_cast<std::ptrdiff_t>(pos + len), re);
                } catch (const std::regex_error&) {
                    hit = false;  // слишком сложное сопоставление на этой строке
                }
                if (hit) {
                    if (found >= max_results) { more = true; return false; }
                    ++found;
                    any = true;
                    std::string text = data.substr(pos, len);
                    if (text.size() > 300) text = text.substr(0, utf8_complete_prefix(text.substr(0, 300))) + "…";
                    out += display_path(ctx.root, full) + ":" + std::to_string(line_no) + ": " + text + "\n";
                }
            }
            pos = nl + 1;
        }
        if (any) ++files_hit;
        return true;
    });
    if (more) out += "[найдено больше " + std::to_string(max_results) + " совпадений, уточни запрос]\n";
    ToolResult r;
    r.content = found ? out : "совпадений нет";
    r.summary = (more ? "больше " + std::to_string(found) + " совпадений" : plural_ru(found, "совпадение", "совпадения", "совпадений")) +
                " в " + plural_ru(static_cast<long long>(files_hit), "файле", "файлах", "файлах");
    return r;
}

// ---------- write_file / edit_file ----------

ToolResult finish_write(ToolContext& ctx, const fs::path& p, bool existed, const std::string& before,
                        const std::string& after, const std::string& verb) {
    if (!ctx.dry_run) {
        if (ctx.snapshots) ctx.snapshots->before_write(p);
        if (!write_file(p, after)) return fail("не удалось записать файл: " + display_path(ctx.root, p));
    }
    ToolResult r;
    r.has_diff = true;
    r.diff = make_diff(display_path(ctx.root, p), before, after, existed);
    r.summary = "+" + std::to_string(r.diff.added) + " −" + std::to_string(r.diff.removed);
    r.content = verb + " " + display_path(ctx.root, p) + " (+" + std::to_string(r.diff.added) + " -" +
                std::to_string(r.diff.removed) + " строк)";
    return r;
}

ToolResult tool_write_file(const Json& a, ToolContext& ctx) {
    fs::path p = resolve_path(ctx.root, arg_str(a, "path"));
    std::error_code ec;
    if (fs::is_directory(p, ec)) return fail("это каталог: " + display_path(ctx.root, p));
    std::string before;
    bool existed = read_file(p, before);
    return finish_write(ctx, p, existed, before, arg_str(a, "content"), existed ? "Файл перезаписан:" : "Файл создан:");
}

ToolResult tool_edit_file(const Json& a, ToolContext& ctx) {
    fs::path p = resolve_path(ctx.root, arg_str(a, "path"));
    std::string old_s = arg_str(a, "old_string"), new_s = arg_str(a, "new_string");
    bool all = a["replace_all"].as_bool(false);
    std::string before;
    if (!read_file(p, before)) return fail("файл не найден: " + display_path(ctx.root, p) + " — для нового файла используй write_file");
    if (old_s.empty()) return fail("old_string пуст; чтобы создать или переписать файл целиком, используй write_file");
    if (old_s == new_s) return fail("old_string и new_string совпадают — менять нечего");
    size_t n = count_occurrences(before, old_s);
    if (n == 0 && before.find("\r\n") != std::string::npos && old_s.find("\r\n") == std::string::npos) {
        // В файле переводы строк Windows, а модель прислала \n.
        old_s = replace_all(old_s, "\n", "\r\n");
        new_s = replace_all(new_s, "\n", "\r\n");
        n = count_occurrences(before, old_s);
    }
    if (n == 0)
        return fail("old_string не найден в " + display_path(ctx.root, p) +
                    ". Он должен совпадать с текстом файла дословно, включая пробелы и отступы. Прочитай файл заново.");
    if (n > 1 && !all)
        return fail("old_string встречается " + std::to_string(n) +
                    " раз. Добавь в него соседние строки, чтобы он стал единственным, или передай replace_all=true.");
    std::string after;
    if (all) {
        after = replace_all(before, old_s, new_s);
    } else {
        size_t pos = before.find(old_s);
        after = before.substr(0, pos) + new_s + before.substr(pos + old_s.size());
    }
    return finish_write(ctx, p, true, before, after, "Файл изменён:");
}

// ---------- run_command ----------

ToolResult start_background(const std::string& cmd, ToolContext& ctx) {
    if (!ctx.background) return fail("фоновые команды здесь недоступны");
    std::unique_ptr<BackgroundProc> proc(new BackgroundProc());
    std::string err;
    if (!proc->start(cmd, ctx.root, ctx.shell, err)) return fail(err);
    // Короткая пауза: сервер успевает подняться или упасть с ошибкой.
    for (int i = 0; i < 15 && proc->running(); ++i) {
        if (ctx.cancel && ctx.cancel->load()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::string out = proc->take_output();
    ToolResult r;
    if (!proc->running()) {
        int code = proc->exit_code();
        r.is_error = code != 0;
        r.content = out + (out.empty() || out.back() == '\n' ? "" : "\n") + "[процесс уже завершился, код выхода " +
                    std::to_string(code) + "]";
        r.summary = "завершился, код выхода " + std::to_string(code);
        return r;
    }
    std::lock_guard<std::mutex> lk(ctx.background->mu);
    BackgroundSet::Item it;
    it.id = "bg" + std::to_string(ctx.background->next_id++);
    it.command = cmd;
    r.content = "Фоновый процесс " + it.id + " запущен (PID " + std::to_string(proc->pid()) + "). Вывод и остановка — " +
                "background_command с этим id. Процесс будет остановлен в конце сессии.\n" + out;
    r.summary = it.id + " запущен";
    it.proc = std::move(proc);
    ctx.background->items.push_back(std::move(it));
    return r;
}

ToolResult tool_background_command(const Json& a, ToolContext& ctx) {
    if (!ctx.background) return fail("фоновые команды здесь недоступны");
    std::string id = arg_str(a, "id"), action = arg_str(a, "action", "output");
    if (action != "output" && action != "stop") return fail("action: output или stop");
    std::lock_guard<std::mutex> lk(ctx.background->mu);
    auto& items = ctx.background->items;
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].id != id) continue;
        BackgroundProc& p = *items[i].proc;
        ToolResult r;
        if (action == "stop") {
            p.stop();
            r.content = p.take_output() + "\n[" + id + " остановлен]";
            r.summary = id + " остановлен";
            items.erase(items.begin() + static_cast<std::ptrdiff_t>(i));
            return r;
        }
        bool alive = p.running();
        std::string out = p.take_output();
        r.content = (out.empty() ? "[нового вывода нет]" : out) + (out.empty() || out.back() == '\n' ? "" : "\n") +
                    (alive ? "[" + id + " работает]" : "[" + id + " завершился, код выхода " + std::to_string(p.exit_code()) + "]");
        r.summary = alive ? "работает" : "завершился";
        if (!alive) items.erase(items.begin() + static_cast<std::ptrdiff_t>(i));
        return r;
    }
    std::string known;
    for (auto& it : items) known += (known.empty() ? "" : ", ") + it.id;
    return fail("нет фонового процесса \"" + id + "\"" + (known.empty() ? "; фоновых процессов сейчас нет" : "; есть: " + known));
}

ToolResult tool_run_command(const Json& a, ToolContext& ctx) {
    std::string cmd = arg_str(a, "command");
    if (trim(cmd).empty()) return fail("пустая команда");
    if (a["background"].as_bool(false)) return start_background(cmd, ctx);
    long long timeout_s = a["timeout_s"].as_int(0);
    if (ctx.server_guard && ctx.background && starts_server(cmd)) {
        ToolResult r = start_background(cmd, ctx);
        r.content = "[Команда запускает сервер и сама не завершится, поэтому она запущена в фоне.]\n" + r.content;
        return r;
    }
    int timeout_ms = timeout_s > 0 ? static_cast<int>(std::min<long long>(timeout_s * 1000, std::max(1000, ctx.command_max_ms)))
                                   : ctx.command_timeout_ms;
    ProcResult pr = run_shell(cmd, ctx.root, timeout_ms, const_cast<std::atomic<bool>*>(ctx.cancel),
                              ctx.max_result_chars, ctx.shell);
    ToolResult r;
    if (!pr.error.empty()) return fail(pr.error);
    std::string out = pr.output;
    // Некорректные байты (другая кодировка консоли) не должны ломать JSON запроса.
    r.content = out;
    if (pr.timed_out) {
        r.is_error = true;
        r.content += "\n[команда остановлена: превышено время " + std::to_string(timeout_ms / 1000) +
                     " с. Сервер или другой долгий процесс запускается с background=true.]";
        r.summary = "остановлена по времени";
    } else if (pr.cancelled) {
        r.is_error = true;
        r.content += "\n[команда прервана пользователем]";
        r.summary = "прервана";
    } else {
        r.is_error = pr.exit_code != 0;
        r.content += (out.empty() || out.back() == '\n' ? "" : "\n") + std::string("[код выхода ") +
                     std::to_string(pr.exit_code) + "]";
        r.summary = "код выхода " + std::to_string(pr.exit_code);
    }
    return r;
}

std::string subject_path(const Json& a) { return arg_str(a, "path", "."); }

}  // namespace

void register_builtin_tools(ToolRegistry& reg) {
    {
        Tool t;
        t.spec.name = "read_file";
        t.spec.description = "Read a text file. Returns lines prefixed with line numbers. Use offset and limit for large files.";
        t.spec.schema = make_schema({{"path", "string", "File path, relative to the project root or absolute", true},
                                     {"offset", "integer", "First line to read, 1-based (default 1)", false},
                                     {"limit", "integer", "Maximum number of lines (default 2000)", false}});
        t.kind = ToolKind::Read;
        t.run = tool_read_file;
        t.subject = subject_path;
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "list_dir";
        t.spec.description = "List files and subdirectories of a directory (not recursive).";
        t.spec.schema = make_schema({{"path", "string", "Directory path (default: project root)", false}});
        t.kind = ToolKind::Read;
        t.run = tool_list_dir;
        t.subject = subject_path;
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "glob";
        t.spec.description = "Find files by name pattern, e.g. \"**/*.cpp\" or \"src/**/test_*.py\". Newest files first.";
        t.spec.schema = make_schema({{"pattern", "string", "Glob pattern; supports **, *, ?, [abc], {a,b}", true},
                                     {"path", "string", "Directory to search in (default: project root)", false}});
        t.kind = ToolKind::Read;
        t.run = tool_glob;
        t.subject = [](const Json& a) { return arg_str(a, "pattern"); };
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "grep";
        t.spec.description = "Search file contents with a regular expression (ECMAScript syntax). Returns path:line: text.";
        t.spec.schema = make_schema({{"pattern", "string", "Regular expression", true},
                                     {"path", "string", "File or directory to search (default: project root)", false},
                                     {"glob", "string", "Only search files matching this glob, e.g. \"*.h\"", false},
                                     {"ignore_case", "boolean", "Case-insensitive search (ASCII only)", false},
                                     {"max_results", "integer", "Maximum matches to return (default 100)", false}});
        t.kind = ToolKind::Read;
        t.run = tool_grep;
        t.subject = [](const Json& a) { return arg_str(a, "pattern"); };
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "edit_file";
        t.spec.description =
            "Replace an exact string in a file. old_string must match the file text exactly (including indentation) "
            "and be unique unless replace_all is true. Read the file first.";
        t.spec.schema = make_schema({{"path", "string", "File path", true},
                                     {"old_string", "string", "Exact text to replace", true},
                                     {"new_string", "string", "Replacement text", true},
                                     {"replace_all", "boolean", "Replace every occurrence (default false)", false}});
        t.kind = ToolKind::Write;
        t.run = tool_edit_file;
        t.subject = subject_path;
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "write_file";
        t.spec.description = "Create a file or overwrite it completely with the given content. Parent directories are created.";
        t.spec.schema = make_schema({{"path", "string", "File path", true},
                                     {"content", "string", "Full new content of the file", true}});
        t.kind = ToolKind::Write;
        t.run = tool_write_file;
        t.subject = subject_path;
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "run_command";
        t.spec.description =
            "Run a shell command in the project root and return its combined stdout and stderr with the exit code. "
            "Use it to build, run tests and inspect the repository state. Every process the command starts is stopped "
            "when the command returns; for a server or any other long-running process pass background=true: the call "
            "returns at once with an id for background_command.";
        t.spec.schema = make_schema({{"command", "string", "Command line to execute", true},
                                     {"timeout_s", "integer", "Time limit in seconds (default 120, at most 600)", false},
                                     {"background", "boolean", "Start as a background process and return immediately", false}});
        t.kind = ToolKind::Exec;
        t.run = tool_run_command;
        t.subject = [](const Json& a) { return arg_str(a, "command"); };
        reg.add(t);
    }
    {
        Tool t;
        t.spec.name = "background_command";
        t.spec.description =
            "Read the new output of a background process started with run_command(background=true), or stop it. "
            "This is the only way to stop such a process.";
        t.spec.schema = make_schema({{"id", "string", "Id returned by run_command, e.g. bg1", true},
                                     {"action", "string", "\"output\" (default) or \"stop\"", false}});
        t.kind = ToolKind::Read;
        t.run = tool_background_command;
        t.subject = [](const Json& a) { return arg_str(a, "id") + " " + arg_str(a, "action", "output"); };
        reg.add(t);
    }
}

}  // namespace pa
