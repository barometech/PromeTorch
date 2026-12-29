#pragma once
// Права на вызовы инструментов: режимы и правила allow / ask / deny.
//
// Режимы:
//   ask        — чтение внутри проекта без вопросов; правки и команды — с вопросом;
//   auto-edit  — правки файлов внутри проекта без вопросов; команды — с вопросом;
//   yolo       — всё без вопросов (кроме запрещённого правилами deny);
//   plan       — модели доступны только инструменты чтения.
// Правило — строка «инструмент» или «инструмент(шаблон)». Для файловых инструментов шаблон —
// glob пути относительно проекта, для run_command — маска всей команды (* и ?).

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "tools.h"
#include "util.h"

namespace pa {

enum class Decision { Allow, Ask, Deny };

struct Rule {
    std::string tool;
    std::string pattern;  // пусто — любой вызов инструмента

    static Rule parse(const std::string& text) {
        Rule r;
        std::string t = trim(text);
        size_t lp = t.find('(');
        if (lp != std::string::npos && !t.empty() && t.back() == ')') {
            r.tool = trim(t.substr(0, lp));
            r.pattern = trim(t.substr(lp + 1, t.size() - lp - 2));
        } else {
            r.tool = t;
        }
        return r;
    }
    std::string str() const { return pattern.empty() ? tool : tool + "(" + pattern + ")"; }
};

inline bool wild_match(const char* p, const char* s) {
    while (*p) {
        if (*p == '*') {
            while (*p == '*') ++p;
            if (!*p) return true;
            for (; *s; ++s)
                if (wild_match(p, s)) return true;
            return false;
        }
        if (!*s || (*p != '?' && *p != *s)) return false;
        ++p;
        ++s;
    }
    return !*s;
}

// Команда содержит средства оболочки, которыми можно приклеить вторую команду.
inline bool compound_command(const std::string& cmd) {
    static const char* ops[] = {"&&", "||", ";", "|", "`", "$(", "\n", ">", "<", "&"};
    for (auto op : ops)
        if (cmd.find(op) != std::string::npos) return true;
    return false;
}

inline std::vector<std::string> command_segments(const std::string& cmd) {
    std::vector<std::string> out;
    std::string cur;
    for (size_t i = 0; i < cmd.size(); ++i) {
        char c = cmd[i];
        if (c == ';' || c == '|' || c == '&' || c == '\n') {
            if (!trim(cur).empty()) out.push_back(trim(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!trim(cur).empty()) out.push_back(trim(cur));
    return out;
}

// Команды, которые обвязка не выполняет ни в одном режиме: завершение процессов по имени или
// списком (убивает чужие программы пользователя) и выключение компьютера. Пустая строка — команда
// не из этого числа. Проверяется и текст создаваемых сценариев оболочки.
// Команда ставит в систему инструменты (пакеты ОС, браузеры, глобальные утилиты), а не зависимости проекта.
// Такие команды не запрещены: обвязка напоминает модели, что ставить инструменты ради проверки нельзя.
inline bool installs_tools(const std::string& command) {
    std::string c;
    c.reserve(command.size() + 2);
    c.push_back(' ');
    for (unsigned char ch : command)
        c.push_back(ch < 0x80 ? static_cast<char>(std::tolower(ch)) : static_cast<char>(ch));
    c.push_back(' ');
    for (char& ch : c)
        if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
    auto has = [&](const char* s) { return c.find(s) != std::string::npos; };
    for (const char* s : {" apt-get install", " apt install", " apt-get download", " apk add", " yum install", " dnf install",
                          " pacman -s", " brew install", " choco install", " winget install", " snap install", " pipx install",
                          "playwright install", " npm install -g", " npm i -g", " npm install --global", " pnpm add -g",
                          " yarn global add", " cargo install", " go install", " dpkg -i"})
        if (has(s)) return true;
    for (const char* pip : {"pip install", "pip3 install"}) {
        size_t at = c.find(pip);
        if (at == std::string::npos) continue;
        size_t end = c.find_first_of(";|&", at);
        std::string rest = c.substr(at, end == std::string::npos ? std::string::npos : end - at) + " ";
        auto in = [&](const char* s) { return rest.find(s) != std::string::npos; };
        // зависимости самого проекта: файл требований или установка проекта из его папки
        if (in(" -r ") || in(" -r") || in("--requirement") || in(" -e ") || in("--editable") || in(" . ") || in(" .[")) continue;
        return true;
    }
    return false;
}

// Команда запускает сервер, который сам не завершится: обычной командой она не вернёт управление.
// Смотрим на последнюю часть цепочки (после &&, ;): если там узнаваемый сервер без & и без конвейера.
inline bool starts_server(const std::string& command) {
    std::string c;
    for (unsigned char ch : command)
        c.push_back(ch == '\t' || ch == '\n' || ch == '\r' ? ' ' : ch < 0x80 ? static_cast<char>(std::tolower(ch)) : static_cast<char>(ch));
    size_t cut = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        if (c[i] == ';' || (c[i] == '&' && i + 1 < c.size() && c[i + 1] == '&')) cut = i + (c[i] == ';' ? 1 : 2);
    }
    std::string last = c.substr(cut);
    while (!last.empty() && last.front() == ' ') last.erase(last.begin());
    while (!last.empty() && last.back() == ' ') last.pop_back();
    if (last.empty() || last.find_first_of("|&><") != std::string::npos) return false;   // конвейер, фон, перенаправление — так задумано
    last = " " + last + " ";
    auto has = [&](const char* s) { return last.find(s) != std::string::npos; };
    if (has(" timeout ") || has(" --help") || has(" --version") || has(" -h ")) return false;
    for (const char* s : {" -m http.server", " http-server ", " live-server ", " npx serve ", " npm start ", " npm run dev ",
                          " npm run start ", " npm run serve ", " yarn dev ", " yarn start ", " pnpm dev ", " pnpm start ",
                          " flask run ", " uvicorn ", " gunicorn ", " php -s ", " manage.py runserver ", " next dev ",
                          " npx vite ", " -m uvicorn ", " -m flask run "})
        if (has(s)) return true;
    // Свой сервер проекта: [ПЕРЕМЕННАЯ=значение ...] python|node файл, где имя файла говорит само за себя,
    // а дальше нет ничего, кроме адреса и порта (с любым другим ключом это может быть разовая проверка).
    std::vector<std::string> w;
    {
        std::string cur;
        for (char ch : last) {
            if (ch == ' ') { if (!cur.empty()) w.push_back(cur); cur.clear(); }
            else cur.push_back(ch);
        }
    }
    size_t i = 0;
    auto is_assign = [](const std::string& t) {
        size_t eq = t.find('=');
        if (eq == std::string::npos || eq == 0 || t[0] == '-') return false;
        for (size_t k = 0; k < eq; ++k)
            if (!(std::isalnum(static_cast<unsigned char>(t[k])) || t[k] == '_')) return false;
        return true;
    };
    while (i < w.size() && is_assign(w[i])) ++i;
    if (i + 1 >= w.size()) return false;
    const std::string& run = w[i];
    if (run != "python" && run != "python3" && run != "py" && run != "node" && run != "nodejs") return false;
    std::string file = w[i + 1];
    if (file.size() > 1 && (file.front() == '"' || file.front() == '\'') && file.back() == file.front()) file = file.substr(1, file.size() - 2);
    size_t slash = file.find_last_of("/\\");
    std::string base = slash == std::string::npos ? file : file.substr(slash + 1);
    size_t dot = base.rfind('.');
    if (dot == std::string::npos) return false;
    std::string ext = base.substr(dot), stem = base.substr(0, dot);
    if (ext != ".py" && ext != ".js" && ext != ".mjs" && ext != ".cjs") return false;
    bool named = stem.find("server") != std::string::npos || stem == "serve" || stem == "app" || stem == "api" ||
                 stem == "backend" || stem == "wsgi" || stem == "asgi";
    if (!named) return false;
    for (size_t k = i + 2; k < w.size(); ++k) {
        const std::string& t = w[k];
        bool number = !t.empty() && t.find_first_not_of("0123456789.:") == std::string::npos;
        bool addr = t == "--port" || t == "-p" || t == "--host" || t == "--bind" || t == "-b" || t == "localhost" ||
                    t.rfind("--port=", 0) == 0 || t.rfind("--host=", 0) == 0 || t.rfind("--bind=", 0) == 0;
        if (!number && !addr) return false;
    }
    return true;
}

// own_pid — проверка «процесс с этим номером запустила эта сессия». Задана — завершение процесса по номеру
// разрешено только для своих; не задана — номера не проверяются (остаются запреты на завершение по имени).
inline std::string dangerous_command(const std::string& command, const std::function<bool(long long)>* own_pid = nullptr) {
    std::string c;
    c.reserve(command.size());
    for (unsigned char ch : command) c.push_back(ch < 0x80 ? static_cast<char>(std::tolower(ch)) : static_cast<char>(ch));
    auto word_at = [&](size_t pos, size_t len) {
        auto is_w = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '_'; };
        return (pos == 0 || !is_w(c[pos - 1])) && (pos + len >= c.size() || !is_w(c[pos + len]));
    };
    auto has_word = [&](const char* w) {
        size_t len = std::strlen(w);
        for (size_t pos = c.find(w); pos != std::string::npos; pos = c.find(w, pos + 1))
            if (word_at(pos, len)) return true;
        return false;
    };
    auto has = [&](const char* w) { return c.find(w) != std::string::npos; };
    const std::string kill_why =
        "команда завершает процессы по имени или списком — так гибнут чужие программы пользователя. "
        "Останавливай только то, что запустил сам: фоновый процесс — через background_command (action=stop), "
        "иначе по одному конкретному PID, найденному по порту или по своему запуску";
    if (has_word("taskkill") || has_word("taskkill.exe")) {
        if (has("/im") || has("-im ") || has("/fi") || has("-fi ") || has_word("tasklist") || has("for /f") || has("for /l") ||
            has("foreach") || has("get-process") || has("wmic") || has("$(") || has("%%") || has("%~"))
            return kill_why;
    }
    if (has_word("kill") && (has_word("pgrep") || has_word("pidof") || has_word("xargs") || has("$(") || has("`") ||
                             has("kill -9 -1") || has("kill -1 ") || has("kill -kill -1") || has_word("ps")))
        return kill_why;
    if (has_word("stop-process") || has_word("spps")) {
        if (has("-name") || has("-processname") || has("get-process") || has_word("gps") || has_word("ps") || has("|"))
            return kill_why;
    }
    if (has("get-process") && has(".kill(")) return kill_why;
    if (has("win32_process") && (has("terminate") || has_word("delete") || has("remove-ciminstance"))) return kill_why;
    if (has_word("wmic") && has("process") && (has_word("delete") || has("terminate")) && !has("processid")) return kill_why;
    // Завершение по номеру: только процессы, которые запустила эта сессия.
    const std::string foreign_why =
        "команда завершает процесс по номеру, а этот процесс запущен не этой сессией либо номер нельзя проверить. "
        "Останавливай только своё: фоновый процесс — через background_command (action=stop); процесс, "
        "запущенный в этой же команде, — по $! в ней же. Чужой процесс останавливает пользователь";
    auto unquote = [](std::string t) {
        while (!t.empty() && (t.back() == '"' || t.back() == '\'' || t.back() == ',' || t.back() == ')')) t.pop_back();
        while (!t.empty() && (t.front() == '"' || t.front() == '\'' || t.front() == '(')) t.erase(t.begin());
        return t;
    };
    auto foreign_pid = [&](const std::string& tok) {   // true — завершать нельзя
        std::string t = unquote(tok);
        if (t.empty() || t.size() > 10 || t.find_first_not_of("0123456789") != std::string::npos) return true;
        long long pid = std::atoll(t.c_str());
        return pid <= 1 || !(*own_pid)(pid);
    };
    auto token_after = [&](size_t pos) {
        while (pos < c.size() && (c[pos] == ' ' || c[pos] == '=' || c[pos] == ':')) ++pos;
        size_t e = pos;
        while (e < c.size() && c[e] != ' ' && c[e] != ';' && c[e] != '&' && c[e] != '|' && c[e] != '\n') ++e;
        return c.substr(pos, e - pos);
    };
    if (own_pid) {
        if (has_word("taskkill") || has_word("taskkill.exe"))
            for (const char* key : {"/pid", "-pid"})
                for (size_t pos = c.find(key); pos != std::string::npos; pos = c.find(key, pos + 1))
                    if (foreign_pid(token_after(pos + 4))) return foreign_why;
        if (has_word("stop-process") || has_word("spps") || has("kill -id")) {
            const bool passthru = has("start-process") && has("-passthru");   // номер получен от своего же запуска
            for (size_t pos = c.find(" -id"); pos != std::string::npos; pos = c.find(" -id", pos + 1)) {
                if (pos + 4 < c.size() && c[pos + 4] != ' ') continue;
                std::string list = token_after(pos + 4);
                size_t from = 0;
                while (from <= list.size()) {
                    size_t comma = list.find(',', from);
                    std::string one = list.substr(from, comma == std::string::npos ? std::string::npos : comma - from);
                    if (!one.empty() && one[0] == '$') {
                        if (!passthru) return foreign_why;
                    } else if (foreign_pid(one)) {
                        return foreign_why;
                    }
                    if (comma == std::string::npos) break;
                    from = comma + 1;
                }
            }
        }
        for (const char* sp : {"stop-process ", "spps "})   // номер без ключа: Stop-Process 1234
            for (size_t pos = c.find(sp); pos != std::string::npos; pos = c.find(sp, pos + 1)) {
                std::string list = token_after(pos + std::strlen(sp));
                if (list.empty() || !std::isdigit(static_cast<unsigned char>(unquote(list)[0] ? unquote(list)[0] : 'x'))) continue;
                size_t from = 0;
                while (from <= list.size()) {
                    size_t comma = list.find(',', from);
                    if (foreign_pid(list.substr(from, comma == std::string::npos ? std::string::npos : comma - from))) return foreign_why;
                    if (comma == std::string::npos) break;
                    from = comma + 1;
                }
            }
        for (const char* fn : {"os.kill(", "os.killpg(", "process.kill("})   // строка кода в команде: python -c, node -e
            for (size_t pos = c.find(fn); pos != std::string::npos; pos = c.find(fn, pos + 1)) {
                size_t b = pos + std::strlen(fn);
                while (b < c.size() && c[b] == ' ') ++b;
                size_t e = b;
                while (e < c.size() && std::isdigit(static_cast<unsigned char>(c[e]))) ++e;
                if (e > b && foreign_pid(c.substr(b, e - b))) return foreign_why;
            }
        if (has_word("wmic") && has("processid") && (has_word("delete") || has("terminate"))) {
            size_t pos = c.find("processid") + 9;
            while (pos < c.size() && (c[pos] == ' ' || c[pos] == '=' || c[pos] == '\'' || c[pos] == '"')) ++pos;
            size_t e = pos;
            while (e < c.size() && std::isdigit(static_cast<unsigned char>(c[e]))) ++e;
            if (foreign_pid(c.substr(pos, e - pos))) return foreign_why;
        }
        if (has("getprocessbyid") && has(".kill(")) {
            size_t pos = c.find("getprocessbyid") + 14;
            while (pos < c.size() && (c[pos] == ' ' || c[pos] == '(')) ++pos;
            size_t e = pos;
            while (e < c.size() && std::isdigit(static_cast<unsigned char>(c[e]))) ++e;
            if (foreign_pid(c.substr(pos, e - pos))) return foreign_why;
        }
    }
    // kill в оболочке POSIX: разбор целей одной команды.
    auto kill_targets_foreign = [&](const std::string& segment) {
        std::vector<std::string> w;
        std::string cur;
        for (char ch : segment + " ") {
            if (ch == ' ' || ch == '\t') { if (!cur.empty()) w.push_back(cur); cur.clear(); }
            else cur.push_back(ch);
        }
        size_t i = 0;
        while (i < w.size() && w[i] != "kill" && !(w[i].size() > 5 && w[i].compare(w[i].size() - 5, 5, "/kill") == 0)) ++i;
        if (i >= w.size()) return false;
        bool signal_seen = false, expect_signal = false, any_target = false;
        for (++i; i < w.size(); ++i) {
            std::string t = unquote(w[i]);
            if (expect_signal) { expect_signal = false; if (t == "0") return false; continue; }
            if (t == "--") { signal_seen = true; continue; }
            if (t == "-l" || t == "-L" || t == "--list" || t == "--help" || t == "-id") return false;   // -id — PowerShell, разобран выше
            if (t == "-s" || t == "-n" || t == "--signal") { expect_signal = true; signal_seen = true; continue; }
            if (!t.empty() && t[0] == '-' && !signal_seen && !any_target) {
                signal_seen = true;
                if (t == "-0") return false;   // сигнал 0 только проверяет, жив ли процесс
                continue;
            }
            any_target = true;
            if (!t.empty() && t[0] == '-') t.erase(t.begin());   // группа процессов
            if (t == "$!" || t == "$$" || (!t.empty() && t[0] == '%')) continue;   // запущено этой же командой
            if (!t.empty() && t[0] == '$') {
                std::string name = t.substr(1);
                if (!name.empty() && name.front() == '{' && name.back() == '}') name = name.substr(1, name.size() - 2);
                if (!name.empty() && has((name + "=$!").c_str())) continue;
                return true;
            }
            if (foreign_pid(t)) return true;
        }
        return false;
    };
    // Остальное — только когда слово стоит на месте команды: в тексте и в именах файлов оно безвредно.
    auto command_word = [&](std::string x) {
        x = trim(x);
        for (const char* pre : {"sudo ", "call ", "then ", "do ", "else ", "exec ", "nohup "})
            if (starts_with(x, pre)) x = trim(x.substr(std::strlen(pre)));
        size_t e = x.find_first_of(" \t");
        std::string w = e == std::string::npos ? x : x.substr(0, e);
        if (w.size() > 4 && w.compare(w.size() - 4, 4, ".exe") == 0) w.resize(w.size() - 4);
        size_t slash = w.find_last_of("/\\");
        if (slash != std::string::npos) w = w.substr(slash + 1);
        return w;
    };
    std::string seg;
    for (size_t i = 0; i <= c.size(); ++i) {
        char ch = i < c.size() ? c[i] : '\n';
        bool quote = ch == '"' || ch == '\'';
        if (quote) {
            // Кавычка открывает новую команду только после ключа оболочки: bash -c "…", cmd /c "…", powershell -Command "…".
            std::string t = trim(seg);
            bool shell_arg = false;
            for (const char* k : {" -c", " /c", " /k", " -command", " -lc"})
                if (t.size() >= std::strlen(k) && t.compare(t.size() - std::strlen(k), std::strlen(k), k) == 0) shell_arg = true;
            if (!shell_arg) { seg.push_back(ch); continue; }
            seg.clear();
            continue;
        }
        if (ch == ';' || ch == '|' || ch == '&' || ch == '\n' || ch == '(' || ch == '{') {
            std::string w = command_word(seg);
            for (const char* k : {"pkill", "killall", "killall5"})
                if (w == k) return kill_why;
            if (own_pid && w == "kill" && kill_targets_foreign(seg)) return foreign_why;
            for (const char* pw : {"shutdown", "restart-computer", "stop-computer", "reboot", "poweroff", "halt", "logoff"})
                if (w == pw) return "команда выключает или перезагружает компьютер либо завершает сеанс пользователя";
            seg.clear();
        } else {
            seg.push_back(ch);
        }
    }
    return std::string();
}

// Необратимая команда с действием за пределами проекта: выполняется только с подтверждением пользователя,
// в любом режиме и поверх правил allow. Пусто — команда обычная. root — папка проекта.
inline std::string risky_command(const std::string& command, const fs::path& root) {
    std::string c;
    for (unsigned char ch : command)
        c.push_back(ch == '\t' || ch == '\r' ? ' ' : ch < 0x80 ? static_cast<char>(std::tolower(ch)) : static_cast<char>(ch));
    std::string base = to_lower_ascii(root.generic_string());
    while (base.size() > 1 && base.back() == '/') base.pop_back();
    auto outside = [&](std::string t) {
        while (!t.empty() && (t.back() == '"' || t.back() == '\'')) t.pop_back();
        while (!t.empty() && (t.front() == '"' || t.front() == '\'')) t.erase(t.begin());
        for (char& ch : t) if (ch == '\\') ch = '/';
        if (t.empty()) return false;
        for (const char* tmp : {"/tmp/", "/var/tmp/", "$tmpdir/", "${tmpdir}/", "%temp%/", "%tmp%/", "$env:temp/", "$env:tmp/"})
            if (t.rfind(tmp, 0) == 0 && t.find("..") == std::string::npos) return false;
        if (t[0] == '~' || t.rfind("$home", 0) == 0 || t.rfind("${home}", 0) == 0 || t.rfind("%userprofile%", 0) == 0 ||
            t.rfind("$env:userprofile", 0) == 0 || t.rfind("%appdata%", 0) == 0 || t.rfind("%systemroot%", 0) == 0 ||
            t.rfind("%windir%", 0) == 0 || t.rfind("%programfiles", 0) == 0)
            return true;
        bool absolute = t[0] == '/' || (t.size() >= 2 && std::isalpha(static_cast<unsigned char>(t[0])) && t[1] == ':');
        if (absolute) {
            std::string norm = t;
            while (norm.size() > 1 && (norm.back() == '/' || norm.back() == '*')) norm.pop_back();
            if (norm.find("/..") != std::string::npos) return true;
            return !(norm.size() > base.size() && norm.compare(0, base.size(), base) == 0 && norm[base.size()] == '/');
        }
        // относительный путь: выход вверх из проекта
        size_t from = 0;
        while (from <= t.size()) {
            size_t slash = t.find('/', from);
            if (t.substr(from, slash == std::string::npos ? std::string::npos : slash - from) == "..") return true;
            if (slash == std::string::npos) break;
            from = slash + 1;
        }
        return false;
    };
    std::string seg;
    for (size_t i = 0; i <= c.size(); ++i) {
        char ch = i < c.size() ? c[i] : '\n';
        if (ch != ';' && ch != '|' && ch != '&' && ch != '\n') { seg.push_back(ch); continue; }
        std::vector<std::string> w;
        std::string cur;
        char quote = 0;
        for (char q : seg + " ") {
            if (quote) { if (q == quote) quote = 0; else cur.push_back(q); continue; }
            if (q == '"' || q == '\'') { quote = q; continue; }
            if (q == ' ') { if (!cur.empty()) w.push_back(cur); cur.clear(); }
            else cur.push_back(q);
        }
        seg.clear();
        size_t k = 0;
        while (k < w.size() && (w[k] == "sudo" || w[k] == "call" || w[k] == "exec" || w[k] == "then" || w[k] == "do")) ++k;
        if (k >= w.size()) continue;
        std::string word = w[k];
        size_t slash = word.find_last_of("/\\");
        if (slash != std::string::npos) word = word.substr(slash + 1);
        if (word.size() > 4 && word.compare(word.size() - 4, 4, ".exe") == 0) word.resize(word.size() - 4);
        std::vector<std::string> args(w.begin() + static_cast<std::ptrdiff_t>(k) + 1, w.end());
        auto has_arg = [&](const char* a) { for (auto& x : args) if (x == a) return true; return false; };
        const bool win_switches = word == "rd" || word == "rmdir" || word == "del" || word == "erase";
        auto is_flag = [&](const std::string& x) {
            if (x.empty()) return true;
            if (x[0] == '-') return true;
            return win_switches && x.size() == 2 && x[0] == '/';
        };
        bool recursive = false;
        if (word == "rm")
            for (auto& x : args)
                if ((x.size() >= 2 && x[0] == '-' && x[1] != '-' && x.find('r') != std::string::npos) || x == "--recursive" || x == "-recurse")
                    recursive = true;
        if (win_switches) recursive = has_arg("/s");
        if (word == "remove-item" || word == "ri") recursive = has_arg("-recurse") || has_arg("-r");
        if (word == "chmod" || word == "chown") recursive = has_arg("-r") || has_arg("--recursive");
        if (recursive)
            for (auto& x : args)
                if (!is_flag(x) && outside(x))
                    return (word == "chmod" || word == "chown" ? std::string("команда меняет права") : std::string("команда удаляет файлы")) +
                           " за пределами проекта (" + x + ")";
        if (word == "git" && has_arg("push")) {
            for (auto& x : args)
                if (x == "--force" || x == "-f" || x.rfind("--force-with-lease", 0) == 0 || x == "--mirror" || x == "--delete" ||
                    (x.size() > 1 && x[0] == '+') || (x.size() > 1 && x[0] == ':'))
                    return "команда переписывает или удаляет ветку на удалённом сервере";
        }
        if (word == "format" || word.rfind("mkfs", 0) == 0 || word == "diskpart" || word == "fdisk" || word == "parted" ||
            word == "wipefs" || word == "bcdedit")
            return "команда работает с разделами диска или загрузчиком";
        if (word == "dd")
            for (auto& x : args)
                if (x.rfind("of=/dev/", 0) == 0 || x.rfind("of=\\\\.\\", 0) == 0) return "команда пишет прямо на устройство";
        if (word == "reg" && (has_arg("delete") || has_arg("add") || has_arg("import"))) return "команда меняет реестр Windows";
        if ((word == "sc" && (has_arg("delete") || has_arg("stop") || has_arg("config") || has_arg("create"))) ||
            (word == "net" && (has_arg("stop") || has_arg("user") || has_arg("localgroup"))) || word == "stop-service" ||
            word == "remove-service" || word == "set-service" ||
            (word == "systemctl" && (has_arg("stop") || has_arg("disable") || has_arg("mask"))))
            return "команда меняет службы или учётные записи системы";
        if (word == "set-executionpolicy" || word == "netsh" || word == "iptables" || word == "ufw" || word == "setx")
            return "команда меняет настройки системы";
    }
    return std::string();
}

struct PermissionPolicy {
    std::string mode = "ask";
    std::vector<Rule> allow, ask, deny;

    static bool rule_hits(const Rule& r, const Tool& t, const std::string& subject) {
        if (r.tool != t.spec.name && r.tool != "*") return false;
        if (r.pattern.empty()) return true;
        if (t.kind == ToolKind::Exec) return wild_match(r.pattern.c_str(), subject.c_str());
        return glob_match(r.pattern, subject);
    }

    // subject — путь относительно проекта (для файловых инструментов) или текст команды.
    // inside_root — файловый инструмент работает внутри папки проекта.
    Decision decide(const Tool& t, const std::string& subject, bool inside_root, std::string* why = nullptr) const {
        auto say = [&](const std::string& s) { if (why) *why = s; };
        for (auto& r : deny) {
            bool hit = rule_hits(r, t, subject);
            if (!hit && t.kind == ToolKind::Exec)
                for (auto& seg : command_segments(subject))
                    if (rule_hits(r, t, seg)) { hit = true; break; }
            if (hit) { say("запрещено правилом " + r.str()); return Decision::Deny; }
        }
        if (mode == "plan" && t.kind != ToolKind::Read) {
            say("режим плана: правки и команды выключены");
            return Decision::Deny;
        }
        for (auto& r : ask)
            if (rule_hits(r, t, subject)) return Decision::Ask;
        for (auto& r : allow) {
            if (!rule_hits(r, t, subject)) continue;
            // Разрешение на «git status*» не должно пропускать «git status && rm -rf».
            if (t.kind == ToolKind::Exec && !r.pattern.empty() && r.pattern != "*" && compound_command(subject)) continue;
            return Decision::Allow;
        }
        if (mode == "yolo") return Decision::Allow;
        if (t.kind == ToolKind::Read) return inside_root ? Decision::Allow : Decision::Ask;
        if (t.kind == ToolKind::Write) return (mode == "auto-edit" && inside_root) ? Decision::Allow : Decision::Ask;
        return Decision::Ask;
    }

    // Правило, которое добавится по ответу «всегда».
    static Rule always_rule(const Tool& t, const std::string& subject, bool inside_root) {
        Rule r;
        r.tool = t.spec.name;
        if (t.kind == ToolKind::Exec) {
            std::vector<std::string> words;
            for (auto& w : split(trim(subject), ' '))
                if (!w.empty()) words.push_back(w);
            if (compound_command(subject) || words.empty()) {
                r.pattern = subject;  // составную команду разрешаем только дословно
            } else if (words.size() >= 2 && words[1][0] != '-' && words[1].find_first_of("/\\.") == std::string::npos) {
                r.pattern = words[0] + " " + words[1] + "*";
            } else {
                r.pattern = words.size() == 1 ? words[0] : words[0] + " *";
            }
        } else if (!inside_root) {
            size_t slash = subject.find_last_of('/');
            r.pattern = slash == std::string::npos ? subject : subject.substr(0, slash) + "/**";
        }
        return r;
    }
};

inline const char* next_mode(const std::string& mode) {
    if (mode == "ask") return "auto-edit";
    if (mode == "auto-edit") return "plan";
    if (mode == "plan") return "yolo";
    return "ask";
}
inline bool valid_mode(const std::string& m) { return m == "ask" || m == "auto-edit" || m == "plan" || m == "yolo"; }

}  // namespace pa
