// Сервер окна. Один рабочий поток владеет агентом; потоки соединений только
// кладут задачи в очередь, читают журнал событий и отвечают на запрос разрешения.
//
// Защита. Агент пишет файлы и запускает команды, поэтому страница, открытая
// в том же браузере на чужом сайте, не должна суметь им управлять:
//   - слушаем 127.0.0.1, другой адрес — только по явному --host;
//   - каждый запрос к /api несёт ключ запуска (cookie или Authorization);
//   - заголовок Host обязан быть нашим адресом (защита от подмены DNS);
//   - у изменяющих запросов Origin, если он есть, обязан совпадать с Host;
//   - страница отдаётся с Content-Security-Policy без встроенных скриптов.

#include "server.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "agent.h"
#include "util.h"
#include "version.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
using sock_t = SOCKET;
static const sock_t kBadSock = INVALID_SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
using sock_t = int;
static const sock_t kBadSock = -1;
static void close_sock(sock_t s) { close(s); }
#endif

namespace pa {
namespace {

std::atomic<bool> g_interrupted{false};
void on_interrupt(int) { g_interrupted.store(true); }

const size_t kMaxHeader = 64 * 1024;
const size_t kMaxBody = 8 * 1024 * 1024;
const size_t kMaxBacklog = 64 * 1024 * 1024;  // столько событий может ждать медленный клиент
const size_t kMaxToolText = 24000;            // столько вывода инструмента уходит в интерфейс
const int kMaxConnections = 64;

void net_init() {
#ifdef _WIN32
    static bool done = false;
    if (!done) {
        WSADATA d;
        WSAStartup(MAKEWORD(2, 2), &d);
        done = true;
    }
#endif
}

// 1 — есть что читать, 0 — время вышло, -1 — ошибка.
int wait_readable(sock_t s, int ms) {
    fd_set set;
    FD_ZERO(&set);
    FD_SET(s, &set);
    timeval tv;
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    int r = select(static_cast<int>(s) + 1, &set, nullptr, nullptr, &tv);
    return r > 0 ? 1 : (r == 0 ? 0 : -1);
}

bool send_all(sock_t s, const char* p, size_t n) {
    while (n > 0) {
#ifdef _WIN32
        int w = send(s, p, static_cast<int>(std::min<size_t>(n, 1u << 20)), 0);
        if (w <= 0) return false;
#else
        ssize_t w = send(s, p, n, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
        if (w <= 0) return false;
#endif
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}
bool send_all(sock_t s, const std::string& d) { return send_all(s, d.data(), d.size()); }

void set_send_timeout(sock_t s, int ms) {
#ifdef _WIN32
    DWORD v = static_cast<DWORD>(ms);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&v), sizeof(v));
#else
    timeval tv;
    tv.tv_sec = ms / 1000;
    tv.tv_usec = (ms % 1000) * 1000;
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
}

std::string random_token() {
    std::random_device rd;
    static const char* hex = "0123456789abcdef";
    std::string t;
    for (int i = 0; i < 8; ++i) {
        unsigned v = rd();
        for (int k = 0; k < 8; ++k) {
            t.push_back(hex[v & 15u]);
            v >>= 4;
        }
    }
    return t;
}

// Сравнение без раннего выхода: время не зависит от того, сколько символов совпало.
bool same_secret(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = static_cast<unsigned char>(d | (a[i] ^ b[i]));
    return d == 0;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string url_decode(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '+') {
            out.push_back(' ');
        } else if (s[i] == '%' && i + 2 < s.size() && hex_val(s[i + 1]) >= 0 && hex_val(s[i + 2]) >= 0) {
            out.push_back(static_cast<char>(hex_val(s[i + 1]) * 16 + hex_val(s[i + 2])));
            i += 2;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 302: return "Found";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 411: return "Length Required";
        case 413: return "Payload Too Large";
        case 431: return "Request Header Fields Too Large";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

const char* mime_of(const std::string& raw_name) {
    std::string name = to_lower_ascii(raw_name);
    static const struct { const char* ext; const char* type; } table[] = {
        {".html", "text/html; charset=utf-8"}, {".htm", "text/html; charset=utf-8"},
        {".js", "text/javascript; charset=utf-8"}, {".mjs", "text/javascript; charset=utf-8"},
        {".css", "text/css; charset=utf-8"}, {".svg", "image/svg+xml"}, {".json", "application/json; charset=utf-8"},
        {".png", "image/png"}, {".jpg", "image/jpeg"}, {".jpeg", "image/jpeg"}, {".gif", "image/gif"}, {".webp", "image/webp"},
        {".ico", "image/x-icon"}, {".bmp", "image/bmp"}, {".avif", "image/avif"},
        {".wav", "audio/wav"}, {".mp3", "audio/mpeg"}, {".ogg", "audio/ogg"}, {".mp4", "video/mp4"}, {".webm", "video/webm"},
        {".woff2", "font/woff2"}, {".woff", "font/woff"}, {".ttf", "font/ttf"}, {".wasm", "application/wasm"},
        {".txt", "text/plain; charset=utf-8"}, {".md", "text/plain; charset=utf-8"}, {".csv", "text/plain; charset=utf-8"},
        {".xml", "application/xml; charset=utf-8"}, {".pdf", "application/pdf"}, {".glsl", "text/plain; charset=utf-8"},
    };
    for (auto& t : table)
        if (ends_with(name, t.ext)) return t.type;
    return "application/octet-stream";
}

// Вид файла для панели «Файлы»: что с ним умеет делать страница.
const char* file_kind(const std::string& raw_name) {
    std::string name = to_lower_ascii(raw_name);
    for (const char* e : {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".avif", ".svg"})
        if (ends_with(name, e)) return "image";
    for (const char* e : {".html", ".htm"})
        if (ends_with(name, e)) return "html";
    for (const char* e : {".wav", ".mp3", ".ogg", ".mp4", ".webm", ".pdf", ".woff", ".woff2", ".ttf", ".wasm", ".zip", ".gz", ".db",
                          ".sqlite", ".exe", ".dll", ".so", ".o", ".obj", ".bin", ".gguf", ".pyc"})
        if (ends_with(name, e)) return "binary";
    if (ends_with(name, ".md")) return "markdown";
    return "text";
}

const char* kSecurityHeaders =
    "X-Content-Type-Options: nosniff\r\n"
    "Referrer-Policy: no-referrer\r\n"
    "Cross-Origin-Resource-Policy: same-origin\r\n"
    "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n";

// Файл проекта в рамке просмотра: своя «песочница» без доступа к странице окна, её cookie и API.
// Источник у такой рамки пустой, поэтому политика «только свой сайт» для подгрузки здесь не ставится.
const char* kViewHeaders =
    "X-Content-Type-Options: nosniff\r\n"
    "Referrer-Policy: no-referrer\r\n"
    "Content-Security-Policy: sandbox allow-scripts allow-forms allow-modals allow-pointer-lock; frame-ancestors 'self'\r\n";

struct Req {
    std::string method, path;
    std::map<std::string, std::string> query, headers;
    std::string body;
    bool keep_alive = true;
    const std::string& header(const std::string& k) const {
        static const std::string empty;
        auto it = headers.find(k);
        return it == headers.end() ? empty : it->second;
    }
};

// 0 — запрос прочитан; -1 — соединение закрыто или молчит; иначе — код ошибки HTTP.
int read_request(sock_t s, std::string& buf, Req& r, const std::atomic<bool>& stop) {
    size_t head_end;
    double idle_from = now_ms();
    while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeader) return 431;
        if (stop.load() || now_ms() - idle_from > 20000) return -1;
        int w = wait_readable(s, 250);
        if (w < 0) return -1;
        if (w == 0) continue;
        char tmp[8192];
        int n = static_cast<int>(recv(s, tmp, sizeof(tmp), 0));
        if (n <= 0) return -1;
        buf.append(tmp, static_cast<size_t>(n));
    }
    std::string head = buf.substr(0, head_end);
    buf.erase(0, head_end + 4);
    std::vector<std::string> lines = split(head, '\n');
    if (lines.empty()) return 400;
    std::vector<std::string> first = split(trim(lines[0]), ' ');
    if (first.size() != 3 || !starts_with(first[2], "HTTP/1.")) return 400;
    r = Req();
    r.method = first[0];
    std::string target = first[1];
    size_t qm = target.find('?');
    r.path = url_decode(target.substr(0, qm));
    if (qm != std::string::npos) {
        for (auto& kv : split(target.substr(qm + 1), '&')) {
            size_t eq = kv.find('=');
            if (kv.empty()) continue;
            r.query[url_decode(kv.substr(0, eq))] = eq == std::string::npos ? std::string() : url_decode(kv.substr(eq + 1));
        }
    }
    for (size_t i = 1; i < lines.size(); ++i) {
        size_t colon = lines[i].find(':');
        if (colon == std::string::npos) continue;
        r.headers[to_lower_ascii(trim(lines[i].substr(0, colon)))] = trim(lines[i].substr(colon + 1));
    }
    r.keep_alive = first[2] != "HTTP/1.0" && to_lower_ascii(r.header("connection")) != "close";
    if (!r.header("transfer-encoding").empty()) return 411;
    const std::string& cl = r.header("content-length");
    if (!cl.empty()) {
        if (cl.find_first_not_of("0123456789") != std::string::npos || cl.size() > 9) return 400;
        size_t need = static_cast<size_t>(std::atol(cl.c_str()));
        if (need > kMaxBody) return 413;
        double from = now_ms();
        while (buf.size() < need) {
            if (stop.load() || now_ms() - from > 30000) return -1;
            int w = wait_readable(s, 250);
            if (w < 0) return -1;
            if (w == 0) continue;
            char tmp[16384];
            int n = static_cast<int>(recv(s, tmp, sizeof(tmp), 0));
            if (n <= 0) return -1;
            buf.append(tmp, static_cast<size_t>(n));
        }
        r.body = buf.substr(0, need);
        buf.erase(0, need);
    }
    return 0;
}

bool respond(sock_t s, int code, const std::string& ctype, const std::string& body, bool keep,
             const std::string& extra = std::string(), bool view = false) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status_text(code) + "\r\n";
    h += "Content-Type: " + ctype + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Cache-Control: no-store\r\n";
    h += view ? kViewHeaders : kSecurityHeaders;
    h += extra;
    h += keep ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n";
    return send_all(s, h + body);
}

bool respond_json(sock_t s, int code, const Json& j, bool keep) {
    return respond(s, code, "application/json; charset=utf-8", j.dump(), keep);
}

Json ok_json() {
    Json j = Json::object();
    j.set("ok", true);
    return j;
}
Json err_json(const std::string& msg) {
    Json j = Json::object();
    j.set("ok", false);
    j.set("error", msg);
    return j;
}

std::string clip_utf8(const std::string& s, size_t max, bool* cut = nullptr) {
    if (s.size() <= max) {
        if (cut) *cut = false;
        return s;
    }
    if (cut) *cut = true;
    std::string head = s.substr(0, max);
    return head.substr(0, utf8_complete_prefix(head));
}

// Дифф для страницы: строки с номерами; изменившаяся часть строки — тремя кусками,
// чтобы странице не пришлось пересчитывать байтовые смещения в UTF-16.
Json diff_json(const FileDiff& d, size_t max_lines = 3000) {
    Json j = Json::object();
    j.set("path", d.path);
    j.set("created", d.created);
    j.set("deleted", d.deleted);
    j.set("added", d.added);
    j.set("removed", d.removed);
    Json hunks = Json::array();
    size_t total = 0;
    bool cut = false;
    for (auto& h : d.hunks) {
        if (cut) break;
        Json hj = Json::object();
        hj.set("old_start", h.old_start);
        hj.set("new_start", h.new_start);
        Json lines = Json::array();
        for (auto& l : h.lines) {
            if (total++ >= max_lines) { cut = true; break; }
            Json lj = Json::object();
            lj.set("o", std::string(1, l.op));
            if (l.op != '+') lj.set("a", l.old_no);
            if (l.op != '-') lj.set("b", l.new_no);
            std::string text = sanitize_utf8(l.text);
            bool hl = l.hl_from >= 0 && l.hl_to > l.hl_from && static_cast<size_t>(l.hl_to) <= l.text.size() && text.size() == l.text.size();
            if (hl) {
                Json parts = Json::array();
                parts.push(text.substr(0, static_cast<size_t>(l.hl_from)));
                parts.push(text.substr(static_cast<size_t>(l.hl_from), static_cast<size_t>(l.hl_to - l.hl_from)));
                parts.push(text.substr(static_cast<size_t>(l.hl_to)));
                lj.set("h", parts);
            } else {
                lj.set("t", text);
            }
            lines.push(lj);
        }
        hj.set("lines", lines);
        hunks.push(hj);
    }
    j.set("hunks", hunks);
    j.set("truncated", cut);
    return j;
}

std::string history_subject(const Json& args) {
    for (const char* k : {"path", "command", "pattern"})
        if (args[k].is_str()) return args[k].as_str();
    return std::string();
}

// ---------------------------------------------------------------- окно

#ifdef _WIN32
std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}
std::string env_utf8(const wchar_t* name) {
    wchar_t buf[2048];
    DWORD n = GetEnvironmentVariableW(name, buf, 2048);
    if (n == 0 || n >= 2048) return std::string();
    int len = WideCharToMultiByte(CP_UTF8, 0, buf, static_cast<int>(n), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, buf, static_cast<int>(n), &s[0], len, nullptr, nullptr);
    return s;
}
#endif

// Браузер на движке Chromium, который умеет открыть страницу отдельным окном без панелей (--app=).
// На Windows это системный Edge — тот же движок, что у WebView2.
std::string find_app_browser() {
    const char* over = std::getenv("PROMECODE_BROWSER");
    if (over && *over) return over;
    std::error_code ec;
#ifdef _WIN32
    const wchar_t* bases[] = {L"ProgramFiles(x86)", L"ProgramFiles", L"LocalAppData"};
    const char* tails[] = {"\\Microsoft\\Edge\\Application\\msedge.exe", "\\Google\\Chrome\\Application\\chrome.exe",
                           "\\Chromium\\Application\\chrome.exe"};
    for (const char* tail : tails)
        for (const wchar_t* b : bases) {
            std::string base = env_utf8(b);
            if (base.empty()) continue;
            if (fs::is_regular_file(u8path(base + tail), ec)) return base + tail;
        }
#else
    const char* path = std::getenv("PATH");
    const char* names[] = {"microsoft-edge", "microsoft-edge-stable", "chromium", "chromium-browser", "google-chrome",
                           "google-chrome-stable"};
    if (path)
        for (const char* n : names)
            for (auto& dir : split(path, ':')) {
                if (dir.empty()) continue;
                fs::path p = u8path(dir) / n;
                if (fs::is_regular_file(p, ec)) return path_str(p);
            }
#endif
    return std::string();
}

struct WindowProc {
    bool started = false;
    bool app_mode = false;  // отдельное окно без панелей; иначе — вкладка браузера по умолчанию
    std::string error;
#ifdef _WIN32
    HANDLE handle = nullptr;
#else
    pid_t pid = -1;
#endif
};

// Аргументы запуска окна — отдельной функцией, чтобы их можно было проверить без запуска.
std::vector<std::string> window_args(const std::string& url, const fs::path& profile) {
    std::vector<std::string> a = {"--app=" + url, "--user-data-dir=" + path_str(profile), "--window-size=1280,860",
                                  "--no-first-run", "--no-default-browser-check", "--disable-sync"};
    const char* extra = std::getenv("PROMECODE_BROWSER_ARGS");
    if (extra && *extra)
        for (auto& x : split(extra, ' '))
            if (!x.empty()) a.push_back(x);
    return a;
}

WindowProc open_window(const std::string& url, const fs::path& profile) {
    WindowProc w;
    std::string browser = find_app_browser();
    std::error_code ec;
    fs::create_directories(profile, ec);
#ifdef _WIN32
    if (browser.empty()) {
        HINSTANCE r = ShellExecuteW(nullptr, L"open", widen(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        w.started = reinterpret_cast<INT_PTR>(r) > 32;
        if (!w.started) w.error = "не удалось открыть браузер";
        return w;
    }
    std::wstring cmd = L"\"" + widen(browser) + L"\"";
    for (auto& a : window_args(url, profile)) cmd += L" \"" + widen(a) + L"\"";
    STARTUPINFOW si;
    std::memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi;
    std::memset(&pi, 0, sizeof(pi));
    std::vector<wchar_t> buf(cmd.begin(), cmd.end());
    buf.push_back(L'\0');
    if (!CreateProcessW(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        w.error = "не удалось запустить " + browser;
        return w;
    }
    CloseHandle(pi.hThread);
    w.handle = pi.hProcess;
    w.started = true;
    w.app_mode = true;
#else
    std::vector<std::string> args;
    if (browser.empty()) {
        args = {"xdg-open", url};
    } else {
        args.push_back(browser);
        for (auto& a : window_args(url, profile)) args.push_back(a);
        w.app_mode = true;
    }
    pid_t pid = fork();
    if (pid < 0) {
        w.error = "не удалось запустить браузер";
        return w;
    }
    if (pid == 0) {
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        if (!freopen("/dev/null", "w", stdout) || !freopen("/dev/null", "w", stderr)) _exit(127);
        execvp(argv[0], argv.data());
        _exit(127);
    }
    w.pid = pid;
    w.started = true;
#endif
    return w;
}

// true — процесс окна завершился.
bool window_exited(WindowProc& w) {
#ifdef _WIN32
    if (!w.handle) return true;
    if (WaitForSingleObject(w.handle, 0) != WAIT_OBJECT_0) return false;
    CloseHandle(w.handle);
    w.handle = nullptr;
    return true;
#else
    if (w.pid < 0) return true;
    int st = 0;
    if (waitpid(w.pid, &st, WNOHANG) == 0) return false;
    w.pid = -1;
    return true;
#endif
}

// ---------------------------------------------------------------- сервер

class Server {
public:
    Server(Agent& agent, const ServeOptions& opt) : agent_(agent), opt_(opt) {}

    int run() {
        net_init();
        token_ = opt_.token.empty() ? random_token() : opt_.token;
        view_key_ = random_token();
        if (!listen_on()) return 1;
        cookie_ = "promecode_key_" + std::to_string(port_);
        loopback_ = opt_.host == "127.0.0.1" || opt_.host == "localhost";

        agent_.on_event = [this](const AgentEvent& e) { on_event(e); };
        agent_.on_permission = [this](const PermissionRequest& r) { return ask_permission(r); };
        rebuild_log();
        recompute_changes();
        refresh_agent_meta(true);

        std::signal(SIGINT, on_interrupt);
#ifdef SIGTERM
        std::signal(SIGTERM, on_interrupt);
#endif
        std::thread worker([this] { work_loop(); });

        std::string shown_host = opt_.host == "0.0.0.0" ? "127.0.0.1" : opt_.host;
        std::string base = "http://" + shown_host + ":" + std::to_string(port_) + "/";
        std::string url = base + "?t=" + token_;
        std::printf("promecode %s · окно\n", PA_VERSION);
        std::printf("  проект  %s\n", path_str(agent_.root()).c_str());
        if (opt_.window) {
            std::printf("  адрес   %s\n", base.c_str());
        } else {
            // Ссылка с ключом: её и надо открыть в браузере. Кто видит ключ — управляет агентом.
            std::printf("  адрес   %s\n", url.c_str());
        }
        if (!loopback_)
            std::printf("  внимание: сервер слушает %s — он доступен с других устройств сети; доступ открывает только ключ из ссылки\n",
                        opt_.host.c_str());
        for (auto& w : agent_.config().warnings) std::printf("  предупреждение: %s\n", w.c_str());
        std::printf("  Ctrl+C — остановить\n");
        std::fflush(stdout);

        WindowProc win;
        double win_started = 0;
        bool watch_process = false;
        if (opt_.window) {
            fs::path profile = state_dir() / "window" / hash_of(path_str(agent_.root()));
            win = open_window(url, profile);
            if (!win.started) {
                std::printf("  окно не открылось: %s. Откройте ссылку сами: %s\n", win.error.c_str(), url.c_str());
                std::fflush(stdout);
            } else {
                win_started = now_ms();
                watch_process = win.app_mode;
            }
        }

        // Цикл приёма соединений; он же следит за окном и за Ctrl+C.
        while (!stop_.load()) {
            if (g_interrupted.load()) break;
            if (opt_.window && win.started && should_close_with_window(win, win_started, watch_process)) break;
            if (wait_readable(listen_, 200) != 1) continue;
            sockaddr_in peer;
#ifdef _WIN32
            int plen = sizeof(peer);
#else
            socklen_t plen = sizeof(peer);
#endif
            sock_t c = accept(listen_, reinterpret_cast<sockaddr*>(&peer), &plen);
            if (c == kBadSock) continue;
            if (conns_.load() >= kMaxConnections) {
                respond(c, 503, "text/plain; charset=utf-8", "слишком много соединений", false);
                close_sock(c);
                continue;
            }
            set_send_timeout(c, 15000);
            ++conns_;
            std::thread([this, c] {
                serve_connection(c);
                close_sock(c);
                --conns_;
            }).detach();
        }

        // Остановка: ход прерывается, ожидающий запрос разрешения получает отказ.
        stop_.store(true);
        agent_.cancel();
        {
            std::lock_guard<std::mutex> lk(mu_);
            cv_work_.notify_all();
            cv_subs_.notify_all();
            cv_perm_.notify_all();
        }
        worker.join();
        close_sock(listen_);
        for (int i = 0; i < 150 && conns_.load() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        agent_.on_event = nullptr;
        agent_.on_permission = nullptr;
        std::printf("остановлен\n");
        return 0;
    }

private:
    struct Sub {
        std::deque<std::string> q;
        size_t bytes = 0;
        bool dead = false;
    };
    struct Job {
        std::string what;
        std::function<void(bool run)> fn;
    };

    static std::string hash_of(const std::string& s) {
        // FNV-1a, 64 бита — только чтобы у каждого проекта была своя папка профиля окна.
        unsigned long long h = 1469598103934665603ULL;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        char buf[20];
        std::snprintf(buf, sizeof(buf), "%016llx", h);
        return buf;
    }

    bool listen_on() {
        int first = opt_.port > 0 ? opt_.port : 8722;
        int last = opt_.port > 0 ? opt_.port : 8741;
        in_addr addr;
        std::string host = opt_.host == "localhost" ? "127.0.0.1" : opt_.host;
        if (inet_pton(AF_INET, host.c_str(), &addr) != 1) {
            std::fprintf(stderr, "адрес %s не разобран: нужен IPv4, например 127.0.0.1\n", opt_.host.c_str());
            return false;
        }
        for (int p = first; p <= last; ++p) {
            sock_t s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
            if (s == kBadSock) break;
            int one = 1;
#ifdef _WIN32
            setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&one), sizeof(one));
#else
            setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#endif
            sockaddr_in sa;
            std::memset(&sa, 0, sizeof(sa));
            sa.sin_family = AF_INET;
            sa.sin_addr = addr;
            sa.sin_port = htons(static_cast<unsigned short>(p));
            if (bind(s, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0 && listen(s, 32) == 0) {
                listen_ = s;
                port_ = p;
                return true;
            }
            close_sock(s);
        }
        if (opt_.port > 0) std::fprintf(stderr, "порт %d занят\n", opt_.port);
        else std::fprintf(stderr, "нет свободного порта в диапазоне %d–%d\n", first, last);
        return false;
    }

    // Окно закрыто — программа выходит. Если процесс окна живёт сам (обычный случай), ждём его конца.
    // Если он сразу передал окно уже работающему браузеру и вышел, ориентируемся на подключения страницы.
    bool should_close_with_window(WindowProc& win, double started, bool& watch_process) {
        if (watch_process && window_exited(win)) {
            if (now_ms() - started > 4000) return true;
            watch_process = false;
        }
        if (watch_process) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return ever_connected_ && subs_.empty() && now_ms() - last_sub_gone_ > 5000;
    }

    // ------------------------------------------------------------ события

    static std::string frame(const Json& ev) { return "data: " + ev.dump() + "\n\n"; }

    void send_locked(const std::string& f) {
        for (auto& s : subs_) {
            if (s->dead) continue;
            s->q.push_back(f);
            s->bytes += f.size();
            if (s->bytes > kMaxBacklog) s->dead = true;
        }
        cv_subs_.notify_all();
    }

    // keep — событие остаётся в журнале и будет показано странице, открытой позже.
    void publish_locked(const Json& ev, bool keep = true) {
        if (keep) {
            const std::string& t = ev["type"].as_str();
            if ((t == "text_delta" || t == "thinking_delta") && !log_.empty() && log_.back()["type"].as_str() == t)
                log_.back().set("text", log_.back()["text"].as_str() + ev["text"].as_str());
            else
                log_.push_back(ev);
        }
        send_locked(frame(ev));
    }
    void publish(const Json& ev, bool keep = true) {
        std::lock_guard<std::mutex> lk(mu_);
        publish_locked(ev, keep);
    }

    Json meta_locked() {
        Json m = agent_meta_;
        m.set("type", "meta");
        m.set("mode", agent_.mode());
        m.set("busy", busy_);
        m.set("busy_what", busy_what_);
        Json q = Json::array();
        for (auto& p : prompts_) q.push(p);
        m.set("queue", q);
        m.set("permission", perm_pending_);
        m.set("clients", static_cast<long long>(subs_.size()));
        if (busy_ && busy_what_ == "turn" && turn_t0_.load() > 0) m.set("turn_ms", now_ms() - turn_t0_.load());
        return m;
    }
    void publish_meta_locked() { send_locked(frame(meta_locked())); }

    // Страница получает всё заново: так она всегда показывает то же, что знает сервер.
    void resync_locked(Sub& s) {
        s.q.clear();
        s.bytes = 0;
        Json reset = Json::object();
        reset.set("type", "reset");
        s.q.push_back(frame(reset));
        s.q.push_back(frame(meta_locked()));
        for (auto& e : log_) s.q.push_back(frame(e));
        Json ready = Json::object();
        ready.set("type", "ready");
        s.q.push_back(frame(ready));
        for (auto& f : s.q) s.bytes += f.size();
    }
    void resync_all_locked() {
        for (auto& s : subs_) resync_locked(*s);
        cv_subs_.notify_all();
    }

    // Только рабочий поток (и запуск до его старта).
    void refresh_agent_meta(bool with_sessions) {
        Json m = Json::object();
        m.set("version", PA_VERSION);
        m.set("model", agent_.model_spec());
        m.set("root", path_str(agent_.root()));
        m.set("project", path_str(agent_.root().filename()));
        m.set("session", agent_.session_id());
        m.set("context_window", agent_.context_window());
        m.set("ctx_tokens", ctx_tokens_);
        m.set("instructions", agent_.instructions_source());
        m.set("view_key", view_key_);
        Json plan = Json::array();
        for (auto& it : agent_.plan()) {
            Json pj = Json::object();
            pj.set("text", it.text);
            pj.set("status", it.status);
            plan.push(pj);
        }
        m.set("plan", plan);
        const SessionStats& st = agent_.stats();
        Json sj = Json::object();
        sj.set("turns", st.turns);
        sj.set("requests", st.requests);
        sj.set("prompt_tokens", st.prompt_tokens);
        sj.set("completion_tokens", st.completion_tokens);
        sj.set("cached_tokens", st.cached_tokens);
        sj.set("model_ms", st.model_ms);
        sj.set("tool_ms", st.tool_ms);
        sj.set("tool_calls", st.tool_calls);
        m.set("stats", sj);
        Json provs = Json::array();
        for (auto& p : agent_.config().providers) provs.push(p.first);
        m.set("providers", provs);
        if (with_sessions) {
            Json arr = Json::array();
            for (auto& s : agent_.list_sessions()) {
                Json j = Json::object();
                j.set("id", s.id);
                j.set("title", s.title);
                j.set("messages", s.messages);
                j.set("current", s.current);
                arr.push(j);
            }
            sessions_ = arr;
        }
        m.set("sessions", sessions_);
        m.set("can_undo", agent_.last_turn_with_changes() >= 0);
        std::lock_guard<std::mutex> lk(mu_);
        Json ch = Json::array();
        for (auto& d : changes_) {
            Json j = Json::object();
            j.set("path", d.path);
            j.set("added", d.added);
            j.set("removed", d.removed);
            j.set("created", d.created);
            j.set("deleted", d.deleted);
            ch.push(j);
        }
        m.set("changes", ch);
        agent_meta_ = m;
        publish_meta_locked();
    }

    void recompute_changes() {
        std::vector<FileDiff> v = agent_.session_changes();
        std::lock_guard<std::mutex> lk(mu_);
        changes_ = std::move(v);
    }

    // Журнал для страницы из сохранённой истории. Диффов в истории нет — только вызовы и их итог.
    void rebuild_log() {
        std::vector<Json> evs;
        const std::vector<Message>& msgs = agent_.messages();
        const std::vector<int>& turns = agent_.message_turns();
        bool open = false;
        auto close_turn = [&] {
            if (!open) return;
            Json e = Json::object();
            e.set("type", "turn_end");
            e.set("reason", "history");
            evs.push_back(e);
            open = false;
        };
        for (size_t i = 0; i < msgs.size(); ++i) {
            const Message& m = msgs[i];
            int turn = i < turns.size() ? turns[i] : 0;
            if (m.role == "user" && m.synthetic) {
                // Вставка обвязки (возврат приёмки, подсказка после обрыва): ход не прерывает, репликой человека не считается.
                Json e = Json::object();
                e.set("type", "notice");
                e.set("text", "обвязка вернула работу модели");
                evs.push_back(e);
            } else if (m.role == "user") {
                close_turn();
                Json e = Json::object();
                if (starts_with(m.content, "[Сводка предыдущей работы")) {
                    e.set("type", "summary");
                    e.set("text", m.content);
                } else if (starts_with(m.content, "[Пользователь откатил")) {
                    e.set("type", "notice");
                    e.set("text", "правки файлов были откачены");
                } else {
                    e.set("type", "user");
                    e.set("text", m.content);
                    e.set("turn", turn);
                    open = true;
                }
                evs.push_back(e);
            } else if (m.role == "assistant") {
                if (!m.thinking.empty()) {
                    Json e = Json::object();
                    e.set("type", "thinking_delta");
                    e.set("text", m.thinking);
                    evs.push_back(e);
                }
                if (!trim(m.content).empty()) {
                    Json e = Json::object();
                    e.set("type", "text_delta");
                    e.set("text", m.content);
                    evs.push_back(e);
                }
                Json done = Json::object();
                done.set("type", "assistant_done");
                evs.push_back(done);
                for (auto& c : m.tool_calls) {
                    Json e = Json::object();
                    e.set("type", "tool_start");
                    e.set("tool", c.name);
                    e.set("id", c.id);
                    e.set("subject", history_subject(c.args));
                    e.set("args", c.args);
                    evs.push_back(e);
                }
            } else if (m.role == "tool") {
                Json e = Json::object();
                e.set("type", "tool_end");
                e.set("tool", m.tool_name);
                e.set("id", m.tool_call_id);
                e.set("is_error", m.is_error);
                e.set("summary", "");
                bool cut = false;
                e.set("content", clip_utf8(m.content, kMaxToolText, &cut));
                e.set("content_cut", cut);
                evs.push_back(e);
            }
        }
        close_turn();
        std::lock_guard<std::mutex> lk(mu_);
        log_ = std::move(evs);
        resync_all_locked();
    }

    void on_event(const AgentEvent& e) {
        using E = AgentEvent;
        if (!e.agent.empty()) return on_sub_event(e);
        Json j = Json::object();
        bool meta = false;
        switch (e.type) {
            case E::TurnStart:
                turn_prompt_ = turn_completion_ = turn_cached_ = 0;
                turn_gen_ms_ = 0;
                turn_steps_ = 0;
                turn_t0_.store(now_ms());
                j.set("type", "turn_start");
                break;
            case E::StepStart:
                turn_steps_ = e.step;
                j.set("type", "step_start");
                j.set("step", e.step);
                break;
            case E::TextDelta:
                j.set("type", "text_delta");
                j.set("text", e.text);
                break;
            case E::ThinkingDelta:
                j.set("type", "thinking_delta");
                j.set("text", e.text);
                break;
            case E::ToolPending:
                j.set("type", "tool_pending");
                j.set("tool", e.tool);
                break;
            case E::AssistantDone:
                j.set("type", "assistant_done");
                j.set("stop_reason", e.text);
                break;
            case E::ToolStart:
                j.set("type", "tool_start");
                j.set("tool", e.tool);
                j.set("id", e.call_id);
                j.set("subject", e.subject);
                j.set("args", e.args);
                break;
            case E::ToolEnd:
                j.set("type", "tool_end");
                j.set("tool", e.tool);
                j.set("id", e.call_id);
                if (e.result) {
                    bool cut = false;
                    j.set("is_error", e.result->is_error);
                    j.set("summary", e.result->summary);
                    j.set("content", clip_utf8(e.result->content, kMaxToolText, &cut));
                    j.set("content_cut", cut);
                    j.set("ms", e.result->ms);
                    if (e.result->has_diff) {
                        j.set("diff", diff_json(e.result->diff));
                        recompute_changes();
                        meta = true;
                    }
                }
                break;
            case E::UsageUpdate:
                turn_prompt_ += e.usage.prompt_tokens;
                turn_completion_ += e.usage.completion_tokens;
                turn_cached_ += e.usage.cached_tokens;
                if (e.usage.completion_tokens > 0 && e.usage.total_ms > e.usage.ttft_ms)
                    turn_gen_ms_ += e.usage.total_ms - e.usage.ttft_ms;
                if (e.usage.prompt_tokens > 0) ctx_tokens_ = e.usage.prompt_tokens + e.usage.completion_tokens;
                j.set("type", "usage");
                j.set("prompt_tokens", e.usage.prompt_tokens);
                j.set("completion_tokens", e.usage.completion_tokens);
                j.set("cached_tokens", e.usage.cached_tokens);
                j.set("ttft_ms", e.usage.ttft_ms);
                j.set("total_ms", e.usage.total_ms);
                meta = true;
                break;
            case E::Notice:
                if (e.text.find("история сжата") != std::string::npos) {
                    ctx_tokens_ = 0;
                    meta = true;
                }
                j.set("type", "notice");
                j.set("text", e.text);
                break;
            case E::Error:
                j.set("type", "error");
                j.set("text", e.text);
                break;
            case E::PlanUpdate:
                refresh_agent_meta(false);   // список задач страница берёт из сведений о сессии
                return;
            case E::TurnEnd:
                j.set("type", "turn_end");
                j.set("reason", e.text);
                j.set("steps", turn_steps_);
                j.set("ms", now_ms() - turn_t0_.load());
                j.set("prompt_tokens", turn_prompt_);
                j.set("completion_tokens", turn_completion_);
                j.set("cached_tokens", turn_cached_);
                if (turn_gen_ms_ > 50 && turn_completion_ > 1)
                    j.set("tok_s", static_cast<double>(turn_completion_) * 1000.0 / turn_gen_ms_);
                break;
        }
        publish(j);
        if (meta) refresh_agent_meta(false);
    }

    // Работа субагента: в ленту идут только его вызовы и итог, текст остаётся в его отчёте.
    void on_sub_event(const AgentEvent& e) {
        using E = AgentEvent;
        Json j = Json::object();
        j.set("type", "agent");
        j.set("agent", e.agent);
        switch (e.type) {
            case E::ToolStart:
                j.set("kind", "tool_start");
                j.set("tool", e.tool);
                j.set("subject", clip_utf8(e.subject, 300));
                break;
            case E::ToolEnd:
                j.set("kind", "tool_end");
                j.set("tool", e.tool);
                if (e.result) {
                    j.set("is_error", e.result->is_error);
                    j.set("summary", e.result->summary);
                }
                break;
            case E::TurnEnd:
                j.set("kind", "end");
                j.set("reason", e.text);
                break;
            case E::Error:
                j.set("kind", "error");
                j.set("text", e.text);
                break;
            case E::UsageUpdate:
                turn_prompt_ += e.usage.prompt_tokens;
                turn_completion_ += e.usage.completion_tokens;
                turn_cached_ += e.usage.cached_tokens;
                return;
            default: return;
        }
        publish(j);
    }

    PermissionAnswer ask_permission(const PermissionRequest& r) {
        Json j = Json::object();
        j.set("type", "permission");
        j.set("tool", r.tool);
        j.set("kind", r.kind == ToolKind::Read ? "read" : r.kind == ToolKind::Write ? "edit" : "exec");
        j.set("subject", r.subject);
        j.set("args", r.args);
        j.set("always_label", r.always_label);
        if (!r.reason.empty()) j.set("reason", r.reason);
        if (r.has_preview) j.set("diff", diff_json(r.preview));
        std::unique_lock<std::mutex> lk(mu_);
        int id = ++perm_seq_;
        j.set("id", id);
        perm_pending_ = id;
        perm_answered_ = false;
        perm_answer_ = PermissionAnswer();
        publish_locked(j);
        publish_meta_locked();
        cv_perm_.wait(lk, [&] { return perm_answered_ || stop_.load(); });
        PermissionAnswer a = perm_answered_ ? perm_answer_ : PermissionAnswer();
        perm_pending_ = 0;
        Json d = Json::object();
        d.set("type", "permission_done");
        d.set("id", id);
        d.set("answer", a.kind == PermissionAnswer::Yes ? "yes" : a.kind == PermissionAnswer::Always ? "always" : "no");
        d.set("feedback", a.feedback);
        publish_locked(d);
        publish_meta_locked();
        return a;
    }

    // ------------------------------------------------------------ рабочий поток

    void work_loop() {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&] { return stop_.load() || !jobs_.empty() || !prompts_.empty(); });
                if (stop_.load()) {
                    // Тот, кто ждёт ответа задачи, должен его получить и при остановке.
                    std::deque<Job> rest;
                    rest.swap(jobs_);
                    lk.unlock();
                    for (auto& j : rest) j.fn(false);
                    return;
                }
                if (!jobs_.empty()) {
                    job = std::move(jobs_.front());
                    jobs_.pop_front();
                } else {
                    std::string p = prompts_.front();
                    prompts_.pop_front();
                    job.what = "turn";
                    job.fn = [this, p](bool run) {
                        if (run) do_turn(p);
                    };
                }
                busy_ = true;
                busy_what_ = job.what;
                publish_meta_locked();
            }
            job.fn(true);
            {
                std::lock_guard<std::mutex> lk(mu_);
                busy_ = false;
                busy_what_.clear();
                publish_meta_locked();
            }
        }
    }

    void do_turn(const std::string& text) {
        Json u = Json::object();
        u.set("type", "user");
        u.set("text", text);
        u.set("turn", agent_.turn_no() + 1);
        publish(u);
        agent_.run_turn(text);
        recompute_changes();
        refresh_agent_meta(true);
    }

    // Выполняет fn в рабочем потоке и ждёт. false — агент занят (или сервер останавливается).
    bool run_idle(const std::string& what, const std::function<void()>& fn) {
        std::promise<bool> done;
        std::future<bool> fut = done.get_future();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (busy_ || !jobs_.empty() || !prompts_.empty() || stop_.load()) return false;
            Job j;
            j.what = what;
            j.fn = [&fn, &done](bool run) {
                if (run) fn();
                done.set_value(run);
            };
            jobs_.push_back(std::move(j));
        }
        cv_work_.notify_all();
        return fut.get();
    }

    // ------------------------------------------------------------ соединения

    bool host_ok(const Req& r) const {
        if (!loopback_) return true;  // при явном --host имя сервера заранее неизвестно; защищает ключ
        std::string h = to_lower_ascii(r.header("host"));
        std::string p = ":" + std::to_string(port_);
        return h == "127.0.0.1" + p || h == "localhost" + p;
    }
    bool origin_ok(const Req& r) const {
        const std::string& o = r.header("origin");
        if (o.empty()) return true;  // не браузер или запрос со своей же страницы в старом браузере
        return to_lower_ascii(o) == "http://" + to_lower_ascii(r.header("host"));
    }
    bool authed(const Req& r) const {
        const std::string& a = r.header("authorization");
        if (starts_with(a, "Bearer ") && same_secret(a.substr(7), token_)) return true;
        for (auto& part : split(r.header("cookie"), ';')) {
            std::string kv = trim(part);
            size_t eq = kv.find('=');
            if (eq == std::string::npos || kv.substr(0, eq) != cookie_) continue;
            if (same_secret(kv.substr(eq + 1), token_)) return true;
        }
        return false;
    }

    bool load_asset(const std::string& name, std::string& out) const {
        if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789._-") != std::string::npos ||
            name.find("..") != std::string::npos)
            return false;
        if (!opt_.web_dir.empty()) return read_file(u8path(opt_.web_dir) / name, out);
        size_t n = 0;
        const WebAsset* a = web_assets(n);
        for (size_t i = 0; i < n; ++i)
            if (name == a[i].name) {
                out.assign(reinterpret_cast<const char*>(a[i].data), a[i].size);
                return true;
            }
        return false;
    }

    void serve_connection(sock_t s) {
        std::string buf;
        while (!stop_.load()) {
            Req r;
            int rc = read_request(s, buf, r, stop_);
            if (rc < 0) return;
            if (rc > 0) {
                respond(s, rc, "text/plain; charset=utf-8", status_text(rc), false);
                return;
            }
            bool keep = r.keep_alive;
            if (!handle(s, r, keep) || !keep) return;
        }
    }

    // false — соединение закрыть.
    bool handle(sock_t s, const Req& r, bool keep) {
        const char* text = "text/plain; charset=utf-8";
        if (!host_ok(r)) return respond(s, 403, text, "чужой адрес в заголовке Host", false) && false;

        if (!starts_with(r.path, "/api/")) {
            if (r.method != "GET" && r.method != "HEAD") return respond(s, 405, text, "только GET", keep);
            if (r.path == "/") {
                auto t = r.query.find("t");
                if (t != r.query.end()) {
                    if (!same_secret(t->second, token_))
                        return respond(s, 403, "text/html; charset=utf-8", gate_page("Ключ из ссылки не подошёл."), keep);
                    // Ключ переезжает в cookie, а из адреса убирается: он не остаётся в истории и заголовке окна.
                    std::string extra = "Set-Cookie: " + cookie_ + "=" + token_ + "; Path=/; HttpOnly; SameSite=Strict\r\nLocation: /\r\n";
                    return respond(s, 302, text, "", keep, extra);
                }
                if (!authed(r))
                    return respond(s, 401, "text/html; charset=utf-8",
                                   gate_page("Нужна ссылка с ключом: её печатает promecode при запуске."), keep);
                std::string body;
                if (!load_asset("index.html", body)) return respond(s, 404, text, "интерфейс не найден", keep);
                return respond(s, 200, mime_of("index.html"), body, keep);
            }
            if (starts_with(r.path, "/view/")) return serve_view(s, r, keep);
            std::string name = r.path.substr(1), body;
            if (!load_asset(name, body)) return respond(s, 404, text, "нет такого файла", keep);
            return respond(s, 200, mime_of(name), body, keep);
        }

        if (!authed(r)) return respond_json(s, 401, err_json("нет ключа доступа"), keep);
        if (r.method == "GET") {
            if (r.path == "/api/events") {
                stream_events(s);
                return false;
            }
            if (r.path == "/api/changes") return respond_json(s, 200, changes_json(r), keep);
            if (r.path == "/api/files") return api_files(s, r, keep);
            if (r.path == "/api/file") return api_file(s, r, keep);
            if (r.path == "/api/models") return api_models(s, keep);
            return respond_json(s, 404, err_json("нет такого адреса"), keep);
        }
        if (r.method != "POST") return respond_json(s, 405, err_json("только GET и POST"), keep);
        if (!origin_ok(r)) return respond_json(s, 403, err_json("запрос с чужой страницы"), keep);
        Json body = Json::object();
        if (!r.body.empty() && !Json::try_parse(r.body, body)) return respond_json(s, 400, err_json("тело запроса — не JSON"), keep);
        int code = 200;
        Json out = api_post(r.path, body, code);
        return respond_json(s, code, out, keep);
    }

    // Путь внутри проекта из запроса страницы; пустой путь результата — запрос отклонён.
    bool project_path(const std::string& rel, fs::path& out) const {
        if (rel.find('\0') != std::string::npos || rel.size() > 2000) return false;
        fs::path p = u8path(rel);
        if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) return false;
        for (auto& part : p)
            if (part == "..") return false;
        fs::path root = agent_.root();
        std::error_code ec;
        fs::path full = fs::weakly_canonical(root / p, ec);
        if (ec || !path_inside(fs::weakly_canonical(root, ec), full)) return false;   // ссылка наружу тоже не проходит
        out = full;
        return true;
    }

    static bool hidden_dir(const std::string& name) {
        for (const char* n : {".git", "node_modules", "__pycache__", ".promecode", ".venv", "venv", ".idea", ".vs"})
            if (name == n) return true;
        return false;
    }

    bool api_files(sock_t s, const Req& r, bool keep) {
        auto it = r.query.find("dir");
        std::string rel = it == r.query.end() ? std::string() : it->second;
        fs::path dir;
        std::error_code ec;
        if (!project_path(rel, dir) || !fs::is_directory(dir, ec)) return respond_json(s, 404, err_json("нет такой папки"), keep);
        struct Row { std::string name; bool is_dir; long long size; };
        std::vector<Row> rows;
        bool more = false;
        for (fs::directory_iterator di(dir, fs::directory_options::skip_permission_denied, ec), end; !ec && di != end; di.increment(ec)) {
            std::string name = path_str(di->path().filename());
            std::error_code e2;
            bool is_dir = di->is_directory(e2);
            if (is_dir && hidden_dir(name)) continue;
            if (rows.size() >= 1000) { more = true; break; }
            rows.push_back({sanitize_utf8(name), is_dir, is_dir ? 0 : static_cast<long long>(di->file_size(e2))});
        }
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
            if (a.is_dir != b.is_dir) return a.is_dir;
            return to_lower_ascii(a.name) < to_lower_ascii(b.name);
        });
        Json arr = Json::array();
        for (auto& row : rows) {
            Json j = Json::object();
            j.set("name", row.name);
            j.set("dir", row.is_dir);
            if (!row.is_dir) {
                j.set("size", row.size);
                j.set("kind", file_kind(row.name));
            }
            arr.push(j);
        }
        Json out = ok_json();
        out.set("dir", rel);
        out.set("entries", arr);
        out.set("more", more);
        return respond_json(s, 200, out, keep);
    }

    bool api_file(sock_t s, const Req& r, bool keep) {
        auto it = r.query.find("path");
        fs::path file;
        std::error_code ec;
        if (it == r.query.end() || !project_path(it->second, file) || !fs::is_regular_file(file, ec))
            return respond_json(s, 404, err_json("нет такого файла"), keep);
        const size_t limit = 400000;
        long long size = static_cast<long long>(fs::file_size(file, ec));
        std::string kind = file_kind(it->second);
        Json out = ok_json();
        out.set("path", it->second);
        out.set("size", size);
        out.set("kind", kind);
        if (kind != "binary" && kind != "image") {
            std::string text;
            if (size > 8 * 1024 * 1024) {
                out.set("kind", "binary");   // слишком велик для показа текстом
            } else if (!read_file(file, text)) {
                return respond_json(s, 404, err_json("файл не читается"), keep);
            } else if (text.find('\0') != std::string::npos) {
                out.set("kind", "binary");
            } else {
                bool cut = false;
                out.set("text", clip_utf8(sanitize_utf8(text), limit, &cut));
                out.set("truncated", cut);
            }
        }
        return respond_json(s, 200, out, keep);
    }

    // /view/<ключ просмотра>/<путь в проекте> — файл как есть, для рамки просмотра.
    bool serve_view(sock_t s, const Req& r, bool keep) {
        const char* text = "text/plain; charset=utf-8";
        std::string rest = r.path.substr(6);
        size_t slash = rest.find('/');
        if (slash == std::string::npos || !same_secret(rest.substr(0, slash), view_key_))
            return respond(s, 403, text, "нет доступа", keep);
        std::string rel = rest.substr(slash + 1);
        fs::path file;
        std::error_code ec;
        if (!project_path(rel, file)) return respond(s, 404, text, "нет такого файла", keep, "", true);
        if (fs::is_directory(file, ec)) file /= "index.html";
        std::string body;
        if (!fs::is_regular_file(file, ec) || fs::file_size(file, ec) > 64u * 1024 * 1024 || !read_file(file, body))
            return respond(s, 404, text, "нет такого файла", keep, "", true);
        return respond(s, 200, mime_of(path_str(file.filename())), body, keep, "", true);
    }

    static std::string gate_page(const std::string& msg) {
        return "<!doctype html><html lang=\"ru\"><meta charset=\"utf-8\"><title>promecode</title>"
               "<link rel=\"stylesheet\" href=\"/app.css\"><body class=\"gate\"><main><h1>promecode</h1><p>" +
               msg + "</p></main></body></html>";
    }

    void stream_events(sock_t s) {
        std::string head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\n"
            "X-Accel-Buffering: no\r\nConnection: close\r\n";
        head += kSecurityHeaders;
        head += "\r\nretry: 1000\n\n";
        if (!send_all(s, head)) return;
        auto sub = std::make_shared<Sub>();
        {
            std::lock_guard<std::mutex> lk(mu_);
            resync_locked(*sub);
            subs_.push_back(sub);
            ever_connected_ = true;
            publish_meta_locked();
        }
        double last_send = now_ms();
        bool alive = true;
        while (alive && !stop_.load()) {
            std::deque<std::string> out;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_subs_.wait_for(lk, std::chrono::milliseconds(500),
                                  [&] { return stop_.load() || sub->dead || !sub->q.empty(); });
                if (sub->dead) break;
                out.swap(sub->q);
                sub->bytes = 0;
            }
            if (!out.empty()) {
                std::string chunk;
                for (auto& f : out) chunk += f;
                alive = send_all(s, chunk);
                last_send = now_ms();
            } else {
                // Страницу закрыли: сокет становится читаемым, а чтение возвращает конец потока.
                if (wait_readable(s, 0) == 1) {
                    char tmp[256];
                    if (recv(s, tmp, sizeof(tmp), 0) <= 0) alive = false;
                }
                if (alive && now_ms() - last_send > 15000) {
                    alive = send_all(s, ": ping\n\n");
                    last_send = now_ms();
                }
            }
        }
        std::lock_guard<std::mutex> lk(mu_);
        subs_.erase(std::remove(subs_.begin(), subs_.end(), sub), subs_.end());
        if (subs_.empty()) last_sub_gone_ = now_ms();
        publish_meta_locked();
    }

    Json changes_json(const Req& r) {
        auto p = r.query.find("path");
        std::lock_guard<std::mutex> lk(mu_);
        Json j = Json::object();
        Json arr = Json::array();
        for (auto& d : changes_)
            if (p == r.query.end() || p->second == d.path) arr.push(diff_json(d, 20000));
        j.set("ok", true);
        j.set("files", arr);
        return j;
    }

    bool api_models(sock_t s, bool keep) {
        Json out = ok_json();
        bool ran = run_idle("models", [&] {
            std::string err;
            Json arr = Json::array();
            for (auto& m : agent_.list_models(err)) arr.push(sanitize_utf8(m));
            out.set("models", arr);
            out.set("error", err);
            out.set("current", agent_.model_spec());
        });
        if (!ran) return respond_json(s, 409, err_json("агент занят"), keep);
        return respond_json(s, 200, out, keep);
    }

    Json api_post(const std::string& path, const Json& body, int& code) {
        if (path == "/api/prompt") {
            std::string text = trim(sanitize_utf8(body["text"].as_str()));
            if (text.empty()) { code = 400; return err_json("пустой запрос"); }
            Json out = ok_json();
            {
                std::lock_guard<std::mutex> lk(mu_);
                out.set("queued", busy_ || !prompts_.empty());
                prompts_.push_back(text);
                publish_meta_locked();
            }
            cv_work_.notify_all();
            return out;
        }
        if (path == "/api/cancel") {
            agent_.cancel();
            std::lock_guard<std::mutex> lk(mu_);
            prompts_.clear();
            if (perm_pending_ && !perm_answered_) {
                perm_answer_ = PermissionAnswer();
                perm_answered_ = true;
                cv_perm_.notify_all();
            }
            publish_meta_locked();
            return ok_json();
        }
        if (path == "/api/permission") {
            std::lock_guard<std::mutex> lk(mu_);
            if (!perm_pending_ || perm_answered_ || body["id"].as_int() != perm_pending_) {
                code = 409;
                return err_json("этот запрос разрешения уже закрыт");
            }
            const std::string& a = body["answer"].as_str();
            if (a != "yes" && a != "always" && a != "no") { code = 400; return err_json("ответ: yes, always или no"); }
            perm_answer_.kind = a == "yes" ? PermissionAnswer::Yes : a == "always" ? PermissionAnswer::Always : PermissionAnswer::No;
            perm_answer_.feedback = a == "no" ? sanitize_utf8(body["feedback"].as_str()) : std::string();
            perm_answered_ = true;
            cv_perm_.notify_all();
            return ok_json();
        }
        if (path == "/api/mode") {
            const std::string& m = body["mode"].as_str();
            if (!valid_mode(m)) { code = 400; return err_json("режимы: ask, auto-edit, plan, yolo"); }
            agent_.set_mode(m);
            std::lock_guard<std::mutex> lk(mu_);
            publish_meta_locked();
            return ok_json();
        }
        if (path == "/api/queue/remove") {
            std::lock_guard<std::mutex> lk(mu_);
            long long i = body["index"].as_int(-1);
            if (i < 0 || i >= static_cast<long long>(prompts_.size())) { code = 409; return err_json("такого запроса в очереди нет"); }
            prompts_.erase(prompts_.begin() + static_cast<std::ptrdiff_t>(i));
            publish_meta_locked();
            return ok_json();
        }
        if (path == "/api/compact") {
            std::lock_guard<std::mutex> lk(mu_);
            if (busy_ || !jobs_.empty() || !prompts_.empty()) { code = 409; return err_json("агент занят"); }
            Job j;
            j.what = "compact";
            j.fn = [this](bool run) {
                if (!run) return;
                std::string rep;
                bool ok = agent_.compact(true, rep);
                Json n = Json::object();
                n.set("type", ok ? "notice" : "error");
                n.set("text", ok ? rep : "сжатие не выполнено: " + rep);
                publish(n);
                if (ok) ctx_tokens_ = 0;
                refresh_agent_meta(true);
            };
            jobs_.push_back(std::move(j));
            cv_work_.notify_all();
            code = 202;
            return ok_json();
        }

        // Остальное выполняется сразу и только когда агент свободен.
        Json out = ok_json();
        bool known = true;
        bool ran = run_idle("command", [&] {
            if (path == "/api/model") {
                std::string spec = trim(body["model"].as_str()), err;
                if (spec.find('/') == std::string::npos)
                    spec = agent_.model_spec().substr(0, agent_.model_spec().find('/')) + "/" + spec;
                if (!agent_.set_model(spec, err)) {
                    code = 400;
                    out = err_json(err);
                }
                refresh_agent_meta(false);
            } else if (path == "/api/undo") {
                int turn = agent_.last_turn_with_changes();
                std::string rep;
                bool ok = agent_.undo(rep);
                if (turn >= 0 && rep.find("история обрезана") != std::string::npos) {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (size_t i = 0; i < log_.size(); ++i)
                        if (log_[i]["type"].as_str() == "user" && log_[i]["turn"].as_int() >= turn) {
                            log_.resize(i);
                            break;
                        }
                    resync_all_locked();
                }
                Json n = Json::object();
                n.set("type", ok ? "notice" : "error");
                n.set("text", rep);
                publish(n);
                ctx_tokens_ = 0;
                recompute_changes();
                refresh_agent_meta(true);
                if (!ok) {
                    code = 409;
                    out = err_json(rep);
                }
            } else if (path == "/api/clear") {
                agent_.clear();
                ctx_tokens_ = 0;
                rebuild_log();
                recompute_changes();
                refresh_agent_meta(true);
            } else if (path == "/api/resume") {
                std::string rep;
                if (!agent_.resume_session(body["id"].as_str(), rep)) {
                    code = 409;
                    out = err_json(rep);
                    return;
                }
                ctx_tokens_ = 0;
                rebuild_log();
                recompute_changes();
                refresh_agent_meta(true);
            } else {
                known = false;
            }
        });
        if (!ran) { code = 409; return err_json("агент занят: дождитесь конца хода или прервите его"); }
        if (!known) { code = 404; return err_json("нет такого адреса"); }
        return out;
    }

    Agent& agent_;
    ServeOptions opt_;
    int port_ = 0;
    std::string token_, cookie_, view_key_;
    bool loopback_ = true;
    sock_t listen_ = kBadSock;
    std::atomic<bool> stop_{false};
    std::atomic<int> conns_{0};

    std::mutex mu_;
    std::condition_variable cv_work_, cv_subs_, cv_perm_;
    std::vector<Json> log_;
    std::vector<std::shared_ptr<Sub>> subs_;
    bool ever_connected_ = false;
    double last_sub_gone_ = 0;
    std::deque<Job> jobs_;
    std::deque<std::string> prompts_;
    bool busy_ = false;
    std::string busy_what_;
    int perm_pending_ = 0, perm_seq_ = 0;
    bool perm_answered_ = false;
    PermissionAnswer perm_answer_;
    Json agent_meta_ = Json::object();
    Json sessions_ = Json::array();  // только рабочий поток
    std::vector<FileDiff> changes_;

    // Накопители хода — только рабочий поток.
    long long turn_prompt_ = 0, turn_completion_ = 0, turn_cached_ = 0;
    double turn_gen_ms_ = 0;
    std::atomic<double> turn_t0_{0};  // читает и поток соединения — для «сколько уже идёт ход»
    int turn_steps_ = 0;
    long long ctx_tokens_ = 0;
};

}  // namespace

int run_server(Agent& agent, const ServeOptions& opt) {
    Server s(agent, opt);
    return s.run();
}

}  // namespace pa
