#include "proc.h"

#include <cstring>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#include <map>
#else
#include <cstdio>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace pa {

namespace {

// Копит вывод: первые max/2 байт и последние max/2, середина выбрасывается.
struct OutputCap {
    size_t max;
    std::string head, tail;
    bool truncated = false;
    explicit OutputCap(size_t m) : max(m < 2 ? 2 : m) {}
    void add(const char* data, size_t n) {
        size_t half = max / 2;
        if (head.size() < half) {
            size_t take = half - head.size();
            if (take > n) take = n;
            head.append(data, take);
            data += take;
            n -= take;
        }
        if (!n) return;
        tail.append(data, n);
        if (tail.size() > half) {
            truncated = true;
            tail.erase(0, tail.size() - half);
        }
    }
    std::string result() const {
        if (!truncated) return head + tail;
        return head + "\n[... середина вывода пропущена ...]\n" + tail;
    }
};

}  // namespace

std::string default_shell_name(const std::string& shell) {
    if (!shell.empty()) return shell;
#ifdef _WIN32
    return "cmd";
#else
    return "sh";
#endif
}

#ifdef _WIN32

namespace {

std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

// Экранирование аргумента по правилам разбора командной строки MSVCRT.
std::wstring quote_arg(const std::wstring& a) {
    std::wstring out = L"\"";
    size_t bs = 0;
    for (wchar_t c : a) {
        if (c == L'\\') {
            ++bs;
        } else if (c == L'"') {
            out.append(bs * 2 + 1, L'\\');
            out.push_back(L'"');
            bs = 0;
        } else {
            out.append(bs, L'\\');
            out.push_back(c);
            bs = 0;
        }
    }
    out.append(bs * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::string base64(const unsigned char* d, size_t n) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = static_cast<unsigned>(d[i]) << 16;
        if (i + 1 < n) v |= static_cast<unsigned>(d[i + 1]) << 8;
        if (i + 2 < n) v |= d[i + 2];
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(i + 1 < n ? tbl[(v >> 6) & 63] : '=');
        out.push_back(i + 2 < n ? tbl[v & 63] : '=');
    }
    return out;
}

// Строка — допустимый UTF-8? При lenient оборванные символы на краях ошибкой не считаются:
// вывод был обрезан по лимиту, и срез мог пройти посередине символа.
bool utf8_line_ok(const char* p, size_t n, bool lenient) {
    size_t i = 0;
    if (lenient)
        while (i < n && i < 3 && (static_cast<unsigned char>(p[i]) & 0xC0) == 0x80) ++i;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        size_t need = c < 0x80 ? 0 : (c >= 0xC2 && c <= 0xDF) ? 1 : (c >= 0xE0 && c <= 0xEF) ? 2 : (c >= 0xF0 && c <= 0xF4) ? 3 : 9;
        if (need == 9) return false;
        if (i + need >= n && need > 0) {
            if (!lenient) return false;
            for (size_t k = i + 1; k < n; ++k)
                if ((static_cast<unsigned char>(p[k]) & 0xC0) != 0x80) return false;
            return true;
        }
        for (size_t k = 1; k <= need; ++k)
            if ((static_cast<unsigned char>(p[i + k]) & 0xC0) != 0x80) return false;
        i += need + 1;
    }
    return true;
}

// Многие программы (Python, всё на старой библиотеке C) пишут в канал в системной кодировке Windows,
// а не в UTF-8, и на кодировку консоли не смотрят. Такие строки переводим в UTF-8; разбор построчный,
// потому что в одном выводе встречаются обе кодировки: cmd после chcp 65001 уже пишет в UTF-8.
std::string from_system_codepage(const std::string& raw, bool lenient) {
    if (GetACP() == CP_UTF8) return raw;
    std::string out;
    out.reserve(raw.size());
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nl = raw.find('\n', pos);
        size_t end = nl == std::string::npos ? raw.size() : nl + 1;
        const char* line = raw.data() + pos;
        size_t n = end - pos;
        int wn = utf8_line_ok(line, n, lenient) ? 0 : MultiByteToWideChar(CP_ACP, 0, line, static_cast<int>(n), nullptr, 0);
        if (wn > 0) {
            std::wstring w(static_cast<size_t>(wn), L'\0');
            MultiByteToWideChar(CP_ACP, 0, line, static_cast<int>(n), &w[0], wn);
            int un = WideCharToMultiByte(CP_UTF8, 0, w.data(), wn, nullptr, 0, nullptr, nullptr);
            size_t at = out.size();
            out.resize(at + static_cast<size_t>(un));
            WideCharToMultiByte(CP_UTF8, 0, w.data(), wn, &out[at], un, nullptr, nullptr);
        } else {
            out.append(line, n);
        }
        pos = end;
    }
    return out;
}

std::wstring build_cmdline(const std::string& command, const std::string& shell) {
    std::wstring wcmd = widen(command);
    if (shell == "powershell") {
        // -EncodedCommand: UTF-16LE в base64 — без проблем с кавычками.
        std::wstring script =
            L"[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; " + wcmd;
        std::string b64 = base64(reinterpret_cast<const unsigned char*>(script.data()),
                                 script.size() * sizeof(wchar_t));
        return L"powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand " +
               widen(b64);
    }
    if (shell == "bash" || shell == "sh") {
        return L"bash.exe -c " + quote_arg(wcmd);
    }
    // cmd.exe: /s снимает только внешние кавычки, содержимое идёт как есть. chcp 65001 переводит в UTF-8
    // сам cmd и программы, которые смотрят на кодировку консоли; остальных ловит from_system_codepage.
    return L"cmd.exe /d /s /c \"chcp 65001>nul & " + wcmd + L"\"";
}

}  // namespace

ProcResult run_shell(const std::string& command, const fs::path& cwd, int timeout_ms,
                     std::atomic<bool>* cancel, size_t max_output, const std::string& shell) {
    ProcResult res;
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 1 << 16)) {
        res.error = "не удалось создать канал";
        return res;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, 0, nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = wr;
    si.hStdError = wr;

    std::wstring cmdline = build_cmdline(command, shell);
    std::wstring wcwd = cwd.empty() ? std::wstring() : cwd.wstring();
    PROCESS_INFORMATION pi{};

    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info));
    }

    BOOL ok = CreateProcessW(nullptr, &cmdline[0], nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, nullptr,
                             wcwd.empty() ? nullptr : wcwd.c_str(), &si, &pi);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        res.error = "не удалось запустить процесс (код " + std::to_string(GetLastError()) + ")";
        CloseHandle(rd);
        if (job) CloseHandle(job);
        return res;
    }
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);

    OutputCap cap(max_output);
    double start = now_ms();
    char buf[8192];
    bool running = true;
    while (true) {
        DWORD avail = 0;
        BOOL peek = PeekNamedPipe(rd, nullptr, 0, nullptr, &avail, nullptr);
        if (peek && avail > 0) {
            DWORD got = 0;
            DWORD want = avail < sizeof(buf) ? avail : static_cast<DWORD>(sizeof(buf));
            if (ReadFile(rd, buf, want, &got, nullptr) && got > 0) cap.add(buf, got);
            continue;
        }
        if (!peek) break;  // канал закрыт: все писатели вышли
        if (running && WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            running = false;
            // Сам процесс вышел; дочитываем, что осталось, и уходим, даже если
            // канал держат его потомки.
            DWORD avail2 = 0;
            if (!PeekNamedPipe(rd, nullptr, 0, nullptr, &avail2, nullptr) || avail2 == 0) break;
            continue;
        }
        if (!running) break;
        if (cancel && cancel->load()) { res.cancelled = true; break; }
        if (timeout_ms > 0 && now_ms() - start > timeout_ms) { res.timed_out = true; break; }
        Sleep(10);
    }
    if (res.cancelled || res.timed_out) {
        if (job) TerminateJobObject(job, 1);
        else TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 2000);
    }
    DWORD code = 0;
    WaitForSingleObject(pi.hProcess, res.cancelled || res.timed_out ? 0 : 5000);
    GetExitCodeProcess(pi.hProcess, &code);
    res.exit_code = static_cast<int>(code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(rd);
    if (job) CloseHandle(job);
    res.output = from_system_codepage(cap.result(), cap.truncated);
    res.truncated = cap.truncated;
    return res;
}

struct BackgroundProc::Impl {
    HANDLE proc = nullptr, job = nullptr, rd = nullptr;
    DWORD pid = 0;
    std::thread reader;
    std::mutex mu;
    std::string out;
    bool lenient = false;
};

BackgroundProc::BackgroundProc() : impl_(new Impl) {}
BackgroundProc::~BackgroundProc() {
    stop();
    if (impl_->reader.joinable()) impl_->reader.join();
    if (impl_->rd) CloseHandle(impl_->rd);
    if (impl_->proc) CloseHandle(impl_->proc);
    if (impl_->job) CloseHandle(impl_->job);
    delete impl_;
}

bool BackgroundProc::start(const std::string& command, const fs::path& cwd, const std::string& shell, std::string& error) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 1 << 16)) { error = "не удалось создать канал"; return false; }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = wr;
    si.hStdError = wr;
    std::wstring cmdline = build_cmdline(command, shell);
    std::wstring wcwd = cwd.empty() ? std::wstring() : cwd.wstring();
    PROCESS_INFORMATION pi{};
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info));
    }
    BOOL ok = CreateProcessW(nullptr, &cmdline[0], nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW | CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT, nullptr,
                             wcwd.empty() ? nullptr : wcwd.c_str(), &si, &pi);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        error = "не удалось запустить процесс (код " + std::to_string(GetLastError()) + ")";
        CloseHandle(rd);
        if (job) CloseHandle(job);
        return false;
    }
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    impl_->proc = pi.hProcess;
    impl_->pid = pi.dwProcessId;
    impl_->job = job;
    impl_->rd = rd;
    Impl* im = impl_;
    impl_->reader = std::thread([im] {
        char buf[8192];
        DWORD got = 0;
        while (ReadFile(im->rd, buf, sizeof(buf), &got, nullptr) && got > 0) {
            std::lock_guard<std::mutex> lk(im->mu);
            im->out.append(buf, got);
            if (im->out.size() > 400000) { im->out.erase(0, im->out.size() - 200000); im->lenient = true; }
        }
    });
    return true;
}

std::string BackgroundProc::take_output(size_t max_chars) {
    std::string raw;
    bool lenient;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        raw.swap(impl_->out);
        lenient = impl_->lenient;
        impl_->lenient = false;
    }
    if (raw.size() > max_chars) { raw.erase(0, raw.size() - max_chars); lenient = true; }
    return from_system_codepage(raw, lenient);
}

bool BackgroundProc::running() { return impl_->proc && WaitForSingleObject(impl_->proc, 0) != WAIT_OBJECT_0; }

int BackgroundProc::exit_code() {
    DWORD code = 0;
    if (impl_->proc) GetExitCodeProcess(impl_->proc, &code);
    return static_cast<int>(code);
}

void BackgroundProc::stop() {
    if (!impl_->proc) return;
    if (impl_->job) TerminateJobObject(impl_->job, 1);
    else if (running()) TerminateProcess(impl_->proc, 1);
    WaitForSingleObject(impl_->proc, 3000);
}

long long BackgroundProc::pid() const { return static_cast<long long>(impl_->pid); }

#else  // POSIX

ProcResult run_shell(const std::string& command, const fs::path& cwd, int timeout_ms,
                     std::atomic<bool>* cancel, size_t max_output, const std::string& shell) {
    ProcResult res;
    int fds[2];
    if (pipe(fds) != 0) {
        res.error = "не удалось создать канал";
        return res;
    }
    std::string cwd_s = cwd.empty() ? std::string() : cwd.string();
    const char* sh = (shell == "bash") ? "/bin/bash" : "/bin/sh";
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        res.error = "fork не удался";
        return res;
    }
    if (pid == 0) {
        setpgid(0, 0);
        if (!cwd_s.empty() && chdir(cwd_s.c_str()) != 0) _exit(126);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) dup2(devnull, 0);
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        execl(sh, sh, "-c", command.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    setpgid(pid, pid);
    close(fds[1]);

    OutputCap cap(max_output);
    double start = now_ms();
    char buf[8192];
    bool exited = false;
    int status = 0;
    while (true) {
        struct pollfd pfd{fds[0], POLLIN, 0};
        int pr = poll(&pfd, 1, 20);
        if (pr > 0) {
            ssize_t n = read(fds[0], buf, sizeof(buf));
            if (n > 0) { cap.add(buf, static_cast<size_t>(n)); continue; }
            if (n == 0) break;
        }
        if (!exited && waitpid(pid, &status, WNOHANG) == pid) {
            exited = true;
            // Процесс вышел: один короткий опрос на остаток вывода и выходим,
            // даже если канал держат потомки.
            struct pollfd p2{fds[0], POLLIN, 0};
            while (poll(&p2, 1, 0) > 0) {
                ssize_t n = read(fds[0], buf, sizeof(buf));
                if (n <= 0) break;
                cap.add(buf, static_cast<size_t>(n));
            }
            break;
        }
        if (cancel && cancel->load()) { res.cancelled = true; break; }
        if (timeout_ms > 0 && now_ms() - start > timeout_ms) { res.timed_out = true; break; }
    }
    if (res.cancelled || res.timed_out) kill(-pid, SIGKILL);
    if (!exited) waitpid(pid, &status, 0);
    close(fds[0]);
    if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) res.exit_code = 128 + WTERMSIG(status);
    res.output = cap.result();
    res.truncated = cap.truncated;
    return res;
}

struct BackgroundProc::Impl {
    pid_t pid = -1;
    int fd = -1;
    bool reaped = false;
    int status = 0;
    std::thread reader;
    std::mutex mu;
    std::string out;
};

BackgroundProc::BackgroundProc() : impl_(new Impl) {}
BackgroundProc::~BackgroundProc() {
    stop();
    if (impl_->reader.joinable()) impl_->reader.join();
    if (impl_->fd >= 0) close(impl_->fd);
    delete impl_;
}

bool BackgroundProc::start(const std::string& command, const fs::path& cwd, const std::string& shell, std::string& error) {
    int fds[2];
    if (pipe(fds) != 0) { error = "не удалось создать канал"; return false; }
    std::string cwd_s = cwd.empty() ? std::string() : cwd.string();
    const char* sh = (shell == "bash") ? "/bin/bash" : "/bin/sh";
    pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        error = "fork не удался";
        return false;
    }
    if (pid == 0) {
        setpgid(0, 0);
        if (!cwd_s.empty() && chdir(cwd_s.c_str()) != 0) _exit(126);
        int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) dup2(devnull, 0);
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        execl(sh, sh, "-c", command.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    setpgid(pid, pid);
    close(fds[1]);
    impl_->pid = pid;
    impl_->fd = fds[0];
    Impl* im = impl_;
    impl_->reader = std::thread([im] {
        char buf[8192];
        while (true) {
            ssize_t n = read(im->fd, buf, sizeof(buf));
            if (n <= 0) break;
            std::lock_guard<std::mutex> lk(im->mu);
            im->out.append(buf, static_cast<size_t>(n));
            if (im->out.size() > 400000) im->out.erase(0, im->out.size() - 200000);
        }
    });
    return true;
}

std::string BackgroundProc::take_output(size_t max_chars) {
    std::string raw;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        raw.swap(impl_->out);
    }
    if (raw.size() > max_chars) raw.erase(0, raw.size() - max_chars);
    return raw;
}

bool BackgroundProc::running() {
    if (impl_->pid < 0 || impl_->reaped) return false;
    if (waitpid(impl_->pid, &impl_->status, WNOHANG) == impl_->pid) { impl_->reaped = true; return false; }
    return true;
}

int BackgroundProc::exit_code() {
    if (!impl_->reaped) return -1;
    if (WIFEXITED(impl_->status)) return WEXITSTATUS(impl_->status);
    if (WIFSIGNALED(impl_->status)) return 128 + WTERMSIG(impl_->status);
    return -1;
}

void BackgroundProc::stop() {
    if (impl_->pid < 0) return;
    kill(-impl_->pid, SIGKILL);   // группа процессов, созданная этим объектом
    if (!impl_->reaped) {
        waitpid(impl_->pid, &impl_->status, 0);
        impl_->reaped = true;
    }
}

long long BackgroundProc::pid() const { return static_cast<long long>(impl_->pid); }

#endif

bool pid_is_own_descendant(long long pid) {
    if (pid <= 1) return false;
#ifdef _WIN32
    const DWORD self = GetCurrentProcessId();
    if (static_cast<DWORD>(pid) == self) return false;
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    std::map<DWORD, DWORD> parent;
    PROCESSENTRY32W pe;
    pe.dwSize = sizeof(pe);
    if (Process32FirstW(snap, &pe)) {
        do {
            parent[pe.th32ProcessID] = pe.th32ParentProcessID;
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    // Номер родителя Windows хранит и после его смерти, а освободившийся номер может достаться другому
    // процессу. Поэтому звено «ребёнок — родитель» засчитывается, только если ребёнок создан не раньше родителя.
    auto created = [](DWORD id, ULONGLONG& t) {
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, id);
        if (!h) return false;
        FILETIME c, e, k, u;
        BOOL ok = GetProcessTimes(h, &c, &e, &k, &u);
        CloseHandle(h);
        if (!ok) return false;
        t = (static_cast<ULONGLONG>(c.dwHighDateTime) << 32) | c.dwLowDateTime;
        return true;
    };
    DWORD cur = static_cast<DWORD>(pid);
    if (!parent.count(cur)) return false;
    for (int depth = 0; depth < 64; ++depth) {
        auto it = parent.find(cur);
        if (it == parent.end() || it->second == 0 || it->second == cur) return false;
        ULONGLONG t_child = 0, t_parent = 0;
        if (!created(cur, t_child) || !created(it->second, t_parent) || t_child < t_parent) return false;
        if (it->second == self) return true;
        cur = it->second;
    }
    return false;
#else
    const long long self = static_cast<long long>(getpid());
    if (pid == self) return false;
    long long cur = pid;
    for (int depth = 0; depth < 64; ++depth) {
        std::string path = "/proc/" + std::to_string(cur) + "/stat";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        char buf[1024];
        size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        buf[n] = 0;
        // Поля: номер (имя) состояние родитель …; имя может содержать пробелы и скобки — ищем последнюю «)».
        const char* close = std::strrchr(buf, ')');
        if (!close) return false;
        char state = 0;
        long long ppid = 0;
        if (std::sscanf(close + 1, " %c %lld", &state, &ppid) != 2) return false;
        if (ppid == self) return true;
        if (ppid <= 1) return false;
        cur = ppid;
    }
    return false;
#endif
}

}  // namespace pa
