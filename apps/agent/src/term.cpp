#include "term.h"

#include <cstdlib>
#include <cstring>

#include "util.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <csignal>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace pa {

// ---------- разбор клавиш ----------

namespace {

std::string normalize_newlines(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r') {
            out.push_back('\n');
            if (i + 1 < s.size() && s[i + 1] == '\n') ++i;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

Key::Type csi_key(const std::string& params, char fin) {
    bool word = params == "1;5" || params == "1;3" || params == "5" || params == "1;2";
    switch (fin) {
        case 'A': return Key::Up;
        case 'B': return Key::Down;
        case 'C': return word ? Key::WordRight : Key::Right;
        case 'D': return word ? Key::WordLeft : Key::Left;
        case 'H': return Key::Home;
        case 'F': return Key::End;
        case 'Z': return Key::ShiftTab;
        case '~':
            if (params == "1" || params == "7") return Key::Home;
            if (params == "4" || params == "8") return Key::End;
            if (params == "3") return Key::Delete;
            return Key::None;
        default: return Key::None;
    }
}

}  // namespace

bool KeyParser::next(Key& k, bool flush) {
    k = Key();
    while (true) {
        if (in_paste_) {
            size_t e = buf_.find("\x1b[201~");
            if (e == std::string::npos) {
                // Конец вставки ещё не пришёл; хвост мог оказаться началом закрывающей метки.
                size_t keep = buf_.size() < 5 ? buf_.size() : 5;
                paste_ += buf_.substr(0, buf_.size() - keep);
                buf_.erase(0, buf_.size() - keep);
                return false;
            }
            paste_ += buf_.substr(0, e);
            buf_.erase(0, e + 6);
            in_paste_ = false;
            k.type = Key::Paste;
            k.text = normalize_newlines(paste_);
            paste_.clear();
            return true;
        }
        if (buf_.empty()) return false;
        unsigned char c = static_cast<unsigned char>(buf_[0]);
        if (c == 0x1b) {
            if (buf_.size() == 1) {
                if (!flush) return false;
                buf_.clear();
                k.type = Key::Esc;
                return true;
            }
            char n = buf_[1];
            if (n == '[' || n == 'O') {
                size_t i = 2;
                while (i < buf_.size() && !(buf_[i] >= 0x40 && buf_[i] <= 0x7e)) ++i;
                if (i >= buf_.size()) {
                    if (!flush) return false;
                    buf_.clear();
                    k.type = Key::Esc;
                    return true;
                }
                std::string params = buf_.substr(2, i - 2);
                char fin = buf_[i];
                buf_.erase(0, i + 1);
                if (n == '[' && fin == '~' && params == "200") {
                    in_paste_ = true;
                    paste_.clear();
                    continue;
                }
                Key::Type t = csi_key(params, fin);
                if (t == Key::None) continue;  // незнакомая последовательность
                k.type = t;
                return true;
            }
            if (n == '\r' || n == '\n') { buf_.erase(0, 2); k.type = Key::Newline; return true; }
            if (n == 0x7f || n == 0x08) { buf_.erase(0, 2); k.type = Key::CtrlW; return true; }
            if (n == 'b') { buf_.erase(0, 2); k.type = Key::WordLeft; return true; }
            if (n == 'f') { buf_.erase(0, 2); k.type = Key::WordRight; return true; }
            buf_.erase(0, 1);
            k.type = Key::Esc;
            return true;
        }
        if (c == '\r') {
            buf_.erase(0, 1);
            if (!buf_.empty() && buf_[0] == '\n') buf_.erase(0, 1);
            // За Enter сразу идут ещё байты — это вставка текста без обрамления, а не отправка.
            k.type = buf_.empty() ? Key::Enter : Key::Newline;
            return true;
        }
        if (c < 0x20 || c == 0x7f) {
            buf_.erase(0, 1);
            switch (c) {
                case '\n': k.type = Key::Newline; return true;
                case '\t': k.type = Key::Tab; return true;
                case 0x7f:
                case 0x08: k.type = Key::Backspace; return true;
                case 0x01: k.type = Key::CtrlA; return true;
                case 0x03: k.type = Key::CtrlC; return true;
                case 0x04: k.type = Key::CtrlD; return true;
                case 0x05: k.type = Key::CtrlE; return true;
                case 0x0b: k.type = Key::CtrlK; return true;
                case 0x0c: k.type = Key::CtrlL; return true;
                case 0x0f: k.type = Key::CtrlO; return true;
                case 0x15: k.type = Key::CtrlU; return true;
                case 0x17: k.type = Key::CtrlW; return true;
                default: continue;
            }
        }
        int need = c < 0x80 ? 0 : (c >> 5) == 6 ? 1 : (c >> 4) == 14 ? 2 : (c >> 3) == 30 ? 3 : -1;
        if (need < 0) { buf_.erase(0, 1); continue; }
        if (buf_.size() < static_cast<size_t>(need) + 1) {
            if (!flush) return false;
            buf_.clear();
            return false;
        }
        size_t i = 0;
        k.cp = utf8_next(buf_, i);
        buf_.erase(0, i);
        k.type = Key::Char;
        return true;
    }
}

// ---------- терминал ----------

#ifdef _WIN32

bool stdin_is_tty() { return _isatty(_fileno(stdin)) != 0; }
bool stdout_is_tty() { return _isatty(_fileno(stdout)) != 0; }

bool Terminal::init(std::string& err) {
    hin_ = GetStdHandle(STD_INPUT_HANDLE);
    hout_ = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD im = 0, om = 0;
    if (!GetConsoleMode(hin_, &im) || !GetConsoleMode(hout_, &om)) {
        err = "ввод или вывод не подключён к консоли";
        return false;
    }
    old_in_ = im;
    old_out_ = om;
    old_cp_out_ = GetConsoleOutputCP();
    if (!SetConsoleMode(hout_, om | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
        err = "консоль не поддерживает управляющие последовательности (нужна Windows 10 или новее)";
        return false;
    }
    DWORD keep = im & (ENABLE_QUICK_EDIT_MODE | ENABLE_INSERT_MODE | ENABLE_EXTENDED_FLAGS);
    if (!SetConsoleMode(hin_, keep | ENABLE_VIRTUAL_TERMINAL_INPUT | ENABLE_WINDOW_INPUT)) {
        SetConsoleMode(hout_, om);
        err = "не удалось включить сырой ввод консоли";
        return false;
    }
    active_ = true;
    truecolor_ = true;
    const char* g = std::getenv("PROMECODE_GLYPHS");
    if (g && *g) rich_glyphs_ = std::strcmp(g, "plain") != 0;
    else rich_glyphs_ = std::getenv("WT_SESSION") || std::getenv("TERM_PROGRAM") || std::getenv("ConEmuPID");
    write("\x1b[?2004h");
    return true;
}

void Terminal::restore() {
    if (!active_) return;
    write("\x1b[?2004l\x1b[?25h\x1b[0m");
    SetConsoleMode(hin_, old_in_);
    SetConsoleMode(hout_, old_out_);
    active_ = false;
}

void Terminal::size(int& cols, int& rows) const {
    CONSOLE_SCREEN_BUFFER_INFO info;
    if (GetConsoleScreenBufferInfo(hout_, &info)) {
        cols = info.srWindow.Right - info.srWindow.Left + 1;
        rows = info.srWindow.Bottom - info.srWindow.Top + 1;
    } else {
        cols = 80;
        rows = 24;
    }
}

void Terminal::write(const std::string& s) {
    if (s.empty()) return;
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return;
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    size_t pos = 0;
    while (pos < w.size()) {
        DWORD chunk = static_cast<DWORD>(w.size() - pos > 8000 ? 8000 : w.size() - pos);
        // Не разрываем суррогатную пару между вызовами.
        if (pos + chunk < w.size() && w[pos + chunk - 1] >= 0xD800 && w[pos + chunk - 1] <= 0xDBFF) --chunk;
        DWORD done = 0;
        if (!WriteConsoleW(hout_, w.data() + pos, chunk, &done, nullptr) || done == 0) break;
        pos += done;
    }
}

bool Terminal::fill(int timeout_ms) {
    if (WaitForSingleObject(hin_, timeout_ms < 0 ? 0 : static_cast<DWORD>(timeout_ms)) != WAIT_OBJECT_0) return false;
    bool any = false;
    while (true) {
        DWORD avail = 0;
        if (!GetNumberOfConsoleInputEvents(hin_, &avail)) { eof_ = true; return any; }
        if (avail == 0) break;
        INPUT_RECORD recs[128];
        DWORD n = 0;
        if (!ReadConsoleInputW(hin_, recs, 128, &n)) { eof_ = true; return any; }
        for (DWORD i = 0; i < n; ++i) {
            if (recs[i].EventType == WINDOW_BUFFER_SIZE_EVENT) {
                pending_resize_ = true;
                any = true;
                continue;
            }
            if (recs[i].EventType != KEY_EVENT) continue;
            const KEY_EVENT_RECORD& ke = recs[i].Event.KeyEvent;
            wchar_t ch = ke.uChar.UnicodeChar;
            // Отпускание Alt с символом — так приходит ввод по Alt-коду и часть вставок.
            if (!ke.bKeyDown && !(ke.wVirtualKeyCode == VK_MENU && ch != 0)) continue;
            if (ch == 0) continue;
            uint32_t cp = ch;
            if (ch >= 0xD800 && ch <= 0xDBFF) { high_surrogate_ = ch; continue; }
            if (ch >= 0xDC00 && ch <= 0xDFFF) {
                if (!high_surrogate_) continue;
                cp = 0x10000 + ((high_surrogate_ - 0xD800) << 10) + (ch - 0xDC00);
                high_surrogate_ = 0;
            }
            std::string u;
            utf8_append(u, cp);
            int rep = ke.wRepeatCount > 0 ? ke.wRepeatCount : 1;
            for (int r = 0; r < rep; ++r) parser_.feed(u.data(), u.size());
            any = true;
        }
    }
    return any;
}

#else

namespace {
volatile std::sig_atomic_t g_winch = 0;
void on_winch(int) { g_winch = 1; }
}  // namespace

struct Terminal::Saved {
    termios tio;
};

bool stdin_is_tty() { return isatty(0) != 0; }
bool stdout_is_tty() { return isatty(1) != 0; }

bool Terminal::init(std::string& err) {
    if (!isatty(0) || !isatty(1)) {
        err = "ввод или вывод не подключён к терминалу";
        return false;
    }
    saved_ = new Saved;
    if (tcgetattr(0, &saved_->tio) != 0) {
        err = "не удалось прочитать настройки терминала";
        delete saved_;
        saved_ = nullptr;
        return false;
    }
    termios raw = saved_->tio;
    raw.c_lflag &= ~static_cast<tcflag_t>(ECHO | ICANON | ISIG | IEXTEN);
    raw.c_iflag &= ~static_cast<tcflag_t>(IXON | ICRNL | BRKINT | INPCK | ISTRIP);
    raw.c_cc[VMIN] = 0;
    raw.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &raw);
    std::signal(SIGWINCH, on_winch);
    active_ = true;
    const char* ct = std::getenv("COLORTERM");
    const char* term = std::getenv("TERM");
    truecolor_ = (ct && (std::strstr(ct, "truecolor") || std::strstr(ct, "24bit"))) || (term && std::strstr(term, "direct"));
    const char* g = std::getenv("PROMECODE_GLYPHS");
    if (g && *g) rich_glyphs_ = std::strcmp(g, "plain") != 0;
    else rich_glyphs_ = !(term && std::strcmp(term, "linux") == 0);
    write("\x1b[?2004h");
    return true;
}

void Terminal::restore() {
    if (!active_) return;
    write("\x1b[?2004l\x1b[?25h\x1b[0m");
    tcsetattr(0, TCSAFLUSH, &saved_->tio);
    delete saved_;
    saved_ = nullptr;
    active_ = false;
}

void Terminal::size(int& cols, int& rows) const {
    winsize ws{};
    if (ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) {
        cols = ws.ws_col;
        rows = ws.ws_row;
    } else {
        cols = 80;
        rows = 24;
    }
}

void Terminal::write(const std::string& s) {
    size_t pos = 0;
    while (pos < s.size()) {
        ssize_t n = ::write(1, s.data() + pos, s.size() - pos);
        if (n <= 0) break;
        pos += static_cast<size_t>(n);
    }
}

bool Terminal::fill(int timeout_ms) {
    pollfd pfd{0, POLLIN, 0};
    int r = poll(&pfd, 1, timeout_ms < 0 ? 0 : timeout_ms);
    if (g_winch) {
        g_winch = 0;
        pending_resize_ = true;
    }
    if (r <= 0) return pending_resize_;
    char buf[4096];
    ssize_t n = ::read(0, buf, sizeof(buf));
    if (n <= 0) {
        if (pfd.revents & (POLLHUP | POLLERR)) eof_ = true;
        if (n == 0 && (pfd.revents & POLLIN)) eof_ = true;
        return pending_resize_ || eof_;
    }
    parser_.feed(buf, static_cast<size_t>(n));
    return true;
}

#endif

bool Terminal::read_key(Key& k, int timeout_ms) {
    k = Key();
    auto take_resize = [&] {
        if (!pending_resize_) return false;
        pending_resize_ = false;
        k.type = Key::Resize;
        return true;
    };
    if (take_resize()) return true;
    if (parser_.next(k, false)) return true;
    if (eof_) { k.type = Key::Eof; return true; }
    bool got = fill(timeout_ms);
    if (take_resize()) return true;
    if (parser_.next(k, false)) return true;
    if (eof_) { k.type = Key::Eof; return true; }
    if (parser_.empty()) return false;
    // Начало последовательности без продолжения: ждём чуть-чуть, затем считаем одиночным ESC.
    if (got) fill(25);
    return parser_.next(k, true);
}

}  // namespace pa
