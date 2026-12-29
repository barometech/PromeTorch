#include "net.h"

#include <cstdlib>
#include <cstring>
#include <thread>

#include "util.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>
#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "winhttp.lib")
using sock_t = SOCKET;
static const sock_t kBadSock = INVALID_SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static const sock_t kBadSock = -1;
static void close_sock(sock_t s) { close(s); }
#endif

namespace pa {

Url parse_url(const std::string& url) {
    Url u;
    size_t p = url.find("://");
    if (p == std::string::npos) return u;
    u.scheme = to_lower_ascii(url.substr(0, p));
    size_t hs = p + 3;
    size_t he = url.find_first_of("/?#", hs);
    std::string hostport = url.substr(hs, he == std::string::npos ? std::string::npos : he - hs);
    u.path = (he == std::string::npos) ? "/" : url.substr(he);
    if (u.path.empty() || u.path[0] != '/') u.path = "/" + u.path;
    size_t at = hostport.rfind('@');
    if (at != std::string::npos) hostport = hostport.substr(at + 1);
    u.port = (u.scheme == "https") ? 443 : 80;
    if (!hostport.empty() && hostport[0] == '[') {  // IPv6 в скобках
        size_t rb = hostport.find(']');
        if (rb == std::string::npos) return u;
        u.host = hostport.substr(1, rb - 1);
        if (rb + 1 < hostport.size() && hostport[rb + 1] == ':')
            u.port = std::atoi(hostport.c_str() + rb + 2);
    } else {
        size_t colon = hostport.rfind(':');
        if (colon != std::string::npos) {
            u.host = hostport.substr(0, colon);
            u.port = std::atoi(hostport.c_str() + colon + 1);
        } else {
            u.host = hostport;
        }
    }
    u.valid = !u.host.empty() && u.port > 0 && u.port < 65536 && (u.scheme == "http" || u.scheme == "https");
    return u;
}

bool ChunkedDecoder::feed(const char* data, size_t n, const BodyFn& out) {
    size_t i = 0;
    while (i < n) {
        char c = data[i];
        switch (state_) {
            case Size:
                if (c == '\r') { state_ = SizeLF; ++i; break; }
                if (c == '\n') {
                    if (!any_digit_) return false;
                    state_ = remain_ ? Data : Trailer;
                    trailer_line_empty_ = true;
                    any_digit_ = false; in_ext_ = false;
                    ++i;
                    break;
                }
                if (c == ';') { in_ext_ = true; ++i; break; }
                if (in_ext_ || c == ' ' || c == '\t') { ++i; break; }
                {
                    int v;
                    if (c >= '0' && c <= '9') v = c - '0';
                    else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
                    else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
                    else return false;
                    remain_ = remain_ * 16 + static_cast<size_t>(v);
                    any_digit_ = true;
                    ++i;
                }
                break;
            case SizeLF:
                if (c != '\n' || !any_digit_) return false;
                state_ = remain_ ? Data : Trailer;
                trailer_line_empty_ = true;
                any_digit_ = false; in_ext_ = false;
                ++i;
                break;
            case Data: {
                size_t take = n - i < remain_ ? n - i : remain_;
                if (out && take) out(data + i, take);
                i += take;
                remain_ -= take;
                if (!remain_) state_ = DataCR;
                break;
            }
            case DataCR:
                if (c == '\r') { state_ = DataLF; ++i; break; }
                if (c == '\n') { state_ = Size; ++i; break; }
                return false;
            case DataLF:
                if (c != '\n') return false;
                state_ = Size;
                ++i;
                break;
            case Trailer:
                if (c == '\r') { state_ = TrailerLF; ++i; break; }
                if (c == '\n') {
                    if (trailer_line_empty_) { state_ = Done; return true; }
                    trailer_line_empty_ = true;
                    ++i;
                    break;
                }
                trailer_line_empty_ = false;
                ++i;
                break;
            case TrailerLF:
                if (c != '\n') return false;
                if (trailer_line_empty_) { state_ = Done; return true; }
                trailer_line_empty_ = true;
                state_ = Trailer;
                ++i;
                break;
            case Done:
                return true;
        }
    }
    return true;
}

namespace {

#ifdef _WIN32
struct WsaInit {
    WsaInit() {
        WSADATA d;
        WSAStartup(MAKEWORD(2, 2), &d);
    }
};
void ensure_wsa() { static WsaInit init; }
#else
void ensure_wsa() {}
#endif

bool cancelled(const std::atomic<bool>* c) { return c && c->load(); }

void set_nonblocking(sock_t s, bool on) {
#ifdef _WIN32
    u_long mode = on ? 1 : 0;
    ioctlsocket(s, FIONBIO, &mode);
#else
    int fl = fcntl(s, F_GETFL, 0);
    fcntl(s, F_SETFL, on ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
#endif
}

// Ждёт готовности сокета к чтению (или записи) кусками по 100 мс.
// 1 — готов, 0 — истекло время, -1 — отмена.
int wait_sock(sock_t s, bool for_write, int timeout_ms, const std::atomic<bool>* cancel) {
    double start = now_ms();
    while (true) {
        if (cancelled(cancel)) return -1;
        fd_set set;
        FD_ZERO(&set);
        FD_SET(s, &set);
        timeval tv{0, 100 * 1000};
        int r = select(static_cast<int>(s) + 1, for_write ? nullptr : &set, for_write ? &set : nullptr,
                       nullptr, &tv);
        if (r > 0) return 1;
        if (timeout_ms > 0 && now_ms() - start > timeout_ms) return 0;
    }
}

sock_t connect_tcp(const std::string& host, int port, int timeout_ms, const std::atomic<bool>* cancel,
                   std::string& err) {
    ensure_wsa();
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* list = nullptr;
    std::string port_s = std::to_string(port);
    if (getaddrinfo(host.c_str(), port_s.c_str(), &hints, &list) != 0 || !list) {
        err = "не удалось найти адрес " + host;
        return kBadSock;
    }
    sock_t result = kBadSock;
    for (addrinfo* ai = list; ai; ai = ai->ai_next) {
        sock_t s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == kBadSock) continue;
        set_nonblocking(s, true);
        int rc = connect(s, ai->ai_addr, static_cast<int>(ai->ai_addrlen));
        bool ok = (rc == 0);
        if (!ok) {
#ifdef _WIN32
            bool pending = WSAGetLastError() == WSAEWOULDBLOCK;
#else
            bool pending = errno == EINPROGRESS;
#endif
            if (pending && wait_sock(s, true, timeout_ms, cancel) == 1) {
                int so_err = 0;
                socklen_t len = sizeof(so_err);
                getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &len);
                ok = (so_err == 0);
            }
        }
        if (ok) {
            int one = 1;
            setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
            result = s;
            break;
        }
        close_sock(s);
        if (cancelled(cancel)) break;
    }
    freeaddrinfo(list);
    if (result == kBadSock && err.empty())
        err = "нет соединения с " + host + ":" + std::to_string(port);
    return result;
}

bool send_all(sock_t s, const std::string& data, int timeout_ms, const std::atomic<bool>* cancel) {
    size_t off = 0;
    while (off < data.size()) {
        int w = wait_sock(s, true, timeout_ms, cancel);
        if (w != 1) return false;
        size_t chunk = data.size() - off;
        if (chunk > (1u << 20)) chunk = 1u << 20;
#ifdef _WIN32
        int n = send(s, data.data() + off, static_cast<int>(chunk), 0);
#else
        ssize_t n = send(s, data.data() + off, chunk, MSG_NOSIGNAL);
#endif
        if (n > 0) { off += static_cast<size_t>(n); continue; }
#ifdef _WIN32
        if (WSAGetLastError() == WSAEWOULDBLOCK) continue;
#else
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
#endif
        return false;
    }
    return true;
}

void parse_headers(const std::string& head, HttpResponse& res) {
    auto lines = split_lines(head);
    if (lines.empty()) return;
    // "HTTP/1.1 200 OK"
    size_t sp = lines[0].find(' ');
    if (sp != std::string::npos) res.status = std::atoi(lines[0].c_str() + sp + 1);
    for (size_t i = 1; i < lines.size(); ++i) {
        size_t colon = lines[i].find(':');
        if (colon == std::string::npos) continue;
        res.headers.emplace_back(to_lower_ascii(trim(lines[i].substr(0, colon))),
                                 trim(lines[i].substr(colon + 1)));
    }
}

HttpResponse http_plain(const HttpRequest& req, const Url& u, const BodyFn& on_body,
                        const std::atomic<bool>* cancel) {
    HttpResponse res;
    std::string err;
    sock_t s = connect_tcp(u.host, u.port, req.connect_timeout_ms, cancel, err);
    if (s == kBadSock) {
        res.cancelled = cancelled(cancel);
        res.error = res.cancelled ? "отменено" : err;
        return res;
    }
    std::string out = req.method + " " + u.path + " HTTP/1.1\r\n";
    out += "Host: " + u.host + (u.port != 80 ? ":" + std::to_string(u.port) : "") + "\r\n";
    bool has_len = false, has_ua = false, has_accept = false;
    for (auto& h : req.headers) {
        std::string lk = to_lower_ascii(h.first);
        if (lk == "content-length") has_len = true;
        if (lk == "user-agent") has_ua = true;
        if (lk == "accept") has_accept = true;
        if (lk == "host" || lk == "connection") continue;
        out += h.first + ": " + h.second + "\r\n";
    }
    if (!has_ua) out += "User-Agent: promecode/0.1\r\n";
    if (!has_accept) out += "Accept: */*\r\n";
    if (!has_len && (!req.body.empty() || req.method == "POST" || req.method == "PUT"))
        out += "Content-Length: " + std::to_string(req.body.size()) + "\r\n";
    out += "Connection: close\r\n\r\n";
    out += req.body;
    if (!send_all(s, out, req.idle_timeout_ms, cancel)) {
        close_sock(s);
        res.cancelled = cancelled(cancel);
        res.error = res.cancelled ? "отменено" : "не удалось отправить запрос";
        return res;
    }

    std::string head;
    bool headers_done = false, chunked = false, stream_ok = false;
    long long content_len = -1, got_body = 0;
    ChunkedDecoder dec;
    BodyFn sink = [&](const char* d, size_t n) {
        if (stream_ok && on_body) on_body(d, n);
        else res.body.append(d, n);
    };
    char buf[16384];
    bool finished = false, got_any = false;
    while (!finished) {
        int limit = !got_any && req.first_byte_timeout_ms > 0 ? req.first_byte_timeout_ms : req.idle_timeout_ms;
        int w = wait_sock(s, false, limit, cancel);
        if (w == -1) { res.cancelled = true; res.error = "отменено"; break; }
        if (w == 0) {
            res.error = got_any ? "сервер замолчал посреди ответа (истекло время ожидания)"
                                : "сервер не начал отвечать за " + std::to_string(limit / 1000) + " с";
            break;
        }
#ifdef _WIN32
        int n = recv(s, buf, static_cast<int>(sizeof(buf)), 0);
        if (n < 0 && WSAGetLastError() == WSAEWOULDBLOCK) continue;
#else
        ssize_t n = recv(s, buf, sizeof(buf), 0);
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
#endif
        if (n < 0) { res.error = "соединение оборвано"; break; }
        got_any = true;
        if (n == 0) {  // сервер закрыл соединение
            if (!headers_done) res.error = "соединение закрыто до заголовков ответа";
            else if (chunked && !dec.done()) res.error = "ответ оборван посреди тела";
            else if (content_len >= 0 && got_body < content_len) res.error = "ответ оборван посреди тела";
            break;
        }
        const char* p = buf;
        size_t len = static_cast<size_t>(n);
        if (!headers_done) {
            head.append(p, len);
            size_t end = head.find("\r\n\r\n");
            size_t skip = 4;
            if (end == std::string::npos) { end = head.find("\n\n"); skip = 2; }
            if (end == std::string::npos) {
                if (head.size() > (1u << 20)) { res.error = "слишком длинные заголовки ответа"; break; }
                continue;
            }
            std::string rest = head.substr(end + skip);
            head.resize(end);
            parse_headers(head, res);
            if (res.status >= 100 && res.status < 200) {  // 100 Continue и подобные — ждём настоящий ответ
                res.headers.clear();
                res.status = 0;
                head = rest;
                if (head.find("\r\n\r\n") == std::string::npos) continue;
                // второй блок заголовков уже целиком в буфере — разберём на следующем витке
                // через тот же путь: подсовываем пустой приём
                size_t e2 = head.find("\r\n\r\n");
                rest = head.substr(e2 + 4);
                head.resize(e2);
                parse_headers(head, res);
            }
            headers_done = true;
            stream_ok = res.ok();
            chunked = to_lower_ascii(res.header("transfer-encoding")).find("chunked") != std::string::npos;
            std::string cl = res.header("content-length");
            if (!cl.empty() && !chunked) content_len = std::atoll(cl.c_str());
            if (req.method == "HEAD" || res.status == 204 || res.status == 304) break;
            if (content_len == 0) break;
            head = rest;
            p = head.data();
            len = head.size();
            if (!len) continue;
        }
        if (chunked) {
            if (!dec.feed(p, len, sink)) { res.error = "неверный формат chunked"; break; }
            if (dec.done()) finished = true;
        } else {
            size_t take = len;
            if (content_len >= 0 && got_body + static_cast<long long>(take) > content_len)
                take = static_cast<size_t>(content_len - got_body);
            sink(p, take);
            got_body += static_cast<long long>(take);
            if (content_len >= 0 && got_body >= content_len) finished = true;
        }
    }
    close_sock(s);
    return res;
}

#ifdef _WIN32

std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}
std::string narrow(const std::wstring& w) {
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &s[0], n, nullptr, nullptr);
    return s;
}

std::string winhttp_error(const char* where) {
    return std::string(where) + ": ошибка WinHTTP " + std::to_string(GetLastError());
}

HttpResponse http_winhttp(const HttpRequest& req, const Url& u, const BodyFn& on_body,
                          const std::atomic<bool>* cancel) {
    HttpResponse res;
    HINTERNET session = WinHttpOpen(L"promecode/0.1", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                    WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session)  // Windows 7/8: автоматического режима нет
        session = WinHttpOpen(L"promecode/0.1", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME,
                              WINHTTP_NO_PROXY_BYPASS, 0);
    if (!session) { res.error = winhttp_error("WinHttpOpen"); return res; }
    WinHttpSetTimeouts(session, req.connect_timeout_ms, req.connect_timeout_ms, req.idle_timeout_ms,
                       req.idle_timeout_ms);
    HINTERNET conn = WinHttpConnect(session, widen(u.host).c_str(), static_cast<INTERNET_PORT>(u.port), 0);
    if (!conn) {
        res.error = winhttp_error("WinHttpConnect");
        WinHttpCloseHandle(session);
        return res;
    }
    HINTERNET hreq = WinHttpOpenRequest(conn, widen(req.method).c_str(), widen(u.path).c_str(), nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES,
                                        u.scheme == "https" ? WINHTTP_FLAG_SECURE : 0);
    if (!hreq) {
        res.error = winhttp_error("WinHttpOpenRequest");
        WinHttpCloseHandle(conn);
        WinHttpCloseHandle(session);
        return res;
    }
    if (req.first_byte_timeout_ms > 0) {
        DWORD first = static_cast<DWORD>(req.first_byte_timeout_ms);
        WinHttpSetOption(hreq, WINHTTP_OPTION_RECEIVE_RESPONSE_TIMEOUT, &first, sizeof(first));
    }
    std::wstring hdrs;
    for (auto& h : req.headers) hdrs += widen(h.first + ": " + h.second) + L"\r\n";
    if (!hdrs.empty())
        WinHttpAddRequestHeaders(hreq, hdrs.c_str(), static_cast<DWORD>(-1), WINHTTP_ADDREQ_FLAG_ADD);

    // Сторож: при отмене закрывает запрос из другого потока — это прерывает
    // блокирующие вызовы WinHTTP.
    std::atomic<bool> finished{false};
    std::atomic<bool> closed{false};
    std::thread watchdog([&] {
        while (!finished.load()) {
            if (cancelled(cancel)) {
                if (!closed.exchange(true)) WinHttpCloseHandle(hreq);
                return;
            }
            Sleep(50);
        }
    });

    bool ok = WinHttpSendRequest(hreq, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                 req.body.empty() ? WINHTTP_NO_REQUEST_DATA
                                                  : const_cast<char*>(req.body.data()),
                                 static_cast<DWORD>(req.body.size()), static_cast<DWORD>(req.body.size()),
                                 0) != FALSE;
    if (!ok) res.error = winhttp_error("отправка запроса");
    if (ok) {
        ok = WinHttpReceiveResponse(hreq, nullptr) != FALSE;
        if (!ok) res.error = winhttp_error("приём ответа");
    }
    if (ok) {
        DWORD status = 0, sz = sizeof(status);
        WinHttpQueryHeaders(hreq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &sz, WINHTTP_NO_HEADER_INDEX);
        res.status = static_cast<int>(status);
        DWORD hsz = 0;
        WinHttpQueryHeaders(hreq, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX, nullptr,
                            &hsz, WINHTTP_NO_HEADER_INDEX);
        if (hsz) {
            std::wstring raw(hsz / sizeof(wchar_t), L'\0');
            if (WinHttpQueryHeaders(hreq, WINHTTP_QUERY_RAW_HEADERS_CRLF, WINHTTP_HEADER_NAME_BY_INDEX,
                                    &raw[0], &hsz, WINHTTP_NO_HEADER_INDEX)) {
                HttpResponse tmp;
                parse_headers(narrow(raw), tmp);
                res.headers = tmp.headers;
            }
        }
        bool stream_ok = res.ok() && on_body;
        std::vector<char> buf(16384);
        while (true) {
            DWORD got = 0;
            if (!WinHttpReadData(hreq, buf.data(), static_cast<DWORD>(buf.size()), &got)) {
                if (!cancelled(cancel)) res.error = winhttp_error("чтение ответа");
                break;
            }
            if (got == 0) break;
            if (stream_ok) on_body(buf.data(), got);
            else res.body.append(buf.data(), got);
        }
    }
    finished = true;
    watchdog.join();
    if (cancelled(cancel)) {
        res.cancelled = true;
        res.error = "отменено";
    }
    if (!closed.exchange(true)) WinHttpCloseHandle(hreq);
    WinHttpCloseHandle(conn);
    WinHttpCloseHandle(session);
    return res;
}
#endif

}  // namespace

HttpResponse http_request(const HttpRequest& req, const BodyFn& on_body, const std::atomic<bool>* cancel) {
    Url u = parse_url(req.url);
    if (!u.valid) {
        HttpResponse r;
        r.error = "неверный адрес: " + req.url;
        return r;
    }
    if (u.scheme == "http") return http_plain(req, u, on_body, cancel);
#ifdef _WIN32
    return http_winhttp(req, u, on_body, cancel);
#else
    HttpResponse r;
    r.error = "https на этой платформе пока не поддержан (нужен системный TLS)";
    return r;
#endif
}

}  // namespace pa
