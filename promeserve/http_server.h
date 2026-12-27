#pragma once

// Prevent Windows min/max macros from breaking std::min/std::max
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

// ============================================================================
// PromeServe — Minimal HTTP/1.1 Server
//
// Raw socket implementation, no external dependencies.
// Winsock2 on Windows, POSIX sockets on Linux.
// Bounded worker pool + bounded accept queue; one request per connection
// (every response carries `Connection: close`).
//
// Reliability contract (audit A15):
//   * every socket read/write has an inactivity timeout (ServerConfig::
//     io_timeout_ms, SO_RCVTIMEO + SO_SNDTIMEO) and an absolute budget, so a
//     slow/stalled client cannot pin a worker forever (slowloris / slow reader);
//   * responses are written with a full send loop (no silent partial send);
//   * streaming routes send headers lazily: a handler that fails before the
//     first chunk returns a normal response with a real status code
//     (Ollama semantics), afterwards errors go into the NDJSON stream;
//   * a throwing handler yields 500 instead of killing the process;
//   * request_stop() is async-signal-safe; queued connections get 503 on stop.
// ============================================================================

#include <string>
#include <map>
#include <vector>
#include <functional>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <cstdint>
#include <cstdlib>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
using socket_t = SOCKET;
#define INVALID_SOCK INVALID_SOCKET
#define CLOSE_SOCKET closesocket
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <poll.h>
#include <unistd.h>
#include <signal.h>
using socket_t = int;
#define INVALID_SOCK (-1)
#define CLOSE_SOCKET ::close
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0  // SIGPIPE is ignored process-wide in start()
#endif
#endif

namespace promeserve {

// ============================================================================
// Socket helpers
// ============================================================================

namespace net {

using Clock = std::chrono::steady_clock;

// SO_RCVTIMEO / SO_SNDTIMEO in milliseconds (0 = blocking forever).
inline void set_timeout(socket_t s, int optname, int64_t ms) {
    if (ms < 1) ms = 1;
#ifdef _WIN32
    DWORD t = static_cast<DWORD>(ms);
    setsockopt(s, SOL_SOCKET, optname, reinterpret_cast<const char*>(&t), sizeof(t));
#else
    struct timeval tv;
    tv.tv_sec = static_cast<time_t>(ms / 1000);
    tv.tv_usec = static_cast<suseconds_t>((ms % 1000) * 1000);
    setsockopt(s, SOL_SOCKET, optname, &tv, sizeof(tv));
#endif
}

inline int64_t ms_until(Clock::time_point deadline) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
}

// Absolute budget for moving `bytes` through a socket: one inactivity
// window per started MiB (a trickling peer is bounded too, not only a
// fully stalled one).
inline Clock::time_point transfer_deadline(size_t bytes, int io_timeout_ms) {
    int64_t mib = static_cast<int64_t>(bytes >> 20) + 1;
    return Clock::now() + std::chrono::milliseconds(io_timeout_ms * mib);
}

// Send the whole buffer. Returns false on error, peer close, inactivity
// timeout (SO_SNDTIMEO expired without progress) or when the absolute
// deadline passes. Never raises SIGPIPE.
inline bool send_all(socket_t s, const char* data, size_t len,
                     Clock::time_point deadline) {
    while (len > 0) {
        if (Clock::now() > deadline) return false;
        int chunk = static_cast<int>(std::min<size_t>(len, size_t(1) << 20));
#ifdef _WIN32
        int n = ::send(s, data, chunk, 0);
#else
        ssize_t n = ::send(s, data, static_cast<size_t>(chunk), MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
#endif
        if (n <= 0) return false;
        data += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

// Non-blocking probe: has the peer closed/reset the connection?  The request
// was fully consumed before the handler ran, so readable-with-EOF means the
// client is gone (FIN), an error/HUP means RST.
inline bool peer_gone(socket_t s) {
#ifdef _WIN32
    // select() on Winsock has no FD_SETSIZE value limit and needs no
    // _WIN32_WINNT >= 0x0600 (unlike WSAPoll).
    fd_set rs;
    FD_ZERO(&rs);
    FD_SET(s, &rs);
    timeval tv{0, 0};
    int r = ::select(0, &rs, nullptr, nullptr, &tv);
    if (r == SOCKET_ERROR) return true;
    if (r == 0) return false;
    {
#else
    struct pollfd p;
    p.fd = s; p.events = POLLIN; p.revents = 0;
    int r = ::poll(&p, 1, 0);
    if (r <= 0) return false;
    if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    if (p.revents & POLLIN) {
#endif
        char c;
        int n = static_cast<int>(::recv(s, &c, 1, MSG_PEEK));
        if (n == 0) return true;
        if (n < 0) {
#ifdef _WIN32
            int e = WSAGetLastError();
            return e != WSAEWOULDBLOCK && e != WSAEINTR;
#else
            return errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
#endif
        }
    }
    return false;
}

}  // namespace net

// ============================================================================
// HTTP Request / Response structures
// ============================================================================

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::map<std::string, std::string> headers;
    std::string query_string;
    // Moment the request was fully received — start of the request lifetime
    // for deadline accounting (queue wait + load + generation).
    std::chrono::steady_clock::time_point received_at = std::chrono::steady_clock::now();

    std::string get_header(const std::string& name, const std::string& default_val = "") const {
        // Case-insensitive header lookup
        std::string lower_name = name;
        std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);
        for (auto& kv : headers) {
            std::string lower_key = kv.first;
            std::transform(lower_key.begin(), lower_key.end(), lower_key.begin(), ::tolower);
            if (lower_key == lower_name) return kv.second;
        }
        return default_val;
    }

    // Strict Content-Length: -1 = malformed, 0 = absent/empty.
    int64_t content_length() const {
        std::string val = get_header("content-length", "");
        if (val.empty()) return 0;
        while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.pop_back();
        if (val.empty() || val.size() > 18) return -1;
        int64_t len = 0;
        for (char c : val) {
            if (c < '0' || c > '9') return -1;
            len = len * 10 + (c - '0');
        }
        return len;
    }
};

struct HttpResponse {
    int status = 200;
    std::string body;
    std::map<std::string, std::string> headers;
    bool streaming = false;
    // SECURITY (A14): для исполняющих/мутирующих маршрутов (tool exec) не
    // выставляем `Access-Control-Allow-Origin: *`, чтобы cross-origin страница
    // не могла читать результат. Обычные Ollama-маршруты остаются CORS-открытыми.
    bool suppress_cors = false;

    void set_json(const std::string& json_body) {
        body = json_body;
        headers["Content-Type"] = "application/json";
    }

    void set_ndjson_streaming() {
        streaming = true;
        headers["Content-Type"] = "application/x-ndjson";
        headers["Transfer-Encoding"] = "chunked";
    }

    std::string status_text() const {
        switch (status) {
            case 200: return "OK";
            case 201: return "Created";
            case 204: return "No Content";
            case 400: return "Bad Request";
            case 403: return "Forbidden";
            case 404: return "Not Found";
            case 405: return "Method Not Allowed";
            case 408: return "Request Timeout";
            case 413: return "Payload Too Large";
            case 500: return "Internal Server Error";
            case 501: return "Not Implemented";
            case 503: return "Service Unavailable";
            case 504: return "Gateway Timeout";
            default:  return "Unknown";
        }
    }

    std::string serialize() const {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << " " << status_text() << "\r\n";
        for (auto& kv : headers) {
            oss << kv.first << ": " << kv.second << "\r\n";
        }
        // One request per connection: say so (RFC 9112 §9.6), otherwise
        // HTTP/1.1 clients assume keep-alive and race the close.
        if (headers.find("Connection") == headers.end()) {
            oss << "Connection: close\r\n";
        }
        if (!streaming && headers.find("Content-Length") == headers.end()) {
            oss << "Content-Length: " << body.size() << "\r\n";
        }
        oss << "\r\n";
        if (!streaming) {
            oss << body;
        }
        return oss.str();
    }
};

inline HttpResponse json_error_response(int status, const std::string& json_body) {
    HttpResponse r;
    r.status = status;
    r.set_json(json_body);
    return r;
}

// ============================================================================
// Streaming writer — chunked transfer encoding with LAZY headers.
//
// Nothing is put on the wire until the first write()/finish(). A handler that
// fails before producing output simply returns an error HttpResponse and the
// server sends it with its real status code (Ollama: "errors that are streamed
// before any content set the status code").
// ============================================================================

class StreamWriter {
public:
    StreamWriter(socket_t sock, HttpResponse head, int io_timeout_ms)
        : sock_(sock), head_(std::move(head)), io_timeout_ms_(io_timeout_ms),
          started_(false), closed_(false) {}

    // Send a single NDJSON line (one JSON object + newline)
    bool write(const std::string& data) {
        if (closed_) return false;
        if (!ensure_started_()) return false;
        // Chunked transfer encoding: size in hex, CRLF, data, CRLF
        std::ostringstream chunk;
        chunk << std::hex << data.size() << "\r\n" << data << "\r\n";
        return send_raw_(chunk.str());
    }

    // Send the terminating zero-length chunk
    bool finish() {
        if (closed_) return false;
        if (!ensure_started_()) return false;
        bool ok = send_raw_("0\r\n\r\n");
        closed_ = true;
        return ok;
    }

    bool is_closed() const { return closed_; }
    bool started() const { return started_; }

    // До первой записи: заменить заголовок ответа (Content-Type для SSE и т. п.).
    void set_header(const std::string& key, const std::string& value) {
        if (!started_) head_.headers[key] = value;
    }

    // True when the client went away (FIN/RST) — lets long computations stop
    // even when nothing is being written (stream=false, prefill, tool loop).
    bool peer_gone() const { return closed_ || net::peer_gone(sock_); }

private:
    bool ensure_started_() {
        if (started_) return true;
        started_ = true;
        return send_raw_(head_.serialize());
    }

    bool send_raw_(const std::string& data) {
        if (!net::send_all(sock_, data.data(), data.size(),
                           net::transfer_deadline(data.size(), io_timeout_ms_))) {
#ifdef PT_DEBUG_HTTP
            std::cerr << "[StreamWriter] send failed/timed out (" << data.size()
                      << " bytes)" << std::endl;
#endif
            closed_ = true;
            return false;
        }
        return true;
    }

    socket_t sock_;
    HttpResponse head_;
    int io_timeout_ms_;
    bool started_;
    bool closed_;
};

// ============================================================================
// Handler types
// ============================================================================

// Standard handler: receives request, returns response
using Handler = std::function<HttpResponse(const HttpRequest&)>;

// Streaming handler: receives request + stream writer, returns response.
// If the handler never wrote to the writer, the returned response is sent as a
// regular (non-chunked) response with its own status code.
using StreamHandler = std::function<HttpResponse(const HttpRequest&, StreamWriter&)>;

struct Route {
    std::string method;
    std::string path;
    Handler handler;
    StreamHandler stream_handler;
    bool is_streaming = false;
};

// ============================================================================
// Server Configuration
// ============================================================================

struct ServerConfig {
    // Thread pool size. 0 = use hardware_concurrency().
    size_t worker_threads = 0;
    // Maximum queued requests beyond worker_threads. Excess returns 503.
    size_t max_queue_depth = 128;
    // Per-request timeout in milliseconds (queue wait + generation incl.
    // prefill and tool loop). 0 = no timeout.
    int server_timeout_ms = 60000;
    // Одновременных запросов к одной модели (ячеек KV-кэша) и позиций в
    // ячейке. -1 — авто: 16 на CUDA, по одному на процессоре; 0 — по одному.
    int parallel = -1;
    int64_t ctx_per_request = 4096;
    // Socket inactivity timeout for reading the request and writing the
    // response (slow/stalled clients). Also the absolute budget per MiB.
    int io_timeout_ms = 30000;
    // Maximum accepted request body. Larger → 413 (never silently truncated).
    int64_t max_body_bytes = 10 * 1024 * 1024;
};

// ============================================================================
// HTTP Server
// ============================================================================

class HttpServer {
public:
    HttpServer() : listen_sock_(INVALID_SOCK), running_(false), stopping_(false), port_(0),
                   pool_stop_(false), queued_(0) {}

    ~HttpServer() {
        stop();
        join_workers_();
    }

    // Configure thread pool and per-request settings. Must be called before start().
    void set_config(const ServerConfig& cfg) { config_ = cfg; }
    const ServerConfig& config() const { return config_; }
    int server_timeout_ms() const { return config_.server_timeout_ms; }

    // Set once shutdown was requested; handlers poll it to abort long work.
    const std::atomic<bool>& stopping_flag() const { return stopping_; }
    // Runs once accepting has ended and before the workers are joined: it must release
    // handlers that wait for something other than stopping_flag().
    void set_on_stopping(std::function<void()> fn) { on_stopping_ = std::move(fn); }

    // Register a standard (non-streaming) route
    void route(const std::string& method, const std::string& path, Handler handler) {
        Route r;
        r.method = method;
        r.path = path;
        r.handler = handler;
        r.is_streaming = false;
        routes_.push_back(std::move(r));
    }

    // Register a streaming route (for generate/chat endpoints)
    void route_stream(const std::string& method, const std::string& path, StreamHandler handler) {
        Route r;
        r.method = method;
        r.path = path;
        r.stream_handler = handler;
        r.is_streaming = true;
        routes_.push_back(std::move(r));
    }

    // Start listening on the given port (blocking until stop). Returns false
    // if the socket could not be created/bound/listened (caller must exit
    // with a non-zero status — a supervisor has to see the failure).
    bool start(int port) {
        port_ = port;

#ifdef _WIN32
        WSADATA wsa_data;
        int wsa_result = WSAStartup(MAKEWORD(2, 2), &wsa_data);
        if (wsa_result != 0) {
            std::cerr << "[PromeServe] WSAStartup failed: " << wsa_result << std::endl;
            return false;
        }
        wsa_started_ = true;
#else
        // Ignore SIGPIPE so we don't crash on broken connections
        signal(SIGPIPE, SIG_IGN);
#endif

        socket_t ls = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (ls == INVALID_SOCK) {
            std::cerr << "[PromeServe] Failed to create socket" << std::endl;
            return false;
        }

        // Allow port reuse
        int opt = 1;
#ifdef _WIN32
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR,
                   reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        // SECURITY (audit 2026-06-02 _security #9): по умолчанию bind на
        // 127.0.0.1, НЕ 0.0.0.0. Сервер с tool-calling/MCP на LAN без auth =
        // RCE-вектор. Явное открытие наружу — через PROMESERVE_HOST=0.0.0.0
        // (осознанное решение оператора, а не дефолт).
        const char* host_env = std::getenv("PROMESERVE_HOST");
        const char* bind_host = host_env ? host_env : "127.0.0.1";
        if (::inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) {
            // Невалидный хост → безопасный fallback на loopback.
            std::cerr << "[PromeServe] invalid PROMESERVE_HOST='" << bind_host
                      << "', binding 127.0.0.1" << std::endl;
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            bind_host = "127.0.0.1";
        }
        addr.sin_port = htons(static_cast<uint16_t>(port));

        if (::bind(ls, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::cerr << "[PromeServe] Failed to bind to port " << port << std::endl;
            CLOSE_SOCKET(ls);
            return false;
        }

        if (::listen(ls, 16) != 0) {
            std::cerr << "[PromeServe] Failed to listen" << std::endl;
            CLOSE_SOCKET(ls);
            return false;
        }

        listen_sock_.store(ls);
        running_ = true;
        if (stopping_) {  // stop requested before we got here
            running_ = false;
        }

        // Start the worker pool
        size_t n_workers = config_.worker_threads;
        if (n_workers == 0) {
            n_workers = std::thread::hardware_concurrency();
            if (n_workers == 0) n_workers = 4;
        }
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            pool_stop_ = false;
        }
        queued_ = 0;
        workers_.reserve(n_workers);
        for (size_t i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }

        std::cout << "[PromeServe] Listening on http://" << bind_host << ":" << port
                  << " (workers=" << n_workers
                  << " queue=" << config_.max_queue_depth
                  << " timeout=" << config_.server_timeout_ms << "ms"
                  << " io-timeout=" << config_.io_timeout_ms << "ms)" << std::endl;
        if (std::string(bind_host) == "127.0.0.1") {
            std::cout << "[PromeServe] bound to loopback only — для доступа извне: "
                      << "PROMESERVE_HOST=0.0.0.0 (только в доверенной сети!)" << std::endl;
        }

        accept_loop();

        // Graceful shutdown (normal thread context, never a signal handler):
        // stop accepting, answer queued-but-not-started connections with 503,
        // let in-flight requests observe stopping_flag() and finish, join.
        socket_t s = listen_sock_.exchange(INVALID_SOCK);
        if (s != INVALID_SOCK) CLOSE_SOCKET(s);
        if (on_stopping_) on_stopping_();
        join_workers_();
        std::cout << "[PromeServe] Stopped" << std::endl;
        return true;
    }

    // Request shutdown. Async-signal-safe (atomics + shutdown(2) only): may be
    // called from a signal handler or any thread. The thread blocked in
    // start() performs the actual teardown.
    void request_stop() {
        stopping_.store(true);
        running_.store(false);
#ifdef _WIN32
        // Winsock: closesocket wakes a blocked accept (Ctrl+C handler runs on
        // its own thread, so this is an ordinary call here).
        socket_t s = listen_sock_.exchange(INVALID_SOCK);
        if (s != INVALID_SOCK) {
            ::shutdown(s, SD_BOTH);
            CLOSE_SOCKET(s);
        }
#else
        // shutdown(2) is async-signal-safe and wakes accept() in any thread;
        // the fd itself is closed by the thread running start().
        socket_t s = listen_sock_.load();
        if (s != INVALID_SOCK) ::shutdown(s, SHUT_RDWR);
#endif
    }

    // Backward-compatible alias.
    void stop() { request_stop(); }

    bool is_running() const { return running_; }
    int port() const { return port_; }

private:
    void join_workers_() {
        {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            pool_stop_ = true;
        }
        queue_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
#ifdef _WIN32
        if (wsa_started_) { WSACleanup(); wsa_started_ = false; }
#endif
    }

    void accept_loop() {
        while (running_) {
            struct sockaddr_in client_addr;
#ifdef _WIN32
            int addr_len = sizeof(client_addr);
#else
            socklen_t addr_len = sizeof(client_addr);
#endif
            socket_t ls = listen_sock_.load();
            if (ls == INVALID_SOCK) break;
            socket_t client = ::accept(ls,
                                       reinterpret_cast<struct sockaddr*>(&client_addr),
                                       &addr_len);
            if (client == INVALID_SOCK) {
                if (running_) {
#ifndef _WIN32
                    // Persistent errors (EMFILE...) must not spin a core.
                    if (errno != EINTR) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
#endif
                    continue;
                }
                break;  // Server shutting down
            }
            if (!running_) {
                send_busy_response(client, "server shutting down");
                CLOSE_SOCKET(client);
                break;
            }

            // Enqueue for worker pool. On queue-full, return 503.
            bool accepted = false;
            {
                std::lock_guard<std::mutex> lock(queue_mutex_);
                if (queue_.size() < config_.max_queue_depth) {
                    queue_.push(client);
                    ++queued_;
                    accepted = true;
                }
            }
            if (accepted) {
                queue_cv_.notify_one();
            } else {
                send_busy_response(client, "server busy, retry later");
                CLOSE_SOCKET(client);
            }
        }
    }

    void worker_loop() {
        while (true) {
            socket_t client = INVALID_SOCK;
            {
                std::unique_lock<std::mutex> lock(queue_mutex_);
                queue_cv_.wait(lock, [this]() {
                    return pool_stop_ || !queue_.empty();
                });
                if (pool_stop_ && queue_.empty()) return;
                client = queue_.front();
                queue_.pop();
            }
            if (client != INVALID_SOCK) {
                if (stopping_) {
                    // Accepted but not started before shutdown: bounded exit.
                    send_busy_response(client, "server shutting down");
                    CLOSE_SOCKET(client);
                } else {
                    handle_connection(client);
                }
                --queued_;
            }
        }
    }

    // Fast 503 response (queue full / shutting down).
    void send_busy_response(socket_t client, const char* why) {
        std::string body = std::string("{\"error\":\"") + why + "\"}";
        std::ostringstream oss;
        oss << "HTTP/1.1 503 Service Unavailable\r\n"
            << "Content-Type: application/json\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Retry-After: 1\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Connection: close\r\n"
            << "\r\n"
            << body;
        std::string raw = oss.str();
        net::set_timeout(client, SO_SNDTIMEO, 1000);
        net::send_all(client, raw.data(), raw.size(),
                      net::Clock::now() + std::chrono::milliseconds(1000));
    }

    bool send_response(socket_t client, HttpResponse& resp) {
        add_cors_headers(resp);
        std::string raw = resp.serialize();
        return net::send_all(client, raw.data(), raw.size(),
                             net::transfer_deadline(raw.size(), config_.io_timeout_ms));
    }

    static HttpResponse internal_error_(const char* what) {
        std::string msg = what ? what : "unknown exception";
        std::string esc;
        for (char c : msg) {
            if (c == '"' || c == '\\') { esc += '\\'; esc += c; }
            else if (static_cast<unsigned char>(c) < 0x20) esc += ' ';
            else esc += c;
        }
        return json_error_response(500, "{\"error\":\"internal error: " + esc + "\"}");
    }

    void handle_connection(socket_t client) {
        // Disable Nagle's algorithm for low-latency streaming
        int flag = 1;
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY,
                   reinterpret_cast<const char*>(&flag), sizeof(flag));
        // Inactivity timeouts in both directions (receive timeout alone does
        // not protect against a client that stops reading the response).
        net::set_timeout(client, SO_RCVTIMEO, config_.io_timeout_ms);
        net::set_timeout(client, SO_SNDTIMEO, config_.io_timeout_ms);

        // Receive full request
        HttpRequest request;
        HttpResponse early;
        ParseResult pr = parse_request(client, request, early);
        if (pr == ParseResult::Drop) {
            CLOSE_SOCKET(client);
            return;
        }
        if (pr == ParseResult::Reply) {
            send_response(client, early);
            CLOSE_SOCKET(client);
            return;
        }

        // Match route
        const Route* matched = nullptr;
        for (auto& r : routes_) {
            if (r.method == request.method && r.path == request.path) {
                matched = &r;
                break;
            }
        }

        // Handle OPTIONS (CORS preflight)
        if (request.method == "OPTIONS") {
            HttpResponse resp;
            resp.status = 204;
            resp.headers["Content-Length"] = "0";
            send_response(client, resp);
            CLOSE_SOCKET(client);
            return;
        }

        if (!matched) {
            // HEAD on existing GET routes
            if (request.method == "HEAD") {
                for (auto& r : routes_) {
                    if (r.method == "GET" && r.path == request.path) {
                        matched = &r;
                        break;
                    }
                }
            }

            if (!matched) {
                HttpResponse resp;
                resp.status = 404;
                resp.set_json("{\"error\":\"not found\"}");
                send_response(client, resp);
                CLOSE_SOCKET(client);
                return;
            }
        }

        if (matched->is_streaming) {
#ifdef PT_DEBUG_HTTP
            std::cerr << "[HTTP] Streaming request: " << request.method << " " << request.path
                      << " body_size=" << request.body.size() << std::endl;
#endif
            // Headers are prepared but sent lazily on the first chunk.
            HttpResponse head;
            head.status = 200;
            head.set_ndjson_streaming();
            add_cors_headers(head);
            StreamWriter writer(client, head, config_.io_timeout_ms);

            HttpResponse handler_resp;
            try {
                handler_resp = matched->stream_handler(request, writer);
            } catch (const std::exception& e) {
                std::cerr << "[HTTP] handler exception: " << e.what() << std::endl;
                handler_resp = internal_error_(e.what());
            } catch (...) {
                std::cerr << "[HTTP] handler exception: unknown" << std::endl;
                handler_resp = internal_error_(nullptr);
            }
#ifdef PT_DEBUG_HTTP
            std::cerr << "[HTTP] Handler returned, started=" << writer.started()
                      << " closed=" << writer.is_closed() << std::endl;
#endif
            if (!writer.started()) {
                // Nothing streamed: regular response with the real status.
                send_response(client, handler_resp);
            } else {
                // Already streaming: a late error becomes the terminal line.
                if (!handler_resp.streaming && handler_resp.status >= 400 &&
                    !handler_resp.body.empty()) {
                    writer.write(handler_resp.body + "\n");
                }
                if (!writer.is_closed()) {
                    writer.finish();
                }
            }
        } else {
            HttpResponse resp;
            try {
                resp = matched->handler(request);
            } catch (const std::exception& e) {
                std::cerr << "[HTTP] handler exception: " << e.what() << std::endl;
                resp = internal_error_(e.what());
            } catch (...) {
                std::cerr << "[HTTP] handler exception: unknown" << std::endl;
                resp = internal_error_(nullptr);
            }
            if (request.method == "HEAD") {
                // Keep the GET Content-Length, drop the body.
                resp.headers["Content-Length"] = std::to_string(resp.body.size());
                resp.body.clear();
            }
            send_response(client, resp);
        }

        CLOSE_SOCKET(client);
    }

    // ========================================================================
    // HTTP Request Parser
    // ========================================================================

    enum class ParseResult { Ok, Reply, Drop };

    // recv() with an absolute deadline on top of the per-call inactivity
    // timeout (a client dribbling one byte per io_timeout would otherwise
    // hold the worker forever — slowloris).
    int recv_until(socket_t client, char* buf, int len, net::Clock::time_point deadline) {
        int64_t left = net::ms_until(deadline);
        if (left <= 0) return -1;
        net::set_timeout(client, SO_RCVTIMEO, std::min<int64_t>(left, config_.io_timeout_ms));
        while (true) {
            int n = static_cast<int>(::recv(client, buf, len, 0));
#ifndef _WIN32
            if (n < 0 && errno == EINTR) continue;
#endif
            return n;
        }
    }

    ParseResult parse_request(socket_t client, HttpRequest& req, HttpResponse& early) {
        // Read data in chunks until we have the full headers
        std::string buffer;
        char chunk[4096];
        size_t header_end = std::string::npos;
        const auto header_deadline = net::Clock::now() +
                                     std::chrono::milliseconds(config_.io_timeout_ms);

        while (header_end == std::string::npos) {
            int n = recv_until(client, chunk, sizeof(chunk), header_deadline);
            if (n <= 0) return ParseResult::Drop;   // closed, error or deadline
            buffer.append(chunk, n);
            header_end = buffer.find("\r\n\r\n");
            if (header_end == std::string::npos && buffer.size() > 1024 * 1024) {
                // Protect against absurdly large headers
                return ParseResult::Drop;
            }
        }

        // Parse request line
        size_t first_line_end = buffer.find("\r\n");
        if (first_line_end == std::string::npos) return ParseResult::Drop;
        std::string request_line = buffer.substr(0, first_line_end);

        // METHOD /path HTTP/1.1
        size_t sp1 = request_line.find(' ');
        if (sp1 == std::string::npos) return ParseResult::Drop;
        size_t sp2 = request_line.find(' ', sp1 + 1);
        if (sp2 == std::string::npos) return ParseResult::Drop;

        req.method = request_line.substr(0, sp1);
        std::string full_path = request_line.substr(sp1 + 1, sp2 - sp1 - 1);

        // Split path and query string
        size_t qmark = full_path.find('?');
        if (qmark != std::string::npos) {
            req.path = full_path.substr(0, qmark);
            req.query_string = full_path.substr(qmark + 1);
        } else {
            req.path = full_path;
        }

        // Parse headers. `header_end` points to the CRLF that PRECEDES the blank
        // line separating headers from body, so the last header's terminating
        // CRLF starts exactly at header_end. We must accept line_end == header_end.
        size_t pos = first_line_end + 2;
        while (pos < header_end) {
            size_t line_end = buffer.find("\r\n", pos);
            if (line_end == std::string::npos || line_end > header_end) break;
            std::string line = buffer.substr(pos, line_end - pos);
            size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::string key = line.substr(0, colon);
                std::string value = line.substr(colon + 1);
                // Trim leading whitespace from value
                size_t val_start = value.find_first_not_of(" \t");
                if (val_start != std::string::npos) {
                    value = value.substr(val_start);
                }
                req.headers[key] = value;
            }
            pos = line_end + 2;
        }

        // Body: Content-Length must be valid and within the limit. An
        // oversized body is rejected (413), never silently truncated; an
        // incomplete body (client aborted / stalled) is never processed.
        int64_t content_len = req.content_length();
        if (content_len < 0) {
            early = json_error_response(400, "{\"error\":\"invalid Content-Length\"}");
            return ParseResult::Reply;
        }
        if (content_len > config_.max_body_bytes) {
            early = json_error_response(413,
                "{\"error\":\"request body too large (limit " +
                std::to_string(config_.max_body_bytes) + " bytes)\"}");
            return ParseResult::Reply;
        }
        if (content_len > 0) {
            size_t body_start = header_end + 4;
            req.body = buffer.substr(body_start);
            const auto body_deadline = net::transfer_deadline(
                static_cast<size_t>(content_len), config_.io_timeout_ms);
            while (static_cast<int64_t>(req.body.size()) < content_len) {
                int n = recv_until(client, chunk, sizeof(chunk), body_deadline);
                if (n <= 0) return ParseResult::Drop;   // truncated body
                req.body.append(chunk, n);
            }
            // Trim body to exact content length
            if (static_cast<int64_t>(req.body.size()) > content_len) {
                req.body.resize(static_cast<size_t>(content_len));
            }
        }

        req.received_at = std::chrono::steady_clock::now();
        return ParseResult::Ok;
    }

    void add_cors_headers(HttpResponse& resp) {
        // SECURITY (A14): исполняющие маршруты помечают suppress_cors — им НЕ
        // отдаём wildcard ACAO (иначе браузерная страница читает результат
        // tool-исполнения). Same-origin Web UI и CLI работают без ACAO.
        if (resp.suppress_cors) return;
        resp.headers["Access-Control-Allow-Origin"] = "*";
        resp.headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS";
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization";
        resp.headers["Access-Control-Max-Age"] = "86400";
    }

    // Members
    std::atomic<socket_t> listen_sock_;
    std::atomic<bool> running_;
    std::atomic<bool> stopping_;
    std::function<void()> on_stopping_;
    int port_;
    ServerConfig config_;
    std::vector<Route> routes_;
#ifdef _WIN32
    bool wsa_started_ = false;
#endif

    // Worker pool + bounded request queue.
    std::vector<std::thread> workers_;
    std::queue<socket_t> queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    bool pool_stop_;
    std::atomic<size_t> queued_;
};

}  // namespace promeserve
