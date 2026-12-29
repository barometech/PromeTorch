#pragma once
// HTTP-клиент. http:// — свои сокеты (Winsock / BSD), https:// — системный TLS
// (WinHTTP на Windows). Тело ответа можно получать по мере прихода.

#include <atomic>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace pa {

struct HttpRequest {
    std::string method = "GET";
    std::string url;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    int connect_timeout_ms = 10000;
    int idle_timeout_ms = 600000;  // сколько ждать следующих байт ответа
    int first_byte_timeout_ms = 0; // сколько ждать начала ответа; 0 — столько же, сколько следующих байт
};

struct HttpResponse {
    int status = 0;        // 0 — ответа нет, причина в error
    std::string body;      // при потоковом приёме сюда попадает только тело ответов не 2xx
    std::string error;
    bool cancelled = false;
    std::vector<std::pair<std::string, std::string>> headers;  // имена в нижнем регистре
    std::string header(const std::string& name) const {
        for (auto& h : headers) if (h.first == name) return h.second;
        return std::string();
    }
    bool ok() const { return status >= 200 && status < 300; }
};

using BodyFn = std::function<void(const char*, size_t)>;

// on_body вызывается для кусков тела ответов 2xx. cancel проверяется не реже 10 раз в секунду.
HttpResponse http_request(const HttpRequest& req, const BodyFn& on_body = nullptr,
                          const std::atomic<bool>* cancel = nullptr);

struct Url {
    std::string scheme, host, path;
    int port = 0;
    bool valid = false;
};
Url parse_url(const std::string& url);

// Раскодировщик Transfer-Encoding: chunked. Вынесен наружу ради тестов.
class ChunkedDecoder {
public:
    // Возвращает false при ошибке формата. Раскодированные данные отдаёт в out.
    bool feed(const char* data, size_t n, const BodyFn& out);
    bool done() const { return state_ == Done; }

private:
    enum State { Size, SizeLF, Data, DataCR, DataLF, Trailer, TrailerLF, Done };
    State state_ = Size;
    size_t remain_ = 0;
    bool any_digit_ = false;
    bool in_ext_ = false;
    bool trailer_line_empty_ = true;
};

}  // namespace pa
