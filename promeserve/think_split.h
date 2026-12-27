#pragma once
// ============================================================================
// ThinkSplit — отделяет размышления <think>…</think> в начале ответа модели
// (Qwen3, DeepSeek-R1) от самого ответа, в том числе по кускам потока.
//   * ответ начинается (после пробелов) с <think> — всё до </think> идёт в
//     thinking, остальное в content; пробелы сразу после <think>, перед </think>
//     и в начале ответа отбрасываются;
//   * иначе всё идёт в content как есть;
//   * тег может прийти разрезанным по кускам — возможное начало тега
//     придерживается до следующего куска;
//   * размышления без </think> (ответ оборвался) — целиком thinking.
// Так отдают Ollama 0.9+ (message.thinking при "think": true) и vLLM с
// разборщиком размышлений (reasoning_content).
// ============================================================================
#include <string>
#include <utility>

namespace promeserve {

class ThinkSplit {
public:
    // кусок ответа → {добавка к thinking, добавка к content}
    std::pair<std::string, std::string> feed(const std::string& piece) {
        buf_ += piece;
        std::string th, co;
        step_(th, co, false);
        return {th, co};
    }
    // конец ответа: всё придержанное
    std::pair<std::string, std::string> flush() {
        std::string th, co;
        step_(th, co, true);
        return {th, co};
    }
    // целый ответ сразу
    static std::pair<std::string, std::string> split(const std::string& text) {
        ThinkSplit s;
        auto a = s.feed(text);
        auto b = s.flush();
        return {a.first + b.first, a.second + b.second};
    }

private:
    enum class St { Start, ThinkLead, Think, ContentLead, Content };
    St st_ = St::Start;
    std::string buf_;

    static bool ws_(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
    // длина самого длинного конца s, который является началом tag
    static size_t tag_prefix_tail_(const std::string& s, const std::string& tag) {
        for (size_t n = std::min(s.size(), tag.size() - 1); n > 0; --n)
            if (s.compare(s.size() - n, n, tag, 0, n) == 0) return n;
        return 0;
    }

    void step_(std::string& th, std::string& co, bool end) {
        static const std::string OPEN = "<think>", CLOSE = "</think>";
        for (;;) {
            switch (st_) {
                case St::Start: {
                    size_t i = 0;
                    while (i < buf_.size() && ws_(buf_[i])) ++i;
                    const std::string t = buf_.substr(i);
                    if (t.compare(0, OPEN.size(), OPEN) == 0) {
                        buf_ = t.substr(OPEN.size());
                        st_ = St::ThinkLead;
                        continue;
                    }
                    if (!end && t.size() < OPEN.size() && OPEN.compare(0, t.size(), t) == 0) return;   // ждём
                    st_ = St::Content;   // не размышления: всё как есть
                    continue;
                }
                case St::ThinkLead: {
                    size_t i = 0;
                    while (i < buf_.size() && ws_(buf_[i])) ++i;
                    buf_.erase(0, i);
                    if (buf_.empty()) return;
                    st_ = St::Think;
                    continue;
                }
                case St::Think: {
                    const size_t c = buf_.find(CLOSE);
                    if (c != std::string::npos) {
                        size_t e = c;
                        while (e > 0 && ws_(buf_[e - 1])) --e;
                        th += buf_.substr(0, e);
                        buf_.erase(0, c + CLOSE.size());
                        st_ = St::ContentLead;
                        continue;
                    }
                    if (end) {
                        size_t e = buf_.size();
                        while (e > 0 && ws_(buf_[e - 1])) --e;
                        th += buf_.substr(0, e);
                        buf_.clear();
                        return;
                    }
                    // придержать возможное начало </think> и пробелы перед ним
                    size_t keep = tag_prefix_tail_(buf_, CLOSE);
                    size_t e = buf_.size() - keep;
                    while (e > 0 && ws_(buf_[e - 1])) --e;
                    th += buf_.substr(0, e);
                    buf_.erase(0, e);
                    return;
                }
                case St::ContentLead: {
                    size_t i = 0;
                    while (i < buf_.size() && ws_(buf_[i])) ++i;
                    buf_.erase(0, i);
                    if (buf_.empty()) return;
                    st_ = St::Content;
                    continue;
                }
                case St::Content:
                    co += buf_;
                    buf_.clear();
                    return;
            }
        }
    }
};

}  // namespace promeserve
