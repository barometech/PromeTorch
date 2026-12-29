// Терминальный интерфейс.
//
// Экран делится на две части. Всё законченное (сообщения, карточки инструментов, диффы)
// печатается в обычную прокрутку терминала и остаётся в ней. Внизу — «живая область»:
// хвост ответа, который ещё пишется, строка состояния, запрос разрешения, поле ввода.
// Она перерисовывается на месте. Модель работает в отдельном потоке, поэтому печатать
// следующий запрос можно, не дожидаясь конца хода.

#include "version.h"
#include "tui.h"

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include "proc.h"
#include "render.h"
#include "term.h"

namespace pa {

namespace {

const char* kVersion = PA_VERSION;

std::string to_utf8(const std::u32string& s) {
    std::string out;
    for (char32_t c : s) utf8_append(out, static_cast<uint32_t>(c));
    return out;
}

std::u32string from_utf8(const std::string& s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) out.push_back(static_cast<char32_t>(utf8_next(s, i)));
    return out;
}

struct UiEvent {
    enum Kind { Agent, Permission, JobDone, Card } kind = Agent;
    AgentEvent ev;
    bool has_result = false;
    ToolResult result;
    PermissionRequest perm;
    std::vector<std::string> lines;  // для Card — готовые строки
    std::string context;             // для Card — что добавить к следующему запросу
};

struct Command {
    const char* name;
    const char* args;
    const char* help;
};

const Command kCommands[] = {
    {"/help", "", "команды и клавиши"},
    {"/model", "[провайдер/модель]", "показать модели или сменить модель"},
    {"/mode", "[ask|auto-edit|plan|yolo]", "режим разрешений"},
    {"/undo", "", "откатить последний ход с правками файлов"},
    {"/diff", "", "последний дифф целиком"},
    {"/compact", "", "сжать историю в сводку"},
    {"/clear", "", "начать новую сессию"},
    {"/resume", "", "продолжить прошлую сессию этого проекта"},
    {"/stats", "", "токены, время и скорость за сессию"},
    {"/thinking", "", "показывать размышления модели целиком"},
    {"/quit", "", "выход"},
};

class Tui {
public:
    explicit Tui(Agent& agent) : agent_(agent), md_(th_) {}

    int run(const std::string& initial) {
        std::string err;
        if (!term_.init(err)) {
            std::fprintf(stderr, "Диалог невозможен: %s.\nДля запуска без диалога: promecode -p \"запрос\"\n", err.c_str());
            return 2;
        }
        th_.truecolor = term_.truecolor();
        th_.rich = term_.rich_glyphs();
        th_.color = std::getenv("NO_COLOR") == nullptr;
        md_ = MarkdownRenderer(th_);
        term_.size(cols_, rows_);
        show_thinking_ = agent_.config().show_thinking;
        mode_ = agent_.mode();
        load_history();
        banner();

        agent_.on_event = [this](const AgentEvent& e) {
            if (!e.agent.empty() || e.type == AgentEvent::PlanUpdate) return;   // показ субагентов и списка задач — в окне
            UiEvent u;
            u.ev = e;
            u.ev.result = nullptr;
            if (e.result) {
                u.has_result = true;
                u.result = *e.result;
            }
            push(std::move(u));
        };
        agent_.on_permission = [this](const PermissionRequest& r) {
            UiEvent u;
            u.kind = UiEvent::Permission;
            u.perm = r;
            std::unique_lock<std::mutex> lk(mu_);
            if (shutting_down_) return PermissionAnswer();
            perm_answered_ = false;
            events_.push_back(std::move(u));
            perm_cv_.wait(lk, [this] { return perm_answered_ || shutting_down_; });
            return shutting_down_ ? PermissionAnswer() : perm_answer_;
        };

        if (!trim(initial).empty()) submit(initial);

        double last_draw = 0;
        while (!quit_) {
            pump_events();
            double now = now_ms();
            if (dirty_ || (busy_ && now - last_draw > 80) || (!flash_.empty() && now > flash_until_)) {
                if (!flash_.empty() && now > flash_until_) flash_.clear();
                draw();
                last_draw = now;
            }
            Key k;
            if (term_.read_key(k, busy_ ? 30 : 200)) {
                handle_key(k);
                while (!quit_ && term_.read_key(k, 0)) handle_key(k);
                dirty_ = true;
            }
        }

        agent_.cancel();
        job_cancel_.store(true);
        {
            std::lock_guard<std::mutex> lk(mu_);
            shutting_down_ = true;
        }
        perm_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        agent_.on_event = nullptr;
        agent_.on_permission = nullptr;
        // Курсор — под живую область, чтобы приглашение оболочки не легло поверх неё.
        std::string out = "\r";
        if (live_rows_ > 0 && caret_row_ > 0) out += "\x1b[" + std::to_string(caret_row_) + "A";
        out += "\x1b[J";
        term_.write(out);
        term_.restore();
        return 0;
    }

private:
    // ---------- очередь событий ----------

    void push(UiEvent u) {
        std::lock_guard<std::mutex> lk(mu_);
        events_.push_back(std::move(u));
    }

    void pump_events() {
        std::deque<UiEvent> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch.swap(events_);
        }
        for (auto& u : batch) {
            handle_event(u);
            dirty_ = true;
        }
    }

    // ---------- печать в прокрутку ----------

    enum Block { BNone, BUser, BText, BTool, BNote };

    void commit(const std::string& line) {
        bool blank = display_width(line) == 0;
        if (blank && last_blank_) return;
        commit_.push_back(line);
        last_blank_ = blank;
    }
    void begin_block(Block b) {
        // Карточки инструментов и заметки идут плотно, остальное отделяется пустой строкой.
        bool tight = (b == BTool && last_block_ == BTool) || (b == BNote && last_block_ == BNote);
        if (last_block_ != BNone && !tight) commit(std::string());
        last_block_ = b;
    }
    void note(const std::string& text, const std::string& color = std::string()) {
        begin_block(BNote);
        const std::string c = color.empty() ? th_.dim() : color;
        for (auto& l : split_lines(text))
            for (auto& row : wrap_styled(c + clean_line(l), cols_ - 1, "  " + c + "· " + th_.reset(), "    "))
                commit(row);
    }

    void banner() {
        commit(std::string());
        // Название — градиентом от оранжевого к янтарному.
        std::string title = "promecode";
        std::string line = "  " + th_.accent() + "▲ " + th_.bold();
        for (size_t i = 0; i < title.size(); ++i) {
            int t = static_cast<int>(i * 100 / (title.size() - 1));
            line += th_.fg(255, 138 + (196 - 138) * t / 100, 48 + (84 - 48) * t / 100);
            line.push_back(title[i]);
        }
        line += th_.reset() + th_.dim() + " " + kVersion + "  локальный агент для кода" + th_.reset();
        commit(line);
        commit("  " + th_.dim() + "модель " + th_.reset() + agent_.model_spec() + th_.dim() + " · режим " + th_.reset() + mode_ +
               th_.dim() + " · " + shorten_path(path_str(agent_.root()), cols_ - 40) + th_.reset());
        commit("  " + th_.dim() + "/help — команды · Shift+Tab — режим · Ctrl+J — новая строка · Esc — прервать" + th_.reset());
        std::string src = agent_.instructions_source();
        if (!src.empty()) commit("  " + th_.dim() + "инструкции: " + src + th_.reset());
        for (auto& w : agent_.config().warnings) commit("  " + th_.accent2() + "! " + clean_line(w) + th_.reset());
        last_block_ = BNote;
    }

    static std::string shorten_path(const std::string& p, int max) {
        if (max < 12) max = 12;
        if (display_width(p) <= max) return p;
        std::u32string u = from_utf8(p);
        return "…" + to_utf8(u.substr(u.size() - static_cast<size_t>(max - 1)));
    }

    // ---------- поток ответа ----------

    void stream_text(const std::string& delta) {
        end_thinking();
        if (!stream_open_) {
            begin_block(BText);
            stream_open_ = true;
            stream_blank_run_ = true;  // пустые строки в начале ответа не печатаем
        }
        stream_buf_ += delta;
        size_t nl;
        while ((nl = stream_buf_.find('\n')) != std::string::npos) {
            std::string line = stream_buf_.substr(0, nl);
            stream_buf_.erase(0, nl + 1);
            emit_stream_line(line);
        }
        // Длинный абзац без перевода строки: готовые верхние ряды печатаем, два нижних держим живыми.
        if (!stream_buf_.empty()) {
            MarkdownRenderer peek = md_;
            std::vector<std::string> rows = peek.line(stream_buf_, cols_ - 1);
            while (rows.size() > 2 && stream_rows_done_ + 2 < rows.size()) {
                commit(rows[stream_rows_done_]);
                ++stream_rows_done_;
                stream_blank_run_ = false;
            }
        }
    }
    void emit_stream_line(const std::string& line) {
        std::vector<std::string> rows = md_.line(line, cols_ - 1);
        bool blank = rows.size() == 1 && display_width(rows[0]) == 0;
        if (blank && stream_blank_run_ && stream_rows_done_ == 0) return;
        for (size_t i = stream_rows_done_; i < rows.size(); ++i) commit(rows[i]);
        stream_rows_done_ = 0;
        stream_blank_run_ = blank;
    }
    void flush_stream() {
        if (!stream_buf_.empty()) {
            std::string rest = stream_buf_;
            stream_buf_.clear();
            emit_stream_line(rest);
        }
        stream_rows_done_ = 0;
        stream_open_ = false;
        md_ = MarkdownRenderer(th_);
    }
    void end_thinking() {
        if (!thinking_) return;
        thinking_ = false;
        double took = now_ms() - think_started_;
        begin_block(BNote);
        if (show_thinking_ && !trim(think_buf_).empty()) {
            for (auto& l : split_lines(trim(think_buf_)))
                for (auto& row : wrap_styled(th_.faint() + th_.italic() + clean_line(l), cols_ - 1, "    ", "    ")) commit(row);
        }
        commit("  " + th_.dim() + th_.g_think() + " размышлял " + human_ms(took) + th_.reset());
        think_buf_.clear();
    }

    // ---------- события агента ----------

    void handle_event(UiEvent& u) {
        if (u.kind == UiEvent::Permission) {
            end_thinking();
            flush_stream();
            perm_active_ = true;
            perm_feedback_ = false;
            perm_req_ = u.perm;
            phase_ = "ждёт разрешения";
            detail_.clear();
            return;
        }
        if (u.kind == UiEvent::Card) {
            begin_block(BTool);
            for (auto& l : u.lines) commit(l);
            if (!u.context.empty()) pending_context_ += u.context;
            return;
        }
        if (u.kind == UiEvent::JobDone) {
            if (worker_.joinable()) worker_.join();
            busy_ = false;
            phase_.clear();
            detail_.clear();
            mode_ = agent_.mode();
            if (!queue_.empty()) {
                std::string next = queue_.front();
                queue_.pop_front();
                submit(next);
            }
            return;
        }
        const AgentEvent& e = u.ev;
        using E = AgentEvent;
        switch (e.type) {
            case E::TurnStart:
                turn_steps_ = 0;
                turn_prompt_ = turn_completion_ = turn_cached_ = 0;
                turn_gen_ms_ = 0;
                break;
            case E::StepStart:
                ++turn_steps_;
                phase_ = "ждёт модель";
                detail_.clear();
                break;
            case E::ThinkingDelta:
                if (!thinking_) {
                    flush_stream();
                    thinking_ = true;
                    think_started_ = now_ms();
                    think_buf_.clear();
                }
                think_buf_ += e.text;
                phase_ = "размышляет";
                break;
            case E::TextDelta:
                phase_ = "пишет ответ";
                stream_text(e.text);
                break;
            case E::ToolPending:
                end_thinking();
                phase_ = "готовит вызов";
                detail_ = e.tool;
                break;
            case E::AssistantDone:
                end_thinking();
                flush_stream();
                break;
            case E::ToolStart:
                end_thinking();
                flush_stream();
                phase_ = "выполняет";
                detail_ = e.tool + "  " + first_line(e.subject);
                break;
            case E::ToolEnd:
                if (u.has_result) tool_card(e, u.result);
                phase_ = "ждёт модель";
                detail_.clear();
                break;
            case E::UsageUpdate:
                turn_prompt_ += e.usage.prompt_tokens;
                turn_completion_ += e.usage.completion_tokens;
                turn_cached_ += e.usage.cached_tokens;
                if (e.usage.completion_tokens > 0 && e.usage.total_ms > e.usage.ttft_ms) turn_gen_ms_ += e.usage.total_ms - e.usage.ttft_ms;
                if (e.usage.prompt_tokens > 0) ctx_tokens_ = e.usage.prompt_tokens + e.usage.completion_tokens;
                break;
            case E::Notice:
                end_thinking();
                flush_stream();
                note(e.text);
                if (e.text.find("история сжата") != std::string::npos) ctx_tokens_ = 0;
                break;
            case E::Error:
                end_thinking();
                flush_stream();
                begin_block(BNote);
                for (auto& row : wrap_styled(th_.red() + clean_line(e.text), cols_ - 1, "  " + th_.red() + th_.g_fail() + " ошибка: " + th_.reset(), "    "))
                    commit(row);
                break;
            case E::PlanUpdate: break;
            case E::TurnEnd:
                end_thinking();
                flush_stream();
                turn_summary(e.text);
                perm_active_ = false;
                break;
        }
    }

    static std::string first_line(const std::string& s) {
        size_t nl = s.find('\n');
        return nl == std::string::npos ? s : s.substr(0, nl) + " …";
    }

    void tool_card(const AgentEvent& e, const ToolResult& r) {
        begin_block(BTool);
        std::string tail = th_.dim() + " · " + clean_line(first_line(r.summary)) + " · " + human_ms(r.ms) + th_.reset();
        int avail = cols_ - 1 - 4 - display_width(e.tool) - 2 - display_width(tail);
        if (avail < 12) {
            tail = th_.dim() + " · " + human_ms(r.ms) + th_.reset();
            avail = cols_ - 1 - 4 - display_width(e.tool) - 2 - display_width(tail);
        }
        std::string subject = truncate_to(clean_line(first_line(e.subject)), avail < 8 ? 8 : avail);
        commit("  " + (r.is_error ? th_.red() : th_.green()) + th_.g_dot() + th_.reset() + " " + th_.bold() + e.tool + th_.reset() + "  " +
               subject + th_.reset() + tail);
        if (r.has_diff) {
            last_diff_ = r.diff;
            have_diff_ = true;
            for (auto& l : render_diff(r.diff, th_, cols_, 24)) commit(l);
            return;
        }
        std::vector<std::string> lines = split_lines(r.content);
        while (!lines.empty() && trim(lines.back()).empty()) lines.pop_back();
        std::string gutter = "    " + th_.faint() + th_.g_bar() + th_.reset() + " ";
        if (e.tool == "run_command") {
            if (!lines.empty() && starts_with(lines.back(), "[код выхода")) lines.pop_back();
            size_t keep = r.is_error ? 15 : 6;
            size_t from = lines.size() > keep ? lines.size() - keep : 0;
            if (from > 0) commit("    " + th_.faint() + "… выше ещё " + plural_ru(static_cast<long long>(from), "строка", "строки", "строк") + th_.reset());
            for (size_t i = from; i < lines.size(); ++i)
                commit(gutter + th_.dim() + truncate_to(clean_line(lines[i]), cols_ - 8) + th_.reset());
        } else if (r.is_error) {
            for (size_t i = 0; i < lines.size() && i < 4; ++i)
                for (auto& row : wrap_styled(th_.red() + clean_line(lines[i]), cols_ - 1, gutter, gutter)) commit(row);
        }
    }

    void turn_summary(const std::string& reason) {
        std::string s;
        if (reason == "cancelled") s = "прервано";
        else if (reason == "max_steps") s = "достигнут предел шагов (" + std::to_string(agent_.config().max_steps) + ") — напиши «продолжай»";
        else if (reason == "denied") s = "остановлено: вызов отклонён";
        else if (reason == "error") s = "ход остановлен из-за ошибки";
        std::string m = plural_ru(turn_steps_, "шаг", "шага", "шагов") + " · " + human_ms(now_ms() - turn_started_);
        if (turn_prompt_ > 0 || turn_completion_ > 0) {
            m += " · ↑" + fmt_count(turn_prompt_) + " ↓" + fmt_count(turn_completion_) + " ток";
            if (turn_cached_ > 0 && turn_prompt_ > 0) m += " · кэш " + std::to_string(turn_cached_ * 100 / turn_prompt_) + "%";
            if (turn_gen_ms_ > 50 && turn_completion_ > 1) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), " · %.0f ток/с", static_cast<double>(turn_completion_) * 1000.0 / turn_gen_ms_);
                m += buf;
            }
        }
        begin_block(BNote);
        if (!s.empty()) commit("  " + th_.accent2() + "· " + s + th_.reset());
        commit("  " + th_.faint() + "· " + m + th_.reset());
    }

    // ---------- запуск работы ----------

    void start_job(const std::string& phase, std::function<void()> fn) {
        busy_ = true;
        phase_ = phase;
        detail_.clear();
        turn_started_ = now_ms();
        job_cancel_.store(false);
        worker_ = std::thread([this, fn] {
            fn();
            UiEvent u;
            u.kind = UiEvent::JobDone;
            push(std::move(u));
        });
    }

    void user_block(const std::string& text) {
        begin_block(BUser);
        std::string head = th_.bg_user() + th_.accent() + " " + th_.g_prompt() + " " + th_.reset() + th_.bg_user() + th_.bold();
        std::string cont = th_.bg_user() + "   " + th_.bold();
        bool first = true;
        for (auto& l : split_lines(text)) {
            // Текст без стилей, поэтому ряды приходят чистыми; фон дотягиваем до края сами.
            for (auto& row : wrap_styled(clean_line(l), cols_ - 5)) {
                int used = 3 + display_width(row);
                commit((first ? head : cont) + row + std::string(static_cast<size_t>(std::max(1, cols_ - 1 - used)), ' ') + th_.reset());
                first = false;
            }
        }
        if (first) commit(head + th_.reset());
    }
    void submit(const std::string& raw) {
        std::string text = trim(raw);
        if (text.empty()) return;
        if (text[0] == '/' && text.find('\n') == std::string::npos) {
            slash(text);
            return;
        }
        if (busy_) {
            queue_.push_back(text);
            return;
        }
        if (text[0] == '!') {
            shell_command(trim(text.substr(1)));
            return;
        }
        user_block(text);
        std::string full = text;
        if (!pending_context_.empty()) {
            full = pending_context_ + "\n" + text;
            pending_context_.clear();
        }
        start_job("ждёт модель", [this, full] { agent_.run_turn(full); });
    }

    void shell_command(const std::string& cmd) {
        if (cmd.empty()) return;
        user_block("! " + cmd);
        fs::path root = agent_.root();
        std::string shell = agent_.config().shell;
        int timeout = agent_.config().command_timeout_s * 1000;
        start_job("выполняет команду", [this, cmd, root, shell, timeout] {
            double t0 = now_ms();
            ProcResult pr = run_shell(cmd, root, timeout, &job_cancel_, 60000, shell);
            UiEvent u;
            u.kind = UiEvent::Card;
            bool bad = !pr.error.empty() || pr.exit_code != 0 || pr.timed_out || pr.cancelled;
            std::string status = !pr.error.empty() ? pr.error : pr.timed_out ? "остановлена по времени" : pr.cancelled ? "прервана"
                                 : "код выхода " + std::to_string(pr.exit_code);
            u.lines.push_back("  " + (bad ? th_.red() : th_.green()) + th_.g_dot() + th_.reset() + " " + th_.dim() + status + " · " +
                              human_ms(now_ms() - t0) + th_.reset());
            std::vector<std::string> lines = split_lines(pr.output);
            size_t from = lines.size() > 40 ? lines.size() - 40 : 0;
            if (from) u.lines.push_back("    " + th_.faint() + "… выше ещё " + plural_ru(static_cast<long long>(from), "строка", "строки", "строк") + th_.reset());
            for (size_t i = from; i < lines.size(); ++i)
                u.lines.push_back("    " + th_.faint() + th_.g_bar() + th_.reset() + " " + truncate_to(clean_line(lines[i]), cols_ - 8) + th_.reset());
            u.context = "[Пользователь сам выполнил команду: " + cmd + "]\n" + pr.output + "\n[" + status + "]\n";
            push(std::move(u));
        });
    }

    // ---------- команды ----------

    void slash(const std::string& line) {
        size_t sp = line.find(' ');
        std::string cmd = line.substr(0, sp);
        std::string arg = sp == std::string::npos ? std::string() : trim(line.substr(sp + 1));
        if (last_block_ == BNote) last_block_ = BText;  // вывод команды отделяем пустой строкой
        auto need_idle = [&] {
            if (!busy_) return true;
            set_flash("сначала дождись конца хода или прерви его — Esc");
            return false;
        };
        if (cmd == "/quit" || cmd == "/exit" || cmd == "/q") {
            quit_ = true;
        } else if (cmd == "/help") {
            begin_block(BNote);
            commit("  " + th_.bold() + "Команды" + th_.reset());
            for (auto& c : kCommands) {
                std::string left = std::string(c.name) + (c.args[0] ? std::string(" ") + c.args : std::string());
                commit("  " + th_.accent() + left + th_.reset() + std::string(static_cast<size_t>(std::max(1, 36 - display_width(left))), ' ') +
                       th_.dim() + c.help + th_.reset());
            }
            commit("  " + th_.accent() + "! команда" + th_.reset() + std::string(27, ' ') + th_.dim() + "выполнить команду оболочки самому" + th_.reset());
            commit(std::string());
            commit("  " + th_.bold() + "Клавиши" + th_.reset());
            const char* keys[][2] = {{"Enter", "отправить; во время хода — поставить в очередь"},
                                     {"Ctrl+J", "новая строка"},
                                     {"Shift+Tab", "сменить режим: ask → auto-edit → plan → yolo"},
                                     {"Esc", "прервать ход; в покое — очистить ввод"},
                                     {"↑ / ↓", "история запросов"},
                                     {"Tab", "дописать команду"},
                                     {"Ctrl+C", "прервать; дважды в покое — выход"}};
            for (auto& k : keys)
                commit("  " + th_.accent2() + k[0] + th_.reset() + std::string(static_cast<size_t>(std::max(1, 36 - display_width(k[0]))), ' ') +
                       th_.dim() + k[1] + th_.reset());
        } else if (cmd == "/mode") {
            if (arg.empty()) arg = next_mode(mode_);
            if (!valid_mode(arg)) { set_flash("режимы: ask, auto-edit, plan, yolo"); return; }
            set_mode(arg);
        } else if (cmd == "/thinking") {
            show_thinking_ = !show_thinking_;
            note(show_thinking_ ? "размышления модели показываются целиком" : "размышления модели свёрнуты");
        } else if (cmd == "/diff") {
            if (!have_diff_) { set_flash("правок в этой сессии ещё не было"); return; }
            begin_block(BTool);
            commit("  " + th_.bold() + last_diff_.path + th_.reset() + th_.dim() + "  +" + std::to_string(last_diff_.added) + " −" +
                   std::to_string(last_diff_.removed) + th_.reset());
            for (auto& l : render_diff(last_diff_, th_, cols_, 100000)) commit(l);
        } else if (cmd == "/stats") {
            if (!need_idle()) return;
            const SessionStats& s = agent_.stats();
            begin_block(BNote);
            auto row = [&](const std::string& k, const std::string& v) {
                commit("  " + th_.dim() + k + std::string(static_cast<size_t>(std::max(1, 22 - display_width(k))), ' ') + th_.reset() + v);
            };
            row("модель", agent_.model_spec());
            row("ходов / запросов", std::to_string(s.turns) + " / " + std::to_string(s.requests));
            row("токенов на вход", fmt_count(s.prompt_tokens) + (s.prompt_tokens > 0 ? "  (из кэша " + std::to_string(s.cached_tokens * 100 / s.prompt_tokens) + "%)" : ""));
            row("токенов на выход", fmt_count(s.completion_tokens));
            row("время модели", human_ms(s.model_ms));
            row("вызовов инструментов", std::to_string(s.tool_calls) + "  (" + human_ms(s.tool_ms) + ")");
            row("контекст", fmt_count(ctx_tokens_) + " из " + fmt_count(agent_.context_window()));
            row("сессия", agent_.session_id());
        } else if (cmd == "/model") {
            if (!need_idle()) return;
            if (arg.empty()) {
                std::string err;
                std::vector<std::string> models = agent_.list_models(err);
                begin_block(BNote);
                commit("  " + th_.dim() + "сейчас: " + th_.reset() + agent_.model_spec());
                std::string prov = agent_.model_spec().substr(0, agent_.model_spec().find('/'));
                if (!err.empty()) commit("  " + th_.dim() + "список моделей не получен: " + clean_line(err) + th_.reset());
                for (auto& m : models) commit("  " + th_.accent() + th_.g_bullet() + th_.reset() + " " + prov + "/" + clean_line(m));
                std::string provs;
                for (auto& p : agent_.config().providers) provs += (provs.empty() ? "" : ", ") + p.first;
                commit("  " + th_.dim() + "провайдеры: " + provs + " · сменить: /model провайдер/модель" + th_.reset());
                return;
            }
            if (arg.find('/') == std::string::npos) arg = agent_.model_spec().substr(0, agent_.model_spec().find('/')) + "/" + arg;
            std::string err;
            if (agent_.set_model(arg, err)) note("модель: " + arg);
            else note(err, th_.red());
        } else if (cmd == "/undo") {
            if (!need_idle()) return;
            std::string rep;
            bool ok = agent_.undo(rep);
            note(rep, ok ? std::string() : th_.accent2());
            ctx_tokens_ = 0;
        } else if (cmd == "/clear") {
            if (!need_idle()) return;
            agent_.clear();
            ctx_tokens_ = 0;
            have_diff_ = false;
            pending_context_.clear();
            note("новая сессия: история очищена");
        } else if (cmd == "/resume") {
            if (!need_idle()) return;
            std::string rep;
            agent_.resume_last(rep);
            note(rep);
        } else if (cmd == "/compact") {
            if (!need_idle()) return;
            start_job("сжимает историю", [this] {
                std::string rep;
                bool ok = agent_.compact(true, rep);
                UiEvent u;
                u.ev.type = AgentEvent::Notice;
                u.ev.text = ok ? rep : "сжатие не выполнено: " + rep;
                push(std::move(u));
            });
        } else {
            set_flash("нет команды " + cmd + " — /help покажет список");
        }
    }

    void set_mode(const std::string& m) {
        mode_ = m;
        agent_.set_mode(m);
        const char* what = m == "ask" ? "правки и команды — с вопросом"
                           : m == "auto-edit" ? "правки файлов без вопроса, команды — с вопросом"
                           : m == "plan" ? "только чтение: модель исследует и предлагает план"
                           : "всё без вопросов";
        set_flash(std::string("режим ") + m + ": " + what);
    }
    void set_flash(const std::string& s) {
        flash_ = s;
        flash_until_ = now_ms() + 3500;
    }

    // ---------- клавиши ----------

    void answer_permission(PermissionAnswer::Kind kind, const std::string& feedback = std::string()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            perm_answer_.kind = kind;
            perm_answer_.feedback = feedback;
            perm_answered_ = true;
        }
        perm_cv_.notify_all();
        begin_block(BNote);
        std::string what = perm_req_.tool + "  " + truncate_to(clean_line(first_line(perm_req_.subject)), cols_ - 40);
        if (kind == PermissionAnswer::Yes) commit("  " + th_.green() + th_.g_ok() + th_.reset() + th_.dim() + " разрешено: " + what + th_.reset());
        else if (kind == PermissionAnswer::Always)
            commit("  " + th_.green() + th_.g_ok() + th_.reset() + th_.dim() + " разрешено всегда: " + perm_req_.always_label + th_.reset());
        else
            commit("  " + th_.red() + th_.g_fail() + th_.reset() + th_.dim() + " отклонено: " + what +
                   (feedback.empty() ? std::string() : " — " + clean_line(first_line(feedback))) + th_.reset());
        perm_active_ = false;
        perm_feedback_ = false;
        phase_ = "выполняет";
    }

    void interrupt() {
        if (perm_active_) {
            answer_permission(PermissionAnswer::No);
            return;
        }
        agent_.cancel();
        job_cancel_.store(true);
        phase_ = "останавливается";
    }

    void handle_key(const Key& k) {
        if (k.type == Key::Resize) {
            term_.size(cols_, rows_);
            return;
        }
        if (k.type == Key::Eof) { quit_ = true; return; }
        if (k.type == Key::CtrlL) {
            term_.write("\x1b[2J\x1b[H");
            live_rows_ = 0;
            caret_row_ = 0;
            return;
        }
        if (k.type == Key::ShiftTab) {
            set_mode(next_mode(mode_));
            return;
        }
        if (perm_active_ && !perm_feedback_) {
            uint32_t c = k.type == Key::Char ? k.cp : 0;
            if (k.type == Key::Enter || c == '1' || c == 'y' || c == 'Y' || c == 0x434 || c == 0x414) answer_permission(PermissionAnswer::Yes);
            else if (c == '2' || c == 'a' || c == 'A' || c == 0x432 || c == 0x412) {
                if (!perm_req_.always_label.empty()) answer_permission(PermissionAnswer::Always);   // на необратимое «всегда» нет
            }
            else if (k.type == Key::Esc || k.type == Key::CtrlC || c == '3' || c == 'n' || c == 'N' || c == 0x43d || c == 0x41d)
                answer_permission(PermissionAnswer::No);
            else if (k.type == Key::Tab) {
                perm_feedback_ = true;
                saved_input_ = input_;
                input_.clear();
                cur_ = 0;
            }
            return;
        }
        switch (k.type) {
            case Key::Char: insert(std::u32string(1, static_cast<char32_t>(k.cp))); break;
            case Key::Paste: insert(from_utf8(k.text)); break;
            case Key::Newline: insert(U"\n"); break;
            case Key::Enter: {
                // Обратная черта в конце строки — продолжение на следующей.
                if (cur_ == input_.size() && !input_.empty() && input_.back() == U'\\') {
                    input_.back() = U'\n';
                    break;
                }
                std::string text = to_utf8(input_);
                if (perm_feedback_) {
                    input_ = saved_input_;
                    cur_ = input_.size();
                    answer_permission(PermissionAnswer::No, trim(text));
                    break;
                }
                if (trim(text).empty()) break;
                add_history(text);
                input_.clear();
                cur_ = 0;
                hist_pos_ = -1;
                submit(text);
                break;
            }
            case Key::Tab: complete(); break;
            case Key::Backspace:
                if (cur_ > 0) input_.erase(--cur_, 1);
                break;
            case Key::Delete:
                if (cur_ < input_.size()) input_.erase(cur_, 1);
                break;
            case Key::Left:
                if (cur_ > 0) --cur_;
                break;
            case Key::Right:
                if (cur_ < input_.size()) ++cur_;
                break;
            case Key::WordLeft:
                while (cur_ > 0 && input_[cur_ - 1] == U' ') --cur_;
                while (cur_ > 0 && input_[cur_ - 1] != U' ' && input_[cur_ - 1] != U'\n') --cur_;
                break;
            case Key::WordRight:
                while (cur_ < input_.size() && input_[cur_] == U' ') ++cur_;
                while (cur_ < input_.size() && input_[cur_] != U' ' && input_[cur_] != U'\n') ++cur_;
                break;
            case Key::Home:
            case Key::CtrlA: cur_ = line_start(cur_); break;
            case Key::End:
            case Key::CtrlE: cur_ = line_end(cur_); break;
            case Key::CtrlK: input_.erase(cur_, line_end(cur_) - cur_); break;
            case Key::CtrlU: {
                size_t s = line_start(cur_);
                input_.erase(s, cur_ - s);
                cur_ = s;
                break;
            }
            case Key::CtrlW: {
                size_t s = cur_;
                while (s > 0 && input_[s - 1] == U' ') --s;
                while (s > 0 && input_[s - 1] != U' ' && input_[s - 1] != U'\n') --s;
                input_.erase(s, cur_ - s);
                cur_ = s;
                break;
            }
            case Key::Up:
                if (line_start(cur_) > 0) move_vertical(-1);
                else history_step(-1);
                break;
            case Key::Down:
                if (line_end(cur_) < input_.size()) move_vertical(1);
                else history_step(1);
                break;
            case Key::Esc:
                if (perm_feedback_) {
                    perm_feedback_ = false;
                    input_ = saved_input_;
                    cur_ = input_.size();
                } else if (busy_) {
                    interrupt();
                } else if (!input_.empty()) {
                    input_.clear();
                    cur_ = 0;
                }
                break;
            case Key::CtrlC:
                if (busy_) {
                    interrupt();
                } else if (!input_.empty()) {
                    input_.clear();
                    cur_ = 0;
                } else if (now_ms() - ctrlc_at_ < 2000) {
                    quit_ = true;
                } else {
                    ctrlc_at_ = now_ms();
                    set_flash("Ctrl+C ещё раз — выход");
                }
                break;
            case Key::CtrlD:
                if (input_.empty() && !busy_) quit_ = true;
                break;
            case Key::CtrlO:
                show_thinking_ = !show_thinking_;
                set_flash(show_thinking_ ? "размышления показываются целиком" : "размышления свёрнуты");
                break;
            default: break;
        }
    }

    void insert(const std::u32string& s) {
        std::u32string clean;
        for (char32_t c : s) {
            if (c == U'\t') clean += U"    ";
            else if (c == U'\n' || c >= 0x20) clean.push_back(c);
        }
        input_.insert(cur_, clean);
        cur_ += clean.size();
        hist_pos_ = -1;
    }
    size_t line_start(size_t pos) const {
        while (pos > 0 && input_[pos - 1] != U'\n') --pos;
        return pos;
    }
    size_t line_end(size_t pos) const {
        while (pos < input_.size() && input_[pos] != U'\n') ++pos;
        return pos;
    }
    void move_vertical(int dir) {
        size_t ls = line_start(cur_);
        size_t col = cur_ - ls;
        if (dir < 0) {
            if (ls == 0) return;
            size_t prev_start = line_start(ls - 1);
            size_t prev_len = ls - 1 - prev_start;
            cur_ = prev_start + (col < prev_len ? col : prev_len);
        } else {
            size_t le = line_end(cur_);
            if (le >= input_.size()) return;
            size_t next_start = le + 1;
            size_t next_len = line_end(next_start) - next_start;
            cur_ = next_start + (col < next_len ? col : next_len);
        }
    }
    void history_step(int dir) {
        if (hist_.empty()) return;
        if (hist_pos_ < 0) {
            if (dir > 0) return;
            hist_draft_ = input_;
            hist_pos_ = static_cast<int>(hist_.size()) - 1;
        } else {
            hist_pos_ += dir;
            if (hist_pos_ >= static_cast<int>(hist_.size())) {
                hist_pos_ = -1;
                input_ = hist_draft_;
                cur_ = input_.size();
                return;
            }
            if (hist_pos_ < 0) hist_pos_ = 0;
        }
        input_ = from_utf8(hist_[static_cast<size_t>(hist_pos_)]);
        cur_ = input_.size();
    }
    std::vector<const Command*> matching_commands() const {
        std::vector<const Command*> out;
        if (input_.empty() || input_[0] != U'/' || perm_feedback_) return out;
        std::string text = to_utf8(input_);
        if (text.find(' ') != std::string::npos || text.find('\n') != std::string::npos) return out;
        for (auto& c : kCommands)
            if (starts_with(c.name, text)) out.push_back(&c);
        return out;
    }
    void complete() {
        auto m = matching_commands();
        if (m.empty()) return;
        input_ = from_utf8(std::string(m[0]->name) + (m[0]->args[0] ? " " : ""));
        cur_ = input_.size();
    }

    // ---------- история ввода ----------

    fs::path history_file() const { return state_dir() / "history.jsonl"; }
    void load_history() {
        std::string text;
        if (!read_file(history_file(), text)) return;
        for (auto& l : split_lines(text)) {
            Json j;
            if (Json::try_parse(l, j) && j.is_str() && !j.as_str().empty()) hist_.push_back(j.as_str());
        }
        if (hist_.size() > 500) hist_.erase(hist_.begin(), hist_.end() - 500);
    }
    void add_history(const std::string& text) {
        if (!hist_.empty() && hist_.back() == text) return;
        hist_.push_back(text);
        std::string all;
        size_t from = hist_.size() > 500 ? hist_.size() - 500 : 0;
        for (size_t i = from; i < hist_.size(); ++i) all += Json(hist_[i]).dump() + "\n";
        write_file(history_file(), all);
    }

    // ---------- живая область ----------

    void build_live(std::vector<std::string>& live, int& crow, int& ccol, bool& show_cursor) {
        const int width = cols_ - 1;
        // Хвост ответа, который ещё пишется.
        if (!stream_buf_.empty()) {
            MarkdownRenderer peek = md_;
            std::vector<std::string> rows = peek.line(stream_buf_, width);
            for (size_t i = stream_rows_done_; i < rows.size(); ++i) live.push_back(rows[i]);
        }
        if (thinking_ && !think_buf_.empty()) {
            std::vector<std::string> rows;
            std::vector<std::string> lines = split_lines(think_buf_);
            size_t from = lines.size() > 3 ? lines.size() - 3 : 0;
            for (size_t i = from; i < lines.size(); ++i)
                for (auto& r : wrap_styled(th_.faint() + th_.italic() + clean_line(lines[i]), width, "    ", "    ")) rows.push_back(r);
            size_t rfrom = rows.size() > 3 ? rows.size() - 3 : 0;
            for (size_t i = rfrom; i < rows.size(); ++i) live.push_back(rows[i]);
        }
        live.push_back(std::string());
        if (busy_ && !perm_active_) {
            size_t tick = static_cast<size_t>((now_ms() - turn_started_) / 80);
            std::string s = "  " + th_.accent() + th_.spinner(tick) + th_.reset() + " " + th_.text() + phase_ + th_.reset();
            if (!detail_.empty()) s += "  " + th_.dim() + truncate_to(clean_line(detail_), width - 50 > 12 ? width - 50 : 12) + th_.reset();
            s += th_.dim() + " · " + human_ms(now_ms() - turn_started_) + " · Esc — прервать" + th_.reset();
            live.push_back(truncate_to(s, width));
        }
        if (perm_active_) build_permission(live, width);
        for (size_t i = 0; i < queue_.size() && i < 3; ++i)
            live.push_back("  " + th_.dim() + "в очереди: " + truncate_to(clean_line(first_line(queue_[i])), width - 16) + th_.reset());
        if (queue_.size() > 3) live.push_back("  " + th_.dim() + "… и ещё " + std::to_string(queue_.size() - 3) + th_.reset());

        // Поле ввода.
        const int inner = width - 6;  // «│ ❯ » слева и « │» справа
        struct Row { std::u32string text; };
        std::vector<Row> rows(1);
        int cr = 0, cc = 0, col = 0;
        for (size_t i = 0; i <= input_.size(); ++i) {
            if (i == cur_) { cr = static_cast<int>(rows.size()) - 1; cc = col; }
            if (i == input_.size()) break;
            char32_t c = input_[i];
            if (c == U'\n') { rows.emplace_back(); col = 0; continue; }
            int w = cp_width(static_cast<uint32_t>(c));
            if (col + w > inner) {
                rows.emplace_back();
                col = 0;
                if (i == cur_) { cr = static_cast<int>(rows.size()) - 1; cc = 0; }
            }
            rows.back().text.push_back(c);
            col += w;
        }
        if (cc >= inner) { cc = inner - 1; }
        const int max_rows = 8;
        int first = 0;
        if (static_cast<int>(rows.size()) > max_rows) {
            first = cr - max_rows + 1;
            if (first < 0) first = 0;
            if (first + max_rows > static_cast<int>(rows.size())) first = static_cast<int>(rows.size()) - max_rows;
        }
        int last = std::min(static_cast<int>(rows.size()), first + max_rows);
        const std::string frame = perm_feedback_ ? th_.accent2() : busy_ ? th_.faint() : th_.accent();
        live.push_back(frame + th_.g_tl() + repeat_str(th_.g_h(), width - 2) + th_.g_tr() + th_.reset());
        int box_top = static_cast<int>(live.size());
        for (int r = first; r < last; ++r) {
            std::string text = to_utf8(rows[static_cast<size_t>(r)].text);
            std::string lead = r == 0 ? th_.accent() + th_.g_prompt() + th_.reset() + " " : "  ";
            std::string body;
            if (input_.empty()) {
                const char* hint = perm_feedback_ ? "что сказать модели вместо этого вызова — Enter отправит, Esc вернёт"
                                   : busy_ ? "следующий запрос уйдёт в очередь"
                                   : "задача, вопрос или / для команд";
                body = th_.faint() + truncate_to(hint, inner) + th_.reset();
            } else {
                body = text;
            }
            int pad = inner - display_width(body);
            live.push_back(frame + th_.g_bar() + th_.reset() + " " + lead + body + std::string(static_cast<size_t>(pad > 0 ? pad : 0), ' ') + " " +
                           frame + th_.g_bar() + th_.reset());
        }
        live.push_back(frame + th_.g_bl() + repeat_str(th_.g_h(), width - 2) + th_.g_br() + th_.reset());
        crow = box_top + (cr - first);
        ccol = 4 + cc;
        show_cursor = !(perm_active_ && !perm_feedback_);

        // Подсказки команд.
        auto cmds = matching_commands();
        for (size_t i = 0; i < cmds.size() && i < 6; ++i) {
            std::string left = std::string(cmds[i]->name) + (cmds[i]->args[0] ? std::string(" ") + cmds[i]->args : std::string());
            live.push_back(truncate_to("  " + (i == 0 ? th_.accent() : th_.text()) + left + th_.reset() +
                                           std::string(static_cast<size_t>(std::max(1, 34 - display_width(left))), ' ') + th_.dim() + cmds[i]->help +
                                           (i == 0 ? "  (Tab)" : "") + th_.reset(),
                                       width));
        }
        // Нижняя строка.
        if (cmds.empty()) {
            std::string mode_color = mode_ == "auto-edit" ? th_.green() : mode_ == "plan" ? th_.blue() : mode_ == "yolo" ? th_.red() : th_.dim();
            std::string f;
            if (!flash_.empty()) {
                f = "  " + th_.accent2() + clean_line(flash_) + th_.reset();
            } else {
                f = "  " + th_.dim() + agent_model_ + th_.reset() + th_.faint() + " · " + th_.reset() + mode_color + mode_ + th_.reset();
                int window = context_window_;
                if (ctx_tokens_ > 0 && window > 0) {
                    long long pct = ctx_tokens_ * 100 / window;
                    f += th_.faint() + " · " + th_.reset() + (pct >= 80 ? th_.accent2() : th_.dim()) + "контекст " + (pct < 1 ? std::string("<1") : std::to_string(pct)) + "%" + th_.reset();
                }
                f += th_.faint() + " · " + shorten_path(root_shown_, 40) + th_.reset();
            }
            live.push_back(truncate_to(f, width));
        }
    }

    void build_permission(std::vector<std::string>& live, int width) {
        const std::string c = th_.accent2();
        const std::string bar = "  " + c + th_.g_bar() + th_.reset() + " ";
        const char* q = perm_req_.kind == ToolKind::Exec ? "Выполнить команду?" : perm_req_.kind == ToolKind::Write ? "Изменить файл?" : "Прочитать вне проекта?";
        live.push_back("  " + c + th_.g_tl() + th_.g_h() + " " + th_.bold() + q + th_.reset() + c + " " +
                       repeat_str(th_.g_h(), std::max(0, std::min(width - 8 - display_width(q), 40))) + th_.reset());
        if (!perm_req_.reason.empty())
            for (auto& r : wrap_styled(th_.red() + "Необратимо: " + clean_line(perm_req_.reason) + ". Вопрос задаётся в любом режиме.",
                                       width, bar, bar))
                live.push_back(r);
        if (perm_req_.kind == ToolKind::Exec) {
            std::vector<std::string> lines = split_lines(perm_req_.subject);
            for (size_t i = 0; i < lines.size() && i < 8; ++i)
                for (auto& r : wrap_styled(th_.text() + clean_line(lines[i]), width, bar, bar)) live.push_back(r);
            if (lines.size() > 8) live.push_back(bar + th_.dim() + "… ещё " + std::to_string(lines.size() - 8) + " строк" + th_.reset());
        } else {
            live.push_back(bar + th_.bold() + perm_req_.tool + th_.reset() + "  " + truncate_to(clean_line(perm_req_.subject), width - 20) + th_.reset());
            if (perm_req_.has_preview) {
                int room = rows_ - 16;
                if (room < 4) room = 4;
                if (room > 30) room = 30;
                for (auto& l : render_diff(perm_req_.preview, th_, width - 2, room)) live.push_back("  " + c + th_.g_bar() + th_.reset() + l.substr(2));
            }
        }
        std::string always = truncate_to(clean_line(perm_req_.always_label), 36);
        if (perm_req_.always_label.empty())
            live.push_back(truncate_to(bar + th_.accent() + "1" + th_.reset() + " да, один раз   " + th_.accent() + "3" + th_.reset() +
                                           " нет   " + th_.dim() + "Tab — нет и объяснить" + th_.reset(),
                                       width));
        else
        live.push_back(truncate_to(bar + th_.accent() + "1" + th_.reset() + " да   " + th_.accent() + "2" + th_.reset() + " всегда: " + th_.dim() +
                                       always + th_.reset() + "   " + th_.accent() + "3" + th_.reset() + " нет   " + th_.dim() +
                                       "Tab — нет и объяснить" + th_.reset(),
                                   width));
        live.push_back("  " + c + th_.g_bl() + repeat_str(th_.g_h(), std::max(0, std::min(width - 6, 44))) + th_.reset());
    }

    void draw() {
        // Эти значения агент меняет только между ходами; читаем их здесь, когда он не занят.
        if (!busy_) {
            agent_model_ = agent_.model_spec();
            context_window_ = agent_.context_window();
            root_shown_ = path_str(agent_.root());
        }
        std::vector<std::string> live;
        int crow = 0, ccol = 0;
        bool show_cursor = true;
        build_live(live, crow, ccol, show_cursor);
        int max_live = rows_ - 1;
        if (max_live < 4) max_live = 4;
        if (static_cast<int>(live.size()) > max_live) {
            int drop = static_cast<int>(live.size()) - max_live;
            live.erase(live.begin(), live.begin() + drop);
            crow -= drop;
            if (crow < 0) crow = 0;
        }
        std::string out = "\x1b[?2026h\x1b[?25l\r";
        if (live_rows_ > 0 && caret_row_ > 0) out += "\x1b[" + std::to_string(caret_row_) + "A";
        out += "\x1b[J";
        for (auto& l : commit_) out += l + "\x1b[0m\r\n";
        commit_.clear();
        for (size_t i = 0; i < live.size(); ++i) {
            out += live[i];
            if (i + 1 < live.size()) out += "\r\n";
        }
        int up = static_cast<int>(live.size()) - 1 - crow;
        out += "\r";
        if (up > 0) out += "\x1b[" + std::to_string(up) + "A";
        if (ccol > 0) out += "\x1b[" + std::to_string(ccol) + "C";
        if (show_cursor) out += "\x1b[?25h";
        out += "\x1b[?2026l";
        term_.write(out);
        live_rows_ = static_cast<int>(live.size());
        caret_row_ = crow;
        dirty_ = false;
    }

    // ---------- состояние ----------

    Agent& agent_;
    Terminal term_;
    Theme th_;
    int cols_ = 80, rows_ = 24;

    std::vector<std::string> commit_;
    bool last_blank_ = false;
    Block last_block_ = BNone;
    int live_rows_ = 0, caret_row_ = 0;
    bool dirty_ = true;

    std::u32string input_, saved_input_;
    size_t cur_ = 0;
    std::vector<std::string> hist_;
    int hist_pos_ = -1;
    std::u32string hist_draft_;

    bool busy_ = false;
    std::thread worker_;
    std::mutex mu_;
    std::deque<UiEvent> events_;
    std::condition_variable perm_cv_;
    bool perm_answered_ = false;
    bool shutting_down_ = false;  // под mu_
    PermissionAnswer perm_answer_;
    std::atomic<bool> job_cancel_{false};
    std::deque<std::string> queue_;
    std::string pending_context_;

    MarkdownRenderer md_;
    std::string stream_buf_;
    size_t stream_rows_done_ = 0;
    bool stream_open_ = false;
    bool stream_blank_run_ = true;
    bool thinking_ = false;
    std::string think_buf_;
    double think_started_ = 0;
    bool show_thinking_ = false;

    std::string phase_, detail_;
    double turn_started_ = 0;
    int turn_steps_ = 0;
    long long turn_prompt_ = 0, turn_completion_ = 0, turn_cached_ = 0;
    double turn_gen_ms_ = 0;
    long long ctx_tokens_ = 0;
    std::string mode_, agent_model_, root_shown_;
    int context_window_ = 0;

    bool perm_active_ = false, perm_feedback_ = false;
    PermissionRequest perm_req_;
    FileDiff last_diff_;
    bool have_diff_ = false;

    std::string flash_;
    double flash_until_ = 0;
    double ctrlc_at_ = 0;
    bool quit_ = false;
};

}  // namespace

int run_tui(Agent& agent, const std::string& initial_prompt) {
    Tui tui(agent);
    return tui.run(initial_prompt);
}

}  // namespace pa
