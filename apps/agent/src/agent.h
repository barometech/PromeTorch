#pragma once
// Ядро агента: сессия, ход (цикл «модель → инструменты → модель»), права, откат, сжатие.
// Интерфейсы (терминал, поток JSON) подписываются на события и ничего не знают о модели.

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "config.h"
#include "permissions.h"
#include "snapshot.h"
#include "tools.h"
#include "types.h"

namespace pa {

struct AgentEvent {
    enum Type {
        TurnStart,
        StepStart,      // запрос к модели ушёл
        TextDelta,
        ThinkingDelta,
        ToolPending,    // модель начала писать вызов (имя может быть пустым)
        AssistantDone,  // ответ модели за шаг получен целиком
        ToolStart,
        ToolEnd,
        UsageUpdate,
        Notice,         // служебное сообщение: сжатие, повтор и т. п.
        Error,
        TurnEnd,
        PlanUpdate,     // список задач изменён; args — массив пунктов {text, status}
    };
    Type type = Notice;
    std::string text;       // дельта, сообщение, причина завершения
    std::string tool;       // имя инструмента
    std::string call_id;
    std::string subject;    // путь или команда
    Json args;
    const ToolResult* result = nullptr;  // для ToolEnd; живёт только на время вызова
    Usage usage;            // для UsageUpdate — за последний запрос
    int step = 0;
    std::string agent;      // не пусто — событие пришло от субагента (идентификатор вызова task)
};

struct PlanItem {
    std::string text;
    std::string status;  // pending | in_progress | completed | cancelled
    bool open() const { return status != "completed" && status != "cancelled"; }
};

struct PermissionRequest {
    std::string tool;
    ToolKind kind = ToolKind::Read;
    std::string subject;
    Json args;
    std::string always_label;   // что будет разрешено по ответу «всегда»; пусто — «всегда» не предлагается
    std::string reason;         // не пусто — почему вопрос задан даже в режиме без вопросов
    bool has_preview = false;   // для правок — как изменится файл
    FileDiff preview;
};

struct PermissionAnswer {
    enum Kind { Yes, Always, No } kind = No;
    std::string feedback;  // при отказе: что сказать модели; пусто — ход останавливается
};

struct SessionStats {
    long long prompt_tokens = 0;      // суммарно за сессию
    long long completion_tokens = 0;
    long long cached_tokens = 0;
    long long last_prompt_tokens = 0; // размер контекста в последнем запросе
    double model_ms = 0;
    double tool_ms = 0;
    int requests = 0;
    int tool_calls = 0;
    int turns = 0;
};

struct SessionInfo {
    std::string id;       // он же время создания: ГГГГММДД-ЧЧММСС-xxxx
    std::string title;    // начало первого запроса пользователя
    int messages = 0;
    bool current = false;
};

class Agent {
public:
    using EventFn = std::function<void(const AgentEvent&)>;
    using PermissionFn = std::function<PermissionAnswer(const PermissionRequest&)>;

    Agent(Config cfg, fs::path root);

    EventFn on_event;
    PermissionFn on_permission;  // не задан — всё, что требует вопроса, отклоняется

    // Выполняет ход. Возвращает причину завершения: "done", "cancelled", "error", "max_steps", "denied".
    std::string run_turn(const std::string& user_text);
    void cancel() { cancel_.store(true); }

    // Откат последнего хода с правками: файлы возвращаются, история обрезается.
    bool undo(std::string& report);
    // Сжатие истории в сводку. force — даже если контекст не заполнен.
    bool compact(bool force, std::string& report);
    // Крупная очистка старых результатов инструментов; true — что-то очищено.
    bool prune_results(std::string& report);
    void clear();

    bool set_model(const std::string& spec, std::string& err);
    // Режим можно менять из другого потока прямо во время хода.
    void set_mode(const std::string& mode) {
        std::lock_guard<std::mutex> lk(policy_mu_);
        policy_.mode = mode;
    }
    std::string mode() const {
        std::lock_guard<std::mutex> lk(policy_mu_);
        return policy_.mode;
    }
    const std::string& model_spec() const { return model_spec_; }
    const Config& config() const { return cfg_; }
    const fs::path& root() const { return root_; }
    const SessionStats& stats() const { return stats_; }
    int context_window() const { return cfg_.window_for(provider_cfg_); }
    const std::vector<Message>& messages() const { return messages_; }
    // Номер хода каждого сообщения (параллельно messages()) и номер последнего хода.
    const std::vector<int>& message_turns() const { return msg_turn_; }
    int turn_no() const { return turn_no_; }
    // Номер последнего хода с правками файлов; -1 — правок не было.
    int last_turn_with_changes() const { return snapshots_ ? snapshots_->last_turn_with_changes() : -1; }
    PermissionPolicy policy() const {
        std::lock_guard<std::mutex> lk(policy_mu_);
        return policy_;
    }
    std::vector<std::string> list_models(std::string& err) const;
    std::string system_prompt() const;
    const std::string& session_id() const { return session_id_; }
    fs::path session_file() const;
    // Продолжить последнюю сохранённую сессию этого проекта. false — сохранённых нет.
    bool resume_last(std::string& report);
    // Открыть сохранённую сессию этого проекта по идентификатору.
    bool resume_session(const std::string& id, std::string& report);
    // Сохранённые сессии проекта, новые первыми.
    std::vector<SessionInfo> list_sessions() const;
    // Что изменилось в файлах за сессию: исходное состояние против текущего, по одному диффу на файл.
    // Правки, сделанные командами оболочки, сюда не попадают — снимки снимаются только инструментами правки.
    std::vector<FileDiff> session_changes() const;
    std::string instructions_source() const { return instructions_source_; }
    const std::vector<PlanItem>& plan() const { return plan_; }

private:
    enum class ToolFilter { All, ReadOnly, ReadExec };
    // Состояние одного хода, которым пользуется контроль.
    struct TurnState {
        int length_retries = 0;
        int bounces = 0;
        bool plan_asked = false, verify_asked = false;
        int verifier_rounds = 0;
        bool edited = false;          // в этом ходе были правки файлов
        bool ran_after_edit = true;   // после последней правки что-то запускалось
        int steps_since_plan = 0;
        std::string last_sig;         // подпись последнего вызова и его результата
        int same_calls = 0;
        int idle_steps = 0;           // шагов подряд без правок проекта (после первой правки)
        bool wrapup_asked = false, project_edit = false;
        int compact_fails = 0;        // неудачных сжатий подряд в этом ходе
        bool emergency_done = false;  // аварийное сжатие после отказа «слишком длинно» уже было
        int link_retries = 0;         // повторов подряд после обрыва связи посреди ответа
        int think_stops = 0;          // сколько раз за ход прервано затянувшееся размышление
        bool budget_over = false;     // субагент исчерпал время: следующий ответ — отчёт без инструментов
        std::string gate_why;         // причина последнего возврата приёмки — для человека
    };
    // Субагент: свой контекст и свой набор инструментов; сессию на диск не пишет.
    Agent(const Agent& parent, ToolFilter filter, const std::string& label);

    void emit(AgentEvent e) {
        std::lock_guard<std::mutex> lk(emit_mu_);
        if (on_event) on_event(e);
    }
    void notice(const std::string& s);
    ToolResult execute_call(const ToolCall& call, int step, bool& denied_stop);
    const std::atomic<bool>* cancel_ptr() const { return parent_cancel_ ? parent_cancel_ : &cancel_; }
    bool cancelled() const { return cancel_ptr()->load(); }
    std::vector<ToolSpec> request_tools() const;
    ToolResult tool_update_plan(const Json& args);
    ToolResult run_subagent(ToolFilter filter, const std::string& prompt, const std::string& label);
    void inject(const std::string& text);
    std::string finish_gate(TurnState& ts);
    std::string static_checks(const std::vector<std::string>& files);
    std::string plan_text() const;
    std::string task_text() const;
    void save_plan();
    void push_message(const Message& m);
    void open_session(const std::string& id);
    void rewrite_session();
    void load_instructions();
    long long estimate_tokens() const;

    Config cfg_;
    fs::path root_;
    ProviderConfig provider_cfg_;
    std::string model_id_, model_spec_;
    std::unique_ptr<Provider> provider_;
    ToolRegistry tools_;
    PermissionPolicy policy_;
    mutable std::mutex policy_mu_;
    std::unique_ptr<SnapshotStore> snapshots_;
    std::vector<Message> messages_;
    std::vector<int> msg_turn_;        // номер хода каждого сообщения (параллельно messages_)
    int turn_no_ = 0;
    std::string instructions_, instructions_source_;
    std::string root_listing_;
    std::string session_id_;
    fs::path project_dir_;
    SessionStats stats_;
    std::atomic<bool> cancel_{false};
    const std::atomic<bool>* parent_cancel_ = nullptr;
    bool sub_ = false;
    ToolFilter filter_ = ToolFilter::All;
    std::string label_;
    std::vector<PlanItem> plan_;
    BackgroundSet background_;
    std::mutex emit_mu_, perm_mu_, sub_mu_;
};

}  // namespace pa
