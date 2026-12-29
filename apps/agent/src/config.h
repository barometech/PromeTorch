#pragma once
// Настройки: встроенные значения ← ~/.promecode/config.json ← <проект>/.promecode/config.json.
//
// Из файла проекта берутся только безопасные поля (модель, режим кроме yolo, правила ask и deny,
// лимиты). Провайдеров и правила allow задаёт только файл пользователя: чужой репозиторий
// не должен уметь перенаправить ключ на свой сервер или разрешить себе команды.

#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "json.h"
#include "permissions.h"
#include "types.h"
#include "util.h"

namespace pa {

// Контроль хода: что обвязка делает сама, не полагаясь на модель. Каждый механизм выключается
// отдельно — так меряется его вклад.
struct Control {
    bool length_recovery = true;   // ответ оборван по длине или пуст — продолжить с подсказкой
    int length_retries = 2;
    bool plan_tool = true;         // инструмент update_plan: список задач хода
    int plan_reminder_steps = 8;   // напомнить о списке после стольких шагов без обновления; 0 — не напоминать
    bool gate_plan = true;         // «готово» не принимается, пока в списке есть открытые пункты
    bool gate_checks = true;       // «готово» не принимается, пока изменённые файлы не проходят проверки
    bool gate_verify = true;       // после правок нужна хотя бы одна проверка запуском
    bool verifier = false;         // независимая проверка результата субагентом перед «готово»
    int max_bounces = 3;           // сколько раз за ход приёмка может вернуть работу
    bool subagents = true;         // инструмент task
    bool loop_guard = true;        // одинаковые вызовы подряд
    int think_limit = 32000;       // символов размышления в одном ответе без действия: дальше запрос прерывается; 0 — без предела
    int wrapup_steps = 10;         // столько шагов подряд без правок проекта после правок — напомнить, что пора заканчивать; 0 — нет
    bool server_guard = true;      // сервер, запущенный обычной командой, уходит в фон, а не вешает ход
    bool install_guard = true;     // напоминание, когда модель ставит в систему инструменты ради проверки
    int subagent_steps = 16;       // предел шагов субагента
    int subagent_budget_s = 240;   // предел времени субагента: после него он обязан сразу сдать отчёт; 0 — без предела
    // Сокращение контекста
    int compact_at = 85;                 // % окна, с которого история сжимается в сводку
    bool compact_shared_prefix = true;   // сводку пишет запрос с тем же началом (промпт, инструменты, история): он читает кэш
    int compact_tail_tokens = 6000;      // столько последних токенов истории остаётся дословно после сжатия; 0 — ничего
    int compact_user_tokens = 3000;      // столько токенов сообщений пользователя переносится дословно; 0 — только последнее
    int prune_at = 70;                   // % окна, с которого старые результаты инструментов очищаются; 0 — не очищать
    int prune_keep = 8;                  // столько последних результатов очистка не трогает
    int compact_fuse = 3;                // после стольких неудачных сжатий подряд обвязка перестаёт пытаться
    std::vector<std::string> checks;  // команды проверки проекта (только из доверенного конфига)

    void apply(const Json& j, bool trusted) {
        auto b = [&](const char* k, bool& v) { if (j[k].is_bool()) v = j[k].as_bool(); };
        auto n = [&](const char* k, int& v) { if (j[k].is_num()) v = static_cast<int>(j[k].as_int()); };
        b("length_recovery", length_recovery);
        n("length_retries", length_retries);
        b("plan_tool", plan_tool);
        n("plan_reminder_steps", plan_reminder_steps);
        b("gate_plan", gate_plan);
        b("gate_checks", gate_checks);
        b("gate_verify", gate_verify);
        b("verifier", verifier);
        n("max_bounces", max_bounces);
        b("subagents", subagents);
        b("loop_guard", loop_guard);
        n("think_limit", think_limit);
        n("compact_at", compact_at);
        b("compact_shared_prefix", compact_shared_prefix);
        n("compact_tail_tokens", compact_tail_tokens);
        n("compact_user_tokens", compact_user_tokens);
        n("prune_at", prune_at);
        n("prune_keep", prune_keep);
        n("compact_fuse", compact_fuse);
        n("wrapup_steps", wrapup_steps);
        b("server_guard", server_guard);
        b("install_guard", install_guard);
        n("subagent_steps", subagent_steps);
        n("subagent_budget_s", subagent_budget_s);
        if (trusted && j["checks"].is_arr()) {
            checks.clear();
            for (auto& v : j["checks"].items())
                if (v.is_str()) checks.push_back(v.as_str());
        }
    }
};

struct Config {
    std::string model = "local/qwen3:4b";  // «провайдер/модель»
    std::string mode = "ask";
    std::map<std::string, ProviderConfig> providers;
    std::vector<std::string> allow, ask, deny;
    int max_steps = 60;
    int context_window = 32768;
    int command_timeout_s = 120;
    int command_max_s = 600;       // потолок предела времени, который модель может запросить для команды
    std::string shell;
    bool show_thinking = false;
    Control control;
    std::vector<std::string> warnings;

    PermissionPolicy policy() const {
        PermissionPolicy p;
        p.mode = mode;
        for (auto& s : allow) p.allow.push_back(Rule::parse(s));
        for (auto& s : ask) p.ask.push_back(Rule::parse(s));
        for (auto& s : deny) p.deny.push_back(Rule::parse(s));
        return p;
    }
    // «local/qwen3:4b» → провайдер local, модель qwen3:4b. false — провайдер не найден.
    bool resolve_model(const std::string& spec, ProviderConfig& pc, std::string& model_id) const {
        size_t slash = spec.find('/');
        if (slash == std::string::npos) return false;
        auto it = providers.find(spec.substr(0, slash));
        if (it == providers.end()) return false;
        pc = it->second;
        model_id = spec.substr(slash + 1);
        return !model_id.empty();
    }
    int window_for(const ProviderConfig& pc) const { return pc.context_window > 0 ? pc.context_window : context_window; }
};

inline fs::path home_dir() {
#ifdef _WIN32
    const char* h = std::getenv("USERPROFILE");
#else
    const char* h = std::getenv("HOME");
#endif
    return h ? u8path(h) : fs::current_path();
}

inline fs::path state_dir() {
    const char* over = std::getenv("PROMECODE_HOME");
    if (over && *over) return u8path(over);
    return home_dir() / ".promecode";
}

inline ProviderConfig provider_from_json(const std::string& name, const Json& j, ProviderConfig base = ProviderConfig()) {
    ProviderConfig p = base;
    p.name = name;
    if (j["type"].is_str()) p.type = j["type"].as_str();
    if (j["base_url"].is_str()) p.base_url = j["base_url"].as_str();
    if (j["api_key_env"].is_str()) p.api_key_env = j["api_key_env"].as_str();
    if (j["tool_mode"].is_str()) p.tool_mode = j["tool_mode"].as_str();
    if (j["tool_result_role"].is_str()) p.tool_result_role = j["tool_result_role"].as_str();
    if (j["api_version"].is_str()) p.api_version = j["api_version"].as_str();
    if (j["prompt_cache"].is_bool()) p.prompt_cache = j["prompt_cache"].as_bool();
    if (j["max_tokens"].is_num()) p.max_tokens = static_cast<int>(j["max_tokens"].as_int());
    if (j["temperature"].is_num()) p.temperature = j["temperature"].as_num();
    if (j["context_window"].is_num()) p.context_window = static_cast<int>(j["context_window"].as_int());
    if (j["first_byte_timeout_s"].is_num()) p.first_byte_timeout_s = static_cast<int>(j["first_byte_timeout_s"].as_int());
    if (j["idle_timeout_s"].is_num()) p.idle_timeout_s = static_cast<int>(j["idle_timeout_s"].as_int());
    if (j["extra_body"].is_obj()) p.extra_body = j["extra_body"];
    if (j["headers"].is_obj()) p.headers = j["headers"];
    return p;
}

inline void default_providers(Config& c) {
    ProviderConfig local;
    local.name = "local";
    local.type = "openai";
    local.base_url = "http://127.0.0.1:11434/v1";  // PromeServe
    local.tool_mode = "text";                      // /v1 PromeServe поле tools не принимает
    c.providers["local"] = local;

    ProviderConfig openai;
    openai.name = "openai";
    openai.type = "openai";
    openai.base_url = "https://api.openai.com/v1";
    openai.api_key_env = "OPENAI_API_KEY";
    openai.context_window = 128000;
    c.providers["openai"] = openai;

    ProviderConfig anthropic;
    anthropic.name = "anthropic";
    anthropic.type = "anthropic";
    anthropic.base_url = "https://api.anthropic.com";
    anthropic.api_key_env = "ANTHROPIC_API_KEY";
    anthropic.context_window = 200000;
    c.providers["anthropic"] = anthropic;
}

inline void apply_config_json(Config& c, const Json& j, bool trusted, const std::string& origin) {
    auto strings = [](const Json& arr, std::vector<std::string>& out) {
        for (auto& v : arr.items())
            if (v.is_str()) out.push_back(v.as_str());
    };
    if (j["model"].is_str()) c.model = j["model"].as_str();
    if (j["mode"].is_str()) {
        const std::string& m = j["mode"].as_str();
        if (!valid_mode(m)) c.warnings.push_back(origin + ": неизвестный режим \"" + m + "\"");
        else if (m == "yolo" && !trusted) c.warnings.push_back(origin + ": режим yolo из файла проекта не принимается");
        else c.mode = m;
    }
    if (j["max_steps"].is_num()) c.max_steps = static_cast<int>(j["max_steps"].as_int());
    if (j["context_window"].is_num()) c.context_window = static_cast<int>(j["context_window"].as_int());
    if (j["command_timeout_s"].is_num()) c.command_timeout_s = static_cast<int>(j["command_timeout_s"].as_int());
    if (j["command_max_s"].is_num()) c.command_max_s = static_cast<int>(j["command_max_s"].as_int());
    if (j["show_thinking"].is_bool()) c.show_thinking = j["show_thinking"].as_bool();
    if (j["control"].is_obj()) {
        c.control.apply(j["control"], trusted);
        if (!trusted && j["control"]["checks"].size() > 0)
            c.warnings.push_back(origin + ": команды проверки (control.checks) из файла проекта не принимаются");
    }
    const Json& perms = j["permissions"];
    strings(perms["ask"], c.ask);
    strings(perms["deny"], c.deny);
    if (trusted) {
        if (j["shell"].is_str()) c.shell = j["shell"].as_str();
        strings(perms["allow"], c.allow);
        for (auto& m : j["providers"].members()) {
            auto it = c.providers.find(m.first);
            c.providers[m.first] = provider_from_json(m.first, m.second, it == c.providers.end() ? ProviderConfig() : it->second);
        }
    } else {
        if (perms["allow"].size() > 0) c.warnings.push_back(origin + ": правила allow из файла проекта не принимаются");
        if (j["providers"].size() > 0) c.warnings.push_back(origin + ": провайдеры из файла проекта не принимаются");
    }
}

inline Config load_config(const fs::path& root) {
    Config c;
    default_providers(c);
    struct Src { fs::path path; bool trusted; };
    Src srcs[] = {{state_dir() / "config.json", true}, {root / ".promecode" / "config.json", false}};
    for (auto& s : srcs) {
        std::string text;
        if (!read_file(s.path, text)) continue;
        Json j;
        std::string err;
        if (!Json::try_parse(text, j, &err) || !j.is_obj()) {
            c.warnings.push_back(path_str(s.path) + ": не разобран (" + err + ")");
            continue;
        }
        apply_config_json(c, j, s.trusted, path_str(s.path));
    }
    if (c.max_steps < 1) c.max_steps = 1;
    return c;
}

}  // namespace pa
