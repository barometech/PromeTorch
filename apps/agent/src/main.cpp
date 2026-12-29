// promecode — точка входа. Без аргументов открывает терминальный интерфейс;
// с -p выполняет один запрос без диалога (текст или поток событий JSON).

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "agent.h"
#include "server.h"
#include "tui.h"
#include "version.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

pa::Agent* g_agent = nullptr;

void on_sigint(int) {
    if (g_agent) g_agent->cancel();
}

const char* kVersion = PA_VERSION;

void print_help() {
    std::puts(
        "promecode — локальный агент для работы с кодом\n"
        "\n"
        "  promecode [опции]                  диалог в терминале\n"
        "  promecode [опции] -p \"запрос\"      один запрос без диалога\n"
        "  promecode [опции] --window         окно приложения\n"
        "  promecode [опции] --serve          тот же интерфейс по ссылке для браузера\n"
        "\n"
        "Опции:\n"
        "  -p, --print ТЕКСТ     выполнить запрос и выйти; ответ — в стандартный вывод\n"
        "      --json            вместе с -p: события хода по одному JSON-объекту в строке\n"
        "  -m, --model П/М       модель как «провайдер/модель», например local/qwen3:4b\n"
        "      --mode РЕЖИМ      ask | auto-edit | plan | yolo\n"
        "  -C, --cwd ПУТЬ        папка проекта (по умолчанию текущая)\n"
        "      --resume          продолжить последнюю сессию этого проекта\n"
        "      --undo            вместе с --resume: откатить последний ход с правками и выйти\n"
        "      --max-steps N     предел шагов модели за ход\n"
        "  -w, --window          открыть окно; программа выходит, когда окно закрыто\n"
        "      --serve           поднять интерфейс и напечатать ссылку с ключом доступа\n"
        "      --port N          порт для --window и --serve (по умолчанию первый свободный с 8722)\n"
        "      --host АДРЕС      адрес для --serve (по умолчанию 127.0.0.1 — только этот компьютер)\n"
        "      --version         версия\n"
        "  -h, --help            эта справка\n"
        "\n"
        "Настройки: ~/.promecode/config.json и <проект>/.promecode/config.json.\n"
        "Ключи API берутся из переменных окружения, названных в поле api_key_env провайдера.");
}

int run_print(pa::Agent& agent, const std::string& prompt, bool json) {
    bool text_open = false;
    agent.on_event = [&](const pa::AgentEvent& e) {
        using E = pa::AgentEvent;
        if (json) {
            pa::Json j = pa::Json::object();
            switch (e.type) {
                case E::TurnStart: j.set("type", "turn_start"); break;
                case E::StepStart: j.set("type", "step_start"); j.set("step", e.step); break;
                case E::TextDelta: j.set("type", "text_delta"); j.set("text", e.text); break;
                case E::ThinkingDelta: j.set("type", "thinking_delta"); j.set("text", e.text); break;
                case E::ToolPending: j.set("type", "tool_pending"); j.set("tool", e.tool); break;
                case E::AssistantDone: j.set("type", "assistant_done"); j.set("stop_reason", e.text); break;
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
                        j.set("is_error", e.result->is_error);
                        j.set("summary", e.result->summary);
                        j.set("content", e.result->content);
                        j.set("ms", e.result->ms);
                        if (e.result->has_diff) j.set("diff", pa::diff_to_unified(e.result->diff));
                    }
                    break;
                case E::UsageUpdate:
                    j.set("type", "usage");
                    j.set("prompt_tokens", e.usage.prompt_tokens);
                    j.set("completion_tokens", e.usage.completion_tokens);
                    j.set("cached_tokens", e.usage.cached_tokens);
                    j.set("ttft_ms", e.usage.ttft_ms);
                    j.set("total_ms", e.usage.total_ms);
                    break;
                case E::Notice: j.set("type", "notice"); j.set("text", e.text); break;
                case E::Error: j.set("type", "error"); j.set("text", e.text); break;
                case E::TurnEnd: j.set("type", "turn_end"); j.set("reason", e.text); break;
                case E::PlanUpdate: j.set("type", "plan"); j.set("items", e.args); break;
            }
            if (!e.agent.empty()) j.set("agent", e.agent);
            std::string line = j.dump() + "\n";
            std::fwrite(line.data(), 1, line.size(), stdout);
            std::fflush(stdout);
            return;
        }
        if (!e.agent.empty()) return;   // работа субагента в обычный вывод не идёт: его отчёт придёт результатом task
        switch (e.type) {
            case E::TextDelta:
                std::fwrite(e.text.data(), 1, e.text.size(), stdout);
                std::fflush(stdout);
                text_open = true;
                break;
            case E::ToolStart:
                if (text_open) { std::fputc('\n', stdout); std::fflush(stdout); text_open = false; }
                std::fprintf(stderr, "● %s  %s\n", e.tool.c_str(), e.subject.c_str());
                break;
            case E::ToolEnd:
                if (e.result)
                    std::fprintf(stderr, "  %s %s (%s)\n", e.result->is_error ? "✗" : "✓", e.result->summary.c_str(),
                                 pa::human_ms(e.result->ms).c_str());
                break;
            case E::Notice: std::fprintf(stderr, "· %s\n", e.text.c_str()); break;
            case E::Error: std::fprintf(stderr, "ошибка: %s\n", e.text.c_str()); break;
            default: break;
        }
    };
    std::string reason = agent.run_turn(prompt);
    if (!json && text_open) std::fputc('\n', stdout);
    if (reason == "done") return 0;
    if (reason == "cancelled") return 130;
    if (reason == "error") return 1;
    if (!json) std::fprintf(stderr, "ход остановлен: %s\n", reason == "max_steps" ? "достигнут предел шагов" : "вызов отклонён");
    return 2;
}

int app_main(const std::vector<std::string>& args) {
    std::string prompt, model, mode, cwd;
    bool print = false, json = false, resume = false, undo = false, serve = false;
    int max_steps = 0;
    pa::ServeOptions sopt;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&](const char* name) -> const std::string* {
            if (i + 1 >= args.size()) {
                std::fprintf(stderr, "после %s нужно значение\n", name);
                return nullptr;
            }
            return &args[++i];
        };
        if (a == "-h" || a == "--help") { print_help(); return 0; }
        if (a == "--version") { std::printf("promecode %s\n", kVersion); return 0; }
        if (a == "-p" || a == "--print") {
            const std::string* v = need("-p");
            if (!v) return 64;
            prompt = *v;
            print = true;
        } else if (a == "--json") {
            json = true;
        } else if (a == "-m" || a == "--model") {
            const std::string* v = need("--model");
            if (!v) return 64;
            model = *v;
        } else if (a == "--mode") {
            const std::string* v = need("--mode");
            if (!v) return 64;
            mode = *v;
        } else if (a == "-C" || a == "--cwd") {
            const std::string* v = need("--cwd");
            if (!v) return 64;
            cwd = *v;
        } else if (a == "--max-steps") {
            const std::string* v = need("--max-steps");
            if (!v) return 64;
            max_steps = std::atoi(v->c_str());
        } else if (a == "-w" || a == "--window") {
            serve = true;
            sopt.window = true;
        } else if (a == "--serve") {
            serve = true;
        } else if (a == "--port") {
            const std::string* v = need("--port");
            if (!v) return 64;
            sopt.port = std::atoi(v->c_str());
            if (sopt.port < 1 || sopt.port > 65535) {
                std::fprintf(stderr, "порт должен быть числом от 1 до 65535\n");
                return 64;
            }
        } else if (a == "--host") {
            const std::string* v = need("--host");
            if (!v) return 64;
            sopt.host = *v;
        } else if (a == "--resume") {
            resume = true;
        } else if (a == "--undo") {
            undo = true;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "неизвестная опция %s (справка: --help)\n", a.c_str());
            return 64;
        } else {
            prompt += (prompt.empty() ? "" : " ") + a;
        }
    }

    std::error_code ec;
    pa::fs::path root = cwd.empty() ? pa::fs::current_path(ec) : pa::u8path(cwd);
    if (!pa::fs::is_directory(root, ec)) {
        std::fprintf(stderr, "папка проекта не найдена: %s\n", pa::path_str(root).c_str());
        return 66;
    }
    pa::Config cfg = pa::load_config(root);
    if (!model.empty()) cfg.model = model;
    if (!mode.empty()) {
        if (!pa::valid_mode(mode)) {
            std::fprintf(stderr, "неизвестный режим %s: нужен ask, auto-edit, plan или yolo\n", mode.c_str());
            return 64;
        }
        cfg.mode = mode;
    }
    if (max_steps > 0) cfg.max_steps = max_steps;

    pa::Agent agent(cfg, root);
    g_agent = &agent;
    if (resume) {
        std::string rep;
        bool ok = agent.resume_last(rep);
        if (print || undo || !ok) std::fprintf(stderr, "%s\n", rep.c_str());
        if (!ok && undo) return 1;
    }
    if (undo) {
        std::string rep;
        bool ok = agent.undo(rep);
        std::printf("%s\n", rep.c_str());
        return ok ? 0 : 1;
    }
    if (print) {
        for (auto& w : agent.config().warnings) std::fprintf(stderr, "предупреждение: %s\n", w.c_str());
        std::signal(SIGINT, on_sigint);
        return run_print(agent, prompt, json);
    }
    if (serve) {
        const char* dir = std::getenv("PROMECODE_WEB_DIR");
        if (dir && *dir) sopt.web_dir = dir;
        const char* key = std::getenv("PROMECODE_KEY");  // свой ключ вместо случайного — для тестов и сценариев
        if (key && *key) sopt.token = key;
        return pa::run_server(agent, sopt);
    }
    return pa::run_tui(agent, prompt);
}

}  // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i) {
        int n = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(n > 0 ? static_cast<size_t>(n - 1) : 0, '\0');
        if (n > 1) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, &s[0], n, nullptr, nullptr);
        args.push_back(s);
    }
    return app_main(args);
}
#else
int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    return app_main(args);
}
#endif
