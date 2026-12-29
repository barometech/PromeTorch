#pragma once
// Инструменты агента: реестр и встроенный набор (чтение, поиск, правка, команды).

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "diff.h"
#include "json.h"
#include "proc.h"
#include "snapshot.h"
#include "types.h"
#include "util.h"

namespace pa {

enum class ToolKind { Read, Write, Exec };

struct ToolResult {
    std::string content;   // то, что увидит модель
    bool is_error = false;
    std::string summary;   // одна строка для интерфейса: «120 строк», «код выхода 0»
    bool has_diff = false;
    FileDiff diff;
    double ms = 0;
};

// Фоновые процессы сессии: серверы и другие долгие команды, запущенные агентом.
// Живут до остановки или до конца сессии; уничтожение набора останавливает все.
struct BackgroundSet {
    struct Item {
        std::string id;
        std::string command;
        std::unique_ptr<BackgroundProc> proc;
    };
    std::mutex mu;
    std::vector<Item> items;
    int next_id = 1;
};

struct ToolContext {
    fs::path root;                        // рабочая папка проекта
    const std::atomic<bool>* cancel = nullptr;
    SnapshotStore* snapshots = nullptr;
    std::string shell;                    // "" — оболочка по умолчанию
    int command_timeout_ms = 120000;
    int command_max_ms = 600000;          // выше этого модель предел времени не поднимет
    bool server_guard = true;             // узнаваемый сервер, запущенный обычной командой, уходит в фон
    size_t max_result_chars = 30000;
    bool dry_run = false;                 // правки не записывать, только посчитать дифф
    BackgroundSet* background = nullptr;  // не задан — фоновые команды недоступны
};

struct Tool {
    ToolSpec spec;
    ToolKind kind = ToolKind::Read;
    std::function<ToolResult(const Json& args, ToolContext& ctx)> run;
    // Короткое описание вызова для интерфейса и запроса разрешения: путь или команда.
    std::function<std::string(const Json& args)> subject;
};

class ToolRegistry {
public:
    void add(Tool t) {
        order_.push_back(t.spec.name);
        tools_[t.spec.name] = std::move(t);
    }
    const Tool* find(const std::string& name) const {
        auto it = tools_.find(name);
        return it == tools_.end() ? nullptr : &it->second;
    }
    // read_only — только инструменты чтения (режим «план»).
    std::vector<ToolSpec> specs(bool read_only = false) const {
        std::vector<ToolSpec> out;
        for (auto& n : order_) {
            const Tool& t = tools_.at(n);
            if (read_only && t.kind != ToolKind::Read) continue;
            out.push_back(t.spec);
        }
        return out;
    }
    std::vector<std::string> names() const { return order_; }

private:
    std::map<std::string, Tool> tools_;
    std::vector<std::string> order_;
};

void register_builtin_tools(ToolRegistry& reg);

// Проверка аргументов по схеме: обязательные поля и типы верхнего уровня.
// Пустая строка — всё в порядке.
std::string validate_args(const Json& schema, const Json& args);

// Путь из аргумента инструмента → абсолютный, нормализованный.
fs::path resolve_path(const fs::path& root, const std::string& p);
bool path_inside(const fs::path& root, const fs::path& p);
// Путь относительно корня для показа (или абсолютный, если вне корня).
std::string display_path(const fs::path& root, const fs::path& p);

// Сопоставление с шаблоном: **, *, ?, [..], {a,b}. Разделитель — '/'.
bool glob_match(const std::string& pattern, const std::string& path);

}  // namespace pa
