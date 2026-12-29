#pragma once
// Запуск команды оболочки с ограничением по времени и отменой.

#include <atomic>
#include <string>

#include "util.h"

namespace pa {

struct ProcResult {
    int exit_code = -1;
    std::string output;      // stdout и stderr вместе, UTF-8
    bool timed_out = false;
    bool cancelled = false;
    bool truncated = false;  // вывод не поместился в max_output
    std::string error;       // не пусто, если процесс не удалось запустить
};

// shell: "" — по умолчанию (cmd.exe на Windows, /bin/sh иначе), "powershell", "bash", "cmd", "sh".
// Останавливается только дерево процессов, которое запустил этот вызов.
ProcResult run_shell(const std::string& command, const fs::path& cwd, int timeout_ms,
                     std::atomic<bool>* cancel = nullptr, size_t max_output = 200000,
                     const std::string& shell = "");

// Фоновый процесс: сервер или другая долгая команда, которая должна пережить вызов инструмента.
// Вывод копится в памяти; остановка завершает только дерево процессов, запущенное этим объектом.
// Деструктор останавливает процесс: фоновые процессы не переживают сессию агента.
class BackgroundProc {
public:
    BackgroundProc();
    ~BackgroundProc();
    BackgroundProc(const BackgroundProc&) = delete;
    BackgroundProc& operator=(const BackgroundProc&) = delete;

    // false — процесс не запустился, причина в error.
    bool start(const std::string& command, const fs::path& cwd, const std::string& shell, std::string& error);
    // Вывод, накопленный с прошлого вызова take_output (не больше max_chars, лишнее в начале отбрасывается).
    std::string take_output(size_t max_chars = 20000);
    bool running();
    int exit_code();   // имеет смысл, когда running() == false
    void stop();
    long long pid() const;

private:
    struct Impl;
    Impl* impl_;
};

// Процесс с этим номером запущен этой программой: он её потомок (ребёнок, внук и так далее).
// Чужие процессы, сама программа, системные номера 0 и 1 и несуществующие номера — false.
bool pid_is_own_descendant(long long pid);

// Имя оболочки по умолчанию — для системного промпта.
std::string default_shell_name(const std::string& shell = "");

}  // namespace pa
