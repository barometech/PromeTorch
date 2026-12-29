#pragma once
// Сервер окна: тот же агент, что и в терминале, но интерфейс — веб-страница,
// которую программа отдаёт сама. Страница получает события хода потоком (SSE)
// и шлёт команды обычными запросами. Доступ — только с ключом запуска.

#include <cstddef>
#include <string>

namespace pa {

class Agent;

struct ServeOptions {
    std::string host = "127.0.0.1";  // другой адрес — только по явному --host
    int port = 0;                    // 0 — первый свободный, начиная с 8722
    bool window = false;             // открыть окно приложения и выйти, когда его закроют
    std::string web_dir;             // отдавать файлы интерфейса с диска (для разработки)
    std::string token;               // пусто — случайный ключ на запуск
};

int run_server(Agent& agent, const ServeOptions& opt);

// Файлы интерфейса, вшитые в программу (web_assets.cpp создаётся при сборке из web/).
struct WebAsset {
    const char* name;
    const unsigned char* data;
    size_t size;
};
const WebAsset* web_assets(size_t& count);

}  // namespace pa
