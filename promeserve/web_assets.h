#pragma once

// ============================================================================
// PromeServe — поиск и раздача статических файлов Web UI (index.html, mcp.js).
//
// Раньше GET / искал web/index.html только относительно ТЕКУЩЕГО каталога
// (promeserve/web, ../promeserve/web, web), а mcp.js, который подключает
// index.html (<script src="mcp.js">), не раздавался вовсе (404). `cmake
// --install` и release-архив кладут бинарь в <prefix>/bin, а ассеты — в
// <prefix>/share/promeserve/web, поэтому установленный сервер, запущенный не из
// корня checkout'а, отдавал вместо UI текст "PromeServe is running" (аудит A01,
// R19/E29).
//
// Каталог web/ ищется в порядке (берётся первый, где есть запрошенный файл):
//   1. $PROMESERVE_WEB_DIR — явный выбор оператора;
//   2. <каталог бинаря>/../share/promeserve/web — layout install/release;
//   3. <каталог бинаря>/web — ассеты рядом с бинарём (в build-дереве CMake
//      копирует их туда post-build шагом);
//   4. прежние пути относительно CWD — обратная совместимость.
// Раздаются только файлы из фиксированного списка: путь из запроса на файловую
// систему не отображается (нет обхода каталогов).
// ============================================================================

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace promeserve {
namespace web_assets {

namespace fs = std::filesystem;

// Каталог исполняемого файла сервера; пустой путь, если определить не удалось.
inline fs::path executable_dir() {
    std::error_code ec;
#if defined(_WIN32)
    std::wstring buf(32768, L'\0');
    DWORD n = GetModuleFileNameW(nullptr, &buf[0], static_cast<DWORD>(buf.size()));
    if (n == 0 || n >= buf.size()) return {};
    buf.resize(n);
    return fs::path(buf).parent_path();
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buf(size, '\0');
    if (size == 0 || _NSGetExecutablePath(&buf[0], &size) != 0) return {};
    fs::path p(buf.c_str());
    fs::path canon = fs::weakly_canonical(p, ec);
    return (ec ? p : canon).parent_path();
#else
    fs::path p = fs::read_symlink("/proc/self/exe", ec);
    if (ec) return {};
    return p.parent_path();
#endif
}

// Кандидаты каталога web/ в порядке приоритета (см. шапку файла).
inline std::vector<fs::path> candidate_dirs() {
    std::vector<fs::path> dirs;
    if (const char* env = std::getenv("PROMESERVE_WEB_DIR")) {
        if (*env) dirs.emplace_back(env);
    }
    fs::path exe = executable_dir();
    if (!exe.empty()) {
        dirs.push_back(exe / ".." / "share" / "promeserve" / "web");
        dirs.push_back(exe / "web");
    }
    dirs.emplace_back("promeserve/web");
    dirs.emplace_back("../promeserve/web");
    dirs.emplace_back("web");
    return dirs;
}

struct Asset {
    const char* name;
    const char* content_type;
};

// Белый список раздаваемых файлов.
inline const Asset* find_asset(const std::string& name) {
    static const Asset kAssets[] = {
        {"index.html", "text/html; charset=utf-8"},
        {"mcp.js", "application/javascript; charset=utf-8"},
    };
    for (const auto& a : kAssets) {
        if (name == a.name) return &a;
    }
    return nullptr;
}

// Читает ассет из первого подходящего каталога. true — найден; body/content_type
// заполнены, в *where (если задан) — путь, откуда прочитан (для лога).
inline bool load(const std::string& name, std::string& body, std::string& content_type,
                 std::string* where = nullptr) {
    const Asset* a = find_asset(name);
    if (!a) return false;
    for (const auto& dir : candidate_dirs()) {
        const fs::path p = dir / a->name;
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) continue;
        std::ifstream f(p, std::ios::binary);
        if (!f) continue;
        std::ostringstream ss;
        ss << f.rdbuf();
        body = ss.str();
        content_type = a->content_type;
        if (where) {
            try {
                *where = p.lexically_normal().string();
            } catch (...) {
                *where = "<non-ASCII path>";
            }
        }
        return true;
    }
    return false;
}

}  // namespace web_assets
}  // namespace promeserve
