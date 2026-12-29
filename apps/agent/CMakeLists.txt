# promecode — отдельная сборка, в корневой CMakeLists проекта не включается.
#
#   Windows (из «x64 Native Tools Command Prompt»):
#     cmake -S apps/agent -B apps/agent/build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
#     cmake --build apps/agent/build
#   Linux:
#     cmake -S apps/agent -B apps/agent/build -DCMAKE_BUILD_TYPE=Release && cmake --build apps/agent/build -j
#     либо без CMake:
#       g++ -std=c++17 -O2 tools/embed.cpp -o pa_embed && ./pa_embed web_assets.cpp web/index.html web/app.css web/app.js web/icon.svg
#       g++ -std=c++17 -O2 -Isrc src/*.cpp web_assets.cpp -o promecode -pthread
cmake_minimum_required(VERSION 3.15)
project(promecode LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(pa_core STATIC
    src/agent.cpp
    src/provider.cpp
    src/tools.cpp
    src/net.cpp
    src/proc.cpp
    src/term.cpp
)
target_include_directories(pa_core PUBLIC src)

if(MSVC)
    target_compile_options(pa_core PUBLIC /utf-8 /W4 /EHsc /permissive-)
    target_compile_definitions(pa_core PUBLIC UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    target_link_libraries(pa_core PUBLIC ws2_32 winhttp shell32)
else()
    find_package(Threads REQUIRED)
    target_compile_options(pa_core PUBLIC -Wall -Wextra)
    target_link_libraries(pa_core PUBLIC Threads::Threads)
endif()

# Файлы окна вшиваются в программу: pa_embed делает из web/* один .cpp с массивами байтов.
set(PA_WEB_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/web/index.html
    ${CMAKE_CURRENT_SOURCE_DIR}/web/app.css
    ${CMAKE_CURRENT_SOURCE_DIR}/web/app.js
    ${CMAKE_CURRENT_SOURCE_DIR}/web/icon.svg
)
add_executable(pa_embed tools/embed.cpp)
if(MSVC)
    target_compile_options(pa_embed PRIVATE /utf-8 /EHsc)
endif()
add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/web_assets.cpp
    COMMAND pa_embed ${CMAKE_CURRENT_BINARY_DIR}/web_assets.cpp ${PA_WEB_FILES}
    DEPENDS pa_embed ${PA_WEB_FILES}
    COMMENT "Вшиваю файлы окна"
    VERBATIM
)

add_executable(promecode src/main.cpp src/tui.cpp src/server.cpp ${CMAKE_CURRENT_BINARY_DIR}/web_assets.cpp)
target_link_libraries(promecode PRIVATE pa_core)

add_executable(pa_unit_tests tests/unit_tests.cpp)
target_link_libraries(pa_unit_tests PRIVATE pa_core)

enable_testing()
add_test(NAME unit COMMAND pa_unit_tests)
