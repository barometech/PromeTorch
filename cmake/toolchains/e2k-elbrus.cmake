# ============================================================================
# Toolchain: Elbrus E2K (MCST Elbrus 8C/16C/8SV, LCC compiler)
# ============================================================================
# Usage: cmake .. -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/e2k-elbrus.cmake
# Target: Elbrus 8C (8 cores, 250 MHz FMA), Elbrus 16C, Elbrus 8SV
# OS: Elbrus OS (PDK), Astra Linux SE for Elbrus
# Compiler: LCC (MCST C/C++ compiler) — GCC-compatible frontend
# ============================================================================

# Нативная сборка на самом Эльбрусе и кросс-сборка — разные режимы.
# Заданный CMAKE_SYSTEM_NAME CMake всегда трактует как кросс-компиляцию
# (CMAKE_CROSSCOMPILING=TRUE) — даже когда хост сам e2k. Тогда пробы с
# запуском (runtime-проба EML в CMakeLists.txt, try_run) пропускаются, и на
# E16C/E2S выбирался OpenBLAS generic / TUDA вместо рабочего EML. Поэтому
# платформу задаём только при настоящем кроссе — хост не e2k.
# Хост CMakeDetermineSystem определяет ДО чтения toolchain-файла
# (CMAKE_HOST_SYSTEM_PROCESSOR = uname -m); на всякий случай — uname -m сами.
set(_PT_E2K_HOST_CPU "${CMAKE_HOST_SYSTEM_PROCESSOR}")
if(NOT _PT_E2K_HOST_CPU)
    execute_process(COMMAND uname -m OUTPUT_VARIABLE _PT_E2K_HOST_CPU
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(_PT_E2K_HOST_CPU MATCHES "^(e2k|elbrus)")
    set(_PT_E2K_NATIVE TRUE)
else()
    set(_PT_E2K_NATIVE FALSE)
    set(CMAKE_SYSTEM_NAME Linux)
    set(CMAKE_SYSTEM_PROCESSOR e2k)
endif()

# Compiler auto-detect — script (build-elbrus.sh) обычно прокидывает
# CMAKE_C_COMPILER / CMAKE_CXX_COMPILER через env. Если не передано,
# пробуем варианты по порядку:
#   - lcc / lcc++ (Альт Линукс под Эльбрус, pkg lcc-c++)
#   - lcc / l++   (MCST PDK, /opt/mcst/bin/l++)
#   - gcc-elbrus / g++-elbrus
#   - gcc / g++ — только нативно: на Эльбрусе это LCC (например, E2S:
#     LCC 1.26 стоит как gcc/g++-9), на x86-хосте — x86-компилятор.
# find_program(<var> NAMES a b): в краткой форме find_program(<var> a b)
# «b» — это путь поиска, а не второе имя (gcc так и не искался).
if(_PT_E2K_NATIVE)
    set(_PT_E2K_CC_NAMES gcc-elbrus gcc)
    set(_PT_E2K_CXX_NAMES g++-elbrus g++)
else()
    set(_PT_E2K_CC_NAMES gcc-elbrus)
    set(_PT_E2K_CXX_NAMES g++-elbrus)
endif()
if(NOT CMAKE_C_COMPILER)
    find_program(_LCC_BIN lcc)
    if(_LCC_BIN)
        set(CMAKE_C_COMPILER ${_LCC_BIN})
    else()
        find_program(_GCC_BIN NAMES ${_PT_E2K_CC_NAMES})
        set(CMAKE_C_COMPILER ${_GCC_BIN})
    endif()
endif()
if(NOT CMAKE_CXX_COMPILER)
    find_program(_LCCXX_BIN lcc++)
    if(NOT _LCCXX_BIN)
        find_program(_LCCXX_BIN l++)
    endif()
    if(_LCCXX_BIN)
        set(CMAKE_CXX_COMPILER ${_LCCXX_BIN})
    else()
        find_program(_GXX_BIN NAMES ${_PT_E2K_CXX_NAMES})
        set(CMAKE_CXX_COMPILER ${_GXX_BIN})
    endif()
endif()

# Elbrus tuning — универсальный target по ISA-версии:
#   -march=elbrus-v3 — Эльбрус-4С (ядро Linux: E2S; 4 чипа × 4 ядра, 750 MHz)
#   -march=elbrus-v4 — E8C (8 ядер, 1300 MHz), E1C+
#   -march=elbrus-v5 — E8C2/8СВ (32 cores 4-chip, 1500 MHz, qpmaddubsh+)
#   -march=elbrus-v6 — E16C (16 cores, 2000 MHz), E12C, E2C3
# Старые конкретные имена (-march=elbrus-8c) новые версии LCC и gcc-elbrus
# не понимают: используй -march=elbrus-vN.
#
# Откуда берётся ISA:
#   1. -DPT_E2K_MARCH=... (кэш) или env PT_E2K_MARCH — scripts/build-elbrus.sh
#      передаёт оба (то, что определил scripts/e2k_isa_detect.sh);
#   2. иначе — тот же scripts/e2k_isa_detect.sh для CMAKE_C_COMPILER: ISA по
#      умолчанию самого компилятора (__iset__ LCC), при нативной сборке — не
#      выше ISA процессора хоста;
#   3. не определилась — -march не передаём (умолчание компилятора).
# Фиксированную версию не подставляем: прежний дефолт elbrus-v4 на Эльбрус-4С
# (E2S, ISA v3) давал бинарники «cannot execute binary file» уже на gtest
# discovery. Пусто (-DPT_E2K_MARCH=) — -march не передавать.
if(NOT DEFINED PT_E2K_MARCH)
    if(DEFINED ENV{PT_E2K_MARCH})
        set(PT_E2K_MARCH "$ENV{PT_E2K_MARCH}")
    else()
        set(PT_E2K_MARCH "")
        set(_PT_E2K_DETECT "${CMAKE_CURRENT_LIST_DIR}/../../scripts/e2k_isa_detect.sh")
        find_program(_PT_E2K_BASH bash)
        if(_PT_E2K_BASH AND EXISTS "${_PT_E2K_DETECT}" AND CMAKE_C_COMPILER)
            set(_PT_E2K_DETECT_ARGS --march)
            if(NOT _PT_E2K_NATIVE)
                list(APPEND _PT_E2K_DETECT_ARGS --no-host)  # хост — не целевая машина
            endif()
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E env "CC=${CMAKE_C_COMPILER}"
                        ${_PT_E2K_BASH} "${_PT_E2K_DETECT}" ${_PT_E2K_DETECT_ARGS}
                OUTPUT_VARIABLE PT_E2K_MARCH
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET)
        endif()
    endif()
    set(PT_E2K_MARCH "${PT_E2K_MARCH}" CACHE STRING
        "Elbrus: целевая ISA для -march (elbrus-vN); пусто — -march не передаётся")
endif()
# try_compile-проекты читают toolchain-файл заново — пусть получают то же значение.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES PT_E2K_MARCH)
if(PT_E2K_MARCH)
    set(_PT_E2K_MARCH_FLAG "-march=${PT_E2K_MARCH} ")
    set(_PT_E2K_MARCH_NOTE "-march=${PT_E2K_MARCH}")
else()
    set(_PT_E2K_MARCH_FLAG "")
    set(_PT_E2K_MARCH_NOTE "-march не передаётся (умолчание компилятора)")
endif()
if(_PT_E2K_NATIVE)
    set(_PT_E2K_MODE "нативная сборка")
else()
    set(_PT_E2K_MODE "кросс-сборка, хост ${_PT_E2K_HOST_CPU}")
endif()
set(CMAKE_C_FLAGS_INIT "${_PT_E2K_MARCH_FLAG}-O3")
set(CMAKE_CXX_FLAGS_INIT "${_PT_E2K_MARCH_FLAG}-O3")
message(STATUS "Elbrus toolchain: ${_PT_E2K_MARCH_NOTE} (${_PT_E2K_MODE})")

# LCC supports most GCC flags
# -fwhole — LCC whole-program optimization (optional)
# -qp — enable software pipelining (default at -O3)

# Disable x86/ARM features
set(PT_USE_AVX OFF CACHE BOOL "No AVX on E2K" FORCE)
set(PT_USE_AVX2 OFF CACHE BOOL "No AVX2 on E2K" FORCE)
set(PT_USE_CUDA OFF CACHE BOOL "No CUDA on E2K" FORCE)
set(PT_USE_TUDA ON CACHE BOOL "TUDA E2K dispatch" FORCE)
