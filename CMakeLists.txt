cmake_minimum_required(VERSION 3.18)
# Зависимости качаются архивом коммита, а не git clone: 0,9 МБ вместо 22 МБ истории (pybind11),
# и оборванная загрузка завершается по тайм-ауту, а не висит бесконечно.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

project(PromeTorch
    VERSION 0.1.0
    DESCRIPTION "Deep Learning Framework from Scratch"
    LANGUAGES CXX
)

# ============================================================================
# Build Options
# ============================================================================

option(PT_BUILD_SHARED_LIBS "Build shared libraries" ON)
option(PT_BUILD_TESTS "Build tests" ON)
option(PT_USE_CUDA "Enable CUDA support" OFF)
option(PT_USE_ROCM "Enable AMD ROCm/HIP backend (hipify CUDA sources)" OFF)
option(PT_USE_OPENMP "Enable OpenMP for CPU parallelization" OFF)

# CUDA and ROCm share CMake's CUDA language slot but target different
# toolchains (nvcc vs hipcc) — they cannot coexist in one build.
if(PT_USE_CUDA AND PT_USE_ROCM)
    message(FATAL_ERROR
        "PT_USE_CUDA and PT_USE_ROCM are mutually exclusive. Pick one GPU "
        "backend. ROCm builds run scripts/hipify.sh over the CUDA tree and "
        "compile the translated sources with hipcc.")
endif()
# AVX/AVX2 — только x86/x86_64: на aarch64 (Baikal, Apple Silicon), e2k и др.
# -mavx/-mavx2 (MSVC: /arch:AVX2) компилятор не принимает, и нативная сборка с
# настройками по умолчанию падала (toolchain-файлы cmake/toolchains/* выключали
# их вручную). Вне x86 по умолчанию OFF; явный -DPT_USE_AVX2=ON уважается.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|X86|i[3-6]86)$")
    set(_PT_X86_DEFAULT ON)
else()
    set(_PT_X86_DEFAULT OFF)
endif()
option(PT_USE_AVX "Enable AVX instructions" ${_PT_X86_DEFAULT})
option(PT_USE_AVX2 "Enable AVX2 instructions" ${_PT_X86_DEFAULT})
option(PT_USE_NMCARD "Enable NM Card Mini support (emulator)" OFF)
option(PT_USE_NMQUAD "Enable NM QUAD support (4x NM6408 hardware)" OFF)
option(PT_USE_TUDA "Enable TUDA CPU arch dispatch (AVX2/NEON/E2K/Scalar)" ON)
option(PT_USE_LINQ "Enable LinQ H1M accelerator (emulator)" OFF)

# Optional test suites — disabled by default because they are partial /
# unverified deliverables from the 2026-04-19 agent-burst session. Enable
# manually after integration review.
option(PT_BUILD_GENERATED_TESTS "Build auto-generated op test suite (partial)" OFF)
option(PT_BUILD_DEEPSPEED_TESTS "Build DeepSpeed-style self-tests (partial)" OFF)
option(PT_USE_MPS "Enable Apple Metal Performance Shaders backend (Apple only)" OFF)
# Sanitizer builds: disable the CPUAllocator pool (arena + size buckets) so every tensor
# buffer is an exact-size malloc and ASan/UBSan can see out-of-bounds / use-after-free.
# Runtime equivalent without rebuilding: env PT_NO_POOL=1.
option(PT_NO_POOL "Disable CPUAllocator pooling (exact-size allocations, for ASan)" OFF)
if(PT_NO_POOL)
    add_compile_definitions(PT_CPU_ALLOCATOR_NO_POOL)
endif()

# ============================================================================
# C++ Standard
# ============================================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ============================================================================
# Compiler Flags
# ============================================================================

if(MSVC)
    # MSVC compiler flags - ONLY for C/CXX, not CUDA
    # Use generator expression to avoid passing these to nvcc
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/W4>           # Warning level 4
        $<$<COMPILE_LANGUAGE:CXX>:/WX->          # Warnings not as errors
        $<$<COMPILE_LANGUAGE:CXX>:/MP>           # Multi-processor compilation
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->  # Strict conformance
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>  # Enable __cplusplus macro
    )

    if(PT_USE_AVX2)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    elseif(PT_USE_AVX)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX>)
    endif()

    # Define for DLL export
    if(PT_BUILD_SHARED_LIBS)
        add_compile_definitions(PT_BUILD_SHARED_LIBS)
    endif()

else()
    # GCC/Clang compiler flags - ONLY for C/CXX
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-unused-function>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-error=unused-function>
        $<$<COMPILE_LANGUAGE:CXX>:-Wno-error>
        $<$<COMPILE_LANGUAGE:CXX>:-fPIC>
    )

    if(PT_USE_AVX2)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mavx2> $<$<COMPILE_LANGUAGE:CXX>:-mfma>)
    elseif(PT_USE_AVX)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-mavx>)
    endif()

    # Enable fast math (optional, can cause precision issues)
    # add_compile_options(-ffast-math)
endif()

# ============================================================================
# TUDA — CPU ISA auto-detection for cross-compilation
# ============================================================================

if(PT_USE_TUDA)
    add_compile_definitions(PT_USE_TUDA)

    # Auto-detect target architecture for cross-compile
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
        message(STATUS "TUDA: ARM64 detected — NEON path will be used")
        # Check for dotprod (Baikal-S / Cortex-A75+)
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag("-march=armv8.2-a+dotprod" HAS_DOTPROD)
        if(HAS_DOTPROD)
            message(STATUS "TUDA: ARM dotprod available — NEON_A75 micro-kernel")
        else()
            message(STATUS "TUDA: ARM without dotprod — NEON_A57 micro-kernel")
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
        message(STATUS "TUDA: Elbrus E2K detected — E2K path will be used")
        add_compile_definitions(TUDA_E2K)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|x86")
        message(STATUS "TUDA: x86_64 detected — AVX2 path will be used")
        if(MSVC)
            # MSVC doesn't define __AVX2__/__FMA__ unless /arch:AVX2 is passed.
            # Required for TUDA_AVX2 path (TudaConfig.h:41) to activate.
            # CXX-only: a bare /arch:AVX2 leaks into the nvcc command line and
            # nvcc treats it as a stray input file ("A single input file is
            # required for a non-link phase") — guard with COMPILE_LANGUAGE:CXX.
            add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
            add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:__AVX2__> $<$<COMPILE_LANGUAGE:CXX>:__FMA__>)
            # NOMINMAX prevents <windows.h> from defining min/max as macros,
            # which breaks std::min/std::max calls in headers.
            add_compile_definitions(NOMINMAX _USE_MATH_DEFINES)   # M_PI
        endif()
    else()
        message(STATUS "TUDA: Unknown arch '${CMAKE_SYSTEM_PROCESSOR}' — Scalar fallback")
    endif()
endif()

# ============================================================================
# Elbrus E2K — LCC-specific optimization flags
# ============================================================================

# E2K intrinsic auto-detection. Реальный try_compile для каждого
# критичного builtin'а — определяет что компилятор+arch реально умеет,
# не только что __iset__ guard разрешает. См. cmake/E2KIntrinsicChecks.cmake
# и docs/elbrus_isa/PERFORMANCE_BY_ISA.md.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/E2KIntrinsicChecks.cmake)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
    message(STATUS "Elbrus E2K: enabling -O3, -ffast, EML BLAS")

    # Aggressive optimization: LCC VLIW scheduling benefits hugely from -O3
    # -ffast (below) subsumes -ffast-math so we don't add both.
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

    # LCC-specific performance flags.
    # MCST official programming guide (NDA, not in this repo; see
    # docs/elbrus/OPTIMIZATION_FINDINGS.md), section 6.6, states bluntly:
    # -ffast AND -faligned are REQUIRED for APB
    # hardware prefetch on ISA versions V1-V5. We had only -ffast-math, which
    # is a weaker alias (FP reordering only, no aligned-access assumption).
    # Upgrade to -ffast (subsumes -ffast-math + aligned-access assumption) so
    # APB actually engages on all streaming Q4_K reads.
    #
    # Quoted from p.95 of the MCST guide:
    #   "-ffast, -faligned — включение режима оптимизации в предположении
    #    выравненности обращений к памяти; необходимы для возможности
    #    применения apb в версиях системы команд V1-V5."
    #
    # Table 6.2 p.74 shows -O3 vs -O3 -ffast: 1.05s → 0.69s (34% speedup)
    # on a benchmark that looks very similar to our inner loop shape.
    # -fno-finite-math-only: -ffast alone lets LCC fold x - x == 0 to true, so isfinite(inf) was true
    # and the search for a NaN maximum ran off the end of the array.
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffast -fno-finite-math-only -faligned")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fprefetch -fcache-opt")
    # -mtune НЕ передаём вообще. -march уже задаёт target ISA, а названия
    # моделей в -mtune (elbrus-4c/8c/8c2/16c) разные у каждого LCC release.
    # Прошлые попытки ставить -mtune=elbrus-vN/native/8c2 ломали сборку
    # как минимум на E8C/E16C. Compiler сам выберет подходящий tuning под
    # выбранный -march. При нужде юзер может добавить -mtune=... через
    # CMAKE_CXX_FLAGS, но это не default.
    if(DEFINED PT_E2K_MTUNE AND NOT PT_E2K_MTUNE STREQUAL "")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mtune=${PT_E2K_MTUNE}")
        message(STATUS "Elbrus E2K: explicit -mtune=${PT_E2K_MTUNE}")
    else()
        message(STATUS "Elbrus E2K: -mtune не передан (LCC сам подберёт под -march)")
    endif()
    # Never add -frestrict-all / -frestrict-params here: they declare that no two
    # pointers alias, which is false for ordinary C++. With LCC 1.26 on E2S even
    # std::vector<std::thread> + join() died with "Invalid argument" (c10_tests).
    # Hot loops that do satisfy it say so with __restrict.
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fswp-maxopers=800")
    # Intentionally NOT using -fwhole / -fwhole-shared. Both produce .o files
    # in LCC's internal EIR format which the system `ld` cannot link:
    #   "'.pack_pure_eir' is illegal during non-relocatable linkage".
    # LCC ships its own linker wrapper but CMake invokes /usr/bin/ld directly
    # here. Enabling whole-program opt would need either a custom
    # CMAKE_<LANG>_LINK_EXECUTABLE rule or LCC's ld via wrapper — ROI low.

    # Link-Time Optimization: lets LCC optimize across TU boundaries
    # Disabled by default — LCC ar wrapper may not be found
    # Enable manually: -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON
    # set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)

    # EML SIGILL ROOT CAUSE (2026-04-01): cblas_sgemm from ANY pthread = SIGILL on E2K.
    # Even single-threaded, even 64x64 matrices. Only works from main thread.
    # Fix: removed all pthread/std::thread NUMA wrappers. EML handles NUMA via OMP internally.
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -lpthread")
    add_compile_definitions(TUDA_E2K)
    # BLAS strategy на Эльбрусе — **три** провайдера в порядке предпочтения:
    #
    #   1. EML (libeml_mt.so / libeml.so) — Эльбрус Math Library от MCST.
    #      Лучший вариант где работает (8C2: 1840 GFLOPS на 4 NUMA).
    #      ПРОБЛЕМА: на E16C v6 /lib64/libeml*.so ВСЕ помечены elbrus-2c3
    #      → dynamic loader блокирует runtime load. До исправления у MCST —
    #      на E16C EML недоступен.
    #
    #   2. OpenBLAS — libopenblas-0.3.27-alt1.e2kv6 НАТИВНО собран под E2K v6.
    #      Установлен в /usr/lib64/libopenblas.so. cblas_sgemm symbol есть.
    #      Это правильный путь для E16C — НЕ TUDA fallback (юзер 2026-05-20).
    #
    #   3. TUDA 6×6 микроядро — последний fallback. ~30× медленнее, но не
    #      зависит от системных libs. Через `--no-eml --no-openblas`.
    #
    # Auto-detection: EML-пробу собираем и ЗАПУСКАЕМ, если runtime fail
    # (несовместимая ISA) — switch на OpenBLAS. Если OpenBLAS нет — TUDA.

    option(PT_USE_EML_BLAS "Link EML BLAS (libeml_mt) — preferred on 8C2" ON)
    option(PT_USE_OPENBLAS "Link OpenBLAS (libopenblas) — fallback for E16C" ON)

    set(_PT_BLAS_PROVIDER "tuda")  # default: TUDA microkernel

    # Нативная сборка = хост сам e2k (uname -m): только тогда пробу можно
    # исполнить. CMAKE_CROSSCOMPILING для этого не годится — он TRUE всякий
    # раз, когда задан CMAKE_SYSTEM_NAME (toolchain-файл, -DCMAKE_SYSTEM_NAME),
    # в том числе на самом Эльбрусе: так на E16C/E2S проба EML не запускалась
    # и выбирался OpenBLAS generic / TUDA.
    if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(e2k|elbrus)")
        set(_PT_E2K_NATIVE TRUE)
    else()
        set(_PT_E2K_NATIVE FALSE)
    endif()

    # --- Try EML first (with runtime ELF compatibility check) ---
    if(PT_USE_EML_BLAS)
        find_path(_PT_EML_HDR eml/cblas.h
            HINTS /opt/mcst/eml/include /usr/include /usr/local/include
            PATH_SUFFIXES include)
        # Кто делит умножение матриц на потоки. pool — наш пул поверх однопоточной
        # libeml: на E2S в 2-30 раз быстрее libeml_mt (замер 26.12.2026, 16 ядер).
        # library — libeml_mt: на E8C2 при numactl 245 GFLOPS на узел (замер 04.2026).
        set(PT_EML_THREADS "auto" CACHE STRING "EML: auto | pool (libeml) | library (libeml_mt)")
        set(_PT_EML_THREADS "${PT_EML_THREADS}")
        if(_PT_EML_THREADS STREQUAL "auto")
            separate_arguments(_PT_E2K_FLAGS NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
            file(WRITE ${CMAKE_BINARY_DIR}/CMakeFiles/pt_iset.cpp "")
            execute_process(COMMAND ${CMAKE_CXX_COMPILER} ${_PT_E2K_FLAGS} -dM -E ${CMAKE_BINARY_DIR}/CMakeFiles/pt_iset.cpp
                OUTPUT_VARIABLE _PT_E2K_MACROS ERROR_QUIET)
            if(_PT_E2K_MACROS MATCHES "__iset__ [1-4][^0-9]")
                set(_PT_EML_THREADS "pool")
            else()
                set(_PT_EML_THREADS "library")
            endif()
        endif()
        if(_PT_EML_THREADS STREQUAL "pool")
            set(_PT_EML_NAMES eml eml_mt)
        else()
            set(_PT_EML_NAMES eml_mt eml)
        endif()
        unset(_PT_EML_LIB CACHE)
        find_library(_PT_EML_LIB NAMES ${_PT_EML_NAMES} NAMES_PER_DIR
            HINTS /opt/mcst/eml/lib /opt/mcst/lib64 /usr/lib64 /usr/lib)
        if(_PT_EML_HDR AND _PT_EML_LIB)
            # Runtime ELF compatibility check: libeml*.so может быть помечен
            # под несовместимую ISA/модель (E16C: elbrus-2c3) — тогда загрузчик
            # не даст её загрузить. Override: -DPT_EML_RUNTIME_OK=ON.
            if(PT_EML_RUNTIME_OK)
                set(_PT_BLAS_PROVIDER "eml")
                add_compile_definitions(PT_USE_EML_BLAS)
                message(STATUS "BLAS: EML — forced via -DPT_EML_RUNTIME_OK=ON")
            elseif(NOT _PT_E2K_NATIVE)
                message(STATUS "BLAS: кросс-сборка (хост ${CMAKE_HOST_SYSTEM_PROCESSOR}) — "
                               "runtime-пробу EML исполнить негде, EML не выбран. "
                               "Если на целевой машине EML рабочий: -DPT_EML_RUNTIME_OK=ON")
                set(PT_USE_EML_BLAS OFF)
            else()
                # try_compile + execute_process, а не try_run: try_run в режиме
                # CMAKE_CROSSCOMPILING бинарь не исполняет, а итог запуска
                # кэширует (старый фейл переживал переустановку EML).
                set(_PT_EML_PROBE_DIR ${CMAKE_BINARY_DIR}/CMakeFiles/pt_eml_probe)
                try_compile(_PT_EML_PROBE_BUILT ${_PT_EML_PROBE_DIR}
                    ${CMAKE_CURRENT_LIST_DIR}/cmake/eml_runtime_probe.cpp
                    LINK_LIBRARIES ${_PT_EML_LIB}
                    OUTPUT_VARIABLE _PT_EML_PROBE_LOG
                    COPY_FILE ${_PT_EML_PROBE_DIR}/eml_probe)
                set(_PT_EML_PROBE_RC "не собралась")
                if(_PT_EML_PROBE_BUILT)
                    execute_process(COMMAND ${_PT_EML_PROBE_DIR}/eml_probe
                        RESULT_VARIABLE _PT_EML_PROBE_RC
                        OUTPUT_VARIABLE _PT_EML_PROBE_LOG
                        ERROR_VARIABLE _PT_EML_PROBE_LOG
                        TIMEOUT 60)
                endif()
                if(_PT_EML_PROBE_RC STREQUAL "0")
                    set(_PT_BLAS_PROVIDER "eml")
                    add_compile_definitions(PT_USE_EML_BLAS)
                    message(STATUS "BLAS: EML — runtime probe OK (${_PT_EML_LIB})")
                else()
                    string(SUBSTRING "${_PT_EML_PROBE_LOG}" 0 600 _PT_EML_PROBE_HEAD)
                    message(WARNING "BLAS: EML ${_PT_EML_LIB} найдена, но runtime-проба "
                                    "cmake/eml_runtime_probe.cpp не прошла "
                                    "(rc=${_PT_EML_PROBE_RC}; на E16C v6 так бывает, "
                                    "если libeml_mt помечен elbrus-2c3). Switching to "
                                    "OpenBLAS. Вывод пробы: ${_PT_EML_PROBE_HEAD}")
                    set(PT_USE_EML_BLAS OFF)
                endif()
            endif()
        else()
            message(STATUS "BLAS: EML headers/lib не найдены, trying OpenBLAS")
            set(PT_USE_EML_BLAS OFF)
        endif()
        if(_PT_BLAS_PROVIDER STREQUAL "eml" AND NOT _PT_EML_LIB MATCHES "eml_mt")
            add_compile_definitions(PT_BLAS_SERIAL)
            message(STATUS "BLAS: EML однопоточная, умножение делит наш пул потоков")
        endif()
    endif()

    # --- Try OpenBLAS if EML failed ---
    if(NOT PT_USE_EML_BLAS AND PT_USE_OPENBLAS)
        find_library(_PT_OPENBLAS_LIB NAMES openblas openblas_pthreads openblas_genericp-r0.3.27
            HINTS /usr/lib64 /usr/lib /opt/openblas/lib)
        if(_PT_OPENBLAS_LIB)
            # cblas.h OpenBLAS: /usr/include (Debian-подобные) или
            # /usr/include/openblas (Альт, Fedora); без пакета -devel его нет.
            find_path(_PT_OPENBLAS_HDR cblas.h
                HINTS /usr/include /usr/local/include /opt/openblas/include
                PATH_SUFFIXES openblas)
            # Проба: ровно те объявления, что увидит aten_cpu (TudaCblas.h),
            # компилируются и линкуются с найденной библиотекой — сначала с её
            # cblas.h, иначе с объявлениями самого TudaCblas.h. Так несовместимый
            # заголовок или библиотека без cblas_* видны на configure, а не
            # ошибкой посреди сборки aten_cpu (E16C: TudaBLAS.h:413).
            set(_PT_OPENBLAS_CBLAS_H OFF)
            set(_PT_OPENBLAS_OK OFF)
            if(_PT_OPENBLAS_HDR)
                try_compile(_PT_OPENBLAS_PROBE_HDR
                    ${CMAKE_BINARY_DIR}/CMakeFiles/pt_openblas_probe_hdr
                    ${CMAKE_CURRENT_LIST_DIR}/cmake/cblas_link_probe.cpp
                    CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_CURRENT_LIST_DIR};${_PT_OPENBLAS_HDR}"
                    COMPILE_DEFINITIONS -DPT_USE_EML_BLAS -DPT_USE_OPENBLAS_BLAS -DPT_OPENBLAS_CBLAS_H
                    LINK_LIBRARIES ${_PT_OPENBLAS_LIB}
                    OUTPUT_VARIABLE _PT_OPENBLAS_PROBE_LOG)
                if(_PT_OPENBLAS_PROBE_HDR)
                    set(_PT_OPENBLAS_CBLAS_H ON)
                    set(_PT_OPENBLAS_OK ON)
                endif()
            endif()
            if(NOT _PT_OPENBLAS_OK)
                try_compile(_PT_OPENBLAS_PROBE_DECL
                    ${CMAKE_BINARY_DIR}/CMakeFiles/pt_openblas_probe_decl
                    ${CMAKE_CURRENT_LIST_DIR}/cmake/cblas_link_probe.cpp
                    CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_CURRENT_LIST_DIR}"
                    COMPILE_DEFINITIONS -DPT_USE_EML_BLAS -DPT_USE_OPENBLAS_BLAS
                    LINK_LIBRARIES ${_PT_OPENBLAS_LIB}
                    OUTPUT_VARIABLE _PT_OPENBLAS_PROBE_LOG)
                if(_PT_OPENBLAS_PROBE_DECL)
                    set(_PT_OPENBLAS_OK ON)
                endif()
            endif()
            if(_PT_OPENBLAS_OK)
                set(_PT_BLAS_PROVIDER "openblas")
                add_compile_definitions(PT_USE_OPENBLAS_BLAS)
                if(_PT_OPENBLAS_CBLAS_H)
                    message(STATUS "BLAS: OpenBLAS — lib=${_PT_OPENBLAS_LIB} hdr=${_PT_OPENBLAS_HDR}/cblas.h")
                else()
                    message(STATUS "BLAS: OpenBLAS — lib=${_PT_OPENBLAS_LIB}, cblas.h нет или "
                                   "непригоден — объявления из TudaCblas.h")
                endif()
            else()
                string(REGEX MATCH "[^\n]*(error|undefined)[^\n]*" _PT_OPENBLAS_PROBE_ERR
                       "${_PT_OPENBLAS_PROBE_LOG}")
                message(WARNING "BLAS: OpenBLAS ${_PT_OPENBLAS_LIB} найдена, но cblas_sgemm/"
                                "sgemv/sdot/saxpy с ней не собираются (проба "
                                "cmake/cblas_link_probe.cpp): ${_PT_OPENBLAS_PROBE_ERR}")
                set(PT_USE_OPENBLAS OFF)
            endif()
        else()
            set(PT_USE_OPENBLAS OFF)
            message(STATUS "BLAS: OpenBLAS не найден — fallback TUDA 6x6 microkernel")
        endif()
    endif()

    # Итог выбора одной строкой (scripts/build-elbrus.sh показывает её после
    # configure): провайдер, библиотека и режим сборки.
    if(_PT_E2K_NATIVE)
        set(_PT_BLAS_MODE "нативная сборка")
    else()
        set(_PT_BLAS_MODE "кросс-сборка, хост ${CMAKE_HOST_SYSTEM_PROCESSOR}")
    endif()
    if(_PT_BLAS_PROVIDER STREQUAL "eml")
        message(STATUS "BLAS (e2k): EML — ${_PT_EML_LIB} (${_PT_BLAS_MODE})")
    elseif(_PT_BLAS_PROVIDER STREQUAL "openblas")
        if(_PT_OPENBLAS_CBLAS_H)
            set(_PT_BLAS_HDR_NOTE "cblas.h: ${_PT_OPENBLAS_HDR}")
        else()
            set(_PT_BLAS_HDR_NOTE "объявления TudaCblas.h")
        endif()
        message(STATUS "BLAS (e2k): OpenBLAS — ${_PT_OPENBLAS_LIB}, ${_PT_BLAS_HDR_NOTE} (${_PT_BLAS_MODE})")
    else()
        message(STATUS "BLAS (e2k): TUDA 6×6 микроядро — ни EML, ни OpenBLAS не выбраны, "
                       "причина в строках «BLAS:» выше (${_PT_BLAS_MODE})")
    endif()

    # NUMA support for multi-chip Elbrus (4-chip E8C2: 1840 GFLOPS with NUMA-aware GEMM)
    # libnuma enables per-node memory allocation and thread pinning.
    # Without NUMA: 4-chip E8C2 gets only 330 GFLOPS (worse than 1-chip 463 GFLOPS!)
    # With NUMA: 4× node-local parallel = 1840 GFLOPS (linear scaling)
    # (find выполняется ниже в общем блоке — для Эльбруса включаем PT_USE_NUMA define).
endif()

# ============================================================================
# Universal numa.h detection (для torch/io/numa_weight_replica.h —
# unguarded #include <numa.h> на машинах без libnuma-devel (E2S/4C) даёт
# catastrophic error #1696. LCC 1.26 не поддерживает __has_include, поэтому
# define выставляем через CMake find_path).
# ============================================================================
find_path(_PT_NUMA_H numa.h HINTS /usr/include /usr/local/include /opt/mcst/include)
if(_PT_NUMA_H)
    add_compile_definitions(PT_HAVE_NUMA_H)
    message(STATUS "libnuma headers: ${_PT_NUMA_H}/numa.h")
else()
    message(STATUS "libnuma headers not found — NUMA-replica disabled at compile-time")
endif()

# ============================================================================
# Universal libnuma detection (Linux only) — c10/util/ThreadPool.h использует
# numa_available()/numa_node_of_cpu() через __has_include(<numa.h>). Если
# libnuma-dev установлен — header подхватывается и линкер требует libnuma.
# Так что линкуем всегда когда нашли — на любой Linux-платформе, не только
# Эльбрусе. Без этого Linux-сборка с libnuma-dev падает на link stage.
# ============================================================================
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_library(NUMA_LIB numa)
    if(NUMA_LIB)
        message(STATUS "libnuma found: ${NUMA_LIB} — linking aten_cpu against it")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
            add_compile_definitions(PT_USE_NUMA)
        endif()
    else()
        message(STATUS "libnuma not found — single-node fallback (PT_CORES_PER_NODE для эмуляции)")
    endif()
endif()

# ============================================================================
# OpenMP
# ============================================================================

# Auto-enable OpenMP on Elbrus (multi-core, critical for performance).
# 32 cores на 4-чиповом 8C2, 8 cores на однопроцессорном 8C/8СВ — без хардкода.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
    if(NOT PT_USE_OPENMP)
        message(STATUS "Elbrus detected -- auto-enabling OpenMP for multi-core parallelism")
        set(PT_USE_OPENMP ON)
    endif()
endif()

if(PT_USE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
        # На E2K ВСЁ РАВНО добавляем -fopenmp к global link flags:
        # find_package иногда находит OpenMP но возвращает пустой imported
        # target (LCC 1.26 на 4C/E2S), и тогда executables линкуются без
        # -fopenmp → undefined `__omp_library_init` etc.
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fopenmp")
            set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fopenmp")
        endif()
    else()
        # On Elbrus/LCC, OpenMP may not be detected by find_package but -fopenmp works
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
            message(STATUS "OpenMP: Using -fopenmp directly for Elbrus LCC")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fopenmp")
            set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fopenmp")
            set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fopenmp")
        else()
            message(WARNING "OpenMP not found, disabling")
            set(PT_USE_OPENMP OFF)
        endif()
    endif()
endif()

# ============================================================================
# CUDA
# ============================================================================

if(PT_USE_CUDA)
    # 75 = Turing (RTX 20xx, T4), 80 = Ampere (A100), 86 = Ampere (RTX 30xx), 89 = Ada (RTX 40xx).
    # Newer cards run the PTX of the last entry. Must precede enable_language(), which fills in the
    # compiler default; -DCMAKE_CUDA_ARCHITECTURES=75 (or "native") builds for one card, 4x faster.
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "CUDA found: ${CUDAToolkit_VERSION}")

    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # CUDA compiler flags — aggressive optimization for inference
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --use_fast_math -Xptxas -O3")

    # NOTE: --default-stream per-thread tested but was 30% slower (35 vs 50 tok/s).
    # Keeping explicit blocking stream + CUDA Graph capture instead.

    # Host compiler flags for CUDA (pass MSVC flags through -Xcompiler)
    if(MSVC)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/W3,/WX-")
    endif()

    # Add CUDA include directories
    include_directories(${CUDAToolkit_INCLUDE_DIRS})

    # ======================================================================
    # cuDNN (optional but recommended for high-performance convolutions)
    # ======================================================================
    option(PT_USE_CUDNN "Enable cuDNN support" ON)

    if(PT_USE_CUDNN)
        # Add cmake module path for FindcuDNN
        list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)

        find_package(cuDNN)

        if(cuDNN_FOUND)
            message(STATUS "cuDNN found: ${cuDNN_VERSION}")
            add_compile_definitions(PT_USE_CUDNN)
            include_directories(${cuDNN_INCLUDE_DIRS})
        else()
            message(WARNING "cuDNN not found, disabling cuDNN support")
            set(PT_USE_CUDNN OFF)
        endif()
    endif()
endif()

# ============================================================================
# ROCm / HIP (AMD GPUs)
# ============================================================================
# Strategy: one CUDA source tree. At configure time we invoke
# scripts/hipify.sh to translate aten/src/ATen/cuda/*.{cu,h} into
# ${CMAKE_BINARY_DIR}/hipified/... and compile those with hipcc. The
# checked-in HIPCompat.h catches tokens hipify misses.
#
# Users pass -DCMAKE_CXX_COMPILER=hipcc on the cmake line (see docs/ROCM.md).
# ============================================================================

if(PT_USE_ROCM)
    message(STATUS "ROCm/HIP backend: ENABLED")

    if(NOT DEFINED ROCM_PATH)
        if(DEFINED ENV{ROCM_PATH})
            set(ROCM_PATH $ENV{ROCM_PATH})
        else()
            set(ROCM_PATH "/opt/rocm")
        endif()
    endif()
    message(STATUS "  ROCM_PATH: ${ROCM_PATH}")

    list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}" "${ROCM_PATH}/lib/cmake")

    # HIP as a first-class CMake language (requires CMake 3.21+). hipcc
    # drives compilation; *.cu files are dispatched through it.
    enable_language(HIP)

    set(CMAKE_HIP_STANDARD 17)
    set(CMAKE_HIP_STANDARD_REQUIRED ON)

    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES
            gfx906   # MI50 / Radeon VII
            gfx908   # MI100
            gfx90a   # MI210 / MI250
            gfx1030  # RX 6800/6900 (RDNA2)
            gfx1100  # RX 7900 XTX (RDNA3)
            gfx1101) # RX 7800/7700 (RDNA3)
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
    message(STATUS "  HIP archs: ${CMAKE_HIP_ARCHITECTURES}")

    find_package(hip REQUIRED)
    find_package(rocblas REQUIRED)
    find_package(miopen QUIET)  # cuDNN analogue — optional
    if(miopen_FOUND)
        message(STATUS "  MIOpen: FOUND")
    else()
        message(STATUS "  MIOpen: not found (convolution path disabled)")
    endif()

    # Translate CUDA sources at configure time.
    set(PT_HIP_SRC_DIR "${CMAKE_SOURCE_DIR}/aten/src/ATen/cuda")
    set(PT_HIP_OUT_DIR "${CMAKE_BINARY_DIR}/hipified/aten/src/ATen/cuda")

    message(STATUS "  Running hipify: ${PT_HIP_SRC_DIR} -> ${PT_HIP_OUT_DIR}")
    execute_process(
        COMMAND bash "${CMAKE_SOURCE_DIR}/scripts/hipify.sh"
                     "${PT_HIP_SRC_DIR}" "${PT_HIP_OUT_DIR}"
        RESULT_VARIABLE _hipify_rc
        OUTPUT_VARIABLE _hipify_out
        ERROR_VARIABLE  _hipify_err)
    if(NOT _hipify_rc EQUAL 0)
        message(FATAL_ERROR "hipify.sh failed (rc=${_hipify_rc}):\n"
                            "stdout: ${_hipify_out}\n"
                            "stderr: ${_hipify_err}")
    endif()
    message(STATUS "  hipify: OK")

    include_directories("${CMAKE_BINARY_DIR}/hipified" "${ROCM_PATH}/include")
    add_compile_definitions(PT_USE_ROCM __HIP_PLATFORM_AMD__)
endif()

# ============================================================================
# Include Directories
# ============================================================================

include_directories(${CMAKE_SOURCE_DIR})

# ============================================================================
# c10 Library (Core)
# ============================================================================

set(C10_SOURCES
    c10/core/Allocator.cpp
    c10/core/Device.cpp
    c10/core/TensorImpl.cpp
    c10/util/Exception.cpp
    c10/util/CpuCheck.cpp
)
if(PT_USE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|x86")
    set_source_files_properties(c10/util/CpuCheck.cpp PROPERTIES COMPILE_DEFINITIONS PT_REQUIRES_AVX2)
    if(NOT MSVC)
        set_source_files_properties(c10/util/CpuCheck.cpp PROPERTIES COMPILE_OPTIONS "-mno-avx2;-mno-fma;-mno-avx")
    endif()
endif()

# Check if source files exist, if not create dummy ones
foreach(src ${C10_SOURCES})
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/${src})
        # Get directory
        get_filename_component(src_dir ${src} DIRECTORY)
        file(MAKE_DIRECTORY ${CMAKE_SOURCE_DIR}/${src_dir})

        # Create stub file
        file(WRITE ${CMAKE_SOURCE_DIR}/${src}
            "// Auto-generated stub\n#include \"${src_dir}/../${src_dir}.h\"\n"
        )
    endif()
endforeach()

set(C10_HEADERS
    c10/macros/Macros.h
    c10/core/ScalarType.h
    c10/core/Device.h
    c10/core/Allocator.h
    c10/core/Storage.h
    c10/core/TensorImpl.h
    c10/util/Exception.h
)

if(PT_BUILD_SHARED_LIBS)
    add_library(c10 SHARED ${C10_SOURCES})
else()
    add_library(c10 STATIC ${C10_SOURCES})
endif()

target_include_directories(c10 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

if(PT_USE_OPENMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(c10 PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

# ============================================================================
# ATen Library (Tensor Operations)
# ============================================================================

set(ATEN_HEADERS
    aten/src/ATen/ATen.h
    aten/src/ATen/core/Tensor.h
    aten/src/ATen/core/TensorFactory.h
    aten/src/ATen/native/cpu/MathOps.h
    aten/src/ATen/native/cpu/ReduceOps.h
    aten/src/ATen/native/cpu/LinearAlgebra.h
    aten/src/ATen/native/cpu/Einsum.h
    aten/src/ATen/native/cpu/ShapeOps.h
    aten/src/ATen/native/cpu/IndexOps.h
)

# CUDA sources for ATen
if(PT_USE_CUDA)
    set(ATEN_CUDA_SOURCES
        aten/src/ATen/cuda/CUDAKernels.cu
        aten/src/ATen/cuda/CUDAIndexing.cu
        aten/src/ATen/cuda/FP16Kernels.cu
        aten/src/ATen/cuda/CUDAReduce.cu
        aten/src/ATen/cuda/CUDABlas.cu
        aten/src/ATen/cuda/CUDAConv.cu
        aten/src/ATen/cuda/CUDAInference.cu
        aten/src/ATen/cuda/FlashDecoding.cu
        aten/src/ATen/cuda/CUDAQuantGemv.cu
        aten/src/ATen/cuda/BatchDecode.cu
        aten/src/ATen/cuda/FlashAttention.cu
        # CRITICAL: CUDAAllocator singleton must be in a .cpp file (not header)
        # to avoid DLL boundary issues on Windows. Each DLL must use the SAME
        # allocator instance, otherwise heap corruption occurs.
        c10/cuda/CUDAAllocator.cpp
    )

    set(ATEN_CUDA_HEADERS
        aten/src/ATen/cuda/CUDAOps.h
    )

    # Build CUDA library as SHARED to properly export CUDACachingAllocator singleton
    # CRITICAL: Must be SHARED (DLL) to ensure single allocator instance across all code!
    if(PT_BUILD_SHARED_LIBS)
        add_library(aten_cuda SHARED ${ATEN_CUDA_SOURCES})
        # Define ATEN_CUDA_EXPORTS so ATEN_CUDA_API exports symbols (dllexport)
        # When other targets include CUDAOps.h, ATEN_CUDA_EXPORTS is NOT defined,
        # so ATEN_CUDA_API becomes dllimport - correct behavior!
        target_compile_definitions(aten_cuda PRIVATE ATEN_CUDA_EXPORTS PT_BUILD_SHARED_LIBS)
    else()
        add_library(aten_cuda STATIC ${ATEN_CUDA_SOURCES})
    endif()

    target_include_directories(aten_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
    )

    target_link_libraries(aten_cuda PUBLIC
        c10
        CUDA::cudart
        CUDA::cublas
    )
    # Батчевый декод GGUF (BatchDecode.cu, WMMA) — только в сборке CUDA, не ROCm.
    target_compile_definitions(aten_cuda PUBLIC PT_BATCH_DECODE)

    # Link cuDNN if available
    if(PT_USE_CUDNN AND cuDNN_FOUND)
        target_link_libraries(aten_cuda PUBLIC ${cuDNN_LIBRARIES})
        target_compile_definitions(aten_cuda PUBLIC PT_USE_CUDNN)
    endif()

    set_target_properties(aten_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        POSITION_INDEPENDENT_CODE ON
    )
    # nvcc does not reliably forward __declspec(dllexport) to host-side
    # functions defined in .cu files, so ATEN_CUDA_API on the launch_* defs
    # does not end up as /EXPORT in the resulting object and they are missing
    # from the final DLL. Fix: inject an explicit module-definition file that
    # names the host launchers we need cross-DLL. This is narrower (and
    # safer) than WINDOWS_EXPORT_ALL_SYMBOLS, which also re-exports every RTTI
    # / std:: template symbol and produces ODR conflicts with c10.dll.
    if(MSVC AND PT_USE_CUDA AND PT_BUILD_SHARED_LIBS)
        target_sources(aten_cuda PRIVATE
            ${CMAKE_SOURCE_DIR}/aten/src/ATen/cuda/aten_cuda_exports.def)
    endif()
endif()

# ROCm/HIP path: build aten_cuda from the hipified sources under
# ${CMAKE_BINARY_DIR}/hipified/. The filename stays "aten_cuda" so the rest
# of the build graph (INTERFACE links, Python bindings) is untouched.
if(PT_USE_ROCM)
    set(_HIPIFIED_DIR "${CMAKE_BINARY_DIR}/hipified/aten/src/ATen/cuda")
    set(ATEN_HIP_SOURCES
        ${_HIPIFIED_DIR}/CUDAKernels.cu
        ${_HIPIFIED_DIR}/CUDAReduce.cu
        ${_HIPIFIED_DIR}/CUDABlas.cu
        ${_HIPIFIED_DIR}/CUDAConv.cu
        ${_HIPIFIED_DIR}/CUDAInference.cu
        ${_HIPIFIED_DIR}/FlashDecoding.cu
        ${_HIPIFIED_DIR}/CUDAQuantGemv.cu
        ${_HIPIFIED_DIR}/FlashAttention.cu
        # Allocator stays in the original tree — it's pure host C++ and the
        # DLL-singleton constraint is identical for ROCm on Linux.
        c10/cuda/CUDAAllocator.cpp
    )
    # Only pull in FP16Kernels.cu if the CUDA tree shipped it (some branches do).
    if(EXISTS "${_HIPIFIED_DIR}/FP16Kernels.cu")
        list(APPEND ATEN_HIP_SOURCES ${_HIPIFIED_DIR}/FP16Kernels.cu)
    endif()

    # Mark .cu files as HIP language so CMake dispatches hipcc instead of nvcc.
    foreach(_src ${ATEN_HIP_SOURCES})
        if(_src MATCHES "\\.cu$")
            set_source_files_properties(${_src} PROPERTIES LANGUAGE HIP)
        endif()
    endforeach()

    if(PT_BUILD_SHARED_LIBS)
        add_library(aten_cuda SHARED ${ATEN_HIP_SOURCES})
        target_compile_definitions(aten_cuda PRIVATE ATEN_CUDA_EXPORTS PT_BUILD_SHARED_LIBS)
    else()
        add_library(aten_cuda STATIC ${ATEN_HIP_SOURCES})
    endif()

    target_include_directories(aten_cuda PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/hipified>
        $<INSTALL_INTERFACE:include>
    )

    target_link_libraries(aten_cuda PUBLIC c10 hip::host roc::rocblas)
    if(miopen_FOUND)
        target_link_libraries(aten_cuda PUBLIC MIOpen)
        target_compile_definitions(aten_cuda PUBLIC PT_USE_MIOPEN)
    endif()

    target_compile_definitions(aten_cuda PUBLIC PT_USE_ROCM __HIP_PLATFORM_AMD__)

    set_target_properties(aten_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

# ATen CPU: compiled hot-path inner loops for LTO optimization on Elbrus.
# Previously INTERFACE (header-only), now STATIC with hot_loops.cpp.
# This lets LCC schedule VLIW bundles across mm/add/relu/reduce inner loops.
set(ATEN_CPU_SOURCES
    aten/src/ATen/native/cpu/hot_loops.cpp
)

# Bodies of the tensor operations, compiled once instead of in every program (see
# aten/src/ATen/OpsApi.h). Backend builds keep them inline: the operations call into the backend
# library and the backend library calls the operations.
if(PT_USE_CUDA OR PT_USE_ROCM OR PT_USE_NMCARD OR PT_USE_NMQUAD OR PT_USE_LINQ OR PT_USE_MPS)
    set(_PT_PREBUILT_OPS_DEFAULT OFF)
else()
    set(_PT_PREBUILT_OPS_DEFAULT ON)
endif()
option(PT_PREBUILT_OPS "Compile tensor operations once, into aten_cpu" ${_PT_PREBUILT_OPS_DEFAULT})
if(PT_PREBUILT_OPS)
    list(APPEND ATEN_CPU_SOURCES
        aten/src/ATen/ATen.cpp
        aten/src/ATen/core/TensorFactory.cpp
        aten/src/ATen/native/Attention.cpp
        aten/src/ATen/native/cpu/MathOps.cpp
        aten/src/ATen/native/cpu/MathArithmetic.cpp
        aten/src/ATen/native/cpu/MathCompare.cpp
        aten/src/ATen/native/cpu/ReduceOps.cpp
        aten/src/ATen/native/cpu/ShapeOps.cpp
        aten/src/ATen/native/cpu/IndexOps.cpp
        aten/src/ATen/native/cpu/LinearAlgebra.cpp
        aten/src/ATen/native/cpu/FFTOps.cpp
        aten/src/ATen/native/cpu/Einsum.cpp
        aten/src/ATen/native/cpu/OpsExpansion.cpp
        aten/src/ATen/native/cpu/FastOps.cpp
        torch/csrc/autograd/autograd.cpp
        torch/csrc/autograd/engine.cpp
        torch/csrc/autograd/functions/grad_ops.cpp
    )
endif()

# grad_mode.cpp belongs here too: the operations above read GradMode.
add_library(aten_cpu STATIC ${ATEN_CPU_SOURCES} torch/csrc/autograd/grad_mode.cpp)
if(PT_PREBUILT_OPS)
    target_compile_definitions(aten_cpu PUBLIC PT_PREBUILT_OPS=1)
endif()

target_include_directories(aten_cpu PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(aten_cpu PUBLIC c10)

# On Elbrus: link EML BLAS for optimized SGEMM
# STRATEGY (2026-04-06): libeml_mt gives 245 GFLOPS/node vs 50 ST.
#   libeml_mt from pthreads = SIGILL. From main thread (numactl) = OK.
#   So: link libeml_mt, disable NUMA pthread pool at runtime (PT_NO_NUMA_POOL=1),
#   run 4 processes with numactl --cpunodebind=N --membind=N.
# FALLBACK: PT_NO_NUMA_POOL unset → uses libeml ST pthread pool (180 GFLOPS).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
    # Fast math only for the loops: the operations compare with NaN and infinity.
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/aten/src/ATen/native/cpu/hot_loops.cpp
        PROPERTIES COMPILE_OPTIONS "-ffast-math")
    target_compile_options(aten_cpu PRIVATE -O3 -D_GNU_SOURCE)
    target_link_libraries(aten_cpu PUBLIC pthread)

    # E2K intrinsic auto-detect — выставляет PT_HAVE_* defines на target
    # на основе try_compile с current -march. См. cmake/E2KIntrinsicChecks.cmake.
    pt_detect_e2k_intrinsics()
    pt_apply_e2k_intrinsic_defines(aten_cpu)

    if(_PT_BLAS_PROVIDER STREQUAL "eml")
        # Ровно та библиотека, что прошла runtime-пробу (не просто -leml_mt).
        target_link_libraries(aten_cpu PUBLIC ${_PT_EML_LIB})

        # EML headers ищем явно — на Альт/новых сборках LCC не подтягивает
        # /opt/mcst/eml/include автоматически, и компиляция падает на
        # `#include <eml/cblas.h>` (catastrophic error #1696).
        find_path(EML_INCLUDE_DIR eml/cblas.h
            HINTS
                /opt/mcst/eml/include
                /usr/include
                /usr/local/include
                /opt/eml/include
            PATH_SUFFIXES include
        )
        if(EML_INCLUDE_DIR)
            message(STATUS "  EML headers: ${EML_INCLUDE_DIR}")
            target_include_directories(aten_cpu PUBLIC ${EML_INCLUDE_DIR})
        else()
            message(WARNING "  EML headers (eml/cblas.h) not found — установи "
                            "пакет eml-devel (Альт/Astra) или проверь "
                            "/opt/mcst/eml/include. Альтернатива: "
                            "-DPT_USE_EML_BLAS=OFF (fallback на TUDA 6×6 микроядро).")
        endif()
    elseif(_PT_BLAS_PROVIDER STREQUAL "openblas")
        # OpenBLAS fallback. На E16C libopenblas-0.3.27-alt1.e2kv6 нативно
        # собран под v6 — единственный рабочий cblas_sgemm provider там.
        target_link_libraries(aten_cpu PUBLIC ${_PT_OPENBLAS_LIB})
        # cblas.h OpenBLAS — только если проба выше его приняла; иначе
        # объявления из TudaCblas.h.
        if(_PT_OPENBLAS_CBLAS_H)
            target_include_directories(aten_cpu PUBLIC ${_PT_OPENBLAS_HDR})
            target_compile_definitions(aten_cpu PUBLIC PT_OPENBLAS_CBLAS_H)
        endif()
        # OpenBLAS API совместим с EML (тот же cblas_*). Переиспользуем
        # PT_USE_EML_BLAS define чтобы НЕ дублировать каждый #if в hot_loops.
        # PT_USE_OPENBLAS_BLAS — маркер провайдера для TudaCblas.h (свой путь
        # к объявлениям, без MT_CBLAS_DEFS и без EML-заголовков).
        target_compile_definitions(aten_cpu PUBLIC PT_USE_EML_BLAS PT_USE_OPENBLAS_BLAS)
        message(STATUS "  BLAS provider: OpenBLAS (link=${_PT_OPENBLAS_LIB})")
    else()
        # На e2k сериальный TUDA-фолбэк = катастрофа производительности
        # (реальный случай 2026-07-23: тренировка PIR шла 14× медленнее из-за
        # закэшированной неудачной try_run пробы EML). Орём WARNING, не STATUS.
        # Проба EML теперь запускается при каждом configure (без кэша итога).
        message(WARNING "BLAS provider: TUDA 6×6 микроядро — СЕРИАЛЬНЫЙ фолбэк, "
                        "~10-25× медленнее EML на GEMM! Почему EML/OpenBLAS не "
                        "выбраны — строки «BLAS:» выше. Если EML точно рабочий: "
                        "-DPT_EML_RUNTIME_OK=ON. "
                        "После сборки проверь: ldd <бинарник> | grep eml. "
                        "Подробно: docs/BUILD_ELBRUS.md.")
    endif()

endif()

# Universal libnuma linking — c10/util/ThreadPool.h использует numa_*
# через __has_include guard, так что линкуем aten_cpu против libnuma на
# ВСЕХ Linux-платформах если найдён. Иначе Linux x86 c libnuma-dev падает
# на link stage (undefined reference to numa_available).
if(NUMA_LIB)
    target_link_libraries(aten_cpu PUBLIC ${NUMA_LIB})
endif()

# On x86: try to find system BLAS (MKL, OpenBLAS) for optimized GEMM
# MKL gives ~2-3x speedup over our AVX2 GEMM on Intel CPUs (cache tuning)
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
    find_package(BLAS)
    if(BLAS_FOUND)
        message(STATUS "System BLAS found: ${BLAS_LIBRARIES}")
        target_link_libraries(aten_cpu PUBLIC ${BLAS_LIBRARIES})
        target_compile_definitions(aten_cpu PUBLIC PT_USE_SYSTEM_BLAS)
        # Try to find cblas.h header
        find_path(CBLAS_INCLUDE_DIR cblas.h
            HINTS
                ENV MKLROOT
                ENV OpenBLAS_HOME
                ENV BLAS_HOME
            PATH_SUFFIXES include include/mkl include/openblas
        )
        if(CBLAS_INCLUDE_DIR)
            message(STATUS "  cblas.h found at: ${CBLAS_INCLUDE_DIR}")
            target_include_directories(aten_cpu PUBLIC ${CBLAS_INCLUDE_DIR})
        endif()
    else()
        message(STATUS "System BLAS not found — using built-in AVX2 GEMM")
    endif()
endif()

if(PT_USE_OPENMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(aten_cpu PUBLIC OpenMP::OpenMP_CXX)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
        # LCC: -fopenmp already set globally via CMAKE_CXX_FLAGS
        target_compile_options(aten_cpu PRIVATE -fopenmp)
    endif()
endif()

set_target_properties(aten_cpu PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# ATen umbrella library: headers + compiled CPU ops + optional backends
add_library(aten INTERFACE)

target_include_directories(aten INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(aten INTERFACE c10 aten_cpu)

if(PT_USE_CUDA)
    target_link_libraries(aten INTERFACE aten_cuda)
    target_compile_definitions(aten INTERFACE PT_USE_CUDA)
endif()

if(PT_USE_ROCM)
    # aten_cuda is built from hipified sources; code that guards on
    # PT_USE_CUDA sees it too so callers don't have to ifdef twice.
    target_link_libraries(aten INTERFACE aten_cuda)
    target_compile_definitions(aten INTERFACE PT_USE_CUDA PT_USE_ROCM)
endif()

# ============================================================================
# NM Card Mini Backend (Emulator + Hardware)
# ============================================================================

if(PT_USE_NMCARD)
    set(NMCARD_SOURCES
        c10/nmcard/NMCardAllocator.cpp
        aten/src/ATen/nmcard/NMCardEmulator.cpp
        aten/src/ATen/nmcard/NMCardHardware.cpp
    )

    if(PT_BUILD_SHARED_LIBS)
        add_library(aten_nmcard SHARED ${NMCARD_SOURCES})
        target_compile_definitions(aten_nmcard PRIVATE ATEN_NMCARD_EXPORTS PT_BUILD_SHARED_LIBS)
    else()
        add_library(aten_nmcard STATIC ${NMCARD_SOURCES})
    endif()

    target_include_directories(aten_nmcard PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )
    target_link_libraries(aten_nmcard PUBLIC c10)

    set_target_properties(aten_nmcard PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    target_link_libraries(aten INTERFACE aten_nmcard)
    target_compile_definitions(aten INTERFACE PT_USE_NMCARD)
endif()

if(PT_USE_NMQUAD)
    # NM QUAD backend — links against libnm_quad_load.so (real hardware)
    target_compile_definitions(aten_cpu PUBLIC PT_USE_NMQUAD)
    target_compile_definitions(c10 PUBLIC PT_USE_NMQUAD)
    # The driver library comes with the board; there is no emulator to fall back to.
    find_library(NMQUAD_DRIVER nm_quad_load HINTS "${NMQUAD_SDK}/lib" "$ENV{NMQUAD_SDK}/lib" "${NMQUAD_SDK}")
    if(NOT NMQUAD_DRIVER)
        message(FATAL_ERROR "PT_USE_NMQUAD=ON needs the board driver libnm_quad_load, which was not found. "
                            "Give its place with -DNMQUAD_SDK=<dir> or -DNMQUAD_DRIVER=<file>.")
    endif()
    target_link_libraries(aten_cpu PUBLIC "${NMQUAD_DRIVER}")
endif()

# ============================================================================
# LinQ H1M Backend (Emulator)
# ============================================================================

if(PT_USE_LINQ)
    set(LINQ_SOURCES
        c10/linq/LinQAllocator.cpp
    )

    if(PT_BUILD_SHARED_LIBS)
        add_library(aten_linq SHARED ${LINQ_SOURCES})
        target_compile_definitions(aten_linq PRIVATE BUILDING_ATEN_LINQ PT_BUILD_SHARED_LIBS)
    else()
        add_library(aten_linq STATIC ${LINQ_SOURCES})
        target_compile_definitions(aten_linq PRIVATE BUILDING_ATEN_LINQ)
    endif()

    target_include_directories(aten_linq PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )
    target_link_libraries(aten_linq PUBLIC c10)

    set_target_properties(aten_linq PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    target_link_libraries(aten INTERFACE aten_linq)
    target_compile_definitions(aten INTERFACE PT_USE_LINQ)
endif()

# ============================================================================
# MPS Backend (Apple Metal Performance Shaders — Apple platforms only)
# ============================================================================
# Enable via -DPT_USE_MPS=ON on macOS. CMake links Metal, MPS and MPSGraph
# frameworks. If anyone toggles this on a non-Apple host, we fall back to
# the error-only stubs (the .mm files compile the `#else` branch), so it
# won't break the build but won't actually do anything either.

if(PT_USE_MPS)
    if(NOT APPLE)
        message(WARNING "PT_USE_MPS=ON but CMAKE_HOST_SYSTEM is not Apple. "
                        "MPS stubs will throw at runtime. Set OFF on Elbrus/Linux/Windows.")
    endif()

    # Objective-C++ sources. Safe to list on non-Apple hosts: CMake marks
    # them as OBJCXX, and the #if-guards inside make them no-ops.
    set(MPS_SOURCES
        c10/mps/MPSAllocator.mm
        aten/src/ATen/mps/MPSDevice.mm
        aten/src/ATen/mps/MPSKernels.mm
    )

    if(APPLE)
        enable_language(OBJCXX)
        set_source_files_properties(${MPS_SOURCES} PROPERTIES
            COMPILE_FLAGS "-fobjc-arc")
    endif()

    if(PT_BUILD_SHARED_LIBS)
        add_library(aten_mps SHARED ${MPS_SOURCES})
        target_compile_definitions(aten_mps PRIVATE ATEN_MPS_EXPORTS PT_BUILD_SHARED_LIBS)
    else()
        add_library(aten_mps STATIC ${MPS_SOURCES})
    endif()

    target_include_directories(aten_mps PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )
    target_compile_definitions(aten_mps PUBLIC PT_USE_MPS)
    target_link_libraries(aten_mps PUBLIC c10)

    if(APPLE)
        # Link against the actual Metal frameworks only when we're on Apple.
        find_library(METAL_FRAMEWORK   Metal   REQUIRED)
        find_library(MPS_FRAMEWORK     MetalPerformanceShaders REQUIRED)
        find_library(MPSGRAPH_FRAMEWORK MetalPerformanceShadersGraph REQUIRED)
        find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
        target_link_libraries(aten_mps PUBLIC
            ${METAL_FRAMEWORK}
            ${MPS_FRAMEWORK}
            ${MPSGRAPH_FRAMEWORK}
            ${FOUNDATION_FRAMEWORK}
        )
    endif()

    set_target_properties(aten_mps PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )

    target_link_libraries(aten INTERFACE aten_mps)
    target_compile_definitions(aten INTERFACE PT_USE_MPS)
endif()

if(PT_USE_OPENMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(aten INTERFACE OpenMP::OpenMP_CXX)
    endif()
    # On Elbrus without find_package: -fopenmp is already in CMAKE_CXX_FLAGS globally
endif()

# ============================================================================
# Torch Autograd Library
# ============================================================================

set(AUTOGRAD_HEADERS
    torch/csrc/autograd/autograd.h
    torch/csrc/autograd/edge.h
    torch/csrc/autograd/node.h
    torch/csrc/autograd/autograd_meta.h
    torch/csrc/autograd/engine.h
    torch/csrc/autograd/functions/MathBackward.h
    torch/csrc/autograd/functions/ReduceBackward.h
    torch/csrc/autograd/functions/LinearAlgebraBackward.h
    torch/csrc/autograd/functions/ShapeBackward.h
)

# Autograd library (grad_mode.cpp provides DLL-safe singleton for GradMode)
# Also hosts torch::distributed (TCP-socket DDP) — header-only on Windows,
# real POSIX implementation on Elbrus/Linux.
add_library(torch_autograd STATIC
    torch/distributed/ddp.cpp
)

target_include_directories(torch_autograd PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(torch_autograd PUBLIC aten)

# DDP needs sockets. On Windows we link Ws2_32 via #pragma comment; on POSIX
# nothing extra is required (libc provides socket(), close()).
if(NOT WIN32)
    target_link_libraries(torch_autograd PUBLIC pthread)
endif()

# ============================================================================
# Torch NN Library (Neural Network Modules)
# ============================================================================

set(NN_HEADERS
    torch/nn/parameter.h
    torch/nn/module.h
    torch/nn/init.h
    torch/nn/nn.h
    torch/nn/functional.h
    torch/nn/modules/container.h
    torch/nn/modules/linear.h
    torch/nn/modules/activation.h
    torch/nn/modules/conv.h
    torch/nn/modules/pooling.h
    torch/nn/modules/normalization.h
    torch/nn/modules/dropout.h
    torch/nn/modules/sparse.h
    torch/nn/modules/loss.h
    torch/nn/parallel/tensor_parallel.h
    torch/nn/parallel/pipeline.h
)

# NN is header-only for now, create interface library
add_library(torch_nn INTERFACE)

target_include_directories(torch_nn INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(torch_nn INTERFACE torch_autograd)

# ============================================================================
# Torch Optim Library (Optimizers)
# ============================================================================

set(OPTIM_HEADERS
    torch/optim/optimizer.h
    torch/optim/sgd.h
    torch/optim/adam.h
    torch/optim/adamw.h
    torch/optim/rmsprop.h
    torch/optim/lr_scheduler.h
    torch/optim/optim.h
    # New optimizers added 2026-04-19
    torch/optim/lion.h
    torch/optim/sophia.h
    torch/optim/lamb.h
    torch/optim/adafactor.h
    torch/optim/nadam.h
    torch/optim/radam.h
    torch/optim/adagrad.h
    torch/optim/adamax.h
    torch/optim/asgd.h
    torch/optim/lbfgs.h
)

# Optim is header-only for now, create interface library
add_library(torch_optim INTERFACE)

target_include_directories(torch_optim INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(torch_optim INTERFACE torch_nn)

# ============================================================================
# Torch Data Library (DataLoader)
# ============================================================================

set(DATA_HEADERS
    torch/data/dataset.h
    torch/data/sampler.h
    torch/data/dataloader.h
    torch/data/data.h
    torch/data/distributed_sampler.h
)

# Data is header-only for now, create interface library
add_library(torch_data INTERFACE)

target_include_directories(torch_data INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(torch_data INTERFACE torch_optim)

# ============================================================================
# Torch Extras — header-only modules added 2026-04-19.
# ONNX, JIT, Mobile, MLIR, Vision, Trainer, NN-parallel, Quantization, Distributed,
# Forward-AD, vmap. Each is an INTERFACE library so IDEs see the headers and
# install targets export them.
# ============================================================================

set(TORCH_EXTRAS_HEADERS
    # ONNX export
    torch/onnx/export.h
    # JIT compile prototype
    torch/jit/compile.h
    torch/jit/codegen_cpp.h
    # Mobile serialization (ExecuTorch-like)
    torch/mobile/executor.h
    # MLIR text export
    torch/mlir/export.h
    # Vision (torchvision-compatible)
    torch/vision/vision.h
    torch/vision/transforms.h
    torch/vision/models.h
    # Text (torchtext-compatible)
    torch/text/text.h
    torch/text/vocab.h
    torch/text/tokenizers.h
    # Audio (torchaudio-compatible)
    torch/audio/audio.h
    torch/audio/transforms.h
    torch/audio/functional.h
    # Lightning-style trainer
    torch/trainer/trainer.h
    # Quantization (INT8 QAT)
    torch/quantization/qat.h
    torch/quantization/observer.h
    torch/quantization/quantization.h
    torch/quantization/quantize.h
    torch/quantization/quant4.h
    # Distributed (TCP DDP, FSDP, cluster launcher, DeepSpeed-style)
    torch/distributed/ddp.h
    torch/distributed/fsdp.h
    torch/distributed/launcher.h
    torch/distributed/deepspeed.h
    torch/distributed/deepspeed_offload.h
    torch/distributed/pipeline_schedule.h
    torch/distributed/zero3.h
    # Forward-mode AD, vmap
    torch/autograd/forward_ad.h
    torch/autograd/vmap.h
    # LLM serving engine
    torch/serve/llm.h
)

add_library(torch_extras INTERFACE)

target_include_directories(torch_extras INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(torch_extras INTERFACE torch_data)

# ============================================================================
# Tests
# ============================================================================

if(PT_BUILD_TESTS)
    enable_testing()

    # Download and configure Google Test.
    # Закреплено на коммите (а не на подвижном теге): f8d7d77c… = тег v1.14.0.
    # Офлайн-сборка (Эльбрус/закрытый контур): -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=<путь
    # к распакованному googletest v1.14.0> — сеть тогда не нужна.
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/f8d7d77c06936315286eb55f8de22cd23c188571.tar.gz  # v1.14.0
        INACTIVITY_TIMEOUT 30
    )

    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    # googletest — зависимость тестов, не часть SDK: без этого `cmake --install`
    # ставил в префикс include/gtest, include/gmock, lib/libgtest*.a и
    # lib/cmake/GTest (аудит A01: staged install сборки с PT_BUILD_TESTS=ON).
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

    FetchContent_MakeAvailable(googletest)

    include(GoogleTest)
    # Регистрация gtest-кейсов в CTest. Имя кейса = "<исполняемый>.<Suite>.<Test>"
    # (TEST_PREFIX): CI выбирает сьюты по имени исполняемого файла
    # (ctest -R "^(c10_tests|...)([.]|_NOT_BUILT$)" --no-tests=error). Без префикса
    # имена были вида "ScalarTypeTest.ElementSize", regex CI не совпадал ни с одним
    # тестом, и ctest выходил с кодом 0 при нуле выполненных тестов (аудит R11).
    # Несобранный бинарь CMake регистрирует как "<исполняемый>_NOT_BUILT" — тот же
    # фильтр его ловит, и гейт краснеет.
    # Метка (одна на тест): core — обязательный CPU-гейт CI; cpu — прочие CPU-сьюты;
    # все CPU-тесты: ctest -L "^(core|cpu)$".
    function(pt_gtest_discover target label)
        gtest_discover_tests(${target}
            TEST_PREFIX "${target}."
            PROPERTIES LABELS "${label}")
    endfunction()

    # c10 Test executable
    add_executable(c10_tests
        test/cpp/test_scalar_type.cpp
        test/cpp/test_device.cpp
        test/cpp/test_allocator.cpp
        test/cpp/test_storage.cpp
        test/cpp/test_tensor_impl.cpp
        test/cpp/test_thread_pool.cpp
    )

    target_link_libraries(c10_tests
        PRIVATE
        c10
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(c10_tests core)

    # ATen Test executable.
    # test_tensor.cpp uses Tensor::add()/sub()/mul() which inline
    # GradMode::is_enabled() from grad_mode.h → linker needs torch_autograd
    # (where GradMode::get_enabled_ singleton lives). Without it the build
    # passes on Windows (DLL inlines) but fails on Linux/E2K with
    # "undefined reference to torch::autograd::GradMode::get_enabled_()".
    add_executable(aten_tests
        test/cpp/test_tensor.cpp
        test/cpp/test_cpu_gemm.cpp
    )

    target_link_libraries(aten_tests
        PRIVATE
        aten
        torch_autograd
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(aten_tests core)

    # Самопроверка объявлений CBLAS Эльбруса на не-E2K хосте: hot_loops.cpp в
    # конфигурациях провайдеров EML/OpenBLAS на заглушках заголовков. На самом
    # E2K проверка — настоящая сборка aten_cpu.
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus"
       AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_test(NAME e2k_blas_headers_selftest
            COMMAND ${CMAKE_COMMAND} -DCXX=${CMAKE_CXX_COMPILER} -DSRC=${CMAKE_SOURCE_DIR}
                    -P ${CMAKE_SOURCE_DIR}/cmake/tests/e2k_blas_headers_selftest.cmake)
        set_tests_properties(e2k_blas_headers_selftest PROPERTIES
            SKIP_REGULAR_EXPRESSION "SKIP:")
    endif()
    # Самопроверки сборки Эльбруса на подставных хостах/компиляторах/строках
    # lscpu и `lcc --version`: toolchain-файл (нативная/кросс-сборка, поиск
    # компилятора, -march) и выбор ISA в scripts/e2k_isa_detect.sh.
    # Нужны POSIX sh и bash.
    if(UNIX)
        add_test(NAME e2k_toolchain_selftest
            COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR}
                    -P ${CMAKE_SOURCE_DIR}/cmake/tests/e2k_toolchain_selftest.cmake)
        find_program(PT_BASH_EXECUTABLE bash)
        if(PT_BASH_EXECUTABLE)
            add_test(NAME e2k_isa_detect_selftest
                COMMAND ${PT_BASH_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/test_e2k_isa_detect.sh)
        endif()
    endif()

    # Autograd Test executable
    add_executable(autograd_tests
        test/cpp/test_autograd.cpp
    )

    target_link_libraries(autograd_tests
        PRIVATE
        torch_autograd
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(autograd_tests cpu)

    # NN Module Test executable (standalone, not using GTest)
    add_executable(nn_tests
        test/cpp/test_nn.cpp
    )

    target_link_libraries(nn_tests
        PRIVATE
        torch_nn
    )

    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(nn_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()

    add_test(NAME nn_tests COMMAND nn_tests)
    set_tests_properties(nn_tests PROPERTIES LABELS cpu)

    # Optimizer Test executable
    add_executable(optim_tests
        test/cpp/test_optim.cpp
    )

    target_link_libraries(optim_tests
        PRIVATE
        torch_optim
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(optim_tests cpu)

    # ParamGroup "inherit" values in a fast-math TU (E2K builds compile every
    # TU with LCC -ffast, a superset of -ffast-math).
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_executable(optimizer_fastmath_tests test/cpp/test_optimizers_fastmath.cpp)
        target_compile_options(optimizer_fastmath_tests PRIVATE -ffast-math)
        target_link_libraries(optimizer_fastmath_tests PRIVATE torch_optim GTest::gtest GTest::gtest_main)
        gtest_discover_tests(optimizer_fastmath_tests)
    endif()

    # Comprehensive Optimizer Tests (all 9 optimizers)
    add_executable(optimizer_tests
        test/cpp/test_optimizers.cpp
        test/cpp/test_amp.cpp
        test/cpp/test_amp_api.cpp
        test/cpp/test_amp_second_tu.cpp
    )

    target_link_libraries(optimizer_tests
        PRIVATE
        torch_optim
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(optimizer_tests core)

    # GradScaler inf/nan detection in a finite-math TU (E2K builds compile every
    # TU with LCC -ffast, a superset of -ffast-math).
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        add_executable(amp_fastmath_tests test/cpp/test_amp_fastmath.cpp)
        target_compile_options(amp_fastmath_tests PRIVATE -ffinite-math-only)
        target_link_libraries(amp_fastmath_tests PRIVATE torch_optim GTest::gtest GTest::gtest_main)
        gtest_discover_tests(amp_fastmath_tests)
    endif()

    # Data Loading Test executable
    add_executable(data_tests
        test/cpp/test_data.cpp
    )

    target_link_libraries(data_tests
        PRIVATE
        torch_data
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(data_tests cpu)

    # Comprehensive All-Ops Test.
    # Same GradMode singleton issue as aten_tests — Tensor API inlines
    # GradMode::is_enabled(), so torch_autograd is required at link time.
    add_executable(all_ops_tests
        test/cpp/test_all_ops.cpp
    )

    target_link_libraries(all_ops_tests
        PRIVATE
        aten
        torch_autograd
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(all_ops_tests cpu)

    # Auto-generated comprehensive op test suite (parameterized across
    # ops x shapes x layouts). Targets 5000+ gtest cases.
    # Gated behind PT_BUILD_GENERATED_TESTS (default OFF) — currently has linker
    # issues with GradMode singleton. Enable after linker fix is in.
    if(PT_BUILD_GENERATED_TESTS)
        add_executable(test_ops_generated
            test/cpp/test_ops_generated.cpp
            test/cpp/ops_spec.cpp
        )

        target_link_libraries(test_ops_generated
            PRIVATE
            aten
            torch_autograd
            GTest::gtest
            GTest::gtest_main
        )

        add_test(NAME test_ops_generated COMMAND test_ops_generated)
        set_tests_properties(test_ops_generated PROPERTIES LABELS generated)
    endif()

    # Comprehensive Autograd Test
    add_executable(autograd_full_tests
        test/cpp/test_autograd_full.cpp
    )

    target_link_libraries(autograd_full_tests
        PRIVATE
        torch_autograd
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(autograd_full_tests core)

    # NN Modules Test
    add_executable(nn_modules_tests
        test/cpp/test_nn_modules.cpp
    )

    target_link_libraries(nn_modules_tests
        PRIVATE
        torch_nn
        GTest::gtest
        GTest::gtest_main
    )

    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(nn_modules_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()

    pt_gtest_discover(nn_modules_tests cpu)

    # JIT / PromePile / ONNX / MLIR / mobile: compiled result == eager, or an error
    add_executable(elementary_tests
        test/cpp/test_elementary.cpp
    )
    target_link_libraries(elementary_tests
        PRIVATE
        torch_nn
        GTest::gtest
        GTest::gtest_main
        ${CMAKE_DL_LIBS}
    )
    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(elementary_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    pt_gtest_discover(elementary_tests cpu)

    add_executable(export_compile_tests
        test/cpp/test_export_compile.cpp
    )
    target_link_libraries(export_compile_tests
        PRIVATE
        torch_nn
        GTest::gtest
        GTest::gtest_main
        ${CMAKE_DL_LIBS}
    )
    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(export_compile_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    pt_gtest_discover(export_compile_tests cpu)

    # Attention / SDPA Test (forward + backward, bool/causal/additive masks, dropout)
    add_executable(attention_tests
        test/cpp/test_attention.cpp
    )
    target_link_libraries(attention_tests
        PRIVATE
        torch_autograd
        torch_nn
        GTest::gtest
        GTest::gtest_main
    )
    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(attention_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    pt_gtest_discover(attention_tests cpu)

    # NN Functional Test
    add_executable(nn_functional_tests
        test/cpp/test_nn_functional_full.cpp
    )

    target_link_libraries(nn_functional_tests
        PRIVATE
        torch_nn
        GTest::gtest
        GTest::gtest_main
    )

    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(nn_functional_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()

    pt_gtest_discover(nn_functional_tests cpu)

    # Edge Cases Test.
    # Same GradMode singleton issue as aten_tests — Tensor API inlines
    # GradMode::is_enabled(), so torch_autograd is required at link time.
    add_executable(edge_case_tests
        test/cpp/test_edge_cases.cpp
    )

    target_link_libraries(edge_case_tests
        PRIVATE
        aten
        torch_autograd
        GTest::gtest
        GTest::gtest_main
    )

    pt_gtest_discover(edge_case_tests cpu)

    # ------------------------------------------------------------------------
    # Standalone self-tests из tests/*.cpp (printf-проверки, код выхода != 0 при
    # провале). До аудита A01 их не собирал ни один сборщик (ни CMake, ни scripts/).
    # Имя в CTest: "standalone.test_<имя>", метка standalone. В обязательный
    # CPU-гейт CI (метка core) не входят — политика в tests/README.md.
    # tests/test_transformer_cuda_forward.cpp сюда НЕ входит: он CUDA-only (без
    # PT_USE_CUDA печатает "Skipping" и выходит 0 — на CPU-сборке это был бы ложный
    # PASS); собирается в examples/transformer и регистрируется там только при
    # PT_USE_CUDA (метка cuda).
    # ------------------------------------------------------------------------
    foreach(_pt_st audio autocast_wiring ddp_no_sync new_ops_2026_04_18
                   param_groups pipeline_parallel to_autograd)
        add_executable(test_${_pt_st} tests/test_${_pt_st}.cpp)
        target_link_libraries(test_${_pt_st} PRIVATE torch_extras)
        add_test(NAME standalone.test_${_pt_st} COMMAND test_${_pt_st})
        set_tests_properties(standalone.test_${_pt_st} PROPERTIES LABELS standalone)
    endforeach()

    # test/cpp без цели до аудита A01: gtest-сьют расширенных ops и self-test
    # in-process (многопоточного) distributed-API. Оба собираются и проходят на CPU.
    add_executable(ops_expansion_tests test/cpp/test_ops_expansion.cpp)
    target_link_libraries(ops_expansion_tests PRIVATE aten torch_autograd GTest::gtest GTest::gtest_main)
    pt_gtest_discover(ops_expansion_tests cpu)

    add_executable(distributed_tests test/cpp/test_distributed.cpp)
    target_link_libraries(distributed_tests PRIVATE torch_nn)
    add_test(NAME distributed_tests COMMAND distributed_tests)
    set_tests_properties(distributed_tests PROPERTIES LABELS cpu)
    # test/cpp/test_mps.cpp — только Apple (MPS), test/cpp/test_gguf_ddp.cpp — нужен
    # GGUF-файл модели; политика — tests/README.md.

    # Serialization / model-parser malformed-input regression tests (audit A11).
    # Uses the Tensor API (at::empty) -> needs torch_autograd for the GradMode
    # singleton, same as aten_tests / edge_case_tests.
    add_executable(parsers_malformed_tests
        test/cpp/test_parsers_malformed.cpp
    )
    target_link_libraries(parsers_malformed_tests
        PRIVATE
        aten
        torch_autograd
        GTest::gtest
        GTest::gtest_main
    )
    gtest_discover_tests(parsers_malformed_tests)

    # Quantization formats & kernels: GGML dequant vs independent reference,
    # CPU quantized GEMV / Q8 SoA4, torch/quantization (audit A12 regressions).
    add_executable(quant_format_tests
        test/cpp/test_quant_formats.cpp
    )
    target_link_libraries(quant_format_tests
        PRIVATE
        torch_autograd
        torch_nn
        GTest::gtest
        GTest::gtest_main
    )
    if(PT_USE_OPENMP AND OpenMP_CXX_FOUND)
        target_link_libraries(quant_format_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(quant_format_tests)

    # DDP (TCP-socket distributed) self-test — fork-based, POSIX only.
    add_executable(ddp_tests
        test/cpp/test_ddp.cpp
    )
    target_link_libraries(ddp_tests PRIVATE torch_autograd)
    if(NOT WIN32)
        add_test(NAME ddp_tests COMMAND ddp_tests)
        set_tests_properties(ddp_tests PROPERTIES LABELS posix-multiproc)
    endif()

    # FSDP / ZeRO self-test — fork-based, POSIX only.
    add_executable(fsdp_tests
        test/cpp/test_fsdp.cpp
    )
    target_link_libraries(fsdp_tests PRIVATE torch_autograd)
    if(NOT WIN32)
        add_test(NAME fsdp_tests COMMAND fsdp_tests)
        set_tests_properties(fsdp_tests PROPERTIES LABELS posix-multiproc)
    endif()

    # Tensor-parallel GGUF inference self-test — fork-based, POSIX only.
    # Loads a GGUF model (path passed as CLI arg or GGUF_DDP_MODEL env var),
    # runs single-process reference decode + world_size-process TP decode,
    # verifies logits cos-sim >= 0.999 and argmax match.
    add_executable(gguf_ddp_tests
        test/cpp/test_gguf_ddp.cpp
    )
    target_include_directories(gguf_ddp_tests PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(gguf_ddp_tests PRIVATE c10 aten torch_autograd)
    if(MSVC)
        target_link_options(gguf_ddp_tests PRIVATE /STACK:67108864)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gguf_ddp_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    # Not registered via add_test — requires a GGUF model path supplied at run-time.

    # GGUF inference regression tests (audit A13): hermetic tiny GGUF models are
    # written by the test itself; logits are checked against an independent FP64
    # reference (weight types, KV bounds, long context, rope_freqs, TP, loader checks).
    add_executable(gguf_inference_tests
        test/cpp/test_gguf_inference.cpp
    )
    target_include_directories(gguf_inference_tests PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/aten/src
    )
    target_link_libraries(gguf_inference_tests PRIVATE
        c10 aten torch_autograd GTest::gtest GTest::gtest_main)
    if(MSVC)
        target_link_options(gguf_inference_tests PRIVATE /STACK:67108864)
    endif()
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gguf_inference_tests PRIVATE OpenMP::OpenMP_CXX)
    endif()
    gtest_discover_tests(gguf_inference_tests)

    # Раскладка квантов батчевого декода GGUF (QuantBlocks.cuh) против эталонной
    # деквантизации — на процессоре, видеокарта не нужна.
    add_executable(quant_blocks_tests test/cpp/test_quant_blocks.cpp)
    target_include_directories(quant_blocks_tests PRIVATE )
    target_link_libraries(quant_blocks_tests PRIVATE GTest::gtest GTest::gtest_main)
    gtest_discover_tests(quant_blocks_tests)

    # Отделение размышлений <think> от ответа (PromeServe) — на процессоре.
    add_executable(think_split_tests test/cpp/test_think_split.cpp)
    target_include_directories(think_split_tests PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(think_split_tests PRIVATE GTest::gtest GTest::gtest_main)
    gtest_discover_tests(think_split_tests)

    # Ядра батчевого декода на видеокарте против эталона на процессоре
    # (без видеокарты тесты пропускаются).
    if(PT_USE_CUDA AND NOT PT_USE_ROCM)
        add_executable(batch_decode_cuda_tests test/cpp/test_batch_decode_cuda.cpp)
        target_include_directories(batch_decode_cuda_tests PRIVATE ${PROJECT_SOURCE_DIR})
        target_link_libraries(batch_decode_cuda_tests PRIVATE aten_cuda GTest::gtest GTest::gtest_main)
        gtest_discover_tests(batch_decode_cuda_tests)

        # Кэш префиксов и префилл кусками путями видеокарты (синтетическая модель
        # на карте): тот же файл, свой main оставляет только GgufInferenceOnCuda.*.
        add_executable(gguf_inference_cuda_tests test/cpp/test_gguf_inference.cpp)
        target_include_directories(gguf_inference_cuda_tests PRIVATE 
                                   /aten/src)
        target_compile_definitions(gguf_inference_cuda_tests PRIVATE PT_GGUF_TESTS_ON_CUDA)
        target_link_libraries(gguf_inference_cuda_tests PRIVATE aten_cuda c10 aten torch_autograd GTest::gtest)
        if(MSVC)
            target_link_options(gguf_inference_cuda_tests PRIVATE /STACK:67108864)
        endif()
        if(OpenMP_CXX_FOUND)
            target_link_libraries(gguf_inference_cuda_tests PRIVATE OpenMP::OpenMP_CXX)
        endif()
        gtest_discover_tests(gguf_inference_cuda_tests)
    endif()

    # DeepSpeed-style wrappers (CPU offload, 1F1B pipeline, ZeRO-3).
    # Gated behind PT_BUILD_DEEPSPEED_TESTS (default OFF) — partial from killed
    # agent burst, not fully verified. Enable after integration review.
    if(PT_BUILD_DEEPSPEED_TESTS)
        add_executable(deepspeed_tests
            test/cpp/test_deepspeed.cpp
        )
        target_link_libraries(deepspeed_tests PRIVATE torch_autograd)
        if(NOT WIN32)
            add_test(NAME deepspeed_tests COMMAND deepspeed_tests)
            set_tests_properties(deepspeed_tests PROPERTIES LABELS posix-multiproc)
        endif()
    endif()

    # NM Card Mini Emulator Test (only when NMCard is enabled)
    # torch_autograd: Tensor::add()/mul() inline GradMode (see aten_tests above);
    # without it the link fails on Linux/E2K.
    if(PT_USE_NMCARD)
        add_executable(nmcard_tests
            test/cpp/test_nmcard.cpp
        )
        target_link_libraries(nmcard_tests
            PRIVATE
            aten
            torch_autograd
        )
        add_test(NAME nmcard_tests COMMAND nmcard_tests)
        set_tests_properties(nmcard_tests PROPERTIES LABELS nmcard-emulator)
    endif()

    # LinQ H1M Emulator Test (only when LinQ is enabled)
    if(PT_USE_LINQ)
        add_executable(linq_tests
            test/cpp/test_linq.cpp
        )
        target_link_libraries(linq_tests
            PRIVATE
            aten
            torch_autograd
        )
        add_test(NAME linq_tests COMMAND linq_tests)
        set_tests_properties(linq_tests PROPERTIES LABELS linq-emulator)
    endif()

    # TUDA CPU Architecture Test (full, использует Tensor API → нужен autograd).
    if(PT_USE_TUDA)
        add_executable(tuda_tests
            test/cpp/test_tuda.cpp
        )
        # test_tuda.cpp uses Tensor::add() which inlines GradMode::is_enabled()
        # → linker needs torch_autograd (where GradMode::get_enabled_ lives).
        # Without it: undefined reference to torch::autograd::GradMode::get_enabled_()
        target_link_libraries(tuda_tests
            PRIVATE
            aten
            torch_autograd
        )
        add_test(NAME tuda_tests COMMAND tuda_tests)
        set_tests_properties(tuda_tests PROPERTIES LABELS cpu)

        # Standalone TUDA test — без autograd/Tensor API. Используется для
        # быстрой проверки сборки на новых платформах (Эльбрус Альт/Astra,
        # Baikal, scalar fallback). Линкуется только с aten_cpu.
        add_executable(tuda_tests_standalone
            test/cpp/test_tuda_standalone.cpp
        )
        target_link_libraries(tuda_tests_standalone
            PRIVATE
            aten_cpu
        )
        if(OpenMP_CXX_FOUND)
            target_link_libraries(tuda_tests_standalone PRIVATE OpenMP::OpenMP_CXX)
        endif()
        add_test(NAME tuda_tests_standalone COMMAND tuda_tests_standalone)
        set_tests_properties(tuda_tests_standalone PROPERTIES LABELS cpu)
    endif()
endif()

# ============================================================================
# Python Bindings (pybind11)
# ============================================================================

option(PT_BUILD_PYTHON "Build Python bindings" OFF)

if(PT_BUILD_PYTHON)
    # Development.Module: an extension needs Python.h only. Plain Development also demands
    # libpython, which distributions ship separately or not at all.
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

    # Add pybind11. Закреплено на коммите: a2e59f0e… = тег v2.13.6 (2.11 не умеет numpy 2 и Python 3.13). Офлайн:
    # -DFETCHCONTENT_SOURCE_DIR_PYBIND11=<исходники pybind11 v2.13.6>.
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        URL https://github.com/pybind/pybind11/archive/a2e59f0e7065404b44dfe92a28aca47ba1378dc4.tar.gz  # v2.13.6
        INACTIVITY_TIMEOUT 30
    )
    FetchContent_MakeAvailable(pybind11)

    # Python extension module
    pybind11_add_module(_C MODULE
        python/csrc/init.cpp
        python/csrc/tensor_bindings.cpp
        python/csrc/autograd_bindings.cpp
        python/csrc/nn_bindings.cpp
        python/csrc/optim_bindings.cpp
        python/csrc/bindings_new.cpp
        python/csrc/amp_bindings.cpp
    )

    target_include_directories(_C PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${Python3_INCLUDE_DIRS}
    )

    target_link_libraries(_C PRIVATE
        c10
        torch_data
    )

    # Enable detailed pybind11 error messages
    target_compile_definitions(_C PRIVATE PYBIND11_DETAILED_ERROR_MESSAGES)

    if(PT_USE_CUDA)
        target_link_libraries(_C PRIVATE aten_cuda)
        target_compile_definitions(_C PRIVATE PT_USE_CUDA)
    endif()

    if(PT_USE_ROCM)
        target_link_libraries(_C PRIVATE aten_cuda)
        target_compile_definitions(_C PRIVATE PT_USE_CUDA PT_USE_ROCM)
    endif()

    # Dev-сборка: класть _C прямо в python/prometorch для in-place-тестов.
    # ТОЛЬКО когда собираем НЕ через scikit-build-core (аудит P1-3): иначе
    # _C.so оседал в дереве исходников и утекал в sdist (3.3 МБ бинарник под
    # конкретный CPython уезжал в source-дистрибутив). При wheel-сборке
    # (SKBUILD задан) полагаемся на install-правила ниже.
    if(NOT SKBUILD)
        set_target_properties(_C PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/prometorch
            RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/prometorch
        )
    endif()

    # Install rules для scikit-build-core wheel packaging — ТОЛЬКО компонент
    # "python" (pyproject.toml: install.components = ["python"]): _C и разделяемая
    # c10 кладутся в site-packages/prometorch/. Аудит A01 (R13), база 1fe1c4a:
    # без компонента scikit-build-core ставил в колесо ВСЁ — include/ (~200 .h),
    # lib/*.a|.lib, lib/cmake, bin/ в корень site-packages, а правило promeserve
    # (цель не собирается при build.targets=["_C"]) роняло `pip wheel`/`pip
    # install .`: "file INSTALL cannot find .../promeserve/promeserve".
    # aten_cpu/torch_autograd — статические (вшиты в _C), torch_data/nn/optim —
    # INTERFACE: в колесе не нужны.
    install(TARGETS _C
            LIBRARY DESTINATION prometorch COMPONENT python
            RUNTIME DESTINATION prometorch COMPONENT python)
    if(PT_BUILD_SHARED_LIBS)
        install(FILES "$<TARGET_FILE:c10>" DESTINATION prometorch COMPONENT python)
    endif()
    # _C находит c10 рядом с собой, без LD_LIBRARY_PATH/auditwheel (до аудита
    # RUNPATH установленного _C был пустым → "libc10.so: cannot open shared object").
    if(APPLE)
        set_target_properties(_C PROPERTIES INSTALL_RPATH "@loader_path")
    elseif(UNIX)
        set_target_properties(_C PROPERTIES INSTALL_RPATH "$ORIGIN")
    endif()
    # В колесе c10 называется prometorch_c10: имя libc10.so/c10.dll совпадает с
    # ядром upstream PyTorch, и в одном процессе с torch загрузчик подставлял
    # чужую библиотеку по имени (Windows: `import torch; import prometorch` →
    # "DLL load failed while importing _C"; обратный порядок ломал сам torch).
    # C++-сборки (SDK, примеры, promeserve) имя c10 сохраняют.
    if(SKBUILD)
        set_target_properties(c10 PROPERTIES OUTPUT_NAME prometorch_c10)
    endif()
    # torch_nn / torch_optim — header-only (INTERFACE), install не нужен.

    message(STATUS "  Python: ${Python3_VERSION}")
    message(STATUS "  pybind11: Enabled")
endif()

# ============================================================================
# Examples
# ============================================================================

# All example subdirs are optional — guarded by `if(EXISTS ...)` so a
# partial clone / missing sub-CMakeLists.txt doesn't break the whole build.
foreach(_ex_dir mnist vae mobile jit mlir rnn transformer vit cifar pir gguf gan shakespeare)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_ex_dir}/CMakeLists.txt")
        add_subdirectory(examples/${_ex_dir})
    endif()
endforeach()
if(PT_USE_NMCARD)
    # Как и остальные примеры — только если CMakeLists.txt есть в дереве. В
    # публичном checkout его нет (.gitignore `*.txt` не пустил его в git), и
    # безусловный add_subdirectory валил configure с -DPT_USE_NMCARD=ON (аудит A01).
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/nmcard/CMakeLists.txt")
        add_subdirectory(examples/nmcard)
    else()
        message(STATUS "examples/nmcard: CMakeLists.txt отсутствует — пример train_mnist_nmcard не собирается")
    endif()
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
    add_subdirectory(benchmarks)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/promeserve/CMakeLists.txt")
    add_subdirectory(promeserve)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/CMakeLists.txt")
    add_subdirectory(tools)
endif()

# ============================================================================
# Installation
# ============================================================================

set(INSTALL_TARGETS c10 aten_cpu aten torch_autograd torch_nn torch_optim torch_data torch_extras)
if(PT_USE_CUDA OR PT_USE_ROCM)
    list(APPEND INSTALL_TARGETS aten_cuda)
endif()
if(PT_USE_NMCARD)
    list(APPEND INSTALL_TARGETS aten_nmcard)
endif()
if(PT_USE_LINQ)
    list(APPEND INSTALL_TARGETS aten_linq)
endif()
if(PT_USE_MPS)
    list(APPEND INSTALL_TARGETS aten_mps)
endif()

install(TARGETS ${INSTALL_TARGETS}
    EXPORT PromeTorchTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(DIRECTORY c10/
    DESTINATION include/c10
    FILES_MATCHING PATTERN "*.h"
)

install(DIRECTORY aten/
    DESTINATION include/aten
    FILES_MATCHING PATTERN "*.h"
    # Код устройства NM Card (NMC4-тулчейн, рядом .abs/.asm) — не хостовые
    # публичные заголовки: 7 из них не компилируются хостовым компилятором
    # (нет nmpp.h, nmtype.h, nmblas/...), mymath.h ломает соседние заголовки
    # макросами (аудит A01, матрица публичных заголовков).
    PATTERN "nmc_programs" EXCLUDE
)

install(DIRECTORY torch/
    DESTINATION include/torch
    FILES_MATCHING PATTERN "*.h"
)

install(EXPORT PromeTorchTargets
    FILE PromeTorchTargets.cmake
    NAMESPACE PromeTorch::
    DESTINATION lib/cmake/PromeTorch
)

# ============================================================================
# Package Configuration
# ============================================================================

include(CMakePackageConfigHelpers)

configure_package_config_file(
    ${CMAKE_SOURCE_DIR}/cmake/PromeTorchConfig.cmake.in
    ${CMAKE_BINARY_DIR}/PromeTorchConfig.cmake
    INSTALL_DESTINATION lib/cmake/PromeTorch
)

write_basic_package_version_file(
    ${CMAKE_BINARY_DIR}/PromeTorchConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    ${CMAKE_BINARY_DIR}/PromeTorchConfig.cmake
    ${CMAKE_BINARY_DIR}/PromeTorchConfigVersion.cmake
    DESTINATION lib/cmake/PromeTorch
)

# ============================================================================
# Summary
# ============================================================================

message(STATUS "")
message(STATUS "PromeTorch Configuration Summary:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  C++ Standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "  Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  Shared Libraries: ${PT_BUILD_SHARED_LIBS}")
message(STATUS "  Build Tests: ${PT_BUILD_TESTS}")
message(STATUS "  Python Bindings: ${PT_BUILD_PYTHON}")
message(STATUS "  OpenMP: ${PT_USE_OPENMP}")
message(STATUS "  CUDA: ${PT_USE_CUDA}")
if(PT_USE_CUDA AND PT_USE_CUDNN)
    message(STATUS "  cuDNN: ${cuDNN_VERSION}")
else()
    message(STATUS "  cuDNN: OFF")
endif()
message(STATUS "  ROCm/HIP: ${PT_USE_ROCM}")
if(PT_USE_ROCM)
    message(STATUS "  HIP archs: ${CMAKE_HIP_ARCHITECTURES}")
    message(STATUS "  ROCM_PATH: ${ROCM_PATH}")
endif()
message(STATUS "  NMCard Mini: ${PT_USE_NMCARD}")
message(STATUS "  LinQ H1M: ${PT_USE_LINQ}")
message(STATUS "  MPS (Apple Metal): ${PT_USE_MPS}")
message(STATUS "  TUDA CPU Dispatch: ${PT_USE_TUDA}")
message(STATUS "  AVX: ${PT_USE_AVX}")
message(STATUS "  AVX2: ${PT_USE_AVX2}")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "e2k|elbrus")
    # Фактические значения, а не константы: раньше здесь всегда печаталось
    # «EML BLAS: ON» и «Elbrus LTO: ON» — и при OpenBLAS/TUDA, и без LTO.
    if(CMAKE_INTERPROCEDURAL_OPTIMIZATION)
        message(STATUS "  Elbrus LTO: ON")
    else()
        message(STATUS "  Elbrus LTO: OFF (-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON)")
    endif()
    message(STATUS "  BLAS provider (e2k): ${_PT_BLAS_PROVIDER}")
    if(NUMA_LIB)
        message(STATUS "  NUMA-aware GEMM: ON (${NUMA_LIB})")
    else()
        message(STATUS "  NUMA-aware GEMM: OFF (libnuma not found)")
    endif()
endif()
message(STATUS "")

# One target for several: Makefile generators build `cmake --build --target a --target b` strictly one
# after another, so scripts/build-*.sh ask for this one to keep every core busy.
set(PT_BUNDLE "" CACHE STRING "Targets collected into pt_bundle")
if(PT_BUNDLE)
    add_custom_target(pt_bundle)
    add_dependencies(pt_bundle ${PT_BUNDLE})
endif()
