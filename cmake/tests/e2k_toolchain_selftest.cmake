# ============================================================================
# e2k_toolchain_selftest.cmake — cmake/toolchains/e2k-elbrus.cmake без Эльбруса
# ============================================================================
#   cmake -DSRC=<корень репозитория> -P cmake/tests/e2k_toolchain_selftest.cmake
#   (-DPT_TC_FILE=<toolchain> — проверить другой toolchain-файл, например базы)
#
# Каждый случай — отдельный дочерний `cmake -P` этого же файла: он задаёт
# «хост» (CMAKE_HOST_SYSTEM_PROCESSOR — его CMake определяет до чтения
# toolchain-файла), PATH, компилятор, модель процессора хоста
# (PT_E2K_TEST_HOST_MODEL для scripts/e2k_isa_detect.sh), подключает
# toolchain-файл и печатает, что тот выставил. Нужен POSIX sh (подставные
# компиляторы — sh-скрипты) и bash (scripts/e2k_isa_detect.sh).
#
# Регрессии Эльбруса @1fe1c4a:
#   * хост e2k: toolchain задавал CMAKE_SYSTEM_NAME → CMake считал нативную
#     сборку кросс-компиляцией → runtime-проба EML не запускалась;
#   * find_program(_GCC_BIN gcc-elbrus gcc): «gcc» — путь, а не имя, — на E2S
#     (LCC 1.26 стоит как gcc/g++-9, lcc нет) компилятор не находился;
#   * без PT_E2K_MARCH всегда -march=elbrus-v4: на E2S (Эльбрус-4С, ISA v3)
#     бинарники не исполнялись («cannot execute binary file»).
# ============================================================================

# ---------------------------------------------------------------- дочерний --
if(DEFINED PT_TC_CASE)
    set(CMAKE_HOST_SYSTEM_PROCESSOR "${PT_TC_HOST}")
    if(PT_TC_PATH)
        set(ENV{PATH} "${PT_TC_PATH}")
    endif()
    if(PT_TC_CC)
        set(CMAKE_C_COMPILER "${PT_TC_CC}")
        set(CMAKE_CXX_COMPILER "${PT_TC_CC}")
    endif()
    # «<empty>» — явная пустая строка (пустые аргументы CMake теряет).
    foreach(_v PT_TC_HOST_MODEL PT_TC_ENV_MARCH PT_TC_DEF_MARCH)
        if("${${_v}}" STREQUAL "<empty>")
            set(${_v} "")
        endif()
    endforeach()
    # Всегда: не читать /proc/cpuinfo. Пустое значение CMake превращает в снятую переменную,
    # и на настоящем Эльбрусе читалась модель хоста — неизвестную модель задаём словом.
    if(NOT PT_TC_HOST_MODEL)
        set(PT_TC_HOST_MODEL "unknown")
    endif()
    set(ENV{PT_E2K_TEST_HOST_MODEL} "${PT_TC_HOST_MODEL}")
    if(DEFINED PT_TC_ENV_MARCH)
        set(ENV{PT_E2K_MARCH} "${PT_TC_ENV_MARCH}")
    else()
        unset(ENV{PT_E2K_MARCH})
    endif()
    if(DEFINED PT_TC_DEF_MARCH)
        set(PT_E2K_MARCH "${PT_TC_DEF_MARCH}")
    endif()
    include("${PT_TC_FILE}")
    message("TC_RESULT|SYSTEM_NAME=${CMAKE_SYSTEM_NAME}|SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}|COMPILER=${CMAKE_C_COMPILER}|CFLAGS=${CMAKE_C_FLAGS_INIT}|CXXFLAGS=${CMAKE_CXX_FLAGS_INIT}|")
    return()
endif()

# ----------------------------------------------------------------- драйвер --
if(NOT SRC)
    message(FATAL_ERROR "нужен -DSRC=<корень репозитория>")
endif()
if(NOT PT_TC_FILE)
    set(PT_TC_FILE "${SRC}/cmake/toolchains/e2k-elbrus.cmake")
endif()
set(_tmp "${CMAKE_CURRENT_BINARY_DIR}/e2k_toolchain_selftest.tmp")
file(REMOVE_RECURSE "${_tmp}")
file(MAKE_DIRECTORY "${_tmp}/gccbin")
# «gcc» в PATH: LCC, установленный как gcc (E2S), — для find_program.
file(WRITE "${_tmp}/gccbin/gcc" "#!/bin/sh\nexit 0\n")
file(WRITE "${_tmp}/gccbin/g++" "#!/bin/sh\nexit 0\n")
# Подставные LCC: на -dM печатают __iset__ как LCC, на --version — строку LCC.
foreach(_v 3 4 6)
    file(WRITE "${_tmp}/lcc_v${_v}"
"#!/bin/sh
for a in \"$@\"; do
  case \"$a\" in
    -dM) printf '#define __e2k__ 1\\n#define __iset__ ${_v}\\n'; exit 0 ;;
    --version) echo 'lcc:1.26.25:Dec-25-2021:e2k-v${_v}-linux'; exit 0 ;;
  esac
done
exit 0
")
endforeach()
# Компилятор, который ISA не сообщает (не LCC).
file(WRITE "${_tmp}/cc_plain" "#!/bin/sh\nexit 0\n")
execute_process(COMMAND chmod +x "${_tmp}/gccbin/gcc" "${_tmp}/gccbin/g++"
                        "${_tmp}/lcc_v3" "${_tmp}/lcc_v4" "${_tmp}/lcc_v6" "${_tmp}/cc_plain")

set(_fail 0)
set(_n 0)
# tc_case(<имя> HOST <хост> [PATH <path>] [CC <компилятор>] [HOST_MODEL <модель>]
#         [ENV_MARCH <v>] [DEF_MARCH <v>] EXPECT <ключ> <ожидание> ...)
# Пустую строку писать как «<empty>» (пустые аргументы CMake теряет);
# ожидание «RE:<регэксп>» — совпадение по регулярному выражению.
function(tc_case name)
    cmake_parse_arguments(A "" "HOST;PATH;CC;HOST_MODEL;ENV_MARCH;DEF_MARCH" "EXPECT" ${ARGN})
    if(NOT DEFINED A_HOST_MODEL)
        set(A_HOST_MODEL "<empty>")   # модель хоста неизвестна — не читать настоящую
    endif()
    set(_cmd ${CMAKE_COMMAND} -DPT_TC_CASE=${name} "-DPT_TC_HOST=${A_HOST}"
             "-DPT_TC_PATH=${A_PATH}" "-DPT_TC_CC=${A_CC}" "-DPT_TC_HOST_MODEL=${A_HOST_MODEL}"
             "-DPT_TC_FILE=${PT_TC_FILE}")
    if(DEFINED A_ENV_MARCH)
        list(APPEND _cmd "-DPT_TC_ENV_MARCH=${A_ENV_MARCH}")
    endif()
    if(DEFINED A_DEF_MARCH)
        list(APPEND _cmd "-DPT_TC_DEF_MARCH=${A_DEF_MARCH}")
    endif()
    execute_process(COMMAND ${_cmd} -P "${CMAKE_CURRENT_LIST_FILE}"
                    OUTPUT_VARIABLE _out ERROR_VARIABLE _out RESULT_VARIABLE _rc)
    string(REGEX MATCH "TC_RESULT\\|[^\n]*" _res "${_out}")
    set(_args ${A_EXPECT})
    list(LENGTH _args _len)
    set(_i 0)
    while(_i LESS _len)
        list(GET _args ${_i} _key)
        math(EXPR _j "${_i} + 1")
        list(GET _args ${_j} _want)
        if(_want STREQUAL "<empty>")
            set(_want "")
        endif()
        string(REGEX MATCH "\\|${_key}=([^|]*)\\|" _m "${_res}")
        set(_got "${CMAKE_MATCH_1}")
        math(EXPR _n "${_n} + 1")
        set(_n ${_n} PARENT_SCOPE)
        set(_ok FALSE)
        if(_want MATCHES "^RE:(.*)$")
            if(_got MATCHES "${CMAKE_MATCH_1}")
                set(_ok TRUE)
            endif()
        elseif(_got STREQUAL _want)
            set(_ok TRUE)
        endif()
        if(_ok)
            message(STATUS "ok   ${name}: ${_key}='${_got}'")
        else()
            math(EXPR _fail "${_fail} + 1")
            set(_fail ${_fail} PARENT_SCOPE)
            message(STATUS "FAIL ${name}: ${_key}='${_got}', ждали '${_want}' (rc=${_rc})")
        endif()
        math(EXPR _i "${_i} + 2")
    endwhile()
endfunction()

set(_path_gcc_only "${_tmp}/gccbin:/usr/bin:/bin")

# --- нативная сборка / кросс ---
# Нативно на Эльбрусе платформу не задаём → CMAKE_CROSSCOMPILING=FALSE.
tc_case(native_host_e2k HOST e2k CC "${_tmp}/lcc_v6" HOST_MODEL E16C
        EXPECT SYSTEM_NAME <empty> SYSTEM_PROCESSOR <empty>)
# Настоящий кросс с x86-хоста: Linux/e2k.
tc_case(cross_host_x86 HOST x86_64 CC "${_tmp}/lcc_v6"
        EXPECT SYSTEM_NAME Linux SYSTEM_PROCESSOR e2k)
# --- поиск компилятора ---
# E2S: lcc нет, LCC стоит как gcc → берём gcc из PATH.
tc_case(native_e2s_gcc_is_lcc HOST e2k PATH "${_path_gcc_only}" HOST_MODEL E2S
        EXPECT COMPILER "${_tmp}/gccbin/gcc")
# Кросс с x86: x86-gcc из PATH за компилятор Эльбруса не принимаем.
tc_case(cross_no_host_gcc HOST x86_64 PATH "${_path_gcc_only}"
        EXPECT COMPILER "RE:NOTFOUND$")
# --- -march ---
# E2S: LCC v3 на Эльбрус-4С → -march=elbrus-v3 (было elbrus-v4).
tc_case(march_e2s HOST e2k CC "${_tmp}/lcc_v3" HOST_MODEL E2S
        EXPECT CFLAGS "-march=elbrus-v3 -O3" CXXFLAGS "-march=elbrus-v3 -O3")
# E16C: LCC v6 → elbrus-v6.
tc_case(march_e16c HOST e2k CC "${_tmp}/lcc_v6" HOST_MODEL E16C
        EXPECT CXXFLAGS "-march=elbrus-v6 -O3")
# Компилятор по умолчанию v4, а процессор E2S (v3) → не выше хоста: v3.
tc_case(march_capped_by_host HOST e2k CC "${_tmp}/lcc_v4" HOST_MODEL E2S
        EXPECT CXXFLAGS "-march=elbrus-v3 -O3")
# Кросс: процессор хоста ISA не ограничивает (хост — не целевая машина).
tc_case(march_cross HOST x86_64 CC "${_tmp}/lcc_v6" HOST_MODEL E2S
        EXPECT CXXFLAGS "-march=elbrus-v6 -O3")
# ISA не определить (не LCC, модель неизвестна) → без -march (было elbrus-v4).
tc_case(march_unknown HOST e2k CC "${_tmp}/cc_plain" HOST_MODEL <empty>
        EXPECT CXXFLAGS "-O3")
# Явные значения сильнее детекта: env PT_E2K_MARCH и -DPT_E2K_MARCH.
tc_case(march_env HOST e2k CC "${_tmp}/lcc_v3" HOST_MODEL E2S ENV_MARCH elbrus-v5
        EXPECT CXXFLAGS "-march=elbrus-v5 -O3")
tc_case(march_def_empty HOST e2k CC "${_tmp}/lcc_v6" HOST_MODEL E16C DEF_MARCH <empty>
        EXPECT CXXFLAGS "-O3")

file(REMOVE_RECURSE "${_tmp}")
if(_fail GREATER 0)
    message(FATAL_ERROR "e2k_toolchain_selftest: ${_fail} из ${_n} проверок не прошли (${PT_TC_FILE})")
endif()
message(STATUS "e2k_toolchain_selftest: все ${_n} проверок прошли")
