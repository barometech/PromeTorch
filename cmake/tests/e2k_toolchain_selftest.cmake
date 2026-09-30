# ============================================================================
# e2k_toolchain_selftest.cmake — cmake/toolchains/e2k-elbrus.cmake без Эльбруса
# ============================================================================
#   cmake -DSRC=<корень репозитория> -P cmake/tests/e2k_toolchain_selftest.cmake
#   (-DPT_TC_FILE=<toolchain> — проверить другой toolchain-файл, например базы)
#
# Каждый случай — отдельный дочерний `cmake -P` этого же файла: он задаёт
# «хост» (CMAKE_HOST_SYSTEM_PROCESSOR — его CMake определяет до чтения
# toolchain-файла), PATH с подставными компиляторами, подключает
# toolchain-файл и печатает, что тот выставил. Нужен POSIX sh (подставные
# компиляторы — sh-скрипты).
#
# Регрессии Эльбруса @1fe1c4a:
#   * хост e2k: toolchain задавал CMAKE_SYSTEM_NAME → CMake считал нативную
#     сборку кросс-компиляцией → runtime-проба EML не запускалась;
#   * find_program(_GCC_BIN gcc-elbrus gcc): «gcc» — путь, а не имя, — на E2S
#     (LCC 1.26 стоит как gcc/g++-9, lcc нет) компилятор не находился.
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
    include("${PT_TC_FILE}")
    message("TC_RESULT|SYSTEM_NAME=${CMAKE_SYSTEM_NAME}|SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}|CC=${CMAKE_C_COMPILER}|CFLAGS=${CMAKE_C_FLAGS_INIT}|")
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
# Подставной «gcc»: LCC, установленный как gcc (E2S), для find_program.
file(WRITE "${_tmp}/gccbin/gcc" "#!/bin/sh\nexit 0\n")
file(WRITE "${_tmp}/gccbin/g++" "#!/bin/sh\nexit 0\n")
execute_process(COMMAND chmod +x "${_tmp}/gccbin/gcc" "${_tmp}/gccbin/g++")

set(_fail 0)
set(_n 0)
# tc_case(<имя> <хост> <путь-или-""> <компилятор-или-""> <переменная> <ожидание> ...)
function(tc_case name host path cc)
    execute_process(COMMAND ${CMAKE_COMMAND} -DPT_TC_CASE=${name} -DPT_TC_HOST=${host}
                            "-DPT_TC_PATH=${path}" "-DPT_TC_CC=${cc}"
                            "-DPT_TC_FILE=${PT_TC_FILE}" -P "${CMAKE_CURRENT_LIST_FILE}"
                    OUTPUT_VARIABLE _out ERROR_VARIABLE _out RESULT_VARIABLE _rc)
    string(REGEX MATCH "TC_RESULT\\|[^\n]*" _res "${_out}")
    set(_args "${ARGN}")   # в кавычках: пустые ожидания ("") не теряются
    list(LENGTH _args _len)
    set(_i 0)
    while(_i LESS _len)
        list(GET _args ${_i} _key)
        math(EXPR _j "${_i} + 1")
        list(GET _args ${_j} _want)
        string(REGEX MATCH "\\|${_key}=([^|]*)\\|" _m "${_res}")
        set(_got "${CMAKE_MATCH_1}")
        math(EXPR _n_local "${_n} + 1")
        set(_n ${_n_local} PARENT_SCOPE)
        set(_n ${_n_local})
        if(_want MATCHES "^RE:(.*)$")
            set(_re "${CMAKE_MATCH_1}")
            if(_got MATCHES "${_re}")
                set(_ok TRUE)
            else()
                set(_ok FALSE)
            endif()
        elseif(_got STREQUAL _want)
            set(_ok TRUE)
        else()
            set(_ok FALSE)
        endif()
        if(_ok)
            message(STATUS "ok   ${name}: ${_key}='${_got}'")
        else()
            math(EXPR _f "${_fail} + 1")
            set(_fail ${_f} PARENT_SCOPE)
            set(_fail ${_f})
            message(STATUS "FAIL ${name}: ${_key}='${_got}', ждали '${_want}' (rc=${_rc})")
        endif()
        math(EXPR _i "${_i} + 2")
    endwhile()
endfunction()

set(_path_gcc_only "${_tmp}/gccbin:/usr/bin:/bin")

# Нативно на Эльбрусе: платформу не задаём → CMAKE_CROSSCOMPILING=FALSE.
tc_case(native_host_e2k e2k "" "/usr/bin/true"
        SYSTEM_NAME "" SYSTEM_PROCESSOR "")
# Настоящий кросс с x86-хоста: Linux/e2k.
tc_case(cross_host_x86 x86_64 "" "/usr/bin/true"
        SYSTEM_NAME Linux SYSTEM_PROCESSOR e2k)
# E2S: lcc нет, LCC стоит как gcc → берём gcc из PATH.
tc_case(native_e2s_gcc_is_lcc e2k "${_path_gcc_only}" ""
        CC "${_tmp}/gccbin/gcc")
# Кросс с x86: x86-gcc из PATH за компилятор Эльбруса не принимаем.
tc_case(cross_no_host_gcc x86_64 "${_path_gcc_only}" ""
        CC "RE:NOTFOUND$")

file(REMOVE_RECURSE "${_tmp}")
if(_fail GREATER 0)
    message(FATAL_ERROR "e2k_toolchain_selftest: ${_fail} из ${_n} проверок не прошли (${PT_TC_FILE})")
endif()
message(STATUS "e2k_toolchain_selftest: все ${_n} проверок прошли")
