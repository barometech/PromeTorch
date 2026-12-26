# ============================================================================
# e2k_blas_headers_selftest.cmake — объявления CBLAS Эльбруса без Эльбруса
# ============================================================================
# Компилирует (-fsyntax-only) hot_loops.cpp и cmake/cblas_link_probe.cpp во
# всех конфигурациях провайдера BLAS, которые CMakeLists.txt выставляет на
# E2K. EML-заголовки при этом всегда на пути поиска — как на E16C, где EML
# установлен, а выбран OpenBLAS:
#   eml             PT_USE_EML_BLAS
#   eml_pool        PT_USE_EML_BLAS PT_BLAS_SERIAL (однопоточная libeml)
#   openblas_hdr    PT_USE_EML_BLAS PT_USE_OPENBLAS_BLAS PT_OPENBLAS_CBLAS_H
#                   (+ cblas.h OpenBLAS на пути поиска)
#   openblas_nohdr  PT_USE_EML_BLAS PT_USE_OPENBLAS_BLAS (libopenblas без -devel)
# Заглушки заголовков: test/cpp/e2k_blas_stubs/.
# Регрессия E16C @1fe1c4a: openblas_nohdr не собирался — нет CblasRowMajor/
# CblasNoTrans/CblasTrans, второе extern "C" объявление cblas_sgemm из
# <eml/cblas.h> (LCC error #338; GCC: conflicting declaration of C function).
#
#   cmake -DCXX=<c++> -DSRC=<корень репозитория> -P cmake/tests/e2k_blas_headers_selftest.cmake
# Итог: 0 — все конфигурации собираются; FATAL_ERROR — нет;
# строка «SKIP:» — у компилятора нет <omp.h> (нужен hot_loops.cpp на E2K).
# ============================================================================
if(NOT CXX OR NOT SRC)
    message(FATAL_ERROR "нужны -DCXX=<компилятор C++> и -DSRC=<корень репозитория>")
endif()

# -DSTUBS=<каталог> — заглушки из другого дерева (прогон на старом SHA).
if(STUBS)
    set(_stubs "${STUBS}")
else()
    set(_stubs "${SRC}/test/cpp/e2k_blas_stubs")
endif()
set(_tus "")
foreach(_f aten/src/ATen/native/cpu/hot_loops.cpp cmake/cblas_link_probe.cpp)
    if(EXISTS "${SRC}/${_f}")
        list(APPEND _tus "${SRC}/${_f}")
    endif()
endforeach()
list(LENGTH _tus _ntus)
math(EXPR _total "4 * ${_ntus}")
set(_base -std=c++17 -fsyntax-only "-I${SRC}" "-I${_stubs}")

set(_omp_src "${CMAKE_CURRENT_BINARY_DIR}/e2k_blas_headers_selftest_omp.cpp")
file(WRITE "${_omp_src}" "#include <omp.h>\nint main() { return 0; }\n")
execute_process(COMMAND ${CXX} -fsyntax-only "${_omp_src}"
                RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
file(REMOVE "${_omp_src}")
if(NOT _rc EQUAL 0)
    message(STATUS "SKIP: у ${CXX} нет <omp.h>")
    return()
endif()

set(_fail 0)
foreach(_cfg eml eml_pool openblas_hdr openblas_nohdr)
    set(_defs -DPT_USE_EML_BLAS)
    set(_inc "")
    if(_cfg MATCHES "^openblas")
        list(APPEND _defs -DPT_USE_OPENBLAS_BLAS)
    endif()
    if(_cfg STREQUAL "eml_pool")
        list(APPEND _defs -DPT_BLAS_SERIAL)
    endif()
    if(_cfg STREQUAL "openblas_hdr")
        list(APPEND _defs -DPT_OPENBLAS_CBLAS_H)
        list(APPEND _inc "-I${_stubs}/openblas")
    endif()
    foreach(_tu IN LISTS _tus)
        get_filename_component(_name "${_tu}" NAME)
        execute_process(COMMAND ${CXX} ${_base} ${_inc} ${_defs} "${_tu}"
                        RESULT_VARIABLE _rc OUTPUT_VARIABLE _out ERROR_VARIABLE _out)
        if(_rc EQUAL 0)
            message(STATUS "ok   ${_cfg}: ${_name}")
        else()
            math(EXPR _fail "${_fail} + 1")
            string(SUBSTRING "${_out}" 0 1500 _head)
            message(STATUS "FAIL ${_cfg}: ${_name} (rc=${_rc})\n${_head}")
        endif()
    endforeach()
endforeach()

if(_fail GREATER 0)
    message(FATAL_ERROR "e2k_blas_headers_selftest: не собираются ${_fail} из ${_total} (конфигурация × файл)")
endif()
message(STATUS "e2k_blas_headers_selftest: собираются все ${_total}")
