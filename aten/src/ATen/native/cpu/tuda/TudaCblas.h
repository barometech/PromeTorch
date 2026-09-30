#pragma once
// ============================================================================
// TudaCblas.h — объявления CBLAS на Эльбрусе (EML или OpenBLAS)
// ============================================================================
// ЕДИНСТВЕННОЕ место, откуда cblas_* попадают в единицу трансляции:
// TudaBLAS.h, hot_loops.cpp и проба CMake (cmake/cblas_link_probe.cpp)
// подключают только этот файл и сами cblas-заголовков не подключают.
//
// Провайдера выбирает CMake (CMakeLists.txt, «BLAS strategy на Эльбрусе»),
// ровно одного:
//   EML      — PT_USE_EML_BLAS;
//   OpenBLAS — PT_USE_EML_BLAS + PT_USE_OPENBLAS_BLAS. PT_USE_EML_BLAS тут
//              означает «cblas_* доступны» (чтобы не дублировать каждый #if
//              в hot_loops.cpp). PT_OPENBLAS_CBLAS_H — CMake проверил, что
//              <cblas.h> OpenBLAS компилируется и линкуется с найденной
//              библиотекой; без него действуют собственные объявления ниже.
// Для кода, которому важен именно провайдер (функции eml_* есть только в
// EML), здесь же определяются PT_BLAS_PROVIDER_EML / PT_BLAS_PROVIDER_OPENBLAS.
//
// Почему только здесь. Второй заголовок с cblas_sgemm в той же единице
// трансляции — например <eml/cblas.h> при провайдере OpenBLAS (EML-заголовки
// на E16C установлены) — второе extern "C" объявление с другими типами
// параметров: LCC error #338 «more than one instance of overloaded function
// "cblas_sgemm" has "C" linkage». А объявление без перечислений оставляло
// callsite'ы без CblasRowMajor/CblasNoTrans/CblasTrans (E16C, LCC 1.29.16).
// __has_include не используем: LCC 1.26 (E2S/4С) возвращает 0 и для
// существующих файлов — наличие заголовков проверяет CMake.
// ============================================================================

#if defined(PT_USE_OPENBLAS_BLAS)

#define PT_BLAS_PROVIDER_OPENBLAS 1
#include <cstdlib>

// PT_NO_BLAS=1 (или PT_NO_EML=1) — не звать BLAS, считать ядрами TUDA.
static inline bool eml_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("PT_NO_BLAS");
        if (!env) env = std::getenv("PT_NO_EML");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached == 1;
}

#if defined(PT_OPENBLAS_CBLAS_H)
#include <cblas.h>
#else
// libopenblas без пакета -devel: заголовка нет, символы в библиотеке есть.
// Объявления по эталонному CBLAS (netlib cblas.h). Значения перечислений
// заданы стандартом CBLAS и одинаковы во всех реализациях; в ABI enum
// передаётся как int. Используемый набор: sgemm, sgemv, sdot, saxpy.
extern "C" {
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
void cblas_sgemm(enum CBLAS_ORDER Order, enum CBLAS_TRANSPOSE TransA,
                 enum CBLAS_TRANSPOSE TransB, int M, int N, int K,
                 float alpha, const float* A, int lda,
                 const float* B, int ldb, float beta, float* C, int ldc);
void cblas_sgemv(enum CBLAS_ORDER Order, enum CBLAS_TRANSPOSE TransA,
                 int M, int N, float alpha, const float* A, int lda,
                 const float* X, int incX, float beta, float* Y, int incY);
float cblas_sdot(int N, const float* X, int incX, const float* Y, int incY);
void cblas_saxpy(int N, float alpha, const float* X, int incX,
                 float* Y, int incY);
}
#endif

#elif defined(PT_USE_EML_BLAS)

#define PT_BLAS_PROVIDER_EML 1
#include <cstdlib>

// SIGILL FIX: EML uses OMP internally. When cblas_sgemm is called from within
// an OMP parallel region or from multiple std::threads simultaneously, EML's
// internal OMP fork conflicts with the outer threading → SIGILL on E2K.
// Solution: force EML single-threaded per call via omp_set_num_threads(1) in
// NUMA worker threads, and set omp_set_max_active_levels(1) globally at init.
// Our own parallelism (NUMA tiling via std::thread) handles the outer level.
// PT_NO_EML=1 disables EML BLAS entirely (use our TUDA GEMM instead).
static inline bool eml_disabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("PT_NO_EML");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached == 1;
}
// MT_CBLAS_DEFS ОБЯЗАТЕЛЬНО ПЕРЕД include <eml/cblas.h>.
// Без него EML headers объявляют функции как __cblas_sgemm (internal name),
// а cblas_sgemm остаётся undefined. Симптом на E2S/4C lcc 1.26:
//   error #20: identifier "cblas_sgemm" is undefined
#ifndef MT_CBLAS_DEFS
#define MT_CBLAS_DEFS
#endif
#include <eml/cblas.h>
#include <omp.h>

#endif
