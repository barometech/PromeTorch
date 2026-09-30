/* Заглушка <cblas.h> OpenBLAS для самопроверки
 * cmake/tests/e2k_blas_headers_selftest.cmake (без Эльбруса): объявления в
 * стиле OpenBLAS (blasint, OPENBLAS_CONST). Только для -fsyntax-only. */
#ifndef PT_STUB_OPENBLAS_CBLAS_H
#define PT_STUB_OPENBLAS_CBLAS_H
#ifdef __cplusplus
extern "C" {
#endif
typedef int blasint;
#define OPENBLAS_CONST const
typedef enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 } CBLAS_ORDER;
typedef enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112,
                               CblasConjTrans = 113, CblasConjNoTrans = 114 } CBLAS_TRANSPOSE;
void cblas_sgemm(OPENBLAS_CONST enum CBLAS_ORDER Order, OPENBLAS_CONST enum CBLAS_TRANSPOSE TransA,
                 OPENBLAS_CONST enum CBLAS_TRANSPOSE TransB, OPENBLAS_CONST blasint M,
                 OPENBLAS_CONST blasint N, OPENBLAS_CONST blasint K, OPENBLAS_CONST float alpha,
                 OPENBLAS_CONST float* A, OPENBLAS_CONST blasint lda, OPENBLAS_CONST float* B,
                 OPENBLAS_CONST blasint ldb, OPENBLAS_CONST float beta, float* C,
                 OPENBLAS_CONST blasint ldc);
void cblas_sgemv(OPENBLAS_CONST enum CBLAS_ORDER order, OPENBLAS_CONST enum CBLAS_TRANSPOSE trans,
                 OPENBLAS_CONST blasint m, OPENBLAS_CONST blasint n, OPENBLAS_CONST float alpha,
                 OPENBLAS_CONST float* a, OPENBLAS_CONST blasint lda, OPENBLAS_CONST float* x,
                 OPENBLAS_CONST blasint incx, OPENBLAS_CONST float beta, float* y,
                 OPENBLAS_CONST blasint incy);
float cblas_sdot(OPENBLAS_CONST blasint n, OPENBLAS_CONST float* x, OPENBLAS_CONST blasint incx,
                 OPENBLAS_CONST float* y, OPENBLAS_CONST blasint incy);
void cblas_saxpy(OPENBLAS_CONST blasint n, OPENBLAS_CONST float alpha, OPENBLAS_CONST float* x,
                 OPENBLAS_CONST blasint incx, float* y, OPENBLAS_CONST blasint incy);
#ifdef __cplusplus
}
#endif
#endif
