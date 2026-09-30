/* Заглушка <eml/cblas.h> для самопроверки cmake/tests/e2k_blas_headers_selftest.cmake
 * (без Эльбруса). Объявления в стиле настоящего EML: стандартные перечисления
 * CBLAS и параметры enum-типов. Только для -fsyntax-only, не для линковки. */
#ifndef PT_STUB_EML_CBLAS_H
#define PT_STUB_EML_CBLAS_H
#ifdef __cplusplus
extern "C" {
#endif
enum CBLAS_ORDER { CblasRowMajor = 101, CblasColMajor = 102 };
enum CBLAS_TRANSPOSE { CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113 };
void cblas_sgemm(const enum CBLAS_ORDER Order, const enum CBLAS_TRANSPOSE TransA,
                 const enum CBLAS_TRANSPOSE TransB, const int M, const int N,
                 const int K, const float alpha, const float* A, const int lda,
                 const float* B, const int ldb, const float beta, float* C,
                 const int ldc);
void cblas_sgemv(const enum CBLAS_ORDER Order, const enum CBLAS_TRANSPOSE TransA,
                 const int M, const int N, const float alpha, const float* A,
                 const int lda, const float* X, const int incX, const float beta,
                 float* Y, const int incY);
float cblas_sdot(const int N, const float* X, const int incX, const float* Y,
                 const int incY);
void cblas_saxpy(const int N, const float alpha, const float* X, const int incX,
                 float* Y, const int incY);
#ifdef __cplusplus
}
#endif
#endif
