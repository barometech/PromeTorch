// Проба конфигурации BLAS на Эльбрусе (CMakeLists.txt, выбор OpenBLAS):
// ровно те объявления cblas_*, что увидит aten_cpu (TudaCblas.h), должны
// скомпилироваться и слинковаться с найденной библиотекой. Иначе провайдер
// не выбирается — ошибка всплывает на configure с понятным сообщением,
// а не посреди сборки aten_cpu.
#include "aten/src/ATen/native/cpu/tuda/TudaCblas.h"

int main() {
    float a[4] = {1, 2, 3, 4};
    float b[4] = {5, 6, 7, 8};
    float c[4] = {0, 0, 0, 0};
    float y[2] = {0, 0};
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 2, 2, 2,
                1.0f, a, 2, b, 2, 0.0f, c, 2);
    cblas_sgemv(CblasRowMajor, CblasNoTrans, 2, 2, 1.0f, a, 2, b, 1, 0.0f, y, 1);
    cblas_saxpy(2, 1.0f, a, 1, y, 1);
    const float d = cblas_sdot(2, a, 1, b, 1);
    return (eml_disabled() || d + c[0] + y[0] != 0.0f) ? 0 : 1;
}
