#pragma once

#include <cublas_v2.h>
#include <stdexcept>
#include <string>

namespace at {
namespace cuda {

class CuBLASHandle {
public:
    static cublasHandle_t get() {
        static thread_local CuBLASHandle instance;
        return instance.handle_;
    }

    ~CuBLASHandle() {
        if (handle_) {
            cublasDestroy(handle_);
        }
    }

    CuBLASHandle(const CuBLASHandle&) = delete;
    CuBLASHandle& operator=(const CuBLASHandle&) = delete;

private:
    CuBLASHandle() : handle_(nullptr) {
        cublasStatus_t status = cublasCreate(&handle_);
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("cuBLAS create failed: " + std::to_string(static_cast<int>(status)));
        }
        // Math mode follows float32_matmul_precision() and is re-applied before
        // every float32 GEMM (see apply_float32_math_mode in CUDABlas.cu).
    }

    cublasHandle_t handle_;
};

} // namespace cuda
} // namespace at
