// ============================================================================
// Батчевый декод GGUF на видеокарте: один шаг генерации сразу для B запросов.
//
// Главное ядро — умножение квантованных весов W [N, K] на B векторов X [B, K].
// Веса читаются из памяти ОДИН раз на шаг, а не B раз, как при B отдельных
// GEMV: варпа деквантизует суперблок (256 значений) для 16 строк в общую
// память как fp16 и умножает на тензорных ядрах (WMMA 16×16×16) на все столбцы
// батча. Накопление в fp32. Остальные ядра — то же, что в одиночном декоде
// (FlashDecoding.cu), но с индексом запроса b: позиция, ячейка KV-кэша и длина
// у каждого запроса свои. Все параметры шага берутся из памяти карты, поэтому
// шаг для данного B записывается в CUDA Graph один раз.
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "aten/src/ATen/cuda/CUDAOps.h"
#include "aten/src/ATen/cuda/QuantBlocks.cuh"
#include "aten/src/ATen/cuda/CuBLASHandle.h"
#include <cublas_v2.h>
#include <algorithm>

namespace at {
namespace cuda {

namespace {

constexpr int BQ_WARPS = 4;          // варп в блоке
constexpr int BQ_ROWS = 16;          // строк W на варпу
constexpr int BQ_WS_LD = 256 + 8;    // шаг строки fp16-плитки W в общей памяти
constexpr int BD_KV_CHUNK = 32;      // наименьший кусок KV у flash-decode (32: на A100 1 и 16 потоков +2 % против 64)
constexpr int BD_FD_MAXS = 16;       // наибольшее число кусков на запрос (сетка по кускам — постоянная)

// Куски контекста запроса: их число и длина зависят только от его длины
// total (не от B и не от ctx) — ответ запроса не зависит от соседей.
__host__ __device__ __forceinline__ int bd_fd_nsplit(int total) {
    int n = (total + BD_KV_CHUNK - 1) / BD_KV_CHUNK;
    if (n > BD_FD_MAXS) n = BD_FD_MAXS;
    return n < 1 ? 1 : n;
}
constexpr int BD_HD_MAX = 256;       // наибольший head_dim у flash-decode

__host__ __device__ constexpr int raw_stride(int qt) {
    // байт на строку суперблока в общей памяти (кратно 16)
    return (qb::sb_bytes(qt) + 15) & ~15;
}

__host__ __device__ constexpr int bq_warp_smem(int qt) {
    return BQ_ROWS * raw_stride(qt) + BQ_ROWS * BQ_WS_LD * 2;
}

// весь блок: 4 варпы + плитка X [NT*16][BQ_WS_LD]
__host__ __device__ constexpr int bq_smem(int qt, int nt) {
    return BQ_WARPS * bq_warp_smem(qt) + nt * 16 * BQ_WS_LD * 2;
}

// ----------------------------------------------------------------------------
// X fp32 [B, K] → fp16 [NT*16, K], строки B..NT*16-1 — нули.
// ----------------------------------------------------------------------------
__global__ void bd_x_to_half_kernel(const float* __restrict__ x, __half* __restrict__ xh,
                                    int B, int Bpad, int K) {
    const int64_t n = static_cast<int64_t>(Bpad) * K;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(i / K);
        xh[i] = __float2half(b < B ? x[i] : 0.0f);
    }
}

// ----------------------------------------------------------------------------
// Части split-K сводит последний закончивший блок плитки 64 строк: счётчик
// плитки cnt[blockIdx.x] (в начале workspace, обнуляется этим же блоком),
// сумма — в том же порядке, что и раньше в отдельном ядре: R, затем части
// 0..splits-1. Отдельного запуска сведения нет; результат не зависит от того,
// какой блок пришёл последним.
// ----------------------------------------------------------------------------
constexpr int BD_CNT = 1024;   // счётчиков плиток (uint32) в начале workspace

__device__ __noinline__ void bd_splitk_tail(const float* part, float* Y, const float* R, unsigned* cnt,
                                               int B, int N) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = atomicAdd(cnt + blockIdx.x, 1u);
        last = prev == gridDim.y - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int64_t total = static_cast<int64_t>(B) * N;
    const int n0 = blockIdx.x * 64;
    for (int e = threadIdx.x; e < 64 * B; e += blockDim.x) {
        const int b = e >> 6, n = n0 + (e & 63);
        if (n >= N) continue;
        const int64_t i = static_cast<int64_t>(b) * N + n;
        float s = R ? R[i] : 0.0f;
        for (int k = 0; k < static_cast<int>(gridDim.y); ++k) s += __ldcg(part + k * total + i);
        Y[i] = s;
    }
    if (threadIdx.x == 0) cnt[blockIdx.x] = 0;
}

// Цель числа блоков умножения (плитки × части split-K): PT_BQ_SPLIT_PER_SM
// (по умолчанию 4) на мультипроцессор. Число частей зависит только от формы
// матрицы, не от B — строка результата не зависит от размера батча. На A100
// (Qwen3-4B, 1 и 16 потоков) 2 и 8, а также 8 для gate/up и 2 для остальных
// — не быстрее 4.
int bd_num_sms();
int64_t bd_split_target(int64_t K, int64_t N) {
    (void)K;
    (void)N;
    static const int per = [] {
        const char* e = std::getenv("PT_BQ_SPLIT_PER_SM");
        const int v = e ? std::atoi(e) : 4;
        return v < 1 ? 1 : v;
    }();
    return static_cast<int64_t>(per) * bd_num_sms();
}

// Сведение частей отдельным ядром — для большого B (сумма в том же порядке,
// что и в bd_splitk_tail: результат побитово тот же).
__global__ void bd_splitk_reduce_kernel(const float* __restrict__ part, float* Y, const float* R,
                                        int splits, int B, int N) {
    const int64_t total = static_cast<int64_t>(B) * N;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float s = R ? R[i] : 0.0f;
        for (int k = 0; k < splits; ++k) s += part[k * total + i];
        Y[i] = s;
    }
}

void bd_splitk_reduce(const float* part, float* Y, const float* R, int splits, int B, int N, cudaStream_t s) {
    const int64_t total = static_cast<int64_t>(B) * N;
    int blocks = static_cast<int>((total + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    bd_splitk_reduce_kernel<<<blocks, 256, 0, s>>>(part, Y, R, splits, B, N);
}

// ----------------------------------------------------------------------------
// Y[b, n] = R[b, n] + W[n, :] · X[b, :]   для b < B, n < N  (R может быть
// nullptr или совпадать с Y).
// Сетка: x — плитки по 64 строки (4 варпы × 16), y — части K (split-K).
// part != nullptr: результат части пишется в part[split][B][N], сумму сводит
// последний блок плитки (bd_splitk_tail, cnt != nullptr) или отдельное ядро
// (cnt == nullptr), иначе прямо в Y.
// ----------------------------------------------------------------------------
template <int QT, int NT>
__global__ void __launch_bounds__(BQ_WARPS * 32)
bd_quant_mm_kernel(const uint8_t* __restrict__ W, int64_t row_stride,
                   const __half* __restrict__ Xh, float* Y,
                   float* __restrict__ part, int B, int K, int N,
                   int sb_per_split, const float* R, unsigned* cnt) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char bd_smem[];

    constexpr int SBB = qb::sb_bytes(QT);
    constexpr int RS = (SBB + 15) & ~15;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * BQ_WARPS + warp) * BQ_ROWS;
    // Варпа за краем N (последний блок) работает с нулевыми строками: все
    // варпы блока нужны для общей загрузки плитки X (__syncthreads).

    unsigned char* base = bd_smem + warp * (BQ_ROWS * RS + BQ_ROWS * BQ_WS_LD * 2);
    uint8_t* raw = base;                                         // [16][RS] байт
    __half* ws = reinterpret_cast<__half*>(base + BQ_ROWS * RS);  // [16][BQ_WS_LD]
    // плитка X суперблока [NT*16][BQ_WS_LD] — одна на блок
    __half* xs = reinterpret_cast<__half*>(bd_smem + BQ_WARPS * (BQ_ROWS * RS + BQ_ROWS * BQ_WS_LD * 2));

    const int nsb = K >> 8;
    const int sb0 = blockIdx.y * sb_per_split;
    int sb1 = sb0 + sb_per_split;
    if (sb1 > nsb) sb1 = nsb;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) wmma::fill_fragment(acc[t], 0.0f);

    // Байты суперблока 16 строк грузятся в регистры за один раз (все загрузки
    // независимы), а следующий суперблок — пока считается текущий: память
    // всё время занята запросами. Строки с шагом, не кратным 4, и Q6_K
    // (210 байт) — словами по 2 байта.
    constexpr bool W4 = (SBB % 4) == 0;
    constexpr int WB = W4 ? 4 : 2;                    // байт на загрузку
    constexpr int WPR = SBB / WB;                     // загрузок на строку
    constexpr int NLD = (BQ_ROWS * WPR + 31) / 32;    // загрузок на нить
    const bool w4_ok = W4 && (row_stride % 4) == 0;
    uint32_t pre[NLD];
    auto load_sb = [&](int sb) {
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
            const int i = lane + 32 * j;
            uint32_t val = 0;
            if (i < BQ_ROWS * WPR) {
                const int r = i / WPR, w = i - r * WPR;
                const int n = n0 + r;
                if (n < N) {
                    const uint8_t* src = W + static_cast<int64_t>(n) * row_stride + static_cast<int64_t>(sb) * SBB;
                    if (W4 && w4_ok) {
                        val = __ldg(reinterpret_cast<const uint32_t*>(src) + w);
                    } else if (W4) {
                        const uint16_t* h = reinterpret_cast<const uint16_t*>(src) + 2 * w;
                        val = static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
                    } else {
                        val = __ldg(reinterpret_cast<const uint16_t*>(src) + w);
                    }
                }
            }
            pre[j] = val;
        }
    };
    // плитка X: NT*16 строк × 32 части по 16 байт, на нить — XLD частей
    constexpr int XLD = NT * 16 * 32 / (BQ_WARPS * 32);
    uint4 xpre[XLD];
    auto load_x = [&](int sb) {
#pragma unroll
        for (int j = 0; j < XLD; ++j) {
            const int i = threadIdx.x + j * BQ_WARPS * 32, row = i >> 5, c = i & 31;
            xpre[j] = *reinterpret_cast<const uint4*>(Xh + static_cast<int64_t>(row) * K +
                                                      static_cast<int64_t>(sb) * 256 + c * 8);
        }
    };
    if (sb0 < sb1) {
        load_sb(sb0);
        load_x(sb0);
    }

    for (int sb = sb0; sb < sb1; ++sb) {
        // 1) регистры → общая память
#pragma unroll
        for (int j = 0; j < NLD; ++j) {
            const int i = lane + 32 * j;
            if (i < BQ_ROWS * WPR) {
                const int r = i / WPR, w = i - r * WPR;
                if (W4) *reinterpret_cast<uint32_t*>(raw + r * RS + 4 * w) = pre[j];
                else *reinterpret_cast<uint16_t*>(raw + r * RS + 2 * w) = static_cast<uint16_t>(pre[j]);
            }
        }
        __syncwarp();
        if (sb + 1 < sb1) load_sb(sb + 1);   // в полёте, пока идут шаги 2–3

        // 2) деквантизация в fp16-плитку [16][256]
        if constexpr (QT == qb::QT_Q4_K) {
            // Q4_K: 16 строк × 4 группы по 64 веса = 64 пары, по 2 на нить.
            // Масштабы — раз на 64 веса; кванты — по 4 байта, полубайты в
            // half2 через __byte_perm (0x64XX = 1024 + XX) и hfma2.
            const __half2 k1024 = __float2half2_rn(1024.0f);
#pragma unroll
            for (int pp = 0; pp < 2; ++pp) {
                const int p = lane + 32 * pp, r = p >> 2, g = p & 3;
                const uint8_t* sbp = raw + r * RS;
                const float d = qb::h2f(qb::rd16(sbp)), dmin = qb::h2f(qb::rd16(sbp + 2));
                uint8_t sc, m;
                qb::scale_min_k4(2 * g, sbp + 4, sc, m);
                const __half2 dl = __float2half2_rn(d * sc), ml = __float2half2_rn(-(dmin * m));
                qb::scale_min_k4(2 * g + 1, sbp + 4, sc, m);
                const __half2 dh = __float2half2_rn(d * sc), mh = __float2half2_rn(-(dmin * m));
                const uint32_t* q = reinterpret_cast<const uint32_t*>(sbp + 16 + 32 * g);
                __half* out = ws + r * BQ_WS_LD + 64 * g;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t v = q[w];
                    const uint32_t lo = v & 0x0F0F0F0Fu, hi = (v >> 4) & 0x0F0F0F0Fu;
                    uint32_t t;
                    __half2 a, b, c, e;
                    t = __byte_perm(lo, 0x64646464u, 0x5140); a = *reinterpret_cast<__half2*>(&t);
                    t = __byte_perm(lo, 0x64646464u, 0x5342); b = *reinterpret_cast<__half2*>(&t);
                    t = __byte_perm(hi, 0x64646464u, 0x5140); c = *reinterpret_cast<__half2*>(&t);
                    t = __byte_perm(hi, 0x64646464u, 0x5342); e = *reinterpret_cast<__half2*>(&t);
                    a = __hfma2(__hsub2(a, k1024), dl, ml);
                    b = __hfma2(__hsub2(b, k1024), dl, ml);
                    c = __hfma2(__hsub2(c, k1024), dh, mh);
                    e = __hfma2(__hsub2(e, k1024), dh, mh);
                    uint2 lo2, hi2;
                    lo2.x = *reinterpret_cast<uint32_t*>(&a); lo2.y = *reinterpret_cast<uint32_t*>(&b);
                    hi2.x = *reinterpret_cast<uint32_t*>(&c); hi2.y = *reinterpret_cast<uint32_t*>(&e);
                    *reinterpret_cast<uint2*>(out + 4 * w) = lo2;
                    *reinterpret_cast<uint2*>(out + 32 + 4 * w) = hi2;
                }
            }
        } else {
#pragma unroll 2
            for (int r = 0; r < BQ_ROWS; ++r) {
                float v[8];
                int idx[8];
                qb::dq8<QT>(raw + r * RS, lane, v, idx);
#pragma unroll
                for (int i = 0; i < 8; ++i) ws[r * BQ_WS_LD + idx[i]] = __float2half(v[i]);
            }
        }
        __syncwarp();

        // X суперблока — в общую память блока (4 варпы читают одно и то же);
        // следующую плитку грузим в регистры, пока идёт умножение.
        __syncthreads();
#pragma unroll
        for (int j = 0; j < XLD; ++j) {
            const int i = threadIdx.x + j * BQ_WARPS * 32, row = i >> 5, c = i & 31;
            *reinterpret_cast<uint4*>(xs + row * BQ_WS_LD + c * 8) = xpre[j];
        }
        __syncthreads();
        if (sb + 1 < sb1) load_x(sb + 1);

        // 3) 16 шагов по k: A = W[16 строк × 16 k], B = X^T[16 k × 16 запросов]
        // NT == 1 (до 16 запросов): цикл развёрнут целиком — все 16 загрузок
        // столбцов X уходят разом, а не цепочкой задержек.
#pragma unroll (NT == 1 ? 16 : 4)
        for (int kk = 0; kk < 16; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, ws + kk * 16, BQ_WS_LD);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf;
                wmma::load_matrix_sync(bf, xs + t * 16 * BQ_WS_LD + kk * 16, BQ_WS_LD);
                wmma::mma_sync(acc[t], a, bf, acc[t]);
            }
        }
        __syncwarp();
    }

    // Выход: плитка 16 строк × 16 запросов через общую память (raw свободна).
    float* cs = reinterpret_cast<float*>(raw);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        wmma::store_matrix_sync(cs, acc[t], 16, wmma::mem_col_major);  // cs[c*16 + r]
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int r = e & 15, c = e >> 4;
            const int b = t * 16 + c, n = n0 + r;
            if (b < B && n < N) {
                const float val = cs[e];
                if (part) {
                    part[(static_cast<int64_t>(blockIdx.y) * B + b) * N + n] = val;
                } else {
                    const int64_t i = static_cast<int64_t>(b) * N + n;
                    Y[i] = (R ? R[i] : 0.0f) + val;
                }
            }
        }
        __syncwarp();
    }
    if (part && cnt) bd_splitk_tail(part, Y, R, cnt, B, N);
}

template <int QT, int NT>
void bd_launch_mm(const void* W, int64_t row_stride, const __half* Xh, float* Y, float* part,
                  int B, int K, int N, int splits, int sb_per_split, const float* R, unsigned* cnt,
                  cudaStream_t s) {
    const int smem = bq_smem(QT, NT);
    dim3 grid((N + BQ_WARPS * BQ_ROWS - 1) / (BQ_WARPS * BQ_ROWS), splits);
    bd_quant_mm_kernel<QT, NT><<<grid, BQ_WARPS * 32, smem, s>>>(
        static_cast<const uint8_t*>(W), row_stride, Xh, Y, splits > 1 ? part : nullptr,
        B, K, N, sb_per_split, R, cnt);
}

template <int QT>
void bd_set_attr() {
    cudaFuncSetAttribute(bd_quant_mm_kernel<QT, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, bq_smem(QT, 1));
    cudaFuncSetAttribute(bd_quant_mm_kernel<QT, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, bq_smem(QT, 2));
    cudaFuncSetAttribute(bd_quant_mm_kernel<QT, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, bq_smem(QT, 3));
    cudaFuncSetAttribute(bd_quant_mm_kernel<QT, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, bq_smem(QT, 4));
}

template <int QT>
void bd_launch_mm_nt(int NT, const void* W, int64_t row_stride, const __half* Xh, float* Y,
                     float* part, int B, int K, int N, int splits, int sb_per_split,
                     const float* R, unsigned* cnt, cudaStream_t s) {
    switch (NT) {
        case 1: bd_launch_mm<QT, 1>(W, row_stride, Xh, Y, part, B, K, N, splits, sb_per_split, R, cnt, s); break;
        case 2: bd_launch_mm<QT, 2>(W, row_stride, Xh, Y, part, B, K, N, splits, sb_per_split, R, cnt, s); break;
        case 3: bd_launch_mm<QT, 3>(W, row_stride, Xh, Y, part, B, K, N, splits, sb_per_split, R, cnt, s); break;
        default: bd_launch_mm<QT, 4>(W, row_stride, Xh, Y, part, B, K, N, splits, sb_per_split, R, cnt, s); break;
    }
}

int bd_num_sms() {
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (n <= 0) n = 80;
    }
    return n;
}

}  // namespace

// ----------------------------------------------------------------------------
// Q4_K / Q6_K на mma.m16n8k16 из регистров (B <= 32). Веса не проходят через
// общую память: нить грузит свои байты (4 подряд на плитку, см.
// QuantBlocks.cuh: mma_phys) прямо в регистры фрагмента A и деквантизует их
// там (half2: 0x64XX = 1024 + XX, hfma2). Байты следующего суперблока и
// плитка X грузятся, пока считается текущий. Плитка X [NB*8][264] — общая
// для 4 варп блока. Масштабы Q4_K считает четвёрка нитей одной строки (по 2
// из 8) и раздаёт через shfl.
// ----------------------------------------------------------------------------
namespace {

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }

__device__ __forceinline__ void bd_mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    // до sm_80 ядро не запускается (bd_mma_ok); тело — заглушка
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t ld_u32_2(const uint8_t* p) {   // 2-байтовое выравнивание
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
}

__device__ __forceinline__ int byte_of(uint32_t w0, uint32_t w1, uint32_t w2, int i) {
    const uint32_t w = i < 4 ? w0 : (i < 8 ? w1 : w2);
    return static_cast<int>((w >> (8 * (i & 3))) & 0xFF);
}

// Q4_K: масштаб и минимум подблока s из 12 байт scales
__device__ __forceinline__ uint32_t q4k_dm(float d, float dmin, uint32_t s0, uint32_t s1, uint32_t s2, int s) {
    int sc, m;
    if (s < 4) {
        sc = byte_of(s0, s1, s2, s) & 63;
        m = byte_of(s0, s1, s2, s + 4) & 63;
    } else {
        sc = (byte_of(s0, s1, s2, s + 4) & 0xF) | ((byte_of(s0, s1, s2, s - 4) >> 6) << 4);
        m = (byte_of(s0, s1, s2, s + 4) >> 4) | ((byte_of(s0, s1, s2, s) >> 6) << 4);
    }
    return h2_as_u32(__floats2half2_rn(d * sc, -(dmin * m)));
}

template <int QT> struct MmaRow;

template <> struct MmaRow<12> {      // Q4_K: заголовок, 3 слова масштабов, 8 слов квантов
    uint32_t hdr, s0, s1, s2, q[8];
    __device__ __forceinline__ void load(const uint8_t* sb, int t4) {
        hdr = __ldg(reinterpret_cast<const uint32_t*>(sb));
        s0 = __ldg(reinterpret_cast<const uint32_t*>(sb + 4));
        s1 = __ldg(reinterpret_cast<const uint32_t*>(sb + 8));
        s2 = __ldg(reinterpret_cast<const uint32_t*>(sb + 12));
#pragma unroll
        for (int jp = 0; jp < 8; ++jp)
            q[jp] = __ldg(reinterpret_cast<const uint32_t*>(sb + qb::q4k_qs_off(jp >> 1, jp & 1, t4)));
    }
    __device__ __forceinline__ void zero() {
        hdr = s0 = s1 = s2 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = 0;
    }
};

template <> struct MmaRow<14> {      // Q6_K: ql (h, l0, odd), qh (h, l0), 16 масштабов, d
    uint32_t ql[8], qh[4], sc[4];
    uint16_t d;
    __device__ __forceinline__ void load(const uint8_t* sb, int t4) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ql[i] = ld_u32_2(sb + qb::q6k_ql_off(i >> 2, 16 * ((i >> 1) & 1), i & 1, t4));
#pragma unroll
        for (int i = 0; i < 4; ++i) qh[i] = ld_u32_2(sb + qb::q6k_qh_off(i >> 1, 16 * (i & 1), t4));
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = ld_u32_2(sb + 192 + 4 * i);
        d = __ldg(reinterpret_cast<const uint16_t*>(sb + 208));
    }
    __device__ __forceinline__ void zero() {
#pragma unroll
        for (int i = 0; i < 8; ++i) ql[i] = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) qh[i] = sc[i] = 0;
        d = 0;
    }
};

// Q6_K с суперблоком 212 байт: те же поля, слова выровнены по 4.
template <> struct MmaRow<qb::QT_Q6_KP> : MmaRow<14> {
    __device__ __forceinline__ void load(const uint8_t* sb, int t4) {
        auto w = [&](int off) { return __ldg(reinterpret_cast<const uint32_t*>(sb + off)); };
#pragma unroll
        for (int i = 0; i < 8; ++i) ql[i] = w(qb::q6k_ql_off(i >> 2, 16 * ((i >> 1) & 1), i & 1, t4));
#pragma unroll
        for (int i = 0; i < 4; ++i) qh[i] = w(qb::q6k_qh_off(i >> 1, 16 * (i & 1), t4));
#pragma unroll
        for (int i = 0; i < 4; ++i) sc[i] = w(192 + 4 * i);
        d = __ldg(reinterpret_cast<const uint16_t*>(sb + 208));
    }
};

// пара half2 физических позиций (0,1) и (2,3) из 4 байт 0..63 / 0..15
__device__ __forceinline__ void to_h2(uint32_t bytes, __half2& lo, __half2& hi) {
    lo = u32_as_h2(__byte_perm(bytes, 0x64646464u, 0x5140));
    hi = u32_as_h2(__byte_perm(bytes, 0x64646464u, 0x5342));
}

// cp.async 16 байт глобальная → общая память (sm_80+).
__device__ __forceinline__ void bd_cp_async16(void* smem, const void* gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned sa = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem));
#endif
}
__device__ __forceinline__ void bd_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void bd_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// NB <= 4 (до 32 строк): следующая плитка X — в регистрах; NB 5..8 (33..64
// строк): X идёт через cp.async в двойной буфер общей памяти — веса читаются
// за один проход при любом B до 64, регистры не растут с NB.
template <int QT, int NB>
__global__ void __launch_bounds__(128)
bd_mma_kernel(const uint8_t* __restrict__ W, int64_t row_stride, const __half* __restrict__ Xh,
              float* Y, float* __restrict__ part, int B, int K, int N, int sb_per_split,
              const float* R, unsigned* cnt) {
    extern __shared__ __align__(16) unsigned char bd_mma_smem[];
    __half* xs = reinterpret_cast<__half*>(bd_mma_smem);   // [NB*8][BQ_WS_LD]
    constexpr int SBB = qb::sb_bytes(QT);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
    const int n0 = (blockIdx.x * 4 + warp) * 16;
    const int rA = n0 + gid, rB = n0 + gid + 8;
    const bool okA = rA < N, okB = rB < N;
    const uint8_t* WA = W + static_cast<int64_t>(okA ? rA : 0) * row_stride;
    const uint8_t* WB = W + static_cast<int64_t>(okB ? rB : 0) * row_stride;

    const int nsb = K >> 8;
    const int sb0 = blockIdx.y * sb_per_split;
    int sb1 = sb0 + sb_per_split;
    if (sb1 > nsb) sb1 = nsb;

    float acc[NB][4];
#pragma unroll
    for (int t = 0; t < NB; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;

    constexpr bool CPA = NB > 4;
    constexpr int XLD = NB * 8 * 32 / 128;   // по 16 байт на нить
    constexpr int XS = NB * 8 * BQ_WS_LD;    // half в одном буфере X (CPA)
    uint4 xpre[CPA ? 1 : XLD];
    (void)xpre;
    (void)XS;
    auto load_x = [&](int sb) {
        if constexpr (CPA) {
            __half* dst = xs + ((sb - sb0) & 1) * XS;
#pragma unroll
            for (int j = 0; j < XLD; ++j) {
                const int i = threadIdx.x + j * 128, row = i >> 5, c = i & 31;
                bd_cp_async16(dst + row * BQ_WS_LD + c * 8,
                              Xh + static_cast<int64_t>(row) * K + static_cast<int64_t>(sb) * 256 + c * 8);
            }
            bd_cp_async_commit();
        } else {
#pragma unroll
            for (int j = 0; j < XLD; ++j) {
                const int i = threadIdx.x + j * 128, row = i >> 5, c = i & 31;
                xpre[j] = *reinterpret_cast<const uint4*>(Xh + static_cast<int64_t>(row) * K +
                                                          static_cast<int64_t>(sb) * 256 + c * 8);
            }
        }
    };
    MmaRow<QT> nA, nB;   // следующий суперблок
    auto load_w = [&](int sb) {
        if (okA) nA.load(WA + static_cast<int64_t>(sb) * SBB, t4); else nA.zero();
        if (okB) nB.load(WB + static_cast<int64_t>(sb) * SBB, t4); else nB.zero();
    };
    if (sb0 < sb1) {
        load_w(sb0);
        load_x(sb0);
    }

    for (int sb = sb0; sb < sb1; ++sb) {
        const __half* xc = xs;
        if constexpr (CPA) {
            // следующая плитка — во второй буфер (его прошлое чтение закрыто
            // __syncthreads в конце прошлой итерации), ждём только текущую
            if (sb + 1 < sb1) {
                load_x(sb + 1);
                bd_cp_async_wait<1>();
            } else {
                bd_cp_async_wait<0>();
            }
            __syncthreads();
            xc = xs + ((sb - sb0) & 1) * XS;
        } else {
            __syncthreads();
#pragma unroll
            for (int j = 0; j < XLD; ++j) {
                const int i = threadIdx.x + j * 128, row = i >> 5, c = i & 31;
                *reinterpret_cast<uint4*>(xs + row * BQ_WS_LD + c * 8) = xpre[j];
            }
            __syncthreads();
        }
        const MmaRow<QT> cA = nA, cB = nB;
        if (sb + 1 < sb1) {
            load_w(sb + 1);
            if constexpr (!CPA) load_x(sb + 1);
        }

        auto tile = [&](int kbase, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
#pragma unroll
            for (int t = 0; t < NB; ++t) {
                const uint2 b = *reinterpret_cast<const uint2*>(xc + (t * 8 + gid) * BQ_WS_LD + kbase + 4 * t4);
                bd_mma16816(acc[t], a0, a1, a2, a3, b.x, b.y);
            }
        };

        if constexpr (QT == qb::QT_Q4_K) {
            const __half2 k1024 = __float2half2_rn(1024.0f);
            const float dA = __half2float(__ushort_as_half(cA.hdr & 0xFFFF)), mA = __half2float(__ushort_as_half(cA.hdr >> 16));
            const float dB = __half2float(__ushort_as_half(cB.hdr & 0xFFFF)), mB = __half2float(__ushort_as_half(cB.hdr >> 16));
            // эта нить считает подблоки 2*t4 и 2*t4+1 обеих строк
            const uint32_t pA0 = q4k_dm(dA, mA, cA.s0, cA.s1, cA.s2, 2 * t4);
            const uint32_t pA1 = q4k_dm(dA, mA, cA.s0, cA.s1, cA.s2, 2 * t4 + 1);
            const uint32_t pB0 = q4k_dm(dB, mB, cB.s0, cB.s1, cB.s2, 2 * t4);
            const uint32_t pB1 = q4k_dm(dB, mB, cB.s0, cB.s1, cB.s2, 2 * t4 + 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int src = (lane & ~3) | j;   // подблоки 2j, 2j+1 — у нити t4 = j
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const __half2 PA = u32_as_h2(__shfl_sync(0xFFFFFFFFu, hi ? pA1 : pA0, src));
                    const __half2 PB = u32_as_h2(__shfl_sync(0xFFFFFFFFu, hi ? pB1 : pB0, src));
                    const __half2 dlA = __low2half2(PA), mlA = __high2half2(PA);
                    const __half2 dlB = __low2half2(PB), mlB = __high2half2(PB);
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const uint32_t vA = cA.q[2 * j + p], vB = cB.q[2 * j + p];
                        const uint32_t nA4 = hi ? ((vA >> 4) & 0x0F0F0F0Fu) : (vA & 0x0F0F0F0Fu);
                        const uint32_t nB4 = hi ? ((vB >> 4) & 0x0F0F0F0Fu) : (vB & 0x0F0F0F0Fu);
                        __half2 xa0, xa1, xb0, xb1;
                        to_h2(nA4, xa0, xa1);
                        to_h2(nB4, xb0, xb1);
                        xa0 = __hfma2(__hsub2(xa0, k1024), dlA, mlA);
                        xa1 = __hfma2(__hsub2(xa1, k1024), dlA, mlA);
                        xb0 = __hfma2(__hsub2(xb0, k1024), dlB, mlB);
                        xb1 = __hfma2(__hsub2(xb1, k1024), dlB, mlB);
                        tile(qb::q4k_tile_kbase(j, hi, p), h2_as_u32(xa0), h2_as_u32(xb0), h2_as_u32(xa1),
                             h2_as_u32(xb1));
                    }
                }
            }
        } else {   // Q6_K
            const __half2 k1056 = __float2half2_rn(1056.0f);   // 1024 + 32
            const float dA = __half2float(__ushort_as_half(cA.d)), dB = __half2float(__ushort_as_half(cB.d));
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const uint32_t hA = cA.qh[2 * h + l], hB = cB.qh[2 * h + l];
#pragma unroll
                    for (int qd = 0; qd < 4; ++qd) {
                        const int si = qb::q6k_sc_idx(h, 16 * l, qd);
                        const int scA = static_cast<int8_t>((cA.sc[si >> 2] >> (8 * (si & 3))) & 0xFF);
                        const int scB = static_cast<int8_t>((cB.sc[si >> 2] >> (8 * (si & 3))) & 0xFF);
                        const __half2 sA = __float2half2_rn(dA * scA), sB = __float2half2_rn(dB * scB);
                        const uint32_t lA = cA.ql[4 * h + 2 * l + (qd & 1)], lB = cB.ql[4 * h + 2 * l + (qd & 1)];
                        const uint32_t qA = ((qd >> 1) ? ((lA >> 4) & 0x0F0F0F0Fu) : (lA & 0x0F0F0F0Fu)) |
                                            (((hA >> (2 * qd)) & 0x03030303u) << 4);
                        const uint32_t qB = ((qd >> 1) ? ((lB >> 4) & 0x0F0F0F0Fu) : (lB & 0x0F0F0F0Fu)) |
                                            (((hB >> (2 * qd)) & 0x03030303u) << 4);
                        __half2 xa0, xa1, xb0, xb1;
                        to_h2(qA, xa0, xa1);
                        to_h2(qB, xb0, xb1);
                        xa0 = __hmul2(__hsub2(xa0, k1056), sA);
                        xa1 = __hmul2(__hsub2(xa1, k1056), sA);
                        xb0 = __hmul2(__hsub2(xb0, k1056), sB);
                        xb1 = __hmul2(__hsub2(xb1, k1056), sB);
                        tile(qb::q6k_tile_kbase(h, 16 * l, qd), h2_as_u32(xa0), h2_as_u32(xb0), h2_as_u32(xa1),
                             h2_as_u32(xb1));
                    }
                }
        }
        if constexpr (CPA) __syncthreads();   // буфер X этой итерации прочитан всеми
    }

    // выход: c0,c1 — строка rA, столбцы 2*t4, 2*t4+1; c2,c3 — строка rB
#pragma unroll
    for (int t = 0; t < NB; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int b = t * 8 + 2 * t4 + (e & 1);
            const int n = (e < 2) ? rA : rB;
            if (b < B && n < N) {
                const float val = acc[t][e];
                if (part) {
                    part[(static_cast<int64_t>(blockIdx.y) * B + b) * N + n] = val;
                } else {
                    const int64_t i = static_cast<int64_t>(b) * N + n;
                    Y[i] = (R ? R[i] : 0.0f) + val;
                }
            }
        }
    if (part && cnt) bd_splitk_tail(part, Y, R, cnt, B, N);
}

// m16n8k16 — с sm_80 (Ampere)
bool bd_mma_ok() {
    static int ok = -1;
    if (ok < 0) {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        ok = major >= 8 ? 1 : 0;
    }
    return ok == 1;
}

constexpr int bd_mma_smem_bytes(int nb) { return (nb > 4 ? 2 : 1) * nb * 8 * BQ_WS_LD * 2; }

template <int QT, int NB>
void bd_launch_mma(const void* W, int64_t row_stride, const __half* Xh, float* Y, float* part, int B, int K,
                   int N, int splits, int sb_per_split, const float* R, unsigned* cnt, cudaStream_t s) {
    dim3 grid((N + 63) / 64, splits);
    bd_mma_kernel<QT, NB><<<grid, 128, bd_mma_smem_bytes(NB), s>>>(static_cast<const uint8_t*>(W), row_stride, Xh, Y,
                                                             splits > 1 ? part : nullptr, B, K, N, sb_per_split,
                                                             R, cnt);
}

template <int QT>
void bd_launch_mma_nb(int NB, const void* W, int64_t rs, const __half* X, float* Y, float* part, int B, int K, int N,
                      int splits, int sps, const float* R, unsigned* cnt, cudaStream_t s) {
    switch (NB) {
        case 1: bd_launch_mma<QT, 1>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        case 2: bd_launch_mma<QT, 2>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        case 3: bd_launch_mma<QT, 3>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        case 4: bd_launch_mma<QT, 4>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        case 5: bd_launch_mma<QT, 5>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        case 6: bd_launch_mma<QT, 6>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        case 7: bd_launch_mma<QT, 7>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
        default: bd_launch_mma<QT, 8>(W, rs, X, Y, part, B, K, N, splits, sps, R, cnt, s); break;
    }
}

template <int QT>
void bd_set_attr_mma() {
    cudaFuncSetAttribute(bd_mma_kernel<QT, 5>, cudaFuncAttributeMaxDynamicSharedMemorySize, bd_mma_smem_bytes(5));
    cudaFuncSetAttribute(bd_mma_kernel<QT, 6>, cudaFuncAttributeMaxDynamicSharedMemorySize, bd_mma_smem_bytes(6));
    cudaFuncSetAttribute(bd_mma_kernel<QT, 7>, cudaFuncAttributeMaxDynamicSharedMemorySize, bd_mma_smem_bytes(7));
    cudaFuncSetAttribute(bd_mma_kernel<QT, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, bd_mma_smem_bytes(8));
}


// ----------------------------------------------------------------------------
// Один поток (B = 1). Счёт каждого выхода — тот же, что у bd_mma_kernel<QT, 1>:
// те же плитки k (та же раскладка весов и X по позициям mma), тот же порядок
// суперблоков внутри части split-K, те же части и тот же порядок их сложения
// (R, затем части 0..splits-1). Поэтому ответ запроса побитово один и тот же,
// идёт он один или в батче. Иначе только доставка данных:
//   * X не идёт через общую память: столбец 0 у mma берут 4 нити gid == 0
//     прямо из L1 (X читают все блоки), остальные столбцы — нули;
//     нет двух __syncthreads на суперблок;
//   * блок — плитка 16 строк, варп — часть split-K; части сводятся в общей
//     памяти этого блока: нет буфера частей в глобальной памяти, атомиков,
//     барьера памяти и второго чтения из L2;
//   * до двух матриц одной формы с общим X (k и v, gate и up) — один запуск.
// ----------------------------------------------------------------------------
struct G1Job {
    const uint8_t* W;
    int64_t rs;
    float* Y;
    const float* R;
};
struct G1Args {
    G1Job j[2];
    const __half* X;
    int K, N, splits, sbps, tiles;   // tiles — плиток 16 строк у одной матрицы
    int tpb, wpt;                    // плиток на блок, варп на плитку
    int rsm;                         // байт строки куска весов в общей памяти (путь SM)
    // fuse = 1: блок — одна и та же плитка обеих матриц (gate и up), в конце
    // S = act(Y0) * Y1 и Sh = fp16(S) — как bd_silu_mul_half_kernel (act — SiLU или GELU)
    int fuse, gelu;
    float* S;
    __half* Sh;
};

// Строка суперблока Q4_K из общей памяти (путь SM): слова выровнены по 4.
__device__ __forceinline__ void g1_load_s(MmaRow<qb::QT_Q4_K>& m, const uint8_t* sb, int t4) {
    auto w = [&](int off) { return *reinterpret_cast<const uint32_t*>(sb + off); };
    m.hdr = w(0);
    m.s0 = w(4);
    m.s1 = w(8);
    m.s2 = w(12);
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) m.q[jp] = w(qb::q4k_qs_off(jp >> 1, jp & 1, t4));
}

// Один суперблок: 16 плиток mma строк (gid, gid + 8) на столбец X — та же
// арифметика и тот же порядок плиток, что у bd_mma_kernel.
template <int QT>
__device__ __forceinline__ void g1_sb(const MmaRow<QT>& cA, const MmaRow<QT>& cB, const __half* xs, bool xcol,
                                      int lane, int t4, float* acc) {
    auto tile = [&](int kbase, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        uint2 b = make_uint2(0u, 0u);
        if (xcol) b = __ldg(reinterpret_cast<const uint2*>(xs + kbase));
        bd_mma16816(acc, a0, a1, a2, a3, b.x, b.y);
    };
    if constexpr (QT == qb::QT_Q4_K) {
        const __half2 k1024 = __float2half2_rn(1024.0f);
        const float dA = __half2float(__ushort_as_half(cA.hdr & 0xFFFF)), mA = __half2float(__ushort_as_half(cA.hdr >> 16));
        const float dB = __half2float(__ushort_as_half(cB.hdr & 0xFFFF)), mB = __half2float(__ushort_as_half(cB.hdr >> 16));
        const uint32_t pA0 = q4k_dm(dA, mA, cA.s0, cA.s1, cA.s2, 2 * t4);
        const uint32_t pA1 = q4k_dm(dA, mA, cA.s0, cA.s1, cA.s2, 2 * t4 + 1);
        const uint32_t pB0 = q4k_dm(dB, mB, cB.s0, cB.s1, cB.s2, 2 * t4);
        const uint32_t pB1 = q4k_dm(dB, mB, cB.s0, cB.s1, cB.s2, 2 * t4 + 1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int src = (lane & ~3) | j;
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                const __half2 PA = u32_as_h2(__shfl_sync(0xFFFFFFFFu, hi ? pA1 : pA0, src));
                const __half2 PB = u32_as_h2(__shfl_sync(0xFFFFFFFFu, hi ? pB1 : pB0, src));
                const __half2 dlA = __low2half2(PA), mlA = __high2half2(PA);
                const __half2 dlB = __low2half2(PB), mlB = __high2half2(PB);
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t vA = cA.q[2 * j + p], vB = cB.q[2 * j + p];
                    const uint32_t nA4 = hi ? ((vA >> 4) & 0x0F0F0F0Fu) : (vA & 0x0F0F0F0Fu);
                    const uint32_t nB4 = hi ? ((vB >> 4) & 0x0F0F0F0Fu) : (vB & 0x0F0F0F0Fu);
                    __half2 xa0, xa1, xb0, xb1;
                    to_h2(nA4, xa0, xa1);
                    to_h2(nB4, xb0, xb1);
                    xa0 = __hfma2(__hsub2(xa0, k1024), dlA, mlA);
                    xa1 = __hfma2(__hsub2(xa1, k1024), dlA, mlA);
                    xb0 = __hfma2(__hsub2(xb0, k1024), dlB, mlB);
                    xb1 = __hfma2(__hsub2(xb1, k1024), dlB, mlB);
                    tile(qb::q4k_tile_kbase(j, hi, p), h2_as_u32(xa0), h2_as_u32(xb0), h2_as_u32(xa1),
                         h2_as_u32(xb1));
                }
            }
        }
    } else {   // Q6_K
        const __half2 k1056 = __float2half2_rn(1056.0f);
        const float dA = __half2float(__ushort_as_half(cA.d)), dB = __half2float(__ushort_as_half(cB.d));
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const uint32_t hA = cA.qh[2 * h + l], hB = cB.qh[2 * h + l];
#pragma unroll
                for (int qd = 0; qd < 4; ++qd) {
                    const int si = qb::q6k_sc_idx(h, 16 * l, qd);
                    const int scA = static_cast<int8_t>((cA.sc[si >> 2] >> (8 * (si & 3))) & 0xFF);
                    const int scB = static_cast<int8_t>((cB.sc[si >> 2] >> (8 * (si & 3))) & 0xFF);
                    const __half2 sA = __float2half2_rn(dA * scA), sB = __float2half2_rn(dB * scB);
                    const uint32_t lA = cA.ql[4 * h + 2 * l + (qd & 1)], lB = cB.ql[4 * h + 2 * l + (qd & 1)];
                    const uint32_t qA = ((qd >> 1) ? ((lA >> 4) & 0x0F0F0F0Fu) : (lA & 0x0F0F0F0Fu)) |
                                        (((hA >> (2 * qd)) & 0x03030303u) << 4);
                    const uint32_t qB = ((qd >> 1) ? ((lB >> 4) & 0x0F0F0F0Fu) : (lB & 0x0F0F0F0Fu)) |
                                        (((hB >> (2 * qd)) & 0x03030303u) << 4);
                    __half2 xa0, xa1, xb0, xb1;
                    to_h2(qA, xa0, xa1);
                    to_h2(qB, xb0, xb1);
                    xa0 = __hmul2(__hsub2(xa0, k1056), sA);
                    xa1 = __hmul2(__hsub2(xa1, k1056), sA);
                    xb0 = __hmul2(__hsub2(xb0, k1056), sB);
                    xb1 = __hmul2(__hsub2(xb1, k1056), sB);
                    tile(qb::q6k_tile_kbase(h, 16 * l, qd), h2_as_u32(xa0), h2_as_u32(xb0), h2_as_u32(xa1),
                         h2_as_u32(xb1));
                }
            }
    }
}

// SM = false: веса из глобальной памяти в регистры, следующий суперблок — во
// время счёта текущего. SM = true (только Q4_K): веса — слитными cp.async по
// 16 байт в кольцо общей памяти варпы (16 строк подряд, а не по 16 байт из 8
// строк на загрузку), следующие суперблоки в пути во время счёта.
template <int QT, bool SM>
__global__ void __launch_bounds__(512)
bd_gemv1_kernel(const G1Args a) {
    extern __shared__ __align__(16) unsigned char g1_smem[];
    float* g1_part = reinterpret_cast<float*>(g1_smem);   // [tpb][splits][16]
    constexpr int SBB = qb::sb_bytes(QT);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, t4 = lane & 3;
    const int lt = warp / a.wpt;                       // плитка блока
    // плитка по обеим матрицам: подряд или (fuse) одна и та же у gate и up
    const int gt = a.fuse ? blockIdx.x + lt * a.tiles : blockIdx.x * a.tpb + lt;
    const int job = gt >= a.tiles ? 1 : 0;
    const G1Job J = job ? a.j[1] : a.j[0];
    const int n0 = (gt - job * a.tiles) * 16;
    const bool live = gt < 2 * a.tiles && (job == 0 || J.W != nullptr);
    const int rA = n0 + gid, rB = n0 + gid + 8;
    const bool okA = live && rA < a.N, okB = live && rB < a.N;
    float* part = g1_part + lt * a.splits * 16;
    const int nsb = a.K >> 8;
    const bool xcol = gid == 0;   // столбец 0 mma — единственная строка X
    const int part_bytes = ((a.tpb * a.splits * 16 * 4) + 15) & ~15;
    constexpr int WNBUF = 3;   // суперблоков в кольце варпы (путь SM)
    uint8_t* wbuf = g1_smem + part_bytes + static_cast<int64_t>(warp) * WNBUF * 16 * a.rsm;
    (void)wbuf;   // только путь SM

    for (int sp = live ? warp % a.wpt : a.splits; sp < a.splits; sp += a.wpt) {
        const int sb0 = sp * a.sbps;
        int sb1 = sb0 + a.sbps;
        if (sb1 > nsb) sb1 = nsb;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (SM) {
            static_assert(QT == qb::QT_Q4_K, "путь SM — только Q4_K");
            constexpr int NCH = SBB / 16;   // кусков по 16 байт на строку суперблока
            constexpr int NBUF = WNBUF;
            const int nst = sb1 - sb0;
            auto issue = [&](int st) {
                if (st < nst) {
                    uint8_t* dst = wbuf + (st % NBUF) * 16 * a.rsm;
                    const uint8_t* src = J.W + static_cast<int64_t>(sb0 + st) * SBB;
                    for (int i = lane; i < 16 * NCH; i += 32) {
                        const int r = i / NCH, c = i - r * NCH;
                        if (n0 + r < a.N)
                            bd_cp_async16(dst + r * a.rsm + c * 16, src + static_cast<int64_t>(n0 + r) * J.rs + c * 16);
                    }
                }
                bd_cp_async_commit();   // пустая группа — чтобы счёт групп был один
            };
#pragma unroll
            for (int st = 0; st < NBUF - 1; ++st) issue(st);
            for (int st = 0; st < nst; ++st) {
                issue(st + NBUF - 1);
                bd_cp_async_wait<NBUF - 1>();   // ступень st пришла
                __syncwarp();
                const uint8_t* buf = wbuf + (st % NBUF) * 16 * a.rsm;
                MmaRow<QT> cA, cB;
                if (okA) g1_load_s(cA, buf + gid * a.rsm, t4); else cA.zero();
                if (okB) g1_load_s(cB, buf + (gid + 8) * a.rsm, t4); else cB.zero();
                g1_sb<QT>(cA, cB, a.X + static_cast<int64_t>(sb0 + st) * 256 + 4 * t4, xcol, lane, t4, acc);
                __syncwarp();   // буфер ступени свободен
            }
        } else {
            const uint8_t* WA = J.W + static_cast<int64_t>(okA ? rA : 0) * J.rs;
            const uint8_t* WB = J.W + static_cast<int64_t>(okB ? rB : 0) * J.rs;
            MmaRow<QT> nA, nB;
            auto load_w = [&](int sb) {
                if (okA) nA.load(WA + static_cast<int64_t>(sb) * SBB, t4); else nA.zero();
                if (okB) nB.load(WB + static_cast<int64_t>(sb) * SBB, t4); else nB.zero();
            };
            if (sb0 < sb1) load_w(sb0);
            for (int sb = sb0; sb < sb1; ++sb) {
                const MmaRow<QT> cA = nA, cB = nB;
                if (sb + 1 < sb1) load_w(sb + 1);
                g1_sb<QT>(cA, cB, a.X + static_cast<int64_t>(sb) * 256 + 4 * t4, xcol, lane, t4, acc);
            }
        }
        // c0 — строка gid, c2 — строка gid + 8, столбец 0 (t4 == 0)
        if (t4 == 0) {
            part[sp * 16 + gid] = acc[0];
            part[sp * 16 + gid + 8] = acc[2];
        }
    }
    __syncthreads();
    __shared__ float g1_res[2][16];
    if (threadIdx.x < 16 * a.tpb) {
        const int l = threadIdx.x >> 4, r = threadIdx.x & 15;
        const int g = a.fuse ? blockIdx.x + l * a.tiles : blockIdx.x * a.tpb + l;
        const int jb = g >= a.tiles ? 1 : 0;
        const G1Job JJ = jb ? a.j[1] : a.j[0];
        const int n = (g - jb * a.tiles) * 16 + r;
        if (g < 2 * a.tiles && (jb == 0 || JJ.W != nullptr) && n < a.N) {
            const float* pp = g1_part + l * a.splits * 16;
            float s = JJ.R ? JJ.R[n] : 0.0f;
            for (int k = 0; k < a.splits; ++k) s += pp[k * 16 + r];
            JJ.Y[n] = s;
            if (a.fuse) g1_res[l][r] = s;
        }
    }
    if (a.fuse) {
        __syncthreads();
        const int n = blockIdx.x * 16 + threadIdx.x;
        if (threadIdx.x < 16 && n < a.N) {
            float g = g1_res[0][threadIdx.x];
            float act;
            if (a.gelu) {
                const float c = 0.7978845608028654f;
                float x3 = g * g * g;
                act = 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * x3)));
            } else {
                act = g / (1.0f + expf(-g));
            }
            const float v = act * g1_res[1][threadIdx.x];
            a.S[n] = v;
            a.Sh[n] = __float2half(v);
        }
    }
}

// Число частей split-K — то же правило, что в launch_batched_quant_matmul_res.
void bd_split_plan(int B, int K, int N, const float* workspace, int64_t workspace_floats, int& splits,
                   int& sb_per_split) {
    const int nsb = K / 256;
    const int64_t gx = (N + BQ_WARPS * BQ_ROWS - 1) / (BQ_WARPS * BQ_ROWS);
    const int64_t target = bd_split_target(K, N);
    splits = static_cast<int>((target + gx - 1) / gx);
    if (splits > nsb) splits = nsb;
    if (splits < 1) splits = 1;
    if (splits > 1 && (workspace == nullptr || gx > BD_CNT ||
                       BD_CNT + static_cast<int64_t>(splits) * B * N > workspace_floats)) {
        splits = 1;
    }
    sb_per_split = (nsb + splits - 1) / splits;
    splits = (nsb + sb_per_split - 1) / sb_per_split;
}

bool bd_gemv1_on() {
    static const bool on = [] {
        const char* e = std::getenv("PT_NO_GEMV1");
        return !(e && e[0] == '1');
    }();
    return on && bd_mma_ok();
}

bool bd_gemv1_type_ok(int qt, int64_t rs) {
    return (qt == qb::QT_Q4_K && (rs % 4) == 0) || (qt == qb::QT_Q6_K && (rs % 2) == 0) ||
           (qt == qb::QT_Q6_KP && (rs % 4) == 0);
}

constexpr int BD_G1_SMEM_MAX = 160 * 1024;

void bd_gemv1_set_attr() {
    cudaFuncSetAttribute(bd_gemv1_kernel<qb::QT_Q4_K, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, BD_G1_SMEM_MAX);
}

// njobs = 1 или 2 (матрицы одного типа и формы [N, K] с общим X).
void bd_launch_gemv1(int qt, int njobs, const G1Job* jobs, const __half* X, int K, int N,
                     const float* workspace, int64_t workspace_floats, cudaStream_t s,
                     float* S = nullptr, __half* Sh = nullptr, bool gelu = false) {
    G1Args a{};
    a.fuse = S != nullptr && njobs == 2;
    a.gelu = gelu ? 1 : 0;
    a.S = S;
    a.Sh = Sh;
    for (int i = 0; i < njobs; ++i) a.j[i] = jobs[i];
    a.X = X;
    a.K = K;
    a.N = N;
    bd_split_plan(1, K, N, workspace, workspace_floats, a.splits, a.sbps);
    a.tiles = (N + 15) / 16;
    // Варп на часть split-K; частей больше maxw — варпы берут по нескольку;
    // частей меньше 4 — в блоке несколько плиток (блок не меньше 4 варп).
    // PT_G1_MAXW — наибольшее число варп в блоке (по умолчанию 16).
    static const int maxw = [] {
        const char* e = std::getenv("PT_G1_MAXW");
        const int v = e ? std::atoi(e) : 16;
        return v < 1 ? 1 : (v > 16 ? 16 : v);
    }();
    // Путь SM (только Q4_K, веса и строки выровнены по 16 байт): при частях до
    // PT_G1_SMSB суперблоков (по умолчанию 1: на A100 так быстрее только при
    // одном суперблоке на часть, при 2–4 — регистровый путь; 0 — всегда регистровый).
    static const int smsb = [] {
        const char* e = std::getenv("PT_G1_SMSB");
        return e ? std::atoi(e) : 1;
    }();
    if (a.fuse) {   // плитка gate и та же плитка up в одном блоке
        a.tpb = 2;
        a.wpt = a.splits < (maxw < 8 ? maxw : 8) ? a.splits : (maxw < 8 ? maxw : 8);
    } else if (a.splits >= 4) {
        a.tpb = 1;
        a.wpt = a.splits < maxw ? a.splits : maxw;
    } else {
        a.tpb = 4 / a.splits;
        a.wpt = a.splits;
    }
    const int nw = a.tpb * a.wpt;
    bool sm = a.sbps <= smsb && qt == qb::QT_Q4_K;
    for (int i = 0; i < njobs && sm; ++i)
        sm = (reinterpret_cast<uintptr_t>(jobs[i].W) % 16) == 0 && (jobs[i].rs % 16) == 0;
    const int part_bytes = ((a.tpb * a.splits * 16 * 4) + 15) & ~15;
    const int nbuf = 3;
    a.rsm = ((qb::sb_bytes(qt) + 15) & ~15) + 16;   // +16: строки варпы — в разных банках
    size_t smem = static_cast<size_t>(part_bytes);
    if (sm) {
        smem += static_cast<size_t>(nw) * nbuf * 16 * a.rsm;
        if (smem > static_cast<size_t>(BD_G1_SMEM_MAX)) { sm = false; smem = part_bytes; }
    }
    const int tiles_all = a.tiles * njobs;
    dim3 grid(a.fuse ? a.tiles : (tiles_all + a.tpb - 1) / a.tpb);
    if (qt == qb::QT_Q4_K) {
        if (sm) bd_gemv1_kernel<qb::QT_Q4_K, true><<<grid, nw * 32, smem, s>>>(a);
        else bd_gemv1_kernel<qb::QT_Q4_K, false><<<grid, nw * 32, smem, s>>>(a);
    } else if (qt == qb::QT_Q6_KP) {
        bd_gemv1_kernel<qb::QT_Q6_KP, false><<<grid, nw * 32, smem, s>>>(a);
    } else {
        bd_gemv1_kernel<qb::QT_Q6_K, false><<<grid, nw * 32, smem, s>>>(a);
    }
}

}  // namespace

// ============================================================================
// Публичные функции
// ============================================================================

ATEN_CUDA_API bool batched_quant_supported(uint32_t qtype, int64_t K) {
    return qb::supported(static_cast<int>(qtype)) && K > 0 && (K % 256) == 0;
}

ATEN_CUDA_API int batched_quant_max_batch() { return 64; }

// Есть ли на текущей карте ядро умножения на тензорных ядрах (mma.sync, sm_80+).
ATEN_CUDA_API bool batched_quant_mma_available() { return bd_mma_ok(); }

// Предел общей памяти ядер умножения (до 66 КБ на блок). Вызвать один раз до
// первого запуска и до записи CUDA Graph.
ATEN_CUDA_API void batched_quant_init() {
    bd_set_attr<qb::QT_Q4_K>();
    bd_set_attr<qb::QT_Q5_K>();
    bd_set_attr<qb::QT_Q6_K>();
    bd_set_attr<qb::QT_Q8_0>();
    bd_set_attr<qb::QT_Q4_0>();
    bd_set_attr<qb::QT_F16>();
    if (bd_mma_ok()) {
        bd_set_attr_mma<qb::QT_Q4_K>();
        bd_set_attr_mma<qb::QT_Q6_K>();
        bd_set_attr_mma<qb::QT_Q6_KP>();
        bd_gemv1_set_attr();
    }
}

ATEN_CUDA_API void launch_batch_x_to_half(const float* x, void* xh, int B, int K,
                                          cudaStream_t stream) {
    const int Bpad = (B + 15) & ~15;
    const int64_t n = static_cast<int64_t>(Bpad) * K;
    int blocks = static_cast<int>((n + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    bd_x_to_half_kernel<<<blocks, 256, 0, stream>>>(x, static_cast<__half*>(xh), B, Bpad, K);
}

ATEN_CUDA_API int64_t batched_quant_workspace_floats(int B, int64_t K, int64_t N) {
    // столько же, сколько выберет launch_batched_quant_matmul
    const int nsb = static_cast<int>(K / 256);
    const int64_t gx = (N + BQ_WARPS * BQ_ROWS - 1) / (BQ_WARPS * BQ_ROWS);
    const int64_t target = bd_split_target(K, N);
    int64_t splits = (target + gx - 1) / gx;
    if (splits > nsb) splits = nsb;
    if (splits < 1) splits = 1;
    if (gx > BD_CNT) splits = 1;
    return splits > 1 ? BD_CNT + splits * B * N : 0;
}

// xh — X в fp16 из launch_batch_x_to_half (ВЫЗВАТЬ ПЕРЕД ЭТОЙ ФУНКЦИЕЙ).
// workspace — не меньше batched_quant_workspace_floats(B, K, N) чисел; первые
// BD_CNT (1024) слов — счётчики плиток, ДОЛЖНЫ быть нулями после выделения
// (cudaMemset); ядро само возвращает их в ноль. R — остаток: Y = R + W·X
// (nullptr — без остатка, R == Y — накопление).
ATEN_CUDA_API bool launch_batched_quant_matmul_res(
    uint32_t qtype, const void* W, int64_t row_stride_bytes,
    const void* xh, float* Y, const float* R, float* workspace, int64_t workspace_floats,
    int B, int K, int N, cudaStream_t stream) {
    if (B < 1 || B > 64 || !batched_quant_supported(qtype, K) || N <= 0) return false;
    const int NT = (B + 15) / 16;
    const int nsb = K / 256;
    const int64_t gx = (N + BQ_WARPS * BQ_ROWS - 1) / (BQ_WARPS * BQ_ROWS);
    const int64_t target = bd_split_target(K, N);
    int splits = static_cast<int>((target + gx - 1) / gx);
    if (splits > nsb) splits = nsb;
    if (splits < 1) splits = 1;
    if (splits > 1 && (workspace == nullptr || gx > BD_CNT ||
                       BD_CNT + static_cast<int64_t>(splits) * B * N > workspace_floats)) {
        splits = 1;
    }
    const int sb_per_split = (nsb + splits - 1) / splits;
    splits = (nsb + sb_per_split - 1) / sb_per_split;   // без пустых частей
    float* part = splits > 1 ? workspace + BD_CNT : nullptr;
    // Части сводит последний блок плитки при малом B (без запуска ядра сведения;
    // 1 поток Qwen3-4B на A100: +3.7 %), при большом — отдельное ядро (у одного
    // блока на плитку слишком много сложений: 16 потоков −10 %). Порядок
    // сложения один — результат побитово тот же. PT_BQ_TAIL_MAXB — порог.
    static const int tail_maxb = [] {
        const char* e = std::getenv("PT_BQ_TAIL_MAXB");
        return e ? std::atoi(e) : 4;
    }();

    const __half* X = static_cast<const __half*>(xh);
    // Q4_K / Q6_K — ядро на mma из регистров (sm_80+); PT_BQ_V4=1 — прежнее.
    static const bool v4_only = [] {
        const char* e = std::getenv("PT_BQ_V4");
        return e && e[0] == '1';
    }();
    const int qt = static_cast<int>(qtype);
    // Один поток — своё ядро с той же арифметикой (результат побитово тот же).
    if (B == 1 && !v4_only && bd_gemv1_on() && bd_gemv1_type_ok(qt, row_stride_bytes)) {
        const G1Job jb{static_cast<const uint8_t*>(W), row_stride_bytes, Y, R};
        bd_launch_gemv1(qt, 1, &jb, X, K, N, workspace, workspace_floats, stream);
        return true;
    }
    if (!v4_only && bd_mma_ok() &&
        ((qt == qb::QT_Q4_K && (row_stride_bytes % 4) == 0) || (qt == qb::QT_Q6_K && (row_stride_bytes % 2) == 0) ||
         (qt == qb::QT_Q6_KP && (row_stride_bytes % 4) == 0))) {
        // Любое B до 64 — за один проход по весам; строки X независимы (столбцы
        // mma), так что строка результата не зависит от размера батча.
        const int NB = (B + 7) / 8;
        unsigned* cnt = (part && B <= tail_maxb) ? reinterpret_cast<unsigned*>(workspace) : nullptr;
        if (qt == qb::QT_Q4_K)
            bd_launch_mma_nb<qb::QT_Q4_K>(NB, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream);
        else if (qt == qb::QT_Q6_K)
            bd_launch_mma_nb<qb::QT_Q6_K>(NB, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream);
        else
            bd_launch_mma_nb<qb::QT_Q6_KP>(NB, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream);
        if (part && !cnt) bd_splitk_reduce(part, Y, R, splits, B, N, stream);
        return true;
    }
    unsigned* cnt = (part && B <= tail_maxb) ? reinterpret_cast<unsigned*>(workspace) : nullptr;
    switch (qt) {
        case qb::QT_Q4_K: bd_launch_mm_nt<qb::QT_Q4_K>(NT, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream); break;
        case qb::QT_Q5_K: bd_launch_mm_nt<qb::QT_Q5_K>(NT, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream); break;
        case qb::QT_Q6_K: bd_launch_mm_nt<qb::QT_Q6_K>(NT, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream); break;
        case qb::QT_Q8_0: bd_launch_mm_nt<qb::QT_Q8_0>(NT, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream); break;
        case qb::QT_Q4_0: bd_launch_mm_nt<qb::QT_Q4_0>(NT, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream); break;
        case qb::QT_F16:  bd_launch_mm_nt<qb::QT_F16>(NT, W, row_stride_bytes, X, Y, part, B, K, N, splits, sb_per_split, R, cnt, stream); break;
        default: return false;
    }
    if (part && !cnt) bd_splitk_reduce(part, Y, R, splits, B, N, stream);
    return true;
}

// Один поток, две матрицы одного типа и формы [N, K] с общим x в fp16 (k и v,
// gate и up): Y0 = W0·x, Y1 = W1·x одним запуском; каждый выход побитово как у
// launch_batched_quant_matmul_res с B = 1. false — не поддержано (ничего не запущено).
ATEN_CUDA_API bool launch_quant_gemv1_pair(uint32_t qtype, const void* W0, const void* W1, int64_t row_stride_bytes,
                                           const void* xh, float* Y0, float* Y1, const float* workspace,
                                           int64_t workspace_floats, int K, int N, cudaStream_t stream) {
    static const bool v4_only = [] {
        const char* e = std::getenv("PT_BQ_V4");
        return e && e[0] == '1';
    }();
    const int qt = static_cast<int>(qtype);
    if (v4_only || !bd_gemv1_on() || !bd_gemv1_type_ok(qt, row_stride_bytes) || !batched_quant_supported(qtype, K) ||
        N <= 0)
        return false;
    const G1Job jobs[2] = {{static_cast<const uint8_t*>(W0), row_stride_bytes, Y0, nullptr},
                           {static_cast<const uint8_t*>(W1), row_stride_bytes, Y1, nullptr}};
    bd_launch_gemv1(qt, 2, jobs, static_cast<const __half*>(xh), K, N, workspace, workspace_floats, stream);
    return true;
}

// Q6_K → копия с суперблоком 212 байт (тип QT_Q6_KP): строки по nsb
// суперблоков, в конце суперблока 2 нулевых байта.
__global__ void bd_q6k_pad_kernel(const uint8_t* __restrict__ src, int64_t src_stride, uint8_t* __restrict__ dst,
                                  int64_t rows, int nsb) {
    const int64_t n = rows * nsb * 106;   // половинок по 2 байта на суперблок назначения
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t sbi = i / 106;
        const int h = static_cast<int>(i - sbi * 106);
        const int64_t r = sbi / nsb;
        const int sb = static_cast<int>(sbi - r * nsb);
        uint16_t v = 0;
        if (h < 105) v = *reinterpret_cast<const uint16_t*>(src + r * src_stride + static_cast<int64_t>(sb) * 210 + 2 * h);
        *reinterpret_cast<uint16_t*>(dst + (r * nsb + sb) * 212 + 2 * h) = v;
    }
}

ATEN_CUDA_API void launch_q6k_pad(const void* src, int64_t src_stride, void* dst, int64_t rows, int nsb,
                                  cudaStream_t stream) {
    const int64_t n = rows * nsb * 106;
    int blocks = static_cast<int>((n + 255) / 256);
    if (blocks > 8192) blocks = 8192;
    bd_q6k_pad_kernel<<<blocks, 256, 0, stream>>>(static_cast<const uint8_t*>(src), src_stride,
                                                  static_cast<uint8_t*>(dst), rows, nsb);
}

// Один поток: gate = W0·x, up = W1·x и S = act(gate) * up (Sh — то же в fp16)
// одним запуском; каждый выход побитово как у пары и bd_silu_mul_half_kernel.
ATEN_CUDA_API bool launch_quant_gemv1_pair_silu(uint32_t qtype, const void* W0, const void* W1,
                                                int64_t row_stride_bytes, const void* xh, float* Y0, float* Y1,
                                                float* S, void* Sh, bool gelu, const float* workspace,
                                                int64_t workspace_floats, int K, int N, cudaStream_t stream) {
    static const bool v4_only = [] {
        const char* e = std::getenv("PT_BQ_V4");
        return e && e[0] == '1';
    }();
    static const bool no_fuse = [] {
        const char* e = std::getenv("PT_NO_SILU_FUSE");
        return e && e[0] == '1';
    }();
    const int qt = static_cast<int>(qtype);
    if (no_fuse || v4_only || !bd_gemv1_on() || !bd_gemv1_type_ok(qt, row_stride_bytes) ||
        !batched_quant_supported(qtype, K) || N <= 0 || S == nullptr || Sh == nullptr)
        return false;
    const G1Job jobs[2] = {{static_cast<const uint8_t*>(W0), row_stride_bytes, Y0, nullptr},
                           {static_cast<const uint8_t*>(W1), row_stride_bytes, Y1, nullptr}};
    bd_launch_gemv1(qt, 2, jobs, static_cast<const __half*>(xh), K, N, workspace, workspace_floats, stream, S,
                    static_cast<__half*>(Sh), gelu);
    return true;
}

ATEN_CUDA_API bool launch_batched_quant_matmul(
    uint32_t qtype, const void* W, int64_t row_stride_bytes,
    const void* xh, float* Y, float* workspace, int64_t workspace_floats,
    int B, int K, int N, bool accumulate, cudaStream_t stream) {
    return launch_batched_quant_matmul_res(qtype, W, row_stride_bytes, xh, Y, accumulate ? Y : nullptr, workspace,
                                           workspace_floats, B, K, N, stream);
}

// ----------------------------------------------------------------------------
// RMSNorm строк (та же арифметика и то же дерево сложения, что launch_rms_norm)
// с записью ещё и в fp16 [Bpad, H] для ядра умножения; строки B..Bpad-1 — нули.
// ----------------------------------------------------------------------------
__global__ void bd_rms_norm_half_kernel(const float* __restrict__ input, const float* __restrict__ weight,
                                        float* __restrict__ output, __half* __restrict__ xh, int B, int hidden,
                                        float eps, bool add_one) {
    const int row = blockIdx.x;
    __half* yh = xh + static_cast<int64_t>(row) * hidden;
    if (row >= B) {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) yh[i] = __float2half(0.0f);
        return;
    }
    const float* x = input + static_cast<int64_t>(row) * hidden;
    float* y = output + static_cast<int64_t>(row) * hidden;
    extern __shared__ float bd_rms_sh[];
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float val = x[i];
        local_sum += val * val;
    }
    bd_rms_sh[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) bd_rms_sh[threadIdx.x] += bd_rms_sh[threadIdx.x + s];
        __syncthreads();
    }
    float rms = rsqrtf(bd_rms_sh[0] / hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float w = add_one ? (1.0f + weight[i]) : weight[i];
        const float v = x[i] * rms * w;
        y[i] = v;
        yh[i] = __float2half(v);
    }
}

ATEN_CUDA_API void launch_batch_rms_norm_half(const float* input, const float* weight, float* output, void* xh,
                                              int B, int hidden, float eps, bool add_one, cudaStream_t stream) {
    // размер блока — как в launch_rms_norm (то же дерево сложения)
    int block_size = 256;
    if (hidden > 512) block_size = 512;
    if (hidden > 1024) block_size = 1024;
    if (block_size > hidden) block_size = hidden;
    int bs = 1;
    while (bs < block_size) bs <<= 1;
    if (bs > 1024) bs = 1024;
    const int Bpad = (B + 15) & ~15;
    bd_rms_norm_half_kernel<<<Bpad, bs, bs * sizeof(float), stream>>>(input, weight, output,
                                                                      static_cast<__half*>(xh), B, hidden, eps,
                                                                      add_one);
}

// SiLU(gate)·up (или GeGLU) — формула launch_silu_mul; пишет fp32 и fp16 [Bpad, n].
__global__ void bd_silu_mul_half_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ output, __half* __restrict__ xh, int64_t nvalid,
                                        int64_t npad, bool gelu) {
    for (int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; idx < npad;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (idx >= nvalid) { xh[idx] = __float2half(0.0f); continue; }
        float g = gate[idx];
        float act;
        if (gelu) {
            const float c = 0.7978845608028654f;
            float x3 = g * g * g;
            act = 0.5f * g * (1.0f + tanhf(c * (g + 0.044715f * x3)));
        } else {
            act = g / (1.0f + expf(-g));
        }
        const float v = act * up[idx];
        output[idx] = v;
        xh[idx] = __float2half(v);
    }
}

ATEN_CUDA_API void launch_batch_silu_mul_half(const float* gate, const float* up, float* output, void* xh, int B,
                                              int64_t n, bool gelu, cudaStream_t stream) {
    const int Bpad = (B + 15) & ~15;
    const int64_t npad = static_cast<int64_t>(Bpad) * n;
    int blocks = static_cast<int>((npad + 255) / 256);
    if (blocks > 8192) blocks = 8192;
    bd_silu_mul_half_kernel<<<blocks, 256, 0, stream>>>(gate, up, output, static_cast<__half*>(xh),
                                                         static_cast<int64_t>(B) * n, npad, gelu);
}

// ----------------------------------------------------------------------------
// Префилл: деквантизация весов в fp16 построчно [N, K] (варпа на суперблок:
// 256 значений строки ложатся в свои 512 байт подряд) и HGEMM cuBLAS с
// транспонированными весами. Прежний dequant_q4k_to_fp16 писал столбцами
// (out[k * N + n]) — каждые 2 байта в свою строку кэша.
// ----------------------------------------------------------------------------
template <int QT>
__global__ void bd_dequant_rows_f16_kernel(const uint8_t* __restrict__ W, int64_t rs, __half* __restrict__ out,
                                           int K, int N) {
    constexpr int SBB = qb::sb_bytes(QT);
    const int nsb = K >> 8;
    const int64_t sbi = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sbi >= static_cast<int64_t>(N) * nsb) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = sbi / nsb;
    const int sb = static_cast<int>(sbi % nsb);
    float v[8];
    int idx[8];
    qb::dq8<QT>(W + row * rs + static_cast<int64_t>(sb) * SBB, lane, v, idx);
    __half* o = out + row * K + static_cast<int64_t>(sb) * 256;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[idx[i]] = __float2half(v[i]);
}

ATEN_CUDA_API bool launch_dequant_rows_to_fp16(uint32_t qtype, const void* W, int64_t row_stride_bytes,
                                               void* out_fp16, int K, int N, cudaStream_t stream) {
    if (!batched_quant_supported(qtype, K) || N <= 0) return false;
    const int64_t total = static_cast<int64_t>(N) * (K / 256);
    const int blocks = static_cast<int>((total + 7) / 8);
    const uint8_t* w = static_cast<const uint8_t*>(W);
    __half* o = static_cast<__half*>(out_fp16);
    switch (static_cast<int>(qtype)) {
        case qb::QT_Q4_K: bd_dequant_rows_f16_kernel<qb::QT_Q4_K><<<blocks, 256, 0, stream>>>(w, row_stride_bytes, o, K, N); break;
        case qb::QT_Q5_K: bd_dequant_rows_f16_kernel<qb::QT_Q5_K><<<blocks, 256, 0, stream>>>(w, row_stride_bytes, o, K, N); break;
        case qb::QT_Q6_K: bd_dequant_rows_f16_kernel<qb::QT_Q6_K><<<blocks, 256, 0, stream>>>(w, row_stride_bytes, o, K, N); break;
        case qb::QT_Q8_0: bd_dequant_rows_f16_kernel<qb::QT_Q8_0><<<blocks, 256, 0, stream>>>(w, row_stride_bytes, o, K, N); break;
        case qb::QT_Q4_0: bd_dequant_rows_f16_kernel<qb::QT_Q4_0><<<blocks, 256, 0, stream>>>(w, row_stride_bytes, o, K, N); break;
        case qb::QT_F16:  bd_dequant_rows_f16_kernel<qb::QT_F16><<<blocks, 256, 0, stream>>>(w, row_stride_bytes, o, K, N); break;
        default: return false;
    }
    return true;
}

namespace {
void bd_to_half(const float* src, __half* dst, int64_t n, cudaStream_t s);   // ниже
}  // namespace

// y[M, N] = x[M, K] · W^T, W — fp16 [N, K] построчно; x переводится в fp16 в x_fp16_buf (>= M*K),
// если x_ready == false (иначе x_fp16_buf уже содержит x в fp16).
ATEN_CUDA_API void launch_hgemm_wrows(const void* W_fp16, const float* x, float* y, int M, int K, int N,
                                      void* x_fp16_buf, cudaStream_t stream, bool x_ready) {
    if (!x_ready) bd_to_half(x, static_cast<__half*>(x_fp16_buf), static_cast<int64_t>(M) * K, stream);
    cublasHandle_t h = CuBLASHandle::get();
    cublasSetStream(h, stream);
    const float alpha = 1.0f, beta = 0.0f;
    // столбцовые обозначения cuBLAS: W — [K, N] (lda = K), op T даёт [N, K];
    // x — [K, M] (ldb = K); C = [N, M] (ldc = N) — это y [M, N] построчно.
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W_fp16, CUDA_R_16F, K, x_fp16_buf, CUDA_R_16F, K,
                 &beta, y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

// ----------------------------------------------------------------------------
// Эмбеддинги: x[b] = emb[tokens[b]]
// ----------------------------------------------------------------------------
__global__ void bd_embedding_kernel(const float* __restrict__ emb, float* __restrict__ out,
                                    const int* __restrict__ tokens, int H) {
    const int b = blockIdx.x;
    const float* src = emb + static_cast<int64_t>(tokens[b]) * H;
    float* dst = out + static_cast<int64_t>(b) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

ATEN_CUDA_API void launch_batch_embedding(const float* emb, float* out, const int* d_tokens,
                                          int B, int H, cudaStream_t stream) {
    bd_embedding_kernel<<<B, 256, 0, stream>>>(emb, out, d_tokens, H);
}

// y[b, i] += bias[i]
__global__ void bd_bias_add_kernel(float* __restrict__ y, const float* __restrict__ bias,
                                   int B, int N) {
    const int64_t total = static_cast<int64_t>(B) * N;
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        y[i] += bias[i % N];
    }
}

ATEN_CUDA_API void launch_batch_bias_add(float* y, const float* bias, int B, int N,
                                         cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(B) * N;
    int blocks = static_cast<int>((total + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    bd_bias_add_kernel<<<blocks, 256, 0, stream>>>(y, bias, B, N);
}

// ----------------------------------------------------------------------------
// QK-norm + RoPE + запись K/V в кэш ячейки запроса. Как
// fused_qknorm_rope_kvwrite_graph_kernel, но: сетка (головы, B), позиция
// pos[b], кэш — k_tab[slot[b]] / v_tab[slot[b]] (таблицы данного слоя).
// ----------------------------------------------------------------------------
__device__ __forceinline__ void bd_head_rmsnorm(float* h, const float* w, int head_dim,
                                                float eps, bool add_one, float* red) {
    const int tid = threadIdx.x;
    float local = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) local += h[d] * h[d];
    red[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float rms = rsqrtf(red[0] / head_dim + eps);
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const float ww = add_one ? (1.0f + w[d]) : w[d];
        h[d] = h[d] * rms * ww;
    }
    __syncthreads();
}

__device__ __forceinline__ void bd_rope(float* h, int head_dim, int position, float base,
                                        bool neox, float inv_scale) {
    const int half_dim = head_dim / 2;
    for (int d = threadIdx.x; d < half_dim; d += blockDim.x) {
        const float freq = 1.0f / powf(base, 2.0f * d / head_dim);
        const float theta = position * inv_scale * freq;
        const float c = cosf(theta), s = sinf(theta);
        const int i0 = neox ? d : (2 * d);
        const int i1 = neox ? (d + half_dim) : (2 * d + 1);
        const float x0 = h[i0], x1 = h[i1];
        h[i0] = x0 * c - x1 * s;
        h[i1] = x0 * s + x1 * c;
    }
}

__global__ void bd_qknorm_rope_kvwrite_kernel(
    float* __restrict__ Q, float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    float* const* __restrict__ k_tab, float* const* __restrict__ v_tab,
    const int* __restrict__ slots, const int* __restrict__ pos,
    int n_heads, int n_kv_heads, int head_dim,
    float base, float eps, bool add_one, bool neox, float inv_scale) {
    extern __shared__ float red[];
    const int head = blockIdx.x;
    const int b = blockIdx.y;
    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int position = pos[b];

    if (head < n_heads) {
        float* qh = Q + static_cast<int64_t>(b) * q_dim + head * head_dim;
        if (q_norm_w) bd_head_rmsnorm(qh, q_norm_w, head_dim, eps, add_one, red);
        bd_rope(qh, head_dim, position, base, neox, inv_scale);
    }
    if (head < n_kv_heads) {
        float* kh = K + static_cast<int64_t>(b) * kv_dim + head * head_dim;
        if (k_norm_w) bd_head_rmsnorm(kh, k_norm_w, head_dim, eps, add_one, red);
        bd_rope(kh, head_dim, position, base, neox, inv_scale);
        __syncthreads();
        const int slot = slots[b];
        float* kc = k_tab[slot] + static_cast<int64_t>(position) * kv_dim + head * head_dim;
        float* vc = v_tab[slot] + static_cast<int64_t>(position) * kv_dim + head * head_dim;
        const float* vh = V + static_cast<int64_t>(b) * kv_dim + head * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kc[d] = kh[d];
            vc[d] = vh[d];
        }
    }
}

ATEN_CUDA_API void launch_batch_qknorm_rope_kvwrite(
    float* Q, float* K, const float* V, const float* q_norm_w, const float* k_norm_w,
    float* const* d_k_tab, float* const* d_v_tab, const int* d_slots, const int* d_pos,
    int B, int n_heads, int n_kv_heads, int head_dim, float rope_freq_base, float eps,
    bool add_one, bool neox, float rope_scale, cudaStream_t stream) {
    const int heads = n_heads > n_kv_heads ? n_heads : n_kv_heads;
    const int block = head_dim > 128 ? 256 : 128;
    dim3 grid(heads, B);
    bd_qknorm_rope_kvwrite_kernel<<<grid, block, block * sizeof(float), stream>>>(
        Q, K, V, q_norm_w, k_norm_w, d_k_tab, d_v_tab, d_slots, d_pos,
        n_heads, n_kv_heads, head_dim, rope_freq_base, eps, add_one, neox, 1.0f / rope_scale);
}

// ----------------------------------------------------------------------------
// Flash-decode по ячейкам: внимание запроса b к своим pos[b]+1 позициям.
// Части по 256 позиций; сетка частей фиксирована (max_seq), лишние части
// пустые — так шаг можно записать в CUDA Graph.
// Скалярное произведение q·k считает варпа по head_dim (чтение K подряд).
// ----------------------------------------------------------------------------
__device__ __forceinline__ float bd_block_max(float v, float* wr) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, o));
    if (lane == 0) wr[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        v = (lane < nw) ? wr[lane] : -FLT_MAX;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, o));
    }
    return v;   // верно в нити 0
}

__device__ __forceinline__ float bd_block_sum(float v, float* wr) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    if (lane == 0) wr[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        v = (lane < nw) ? wr[lane] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__global__ void bd_flash_partial_kernel(
    const float* __restrict__ Q, const float* const* __restrict__ k_tab,
    const float* const* __restrict__ v_tab, const int* __restrict__ slots,
    const int* __restrict__ pos, float* __restrict__ pO, float* __restrict__ pL,
    float* __restrict__ pM, int n_heads, int n_kv_heads, int head_dim, int max_splits,
    int chunk_max, float scale) {
    const int split = blockIdx.x, head = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    const int total = pos[b] + 1;
    const int kv_head = head / (n_heads / n_kv_heads);
    const int kv_dim = n_kv_heads * head_dim;
    const int64_t pidx = (static_cast<int64_t>(b) * max_splits + split) * n_heads + head;

    const int nsplit = bd_fd_nsplit(total);
    if (split >= nsplit) return;   // reduce читает только nsplit кусков
    const int lc = (total + nsplit - 1) / nsplit;
    const int t0 = split * lc;
    int t1 = t0 + lc;
    if (t1 > total) t1 = total;
    const int len = t1 - t0;
    if (len <= 0) return;

    extern __shared__ float sm[];
    float* qs = sm;                 // [head_dim]
    float* sc = sm + head_dim;      // [chunk_max]
    float* red = sc + chunk_max;    // [nwarps][head_dim] — суммы p·V по варпам
    __shared__ float wr[32];
    __shared__ float s_max, s_sum;

    const int slot = slots[b];
    const float* Kc = k_tab[slot] + kv_head * head_dim;
    const float* Vc = v_tab[slot] + kv_head * head_dim;
    const float* qh = Q + static_cast<int64_t>(b) * n_heads * head_dim + head * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) qs[d] = qh[d];
    __syncthreads();

    // q·k: варпа на позицию, нити по d — чтение строки K подряд.
    for (int t = warp; t < len; t += nwarps) {
        const float* kr = Kc + static_cast<int64_t>(t0 + t) * kv_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) dot += qs[d] * kr[d];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, o);
        if (lane == 0) sc[t] = dot * scale;
    }
    __syncthreads();

    {
        float m = -FLT_MAX;
        for (int t = tid; t < len; t += blockDim.x) m = fmaxf(m, sc[t]);
        m = bd_block_max(m, wr);
        if (tid == 0) s_max = m;
    }
    __syncthreads();
    for (int t = tid; t < len; t += blockDim.x) sc[t] = expf(sc[t] - s_max);
    __syncthreads();
    {
        float s = 0.0f;
        for (int t = tid; t < len; t += blockDim.x) s += sc[t];
        s = bd_block_sum(s, wr);
        if (tid == 0) s_sum = s;
    }
    __syncthreads();

    // p·V: варпа на свои позиции (t = warp, warp + nwarps, ...), нити по d —
    // строка V читается подряд всей варпой; суммы варп складываются в порядке 0..nwarps-1.
    {
        constexpr int J = BD_HD_MAX / 32;
        float acc[J];
#pragma unroll
        for (int j = 0; j < J; ++j) acc[j] = 0.0f;
        for (int t = warp; t < len; t += nwarps) {
            const float p = sc[t];
            const float* vr = Vc + static_cast<int64_t>(t0 + t) * kv_dim;
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int d = lane + 32 * j;
                if (d < head_dim) acc[j] += p * vr[d];
            }
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const int d = lane + 32 * j;
            if (d < head_dim) red[warp * head_dim + d] = acc[j];
        }
    }
    __syncthreads();
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float o = 0.0f;
        for (int w = 0; w < nwarps; ++w) o += red[w * head_dim + d];
        pO[pidx * head_dim + d] = o;
    }
    if (tid == 0) { pM[pidx] = s_max; pL[pidx] = s_sum; }
}

__global__ void bd_flash_reduce_kernel(const float* __restrict__ pO, const float* __restrict__ pL,
                                       const float* __restrict__ pM, const int* __restrict__ pos,
                                       float* __restrict__ O, int n_heads, int head_dim,
                                       int max_splits, __half* __restrict__ Oh) {
    const int head = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    extern __shared__ float corr[];   // [max_splits]
    __shared__ float wr[32];
    __shared__ float g_max, g_sum;
    const int64_t base = static_cast<int64_t>(b) * max_splits * n_heads;
    int nsp = bd_fd_nsplit(pos[b] + 1);   // куски этого запроса
    if (nsp > max_splits) nsp = max_splits;

    float m = -FLT_MAX;
    for (int s = tid; s < nsp; s += blockDim.x) m = fmaxf(m, pM[base + s * n_heads + head]);
    m = bd_block_max(m, wr);
    if (tid == 0) g_max = m;
    __syncthreads();

    float ts = 0.0f;
    for (int s = tid; s < nsp; s += blockDim.x) {
        const float c = expf(pM[base + s * n_heads + head] - g_max);
        corr[s] = c;
        ts += c * pL[base + s * n_heads + head];
    }
    ts = bd_block_sum(ts, wr);
    if (tid == 0) g_sum = ts;
    __syncthreads();

    const float inv = 1.0f / (g_sum + 1e-10f);
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < nsp; ++s)
            acc += corr[s] * pO[(base + s * n_heads + head) * head_dim + d];
        const int64_t oi = (static_cast<int64_t>(b) * n_heads + head) * head_dim + d;
        O[oi] = acc * inv;
        if (Oh) Oh[oi] = __float2half(acc * inv);
    }
}

// ----------------------------------------------------------------------------
// Внимание при декоде, кусок KV одного запроса для всех G = n_heads / n_kv_heads
// q-голов одной kv-головы (блок — split, kv-голова, запрос; 4 варпы). Строки K
// и V читаются из памяти один раз на группу, а не G раз, и пачками: варпа берёт
// сразу 8 своих позиций (строка — всей варпой по 16 байт на нить), так что
// загрузки не ждут друг друга.
//   1) q·k: G скалярных произведений на позицию, сумма по нитям — xor-сдвигами;
//   2) softmax куска для каждой головы — варпа на голову;
//   3) p·V: варпа — свои позиции, нить — 4 подряд измерения, суммы варп
//      складываются через общую память в порядке 0..3.
// Выход тот же, что у bd_flash_partial_kernel (части O, max, сумма на голову),
// сведение — тем же bd_flash_reduce_kernel.
// ----------------------------------------------------------------------------
constexpr int BD_FG_MAX = 8;   // наибольшее G у ядра группы
constexpr int BD_FG_U = 8;     // позиций варпы за проход

template <int G, int NV>   // NV — float4 на нить по d (head_dim <= 128 * NV)
__global__ void __launch_bounds__(128)
bd_flash_group_kernel(const float* __restrict__ Q, const float* const* __restrict__ k_tab,
                      const float* const* __restrict__ v_tab, const int* __restrict__ slots,
                      const int* __restrict__ pos, float* __restrict__ pO, float* __restrict__ pL,
                      float* __restrict__ pM, int n_heads, int n_kv_heads, int head_dim, int max_splits,
                      int chunk_max, float scale) {
    const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int total = pos[b] + 1;
    const int nsplit = bd_fd_nsplit(total);
    if (split >= nsplit) return;
    const int lc = (total + nsplit - 1) / nsplit;
    const int t0 = split * lc;
    int t1 = t0 + lc;
    if (t1 > total) t1 = total;
    const int len = t1 - t0;
    if (len <= 0) return;

    const int kv_dim = n_kv_heads * head_dim;
    const int hd4 = head_dim >> 2;
    extern __shared__ __align__(16) float fg_sm[];
    float* sc = fg_sm;                      // [G][chunk_max]
    float* red = sc + G * chunk_max;        // [4][G][head_dim]
    __shared__ float s_max[G], s_sum[G];

    const int slot = slots[b];
    const float* Kc = k_tab[slot] + static_cast<int64_t>(kvh) * head_dim;
    const float* Vc = v_tab[slot] + static_cast<int64_t>(kvh) * head_dim;
    const float* qg = Q + (static_cast<int64_t>(b) * n_heads + static_cast<int64_t>(kvh) * G) * head_dim;

    float4 qv[G][NV];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            const int d4 = lane + 32 * v;
            qv[g][v] = d4 < hd4 ? __ldg(reinterpret_cast<const float4*>(qg + g * head_dim) + d4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
        }

    // 1) q·k
    for (int tb = warp * BD_FG_U; tb < len; tb += 4 * BD_FG_U) {
        float4 kk[BD_FG_U][NV];
#pragma unroll
        for (int u = 0; u < BD_FG_U; ++u)
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int d4 = lane + 32 * v;
                kk[u][v] = (tb + u < len && d4 < hd4)
                               ? __ldg(reinterpret_cast<const float4*>(Kc + static_cast<int64_t>(t0 + tb + u) * kv_dim) + d4)
                               : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
        for (int u = 0; u < BD_FG_U; ++u) {
            float dot[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float s = 0.0f;
#pragma unroll
                for (int v = 0; v < NV; ++v)
                    s += qv[g][v].x * kk[u][v].x + qv[g][v].y * kk[u][v].y + qv[g][v].z * kk[u][v].z +
                         qv[g][v].w * kk[u][v].w;
                dot[g] = s;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int g = 0; g < G; ++g) dot[g] += __shfl_xor_sync(0xFFFFFFFFu, dot[g], o);
            if (lane == 0 && tb + u < len) {
#pragma unroll
                for (int g = 0; g < G; ++g) sc[g * chunk_max + tb + u] = dot[g] * scale;
            }
        }
    }
    __syncthreads();

    // 2) softmax куска: варпа на голову
    for (int g = warp; g < G; g += 4) {
        float* s = sc + g * chunk_max;
        float m = -FLT_MAX;
        for (int t = lane; t < len; t += 32) m = fmaxf(m, s[t]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        float sum = 0.0f;
        for (int t = lane; t < len; t += 32) {
            const float e = expf(s[t] - m);
            s[t] = e;
            sum += e;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        if (lane == 0) { s_max[g] = m; s_sum[g] = sum; }
    }
    __syncthreads();

    // 3) p·V: варпа — позиции warp*U + 4U*i .. ; нить — float4 по d
    {
        float4 acc[G][NV];
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int v = 0; v < NV; ++v) acc[g][v] = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int tb = warp * BD_FG_U; tb < len; tb += 4 * BD_FG_U) {
            float4 vv[BD_FG_U][NV];
#pragma unroll
            for (int u = 0; u < BD_FG_U; ++u)
#pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const int d4 = lane + 32 * v;
                    vv[u][v] = (tb + u < len && d4 < hd4)
                                   ? __ldg(reinterpret_cast<const float4*>(Vc + static_cast<int64_t>(t0 + tb + u) * kv_dim) + d4)
                                   : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
            for (int u = 0; u < BD_FG_U; ++u) {
                if (tb + u >= len) break;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float p = sc[g * chunk_max + tb + u];
#pragma unroll
                    for (int v = 0; v < NV; ++v) {
                        acc[g][v].x += p * vv[u][v].x;
                        acc[g][v].y += p * vv[u][v].y;
                        acc[g][v].z += p * vv[u][v].z;
                        acc[g][v].w += p * vv[u][v].w;
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int v = 0; v < NV; ++v) {
                const int d4 = lane + 32 * v;
                if (d4 < hd4) reinterpret_cast<float4*>(red + (warp * G + g) * head_dim)[d4] = acc[g][v];
            }
    }
    __syncthreads();
    for (int i = tid; i < G * head_dim; i += 128) {
        const int g = i / head_dim, d = i - g * head_dim;
        const float o = red[(0 * G + g) * head_dim + d] + red[(1 * G + g) * head_dim + d] +
                        red[(2 * G + g) * head_dim + d] + red[(3 * G + g) * head_dim + d];
        const int64_t pidx = (static_cast<int64_t>(b) * max_splits + split) * n_heads + kvh * G + g;
        pO[pidx * head_dim + d] = o;
    }
    if (tid < G) {
        const int64_t pidx = (static_cast<int64_t>(b) * max_splits + split) * n_heads + kvh * G + tid;
        pM[pidx] = s_max[tid];
        pL[pidx] = s_sum[tid];
    }
}

template <int G, int NV>
void bd_launch_flash_group_nv(dim3 grid, int smem, cudaStream_t s, const float* Q, const float* const* kt,
                              const float* const* vt, const int* slots, const int* pos, float* pO, float* pL,
                              float* pM, int nh, int nkv, int hd, int splits, int chunk_max, float scale) {
    static int attr = 0;
    if (smem > 48 * 1024 && smem > attr) {
        cudaFuncSetAttribute(bd_flash_group_kernel<G, NV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = smem;
    }
    bd_flash_group_kernel<G, NV><<<grid, 128, smem, s>>>(Q, kt, vt, slots, pos, pO, pL, pM, nh, nkv, hd, splits,
                                                         chunk_max, scale);
}

template <int G>
void bd_launch_flash_group(dim3 grid, int smem, cudaStream_t s, const float* Q, const float* const* kt,
                           const float* const* vt, const int* slots, const int* pos, float* pO, float* pL,
                           float* pM, int nh, int nkv, int hd, int splits, int chunk_max, float scale) {
    if (hd <= 128)
        bd_launch_flash_group_nv<G, 1>(grid, smem, s, Q, kt, vt, slots, pos, pO, pL, pM, nh, nkv, hd, splits, chunk_max, scale);
    else
        bd_launch_flash_group_nv<G, 2>(grid, smem, s, Q, kt, vt, slots, pos, pO, pL, pM, nh, nkv, hd, splits, chunk_max, scale);
}

ATEN_CUDA_API int batch_flash_num_splits(int max_seq) { return bd_fd_nsplit(max_seq); }

ATEN_CUDA_API bool launch_batch_flash_decode_xh(
    const float* Q, const float* const* d_k_tab, const float* const* d_v_tab,
    const int* d_slots, const int* d_pos, float* O, float* pO, float* pL, float* pM,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, float scale, void* xh,
    cudaStream_t stream) {
    __half* Oh = static_cast<__half*>(xh);
    if (head_dim < 1 || head_dim > BD_HD_MAX || B < 1) return false;
    const int splits = batch_flash_num_splits(max_seq);
    const int ns_full = bd_fd_nsplit(max_seq);
    int chunk_max = (max_seq + ns_full - 1) / ns_full;   // длиннейший кусок при total <= max_seq
    if (chunk_max < BD_KV_CHUNK) chunk_max = BD_KV_CHUNK;
    const int block = 128;
    // Группа q-голов одной kv-головы — одним блоком (K и V читаются один раз);
    // PT_NO_FLASH_GROUP=1 — прежнее ядро (блок на q-голову).
    static const bool no_group = [] {
        const char* e = std::getenv("PT_NO_FLASH_GROUP");
        return e && e[0] == '1';
    }();
    const int G = n_kv_heads > 0 ? n_heads / n_kv_heads : 0;
    if (!no_group && G >= 1 && G <= BD_FG_MAX && G * n_kv_heads == n_heads && (head_dim % 4) == 0 && head_dim <= 256) {
        dim3 gg(splits, n_kv_heads, B);
        const int smg = (G * chunk_max + 4 * G * head_dim) * sizeof(float);
        switch (G) {
#define BD_FG(n) case n: bd_launch_flash_group<n>(gg, smg, stream, Q, d_k_tab, d_v_tab, d_slots, d_pos, pO, pL, pM, \
                                                  n_heads, n_kv_heads, head_dim, splits, chunk_max, scale); break;
            BD_FG(1) BD_FG(2) BD_FG(3) BD_FG(4) BD_FG(5) BD_FG(6) BD_FG(7) BD_FG(8)
#undef BD_FG
        }
        dim3 g2(n_heads, B);
        bd_flash_reduce_kernel<<<g2, block, splits * sizeof(float), stream>>>(pO, pL, pM, d_pos, O, n_heads,
                                                                               head_dim, splits, Oh);
        return true;
    }
    dim3 g1(splits, n_heads, B);
    const int sm1 = (head_dim + chunk_max + (block / 32) * head_dim) * sizeof(float);
    if (sm1 > 48 * 1024) {
        static int attr_set = 0;
        if (sm1 > attr_set) {
            cudaFuncSetAttribute(bd_flash_partial_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm1);
            attr_set = sm1;
        }
    }
    bd_flash_partial_kernel<<<g1, block, sm1, stream>>>(
        Q, d_k_tab, d_v_tab, d_slots, d_pos, pO, pL, pM, n_heads, n_kv_heads, head_dim,
        splits, chunk_max, scale);
    dim3 g2(n_heads, B);
    bd_flash_reduce_kernel<<<g2, block, splits * sizeof(float), stream>>>(
        pO, pL, pM, d_pos, O, n_heads, head_dim, splits, Oh);
    return true;
}

ATEN_CUDA_API bool launch_batch_flash_decode(
    const float* Q, const float* const* d_k_tab, const float* const* d_v_tab,
    const int* d_slots, const int* d_pos, float* O, float* pO, float* pL, float* pM,
    int B, int n_heads, int n_kv_heads, int head_dim, int max_seq, float scale,
    cudaStream_t stream) {
    return launch_batch_flash_decode_xh(Q, d_k_tab, d_v_tab, d_slots, d_pos, O, pO, pL, pM, B, n_heads, n_kv_heads,
                                        head_dim, max_seq, scale, nullptr, stream);
}

// ----------------------------------------------------------------------------
// Штраф повторов + argmax по строкам логитов (жадный выбор на карте).
// pen_tok[b][0..pen_cnt[b]) — уникальные токены окна; штраф как в
// apply_repeat_penalty: l>0 → l/p, иначе l*p (логиты меняются на месте, чтобы
// строку можно было отдать и в выборку с температурой). argmax без NaN,
// при равенстве — меньший индекс; все NaN / -inf → -1.
// ----------------------------------------------------------------------------
// Штраф повторов и argmax в два шага: части словаря — по блокам (штраф
// применяет блок, чья часть содержит токен), затем сведение частей. Правило то
// же, что у прежнего ядра на один блок: NaN пропускаются, при равенстве —
// меньший номер, наибольшее -inf (или пусто) — -1.
constexpr int BD_AM_PARTS = 96;

__device__ __forceinline__ bool bd_am_better(float ov, int oi, float mv, int mi) {
    return oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi));
}

__global__ void bd_penalty_argmax_part_kernel(float* __restrict__ logits, int V,
                                              const int* __restrict__ pen_tok,
                                              const int* __restrict__ pen_cnt,
                                              const float* __restrict__ pen, int pen_max,
                                              float* __restrict__ pv, int* __restrict__ pi) {
    const int part = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int per = (V + gridDim.x - 1) / gridDim.x;
    const int i0 = part * per;
    int i1 = i0 + per;
    if (i1 > V) i1 = V;
    float* row = logits + static_cast<int64_t>(b) * V;
    const float p = pen[b];
    const int cnt = pen_cnt[b];
    if (p > 1.0f) {
        for (int i = tid; i < cnt; i += blockDim.x) {
            const int t = pen_tok[b * pen_max + i];
            if (t >= i0 && t < i1) {
                const float l = row[t];
                row[t] = l > 0.0f ? l / p : l * p;
            }
        }
    }
    __syncthreads();
    float best = 0.0f;
    int bi = -1;
    for (int i = i0 + tid; i < i1; i += blockDim.x) {
        const float v = row[i];
        if (isnan(v)) continue;
        if (bi < 0 || v > best) { best = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (bd_am_better(ov, oi, best, bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = best; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bx = si[0];
        for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w)
            if (bd_am_better(sv[w], si[w], bv, bx)) { bv = sv[w]; bx = si[w]; }
        pv[b * gridDim.x + part] = bv;
        pi[b * gridDim.x + part] = bx;
    }
}

__global__ void bd_argmax_reduce_kernel(const float* __restrict__ pv, const int* __restrict__ pi, int parts,
                                        int* __restrict__ out) {
    const int b = blockIdx.x, lane = threadIdx.x;
    float best = 0.0f;
    int bi = -1;
    for (int k = lane; k < parts; k += 32)
        if (bd_am_better(pv[b * parts + k], pi[b * parts + k], best, bi)) { best = pv[b * parts + k]; bi = pi[b * parts + k]; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (bd_am_better(ov, oi, best, bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) {
        int r = bi;
        if (r >= 0 && best == __int_as_float(0xff800000)) r = -1;
        out[b] = r;
    }
}

ATEN_CUDA_API void launch_batch_penalty_argmax(float* logits, int B, int V, const int* d_pen_tok,
                                               const int* d_pen_cnt, const float* d_pen,
                                               int pen_max, int* d_out, cudaStream_t stream) {
    // буфер частей (вне CUDA Graph: argmax запускается после графа шага)
    static float* pv = nullptr;
    static int* pi = nullptr;
    static int cap = 0;
    if (B * BD_AM_PARTS > cap) {
        if (pv) { cudaFree(pv); cudaFree(pi); }
        cap = B * BD_AM_PARTS;
        cudaMalloc(&pv, cap * sizeof(float));
        cudaMalloc(&pi, cap * sizeof(int));
    }
    bd_penalty_argmax_part_kernel<<<dim3(BD_AM_PARTS, B), 256, 0, stream>>>(logits, V, d_pen_tok, d_pen_cnt, d_pen,
                                                                           pen_max, pv, pi);
    bd_argmax_reduce_kernel<<<B, 32, 0, stream>>>(pv, pi, BD_AM_PARTS, d_out);
}

// ============================================================================
// Внимание префилла на тензорных ядрах: S = Q·Kᵀ (cuBLAS, fp16 → fp32),
// softmax с причинной маской, O = P·V (cuBLAS, fp16 → fp32). Прежнее ядро
// (launch_causal_attention) считало каждую пару «запрос-ключ» скалярно в
// одной нити: 89 % префилла промпта в 2000 токенов. Запросы — кусками, чтобы
// оценки помещались в ~256 МБ; ключи куска — только до последней позиции
// куска (причинность). GQA — пачками cuBLAS по KV-головам, по разу на голову
// внутри группы.
// ============================================================================
namespace {

__global__ void bd_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        dst[i] = __float2half(src[i]);
}

void bd_to_half(const float* src, __half* dst, int64_t n, cudaStream_t s) {
    int blocks = static_cast<int>((n + 255) / 256);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    bd_f32_to_f16_kernel<<<blocks, 256, 0, s>>>(src, dst, n);
}

// ----------------------------------------------------------------------------
// Внимание префилла без матрицы оценок в глобальной памяти: блок — 64 запроса
// одной головы (4 варпы по 16 строк), плитки по 64 ключа, Q·Kᵀ и P·V на
// тензорных ядрах (wmma fp16, накопление fp32). Два прохода по ключам:
// 1) максимум и сумма exp по строке; 2) точные веса P = exp(s - m) / l (fp16,
// как у прежнего пути) и O += P·V. Накопитель O не пересчитывается — softmax
// точный. Видимость: запрос на позиции p видит ключи [lo, p], lo — окно swa.
// ----------------------------------------------------------------------------
constexpr int FA_BQ = 64, FA_BK = 64, FA_SLD = FA_BK + 4, FA_PLD = FA_BK + 8;

template <int HD>
__host__ __device__ constexpr int fa_smem_bytes() {
    return 3 * FA_BQ * (HD + 8) * 2          // Q, K, V (half)
           + 4 * 16 * FA_SLD * 4             // оценки по варпам (float)
           + 4 * 16 * FA_PLD * 2;            // веса по варпам (half)
}

template <int HD>
__global__ void __launch_bounds__(128)
bd_fa_prefill_kernel(const __half* __restrict__ Qh, const __half* __restrict__ Kh, const __half* __restrict__ Vh,
                     float* __restrict__ O, int S, int n_heads, int n_kv_heads, int past, float scale, int swa) {
    using namespace nvcuda;
    constexpr int HDP = HD + 8;
    constexpr int NT = HD / 16;
    extern __shared__ __align__(128) unsigned char fa_smem[];
    __half* Qs = reinterpret_cast<__half*>(fa_smem);
    __half* Ks = Qs + FA_BQ * HDP;
    __half* Vs = Ks + FA_BK * HDP;
    float* Ss = reinterpret_cast<float*>(Vs + FA_BK * HDP);
    __half* Ps = reinterpret_cast<__half*>(Ss + 4 * 16 * FA_SLD);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q0 = blockIdx.x * FA_BQ, h = blockIdx.y;
    const int g = h / (n_heads / n_kv_heads);
    const int64_t q_dim = static_cast<int64_t>(n_heads) * HD, kv_dim = static_cast<int64_t>(n_kv_heads) * HD;
    const int T = past + S;
    float* Sw = Ss + warp * 16 * FA_SLD;
    __half* Pw = Ps + warp * 16 * FA_PLD;

    // плитка Q (строки за S — нули)
    constexpr int VPR = HD / 8;   // uint4 на строку
    for (int i = tid; i < FA_BQ * VPR; i += 128) {
        const int r = i / VPR, c = i % VPR;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (q0 + r < S) v = *reinterpret_cast<const uint4*>(Qh + static_cast<int64_t>(q0 + r) * q_dim + h * HD + c * 8);
        *reinterpret_cast<uint4*>(Qs + r * HDP + c * 8) = v;
    }
    auto load_kv = [&](__half* dst, const __half* src, int kt) {
        for (int i = tid; i < FA_BK * VPR; i += 128) {
            const int r = i / VPR, c = i % VPR;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (kt + r < T) v = *reinterpret_cast<const uint4*>(src + static_cast<int64_t>(kt + r) * kv_dim + g * HD + c * 8);
            *reinterpret_cast<uint4*>(dst + r * HDP + c * 8) = v;
        }
    };

    // строка этой пары нитей: r = lane / 2, столбцы (lane & 1) * 32 .. + 31
    const int r = lane >> 1, c0 = (lane & 1) * 32;
    const int qi = q0 + warp * 16 + r;
    const bool row_ok = qi < S;
    const int p = past + qi;
    const int lo = (swa > 0 && p - swa + 1 > 0) ? p - swa + 1 : 0;

    // ключи блока: от окна первой строки до последней видимой позиции
    const int qlast = min(q0 + FA_BQ, S) - 1;
    const int p_first = past + q0;
    const int k_lo = (swa > 0 && p_first - swa + 1 > 0) ? p_first - swa + 1 : 0;
    const int k_hi = past + qlast;
    const int kt_begin = k_lo / FA_BK * FA_BK;

    // оценки варпы 16 × 64 в Sw (без масштаба)
    auto scores = [&]() {
#pragma unroll
        for (int n = 0; n < FA_BK / 16; ++n) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, Qs + warp * 16 * HDP + k * 16, HDP);
                wmma::load_matrix_sync(b, Ks + n * 16 * HDP + k * 16, HDP);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(Sw + n * 16, acc, FA_SLD, wmma::mem_row_major);
        }
        __syncwarp();
    };

    // проход 1: максимум m и сумма l по строке (одинаковы у пары нитей)
    float m = -FLT_MAX, l = 0.0f;
    for (int kt = kt_begin; kt <= k_hi; kt += FA_BK) {
        __syncthreads();
        load_kv(Ks, Kh, kt);
        __syncthreads();
        scores();
        float tm = -FLT_MAX;
        for (int j = 0; j < 32; ++j) {
            const int t = kt + c0 + j;
            if (row_ok && t >= lo && t <= p) tm = fmaxf(tm, Sw[r * FA_SLD + c0 + j] * scale);
        }
        tm = fmaxf(tm, __shfl_xor_sync(0xFFFFFFFFu, tm, 1));
        const float mn = fmaxf(m, tm);
        float ts = 0.0f;
        if (mn > -FLT_MAX)
            for (int j = 0; j < 32; ++j) {
                const int t = kt + c0 + j;
                if (row_ok && t >= lo && t <= p) ts += expf(Sw[r * FA_SLD + c0 + j] * scale - mn);
            }
        ts += __shfl_xor_sync(0xFFFFFFFFu, ts, 1);
        if (mn > -FLT_MAX) {
            l = (m > -FLT_MAX ? l * expf(m - mn) : 0.0f) + ts;
            m = mn;
        }
        __syncwarp();
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;

    // проход 2: P = exp(s - m) / l, O += P·V
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) wmma::fill_fragment(o[n], 0.0f);
    for (int kt = kt_begin; kt <= k_hi; kt += FA_BK) {
        __syncthreads();
        load_kv(Ks, Kh, kt);
        load_kv(Vs, Vh, kt);
        __syncthreads();
        scores();
        for (int j = 0; j < 32; ++j) {
            const int t = kt + c0 + j;
            float w = 0.0f;
            if (row_ok && t >= lo && t <= p) w = expf(Sw[r * FA_SLD + c0 + j] * scale - m) * inv;
            Pw[r * FA_PLD + c0 + j] = __float2half(w);
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < FA_BK / 16; ++k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, Pw + k * 16, FA_PLD);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
                wmma::load_matrix_sync(b, Vs + k * 16 * HDP + n * 16, HDP);
                wmma::mma_sync(o[n], a, b, o[n]);
            }
        }
    }

    // выход: через общую память (K и V больше не нужны), строки за S не пишутся
    __syncthreads();
    constexpr int OLD = HD + 4;
    float* Ow = reinterpret_cast<float*>(Ks) + warp * 16 * OLD;
#pragma unroll
    for (int n = 0; n < NT; ++n) wmma::store_matrix_sync(Ow + n * 16, o[n], OLD, wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 16 * HD; i += 32) {
        const int rr = i / HD, d = i % HD;
        const int q = q0 + warp * 16 + rr;
        if (q < S) O[static_cast<int64_t>(q) * q_dim + h * HD + d] = Ow[rr * OLD + d];
    }
}

template <int HD>
void fa_launch(const __half* Qh, const __half* Kh, const __half* Vh, float* O, int S, int nh, int nkv, int past,
               float scale, int swa, cudaStream_t s) {
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(bd_fa_prefill_kernel<HD>, cudaFuncAttributeMaxDynamicSharedMemorySize, fa_smem_bytes<HD>());
        attr = true;
    }
    dim3 grid((S + FA_BQ - 1) / FA_BQ, nh);
    bd_fa_prefill_kernel<HD><<<grid, 128, fa_smem_bytes<HD>(), s>>>(Qh, Kh, Vh, O, S, nh, nkv, past, scale, swa);
}

// строка оценок (h, i): позиция запроса p = qpos0 + i видит ключи [lo, p]
__global__ void bd_prefill_softmax_kernel(const float* __restrict__ Sb, __half* __restrict__ Pb, int Cc,
                                          int Teff, int Tld, int qpos0, int swa) {
    const int i = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int64_t row = (static_cast<int64_t>(h) * Cc + i) * Tld;
    const int p = qpos0 + i;
    const int hi = p < Teff - 1 ? p : Teff - 1;
    const int lo = (swa > 0 && p - swa + 1 > 0) ? p - swa + 1 : 0;
    __shared__ float wr[32];
    __shared__ float s_max, s_sum;
    float m = -FLT_MAX;
    for (int j = lo + tid; j <= hi; j += blockDim.x) m = fmaxf(m, Sb[row + j]);
    m = bd_block_max(m, wr);
    if (tid == 0) s_max = m;
    __syncthreads();
    float sum = 0.0f;
    for (int j = lo + tid; j <= hi; j += blockDim.x) sum += expf(Sb[row + j] - s_max);
    sum = bd_block_sum(sum, wr);
    if (tid == 0) s_sum = sum;
    __syncthreads();
    const float inv = 1.0f / s_sum;
    for (int j = tid; j < Tld; j += blockDim.x) {
        const float v = (j >= lo && j <= hi) ? expf(Sb[row + j] - s_max) * inv : 0.0f;
        Pb[row + j] = __float2half(v);
    }
}

}  // namespace

ATEN_CUDA_API bool launch_prefill_attention(const float* Q, const float* K, const float* V, float* O,
                                            int S, int T, int n_heads, int n_kv_heads, int head_dim,
                                            int past, float scale, int swa, void** ws, size_t* ws_cap,
                                            cudaStream_t stream) {
    if (S < 1 || T < S || n_kv_heads < 1 || n_heads % n_kv_heads != 0 || past != T - S) return false;
    const int grp = n_heads / n_kv_heads;
    const int64_t q_dim = static_cast<int64_t>(n_heads) * head_dim;
    const int64_t kv_dim = static_cast<int64_t>(n_kv_heads) * head_dim;
    auto al = [](size_t b) { return (b + 255) & ~size_t(255); };

    // потоковое ядро (head_dim 64/96/128, sm_80+); PT_PREFILL_ATTN_CUBLAS=1 — прежний путь
    static const bool force_cublas = [] {
        const char* e = std::getenv("PT_PREFILL_ATTN_CUBLAS");
        return e && e[0] == '1';
    }();
    if (!force_cublas && bd_mma_ok() && (head_dim == 64 || head_dim == 96 || head_dim == 128)) {
        const size_t qh = static_cast<size_t>(S) * q_dim, kh = static_cast<size_t>(T) * kv_dim;
        const size_t need = al(qh * 2) + 2 * al(kh * 2);
        if (*ws_cap < need) {
            if (*ws) cudaFree(*ws);
            *ws = nullptr;
            *ws_cap = 0;
            if (cudaMalloc(ws, need) != cudaSuccess) {
                *ws = nullptr;
                cudaGetLastError();
                return false;
            }
            *ws_cap = need;
        }
        char* base = static_cast<char*>(*ws);
        __half* Qh = reinterpret_cast<__half*>(base);
        __half* Kh = reinterpret_cast<__half*>(base + al(qh * 2));
        __half* Vh = reinterpret_cast<__half*>(base + al(qh * 2) + al(kh * 2));
        bd_to_half(Q, Qh, static_cast<int64_t>(qh), stream);
        bd_to_half(K, Kh, static_cast<int64_t>(kh), stream);
        bd_to_half(V, Vh, static_cast<int64_t>(kh), stream);
        switch (head_dim) {
            case 64: fa_launch<64>(Qh, Kh, Vh, O, S, n_heads, n_kv_heads, past, scale, swa, stream); break;
            case 96: fa_launch<96>(Qh, Kh, Vh, O, S, n_heads, n_kv_heads, past, scale, swa, stream); break;
            default: fa_launch<128>(Qh, Kh, Vh, O, S, n_heads, n_kv_heads, past, scale, swa, stream); break;
        }
        return true;
    }

    const int Tld_max = (T + 7) & ~7;
    // кусок запросов: оценки fp32 + вероятности fp16 ≤ ~256 МБ
    const int64_t budget = int64_t(256) << 20;
    int64_t C = budget / (static_cast<int64_t>(n_heads) * Tld_max * 6);
    if (C >= 16) C = C / 16 * 16;
    if (C < 1) C = 1;
    if (C > S) C = S;
    const size_t qh = static_cast<size_t>(S) * q_dim, kh = static_cast<size_t>(T) * kv_dim;
    const size_t sc = static_cast<size_t>(n_heads) * C * Tld_max;
    const size_t need = al(qh * 2) + 2 * al(kh * 2) + al(sc * 4) + al(sc * 2);
    if (*ws_cap < need) {
        if (*ws) cudaFree(*ws);
        *ws = nullptr;
        *ws_cap = 0;
        if (cudaMalloc(ws, need) != cudaSuccess) {
            *ws = nullptr;
            cudaGetLastError();
            return false;
        }
        *ws_cap = need;
    }
    char* base = static_cast<char*>(*ws);
    __half* Qh = reinterpret_cast<__half*>(base);
    __half* Kh = reinterpret_cast<__half*>(base + al(qh * 2));
    __half* Vh = reinterpret_cast<__half*>(base + al(qh * 2) + al(kh * 2));
    float* Sb = reinterpret_cast<float*>(base + al(qh * 2) + 2 * al(kh * 2));
    __half* Pb = reinterpret_cast<__half*>(base + al(qh * 2) + 2 * al(kh * 2) + al(sc * 4));

    bd_to_half(Q, Qh, static_cast<int64_t>(qh), stream);
    bd_to_half(K, Kh, static_cast<int64_t>(kh), stream);
    bd_to_half(V, Vh, static_cast<int64_t>(kh), stream);

    cublasHandle_t handle = CuBLASHandle::get();
    cublasSetStream(handle, stream);
    const float one = 1.0f, zero = 0.0f;
    for (int c0 = 0; c0 < S; c0 += static_cast<int>(C)) {
        const int Cc = static_cast<int>(std::min<int64_t>(C, S - c0));
        const int Teff = past + c0 + Cc;            // ключи, видимые куску
        const int Tld = (Teff + 7) & ~7;
        const long long sh = static_cast<long long>(Cc) * Tld;   // шаг головы в Sb/Pb
        for (int r = 0; r < grp; ++r) {
            // Sᵀ[Teff × Cc] = K_g[Teff × hd] · Q_hᵀ, по KV-головам g (h = g*grp + r)
            if (cublasGemmStridedBatchedEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, Teff, Cc, head_dim, &scale,
                    Kh, CUDA_R_16F, static_cast<int>(kv_dim), head_dim,
                    Qh + static_cast<int64_t>(c0) * q_dim + static_cast<int64_t>(r) * head_dim, CUDA_R_16F,
                    static_cast<int>(q_dim), static_cast<long long>(grp) * head_dim, &zero,
                    Sb + r * sh, CUDA_R_32F, Tld, grp * sh, n_kv_heads, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        bd_prefill_softmax_kernel<<<dim3(Cc, n_heads), 256, 0, stream>>>(Sb, Pb, Cc, Teff, Tld, past + c0, swa);
        for (int r = 0; r < grp; ++r) {
            // Oᵀ[hd × Cc] = V_gᵀ[hd × Teff] · P_hᵀ[Teff × Cc]
            if (cublasGemmStridedBatchedEx(
                    handle, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, Cc, Teff, &one,
                    Vh, CUDA_R_16F, static_cast<int>(kv_dim), head_dim,
                    Pb + r * sh, CUDA_R_16F, Tld, grp * sh, &zero,
                    O + static_cast<int64_t>(c0) * q_dim + static_cast<int64_t>(r) * head_dim, CUDA_R_32F,
                    static_cast<int>(q_dim), static_cast<long long>(grp) * head_dim, n_kv_heads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
    }
    return true;
}

}  // namespace cuda
}  // namespace at
