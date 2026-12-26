// ============================================================================
// CUDAIndexing.cu — strided copy, selection, scan, sort and dropout on the GPU
// ============================================================================
// Structural kernels move elements of any dtype by size (1, 2, 4, 8, 16 bytes) and take strides, so
// transposed, narrowed and expanded views are handled without a detour through host memory.
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <algorithm>
#include <type_traits>

#include <cub/device/device_radix_sort.cuh>

#include "aten/src/ATen/cuda/CUDAOps.h"
#include "c10/core/ScalarType.h"

namespace at {
namespace cuda {
namespace indexing_kernels {

constexpr int kBlock = 256;

inline int blocks_for(int64_t n) {
    const int64_t b = (n + kBlock - 1) / kBlock;
    return static_cast<int>(b < 65535 ? b : 65535);
}

struct Bytes16 { uint64_t lo, hi; };

// Element offsets of operand `K` arrays at linear position i (row-major over the loop sizes).
template <int K>
__device__ __forceinline__ void offsets_at(const StridedLoop& l, int64_t i, int64_t (&off)[K]) {
    for (int k = 0; k < K; ++k) off[k] = 0;
    if (l.numel <= 0xFFFFFFFFLL) {   // 32-bit division is several times cheaper
        uint32_t r = static_cast<uint32_t>(i);
        for (int d = l.ndim - 1; d >= 0; --d) {
            const uint32_t s = static_cast<uint32_t>(l.size[d]), q = r / s, c = r - q * s;
            for (int k = 0; k < K; ++k) off[k] += c * l.stride[k][d];
            r = q;
        }
    } else {
        for (int d = l.ndim - 1; d >= 0; --d) {
            const int64_t q = i / l.size[d], c = i - q * l.size[d];
            for (int k = 0; k < K; ++k) off[k] += c * l.stride[k][d];
            i = q;
        }
    }
}

template <typename T>
__global__ void strided_copy_kernel(StridedLoop l, T* dst, const T* src) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < l.numel; i += step) {
        int64_t o[2]; offsets_at<2>(l, i, o);
        dst[o[0]] = src[o[1]];
    }
}

template <typename T>
__global__ void where_kernel(StridedLoop l, T* dst, const uint8_t* cond, const T* a, const T* b) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < l.numel; i += step) {
        int64_t o[4]; offsets_at<4>(l, i, o);
        dst[o[0]] = cond[o[1]] ? a[o[2]] : b[o[3]];
    }
}

template <typename T>
__global__ void masked_fill_kernel(StridedLoop l, T* dst, const uint8_t* mask, const T* src, T value) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < l.numel; i += step) {
        int64_t o[3]; offsets_at<3>(l, i, o);
        dst[o[0]] = mask[o[1]] ? value : src[o[2]];
    }
}

// Operands: 0 = dst, 1 = index, 2 = src (its stride along the gathered dimension is 0 in the loop).
template <typename T>
__global__ void gather_kernel(StridedLoop l, T* dst, const int64_t* index, const T* src, int64_t dim_size, int64_t dim_stride) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < l.numel; i += step) {
        int64_t o[3]; offsets_at<3>(l, i, o);
        int64_t j = index[o[1]];
        if (j < 0) j += dim_size;
        dst[o[0]] = src[o[2] + j * dim_stride];
    }
}

// Operands: 0 = dst (stride 0 along the scattered dimension), 1 = index, 2 = src.
__global__ void scatter_add_kernel(StridedLoop l, float* dst, const int64_t* index, const float* src, int64_t dim_size, int64_t dim_stride) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < l.numel; i += step) {
        int64_t o[3]; offsets_at<3>(l, i, o);
        int64_t j = index[o[1]];
        if (j < 0) j += dim_size;
        atomicAdd(dst + o[0] + j * dim_stride, src[o[2]]);
    }
}

__global__ void index_range_kernel(const int64_t* index, int64_t n, int64_t low, int64_t high, int* bad) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
        if (index[i] < low || index[i] >= high) *bad = 1;
}

// ---------------------------------------------------------------------------------------------
// One block per line (outer, inner); the line is walked by all threads of the block.
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ float nan_max(float a, float b) { return isnan(a) ? a : (isnan(b) ? b : fmaxf(a, b)); }

template <typename Op>
__device__ __forceinline__ float block_fold(float v, float* shared, Op op) {
    for (int o = 16; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (kBlock >> 5) ? shared[lane] : 0.0f;
        // 8 warps: fold lanes 0..7
        for (int o = 4; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    v = shared[0];
    __syncthreads();
    return v;
}

template <bool Log>
__global__ void softmax_lines_kernel(const float* in, float* out, int64_t outer, int64_t len, int64_t inner) {
    __shared__ float shared[kBlock >> 5];
    const int64_t lines = outer * inner;
    for (int64_t line = blockIdx.x; line < lines; line += gridDim.x) {
        const int64_t base = (line / inner) * len * inner + line % inner;
        const float* x = in + base;
        float* y = out + base;
        float mx = -INFINITY;
        for (int64_t j = threadIdx.x; j < len; j += kBlock) mx = nan_max(mx, x[j * inner]);
        mx = block_fold(mx, shared, [](float a, float b) { return nan_max(a, b); });
        float sum = 0.0f;
        for (int64_t j = threadIdx.x; j < len; j += kBlock) sum += expf(x[j * inner] - mx);
        sum = block_fold(sum, shared, [](float a, float b) { return a + b; });
        const float shift = Log ? logf(sum) : 1.0f / sum;
        for (int64_t j = threadIdx.x; j < len; j += kBlock) {
            const float v = x[j * inner] - mx;
            y[j * inner] = Log ? v - shift : expf(v) * shift;
        }
        __syncthreads();
    }
}

// Exclusive carry per chunk of kBlock elements is folded serially by the block, chunk by chunk.
__global__ void cumsum_lines_kernel(const float* in, float* out, int64_t outer, int64_t len, int64_t inner) {
    __shared__ float shared[kBlock >> 5];
    __shared__ double carry;
    const int64_t lines = outer * inner;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int64_t line = blockIdx.x; line < lines; line += gridDim.x) {
        const int64_t base = (line / inner) * len * inner + line % inner;
        if (threadIdx.x == 0) carry = 0.0;
        __syncthreads();
        for (int64_t start = 0; start < len; start += kBlock) {
            const int64_t j = start + threadIdx.x;
            float v = j < len ? in[base + j * inner] : 0.0f;
            for (int o = 1; o < 32; o <<= 1) {   // inclusive scan inside the warp
                const float left = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += left;
            }
            if (lane == 31) shared[warp] = v;
            __syncthreads();
            float before = 0.0f;
            for (int w = 0; w < warp; ++w) before += shared[w];
            const double total = carry + static_cast<double>(before + v);
            if (j < len) out[base + j * inner] = static_cast<float>(total);
            __syncthreads();
            if (threadIdx.x == kBlock - 1) carry = total;
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sorting: one radix sort over (line, value) keys
// ---------------------------------------------------------------------------------------------

// Unsigned order of the keys = ascending order of the floats, -0 == +0, NaN last.
__device__ __forceinline__ uint32_t ordered_bits(float v) {
    if (isnan(v)) return 0xFFFFFFFFu;
    const uint32_t b = __float_as_uint(v == 0.0f ? 0.0f : v);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

__global__ void sort_keys_kernel(const float* in, uint64_t* keys, uint32_t* position, int64_t outer, int64_t len, int64_t inner, bool descending) {
    const int64_t n = outer * len * inner, step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const int64_t line = i / len, j = i % len;
        const uint32_t k = ordered_bits(in[(line / inner) * len * inner + line % inner + j * inner]);
        keys[i] = (static_cast<uint64_t>(line) << 32) | (descending ? ~k : k);
        position[i] = static_cast<uint32_t>(j);
    }
}

__global__ void sort_result_kernel(const float* in, const uint32_t* position, float* values, int64_t* indices, int64_t outer, int64_t len, int64_t inner) {
    const int64_t n = outer * len * inner, step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const int64_t line = i / len, j = i % len, base = (line / inner) * len * inner + line % inner;
        const int64_t from = position[i];
        values[base + j * inner] = in[base + from * inner];
        indices[base + j * inner] = from;
    }
}

// ---------------------------------------------------------------------------------------------
// Dropout: Philox4x32-10 (Salmon et al., SC'11), four numbers per counter value
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t philox(uint64_t counter, uint32_t lane, uint64_t seed) {
    uint32_t c0 = static_cast<uint32_t>(counter), c1 = static_cast<uint32_t>(counter >> 32), c2 = 0, c3 = 0;
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0, p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0; c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1; c3 = static_cast<uint32_t>(p0);
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return lane == 0 ? c0 : lane == 1 ? c1 : lane == 2 ? c2 : c3;
}

__global__ void dropout_mask_kernel(float* out, int64_t n, uint32_t drop_below, float keep_value, uint64_t seed) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
        out[i] = philox(static_cast<uint64_t>(i) >> 2, static_cast<uint32_t>(i & 3), seed) < drop_below ? 0.0f : keep_value;
}

// ---------------------------------------------------------------------------------------------
// Broadcasting arithmetic, conversions, layer normalisation
// ---------------------------------------------------------------------------------------------

template <BinaryOp Op>
__device__ __forceinline__ auto binary_value(float a, float b, float alpha) {
    if constexpr (Op == BinaryOp::Add) return a + alpha * b;
    else if constexpr (Op == BinaryOp::Mul) return a * b;
    else if constexpr (Op == BinaryOp::Div) return a / b;
    else if constexpr (Op == BinaryOp::Max) return isnan(a) || isnan(b) ? a + b : (a > b ? a : b);
    else if constexpr (Op == BinaryOp::Min) return isnan(a) || isnan(b) ? a + b : (a < b ? a : b);
    else if constexpr (Op == BinaryOp::Eq) return a == b;
    else if constexpr (Op == BinaryOp::Ne) return a != b;
    else if constexpr (Op == BinaryOp::Lt) return a < b;
    else if constexpr (Op == BinaryOp::Le) return a <= b;
    else if constexpr (Op == BinaryOp::Gt) return a > b;
    else return a >= b;
}

template <BinaryOp Op, typename Out>
__global__ void binary_kernel(StridedLoop l, Out* dst, const float* a, const float* b, float alpha) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < l.numel; i += step) {
        int64_t o[3]; offsets_at<3>(l, i, o);
        dst[o[0]] = binary_value<Op>(a[o[1]], b[o[2]], alpha);
    }
}

template <typename To, typename From>
__device__ __forceinline__ To convert_value(From v) {
    if constexpr (std::is_same_v<To, bool>) return v != From(0);
    else if constexpr (std::is_floating_point_v<From> && std::is_integral_v<To> && sizeof(To) < 4)
        return static_cast<To>(static_cast<int32_t>(v));   // as x86: through int, then the low bits
    else return static_cast<To>(v);
}

// Half is stored as __half and computed as float.
template <typename T> struct Stored { using type = T; __device__ static T load(T v) { return v; } __device__ static T store(T v) { return v; } };
struct HalfTag {};
template <> struct Stored<HalfTag> { using type = __half; __device__ static float load(__half v) { return __half2float(v); }
                                     __device__ static __half store(float v) { return __float2half(v); } };

template <typename To, typename From>
__global__ void convert_kernel(typename Stored<To>::type* dst, const typename Stored<From>::type* src, int64_t n) {
    using Value = std::conditional_t<std::is_same_v<To, HalfTag>, float, To>;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step)
        dst[i] = Stored<To>::store(convert_value<Value>(Stored<From>::load(src[i])));
}

template <typename F>
bool by_dtype(c10::ScalarType t, F&& f) {
    switch (t) {
        case c10::ScalarType::Float: return f(float());
        case c10::ScalarType::Double: return f(double());
        case c10::ScalarType::Half: return f(HalfTag());
        case c10::ScalarType::Long: return f(int64_t());
        case c10::ScalarType::Int: return f(int32_t());
        case c10::ScalarType::Short: return f(int16_t());
        case c10::ScalarType::Char: return f(int8_t());
        case c10::ScalarType::Byte: return f(uint8_t());
        case c10::ScalarType::Bool: return f(bool());
        default: return false;
    }
}

struct AddFloats { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };

__global__ void layer_norm_kernel(const float* in, const float* w, const float* b, float* out, float* means, float* rstds,
                                  int64_t lines, int64_t len, float eps) {
    __shared__ float shared[kBlock >> 5];
    for (int64_t line = blockIdx.x; line < lines; line += gridDim.x) {
        const float* x = in + line * len;
        float* y = out + line * len;
        float s = 0.0f;
        for (int64_t j = threadIdx.x; j < len; j += kBlock) s += x[j];
        const float mean = block_fold(s, shared, AddFloats()) / static_cast<float>(len);
        s = 0.0f;
        for (int64_t j = threadIdx.x; j < len; j += kBlock) { const float d = x[j] - mean; s += d * d; }
        const float rstd = 1.0f / sqrtf(block_fold(s, shared, AddFloats()) / static_cast<float>(len) + eps);
        for (int64_t j = threadIdx.x; j < len; j += kBlock) {
            float v = (x[j] - mean) * rstd;
            if (w) v *= w[j];
            if (b) v += b[j];
            y[j] = v;
        }
        if (threadIdx.x == 0) { means[line] = mean; rstds[line] = rstd; }
        __syncthreads();
    }
}

// h = g * w, x' = (x - mean) * rstd: gx = rstd * (h - mean(h) - x' * mean(h * x'))
__global__ void layer_norm_backward_kernel(const float* grad, const float* in, const float* w, const float* means, const float* rstds,
                                           float* out, float* g_hat, int64_t lines, int64_t len) {
    __shared__ float shared[kBlock >> 5];
    for (int64_t line = blockIdx.x; line < lines; line += gridDim.x) {
        const float* x = in + line * len;
        const float* g = grad + line * len;
        const float mean = means[line], rstd = rstds[line];
        float sh = 0.0f, shx = 0.0f;
        for (int64_t j = threadIdx.x; j < len; j += kBlock) {
            const float h = w ? g[j] * w[j] : g[j];
            sh += h; shx += h * ((x[j] - mean) * rstd);
        }
        const float mh = block_fold(sh, shared, AddFloats()) / static_cast<float>(len);
        const float mhx = block_fold(shx, shared, AddFloats()) / static_cast<float>(len);
        for (int64_t j = threadIdx.x; j < len; j += kBlock) {
            const float h = w ? g[j] * w[j] : g[j], xn = (x[j] - mean) * rstd;
            out[line * len + j] = rstd * (h - mh - xn * mhx);
            if (g_hat) g_hat[line * len + j] = g[j] * xn;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------------------------

struct Partial { float v; int64_t i; };

template <ReduceOp Op> __device__ __forceinline__ Partial reduce_identity() {
    return {Op == ReduceOp::Max ? -INFINITY : Op == ReduceOp::Min ? INFINITY : 0.0f, INT64_MAX};
}

template <ReduceOp Op> __device__ __forceinline__ Partial reduce_merge(Partial a, Partial b) {
    if (Op == ReduceOp::Sum || Op == ReduceOp::SquaredDeviation) return {a.v + b.v, 0};
    const bool na = isnan(a.v), nb = isnan(b.v);
    if (na != nb) return na ? a : b;
    if (na || a.v == b.v) return a.i <= b.i ? a : b;
    return (Op == ReduceOp::Max ? a.v > b.v : a.v < b.v) ? a : b;
}

template <ReduceOp Op> __device__ __forceinline__ float reduce_load(float x, float center) {
    if (Op != ReduceOp::SquaredDeviation) return x;
    const float d = x - center;
    return d * d;
}

template <ReduceOp Op> __device__ __forceinline__ Partial reduce_shuffle(Partial p, int o) {
    const float v = __shfl_xor_sync(0xFFFFFFFFu, p.v, o);
    if (Op == ReduceOp::Sum || Op == ReduceOp::SquaredDeviation) return reduce_merge<Op>(p, {v, 0});
    return reduce_merge<Op>(p, {v, __shfl_xor_sync(0xFFFFFFFFu, static_cast<long long>(p.i), o)});
}

__device__ __forceinline__ void reduce_store(float* values, int64_t* indices, int64_t at, Partial p) {
    if (values) values[at] = p.v;
    if (indices) indices[at] = p.i;
}

// One block per segment of a dense row (inner == 1); out[row * segments + s].
template <ReduceOp Op>
__global__ void reduce_rows_kernel(const float* in, const float* centers, float* values, int64_t* indices,
                                   int64_t rows, int64_t len, int64_t segments, int64_t segment_len) {
    __shared__ Partial shared[kBlock >> 5];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int64_t task = blockIdx.x; task < rows * segments; task += gridDim.x) {
        const int64_t row = task / segments, lo = (task % segments) * segment_len;
        const int64_t hi = lo + segment_len < len ? lo + segment_len : len;
        const float center = centers ? centers[row] : 0.0f;
        const float* x = in + row * len;
        Partial p = reduce_identity<Op>();
        for (int64_t j = lo + threadIdx.x; j < hi; j += kBlock) p = reduce_merge<Op>(p, {reduce_load<Op>(x[j], center), j});
        for (int o = 16; o > 0; o >>= 1) p = reduce_shuffle<Op>(p, o);
        if (lane == 0) shared[warp] = p;
        __syncthreads();
        if (warp == 0) {
            p = lane < (kBlock >> 5) ? shared[lane] : reduce_identity<Op>();
            for (int o = 4; o > 0; o >>= 1) p = reduce_shuffle<Op>(p, o);
            if (lane == 0) reduce_store(values, indices, task, p);
        }
        __syncthreads();
    }
}

// One thread per segment of a column; out[(outer * segments + s) * inner + column]. `in_index`: the indices found by
// the previous pass.
template <ReduceOp Op>
__global__ void reduce_columns_kernel(const float* in, const int64_t* in_index, const float* centers, float* values, int64_t* indices,
                                      int64_t outer, int64_t len, int64_t inner, int64_t segments, int64_t segment_len) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x, n = outer * segments * inner;
    for (int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; t < n; t += step) {
        const int64_t column = t % inner, block = t / inner, o = block / segments, lo = (block % segments) * segment_len;
        const int64_t hi = lo + segment_len < len ? lo + segment_len : len, base = o * len * inner + column;
        const float center = centers ? centers[o * inner + column] : 0.0f;
        Partial p = reduce_identity<Op>();
        for (int64_t j = lo; j < hi; ++j) {
            const int64_t at = base + j * inner;
            p = reduce_merge<Op>(p, {reduce_load<Op>(in[at], center), in_index ? in_index[at] : j});
        }
        reduce_store(values, indices, t, p);
    }
}

// Enough independent pieces to fill the GPU, each long enough to be worth a thread (or a block of them).
inline int64_t reduce_segments(int64_t outer, int64_t len, int64_t inner) {
    const int64_t lines = outer * inner;
    if (inner == 1 && len >= kBlock) return lines >= 512 ? 1 : std::max<int64_t>(1, std::min<int64_t>(len / 2048, 1024 / lines));
    if (len < 64 || lines >= 65536) return 1;
    int64_t s = 1;
    while (s * s < len) s *= 2;
    return s;
}

template <ReduceOp Op>
void run_reduce(const float* in, const float* centers, float* values, int64_t* indices, int64_t outer, int64_t len, int64_t inner,
                void* scratch, cudaStream_t stream) {
    const int64_t segments = reduce_segments(outer, len, inner), segment_len = (len + segments - 1) / segments;
    const int64_t partials = outer * segments * inner;
    float* v = values;
    int64_t* i = indices;
    if (segments > 1) {
        i = indices ? static_cast<int64_t*>(scratch) : nullptr;
        v = reinterpret_cast<float*>(static_cast<int64_t*>(scratch) + partials);
    }
    if (inner == 1 && len >= kBlock) {
        reduce_rows_kernel<Op><<<static_cast<int>(partials < 65535 ? partials : 65535), kBlock, 0, stream>>>(
            in, centers, v, i, outer, len, segments, segment_len);
    } else {
        reduce_columns_kernel<Op><<<blocks_for(partials), kBlock, 0, stream>>>(
            in, nullptr, centers, v, i, outer, len, inner, segments, segment_len);
    }
    if (segments == 1) return;
    constexpr ReduceOp Join = Op == ReduceOp::SquaredDeviation ? ReduceOp::Sum : Op;
    reduce_columns_kernel<Join><<<blocks_for(outer * inner), kBlock, 0, stream>>>(
        v, i, nullptr, values, indices, outer, segments, inner, 1, segments);
}

template <ActivationGrad Op>
__global__ void activation_grad_kernel(const float* in, const float* grad, float* out, int64_t n, float p0, float p1) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const float x = in[i], g = grad[i];
        float r;
        switch (Op) {
            case ActivationGrad::Relu: r = x > 0.0f ? g : 0.0f; break;
            case ActivationGrad::LeakyRelu: r = g * (x > 0.0f ? 1.0f : p0); break;
            case ActivationGrad::Elu: r = x > 0.0f ? g : g * p0 * expf(x); break;
            case ActivationGrad::Selu: {
                const float scale = 1.0507009873554804934193349852946f, alpha = 1.6732632423543772848170429916717f;
                r = x > 0.0f ? g * scale : g * scale * alpha * expf(x);
                break;
            }
            case ActivationGrad::Mish: {
                // With e = exp(x), q = e (e + 2): tanh(softplus(x)) = q / (q + 2) and 1 - tanh^2 = 4 (q + 1) / (q + 2)^2.
                const float e = expf(x < 20.0f ? x : 20.0f), q = e * (e + 2.0f), h = q + 2.0f;
                r = g * (q / h + x * (e / (1.0f + e)) * (4.0f * ((q + 1.0f) / h) / h));
                break;
            }
            case ActivationGrad::Hardtanh: r = x >= p0 && x <= p1 ? g : 0.0f; break;
            case ActivationGrad::Hardsigmoid: r = x > -3.0f && x < 3.0f ? g / 6.0f : 0.0f; break;
            case ActivationGrad::Hardswish: r = x <= -3.0f ? 0.0f : x >= 3.0f ? g : g * (2.0f * x + 3.0f) / 6.0f; break;
            case ActivationGrad::GeluTanh: {
                const float k = 0.7978845608028654f, c = 0.044715f;
                const float p = 1.0f / (1.0f + expf(-2.0f * k * (x + c * x * x * x)));
                r = g * (p + 2.0f * x * p * (1.0f - p) * k * (1.0f + 3.0f * c * x * x));
                break;
            }
            case ActivationGrad::Gelu:
                r = g * (normcdff(x) + x * 0.3989422804014327f * expf(-0.5f * x * x));
                break;
            case ActivationGrad::Softplus: r = x * p0 > p1 ? g : g / (1.0f + expf(-p0 * x)); break;
        }
        out[i] = r;
    }
}

template <typename F>
bool by_element_size(int bytes, F&& f) {
    switch (bytes) {
        case 1: f(uint8_t()); return true;
        case 2: f(uint16_t()); return true;
        case 4: f(uint32_t()); return true;
        case 8: f(uint64_t()); return true;
        case 16: f(Bytes16()); return true;
        default: return false;
    }
}

}  // namespace indexing_kernels
using namespace indexing_kernels;

bool launch_strided_copy(const StridedLoop& l, void* dst, const void* src, int bytes, cudaStream_t stream) {
    return by_element_size(bytes, [&](auto t) {
        using T = decltype(t);
        strided_copy_kernel<T><<<blocks_for(l.numel), kBlock, 0, stream>>>(l, static_cast<T*>(dst), static_cast<const T*>(src));
    });
}

bool launch_where(const StridedLoop& l, void* dst, const bool* cond, const void* a, const void* b, int bytes, cudaStream_t stream) {
    return by_element_size(bytes, [&](auto t) {
        using T = decltype(t);
        where_kernel<T><<<blocks_for(l.numel), kBlock, 0, stream>>>(l, static_cast<T*>(dst),
            reinterpret_cast<const uint8_t*>(cond), static_cast<const T*>(a), static_cast<const T*>(b));
    });
}

bool launch_masked_fill(const StridedLoop& l, void* dst, const bool* mask, const void* src, const void* value, int bytes, cudaStream_t stream) {
    return by_element_size(bytes, [&](auto t) {
        using T = decltype(t);
        masked_fill_kernel<T><<<blocks_for(l.numel), kBlock, 0, stream>>>(l, static_cast<T*>(dst),
            reinterpret_cast<const uint8_t*>(mask), static_cast<const T*>(src), *static_cast<const T*>(value));
    });
}

bool launch_gather(const StridedLoop& l, void* dst, const int64_t* index, const void* src, int64_t dim_size, int64_t dim_stride, int bytes, cudaStream_t stream) {
    return by_element_size(bytes, [&](auto t) {
        using T = decltype(t);
        gather_kernel<T><<<blocks_for(l.numel), kBlock, 0, stream>>>(l, static_cast<T*>(dst), index, static_cast<const T*>(src), dim_size, dim_stride);
    });
}

void launch_scatter_add(const StridedLoop& l, float* dst, const int64_t* index, const float* src, int64_t dim_size, int64_t dim_stride, cudaStream_t stream) {
    scatter_add_kernel<<<blocks_for(l.numel), kBlock, 0, stream>>>(l, dst, index, src, dim_size, dim_stride);
}

namespace indexing_kernels {
template <BinaryOp Op, typename Out>
void run_binary(const StridedLoop& l, void* dst, const float* a, const float* b, float alpha, cudaStream_t stream) {
    binary_kernel<Op, Out><<<blocks_for(l.numel), kBlock, 0, stream>>>(l, static_cast<Out*>(dst), a, b, alpha);
}
}  // namespace indexing_kernels

void launch_binary(const StridedLoop& l, BinaryOp op, void* dst, const float* a, const float* b, float alpha, cudaStream_t stream) {
    switch (op) {
        case BinaryOp::Add: return run_binary<BinaryOp::Add, float>(l, dst, a, b, alpha, stream);
        case BinaryOp::Mul: return run_binary<BinaryOp::Mul, float>(l, dst, a, b, alpha, stream);
        case BinaryOp::Div: return run_binary<BinaryOp::Div, float>(l, dst, a, b, alpha, stream);
        case BinaryOp::Max: return run_binary<BinaryOp::Max, float>(l, dst, a, b, alpha, stream);
        case BinaryOp::Min: return run_binary<BinaryOp::Min, float>(l, dst, a, b, alpha, stream);
        case BinaryOp::Eq: return run_binary<BinaryOp::Eq, bool>(l, dst, a, b, alpha, stream);
        case BinaryOp::Ne: return run_binary<BinaryOp::Ne, bool>(l, dst, a, b, alpha, stream);
        case BinaryOp::Lt: return run_binary<BinaryOp::Lt, bool>(l, dst, a, b, alpha, stream);
        case BinaryOp::Le: return run_binary<BinaryOp::Le, bool>(l, dst, a, b, alpha, stream);
        case BinaryOp::Gt: return run_binary<BinaryOp::Gt, bool>(l, dst, a, b, alpha, stream);
        case BinaryOp::Ge: return run_binary<BinaryOp::Ge, bool>(l, dst, a, b, alpha, stream);
    }
}

bool launch_convert(void* dst, c10::ScalarType to, const void* src, c10::ScalarType from, int64_t n, cudaStream_t stream) {
    return by_dtype(from, [&](auto f) {
        return by_dtype(to, [&](auto t) {
            using From = decltype(f); using To = decltype(t);
            convert_kernel<To, From><<<blocks_for(n), kBlock, 0, stream>>>(
                static_cast<typename Stored<To>::type*>(dst), static_cast<const typename Stored<From>::type*>(src), n);
            return true;
        });
    });
}

void launch_layer_norm(const float* x, const float* w, const float* b, float* y, float* mean, float* rstd,
                       int64_t lines, int64_t len, float eps, cudaStream_t stream) {
    layer_norm_kernel<<<static_cast<int>(lines < 65535 ? lines : 65535), kBlock, 0, stream>>>(x, w, b, y, mean, rstd, lines, len, eps);
}

void launch_layer_norm_backward(const float* g, const float* x, const float* w, const float* mean, const float* rstd,
                                float* gx, float* g_hat, int64_t lines, int64_t len, cudaStream_t stream) {
    layer_norm_backward_kernel<<<static_cast<int>(lines < 65535 ? lines : 65535), kBlock, 0, stream>>>(
        g, x, w, mean, rstd, gx, g_hat, lines, len);
}

void launch_index_range_check(const int64_t* index, int64_t n, int64_t low, int64_t high, int* bad, cudaStream_t stream) {
    index_range_kernel<<<blocks_for(n), kBlock, 0, stream>>>(index, n, low, high, bad);
}

void launch_softmax_lines(const float* in, float* out, int64_t outer, int64_t len, int64_t inner, bool log, cudaStream_t stream) {
    const int64_t lines = outer * inner;
    const int grid = static_cast<int>(lines < 65535 ? lines : 65535);
    if (log) softmax_lines_kernel<true><<<grid, kBlock, 0, stream>>>(in, out, outer, len, inner);
    else softmax_lines_kernel<false><<<grid, kBlock, 0, stream>>>(in, out, outer, len, inner);
}

void launch_cumsum(const float* in, float* out, int64_t outer, int64_t len, int64_t inner, cudaStream_t stream) {
    const int64_t lines = outer * inner;
    cumsum_lines_kernel<<<static_cast<int>(lines < 65535 ? lines : 65535), kBlock, 0, stream>>>(in, out, outer, len, inner);
}

namespace indexing_kernels {
int sort_end_bit(int64_t lines) {
    int bits = 32;
    while ((lines - 1) >> (bits - 32)) ++bits;
    return bits;
}
}  // namespace indexing_kernels
using namespace indexing_kernels;

size_t sort_workspace_bytes(int64_t outer, int64_t len, int64_t inner) {
    const int64_t n = outer * len * inner;
    cub::DoubleBuffer<uint64_t> keys(nullptr, nullptr);
    cub::DoubleBuffer<uint32_t> position(nullptr, nullptr);
    size_t temp = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp, keys, position, static_cast<int>(n), 0, sort_end_bit(outer * inner));
    return static_cast<size_t>(n) * (2 * sizeof(uint64_t) + 2 * sizeof(uint32_t)) + 256 + temp;
}

int launch_sort(const float* in, float* values, int64_t* indices, int64_t outer, int64_t len, int64_t inner,
                bool descending, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    const int64_t n = outer * len * inner;
    uint64_t* k = static_cast<uint64_t*>(workspace);
    uint32_t* p = reinterpret_cast<uint32_t*>(k + 2 * n);
    const uintptr_t t = (reinterpret_cast<uintptr_t>(p + 2 * n) + 255) & ~static_cast<uintptr_t>(255);
    size_t temp = workspace_bytes - (t - reinterpret_cast<uintptr_t>(workspace));
    sort_keys_kernel<<<blocks_for(n), kBlock, 0, stream>>>(in, k, p, outer, len, inner, descending);
    cub::DoubleBuffer<uint64_t> keys(k, k + n);
    cub::DoubleBuffer<uint32_t> position(p, p + n);
    const cudaError_t e = cub::DeviceRadixSort::SortPairs(reinterpret_cast<void*>(t), temp, keys, position,
                                                         static_cast<int>(n), 0, sort_end_bit(outer * inner), stream);
    if (e != cudaSuccess) return static_cast<int>(e);
    sort_result_kernel<<<blocks_for(n), kBlock, 0, stream>>>(in, position.Current(), values, indices, outer, len, inner);
    return 0;
}

size_t reduce_scratch_bytes(int64_t outer, int64_t len, int64_t inner) {
    const int64_t s = reduce_segments(outer, len, inner);
    return s == 1 ? 0 : static_cast<size_t>(outer * s * inner) * (sizeof(int64_t) + sizeof(float));
}

void launch_reduce(ReduceOp op, const float* in, const float* centers, float* values, int64_t* indices,
                   int64_t outer, int64_t len, int64_t inner, void* scratch, cudaStream_t stream) {
    switch (op) {
        case ReduceOp::Sum: return run_reduce<ReduceOp::Sum>(in, centers, values, indices, outer, len, inner, scratch, stream);
        case ReduceOp::SquaredDeviation: return run_reduce<ReduceOp::SquaredDeviation>(in, centers, values, indices, outer, len, inner, scratch, stream);
        case ReduceOp::Max: return run_reduce<ReduceOp::Max>(in, centers, values, indices, outer, len, inner, scratch, stream);
        case ReduceOp::Min: return run_reduce<ReduceOp::Min>(in, centers, values, indices, outer, len, inner, scratch, stream);
    }
}

void launch_activation_grad(ActivationGrad op, const float* x, const float* g, float* out, int64_t n, float p0, float p1, cudaStream_t stream) {
#define PT_CASE(name) case ActivationGrad::name: activation_grad_kernel<ActivationGrad::name><<<blocks_for(n), kBlock, 0, stream>>>(x, g, out, n, p0, p1); return
    switch (op) {
        PT_CASE(Relu); PT_CASE(LeakyRelu); PT_CASE(Elu); PT_CASE(Selu); PT_CASE(Mish); PT_CASE(Hardtanh);
        PT_CASE(Hardsigmoid); PT_CASE(Hardswish); PT_CASE(GeluTanh); PT_CASE(Gelu); PT_CASE(Softplus);
    }
#undef PT_CASE
}

void launch_dropout_mask(float* out, int64_t n, double p, uint64_t seed, cudaStream_t stream) {
    const double scaled = p * 4294967296.0;
    const uint32_t drop_below = scaled >= 4294967295.0 ? 0xFFFFFFFFu : static_cast<uint32_t>(scaled);
    dropout_mask_kernel<<<blocks_for(n), kBlock, 0, stream>>>(out, n, drop_below, static_cast<float>(1.0 / (1.0 - p)), seed);
}

}  // namespace cuda
}  // namespace at
