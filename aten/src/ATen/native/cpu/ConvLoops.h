#pragma once

// ============================================================================
// Convolution kernels for 1D, 2D and 3D: patches -> matrix, then GEMM
// ============================================================================
// A convolution links an image x [n, xc, X0, X1, X2] with patches y [n, yc, Y0, Y1, Y2] through a
// weight [yc, xc/groups, k0, k1, k2]. Three kernels cover every module:
//   conv_forward  y  = conv(x, w)          forward; input gradient of a transposed convolution
//   conv_grad_x   gx = conv^T(gy, w)       input gradient; forward of a transposed convolution
//   conv_grad_w   gw                       weight gradient of both (x and y swap roles)
// Work goes in blocks of output positions, so a block of the patch matrix stays in L2.

#include "aten/src/ATen/native/cpu/ReduceLoops.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace at {
namespace native {
namespace detail {

struct ConvShape {
    int64_t n = 0, groups = 1, xc = 0, yc = 0;
    int64_t x[3] = {1, 1, 1}, y[3] = {1, 1, 1};
    int64_t k[3] = {1, 1, 1}, s[3] = {1, 1, 1}, p[3] = {0, 0, 0}, d[3] = {1, 1, 1};

    int64_t xg() const { return xc / groups; }
    int64_t yg() const { return yc / groups; }
    int64_t image() const { return x[0] * x[1] * x[2]; }
    int64_t positions() const { return y[0] * y[1] * y[2]; }
    int64_t kernel() const { return k[0] * k[1] * k[2]; }
    int64_t rows() const { return xg() * kernel(); }              // rows of the patch matrix
    // 1x1 kernels: the image itself is the patch matrix.
    bool direct() const {
        for (int i = 0; i < 3; ++i) {
            if (k[i] != 1 || s[i] != 1 || p[i] != 0 || x[i] != y[i]) return false;   // x != y: output_padding
        }
        return true;
    }
};

// Splits positions [j0, j1) of the patch matrix rows of channels [c0, c1) into runs along the last
// dimension: f(row, column - j0, count, offset in the group's image), offset -1 for padding.
template <typename F>
void for_patch_runs(const ConvShape& v, int64_t c0, int64_t c1, int64_t j0, int64_t j1, F f) {
    int64_t row = 0;
    for (int64_t c = c0; c < c1; ++c)
    for (int64_t a = 0; a < v.k[0]; ++a)
    for (int64_t b = 0; b < v.k[1]; ++b)
    for (int64_t e = 0; e < v.k[2]; ++e, ++row) {
        const int64_t shift = e * v.d[2] - v.p[2];
        // Positions [lo, hi) of a line fall inside the image.
        const int64_t lo = shift >= 0 ? 0 : (-shift + v.s[2] - 1) / v.s[2];
        const int64_t hi = shift >= v.x[2] ? 0 : (v.x[2] - 1 - shift) / v.s[2] + 1;
        for (int64_t j = j0; j < j1;) {
            const int64_t line = j / v.y[2], w0 = j - line * v.y[2], w1 = std::min(v.y[2], w0 + j1 - j);
            const int64_t i0 = (line / v.y[1]) * v.s[0] - v.p[0] + a * v.d[0];
            const int64_t i1 = (line % v.y[1]) * v.s[1] - v.p[1] + b * v.d[1];
            const bool inside = i0 >= 0 && i0 < v.x[0] && i1 >= 0 && i1 < v.x[1];
            const int64_t a0 = inside ? std::min(w1, std::max(lo, w0)) : w1;
            const int64_t a1 = std::max(a0, std::min(hi, w1));
            const int64_t at = j - j0 - w0;
            if (a0 > w0) f(row, at + w0, a0 - w0, int64_t(-1));
            if (a1 > a0) f(row, at + a0, a1 - a0, ((c * v.x[0] + i0) * v.x[1] + i1) * v.x[2] + a0 * v.s[2] + shift);
            if (w1 > a1) f(row, at + a1, w1 - a1, int64_t(-1));
            j += w1 - w0;
        }
    }
}

// The library BLAS must run on the calling thread: then blocks are not split here.
inline int64_t conv_block(const ConvShape& v, int64_t largest) {
    const int64_t L = v.positions();
    if (!hot::blas_runs_on_pool()) return L;
    const int64_t per_image = std::max<int64_t>(1, c10::get_thread_pool().num_threads() / std::max<int64_t>(1, v.n * v.groups));
    return std::min(largest, std::max<int64_t>(48, (L / per_image + 15) / 16 * 16));
}

template <typename F>
void conv_units(int64_t units, int64_t work, F f) {
    if (hot::blas_runs_on_pool()) parallel_units(units, work, f);
    else f(0, units);
}

inline float* conv_buffer(int64_t size) {
    static thread_local std::vector<float> buffer;
    if (static_cast<int64_t>(buffer.size()) < size) buffer.resize(static_cast<size_t>(size));
    return buffer.data();
}

inline void patches(const ConvShape& v, const float* image, int64_t j0, int64_t j1, float* col) {
    const int64_t w = j1 - j0, step = v.s[2];
    for_patch_runs(v, 0, v.xg(), j0, j1, [&](int64_t row, int64_t at, int64_t count, int64_t from) {
        float* to = col + row * w + at;
        if (from < 0) std::memset(to, 0, static_cast<size_t>(count) * sizeof(float));
        else if (step == 1) std::memcpy(to, image + from, static_cast<size_t>(count) * sizeof(float));
        else for (int64_t i = 0; i < count; ++i) to[i] = image[from + i * step];
    });
}

inline void add_bias(float* out, int64_t rows, int64_t width, int64_t stride, const float* bias) {
    for (int64_t m = 0; m < rows; ++m) {
        const float value = bias[m];
        for (int64_t j = 0; j < width; ++j) out[m * stride + j] += value;
    }
}

// Forward pass on the register tiles of the GEMM: patches are unfolded directly into packed panels
// and the weight is packed once for all images.
inline void conv_forward_tiles(const ConvShape& v, hot::GemmTile tile, const float* x, const float* w, const float* bias, float* y) {
    const int64_t K = v.rows(), L = v.positions(), yg = v.yg(), xg = v.xg(), per = v.kernel(), NR = tile.cols;
    const int64_t padded = (yg + tile.rows - 1) / tile.rows * tile.rows;
    const int64_t chunk = std::max<int64_t>(1, 288 / per);        // channels whose panel stays in L1
    std::vector<float> packed(static_cast<size_t>(v.groups * padded * K));
    conv_units(v.groups, yg * K, [&](int64_t begin, int64_t end) {
        for (int64_t g = begin; g < end; ++g) {
            for (int64_t c = 0; c < xg; c += chunk) {
                hot::pack_tile_rows(yg, std::min(chunk, xg - c) * per, w + g * yg * K + c * per, K,
                                    packed.data() + (g * K + c * per) * padded);
            }
        }
    });
    const int64_t B = (conv_block(v, 240) + NR - 1) / NR * NR, blocks = (L + B - 1) / B;
    struct Run { int64_t to, count, from; };
    conv_units(v.n * v.groups * blocks, yg * K * B, [&](int64_t begin, int64_t end) {
        std::vector<Run> runs;
        float* const panel = conv_buffer(std::min(chunk, xg) * per * NR);
        const int64_t step = v.s[2];
        for (int64_t u = begin; u < end; ++u) {
            const int64_t i = u / blocks, g = i % v.groups, first = (u % blocks) * B, last = std::min(L, first + B);
            const float* image = x + i * xg * v.image();
            float* out = y + i * yg * L;
            for (int64_t j = first; j < last; j += NR) {
                const int64_t width = std::min(NR, last - j);
                // The runs of one channel; the others only shift the source.
                runs.clear();
                for_patch_runs(v, 0, 1, j, j + width, [&](int64_t row, int64_t at, int64_t count, int64_t from) {
                    runs.push_back({row * NR + at, count, from});
                });
                for (int64_t c = 0; c < xg; c += chunk) {
                    const int64_t channels = std::min(chunk, xg - c);
                    if (width < NR) std::memset(panel, 0, static_cast<size_t>(channels * per * NR) * sizeof(float));
                    for (int64_t q = 0; q < channels; ++q) {
                        const float* plane = image + (c + q) * v.image();
                        float* to = panel + q * per * NR;
                        for (const Run& r : runs) {
                            float* d = to + r.to;
                            const float* s = plane + r.from;
                            if (r.from < 0) for (int64_t e = 0; e < r.count; ++e) d[e] = 0.0f;
                            else if (step == 1 && r.count == 16) std::memcpy(d, s, 16 * sizeof(float));
                            else if (step == 1) for (int64_t e = 0; e < r.count; ++e) d[e] = s[e];
                            else for (int64_t e = 0; e < r.count; ++e) d[e] = s[e * step];
                        }
                    }
                    hot::gemm_tile_panel(yg, channels * per, width, packed.data() + (g * K + c * per) * padded, panel,
                                         c == 0 ? 0.0f : 1.0f, out + j, L);
                }
            }
            if (bias) add_bias(out + first, yg, last - first, L, bias + g * yg);
        }
    });
}

// y = conv(x, w) + bias (bias may be null)
inline void conv_forward(const ConvShape& v, const float* x, const float* w, const float* bias, float* y) {
    const hot::GemmTile tile = hot::gemm_tile();
    if (tile.rows > 0 && v.yg() >= tile.rows) { conv_forward_tiles(v, tile, x, w, bias, y); return; }
    const int64_t K = v.rows(), L = v.positions(), yg = v.yg(), B = conv_block(v, 240), blocks = (L + B - 1) / B;
    conv_units(v.n * v.groups * blocks, yg * K * B, [&](int64_t begin, int64_t end) {
        float* const col = v.direct() ? nullptr : conv_buffer(K * std::min(B, L));
        for (int64_t u = begin; u < end; ++u) {
            const int64_t i = u / blocks, g = i % v.groups, j0 = (u % blocks) * B, j1 = std::min(L, j0 + B);
            const float* image = x + i * v.xg() * v.image();
            if (col) patches(v, image, j0, j1, col);
            float* out = y + i * yg * L + j0;
            hot::sgemm(yg, K, j1 - j0, 1.0f, w + g * yg * K, K, col ? col : image + j0, col ? j1 - j0 : L, 0.0f, out, L);
            if (bias) add_bias(out, yg, j1 - j0, L, bias + g * yg);
        }
    });
}

// gx += conv^T(gy, w)
inline void conv_grad_x(const ConvShape& v, const float* gy, const float* w, float* gx) {
    const bool pool = hot::blas_runs_on_pool();
    const int64_t K = v.rows(), L = v.positions(), yg = v.yg(), xg = v.xg(), per = v.kernel(), images = v.n * v.groups;
    // Channels of x are independent: with few images they are the units of work.
    const int64_t parts = !pool || images == 0 ? 1 : std::max<int64_t>(1,
        std::min(xg, 2 * static_cast<int64_t>(c10::get_thread_pool().num_threads()) / images));
    const int64_t B = pool ? 240 : L;
    conv_units(images * parts, yg * K * L / parts, [&](int64_t begin, int64_t end) {
        for (int64_t u = begin; u < end; ++u) {
            const int64_t i = u / parts, g = i % v.groups;
            const int64_t c0 = xg * (u % parts) / parts, c1 = xg * (u % parts + 1) / parts, rows = (c1 - c0) * per;
            float* image = gx + i * xg * v.image();
            const float* weight = w + g * yg * K + c0 * per;
            for (int64_t j0 = 0; j0 < L; j0 += B) {
                const int64_t j1 = std::min(L, j0 + B), width = j1 - j0;
                const float* from = gy + i * yg * L + j0;
                if (v.direct()) {
                    hot::sgemm_tn(yg, rows, width, 1.0f, weight, K, from, L, 1.0f, image + c0 * L + j0, L);
                    continue;
                }
                float* const col = conv_buffer(rows * width);
                hot::sgemm_tn(yg, rows, width, 1.0f, weight, K, from, L, 0.0f, col, width);
                for_patch_runs(v, c0, c1, j0, j1, [&](int64_t row, int64_t at, int64_t count, int64_t to) {
                    if (to < 0) return;
                    const float* src = col + row * width + at;
                    float* dst = image + to;
                    if (v.s[2] == 1) for (int64_t q = 0; q < count; ++q) dst[q] += src[q];
                    else for (int64_t q = 0; q < count; ++q) dst[q * v.s[2]] += src[q];
                });
            }
        }
    });
}

// gw += gradient of the weight, given x and the gradient (or value) on the patch side
inline void conv_grad_w(const ConvShape& v, const float* x, const float* gy, float* gw) {
    const int64_t K = v.rows(), L = v.positions(), yg = v.yg(), size = v.yc * K;
    const int64_t work = hot::blas_runs_on_pool() ? size * L : 0;   // 0: stay on this thread
    parallel_accumulate(v.n, work, gw, size, [&](int64_t begin, int64_t end, float* into) {
        const int64_t B = !hot::blas_runs_on_pool() ? L : end - begin == v.n ? 960 : 240;
        for (int64_t i = begin * v.groups; i < end * v.groups; ++i) {
            const float* image = x + i * v.xg() * v.image();
            for (int64_t j0 = 0; j0 < L; j0 += B) {
                const int64_t j1 = std::min(L, j0 + B), width = j1 - j0;
                float* const col = v.direct() ? nullptr : conv_buffer(K * width);
                if (col) patches(v, image, j0, j1, col);
                hot::sgemm_nt(yg, width, K, 1.0f, gy + i * yg * L + j0, L, col ? col : image + j0, col ? width : L,
                              1.0f, into + (i % v.groups) * yg * K, K);
            }
        }
    });
}

}  // namespace detail
}  // namespace native
}  // namespace at
