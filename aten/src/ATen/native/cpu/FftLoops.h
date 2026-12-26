#pragma once

// ============================================================================
// Discrete Fourier transform of any length
// ============================================================================
// Self-sorting (Stockham) mixed-radix transform over split real / imaginary arrays: radix 4 and 2,
// plus a generic odd radix for 3..13. A length with a larger prime factor goes through Bluestein's
// chirp transform, in double precision. Several lines are transformed at once, so every butterfly
// loop is a vector loop.

#include "aten/src/ATen/native/cpu/ElementLoops.h"

#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

namespace at {
namespace native {
namespace fft_detail {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr int kMaxRadix = 13;

template <typename T>
struct Plan {
    int64_t n = 0;
    std::vector<int> radix;            // empty for n > 1: chirp transform
    std::vector<T> re, im;             // exp(-2 pi i k / n)
    std::vector<double> chirp_re, chirp_im, filter_re, filter_im;
    std::shared_ptr<const Plan<double>> padded;
    bool chirp() const { return n > 1 && radix.empty(); }
};

template <typename T> std::shared_ptr<const Plan<T>> get_plan(int64_t n);

// Forward transform of `lines` interleaved lines: element k of line b is at k * lines + b.
// (xr, xi) is overwritten; the result is in (xr, xi) or (yr, yi), the pointers are swapped so that
// it is always in x on return.
template <typename T>
void stockham(const Plan<T>& plan, int64_t lines, T*& xr, T*& xi, T*& yr, T*& yi) {
    int64_t n = plan.n, s = lines;
    for (const int r : plan.radix) {
        const int64_t m = n / r, step = plan.n / n;
        for (int64_t p = 0; p < m; ++p) {
            const T* const ar = xr + s * p;
            const T* const ai = xi + s * p;
            T* const br = yr + s * r * p;
            T* const bi = yi + s * r * p;
            const int64_t ks = s * m;
            if (r == 4) {
                const T w1r = plan.re[p * step], w1i = plan.im[p * step], w2r = plan.re[2 * p * step],
                        w2i = plan.im[2 * p * step], w3r = plan.re[3 * p * step], w3i = plan.im[3 * p * step];
                PT_IVDEP
                for (int64_t q = 0; q < s; ++q) {
                    const T a0r = ar[q], a0i = ai[q], a1r = ar[ks + q], a1i = ai[ks + q];
                    const T a2r = ar[2 * ks + q], a2i = ai[2 * ks + q], a3r = ar[3 * ks + q], a3i = ai[3 * ks + q];
                    const T t0r = a0r + a2r, t0i = a0i + a2i, t1r = a0r - a2r, t1i = a0i - a2i;
                    const T t2r = a1r + a3r, t2i = a1i + a3i, t3r = a1i - a3i, t3i = a3r - a1r;
                    const T y1r = t1r + t3r, y1i = t1i + t3i, y2r = t0r - t2r, y2i = t0i - t2i;
                    const T y3r = t1r - t3r, y3i = t1i - t3i;
                    br[q] = t0r + t2r;
                    bi[q] = t0i + t2i;
                    br[s + q] = y1r * w1r - y1i * w1i;
                    bi[s + q] = y1r * w1i + y1i * w1r;
                    br[2 * s + q] = y2r * w2r - y2i * w2i;
                    bi[2 * s + q] = y2r * w2i + y2i * w2r;
                    br[3 * s + q] = y3r * w3r - y3i * w3i;
                    bi[3 * s + q] = y3r * w3i + y3i * w3r;
                }
            } else if (r == 2) {
                const T wr = plan.re[p * step], wi = plan.im[p * step];
                PT_IVDEP
                for (int64_t q = 0; q < s; ++q) {
                    const T dr = ar[q] - ar[ks + q], di = ai[q] - ai[ks + q];
                    br[q] = ar[q] + ar[ks + q];
                    bi[q] = ai[q] + ai[ks + q];
                    br[s + q] = dr * wr - di * wi;
                    bi[s + q] = dr * wi + di * wr;
                }
            } else {   // odd radix: pairs k, r - k share their products
                constexpr int64_t kRun = 32;
                const int h = (r - 1) / 2;
                T sr[kMaxRadix / 2][kRun], si[kMaxRadix / 2][kRun], dr[kMaxRadix / 2][kRun], di[kMaxRadix / 2][kRun];
                const int64_t turn = plan.n / r;
                for (int64_t q0 = 0; q0 < s; q0 += kRun) {
                    const int64_t c = std::min(kRun, s - q0);
                    T zr[kRun], zi[kRun];
                    for (int64_t q = 0; q < c; ++q) { zr[q] = ar[q0 + q]; zi[q] = ai[q0 + q]; }
                    for (int k = 0; k < h; ++k) {
                        const T *ur = ar + (k + 1) * ks + q0, *ui = ai + (k + 1) * ks + q0;
                        const T *vr = ar + (r - 1 - k) * ks + q0, *vi = ai + (r - 1 - k) * ks + q0;
                        for (int64_t q = 0; q < c; ++q) {
                            sr[k][q] = ur[q] + vr[q]; si[k][q] = ui[q] + vi[q];
                            dr[k][q] = ur[q] - vr[q]; di[k][q] = ui[q] - vi[q];
                            zr[q] += sr[k][q]; zi[q] += si[k][q];
                        }
                    }
                    for (int64_t q = 0; q < c; ++q) { br[q0 + q] = zr[q]; bi[q0 + q] = zi[q]; }
                    for (int j = 1; j <= h; ++j) {
                        T er[kRun], ei[kRun], or_[kRun] = {}, oi[kRun] = {};
                        for (int64_t q = 0; q < c; ++q) { er[q] = ar[q0 + q]; ei[q] = ai[q0 + q]; }
                        for (int k = 0; k < h; ++k) {
                            const int64_t at = (static_cast<int64_t>(j) * (k + 1) % r) * turn;
                            const T cr = plan.re[at], ci = plan.im[at];   // cos, -sin
                            for (int64_t q = 0; q < c; ++q) {
                                er[q] += sr[k][q] * cr; ei[q] += si[k][q] * cr;
                                or_[q] -= di[k][q] * ci; oi[q] += dr[k][q] * ci;
                            }
                        }
                        const T ur = plan.re[p * j * step], ui = plan.im[p * j * step];
                        const T vr = plan.re[p * (r - j) * step], vi = plan.im[p * (r - j) * step];
                        T *c0 = br + j * s + q0, *d0 = bi + j * s + q0, *c1 = br + (r - j) * s + q0, *d1 = bi + (r - j) * s + q0;
                        PT_IVDEP
                        for (int64_t q = 0; q < c; ++q) {
                            const T fr = er[q] + or_[q], fi = ei[q] + oi[q], gr = er[q] - or_[q], gi = ei[q] - oi[q];
                            c0[q] = fr * ur - fi * ui; d0[q] = fr * ui + fi * ur;
                            c1[q] = gr * vr - gi * vi; d1[q] = gr * vi + gi * vr;
                        }
                    }
                }
            }
        }
        std::swap(xr, yr);
        std::swap(xi, yi);
        n = m;
        s *= r;
    }
}

// Forward transform of `lines` interleaved lines; the result is always in x on return.
template <typename T>
void forward(const Plan<T>& plan, int64_t lines, T*& xr, T*& xi, T*& yr, T*& yi) {
    if (!plan.chirp()) { stockham(plan, lines, xr, xi, yr, yi); return; }
    const Plan<double>& big = *plan.padded;
    const int64_t n = plan.n, m = big.n;
    std::vector<double> store(static_cast<size_t>(4 * m * lines), 0.0);
    double *ar = store.data(), *ai = ar + m * lines, *br = ai + m * lines, *bi = br + m * lines;
    for (int64_t k = 0; k < n; ++k) {
        const double cr = plan.chirp_re[k], ci = plan.chirp_im[k];
        for (int64_t b = 0; b < lines; ++b) {
            const double r = xr[k * lines + b], i = xi[k * lines + b];
            ar[k * lines + b] = r * cr - i * ci;
            ai[k * lines + b] = r * ci + i * cr;
        }
    }
    stockham(big, lines, ar, ai, br, bi);
    for (int64_t k = 0; k < m; ++k) {
        const double fr = plan.filter_re[k], fi = plan.filter_im[k];
        for (int64_t b = 0; b < lines; ++b) {
            const double r = ar[k * lines + b], i = ai[k * lines + b];
            ar[k * lines + b] = r * fr - i * fi;
            ai[k * lines + b] = r * fi + i * fr;
        }
    }
    stockham(big, lines, ai, ar, bi, br);   // swapped parts: inverse transform
    for (int64_t k = 0; k < n; ++k) {
        const double cr = plan.chirp_re[k], ci = plan.chirp_im[k];
        for (int64_t b = 0; b < lines; ++b) {
            const double r = ar[k * lines + b], i = ai[k * lines + b];
            xr[k * lines + b] = static_cast<T>(r * cr - i * ci);
            xi[k * lines + b] = static_cast<T>(r * ci + i * cr);
        }
    }
}

template <typename T>
std::shared_ptr<const Plan<T>> make_plan(int64_t n) {
    auto plan = std::make_shared<Plan<T>>();
    plan->n = n;
    int64_t rest = n;
    std::vector<int> radix;
    while (rest % 4 == 0) { radix.push_back(4); rest /= 4; }
    for (int r : {2, 3, 5, 7, 11, 13}) while (rest % r == 0) { radix.push_back(r); rest /= r; }
    if (rest == 1) {
        plan->radix = radix;
        plan->re.resize(static_cast<size_t>(n));
        plan->im.resize(static_cast<size_t>(n));
        for (int64_t k = 0; k < n; ++k) {
            const double angle = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
            plan->re[k] = static_cast<T>(std::cos(angle));
            plan->im[k] = static_cast<T>(std::sin(angle));
        }
        return plan;
    }
    int64_t m = 1;
    while (m < 2 * n - 1) m *= 2;
    plan->padded = get_plan<double>(m);
    plan->chirp_re.resize(static_cast<size_t>(n));
    plan->chirp_im.resize(static_cast<size_t>(n));
    std::vector<double> store(static_cast<size_t>(4 * m), 0.0);
    double *fr = store.data(), *fi = fr + m, *gr = fi + m, *gi = gr + m;
    int64_t square = 0;   // k * k mod 2 n
    for (int64_t k = 0; k < n; ++k) {
        const double angle = -kPi * static_cast<double>(square) / static_cast<double>(n);
        const double c = std::cos(angle), s = std::sin(angle);
        plan->chirp_re[k] = c;
        plan->chirp_im[k] = s;
        fr[k] = c; fi[k] = -s;
        if (k > 0) { fr[m - k] = c; fi[m - k] = -s; }
        square = (square + 2 * k + 1) % (2 * n);
    }
    stockham(*plan->padded, 1, fr, fi, gr, gi);
    plan->filter_re.resize(static_cast<size_t>(m));
    plan->filter_im.resize(static_cast<size_t>(m));
    for (int64_t k = 0; k < m; ++k) {
        plan->filter_re[k] = fr[k] / static_cast<double>(m);
        plan->filter_im[k] = fi[k] / static_cast<double>(m);
    }
    return plan;
}

// The last few plans are kept.
template <typename T>
std::shared_ptr<const Plan<T>> get_plan(int64_t n) {
    static std::mutex mutex;
    static std::vector<std::shared_ptr<const Plan<T>>> recent;
    {
        std::lock_guard<std::mutex> lock(mutex);
        for (const auto& p : recent) if (p->n == n) return p;
    }
    auto plan = make_plan<T>(n);
    std::lock_guard<std::mutex> lock(mutex);
    if (recent.size() >= 8) recent.erase(recent.begin());
    recent.push_back(plan);
    return plan;
}

enum class Form { Real, Complex, Half };   // Half: the spectrum of a real signal, entries 0 .. n / 2

// One transform of length n along the middle dimension of [outer, n_in, inner]: the input is cut or
// zero-padded, the output has n_out entries per line.
template <typename T>
void transform(const T* in, Form in_form, int64_t outer, int64_t n_in, int64_t inner, int64_t n, bool inverse,
               T* out, int64_t n_out, bool complex_out) {
    static constexpr int64_t kLines = 16;
    const auto plan = get_plan<T>(n);
    const int64_t used = std::min(n_in, in_form == Form::Half ? n / 2 + 1 : n), total = outer * inner;
    const T scale = inverse ? static_cast<T>(1.0 / static_cast<double>(n)) : T(1);
    const int64_t pair_in = in_form == Form::Real ? 1 : 2, pair_out = complex_out ? 2 : 1;
    // Two real lines a, b travel as one complex line a + i b.
    const bool two = in_form == Form::Real || (in_form == Form::Half && !complex_out);
    const int64_t group = two ? 2 * kLines : kLines;
    detail::parallel_units((total + group - 1) / group, kLines * n * 8, [&](int64_t begin, int64_t end) {
        std::vector<T> store(static_cast<size_t>(4 * n * kLines));
        for (int64_t g = begin; g < end; ++g) {
            const int64_t first = g * group, count = std::min(group, total - first), lines = two ? (count + 1) / 2 : count;
            const T* from[2 * kLines];
            T* to[2 * kLines];
            for (int64_t b = 0; b < count; ++b) {
                const int64_t o = (first + b) / inner, i = (first + b) % inner;
                from[b] = in + (o * n_in * inner + i) * pair_in;
                to[b] = out + (o * n_out * inner + i) * pair_out;
            }
            T *xr = store.data(), *xi = xr + n * lines, *yr = xi + n * lines, *yi = yr + n * lines;
            std::fill(xr, yr, T(0));
            const int64_t is = inner * pair_in, os = inner * pair_out;
            for (int64_t k = 0; k < used; ++k) {
                T *r = xr + k * lines, *i = xi + k * lines;
                if (in_form == Form::Complex) {
                    for (int64_t b = 0; b < lines; ++b) { r[b] = from[b][k * is]; i[b] = from[b][k * is + 1]; }
                } else if (in_form == Form::Real) {
                    for (int64_t b = 0; b < count; ++b) (b % 2 ? i : r)[b / 2] = from[b][k * is];
                } else {   // half spectrum of a real line; its mirror is the conjugate
                    const int64_t mirror = (n - k) % n;
                    T *mr = xr + mirror * lines, *mi = xi + mirror * lines;
                    for (int64_t b = 0; b < lines; ++b) {
                        const bool own = mirror == k;   // the entries that are their own mirror are real
                        const T *a = from[2 * b], *c = 2 * b + 1 < count ? from[2 * b + 1] : nullptr;
                        const T ar = a[k * is], ai = own ? T(0) : a[k * is + 1];
                        const T cr = c ? c[k * is] : T(0), ci = c && !own ? c[k * is + 1] : T(0);
                        r[b] = ar - ci; i[b] = ai + cr;
                        mr[b] = ar + ci; mi[b] = cr - ai;
                    }
                }
            }
            if (inverse) forward(*plan, lines, xi, xr, yi, yr);   // swapped parts: conjugate transform
            else forward(*plan, lines, xr, xi, yr, yi);
            for (int64_t k = 0; k < n_out; ++k) {
                const T *r = xr + k * lines, *i = xi + k * lines;
                if (!complex_out) {
                    for (int64_t b = 0; b < count; ++b) to[b][k * os] = (b % 2 ? i : r)[b / 2] * scale;
                } else if (!two) {
                    for (int64_t b = 0; b < lines; ++b) { to[b][k * os] = r[b] * scale; to[b][k * os + 1] = i[b] * scale; }
                } else {
                    const int64_t mirror = (n - k) % n;
                    const T *mr = xr + mirror * lines, *mi = xi + mirror * lines, half = scale / 2;
                    for (int64_t b = 0; b < lines; ++b) {
                        to[2 * b][k * os] = (r[b] + mr[b]) * half;
                        to[2 * b][k * os + 1] = (i[b] - mi[b]) * half;
                        if (2 * b + 1 >= count) continue;
                        to[2 * b + 1][k * os] = (i[b] + mi[b]) * half;
                        to[2 * b + 1][k * os + 1] = (mr[b] - r[b]) * half;
                    }
                }
            }
        }
    });
}

}  // namespace fft_detail
}  // namespace native
}  // namespace at
