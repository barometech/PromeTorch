#pragma once

// ============================================================================
// Kernels of the reductions, scans and sorts along one dimension
// ============================================================================
// A dense tensor reduced over `dim` is a block [outer, n, inner]. inner == 1 reduces runs of
// memory; inner > 1 combines whole rows, so memory is read in order and the loop vectorizes
// (the former element-at-a-time walk jumped `inner` elements per step). Work is split over the
// thread pool so that the result does not depend on the number of threads.

#include "aten/src/ATen/native/cpu/ElementLoops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <vector>

namespace at {
namespace native {
namespace detail {

struct DimBlock {
    int64_t outer = 1, n = 1, inner = 1;
    DimBlock(c10::IntArrayRef sizes, int64_t dim) {
        for (int64_t d = 0; d < static_cast<int64_t>(sizes.size()); ++d) {
            (d < dim ? outer : d == dim ? n : inner) *= sizes[d];
        }
    }
    int64_t total() const { return outer * n * inner; }
};

// Runs f(o, begin, end) for every outer index and range of inner indices.
constexpr int64_t kInnerBlock = 2048;
template <typename F>
void for_dim_blocks(const DimBlock& b, F f, int64_t grain = kCheapGrain) {
    int64_t width = kInnerBlock;
    if (b.total() > grain) {   // few outer indices: narrower blocks, so that every thread gets some
        const int64_t share = b.inner * b.outer / c10::get_thread_pool().num_threads();
        width = std::min(kInnerBlock, std::max<int64_t>(64, (share + 15) / 16 * 16));
    }
    const int64_t blocks = (b.inner + width - 1) / width;
    auto run = [&](int64_t begin, int64_t end) {
        for (int64_t u = begin; u < end; ++u) {
            const int64_t j = (u % blocks) * width;
            f(u / blocks, j, std::min(b.inner, j + width));
        }
    };
    if (b.total() <= grain) run(0, b.outer * blocks);
    else c10::get_thread_pool().parallel_for(0, b.outer * blocks, run, /*min_grain=*/1);
}

template<typename T> inline bool max_improves(T v, T best) { return !(v <= best) && best == best; }
template<typename T> inline bool min_improves(T v, T best) { return !(v >= best) && best == best; }

// step(step(init, get(0)), get(1))... with `step` associative; eight lanes, so the loop vectorizes.
template <typename Acc, typename Get, typename Step>
Acc fold_map(int64_t n, Acc init, Get get, Step step) {
    constexpr int64_t L = 8;
    Acc lane[L];
    for (int64_t k = 0; k < L; ++k) lane[k] = init;
    int64_t i = 0;
    for (; i + L <= n; i += L) {
        for (int64_t k = 0; k < L; ++k) lane[k] = step(lane[k], get(i + k));
    }
    for (; i < n; ++i) lane[0] = step(lane[0], get(i));
    for (int64_t w = L / 2; w > 0; w /= 2) {
        for (int64_t k = 0; k < w; ++k) lane[k] = step(lane[k], lane[k + w]);
    }
    return lane[0];
}

template <typename Acc, typename T, typename Step>
Acc fold_run(const T* p, int64_t n, Acc init, Step step) {
    return fold_map<Acc>(n, init, [p](int64_t i) { return static_cast<Acc>(p[i]); }, step);
}

// The whole tensor: fixed-size blocks folded in parallel, then combined in order.
template <typename Acc, typename Run, typename Step>
Acc fold_blocks(int64_t n, Acc init, Run run, Step step) {
    constexpr int64_t B = 16384;
    const int64_t blocks = (n + B - 1) / B;
    if (blocks <= 1) return step(init, run(0, n));
    std::vector<Acc> part(static_cast<size_t>(blocks));
    c10::get_thread_pool().parallel_for(0, blocks, [&](int64_t b, int64_t e) {
        for (int64_t k = b; k < e; ++k) part[static_cast<size_t>(k)] = run(k * B, std::min(n, (k + 1) * B));
    }, blocks <= 2 ? blocks : 1);
    // Pairwise, which also keeps the rounding error of a long sum small.
    for (size_t w = part.size(); w > 1; w = (w + 1) / 2) {
        for (size_t k = 0; k < w / 2; ++k) part[k] = step(part[2 * k], part[2 * k + 1]);
        if (w % 2) part[w / 2] = part[w - 1];
    }
    return step(init, part[0]);
}

// out[line] = the step-fold of map(x) over the line.
template <typename Acc, typename T, typename Map, typename Step>
void fold_dim_map(const T* in, Acc* out, const DimBlock& b, Acc init, Map map, Step step) {
    for_dim_blocks(b, [&](int64_t o, int64_t j0, int64_t j1) {
        const T* base = in + o * b.n * b.inner;
        Acc* row = out + o * b.inner;
        if (b.inner == 1) { *row = fold_map<Acc>(b.n, init, [&](int64_t i) { return static_cast<Acc>(map(base[i])); }, step); return; }
        for (int64_t j = j0; j < j1; ++j) row[j] = init;
        for (int64_t r = 0; r < b.n; ++r) {
            const T* x = base + r * b.inner;
            PT_IVDEP
            for (int64_t j = j0; j < j1; ++j) row[j] = step(row[j], static_cast<Acc>(map(x[j])));
        }
    });
}
template <typename Acc, typename T, typename Step>
void fold_dim(const T* in, Acc* out, const DimBlock& b, Acc init, Step step) {
    fold_dim_map(in, out, b, init, [](T v) { return v; }, step);
}

// Running fold (cumsum, cumprod). Float accumulates in double, as PyTorch does: the error of a
// single-precision running sum grows with the length.
template <typename Acc, typename T, typename Step>
void scan_dim(const T* in, Acc* out, const DimBlock& b, Acc init, Step step) {
    using Wide = std::conditional_t<std::is_same<Acc, float>::value, double, Acc>;
    for_dim_blocks(b, [&](int64_t o, int64_t j0, int64_t j1) {
        const T* x = in + o * b.n * b.inner + j0;
        Acc* y = out + o * b.n * b.inner + j0;
        const int64_t w = j1 - j0;
        if (w == 1) {
            Wide acc = static_cast<Wide>(init);
            for (int64_t r = 0; r < b.n; ++r) {
                acc = step(acc, static_cast<Wide>(x[r * b.inner]));
                y[r * b.inner] = static_cast<Acc>(acc);
            }
            return;
        }
        Wide acc[kInnerBlock];
        std::fill(acc, acc + w, static_cast<Wide>(init));
        for (int64_t r = 0; r < b.n; ++r, x += b.inner, y += b.inner) {
            PT_IVDEP
            for (int64_t j = 0; j < w; ++j) {
                acc[j] = step(acc[j], static_cast<Wide>(x[j]));
                y[j] = static_cast<Acc>(acc[j]);
            }
        }
    });
}

// Extreme value and the position of its first occurrence; improves(v, best) says that v replaces
// best. Either output may be null.
template <typename T, typename Improves>
void extreme_dim(const T* in, T* values, int64_t* indices, const DimBlock& b, Improves improves) {
    for_dim_blocks(b, [&](int64_t o, int64_t j0, int64_t j1) {
        const T* base = in + o * b.n * b.inner;
        if (b.inner == 1) {
            const T best = fold_run(base + 1, b.n - 1, base[0],
                                    [&](T a, T v) { return improves(v, a) ? v : a; });
            if (values) values[o] = best;
            if (indices) {
                int64_t r = 0;
                if (best == best) { while (r + 1 < b.n && !(base[r] == best)) ++r; }
                else              { while (r + 1 < b.n && base[r] == base[r]) ++r; }
                indices[o] = r;
            }
            return;
        }
        const int64_t w = j1 - j0;
        T best[kInnerBlock];
        int64_t at[kInnerBlock];
        std::copy(base + j0, base + j1, best);
        std::fill(at, at + w, int64_t(0));
        for (int64_t r = 1; r < b.n; ++r) {
            const T* x = base + r * b.inner + j0;
            PT_IVDEP
            for (int64_t j = 0; j < w; ++j) {
                const bool take = improves(x[j], best[j]);
                best[j] = take ? x[j] : best[j];
                at[j] = take ? r : at[j];
            }
        }
        if (values) std::copy(best, best + w, values + o * b.inner + j0);
        if (indices) std::copy(at, at + w, indices + o * b.inner + j0);
    });
}

// ----------------------------------------------------------------------------
// Sorting: every value becomes an unsigned key whose order is the sort order (NaN is the largest
// value, -0 equals +0), paired with its position. Ties keep their original order.
// ----------------------------------------------------------------------------
template <typename T>
inline auto order_key(T v) {
    if constexpr (std::is_same<T, float>::value) {
        if (v != v) return UINT32_MAX;
        uint32_t u;
        v += 0.0f;   // -0 -> +0
        std::memcpy(&u, &v, sizeof(u));
        return u >> 31 ? ~u : u | (uint32_t(1) << 31);
    } else if constexpr (std::is_same<T, double>::value) {
        if (v != v) return UINT64_MAX;
        uint64_t u;
        v += 0.0;
        std::memcpy(&u, &v, sizeof(u));
        return u >> 63 ? ~u : u | (uint64_t(1) << 63);
    } else if constexpr (sizeof(T) <= 4) {
        return static_cast<uint32_t>(static_cast<int64_t>(v) + (std::is_signed<T>::value ? int64_t(1) << 31 : 0));
    } else {
        return static_cast<uint64_t>(v) ^ (std::is_signed<T>::value ? uint64_t(1) << 63 : 0);
    }
}

template <typename Key>
struct Ranked {
    Key key;
    std::conditional_t<sizeof(Key) == 4, uint32_t, uint64_t> pos;
    bool operator<(const Ranked& o) const { return key != o.key ? key < o.key : pos < o.pos; }
};

// Least-significant-digit radix sort; a digit shared by all keys costs one counting pass.
template <typename Key>
void sort_ranked(std::vector<Ranked<Key>>& v, std::vector<Ranked<Key>>& spare) {
    if (v.size() < 1024) { std::sort(v.begin(), v.end()); return; }
    constexpr int kBits = sizeof(Key) == 4 ? 11 : 13;
    constexpr size_t kBuckets = size_t(1) << kBits;
    spare.resize(v.size());
    std::vector<size_t> count(kBuckets);
    for (int shift = 0; shift < static_cast<int>(sizeof(Key)) * 8; shift += kBits) {
        std::fill(count.begin(), count.end(), size_t(0));
        for (const auto& e : v) ++count[(e.key >> shift) & (kBuckets - 1)];
        if (count[(v[0].key >> shift) & (kBuckets - 1)] == v.size()) continue;
        size_t at = 0;
        for (size_t& c : count) { const size_t n = c; c = at; at += n; }
        for (const auto& e : v) spare[count[(e.key >> shift) & (kBuckets - 1)]++] = e;
        v.swap(spare);
    }
}

// The first k elements of every slice in sorted order.
template <typename T>
void sort_dim(const T* in, T* values, int64_t* indices, const DimBlock& b, int64_t k, bool descending) {
    using Key = decltype(order_key(T()));
    const int64_t slices = b.outer * b.inner;
    if (k == 0 || slices == 0) return;
    PT_CHECK_MSG(sizeof(Key) == 8 || b.n <= static_cast<int64_t>(UINT32_MAX), "sort: dimension is too long");
    auto run = [&](int64_t begin, int64_t end) {
        std::vector<Ranked<Key>> v(static_cast<size_t>(b.n)), spare;
        for (int64_t s = begin; s < end; ++s) {
            const T* x = in + (s / b.inner) * b.n * b.inner + s % b.inner;
            const int64_t base = (s / b.inner) * k * b.inner + s % b.inner;
            for (int64_t r = 0; r < b.n; ++r) {
                const Key key = order_key(x[r * b.inner]);
                v[static_cast<size_t>(r)] = {descending ? static_cast<Key>(~key) : key,
                                             static_cast<decltype(Ranked<Key>::pos)>(r)};
            }
            if (k == b.n) {
                sort_ranked(v, spare);
            } else if (k * 16 <= b.n) {
                std::partial_sort(v.begin(), v.begin() + k, v.end());
            } else {
                std::nth_element(v.begin(), v.begin() + k, v.end());
                std::sort(v.begin(), v.begin() + k);
            }
            for (int64_t r = 0; r < k; ++r) {
                const int64_t pos = static_cast<int64_t>(v[static_cast<size_t>(r)].pos);
                values[base + r * b.inner] = x[pos * b.inner];
                indices[base + r * b.inner] = pos;
            }
        }
    };
    if (b.total() <= kCostlyGrain) run(0, slices);
    else c10::get_thread_pool().parallel_for(0, slices, run, /*min_grain=*/1);
}

}  // namespace detail
}  // namespace native
}  // namespace at
