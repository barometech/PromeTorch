#pragma once

// ============================================================================
// Copy between two strided layouts of the same shape
// ============================================================================
// Backs contiguous(), channels-last conversion, clone() of a view and copy_(). Only bytes
// are moved, so the element is identified by its size and every dtype is covered.
// Dimensions are sorted by destination stride and merged where both layouts allow it;
// a run that is dense on both sides becomes memcpy, a transpose is walked in square tiles
// (one source cache line then serves a whole tile row), large copies use the thread pool.
// The ranges must not overlap.

#include "c10/util/Exception.h"
#include "c10/util/ThreadPool.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace at {
namespace native {
namespace detail {

// Large blocks are shared by the pool: the part a thread writes is then in its core's cache for
// the next operator.
constexpr int64_t kSerialBytes = int64_t(1) << 17;

inline void copy_bytes(void* dst, const void* src, size_t nbytes) {
    const int64_t n = static_cast<int64_t>(nbytes);
    if (n == 0) return;   // memcpy of null pointers is undefined
    if (n <= kSerialBytes) { std::memcpy(dst, src, nbytes); return; }
    c10::get_thread_pool().parallel_for(0, n, [&](int64_t b, int64_t e) {
        std::memcpy(static_cast<char*>(dst) + b, static_cast<const char*>(src) + b, static_cast<size_t>(e - b));
    }, /*min_grain=*/1);
}

template <typename T>
void fill_elements(T* p, int64_t n, T value) {
    if (n * static_cast<int64_t>(sizeof(T)) <= kSerialBytes) { std::fill(p, p + n, value); return; }
    c10::get_thread_pool().parallel_for(0, n, [&](int64_t b, int64_t e) { std::fill(p + b, p + e, value); }, /*min_grain=*/1);
}

inline void zero_bytes(void* p, size_t nbytes) {
    if (nbytes != 0) fill_elements(static_cast<unsigned char*>(p), static_cast<int64_t>(nbytes), static_cast<unsigned char>(0));
}

template <typename T>
void strided_copy_elements(T* dst, const T* src, int64_t ndim, const int64_t* sizes,
                           const int64_t* dst_strides, const int64_t* src_strides) {
    struct Dim { int64_t n, d, s; };
    std::vector<Dim> dims;
    int64_t total = 1;
    for (int64_t i = 0; i < ndim; ++i) {
        total *= sizes[i];
        if (sizes[i] != 1) dims.push_back({sizes[i], dst_strides[i], src_strides[i]});
    }
    if (total == 0) return;
    if (dims.empty()) { *dst = *src; return; }

    std::stable_sort(dims.begin(), dims.end(), [](const Dim& a, const Dim& b) { return a.d > b.d; });
    size_t last = 0;
    for (size_t i = 1; i < dims.size(); ++i) {
        if (dims[last].d == dims[i].d * dims[i].n && dims[last].s == dims[i].s * dims[i].n) {
            dims[last] = {dims[last].n * dims[i].n, dims[i].d, dims[i].s};
        } else {
            dims[++last] = dims[i];
        }
    }
    dims.resize(last + 1);

    const Dim inner = dims.back();
    dims.pop_back();
    const bool dense = inner.d == 1 && inner.s == 1;

    // Transposed pair: the source is dense along an outer dimension.
    constexpr int64_t kTile = sizeof(T) <= 4 ? 32 : 16;
    Dim row{1, 0, 0};
    if (!dense) {
        for (size_t i = dims.size(); i-- > 0;) {
            if (dims[i].s == 1) {
                row = dims[i];
                dims.erase(dims.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
    }
    const int64_t tiles = (row.n + kTile - 1) / kTile;
    int64_t outer = 1;
    for (const Dim& d : dims) outer *= d.n;

    // Inner runs: any range of elements is a unit of work, so one long run is shared too.
    if (row.n == 1) {
        auto run = [&](int64_t begin, int64_t end) {
            for (int64_t pos = begin; pos < end;) {
                int64_t rest = pos / inner.n;
                const int64_t skip = pos % inner.n;
                T* d0 = dst + skip * inner.d;
                const T* s0 = src + skip * inner.s;
                for (size_t i = dims.size(); i-- > 0;) {
                    const int64_t at = rest % dims[i].n;
                    rest /= dims[i].n;
                    d0 += at * dims[i].d;
                    s0 += at * dims[i].s;
                }
                // Walk the innermost outer dimension without recomputing the offsets.
                const Dim step = dims.empty() ? Dim{1, 0, 0} : dims.back();
                int64_t left = step.n - (pos / inner.n) % step.n, from = skip;
                for (; left > 0 && pos < end; --left) {
                    const int64_t n = std::min(inner.n - from, end - pos);
                    if (dense) {
                        std::memcpy(static_cast<void*>(d0), s0, static_cast<size_t>(n) * sizeof(T));
                    } else if (inner.d == 1) {
                        for (int64_t j = 0; j < n; ++j) d0[j] = s0[j * inner.s];
                    } else {
                        for (int64_t j = 0; j < n; ++j) d0[j * inner.d] = s0[j * inner.s];
                    }
                    pos += n;
                    d0 += step.d - from * inner.d;
                    s0 += step.s - from * inner.s;
                    from = 0;
                }
            }
        };
        if (total * static_cast<int64_t>(sizeof(T)) <= kSerialBytes) run(0, total);
        else c10::get_thread_pool().parallel_for(0, total, run, /*min_grain=*/1);
        return;
    }

    // One unit of work: kTile rows of a transposed pair.
    auto run = [&](int64_t begin, int64_t end) {
        for (int64_t unit = begin; unit < end;) {
            int64_t rest = unit / tiles;
            T* d0 = dst;
            const T* s0 = src;
            for (size_t i = dims.size(); i-- > 0;) {
                const int64_t at = rest % dims[i].n;
                rest /= dims[i].n;
                d0 += at * dims[i].d;
                s0 += at * dims[i].s;
            }
            const int64_t r0 = (unit % tiles) * kTile, r1 = std::min(row.n, r0 + kTile);
            for (int64_t c0 = 0; c0 < inner.n; c0 += kTile) {
                const int64_t c1 = std::min(inner.n, c0 + kTile);
                for (int64_t r = r0; r < r1; ++r) {
                    T* d = d0 + r * row.d;
                    const T* s = s0 + r;
                    for (int64_t c = c0; c < c1; ++c) d[c * inner.d] = s[c * inner.s];
                }
            }
            ++unit;
        }
    };

    const int64_t units = outer * tiles;
    if (total * static_cast<int64_t>(sizeof(T)) < 2 * kSerialBytes || units == 1) {
        run(0, units);
    } else {
        c10::get_thread_pool().parallel_for(0, units, run, /*min_grain=*/1);
    }
}

inline void strided_copy(size_t element_size, void* dst, const void* src, int64_t ndim,
                         const int64_t* sizes, const int64_t* dst_strides, const int64_t* src_strides) {
    struct Wide { uint64_t v[2]; };
    auto run = [&](auto unit) {
        using T = decltype(unit);
        strided_copy_elements(static_cast<T*>(dst), static_cast<const T*>(src), ndim, sizes,
                              dst_strides, src_strides);
    };
    switch (element_size) {
        case 1:  run(uint8_t()); break;
        case 2:  run(uint16_t()); break;
        case 4:  run(uint32_t()); break;
        case 8:  run(uint64_t()); break;
        case 16: run(Wide()); break;
        default: PT_ERROR("strided copy: unsupported element size ", element_size);
    }
}

}  // namespace detail
}  // namespace native
}  // namespace at
