#pragma once

// ============================================================================
// Bulk random numbers
// ============================================================================
// One 64-bit draw from the caller's generator keys the whole fill. The output is cut into blocks,
// each produced by its own xoshiro128++ streams (eight lanes, seeded with SplitMix64 from the key
// and the block number), so a fill is reproducible from the seed, does not depend on the number of
// threads and is computed in parallel.
// xoshiro128++: D. Blackman, S. Vigna, "Scrambled linear pseudorandom number generators", 2021.

#include "c10/util/ThreadPool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace c10 {

class RandomLanes {
public:
    static constexpr int kLanes = 8;

    RandomLanes(uint64_t key, uint64_t block) {
        uint64_t x = key ^ (block * 0xD1342543DE82EF95ull);
        auto next = [&x] {   // SplitMix64
            uint64_t z = (x += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            return z ^ (z >> 31);
        };
        for (int i = 0; i < kLanes; ++i) {
            const uint64_t a = next(), b = next();
            s0_[i] = static_cast<uint32_t>(a) | 1u;   // the all-zero state is not allowed
            s1_[i] = static_cast<uint32_t>(a >> 32);
            s2_[i] = static_cast<uint32_t>(b);
            s3_[i] = static_cast<uint32_t>(b >> 32);
        }
    }

    // n is a multiple of kLanes
    void fill(uint32_t* out, int64_t n) {
        for (int64_t at = 0; at < n; at += kLanes) {
            for (int i = 0; i < kLanes; ++i) {
                const uint32_t sum = s0_[i] + s3_[i];
                out[at + i] = ((sum << 7) | (sum >> 25)) + s0_[i];
                const uint32_t t = s1_[i] << 9;
                s2_[i] ^= s0_[i];
                s3_[i] ^= s1_[i];
                s1_[i] ^= s2_[i];
                s0_[i] ^= s3_[i];
                s2_[i] ^= t;
                s3_[i] = (s3_[i] << 11) | (s3_[i] >> 21);
            }
        }
    }

private:
    uint32_t s0_[kLanes], s1_[kLanes], s2_[kLanes], s3_[kLanes];
};

// convert(words, out, count) turns count * WordsPerItem random words into `count` values.
template <int WordsPerItem, typename T, typename Convert>
void random_fill(T* data, int64_t n, uint64_t key, Convert convert) {
    static constexpr int64_t kBlock = 1024;   // static: MSVC needs it for the array in the lambda
    auto run = [&](int64_t begin, int64_t end) {
        alignas(16) uint32_t words[kBlock * WordsPerItem];
        for (int64_t b = begin; b < end; ++b) {
            const int64_t count = std::min(kBlock, n - b * kBlock);
            RandomLanes(key, static_cast<uint64_t>(b)).fill(words, (count * WordsPerItem + 7) / 8 * 8);
            convert(words, data + b * kBlock, count);
        }
    };
    const int64_t blocks = (n + kBlock - 1) / kBlock;
    if (n <= 16 * kBlock) run(0, blocks);
    else get_thread_pool().parallel_for(0, blocks, run, /*min_grain=*/1);
}

inline float unit_float(uint32_t w) { return static_cast<float>(static_cast<int32_t>(w >> 8)) * 0x1p-24f; }
inline double unit_double(uint32_t a, uint32_t b) {
    return static_cast<double>(((static_cast<uint64_t>(a) << 32) | b) >> 11) * 0x1p-53;
}

// Uniform on [low, high)
inline void uniform_fill(float* data, int64_t n, double low, double high, uint64_t key) {
    const float lo = static_cast<float>(low), hi = static_cast<float>(high), span = static_cast<float>(high - low);
    const float last = low < high ? std::nextafter(hi, lo) : lo;   // lo + u * span may round up to hi
    random_fill<1>(data, n, key, [=](const uint32_t* w, float* out, int64_t count) {
        for (int64_t i = 0; i < count; ++i) {
            const float v = lo + unit_float(w[i]) * span;
            out[i] = v < hi ? v : last;
        }
    });
}
inline void uniform_fill(double* data, int64_t n, double low, double high, uint64_t key) {
    const double span = high - low, last = low < high ? std::nextafter(high, low) : low;
    random_fill<2>(data, n, key, [=](const uint32_t* w, double* out, int64_t count) {
        for (int64_t i = 0; i < count; ++i) {
            const double v = low + unit_double(w[2 * i], w[2 * i + 1]) * span;
            out[i] = v < high ? v : last;
        }
    });
}

// Normal(mean, std), Box-Muller. The radius uses a full 32-bit (float) / 53-bit (double) uniform.
template <typename T>
void normal_fill(T* data, int64_t n, double mean, double std, uint64_t key) {
    static constexpr int kWords = sizeof(T) == 4 ? 1 : 2;
    const T m = static_cast<T>(mean), s = static_cast<T>(std), tau = static_cast<T>(6.283185307179586476925286766559);
    random_fill<kWords>(data, n, key, [=](const uint32_t* w, T* out, int64_t count) {
        for (int64_t i = 0; i < count; i += 2) {
            // The words of a pair exist even when only its first value is stored.
            T u, v;   // u in (0, 1]
            if constexpr (kWords == 1) {
                u = (static_cast<T>(w[i]) + T(1)) * T(0x1p-32);
                v = unit_float(w[i + 1]);
            } else {
                u = T(1) - unit_double(w[2 * i], w[2 * i + 1]);
                v = unit_double(w[2 * i + 2], w[2 * i + 3]);
            }
            const T radius = s * std::sqrt(T(-2) * std::log(u)), angle = tau * v;
            out[i] = m + radius * std::cos(angle);
            if (i + 1 < count) out[i + 1] = m + radius * std::sin(angle);
        }
    });
}

// Integers uniform on [low, high)
template <typename T>
void integer_fill(T* data, int64_t n, int64_t low, int64_t high, uint64_t key) {
    const uint64_t range = static_cast<uint64_t>(high) - static_cast<uint64_t>(low);
    random_fill<2>(data, n, key, [=](const uint32_t* w, T* out, int64_t count) {
        for (int64_t i = 0; i < count; ++i) {
            const uint64_t r = (static_cast<uint64_t>(w[2 * i]) << 32) | w[2 * i + 1];
            out[i] = static_cast<T>(static_cast<int64_t>(static_cast<uint64_t>(low) + r % range));
        }
    });
}

// `kept` with probability 1 - p, else 0
inline void dropout_fill(float* data, int64_t n, double p, float kept, uint64_t key) {
    if (p >= 1.0) { std::fill(data, data + n, 0.0f); return; }
    const uint32_t limit = static_cast<uint32_t>(std::min(4294967295.0, (1.0 - p) * 4294967296.0));
    random_fill<1>(data, n, key, [=](const uint32_t* w, float* out, int64_t count) {
        for (int64_t i = 0; i < count; ++i) out[i] = w[i] < limit ? kept : 0.0f;
    });
}

}  // namespace c10
