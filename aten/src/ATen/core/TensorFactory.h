#pragma once

#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/core/Tensor.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/ScalarType.h"
#include "c10/core/Device.h"
#include "aten/src/ATen/native/cpu/StridedCopy.h"
#include "c10/util/RandomFill.h"
#include <random>
#include <chrono>
#include <cstring>
#include <locale>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace at {

#ifdef PT_USE_CUDA
// Defined in cuda/CUDADispatch.h.
PT_OPS_API Tensor empty_cuda(c10::IntArrayRef sizes, c10::ScalarType dtype, int device);
PT_OPS_API Tensor to_cuda(const Tensor& src, int device);
// Factories fill host memory; for a CUDA device they build the tensor on the host and upload it.
#define PT_DEVICE_FACTORY(call)                                                                  \
    if (options.device().is_cuda()) {                                                            \
        const TensorOptions host_options = TensorOptions(options).device(c10::kCPU);             \
        return to_cuda(call, std::max<int>(options.device().index(), 0));                        \
    }
#else
#define PT_DEVICE_FACTORY(call)
#endif

// Half and BFloat16 values are produced in Float and rounded once.
#define PT_HOST_FACTORY(call)                                                                    \
    PT_DEVICE_FACTORY(call)                                                                      \
    if (options.dtype() == c10::ScalarType::Half || options.dtype() == c10::ScalarType::BFloat16) { \
        TensorOptions host_options = options;                                                    \
        host_options = host_options.dtype(c10::ScalarType::Float).requires_grad(false);          \
        Tensor made = (call).to(options.dtype());                                                \
        if (options.requires_grad()) made.set_requires_grad(true);                               \
        return made;                                                                             \
    }

// ============================================================================
// Random Number Generator
// ============================================================================
// Reproducibility contract: every framework RNG consumer (at::rand/randn/
// randint/randperm/multinomial, weight initialisation in torch::nn::init and
// the built-in modules, dropout modules / F::dropout / attention dropout,
// DataLoader shuffling and samplers without an explicit seed, random_split,
// torch::data transforms) draws from Generator::getDefault(). Hence
// at::manual_seed(s) makes all of them reproducible, and
// get_rng_state()/set_rng_state() capture/restore their complete state
// (checkpoint + resume continues the random stream exactly).
// Samplers constructed with an explicit seed own a private engine instead;
// DistributedSampler derives its permutation from (seed + epoch) only.
// Streams are reproducible for a given standard library: distributions and
// std::shuffle are implementation-defined, so libstdc++ and MSVC STL produce
// different values for the same seed.
// Thread safety: draws must hold mutex(); the helpers below do.

class Generator;

namespace detail {
// Per-thread redirection of Generator::getDefault() (see GeneratorGuard).
inline Generator*& generator_override() {
    static thread_local Generator* current = nullptr;
    return current;
}
} // namespace detail

class PT_API Generator {
public:
    // The process-wide default generator, unless the calling thread installed
    // another one with GeneratorGuard (DataLoader workers do this so that the
    // random draws made while loading batch k do not depend on scheduling).
    static Generator& getDefault() {
        if (Generator* g = detail::generator_override()) {
            return *g;
        }
        static Generator instance;
        return instance;
    }

    Generator() : gen_(static_cast<uint64_t>(
        std::chrono::high_resolution_clock::now().time_since_epoch().count()
    )) {}

    explicit Generator(uint64_t seed) : gen_(seed) {}

    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    void manual_seed(uint64_t seed) {
        std::lock_guard<std::mutex> lock(mutex_);
        gen_.seed(seed);
    }

    // One uniformly distributed 64-bit value (thread-safe).
    uint64_t random_u64() {
        std::lock_guard<std::mutex> lock(mutex_);
        return gen_();
    }

    uint64_t seed() {
        std::lock_guard<std::mutex> lock(mutex_);
        std::uniform_int_distribution<uint64_t> dist;
        return dist(gen_);
    }

    // Raw engine access: hold mutex() for the whole sequence of draws.
    std::mt19937_64& engine() { return gen_; }
    std::mutex& mutex() { return mutex_; }

    // Complete engine state in the standard textual form of
    // std::mersenne_twister_engine (identical on every conforming library).
    std::string get_state() {
        std::ostringstream os;
        os.imbue(std::locale::classic());
        std::lock_guard<std::mutex> lock(mutex_);
        os << gen_;
        return os.str();
    }

    void set_state(const std::string& state) {
        std::istringstream is(state);
        is.imbue(std::locale::classic());
        std::mt19937_64 restored;
        is >> restored;
        if (is.fail() || !(is >> std::ws).eof()) {
            throw std::invalid_argument("Generator::set_state: malformed generator state");
        }
        std::lock_guard<std::mutex> lock(mutex_);
        gen_ = restored;
    }

private:
    std::mutex mutex_;
    std::mt19937_64 gen_;
};

// Makes `g` the generator returned by Generator::getDefault() on the calling
// thread for the lifetime of the guard (restores the previous one after).
class GeneratorGuard {
public:
    explicit GeneratorGuard(Generator& g) : prev_(detail::generator_override()) {
        detail::generator_override() = &g;
    }
    ~GeneratorGuard() { detail::generator_override() = prev_; }
    GeneratorGuard(const GeneratorGuard&) = delete;
    GeneratorGuard& operator=(const GeneratorGuard&) = delete;

private:
    Generator* prev_;
};

// ============================================================================
// Factory Functions Implementation
// ============================================================================

namespace detail {
PT_OPS_API Tensor make_tensor(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
);

// Fill tensor with value
template<typename T>
void fill_tensor(Tensor& tensor, T value) {
    native::detail::fill_elements(tensor.mutable_data_ptr<T>(), tensor.numel(), value);
}

// Fill tensor with uniform random values
template<typename T>
void fill_uniform(Tensor& tensor, T low, T high, Generator& gen) {
    std::lock_guard<std::mutex> lock(gen.mutex());
    if constexpr (std::is_floating_point_v<T>) c10::uniform_fill(tensor.mutable_data_ptr<T>(), tensor.numel(), low, high, gen.engine()());
    else c10::integer_fill(tensor.mutable_data_ptr<T>(), tensor.numel(), static_cast<int64_t>(low), static_cast<int64_t>(high) + 1, gen.engine()());
}

// Fill tensor with normal random values
template<typename T>
void fill_normal(Tensor& tensor, T mean, T std, Generator& gen) {
    std::lock_guard<std::mutex> lock(gen.mutex());
    c10::normal_fill(tensor.mutable_data_ptr<T>(), tensor.numel(), static_cast<double>(mean), static_cast<double>(std), gen.engine()());
}

} // namespace detail
PT_OPS_API Tensor empty(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor empty(
    c10::IntArrayRef sizes,
    c10::ScalarType dtype,
    c10::Device device = c10::kCPU
);
PT_OPS_API Tensor empty_like(const Tensor& other);
PT_OPS_API Tensor zeros(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor zeros(
    c10::IntArrayRef sizes,
    c10::ScalarType dtype,
    c10::Device device = c10::kCPU
);
PT_OPS_API Tensor zeros_like(const Tensor& other);
PT_OPS_API Tensor ones(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor ones(
    c10::IntArrayRef sizes,
    c10::ScalarType dtype,
    c10::Device device = c10::kCPU
);
PT_OPS_API Tensor ones_like(const Tensor& other);
PT_OPS_API Tensor full(
    c10::IntArrayRef sizes,
    Scalar fill_value,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor full_like(const Tensor& other, Scalar fill_value);
PT_OPS_API Tensor arange(
    Scalar start,
    Scalar end,
    Scalar step = 1,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor arange(
    Scalar end,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor linspace(
    Scalar start,
    Scalar end,
    int64_t steps,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor logspace(
    Scalar start,
    Scalar end,
    int64_t steps,
    double base = 10.0,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor eye(
    int64_t n,
    int64_t m,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor eye(
    int64_t n,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor rand(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor rand_like(const Tensor& other);
PT_OPS_API Tensor randn(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
);
PT_OPS_API Tensor randn_like(const Tensor& other);
PT_OPS_API Tensor randint(
    int64_t low,
    int64_t high,
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions().dtype(c10::ScalarType::Long)
);
PT_OPS_API Tensor randint(
    int64_t high,
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions().dtype(c10::ScalarType::Long)
);
PT_OPS_API Tensor randperm(
    int64_t n,
    const TensorOptions& options = TensorOptions().dtype(c10::ScalarType::Long)
);

// ============================================================================
// From Data
// ============================================================================

template<typename T>
Tensor tensor(
    std::initializer_list<T> data,
    const TensorOptions& options = TensorOptions()
) {
    int64_t size = static_cast<int64_t>(data.size());
    Tensor result = empty({size}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "tensor", [&] {
        scalar_t* ptr = result.mutable_data_ptr<scalar_t>();
        int64_t i = 0;
        for (const auto& val : data) {
            ptr[i++] = static_cast<scalar_t>(val);
        }
    });

    return result;
}

template<typename T>
Tensor tensor(
    const std::vector<T>& data,
    const TensorOptions& options = TensorOptions()
) {
    int64_t size = static_cast<int64_t>(data.size());
    Tensor result = empty({size}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "tensor", [&] {
        scalar_t* ptr = result.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < size; ++i) {
            ptr[i] = static_cast<scalar_t>(data[i]);
        }
    });

    return result;
}

// 2D tensor from nested initializer list
template<typename T>
Tensor tensor(
    std::initializer_list<std::initializer_list<T>> data,
    const TensorOptions& options = TensorOptions()
) {
    int64_t rows = static_cast<int64_t>(data.size());
    int64_t cols = rows > 0 ? static_cast<int64_t>(data.begin()->size()) : 0;

    Tensor result = empty({rows, cols}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "tensor_2d", [&] {
        scalar_t* ptr = result.mutable_data_ptr<scalar_t>();
        int64_t idx = 0;
        for (const auto& row : data) {
            PT_CHECK_MSG(static_cast<int64_t>(row.size()) == cols,
                "All rows must have the same size");
            for (const auto& val : row) {
                ptr[idx++] = static_cast<scalar_t>(val);
            }
        }
    });

    return result;
}
PT_OPS_API Tensor scalar_tensor(
    Scalar value,
    const TensorOptions& options = TensorOptions()
);

// ============================================================================
// Manual Seed
// ============================================================================

inline void manual_seed(uint64_t seed) {
    Generator::getDefault().manual_seed(seed);
}
PT_OPS_API Tensor get_rng_state();
PT_OPS_API void set_rng_state(const Tensor& state);
PT_OPS_API Tensor multinomial(const Tensor& probs, int64_t num_samples, bool replacement = false);

} // namespace at

// ============================================================================
// Torch namespace aliases
// ============================================================================

namespace torch {
    using at::empty;
    using at::empty_like;
    using at::zeros;
    using at::zeros_like;
    using at::ones;
    using at::ones_like;
    using at::full;
    using at::full_like;
    using at::arange;
    using at::linspace;
    using at::logspace;
    using at::eye;
    using at::rand;
    using at::rand_like;
    using at::randn;
    using at::randn_like;
    using at::randint;
    using at::randperm;
    using at::tensor;
    using at::scalar_tensor;
    using at::manual_seed;
    using at::get_rng_state;
    using at::set_rng_state;
    using at::multinomial;
    using at::Generator;
    using at::GeneratorGuard;
}

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/core/TensorFactory-inl.h"
#endif
