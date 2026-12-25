#pragma once

#include "aten/src/ATen/core/Tensor.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/ScalarType.h"
#include "c10/core/Device.h"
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
inline Tensor empty_cuda(c10::IntArrayRef sizes, c10::ScalarType dtype, int device);
inline Tensor to_cuda(const Tensor& src, int device);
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

// Helper to create a tensor with given shape and options
inline Tensor make_tensor(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
) {
    // A02/R14: checked numel/byte-size (negative dims, int64 and size_t overflow) before
    // allocating — see c10::checked_storage_nbytes.
    size_t nbytes = c10::checked_storage_nbytes(sizes, options.dtype());
    c10::Storage storage = c10::Storage::create(nbytes, options.device());

    auto impl = std::make_shared<c10::TensorImpl>(
        std::move(storage),
        options.dtype(),
        sizes
    );

    if (options.requires_grad()) {
        impl->set_requires_grad(true);
    }

    return Tensor(std::move(impl));
}

// Fill tensor with value
template<typename T>
void fill_tensor(Tensor& tensor, T value) {
    T* data = tensor.mutable_data_ptr<T>();
    int64_t n = tensor.numel();

    #pragma omp parallel for if(n > 10000)
    for (int64_t i = 0; i < n; ++i) {
        data[i] = value;
    }
}

// Fill tensor with uniform random values
template<typename T>
void fill_uniform(Tensor& tensor, T low, T high, Generator& gen) {
    T* data = tensor.mutable_data_ptr<T>();
    int64_t n = tensor.numel();
    std::lock_guard<std::mutex> lock(gen.mutex());

    if constexpr (std::is_floating_point_v<T>) {
        std::uniform_real_distribution<T> dist(low, high);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = dist(gen.engine());
        }
    } else {
        std::uniform_int_distribution<T> dist(low, high);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = dist(gen.engine());
        }
    }
}

// Fill tensor with normal random values
template<typename T>
void fill_normal(Tensor& tensor, T mean, T std, Generator& gen) {
    T* data = tensor.mutable_data_ptr<T>();
    int64_t n = tensor.numel();

    std::normal_distribution<double> dist(
        static_cast<double>(mean),
        static_cast<double>(std)
    );

    std::lock_guard<std::mutex> lock(gen.mutex());
    for (int64_t i = 0; i < n; ++i) {
        data[i] = static_cast<T>(dist(gen.engine()));
    }
}

} // namespace detail

// ============================================================================
// Empty Tensor
// ============================================================================

inline Tensor empty(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
) {
#ifdef PT_USE_CUDA
    if (options.device().is_cuda()) {   // the registry-based path always allocates on device 0
        Tensor t = at::empty_cuda(sizes, options.dtype(), std::max<int>(options.device().index(), 0));
        if (options.requires_grad()) t.set_requires_grad(true);
        return t;
    }
#endif
    Tensor result = detail::make_tensor(sizes, options);
    // Float32 CPU tensors from empty() are always contiguous — mark trusted
    if (options.dtype() == c10::ScalarType::Float && options.device().is_cpu()) {
        result.set_trusted(true);
    }
    return result;
}

inline Tensor empty(
    c10::IntArrayRef sizes,
    c10::ScalarType dtype,
    c10::Device device = c10::kCPU
) {
    return empty(sizes, TensorOptions().dtype(dtype).device(device));
}

inline Tensor empty_like(const Tensor& other) {
    return empty(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Zeros
// ============================================================================

inline Tensor zeros(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(zeros(sizes, host_options))
    Tensor result = empty(sizes, options);

    // Zero out memory (A02: an empty tensor has a null data pointer; memset(nullptr, 0, 0) is UB)
    if (result.nbytes() > 0) std::memset(result.data_ptr(), 0, result.nbytes());

    // Trust propagated from empty() — still float32 contiguous CPU
    return result;
}

inline Tensor zeros(
    c10::IntArrayRef sizes,
    c10::ScalarType dtype,
    c10::Device device = c10::kCPU
) {
    return zeros(sizes, TensorOptions().dtype(dtype).device(device));
}

inline Tensor zeros_like(const Tensor& other) {
    return zeros(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Ones
// ============================================================================

inline Tensor ones(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(ones(sizes, host_options))
    Tensor result = empty(sizes, options);

    if (options.dtype() == c10::ScalarType::ComplexFloat) {
        detail::fill_tensor<c10::complex<float>>(result, c10::complex<float>(1.0f, 0.0f));
        return result;
    }
    if (options.dtype() == c10::ScalarType::ComplexDouble) {
        detail::fill_tensor<c10::complex<double>>(result, c10::complex<double>(1.0, 0.0));
        return result;
    }

    PT_DISPATCH_ALL_TYPES(options.dtype(), "ones", [&] {
        detail::fill_tensor<scalar_t>(result, static_cast<scalar_t>(1));
    });

    return result;
}

inline Tensor ones(
    c10::IntArrayRef sizes,
    c10::ScalarType dtype,
    c10::Device device = c10::kCPU
) {
    return ones(sizes, TensorOptions().dtype(dtype).device(device));
}

inline Tensor ones_like(const Tensor& other) {
    return ones(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Full (filled with specific value)
// ============================================================================

inline Tensor full(
    c10::IntArrayRef sizes,
    Scalar fill_value,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(full(sizes, fill_value, host_options))
    Tensor result = empty(sizes, options);

    PT_DISPATCH_ALL_TYPES_AND_BOOL(options.dtype(), "full", [&] {
        detail::fill_tensor<scalar_t>(result, fill_value.to<scalar_t>());
    });

    return result;
}

inline Tensor full_like(const Tensor& other, Scalar fill_value) {
    return full(other.sizes(), fill_value,
                TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Arange
// ============================================================================

inline Tensor arange(
    Scalar start,
    Scalar end,
    Scalar step = 1,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(arange(start, end, step, host_options))
    double start_d = start.toDouble();
    double end_d = end.toDouble();
    double step_d = step.toDouble();

    PT_CHECK_MSG(step_d != 0, "step cannot be zero");
    PT_CHECK_MSG(step_d > 0 ? start_d <= end_d : start_d >= end_d,
        "arange: end is on the wrong side of start for the sign of step");

    int64_t size = static_cast<int64_t>(std::ceil((end_d - start_d) / step_d));
    Tensor result = empty({size}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "arange", [&] {
        scalar_t* data = result.mutable_data_ptr<scalar_t>();
        if constexpr (std::is_floating_point<scalar_t>::value) {
            // start + i * step: a running sum accumulates one rounding error per element
            for (int64_t i = 0; i < size; ++i) data[i] = static_cast<scalar_t>(start_d + static_cast<double>(i) * step_d);
        } else {
            const scalar_t first = start.to<scalar_t>(), delta = step.to<scalar_t>();
            for (int64_t i = 0; i < size; ++i) data[i] = static_cast<scalar_t>(first + static_cast<scalar_t>(i) * delta);
        }
    });

    return result;
}

inline Tensor arange(
    Scalar end,
    const TensorOptions& options = TensorOptions()
) {
    return arange(0, end, 1, options);
}

// ============================================================================
// Linspace
// ============================================================================

inline Tensor linspace(
    Scalar start,
    Scalar end,
    int64_t steps,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(linspace(start, end, steps, host_options))
    PT_CHECK_MSG(steps >= 0, "steps must be non-negative");

    Tensor result = empty({steps}, options);

    if (steps == 0) {
        return result;
    }

    if (steps == 1) {
        PT_DISPATCH_FLOATING_TYPES(options.dtype(), "linspace", [&] {
            result.mutable_data_ptr<scalar_t>()[0] = start.to<scalar_t>();
        });
        return result;
    }

    double start_d = start.toDouble();
    double end_d = end.toDouble();
    double step = (end_d - start_d) / (steps - 1);

    PT_DISPATCH_FLOATING_TYPES(options.dtype(), "linspace", [&] {
        scalar_t* data = result.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < steps; ++i) {
            data[i] = static_cast<scalar_t>(start_d + i * step);
        }
        // Ensure exact end value
        data[steps - 1] = static_cast<scalar_t>(end_d);
    });

    return result;
}

// ============================================================================
// Logspace
// ============================================================================

inline Tensor logspace(
    Scalar start,
    Scalar end,
    int64_t steps,
    double base = 10.0,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(logspace(start, end, steps, base, host_options))
    Tensor lin = linspace(start, end, steps, options);

    PT_DISPATCH_FLOATING_TYPES(options.dtype(), "logspace", [&] {
        scalar_t* data = lin.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < steps; ++i) {
            data[i] = static_cast<scalar_t>(std::pow(base, static_cast<double>(data[i])));
        }
    });

    return lin;
}

// ============================================================================
// Eye (Identity matrix)
// ============================================================================

inline Tensor eye(
    int64_t n,
    int64_t m,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(eye(n, m, host_options))
    Tensor result = zeros({n, m}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "eye", [&] {
        scalar_t* data = result.mutable_data_ptr<scalar_t>();
        int64_t min_dim = std::min(n, m);
        for (int64_t i = 0; i < min_dim; ++i) {
            data[i * m + i] = static_cast<scalar_t>(1);
        }
    });

    return result;
}

inline Tensor eye(
    int64_t n,
    const TensorOptions& options = TensorOptions()
) {
    return eye(n, n, options);
}

// ============================================================================
// Random Tensors
// ============================================================================

// Uniform random [0, 1)
inline Tensor rand(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(rand(sizes, host_options))
    Tensor result = empty(sizes, options);

    PT_DISPATCH_FLOATING_TYPES(options.dtype(), "rand", [&] {
        detail::fill_uniform<scalar_t>(
            result,
            static_cast<scalar_t>(0),
            static_cast<scalar_t>(1),
            Generator::getDefault()
        );
    });

    return result;
}

inline Tensor rand_like(const Tensor& other) {
    return rand(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// Standard normal distribution
inline Tensor randn(
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(randn(sizes, host_options))
    Tensor result = empty(sizes, options);

    PT_DISPATCH_FLOATING_TYPES(options.dtype(), "randn", [&] {
        detail::fill_normal<scalar_t>(
            result,
            static_cast<scalar_t>(0),
            static_cast<scalar_t>(1),
            Generator::getDefault()
        );
    });

    return result;
}

inline Tensor randn_like(const Tensor& other) {
    return randn(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// Random integers [low, high)
inline Tensor randint(
    int64_t low,
    int64_t high,
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions().dtype(c10::ScalarType::Long)
) {
    PT_HOST_FACTORY(randint(low, high, sizes, host_options))
    PT_CHECK_MSG(low < high, "low must be less than high");

    Tensor result = empty(sizes, options);

    std::uniform_int_distribution<int64_t> dist(low, high - 1);
    auto& gen = Generator::getDefault();

    // A02: write in the requested dtype. Values were stored through an int64_t* for every
    // dtype, so randint(..., dtype=Float/Int) wrote 8 bytes per 4-byte element — a heap
    // out-of-bounds write of numel*4 bytes — and produced garbage values. The RNG is consumed
    // exactly as before (one draw per element), so Long results are unchanged.
    std::lock_guard<std::mutex> lock(gen.mutex());
    PT_DISPATCH_ALL_TYPES(result.dtype(), "randint", [&] {
        scalar_t* data = result.mutable_data_ptr<scalar_t>();
        int64_t n = result.numel();
        for (int64_t i = 0; i < n; ++i) {
            data[i] = static_cast<scalar_t>(dist(gen.engine()));
        }
    });

    return result;
}

inline Tensor randint(
    int64_t high,
    c10::IntArrayRef sizes,
    const TensorOptions& options = TensorOptions().dtype(c10::ScalarType::Long)
) {
    return randint(0, high, sizes, options);
}

// Random permutation
inline Tensor randperm(
    int64_t n,
    const TensorOptions& options = TensorOptions().dtype(c10::ScalarType::Long)
) {
    PT_HOST_FACTORY(randperm(n, host_options))
    // A02: shuffle in int64 index space and store in the requested dtype. The shuffle used to
    // swap int64 values through the result buffer of ANY dtype (heap out-of-bounds write for
    // Int/Float), and n == 0 raised "invalid range" from arange (PyTorch returns an empty
    // tensor). The RNG draw sequence is unchanged, so Long results are identical.
    PT_CHECK_MSG(n >= 0, "randperm: n must be non-negative, got ", n);
    Tensor result = empty({n}, options);
    std::vector<int64_t> perm(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) perm[static_cast<size_t>(i)] = i;
    auto& gen = Generator::getDefault();
    std::lock_guard<std::mutex> lock(gen.mutex());

    // Fisher-Yates shuffle
    for (int64_t i = n - 1; i > 0; --i) {
        std::uniform_int_distribution<int64_t> dist(0, i);
        int64_t j = dist(gen.engine());
        std::swap(perm[static_cast<size_t>(i)], perm[static_cast<size_t>(j)]);
    }

    PT_DISPATCH_ALL_TYPES(result.dtype(), "randperm", [&] {
        scalar_t* data = result.mutable_data_ptr<scalar_t>();
        for (int64_t i = 0; i < n; ++i) data[i] = static_cast<scalar_t>(perm[static_cast<size_t>(i)]);
    });

    return result;
}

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

// Scalar tensor
inline Tensor scalar_tensor(
    Scalar value,
    const TensorOptions& options = TensorOptions()
) {
    PT_HOST_FACTORY(scalar_tensor(value, host_options))
    Tensor result = empty({}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "scalar_tensor", [&] {
        result.mutable_data_ptr<scalar_t>()[0] = value.to<scalar_t>();
    });

    return result;
}

// ============================================================================
// Manual Seed
// ============================================================================

inline void manual_seed(uint64_t seed) {
    Generator::getDefault().manual_seed(seed);
}

// Complete state of the default generator as a 1-D uint8 (Byte) tensor, like
// torch.get_rng_state(). Save it with the checkpoint; set_rng_state() restores
// it so that a resumed run continues the random stream of the original run.
inline Tensor get_rng_state() {
    const std::string state = Generator::getDefault().get_state();
    Tensor result = empty({static_cast<int64_t>(state.size())},
                          TensorOptions().dtype(c10::ScalarType::Byte));
    std::memcpy(result.mutable_data_ptr<uint8_t>(), state.data(), state.size());
    return result;
}

inline void set_rng_state(const Tensor& state) {
    PT_CHECK_MSG(state.defined() && state.is_cpu() && state.dim() == 1 &&
                 state.dtype() == c10::ScalarType::Byte,
                 "set_rng_state: expected a 1-D uint8 CPU tensor from get_rng_state()");
    Tensor contiguous = state.contiguous();
    const uint8_t* bytes = contiguous.data_ptr<uint8_t>();
    Generator::getDefault().set_state(
        std::string(reinterpret_cast<const char*>(bytes), static_cast<size_t>(contiguous.numel())));
}

// ============================================================================
// Multinomial — sample from probability distribution
// ============================================================================

inline Tensor multinomial(const Tensor& probs, int64_t num_samples, bool replacement = false) {
    PT_CHECK_MSG(probs.dim() == 1 || probs.dim() == 2,
        "multinomial: probs must be 1D or 2D");

    bool is_batched = (probs.dim() == 2);
    int64_t batch = is_batched ? probs.size(0) : 1;
    int64_t n_categories = is_batched ? probs.size(1) : probs.size(0);

    PT_CHECK_MSG(replacement || num_samples <= n_categories,
        "multinomial: cannot sample more than categories without replacement");
    // A02: PyTorch semantics for degenerate inputs. The kernel below reads row[0] / cdf[0] of the
    // distribution unconditionally, so an empty distribution was an out-of-bounds (null) access.
    PT_CHECK_MSG(num_samples > 0, "multinomial: cannot sample n_sample <= 0 samples");
    PT_CHECK_MSG(n_categories > 0, "multinomial: the number of categories must be positive");

    std::vector<int64_t> out_shape;
    if (is_batched) {
        out_shape = {batch, num_samples};
    } else {
        out_shape = {num_samples};
    }

    Tensor result = empty(out_shape, TensorOptions().dtype(c10::ScalarType::Long));
    Tensor p = probs.contiguous();

    PT_DISPATCH_FLOATING_TYPES(probs.dtype(), "multinomial", [&] {
        const scalar_t* p_data = p.data_ptr<scalar_t>();
        int64_t* out_data = result.mutable_data_ptr<int64_t>();
        auto& gen = Generator::getDefault();
        std::lock_guard<std::mutex> rng_lock(gen.mutex());
        std::uniform_real_distribution<double> udist(0.0, 1.0);

        for (int64_t b = 0; b < batch; ++b) {
            const scalar_t* row = p_data + b * n_categories;

            // Build CDF
            std::vector<double> cdf(n_categories);
            cdf[0] = static_cast<double>(row[0]);
            for (int64_t j = 1; j < n_categories; ++j) {
                cdf[j] = cdf[j - 1] + static_cast<double>(row[j]);
            }
            // Normalize
            double total = cdf[n_categories - 1];
            // A02: an all-zero (or non-finite) row used to be sampled silently from an
            // unnormalized all-zero CDF; PyTorch rejects it.
            PT_CHECK_MSG(total > 0 && std::isfinite(total),
                "multinomial: invalid multinomial distribution (sum of probabilities <= 0)");
            for (auto& c : cdf) c /= total;

            std::vector<bool> used(n_categories, false);

            for (int64_t s = 0; s < num_samples; ++s) {
                double u = udist(gen.engine());

                // Binary search in CDF
                int64_t lo = 0, hi = n_categories;
                while (lo < hi) {
                    int64_t mid = lo + (hi - lo) / 2;
                    double cdf_val = cdf[mid];
                    // For no-replacement, skip used entries
                    if (!replacement && used[mid]) {
                        lo = mid + 1;
                        continue;
                    }
                    if (cdf_val < u) lo = mid + 1;
                    else hi = mid;
                }

                if (!replacement) {
                    // Simple approach: sample with replacement then reject
                    int64_t idx = lo < n_categories ? lo : n_categories - 1;
                    while (used[idx] && idx < n_categories - 1) idx++;
                    while (used[idx] && idx > 0) idx--;
                    used[idx] = true;
                    out_data[b * num_samples + s] = idx;
                } else {
                    out_data[b * num_samples + s] = lo < n_categories ? lo : n_categories - 1;
                }
            }
        }
    });

    return result;
}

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
