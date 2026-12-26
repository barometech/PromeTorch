#pragma once

// Function bodies of TensorFactory.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "aten/src/ATen/core/TensorFactory.h"

namespace at {
namespace detail {

// Helper to create a tensor with given shape and options
PT_OPS_API Tensor make_tensor(c10::IntArrayRef sizes, const TensorOptions& options) {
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
} // namespace detail

// ============================================================================
// Empty Tensor
// ============================================================================

PT_OPS_API Tensor empty(c10::IntArrayRef sizes, const TensorOptions& options) {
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

PT_OPS_API Tensor empty(c10::IntArrayRef sizes, c10::ScalarType dtype, c10::Device device) {
    return empty(sizes, TensorOptions().dtype(dtype).device(device));
}

PT_OPS_API Tensor empty_like(const Tensor& other) {
    return empty(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Zeros
// ============================================================================

PT_OPS_API Tensor zeros(c10::IntArrayRef sizes, const TensorOptions& options) {
    PT_HOST_FACTORY(zeros(sizes, host_options))
    Tensor result = empty(sizes, options);

    // Zero out memory (A02: an empty tensor has a null data pointer; memset(nullptr, 0, 0) is UB)
    native::detail::zero_bytes(result.data_ptr(), result.nbytes());

    // Trust propagated from empty() — still float32 contiguous CPU
    return result;
}

PT_OPS_API Tensor zeros(c10::IntArrayRef sizes, c10::ScalarType dtype, c10::Device device) {
    return zeros(sizes, TensorOptions().dtype(dtype).device(device));
}

PT_OPS_API Tensor zeros_like(const Tensor& other) {
    return zeros(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Ones
// ============================================================================

PT_OPS_API Tensor ones(c10::IntArrayRef sizes, const TensorOptions& options) {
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

PT_OPS_API Tensor ones(c10::IntArrayRef sizes, c10::ScalarType dtype, c10::Device device) {
    return ones(sizes, TensorOptions().dtype(dtype).device(device));
}

PT_OPS_API Tensor ones_like(const Tensor& other) {
    return ones(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Full (filled with specific value)
// ============================================================================

PT_OPS_API Tensor full(c10::IntArrayRef sizes, Scalar fill_value, const TensorOptions& options) {
    PT_HOST_FACTORY(full(sizes, fill_value, host_options))
    Tensor result = empty(sizes, options);

    PT_DISPATCH_ALL_TYPES_AND_BOOL(options.dtype(), "full", [&] {
        detail::fill_tensor<scalar_t>(result, fill_value.to<scalar_t>());
    });

    return result;
}

PT_OPS_API Tensor full_like(const Tensor& other, Scalar fill_value) {
    return full(other.sizes(), fill_value,
                TensorOptions().dtype(other.dtype()).device(other.device()));
}

// ============================================================================
// Arange
// ============================================================================

PT_OPS_API Tensor arange(Scalar start, Scalar end, Scalar step, const TensorOptions& options) {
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
        const auto run = [&](int64_t begin, int64_t end) {
            if constexpr (std::is_floating_point<scalar_t>::value) {
                // start + i * step: a running sum accumulates one rounding error per element
                for (int64_t i = begin; i < end; ++i) data[i] = static_cast<scalar_t>(start_d + static_cast<double>(i) * step_d);
            } else {
                const scalar_t first = start.to<scalar_t>(), delta = step.to<scalar_t>();
                for (int64_t i = begin; i < end; ++i) data[i] = static_cast<scalar_t>(first + static_cast<scalar_t>(i) * delta);
            }
        };
        if (size <= 32768) run(0, size);
        else c10::get_thread_pool().parallel_for(0, size, run, /*min_grain=*/1);
    });

    return result;
}

PT_OPS_API Tensor arange(Scalar end, const TensorOptions& options) {
    return arange(0, end, 1, options);
}

// ============================================================================
// Linspace
// ============================================================================

PT_OPS_API Tensor linspace(Scalar start, Scalar end, int64_t steps, const TensorOptions& options) {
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

PT_OPS_API Tensor logspace(Scalar start, Scalar end, int64_t steps, double base, const TensorOptions& options) {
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

PT_OPS_API Tensor eye(int64_t n, int64_t m, const TensorOptions& options) {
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

PT_OPS_API Tensor eye(int64_t n, const TensorOptions& options) {
    return eye(n, n, options);
}

// ============================================================================
// Random Tensors
// ============================================================================

// Uniform random [0, 1)
PT_OPS_API Tensor rand(c10::IntArrayRef sizes, const TensorOptions& options) {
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

PT_OPS_API Tensor rand_like(const Tensor& other) {
    return rand(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// Standard normal distribution
PT_OPS_API Tensor randn(c10::IntArrayRef sizes, const TensorOptions& options) {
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

PT_OPS_API Tensor randn_like(const Tensor& other) {
    return randn(other.sizes(), TensorOptions().dtype(other.dtype()).device(other.device()));
}

// Random integers [low, high)
PT_OPS_API Tensor randint(int64_t low, int64_t high, c10::IntArrayRef sizes, const TensorOptions& options) {
    PT_HOST_FACTORY(randint(low, high, sizes, host_options))
    PT_CHECK_MSG(low < high, "low must be less than high");

    Tensor result = empty(sizes, options);

    auto& gen = Generator::getDefault();
    std::lock_guard<std::mutex> lock(gen.mutex());
    PT_DISPATCH_ALL_TYPES(result.dtype(), "randint", [&] {
        c10::integer_fill(result.mutable_data_ptr<scalar_t>(), result.numel(), low, high, gen.engine()());
    });

    return result;
}

PT_OPS_API Tensor randint(int64_t high, c10::IntArrayRef sizes, const TensorOptions& options) {
    return randint(0, high, sizes, options);
}

// Random permutation
PT_OPS_API Tensor randperm(int64_t n, const TensorOptions& options) {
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

// Scalar tensor
PT_OPS_API Tensor scalar_tensor(Scalar value, const TensorOptions& options) {
    PT_HOST_FACTORY(scalar_tensor(value, host_options))
    Tensor result = empty({}, options);

    PT_DISPATCH_ALL_TYPES(options.dtype(), "scalar_tensor", [&] {
        result.mutable_data_ptr<scalar_t>()[0] = value.to<scalar_t>();
    });

    return result;
}

// Complete state of the default generator as a 1-D uint8 (Byte) tensor, like
// torch.get_rng_state(). Save it with the checkpoint; set_rng_state() restores
// it so that a resumed run continues the random stream of the original run.
PT_OPS_API Tensor get_rng_state() {
    const std::string state = Generator::getDefault().get_state();
    Tensor result = empty({static_cast<int64_t>(state.size())},
                          TensorOptions().dtype(c10::ScalarType::Byte));
    std::memcpy(result.mutable_data_ptr<uint8_t>(), state.data(), state.size());
    return result;
}

PT_OPS_API void set_rng_state(const Tensor& state) {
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

#ifdef PT_USE_CUDA
inline Tensor to_cpu(const Tensor& tensor);
inline Tensor to_cuda_like(const Tensor& tensor, const Tensor& ref);
#endif

PT_OPS_API Tensor multinomial(const Tensor& probs, int64_t num_samples, bool replacement) {
#ifdef PT_USE_CUDA
    if (probs.is_cuda()) return to_cuda_like(multinomial(to_cpu(probs), num_samples, replacement), probs);
#endif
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

            std::vector<double> cdf(n_categories);   // running sum of the weights
            double total = 0.0;
            int64_t possible = 0;
            for (int64_t j = 0; j < n_categories; ++j) {
                const double w = static_cast<double>(row[j]);
                PT_CHECK_MSG(w >= 0 && std::isfinite(w),
                    "multinomial: probability tensor contains either inf, nan or element < 0");
                possible += w > 0;
                cdf[j] = total += w;
            }
            PT_CHECK_MSG(total > 0 && std::isfinite(total),
                "multinomial: invalid multinomial distribution (sum of probabilities <= 0)");
            int64_t* draws = out_data + b * num_samples;

            if (replacement) {
                for (int64_t s = 0; s < num_samples; ++s) {
                    // The first category whose running sum exceeds u: never one of probability 0.
                    const double u = udist(gen.engine()) * total;
                    int64_t k = std::upper_bound(cdf.begin(), cdf.end(), u) - cdf.begin();
                    if (k == n_categories) while (row[--k] == scalar_t(0)) {}   // u rounded up to total
                    draws[s] = k;
                }
                continue;
            }
            PT_CHECK_MSG(possible >= num_samples, "multinomial: cannot draw ", num_samples,
                " samples without replacement from ", possible, " categories with a non-zero probability");
            // Exponential clocks: the categories in the order in which clocks of rate w ring are exactly
            // successive draws without replacement. Skipping the used entries of the running sum, as before,
            // gave their mass to a neighbour.
            std::vector<std::pair<double, int64_t>> clock;
            clock.reserve(static_cast<size_t>(possible));
            for (int64_t j = 0; j < n_categories; ++j) {
                if (row[j] > scalar_t(0)) clock.emplace_back(-std::log1p(-udist(gen.engine())) / static_cast<double>(row[j]), j);
            }
            std::partial_sort(clock.begin(), clock.begin() + num_samples, clock.end());
            for (int64_t s = 0; s < num_samples; ++s) draws[s] = clock[static_cast<size_t>(s)].second;
        }
    });

    return result;
}
} // namespace at
