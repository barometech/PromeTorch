#pragma once

// Function bodies of ReduceOps.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "aten/src/ATen/native/cpu/ReduceOps.h"
#include "aten/src/ATen/native/cpu/MathOps.h"

namespace at {
namespace native {

// Sum all elements
PT_OPS_API Tensor sum(const Tensor& self) {
    PT_HOST_FALLBACK(sum, self);
    if (self.dtype() == c10::ScalarType::Bool) return sum(self.to(c10::ScalarType::Byte));
    Tensor result = zeros({}, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                  .device(self.device()));

    // Fast path for contiguous float — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float && self.is_contiguous()) {
        result.mutable_data_ptr<float>()[0] =
            hot::sum_loop(self.data_ptr<float>(), self.numel());
        return result;
    }

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "sum", [&] {
        using acc_t = detail::acc_type<scalar_t>;
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        result.mutable_data_ptr<acc_t>()[0] = detail::fold_blocks<acc_t>(contiguous_self.numel(), acc_t(0),
            [&](int64_t b, int64_t e) { return detail::fold_run<acc_t>(data + b, e - b, acc_t(0), detail::AddStep()); },
            detail::AddStep());
    });

    return result;
}

// Sum along dimension
PT_OPS_API Tensor sum(const Tensor& self, int64_t dim, bool keepdim) {
    PT_HOST_FALLBACK(sum, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) return sum(self.to(c10::ScalarType::Byte), dim, keepdim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    std::vector<int64_t> result_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) result_shape.push_back(1);
        } else {
            result_shape.push_back(self.size(i));
        }
    }

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor result = zeros(result_shape, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                             .device(self.device()));

    const detail::DimBlock block(input.sizes(), dim);
    if (input.numel() == 0) return result;

    // Fast path for float — delegate to hot_loops.cpp
    if (self.dtype() == c10::ScalarType::Float) {
        hot::sum_dim_loop(input.data_ptr<float>(), result.mutable_data_ptr<float>(),
                          block.outer, block.n, block.inner);
        return result;
    }

    PT_DISPATCH_ALL_TYPES(self.dtype(), "sum_dim", [&] {
        using acc_t = detail::acc_type<scalar_t>;
        detail::fold_dim(input.data_ptr<scalar_t>(), result.mutable_data_ptr<acc_t>(), block, acc_t(0), detail::AddStep());
    });

    return result;
}

// Mean all elements
PT_OPS_API Tensor mean(const Tensor& self) {
    PT_HOST_FALLBACK(mean, self);
    Tensor s = sum(self);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "mean", [&] {
        s.mutable_data_ptr<scalar_t>()[0] /= static_cast<scalar_t>(self.numel());
    });

    return s;
}

// Mean along dimension
PT_OPS_API Tensor mean(const Tensor& self, int64_t dim, bool keepdim) {
    PT_HOST_FALLBACK(mean, self, dim, keepdim);
    Tensor s = sum(self, dim, keepdim);

    int64_t actual_dim = dim < 0 ? dim + self.dim() : dim;
    int64_t reduce_size = self.size(actual_dim);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "mean_dim", [&] {
        scalar_t* data = s.mutable_data_ptr<scalar_t>();
        int64_t n = s.numel();

        for (int64_t i = 0; i < n; ++i) {
            data[i] /= static_cast<scalar_t>(reduce_size);
        }
    });

    return s;
}

// Product all elements
PT_OPS_API Tensor prod(const Tensor& self) {
    PT_HOST_FALLBACK(prod, self);
    if (self.dtype() == c10::ScalarType::Bool) return prod(self.to(c10::ScalarType::Byte));
    Tensor result = ones({}, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                 .device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "prod", [&] {
        // A02: integral product accumulates/returns int64 (5^4 in int8 used to wrap to 113).
        using acc_t = detail::acc_type<scalar_t>;
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        result.mutable_data_ptr<acc_t>()[0] = detail::fold_blocks<acc_t>(contiguous_self.numel(), acc_t(1),
            [&](int64_t b, int64_t e) { return detail::fold_run<acc_t>(data + b, e - b, acc_t(1), detail::MulStep()); },
            detail::MulStep());
    });

    return result;
}

// Max all elements
PT_OPS_API Tensor max(const Tensor& self) {
    PT_HOST_FALLBACK(max, self);
    if (self.dtype() == c10::ScalarType::Bool) return max(self.to(c10::ScalarType::Byte)).to(c10::ScalarType::Bool);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(self.dtype()).device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "max", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        auto better = [](scalar_t a, scalar_t b) { return detail::max_improves(b, a) ? b : a; };
        result.mutable_data_ptr<scalar_t>()[0] = detail::fold_blocks<scalar_t>(contiguous_self.numel(), data[0],
            [&](int64_t b, int64_t e) { return detail::run_max(data + b, e - b); }, better);
    });

    return result;
}

// Max along dimension (returns values and indices)
PT_OPS_API std::tuple<Tensor, Tensor> max(const Tensor& self, int64_t dim, bool keepdim) {
#ifdef PT_CUDA_INDEXING
    if (Tensor v, i; cuda_ops::reduce(at::cuda::ReduceOp::Max, self, &dim, keepdim, &v, &i)) return {v, i};
#endif
    PT_HOST_FALLBACK(max, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) {
        auto [values, indices] = max(self.to(c10::ScalarType::Byte), dim, keepdim);
        return {values.to(c10::ScalarType::Bool), indices};
    }
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    std::vector<int64_t> result_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) result_shape.push_back(1);
        } else {
            result_shape.push_back(self.size(i));
        }
    }

    // A02: PyTorch semantics — an empty reduction dim is an error (the kernel read in[first_idx]
    // from the empty dim: out-of-bounds/null read); an empty *other* dim yields an empty result.
    PT_CHECK_MSG(self.size(dim) > 0,
        "max(): Expected reduction dim ", dim, " to have non-zero size.");
    // A02: the kernel indexes the buffer as a contiguous [outer, reduce, inner] block; a view
    // (transpose/select/expand) was read with the wrong layout — silently wrong values, and
    // reads past the storage for an expanded tensor. Reduce over a contiguous copy.
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    Tensor values = empty(result_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    if (values.numel() == 0) return std::make_tuple(values, indices);
    PT_DISPATCH_ALL_TYPES(self.dtype(), "max_dim", [&] {
        detail::extreme_dim(input.data_ptr<scalar_t>(), values.mutable_data_ptr<scalar_t>(),
                            indices.mutable_data_ptr<int64_t>(), detail::DimBlock(input.sizes(), dim), detail::MaxImproves());
    });

    return std::make_tuple(values, indices);
}

// Min all elements
PT_OPS_API Tensor min(const Tensor& self) {
    PT_HOST_FALLBACK(min, self);
    if (self.dtype() == c10::ScalarType::Bool) return min(self.to(c10::ScalarType::Byte)).to(c10::ScalarType::Bool);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(self.dtype()).device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "min", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        auto better = [](scalar_t a, scalar_t b) { return detail::min_improves(b, a) ? b : a; };
        result.mutable_data_ptr<scalar_t>()[0] = detail::fold_blocks<scalar_t>(contiguous_self.numel(), data[0],
            [&](int64_t b, int64_t e) { return detail::run_min(data + b, e - b); }, better);
    });

    return result;
}

// Min along dimension
PT_OPS_API std::tuple<Tensor, Tensor> min(const Tensor& self, int64_t dim, bool keepdim) {
#ifdef PT_CUDA_INDEXING
    if (Tensor v, i; cuda_ops::reduce(at::cuda::ReduceOp::Min, self, &dim, keepdim, &v, &i)) return {v, i};
#endif
    PT_HOST_FALLBACK(min, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) {
        auto [values, indices] = min(self.to(c10::ScalarType::Byte), dim, keepdim);
        return {values.to(c10::ScalarType::Bool), indices};
    }
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    std::vector<int64_t> result_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) result_shape.push_back(1);
        } else {
            result_shape.push_back(self.size(i));
        }
    }

    // A02: see max(dim) — empty reduction dim is an error; reduce over a contiguous copy.
    PT_CHECK_MSG(self.size(dim) > 0,
        "min(): Expected reduction dim ", dim, " to have non-zero size.");
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    Tensor values = empty(result_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    if (values.numel() == 0) return std::make_tuple(values, indices);
    PT_DISPATCH_ALL_TYPES(self.dtype(), "min_dim", [&] {
        detail::extreme_dim(input.data_ptr<scalar_t>(), values.mutable_data_ptr<scalar_t>(),
                            indices.mutable_data_ptr<int64_t>(), detail::DimBlock(input.sizes(), dim), detail::MinImproves());
    });

    return std::make_tuple(values, indices);
}

// Argmax all elements
PT_OPS_API Tensor argmax(const Tensor& self) {
    PT_HOST_FALLBACK(argmax, self);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "argmax", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        detail::extreme_dim(data, static_cast<scalar_t*>(nullptr), result.mutable_data_ptr<int64_t>(),
                            detail::DimBlock({contiguous_self.numel()}, 0), detail::MaxImproves());
    });

    return result;
}

// Argmin all elements
PT_OPS_API Tensor argmin(const Tensor& self) {
    PT_HOST_FALLBACK(argmin, self);
    PT_CHECK(self.numel() > 0);

    Tensor result = empty({}, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES(contiguous_self.dtype(), "argmin", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        detail::extreme_dim(data, static_cast<scalar_t*>(nullptr), result.mutable_data_ptr<int64_t>(),
                            detail::DimBlock({contiguous_self.numel()}, 0), detail::MinImproves());
    });

    return result;
}

// Argmax along dimension
PT_OPS_API Tensor argmax(const Tensor& self, int64_t dim, bool keepdim) {
    PT_TRY_CUDA(try_arg, self, dim, keepdim, true);
    PT_HOST_FALLBACK(argmax, self, dim, keepdim);
    int64_t ndim = self.dim();
    PT_CHECK(dim >= -ndim && dim < ndim);
    if (dim < 0) dim += ndim;
    // A02: PyTorch semantics — only an empty *reduction* dim is an error ([0,3].argmax(1) is a
    // valid empty result; numel>0 used to reject it). The kernel below indexes a contiguous
    // [outer, reduce, inner] block, so a view was read with the wrong layout (silently wrong,
    // e.g. logits.select(1,-1).argmax(-1) for batch>1; past the storage for expanded tensors).
    PT_CHECK_MSG(self.size(dim) > 0,
        "argmax(): Expected reduction dim ", dim, " to have non-zero size.");
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    // Get output shape
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(self.size(i));
        }
    }

    Tensor result = empty(out_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));
    if (result.numel() == 0) return result;

    PT_DISPATCH_ALL_TYPES(self.dtype(), "argmax_dim", [&] {
        detail::extreme_dim(input.data_ptr<scalar_t>(), static_cast<scalar_t*>(nullptr),
                            result.mutable_data_ptr<int64_t>(), detail::DimBlock(input.sizes(), dim), detail::MaxImproves());
    });

    return result;
}

// Argmin along dimension
PT_OPS_API Tensor argmin(const Tensor& self, int64_t dim, bool keepdim) {
    PT_TRY_CUDA(try_arg, self, dim, keepdim, false);
    PT_HOST_FALLBACK(argmin, self, dim, keepdim);
    int64_t ndim = self.dim();
    PT_CHECK(dim >= -ndim && dim < ndim);
    if (dim < 0) dim += ndim;
    // A02: see argmax(dim).
    PT_CHECK_MSG(self.size(dim) > 0,
        "argmin(): Expected reduction dim ", dim, " to have non-zero size.");
    const Tensor input = self.is_contiguous() ? self : self.contiguous();

    // Get output shape
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(self.size(i));
        }
    }

    Tensor result = empty(out_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));
    if (result.numel() == 0) return result;

    PT_DISPATCH_ALL_TYPES(self.dtype(), "argmin_dim", [&] {
        detail::extreme_dim(input.data_ptr<scalar_t>(), static_cast<scalar_t*>(nullptr),
                            result.mutable_data_ptr<int64_t>(), detail::DimBlock(input.sizes(), dim), detail::MinImproves());
    });

    return result;
}

namespace detail {
// One short run of the sum of (x - mean)^2.
inline float sum_sq_dev_run(const float* x, float mean, int64_t n) {
#if defined(TUDA_AVX2) || defined(TUDA_NEON)
    constexpr int W = tuda::VecF::width;
    const tuda::VecF vmean = tuda::VecF::broadcast(mean);
    tuda::VecF acc0 = tuda::VecF::zero(), acc1 = tuda::VecF::zero();
    int64_t i = 0;
    for (; i + 2 * W <= n; i += 2 * W) {
        const tuda::VecF d0 = tuda::VecF::load(x + i) - vmean, d1 = tuda::VecF::load(x + i + W) - vmean;
        acc0 = tuda::VecF::fmadd(d0, d0, acc0);
        acc1 = tuda::VecF::fmadd(d1, d1, acc1);
    }
    float total = (acc0 + acc1).hsum();
    for (; i < n; ++i) total += (x[i] - mean) * (x[i] - mean);
    return total;
#else
    return tuda::plain::sum_sq_dev(x, mean, n);
#endif
}

// Sum of (x - mean)^2: runs in single precision, their totals in double.
template <typename T>
double sum_sq_dev(const T* data, T mean, int64_t n) {
    return fold_blocks<double>(n, 0.0, [&](int64_t b, int64_t e) -> double {
        const T* x = data + b;
        const int64_t len = e - b;
        if constexpr (std::is_same<T, float>::value) {
            constexpr int64_t kRun = 512;
            double total = 0.0;
            for (int64_t i = 0; i < len; i += kRun) total += sum_sq_dev_run(x + i, mean, std::min(kRun, len - i));
            return total;
        } else {
            return fold_map<double>(len, 0.0, [&](int64_t i) { const double d = static_cast<double>(x[i] - mean); return d * d; }, AddStep());
        }
    }, AddStep());
}

// The p-norm as map -> fold -> finish; apply(init, map, step, finish) runs it, all in double.
template <typename T, typename F>
void with_norm(double p, F apply) {
    const double inf = std::numeric_limits<double>::infinity();
    auto same = [](double v) { return v; };
    auto abs = [](T v) { return std::abs(static_cast<double>(v)); };
    if (p == 2.0) apply(0.0, [](T v) { return static_cast<double>(v) * static_cast<double>(v); }, AddStep(), [](double v) { return std::sqrt(v); });
    else if (p == 1.0) apply(0.0, abs, AddStep(), same);
    else if (p == 0.0) apply(0.0, [](T v) { return v != T(0) ? 1.0 : 0.0; }, AddStep(), same);   // the number of non-zeros
    else if (p == -inf) apply(inf, abs, [](double a, double b) { return nan_min(a, b); }, same);
    else if (p == inf) apply(0.0, abs, [](double a, double b) { return nan_max(a, b); }, same);
    else apply(0.0, [p, abs](T v) { return std::pow(abs(v), p); }, AddStep(), [p](double v) { return std::pow(v, 1.0 / p); });
}
} // namespace detail

// Variance
PT_OPS_API Tensor var(const Tensor& self_in, bool unbiased) {
    PT_TRY_CUDA(try_var, self_in, nullptr, unbiased, false);
    PT_HOST_FALLBACK(var, self_in, unbiased);
    // A02: the generic path read self linearly (wrong for views, past the storage for
    // expanded tensors); reduce over a contiguous copy.
    const Tensor self = self_in.is_contiguous() ? self_in : self_in.contiguous();
    Tensor m = mean(self);
    // A02: PyTorch returns NaN when the degrees of freedom are <= 0 (empty input, or a single
    // element with unbiased=true); an empty input used to give -0.0.
    const int64_t dof = unbiased ? self.numel() - 1 : self.numel();
    if (dof <= 0) {
        PT_DISPATCH_FLOATING_TYPES(self.dtype(), "var_nan", [&] {
            m.mutable_data_ptr<scalar_t>()[0] = std::numeric_limits<scalar_t>::quiet_NaN();
        });
        return m;
    }

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "var", [&] {
        const double sum_sq = detail::sum_sq_dev(self.data_ptr<scalar_t>(), m.data_ptr<scalar_t>()[0], self.numel());
        m.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(sum_sq / static_cast<double>(dof));
    });
    return m;
}

// Standard deviation
PT_OPS_API Tensor std(const Tensor& self, bool unbiased) {
    PT_HOST_FALLBACK(std, self, unbiased);
    Tensor v = var(self, unbiased);

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "std", [&] {
        v.mutable_data_ptr<scalar_t>()[0] = std::sqrt(v.data_ptr<scalar_t>()[0]);
    });

    return v;
}

// Norm
PT_OPS_API Tensor norm(const Tensor& self_in, Scalar p) {
    PT_HOST_FALLBACK(norm, self_in, p);
    // A02: the generic path read self linearly (wrong for views, past the storage for
    // expanded tensors); reduce over a contiguous copy.
    const Tensor self = self_in.is_contiguous() ? self_in : self_in.contiguous();
    double p_val = p.toDouble();
    Tensor result = zeros({}, TensorOptions().dtype(self.dtype()).device(self.device()));

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "norm", [&] {
        const scalar_t* data = self.data_ptr<scalar_t>();
        const int64_t n = self.numel();
        double value = 0.0;
        if (p_val == 2.0 && std::is_same<scalar_t, float>::value) {
            value = std::sqrt(detail::sum_sq_dev(data, scalar_t(0), n));
        } else {
            detail::with_norm<scalar_t>(p_val, [&](double init, auto map, auto step, auto finish) {
                value = finish(detail::fold_blocks<double>(n, init, [&](int64_t b, int64_t e) {
                    return detail::fold_map<double>(e - b, init, [&](int64_t i) { return map(data[b + i]); }, step);
                }, step));
            });
        }
        result.mutable_data_ptr<scalar_t>()[0] = static_cast<scalar_t>(value);
    });

    return result;
}

// Norm along dimension
PT_OPS_API Tensor norm(const Tensor& self, Scalar p, int64_t dim, bool keepdim) {
    PT_HOST_FALLBACK(norm, self, p, dim, keepdim);
    double p_val = p.toDouble();
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;

    // Compute output shape
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) {
            if (keepdim) out_shape.push_back(1);
        } else {
            out_shape.push_back(self.size(i));
        }
    }

    Tensor cont = self.contiguous();
    Tensor result = zeros(out_shape, TensorOptions().dtype(self.dtype()).device(self.device()));

    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "norm_dim", [&] {
        const detail::DimBlock block(cont.sizes(), dim);
        std::vector<double> acc(static_cast<size_t>(result.numel()));
        scalar_t* out = result.mutable_data_ptr<scalar_t>();
        detail::with_norm<scalar_t>(p_val, [&](double init, auto map, auto step, auto finish) {
            detail::fold_dim_map(cont.data_ptr<scalar_t>(), acc.data(), block, init, map, step);
            for (size_t i = 0; i < acc.size(); ++i) out[i] = static_cast<scalar_t>(finish(acc[i]));
        });
    });

    return result;
}

// Var along dimension
PT_OPS_API Tensor var(const Tensor& self, int64_t dim, bool unbiased, bool keepdim) {
    PT_TRY_CUDA(try_var, self, &dim, unbiased, keepdim);
    PT_HOST_FALLBACK(var, self, dim, unbiased, keepdim);
    // Compute mean along dim, then (x-mean)^2 sum / (N-1 or N)
    Tensor m = mean(self, dim, /*keepdim=*/true);
    // Expand mean to match self shape for broadcasting
    Tensor centered = sub(self, m);  // broadcasting handles it if keepdim=true on mean
    Tensor sq = mul(centered, centered);
    Tensor s = sum(sq, dim, keepdim);
    int64_t actual_dim = dim < 0 ? dim + self.dim() : dim;
    double divisor = unbiased ? (double)(self.size(actual_dim) - 1) : (double)self.size(actual_dim);
    // A02: PyTorch returns NaN when the degrees of freedom are <= 0; the old code clamped the
    // divisor to 1 and returned 0 (e.g. var over a size-1 dim with unbiased=true).
    const bool dof_nonpositive = divisor <= 0;
    // Divide by divisor
    Tensor result = zeros(s.sizes(), TensorOptions().dtype(s.dtype()).device(s.device()));
    PT_DISPATCH_FLOATING_TYPES(s.dtype(), "var_dim_div", [&] {
        const scalar_t* src = s.data_ptr<scalar_t>();
        scalar_t* dst = result.mutable_data_ptr<scalar_t>();
        int64_t nn = s.numel();

        for (int64_t i = 0; i < nn; ++i) {
            dst[i] = dof_nonpositive ? std::numeric_limits<scalar_t>::quiet_NaN()
                                     : src[i] / static_cast<scalar_t>(divisor);
        }
    });
    return result;
}

// Std along dimension
PT_OPS_API Tensor std(const Tensor& self, int64_t dim, bool unbiased, bool keepdim) {
    return sqrt(var(self, dim, unbiased, keepdim));
}

// Product along dimension
PT_OPS_API Tensor prod(const Tensor& self, int64_t dim, bool keepdim) {
    PT_HOST_FALLBACK(prod, self, dim, keepdim);
    if (self.dtype() == c10::ScalarType::Bool) return prod(self.to(c10::ScalarType::Byte), dim, keepdim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    std::vector<int64_t> out_shape;
    for (int64_t i = 0; i < ndim; ++i) {
        if (i == dim) { if (keepdim) out_shape.push_back(1); }
        else out_shape.push_back(self.size(i));
    }
    Tensor cont = self.contiguous();
    // A02: integral inputs are supported and accumulate/return Int64 like PyTorch (previously
    // prod(dim) rejected every integral dtype).
    Tensor result = ones(out_shape, TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                        .device(self.device()));
    PT_DISPATCH_ALL_TYPES(self.dtype(), "prod_dim", [&] {
        using acc_t = detail::acc_type<scalar_t>;
        if (result.numel() == 0 || cont.numel() == 0) return;
        detail::fold_dim(cont.data_ptr<scalar_t>(), result.mutable_data_ptr<acc_t>(),
                         detail::DimBlock(cont.sizes(), dim), acc_t(1), detail::MulStep());
    });
    return result;
}

// All (logical AND)
PT_OPS_API bool all(const Tensor& self) {
    PT_HOST_FALLBACK(all, self);
    bool result = true;

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES_AND_BOOL(contiguous_self.dtype(), "all", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        int64_t n = contiguous_self.numel();

        for (int64_t i = 0; i < n && result; ++i) {
            if (data[i] == static_cast<scalar_t>(0)) {
                result = false;
            }
        }
    });

    return result;
}

// Any (logical OR)
PT_OPS_API bool any(const Tensor& self) {
    PT_HOST_FALLBACK(any, self);
    bool result = false;

    Tensor contiguous_self = self.contiguous();
    PT_DISPATCH_ALL_TYPES_AND_BOOL(contiguous_self.dtype(), "any", [&] {
        const scalar_t* data = contiguous_self.data_ptr<scalar_t>();
        int64_t n = contiguous_self.numel();

        for (int64_t i = 0; i < n && !result; ++i) {
            if (data[i] != static_cast<scalar_t>(0)) {
                result = true;
            }
        }
    });

    return result;
}

// ============================================================================
// Sort, Argsort, Topk, Cumsum, Cumprod
// ============================================================================

// Sort along dimension
PT_OPS_API std::tuple<Tensor, Tensor> sort(const Tensor& self, int64_t dim, bool descending) {
#ifdef PT_CUDA_INDEXING
    if (Tensor v, i; cuda_ops::try_sort(self, dim, descending, v, i)) return std::make_tuple(v, i);
#endif
    PT_HOST_FALLBACK(sort, self, dim, descending);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    Tensor values = empty(self.sizes(), TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(self.sizes(), TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    PT_DISPATCH_ALL_TYPES_AND_BOOL(self.dtype(), "sort", [&] {
        const detail::DimBlock block(input.sizes(), dim);
        detail::sort_dim(input.data_ptr<scalar_t>(), values.mutable_data_ptr<scalar_t>(),
                         indices.mutable_data_ptr<int64_t>(), block, block.n, descending);
    });

    return std::make_tuple(values, indices);
}

// Argsort
PT_OPS_API Tensor argsort(const Tensor& self, int64_t dim, bool descending) {
    auto sort_result_ = sort(self, dim, descending);
    return std::get<1>(sort_result_);
}

// Topk
PT_OPS_API std::tuple<Tensor, Tensor> topk(const Tensor& self, int64_t k, int64_t dim, bool largest, bool sorted) {
#ifdef PT_CUDA_INDEXING
    if (self.is_cuda() && self.dim() > 0) {
        const int64_t along = dim < 0 ? dim + self.dim() : dim;
        if (Tensor v, i; along >= 0 && along < self.dim() && k >= 0 && k <= self.size(along) &&
                         cuda_ops::try_sort(self, along, largest, v, i))
            return std::make_tuple(v.narrow(along, 0, k).contiguous(), i.narrow(along, 0, k).contiguous());
    }
#endif
    PT_HOST_FALLBACK(topk, self, k, dim, largest, sorted);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);
    PT_CHECK(k >= 0 && k <= self.size(dim));

    // Result shape: same as input but dim has size k
    std::vector<int64_t> result_shape(self.sizes().vec());
    result_shape[dim] = k;

    Tensor values = empty(result_shape, TensorOptions().dtype(self.dtype()).device(self.device()));
    Tensor indices = empty(result_shape, TensorOptions().dtype(c10::ScalarType::Long).device(self.device()));

    Tensor input = self.is_contiguous() ? self : self.contiguous();

    PT_DISPATCH_ALL_TYPES(self.dtype(), "topk", [&] {
        detail::sort_dim(input.data_ptr<scalar_t>(), values.mutable_data_ptr<scalar_t>(),
                         indices.mutable_data_ptr<int64_t>(), detail::DimBlock(input.sizes(), dim), k, largest);
    });

    return std::make_tuple(values, indices);
}

// Cumulative sum along dimension
PT_OPS_API Tensor cumsum(const Tensor& self, int64_t dim) {
    PT_TRY_CUDA(try_cumsum, self, dim);
    PT_HOST_FALLBACK(cumsum, self, dim);
    if (self.dtype() == c10::ScalarType::Bool) return cumsum(self.to(c10::ScalarType::Byte), dim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    // A02: integral inputs accumulate/return Int64 (PyTorch); cumsum of uint8 wrapped at 256.
    Tensor result = empty(input.sizes(), TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                             .device(self.device()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "cumsum", [&] {
        using acc_t = detail::acc_type<scalar_t>;
        if (input.numel() == 0) return;
        detail::scan_dim(input.data_ptr<scalar_t>(), result.mutable_data_ptr<acc_t>(),
                         detail::DimBlock(input.sizes(), dim), acc_t(0), detail::AddStep());
    });

    return result;
}

// ============================================================================
// LogSumExp — numerically stable log(sum(exp(x))) along a dim.
// Trick: lse(x) = max(x) + log(sum(exp(x - max(x)))).
// ============================================================================

PT_OPS_API Tensor logsumexp(const Tensor& self, int64_t dim, bool keepdim) {
    PT_HOST_FALLBACK(logsumexp, self, dim, keepdim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    PT_CHECK_MSG(c10::isFloatingType(self.dtype()), "logsumexp: expected a floating-point tensor, got ",
                 c10::toString(self.dtype()));
    if (self.size(dim) == 0) {   // log(0)
        return log(sum(self, dim, keepdim));
    }
    // log(sum(exp(x - m))) + m with m = max(x); an infinite or NaN maximum is not subtracted
    // (inf - inf), exp and log then give the right limit.
    Tensor m = std::get<0>(max(self, dim, /*keepdim=*/true));
    PT_DISPATCH_FLOATING_TYPES(m.dtype(), "logsumexp", [&] {
        detail::map_elements<scalar_t, scalar_t>(m, detail::kCheapGrain,
            [](scalar_t x) { return x - x == scalar_t(0) ? x : scalar_t(0); }, m);
    });
    Tensor shifted = sub(self, m);
    Tensor result = log(sum(exp_(shifted), dim, /*keepdim=*/true));
    add_(result, m);
    return keepdim ? result : result.squeeze(dim);
}

// logsumexp over the entire tensor — convenience wrapper.
PT_OPS_API Tensor logsumexp(const Tensor& self) {
    PT_HOST_FALLBACK(logsumexp, self);
    Tensor flat = self.contiguous();
    // Fold to 1D via direct computation (avoid creating a temp via .view).
    Tensor result = empty({}, TensorOptions().dtype(self.dtype()).device(self.device()));
    PT_DISPATCH_FLOATING_TYPES(self.dtype(), "logsumexp_all", [&] {
        const scalar_t* d = flat.data_ptr<scalar_t>();
        int64_t n = flat.numel();
        // A02: empty input -> -inf (PyTorch); d[0] of an empty tensor was a null read.
        if (n == 0) {
            result.mutable_data_ptr<scalar_t>()[0] = -std::numeric_limits<scalar_t>::infinity();
            return;
        }
        scalar_t max_val = d[0];
        for (int64_t i = 1; i < n; ++i) if (detail::max_improves(d[i], max_val)) max_val = d[i];
        if (!std::isfinite(max_val)) {
            result.mutable_data_ptr<scalar_t>()[0] = max_val;
            return;
        }
        double sum_exp = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            sum_exp += std::exp(static_cast<double>(d[i]) - static_cast<double>(max_val));
        }
        result.mutable_data_ptr<scalar_t>()[0] =
            static_cast<scalar_t>(std::log(sum_exp)) + max_val;
    });
    return result;
}

// Cumulative product along dimension
PT_OPS_API Tensor cumprod(const Tensor& self, int64_t dim) {
    PT_HOST_FALLBACK(cumprod, self, dim);
    if (self.dtype() == c10::ScalarType::Bool) return cumprod(self.to(c10::ScalarType::Byte), dim);
    int64_t ndim = self.dim();
    if (dim < 0) dim += ndim;
    PT_CHECK(dim >= 0 && dim < ndim);

    Tensor input = self.is_contiguous() ? self : self.contiguous();
    // A02: integral inputs accumulate/return Int64 (PyTorch; int32 cumprod overflowed).
    Tensor result = empty(input.sizes(), TensorOptions().dtype(detail::reduction_out_dtype(self.dtype()))
                                             .device(self.device()));

    PT_DISPATCH_ALL_TYPES(self.dtype(), "cumprod", [&] {
        using acc_t = detail::acc_type<scalar_t>;
        if (input.numel() == 0) return;
        detail::scan_dim(input.data_ptr<scalar_t>(), result.mutable_data_ptr<acc_t>(),
                         detail::DimBlock(input.sizes(), dim), acc_t(1), detail::MulStep());
    });

    return result;
}
} // namespace native
} // namespace at
