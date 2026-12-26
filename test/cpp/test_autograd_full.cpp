// ============================================================================
// Comprehensive Gradient Check Tests for PromeTorch Autograd
// ============================================================================
// Tests gradient correctness for ALL differentiable operations using both:
// 1. Analytical gradient verification (known derivatives)
// 2. Numerical gradient verification (finite differences)
//
// Coverage:
//   - Unary math ops (15 tests)
//   - Binary ops (10 tests)
//   - Reduction ops (8 tests)
//   - Linear algebra ops (8 tests)
//   - Shape ops (5 tests)
//   - Composed / chain rule ops (5 tests)
// ============================================================================

#include <gtest/gtest.h>
#include "aten/src/ATen/ATen.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/autograd/function.h"
#include "torch/autograd/forward_ad.h"
#include "torch/autograd/vmap.h"
#include "torch/utils/checkpoint.h"
#include "torch/nn/modules/container.h"
#include "torch/nn/modules/linear.h"
#include <atomic>
#include <cmath>
#include <functional>
#include <future>
#include <numeric>
#include <thread>

using namespace at;
using namespace torch;
using namespace torch::autograd;

// ============================================================================
// Helper: Numerical gradient via central finite differences
// ============================================================================
// For f: R^n -> R (after .sum()), compute df/dx_i numerically.
// We clone x, perturb element i by +/- eps, recompute f, and use
//   (f(x+eps) - f(x-eps)) / (2*eps)
// The function `func` must NOT require grad on its input (we call it
// on plain tensors without autograd wrappers).

static Tensor numerical_gradient(
    std::function<Tensor(const Tensor&)> func,
    const Tensor& input,
    double eps = 1e-3
) {
    Tensor result = zeros(input.sizes());
    float* res_data = result.mutable_data_ptr<float>();
    int64_t n = input.numel();

    for (int64_t i = 0; i < n; ++i) {
        // +eps
        Tensor x_plus = input.clone();
        x_plus.mutable_data_ptr<float>()[i] += static_cast<float>(eps);
        float f_plus = func(x_plus).sum().item<float>();

        // -eps
        Tensor x_minus = input.clone();
        x_minus.mutable_data_ptr<float>()[i] -= static_cast<float>(eps);
        float f_minus = func(x_minus).sum().item<float>();

        res_data[i] = static_cast<float>((f_plus - f_minus) / (2.0 * eps));
    }
    return result;
}

// Two-input numerical gradient (w.r.t. first input)
static Tensor numerical_gradient_2(
    std::function<Tensor(const Tensor&, const Tensor&)> func,
    const Tensor& input1,
    const Tensor& input2,
    double eps = 1e-3
) {
    Tensor result = zeros(input1.sizes());
    float* res_data = result.mutable_data_ptr<float>();
    int64_t n = input1.numel();

    for (int64_t i = 0; i < n; ++i) {
        Tensor x_plus = input1.clone();
        x_plus.mutable_data_ptr<float>()[i] += static_cast<float>(eps);
        float f_plus = func(x_plus, input2).sum().item<float>();

        Tensor x_minus = input1.clone();
        x_minus.mutable_data_ptr<float>()[i] -= static_cast<float>(eps);
        float f_minus = func(x_minus, input2).sum().item<float>();

        res_data[i] = static_cast<float>((f_plus - f_minus) / (2.0 * eps));
    }
    return result;
}

// ============================================================================
// Helper: Compare analytical vs numerical gradients
// ============================================================================
static void check_gradients_close(
    const Tensor& analytical,
    const Tensor& numerical,
    float atol = 1e-3f,
    float rtol = 1e-2f,
    const std::string& op_name = ""
) {
    ASSERT_EQ(analytical.numel(), numerical.numel())
        << "Gradient size mismatch for " << op_name;

    const float* a = analytical.data_ptr<float>();
    const float* n_data = numerical.data_ptr<float>();

    for (int64_t i = 0; i < analytical.numel(); ++i) {
        float diff = std::abs(a[i] - n_data[i]);
        float tol = atol + rtol * std::abs(n_data[i]);
        EXPECT_LE(diff, tol)
            << op_name << " gradient mismatch at element " << i
            << ": analytical=" << a[i] << " numerical=" << n_data[i]
            << " diff=" << diff << " tol=" << tol;
    }
}

// ============================================================================
// Helper: Get gradient from tensor (handles base AutogradMeta)
// ============================================================================
static Tensor get_grad(const Tensor& tensor) {
    auto* raw_meta = tensor.autograd_meta();
    if (raw_meta && raw_meta->grad_) {
        return Tensor(raw_meta->grad_);
    }
    return Tensor();
}

// ============================================================================
//  1. UNARY MATH OPERATIONS (15 tests)
// ============================================================================

TEST(AutogradFullTest, NegGrad) {
    // d/dx[-x] = -1
    Tensor x = at::tensor({1.0f, -2.0f, 3.0f, -0.5f}).set_requires_grad(true);
    Tensor y = neg_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_NEAR(g[i], -1.0f, 1e-5f) << "NegGrad element " << i;
    }
}

TEST(AutogradFullTest, ExpGrad) {
    // d/dx[exp(x)] = exp(x)
    Tensor x = at::tensor({0.0f, 1.0f, -1.0f, 0.5f}).set_requires_grad(true);
    Tensor y = exp_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_NEAR(g[i], std::exp(xd[i]), 1e-5f) << "ExpGrad element " << i;
    }
}

TEST(AutogradFullTest, LogGrad) {
    // d/dx[log(x)] = 1/x  (x > 0)
    Tensor x = at::tensor({1.0f, 2.0f, 0.5f, 3.0f}).set_requires_grad(true);
    Tensor y = log_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_NEAR(g[i], 1.0f / xd[i], 1e-5f) << "LogGrad element " << i;
    }
}

TEST(AutogradFullTest, SqrtGrad) {
    // d/dx[sqrt(x)] = 1 / (2*sqrt(x))  (x > 0)
    Tensor x = at::tensor({1.0f, 4.0f, 0.25f, 9.0f}).set_requires_grad(true);
    Tensor y = sqrt_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float expected = 1.0f / (2.0f * std::sqrt(xd[i]));
        EXPECT_NEAR(g[i], expected, 1e-5f) << "SqrtGrad element " << i;
    }
}

TEST(AutogradFullTest, SinGrad) {
    // d/dx[sin(x)] = cos(x)
    Tensor x = at::tensor({0.0f, 1.0f, -0.5f, 2.0f}).set_requires_grad(true);
    Tensor y = sin_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_NEAR(g[i], std::cos(xd[i]), 1e-5f) << "SinGrad element " << i;
    }
}

TEST(AutogradFullTest, CosGrad) {
    // d/dx[cos(x)] = -sin(x)
    Tensor x = at::tensor({0.0f, 1.0f, -0.5f, 2.0f}).set_requires_grad(true);
    Tensor y = cos_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_NEAR(g[i], -std::sin(xd[i]), 1e-5f) << "CosGrad element " << i;
    }
}

TEST(AutogradFullTest, TanhGrad) {
    // d/dx[tanh(x)] = 1 - tanh(x)^2
    Tensor x = at::tensor({0.0f, 1.0f, -1.0f, 0.5f}).set_requires_grad(true);
    Tensor y = tanh_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float t = std::tanh(xd[i]);
        float expected = 1.0f - t * t;
        EXPECT_NEAR(g[i], expected, 1e-5f) << "TanhGrad element " << i;
    }
}

TEST(AutogradFullTest, SigmoidGrad) {
    // d/dx[sigmoid(x)] = sigmoid(x) * (1 - sigmoid(x))
    Tensor x = at::tensor({0.0f, 1.0f, -1.0f, 2.0f}).set_requires_grad(true);
    Tensor y = sigmoid_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float s = 1.0f / (1.0f + std::exp(-xd[i]));
        float expected = s * (1.0f - s);
        EXPECT_NEAR(g[i], expected, 1e-5f) << "SigmoidGrad element " << i;
    }
}

TEST(AutogradFullTest, ReluGrad) {
    // d/dx[relu(x)] = 1 if x > 0, 0 if x <= 0
    Tensor x = at::tensor({-2.0f, -0.5f, 0.0f, 0.5f, 2.0f}).set_requires_grad(true);
    Tensor y = relu_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float expected = xd[i] > 0.0f ? 1.0f : 0.0f;
        EXPECT_NEAR(g[i], expected, 1e-5f) << "ReluGrad element " << i;
    }
}

TEST(AutogradFullTest, AbsGradNumerical) {
    // d/dx[|x|] = sign(x) -- avoid x=0
    Tensor x_val = at::tensor({1.5f, -2.0f, 0.3f, -0.7f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = abs_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor analytical = get_grad(x);
    ASSERT_TRUE(analytical.defined());

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.abs(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "abs");
}

TEST(AutogradFullTest, PowScalarGrad) {
    // d/dx[x^3] = 3*x^2
    Tensor x = at::tensor({1.0f, 2.0f, -1.0f, 0.5f}).set_requires_grad(true);
    Tensor y = pow_autograd(x, Scalar(3.0));
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float expected = 3.0f * xd[i] * xd[i];
        EXPECT_NEAR(g[i], expected, 1e-4f) << "PowScalarGrad element " << i;
    }
}

TEST(AutogradFullTest, ClampGrad) {
    // d/dx[clamp(x, lo, hi)] = 1 if lo <= x <= hi, 0 otherwise
    // Re-enabled (audit A03): ClampBackward combined Bool masks with mul, which is
    // not dispatched for Bool ("Unsupported dtype: Bool"); masks are now float.
    Tensor x = at::tensor({-2.0f, -0.5f, 0.0f, 0.5f, 2.0f}).set_requires_grad(true);
    Tensor y = clamp_autograd(x, Scalar(-1.0), Scalar(1.0));
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* g = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float expected = (xd[i] >= -1.0f && xd[i] <= 1.0f) ? 1.0f : 0.0f;
        EXPECT_NEAR(g[i], expected, 1e-5f) << "ClampGrad element " << i;
    }
}

TEST(AutogradFullTest, ExpGradNumerical) {
    // Numerical check for exp
    Tensor x_val = at::tensor({0.5f, -0.3f, 1.2f, -1.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = exp_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor analytical = get_grad(x);
    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.exp(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "exp_numerical");
}

TEST(AutogradFullTest, LogGradNumerical) {
    // Numerical check for log
    Tensor x_val = at::tensor({0.5f, 1.0f, 2.0f, 3.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = log_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor analytical = get_grad(x);
    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.log(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "log_numerical");
}

TEST(AutogradFullTest, SqrtGradNumerical) {
    // Numerical check for sqrt
    Tensor x_val = at::tensor({0.5f, 1.0f, 4.0f, 9.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = sqrt_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor analytical = get_grad(x);
    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.sqrt(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "sqrt_numerical");
}

TEST(AutogradFullTest, TanhGradNumerical) {
    // Numerical check for tanh
    Tensor x_val = at::tensor({-1.0f, 0.0f, 0.5f, 1.5f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = tanh_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor analytical = get_grad(x);
    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.tanh(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "tanh_numerical");
}

// ============================================================================
//  2. BINARY OPERATIONS (10 tests)
// ============================================================================

TEST(AutogradFullTest, AddTensorGrad) {
    // d/dx[x + y] = 1, d/dy[x + y] = 1
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor y = at::tensor({4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor z = add_autograd(x, y);
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gx.data_ptr<float>()[i], 1.0f, 1e-5f);
        EXPECT_NEAR(gy.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, SubTensorGrad) {
    // d/dx[x - y] = 1, d/dy[x - y] = -1
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor y = at::tensor({4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor z = sub_autograd(x, y);
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gx.data_ptr<float>()[i], 1.0f, 1e-5f);
        EXPECT_NEAR(gy.data_ptr<float>()[i], -1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, MulTensorGrad) {
    // d/dx[x * y] = y, d/dy[x * y] = x
    Tensor x = at::tensor({2.0f, 3.0f, 4.0f}).set_requires_grad(true);
    Tensor y = at::tensor({5.0f, 6.0f, 7.0f}).set_requires_grad(true);
    Tensor z = mul_autograd(x, y);
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    const float* xd = x.data_ptr<float>();
    const float* yd = y.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gx.data_ptr<float>()[i], yd[i], 1e-5f);
        EXPECT_NEAR(gy.data_ptr<float>()[i], xd[i], 1e-5f);
    }
}

TEST(AutogradFullTest, DivTensorGrad) {
    // d/dx[x / y] = 1/y, d/dy[x / y] = -x/y^2
    Tensor x = at::tensor({2.0f, 6.0f, 12.0f}).set_requires_grad(true);
    Tensor y = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor z = div_autograd(x, y);
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    const float* xd = x.data_ptr<float>();
    const float* yd = y.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gx.data_ptr<float>()[i], 1.0f / yd[i], 1e-4f)
            << "DivGrad dx element " << i;
        EXPECT_NEAR(gy.data_ptr<float>()[i], -xd[i] / (yd[i] * yd[i]), 1e-4f)
            << "DivGrad dy element " << i;
    }
}

TEST(AutogradFullTest, MulTensorGradNumerical) {
    // Numerical gradient check for mul
    Tensor x_val = at::tensor({2.0f, 3.0f, -1.0f});
    Tensor y_val = at::tensor({5.0f, -2.0f, 4.0f});

    // Check grad w.r.t. x
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = y_val.clone().set_requires_grad(true);
    Tensor z = mul_autograd(x, y);
    tensor_backward(sum_autograd(z));
    Tensor analytical_x = get_grad(x);

    Tensor numerical_x = numerical_gradient_2(
        [](const Tensor& a, const Tensor& b) { return a.mul(b); },
        x_val, y_val);

    check_gradients_close(analytical_x, numerical_x, 1e-3f, 1e-2f, "mul_x");
}

TEST(AutogradFullTest, DivTensorGradNumerical) {
    // Numerical gradient check for div
    Tensor x_val = at::tensor({2.0f, 6.0f, 12.0f});
    Tensor y_val = at::tensor({1.0f, 2.0f, 3.0f});

    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = y_val.clone().set_requires_grad(true);
    Tensor z = div_autograd(x, y);
    tensor_backward(sum_autograd(z));
    Tensor analytical_x = get_grad(x);
    Tensor analytical_y = get_grad(y);

    Tensor numerical_x = numerical_gradient_2(
        [](const Tensor& a, const Tensor& b) { return a.div(b); },
        x_val, y_val);

    Tensor numerical_y = numerical_gradient_2(
        [](const Tensor& a, const Tensor& b) { return a.div(b); },
        y_val, x_val);
    // For dy: swap order so we perturb y
    numerical_y = numerical_gradient(
        [&x_val](const Tensor& b) { return x_val.div(b); }, y_val);

    check_gradients_close(analytical_x, numerical_x, 1e-3f, 1e-2f, "div_x");
    check_gradients_close(analytical_y, numerical_y, 1e-3f, 1e-2f, "div_y");
}

TEST(AutogradFullTest, PowTensorGrad) {
    // z = x^y, dz/dx = y * x^(y-1), dz/dy = x^y * log(x)
    Tensor x = at::tensor({2.0f, 3.0f, 4.0f}).set_requires_grad(true);
    Tensor y = at::tensor({3.0f, 2.0f, 0.5f}).set_requires_grad(true);
    Tensor z = pow_autograd(x, y);
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    const float* xd = x.data_ptr<float>();
    const float* yd = y.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i) {
        float expected_gx = yd[i] * std::pow(xd[i], yd[i] - 1.0f);
        float expected_gy = std::pow(xd[i], yd[i]) * std::log(xd[i]);
        EXPECT_NEAR(gx.data_ptr<float>()[i], expected_gx, 1e-3f)
            << "PowTensor dx element " << i;
        EXPECT_NEAR(gy.data_ptr<float>()[i], expected_gy, 1e-3f)
            << "PowTensor dy element " << i;
    }
}

TEST(AutogradFullTest, AddWithAlphaGrad) {
    // z = x + alpha * y, dz/dx = 1, dz/dy = alpha
    float alpha = 2.5f;
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor y = at::tensor({4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor z = add_autograd(x, y, Scalar(alpha));
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gx.data_ptr<float>()[i], 1.0f, 1e-5f);
        EXPECT_NEAR(gy.data_ptr<float>()[i], alpha, 1e-5f);
    }
}

TEST(AutogradFullTest, SubWithAlphaGrad) {
    // z = x - alpha * y, dz/dx = 1, dz/dy = -alpha
    float alpha = 3.0f;
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor y = at::tensor({4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor z = sub_autograd(x, y, Scalar(alpha));
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gx.data_ptr<float>()[i], 1.0f, 1e-5f);
        EXPECT_NEAR(gy.data_ptr<float>()[i], -alpha, 1e-5f);
    }
}

TEST(AutogradFullTest, MulGradMultidim) {
    // Test mul grad with 2D tensors
    Tensor x_val = at::randn({3, 4});
    Tensor y_val = at::randn({3, 4});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = y_val.clone().set_requires_grad(true);
    Tensor z = mul_autograd(x, y);
    tensor_backward(sum_autograd(z));

    Tensor gx = get_grad(x);
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gx.defined() && gy.defined());

    // gx should equal y_val, gy should equal x_val
    const float* gx_d = gx.data_ptr<float>();
    const float* gy_d = gy.data_ptr<float>();
    const float* xd = x_val.data_ptr<float>();
    const float* yd = y_val.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        EXPECT_NEAR(gx_d[i], yd[i], 1e-5f);
        EXPECT_NEAR(gy_d[i], xd[i], 1e-5f);
    }
}

// ============================================================================
//  3. REDUCTION OPERATIONS (8 tests)
// ============================================================================

TEST(AutogradFullTest, SumGrad) {
    // d/dx[sum(x)] = 1 for all elements
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f, 4.0f}).set_requires_grad(true);
    Tensor y = sum_autograd(x);
    tensor_backward(y);

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.numel(), 4);

    for (int64_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, SumDimGrad) {
    // sum along dim=1 of [2, 3] tensor: gradient is ones broadcast back
    Tensor x = at::randn({2, 3}).set_requires_grad(true);
    Tensor y = sum_autograd(x, /*dim=*/1);
    // y has shape [2], need to sum it to get scalar
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.numel(), 6);

    // All gradients should be 1 (sum of outer sum grad = 1 expanded)
    for (int64_t i = 0; i < 6; ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, MeanGrad) {
    // d/dx[mean(x)] = 1/n for all elements
    int64_t n = 6;
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor y = mean_autograd(x);
    tensor_backward(y);

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    float expected = 1.0f / static_cast<float>(n);
    for (int64_t i = 0; i < n; ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], expected, 1e-5f);
    }
}

TEST(AutogradFullTest, MeanDimGrad) {
    // mean along dim=0 of [3, 2] tensor
    Tensor x_val = at::randn({3, 2});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = mean_autograd(x, /*dim=*/0);
    // y has shape [2], sum to scalar
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    // Each element gets gradient = 1/3 (3 elements along dim 0)
    float expected = 1.0f / 3.0f;
    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], expected, 1e-5f)
            << "MeanDimGrad element " << i;
    }
}

TEST(AutogradFullTest, SumGrad2D) {
    // Sum of 2D tensor: all grads should be 1
    Tensor x = at::randn({4, 5}).set_requires_grad(true);
    Tensor y = sum_autograd(x);
    tensor_backward(y);

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, MeanGrad2D) {
    // Mean of 3x4 tensor: all grads should be 1/12
    Tensor x = at::randn({3, 4}).set_requires_grad(true);
    Tensor y = mean_autograd(x);
    tensor_backward(y);

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    float expected = 1.0f / 12.0f;
    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], expected, 1e-5f);
    }
}

TEST(AutogradFullTest, SumDimKeepdimGrad) {
    // sum(x, dim=1, keepdim=true) on [2, 3]: grad shape should be [2, 3]
    Tensor x = at::randn({2, 3}).set_requires_grad(true);
    Tensor y = sum_autograd(x, /*dim=*/1, /*keepdim=*/true);
    // y shape is [2, 1]
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.sizes()[0], 2);
    ASSERT_EQ(grad.sizes()[1], 3);

    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, MeanDimKeepdimGrad) {
    // mean(x, dim=0, keepdim=true) on [4, 3]
    Tensor x = at::randn({4, 3}).set_requires_grad(true);
    Tensor y = mean_autograd(x, /*dim=*/0, /*keepdim=*/true);
    // y shape is [1, 3]
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    float expected = 1.0f / 4.0f;
    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], expected, 1e-5f);
    }
}

// ============================================================================
//  4. LINEAR ALGEBRA OPERATIONS (8 tests)
// ============================================================================

TEST(AutogradFullTest, MmGrad) {
    // C = A @ B, dC/dA = grad @ B^T, dC/dB = A^T @ grad
    Tensor A = at::randn({3, 4}).set_requires_grad(true);
    Tensor B = at::randn({4, 5}).set_requires_grad(true);
    Tensor C = mm_autograd(A, B);
    tensor_backward(sum_autograd(C));

    Tensor gA = get_grad(A);
    Tensor gB = get_grad(B);
    ASSERT_TRUE(gA.defined() && gB.defined());
    ASSERT_EQ(gA.size(0), 3);
    ASSERT_EQ(gA.size(1), 4);
    ASSERT_EQ(gB.size(0), 4);
    ASSERT_EQ(gB.size(1), 5);

    // Numerical check: grad_output is all-ones [3, 5]
    // dC/dA = ones(3,5) @ B^T = sum_cols(B^T) for each row
    // Verify numerically
    Tensor A_val = A.clone().detach();
    Tensor B_val = B.clone().detach();
    Tensor numerical_gA = numerical_gradient_2(
        [](const Tensor& a, const Tensor& b) {
            return at::native::mm(a, b);
        }, A_val, B_val, 1e-3);

    check_gradients_close(gA.contiguous(), numerical_gA, 2e-3f, 2e-2f, "mm_A");
}

TEST(AutogradFullTest, MvGrad) {
    // y = A @ x, dy/dA = outer(grad, x), dy/dx = A^T @ grad
    Tensor A = at::randn({3, 4}).set_requires_grad(true);
    Tensor x = at::randn({4}).set_requires_grad(true);
    Tensor y = mv_autograd(A, x);
    tensor_backward(sum_autograd(y));

    Tensor gA = get_grad(A);
    Tensor gx = get_grad(x);
    ASSERT_TRUE(gA.defined() && gx.defined());
    ASSERT_EQ(gA.size(0), 3);
    ASSERT_EQ(gA.size(1), 4);
    ASSERT_EQ(gx.size(0), 4);

    // Numerical check for dx
    Tensor A_val = A.clone().detach();
    Tensor x_val = x.clone().detach();
    Tensor numerical_gx = numerical_gradient(
        [&A_val](const Tensor& v) {
            return at::native::mv(A_val, v);
        }, x_val, 1e-3);

    check_gradients_close(gx, numerical_gx, 2e-3f, 2e-2f, "mv_x");
}

TEST(AutogradFullTest, DotGrad) {
    // c = a . b, dc/da = b, dc/db = a
    Tensor a = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor b = at::tensor({4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor c = dot_autograd(a, b);
    tensor_backward(c);

    Tensor ga = get_grad(a);
    Tensor gb = get_grad(b);
    ASSERT_TRUE(ga.defined() && gb.defined());

    const float* ad = a.data_ptr<float>();
    const float* bd = b.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(ga.data_ptr<float>()[i], bd[i], 1e-5f);
        EXPECT_NEAR(gb.data_ptr<float>()[i], ad[i], 1e-5f);
    }
}

TEST(AutogradFullTest, MatmulGrad2D) {
    // matmul for 2D is same as mm
    Tensor A = at::randn({3, 4}).set_requires_grad(true);
    Tensor B = at::randn({4, 2}).set_requires_grad(true);
    Tensor C = matmul_autograd(A, B);
    tensor_backward(sum_autograd(C));

    Tensor gA = get_grad(A);
    Tensor gB = get_grad(B);
    ASSERT_TRUE(gA.defined() && gB.defined());

    // Verify shapes
    ASSERT_EQ(gA.size(0), 3);
    ASSERT_EQ(gA.size(1), 4);
    ASSERT_EQ(gB.size(0), 4);
    ASSERT_EQ(gB.size(1), 2);
}

TEST(AutogradFullTest, BmmGrad) {
    // Batched mm: C[b] = A[b] @ B[b]
    Tensor A = at::randn({2, 3, 4}).set_requires_grad(true);
    Tensor B = at::randn({2, 4, 5}).set_requires_grad(true);
    Tensor C = bmm_autograd(A, B);
    tensor_backward(sum_autograd(C));

    Tensor gA = get_grad(A);
    Tensor gB = get_grad(B);
    ASSERT_TRUE(gA.defined() && gB.defined());
    ASSERT_EQ(gA.size(0), 2);
    ASSERT_EQ(gA.size(1), 3);
    ASSERT_EQ(gA.size(2), 4);
    ASSERT_EQ(gB.size(0), 2);
    ASSERT_EQ(gB.size(1), 4);
    ASSERT_EQ(gB.size(2), 5);
}

TEST(AutogradFullTest, MmGradNumerical) {
    // Full numerical gradient check for mm (both inputs)
    Tensor A_val = at::randn({2, 3});
    Tensor B_val = at::randn({3, 2});

    // Analytical: grad w.r.t. A
    Tensor A = A_val.clone().set_requires_grad(true);
    Tensor B = B_val.clone().set_requires_grad(true);
    Tensor C = mm_autograd(A, B);
    tensor_backward(sum_autograd(C));
    Tensor analytical_gA = get_grad(A).contiguous();
    Tensor analytical_gB = get_grad(B).contiguous();

    // Numerical grad w.r.t. A
    Tensor numerical_gA = numerical_gradient_2(
        [](const Tensor& a, const Tensor& b) {
            return at::native::mm(a, b);
        }, A_val, B_val, 1e-3);

    // Numerical grad w.r.t. B
    Tensor numerical_gB = numerical_gradient(
        [&A_val](const Tensor& b) {
            return at::native::mm(A_val, b);
        }, B_val, 1e-3);

    check_gradients_close(analytical_gA, numerical_gA, 2e-3f, 2e-2f, "mm_A_numerical");
    check_gradients_close(analytical_gB, numerical_gB, 2e-3f, 2e-2f, "mm_B_numerical");
}

TEST(AutogradFullTest, TransposeGrad) {
    // t(x) is just a view; d/dx[sum(t(x))] = ones
    Tensor x = at::randn({3, 4}).set_requires_grad(true);
    Tensor y = t_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.size(0), 3);
    ASSERT_EQ(grad.size(1), 4);

    // sum of transposed = sum of original, so grad = ones
    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

TEST(AutogradFullTest, EinsumGrad) {
    // einsum("ij,jk->ik", A, B) = A @ B
    Tensor A = at::randn({2, 3}).set_requires_grad(true);
    Tensor B = at::randn({3, 4}).set_requires_grad(true);
    Tensor C = einsum_autograd("ij,jk->ik", {A, B});
    tensor_backward(sum_autograd(C));

    Tensor gA = get_grad(A);
    Tensor gB = get_grad(B);
    ASSERT_TRUE(gA.defined() && gB.defined());

    // grad_A from einsum should be equivalent to mm_autograd grad
    Tensor A2 = A.clone().detach().set_requires_grad(true);
    Tensor B2 = B.clone().detach().set_requires_grad(true);
    Tensor C2 = mm_autograd(A2, B2);
    tensor_backward(sum_autograd(C2));
    Tensor gA2 = get_grad(A2);
    Tensor gB2 = get_grad(B2);

    // They should be approximately equal
    check_gradients_close(gA.contiguous(), gA2.contiguous(), 1e-4f, 1e-3f, "einsum_A_vs_mm");
    check_gradients_close(gB.contiguous(), gB2.contiguous(), 1e-4f, 1e-3f, "einsum_B_vs_mm");
}

// ============================================================================
//  5. SHAPE OPERATIONS (5 tests)
// ============================================================================

TEST(AutogradFullTest, ViewReshapeGrad) {
    // view/reshape should just reshape the gradient back
    Tensor x = at::randn({2, 3}).set_requires_grad(true);
    Tensor y = view_autograd(x, {6});
    // Apply some operation to y so gradient isn't trivially ones
    Tensor z = mul_autograd(y, y);  // y^2
    tensor_backward(sum_autograd(z));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.size(0), 2);
    ASSERT_EQ(grad.size(1), 3);

    // grad should be 2*x reshaped back to [2, 3]
    const float* gd = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < 6; ++i) {
        EXPECT_NEAR(gd[i], 2.0f * xd[i], 1e-4f)
            << "ViewReshapeGrad element " << i;
    }
}

TEST(AutogradFullTest, TransposeDimGrad) {
    // transpose(x, 0, 1) then sum, grad flows through transpose back
    Tensor x = at::randn({3, 4}).set_requires_grad(true);
    Tensor y = transpose_autograd(x, 0, 1);
    // y is [4, 3]. Multiply element-wise with a constant pattern
    Tensor w = at::ones({4, 3}).mul(Scalar(2.0f));
    Tensor z = mul_autograd(y, w);
    tensor_backward(sum_autograd(z));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.size(0), 3);
    ASSERT_EQ(grad.size(1), 4);

    // Since w = 2*ones, grad(x) should be 2*ones (transposed back)
    for (int64_t i = 0; i < grad.numel(); ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 2.0f, 1e-4f);
    }
}

TEST(AutogradFullTest, SelectGrad) {
    // select(x, dim=0, index=1): picks row 1 from [3, 4]
    // Gradient goes only to row 1
    Tensor x = at::randn({3, 4}).set_requires_grad(true);
    Tensor y = select_autograd(x, 0, 1);
    // y shape: [4]
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.size(0), 3);
    ASSERT_EQ(grad.size(1), 4);

    const float* gd = grad.data_ptr<float>();
    for (int64_t r = 0; r < 3; ++r) {
        for (int64_t c = 0; c < 4; ++c) {
            float expected = (r == 1) ? 1.0f : 0.0f;
            EXPECT_NEAR(gd[r * 4 + c], expected, 1e-5f)
                << "SelectGrad [" << r << "," << c << "]";
        }
    }
}

TEST(AutogradFullTest, NarrowGrad) {
    // narrow(x, dim=1, start=1, length=2) on [2, 4]
    // Gradient goes only to columns 1 and 2
    Tensor x = at::randn({2, 4}).set_requires_grad(true);
    Tensor y = narrow_autograd(x, 1, 1, 2);
    // y shape: [2, 2]
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.size(0), 2);
    ASSERT_EQ(grad.size(1), 4);

    const float* gd = grad.data_ptr<float>();
    for (int64_t r = 0; r < 2; ++r) {
        for (int64_t c = 0; c < 4; ++c) {
            float expected = (c >= 1 && c < 3) ? 1.0f : 0.0f;
            EXPECT_NEAR(gd[r * 4 + c], expected, 1e-5f)
                << "NarrowGrad [" << r << "," << c << "]";
        }
    }
}

TEST(AutogradFullTest, SqueezeUnsqueezeGrad) {
    // unsqueeze(x, 0) on [3] -> [1, 3], then squeeze back -> [3]
    // Gradient should pass through unchanged
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor y = unsqueeze_autograd(x, 0);  // [1, 3]
    ASSERT_EQ(y.size(0), 1);
    ASSERT_EQ(y.size(1), 3);

    Tensor z = squeeze_autograd(y, 0);  // back to [3]
    ASSERT_EQ(z.dim(), 1);
    ASSERT_EQ(z.size(0), 3);

    // Apply a non-trivial operation
    Tensor w = mul_autograd(z, z);  // z^2
    tensor_backward(sum_autograd(w));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.size(0), 3);

    // grad = 2*x
    const float* gd = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gd[i], 2.0f * xd[i], 1e-4f)
            << "SqueezeUnsqueezeGrad element " << i;
    }
}

// ============================================================================
//  6. COMPOSED / CHAIN RULE OPERATIONS (5 tests)
// ============================================================================

TEST(AutogradFullTest, ExpOfSinChainRule) {
    // f(x) = exp(sin(x)), df/dx = exp(sin(x)) * cos(x)
    Tensor x_val = at::tensor({0.5f, 1.0f, -0.3f, 2.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = exp_autograd(sin_autograd(x));
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* gd = grad.data_ptr<float>();
    const float* xd = x_val.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); ++i) {
        float expected = std::exp(std::sin(xd[i])) * std::cos(xd[i]);
        EXPECT_NEAR(gd[i], expected, 1e-4f) << "ExpOfSin element " << i;
    }
}

TEST(AutogradFullTest, SigmoidOfLinear) {
    // f(x) = sigmoid(W @ x + b) summed
    // This tests chain rule through mm + add + sigmoid + sum
    Tensor W = at::randn({3, 4}).set_requires_grad(true);
    Tensor x = at::randn({4, 1}).set_requires_grad(true);
    Tensor b = at::randn({3, 1}).set_requires_grad(true);

    Tensor Wx = mm_autograd(W, x);          // [3, 1]
    Tensor z = add_autograd(Wx, b);          // [3, 1]
    Tensor a = sigmoid_autograd(z);          // [3, 1]
    Tensor loss = sum_autograd(a);           // scalar
    tensor_backward(loss);

    Tensor gW = get_grad(W);
    Tensor gx = get_grad(x);
    Tensor gb = get_grad(b);
    ASSERT_TRUE(gW.defined());
    ASSERT_TRUE(gx.defined());
    ASSERT_TRUE(gb.defined());
    ASSERT_EQ(gW.size(0), 3);
    ASSERT_EQ(gW.size(1), 4);
    ASSERT_EQ(gx.size(0), 4);
    ASSERT_EQ(gx.size(1), 1);

    // Numerical check for x gradient
    Tensor W_val = W.clone().detach();
    Tensor b_val = b.clone().detach();
    Tensor x_val = x.clone().detach();
    Tensor numerical_gx = numerical_gradient(
        [&W_val, &b_val](const Tensor& inp) {
            Tensor Wx = at::native::mm(W_val, inp);
            Tensor z = Wx.add(b_val);
            return z.sigmoid();
        }, x_val, 1e-3);

    check_gradients_close(gx.contiguous(), numerical_gx, 2e-3f, 5e-2f, "sigmoid_linear_x");
}

TEST(AutogradFullTest, ReluOfMmThenSum) {
    // f(W, x) = sum(relu(W @ x))
    // Deterministic inputs (audit A03): unseeded randn could put an entry of
    // W@x within the finite-difference step of the ReLU kink, where the
    // numerical gradient is meaningless and the test failed at random.
    // Here min|W@x| = 0.31 while a 1e-3 step of W moves W@x by <= 1.1e-3;
    // both signs occur, so active and inactive units are checked.
    Tensor W = at::tensor({{0.5f, -1.0f, 0.8f, 0.3f},
                           {-0.7f, 0.2f, 0.4f, -1.1f},
                           {1.2f, 0.6f, -0.5f, 0.9f}}).set_requires_grad(true);
    Tensor x = at::tensor({{1.0f, -0.4f},
                           {0.3f, 0.8f},
                           {-0.2f, 1.1f},
                           {0.9f, -0.7f}}).set_requires_grad(true);

    Tensor Wx = mm_autograd(W, x);
    Tensor r = relu_autograd(Wx);
    Tensor loss = sum_autograd(r);
    tensor_backward(loss);

    Tensor gW = get_grad(W);
    Tensor gx = get_grad(x);
    ASSERT_TRUE(gW.defined() && gx.defined());
    ASSERT_EQ(gW.size(0), 3);
    ASSERT_EQ(gW.size(1), 4);

    // Numerical check for W
    Tensor W_val = W.clone().detach();
    Tensor x_val = x.clone().detach();
    Tensor numerical_gW = numerical_gradient_2(
        [](const Tensor& w, const Tensor& inp) {
            return at::native::mm(w, inp).relu();
        }, W_val, x_val, 1e-3);

    check_gradients_close(gW.contiguous(), numerical_gW, 5e-3f, 5e-2f, "relu_mm_W");
}

TEST(AutogradFullTest, MultiLayerChain) {
    // Two-layer: y = tanh(W2 @ relu(W1 @ x))
    // Deterministic inputs away from the ReLU kink (same flakiness as
    // ReluOfMmThenSum): min|W1@x| = 0.55, a 1e-3 step of x moves it by <= 9e-4.
    Tensor W1 = at::tensor({{0.6f, -0.4f, 0.9f},
                            {-0.8f, 0.5f, 0.3f},
                            {0.7f, 0.9f, -0.6f},
                            {-0.3f, -0.9f, 0.4f}}).set_requires_grad(true);
    Tensor W2 = at::tensor({{0.5f, -0.3f, 0.8f, 0.2f},
                            {-0.6f, 0.9f, 0.1f, -0.4f}}).set_requires_grad(true);
    Tensor x = at::tensor({{0.8f}, {-0.5f}, {1.1f}}).set_requires_grad(true);

    Tensor h = relu_autograd(mm_autograd(W1, x));   // [4, 1]
    Tensor y = tanh_autograd(mm_autograd(W2, h));    // [2, 1]
    Tensor loss = sum_autograd(y);
    tensor_backward(loss);

    Tensor gW1 = get_grad(W1);
    Tensor gW2 = get_grad(W2);
    Tensor gx = get_grad(x);
    ASSERT_TRUE(gW1.defined());
    ASSERT_TRUE(gW2.defined());
    ASSERT_TRUE(gx.defined());

    // Check shapes
    ASSERT_EQ(gW1.size(0), 4);
    ASSERT_EQ(gW1.size(1), 3);
    ASSERT_EQ(gW2.size(0), 2);
    ASSERT_EQ(gW2.size(1), 4);

    // Numerical gradient check for x
    Tensor W1_val = W1.clone().detach();
    Tensor W2_val = W2.clone().detach();
    Tensor x_val = x.clone().detach();
    Tensor numerical_gx = numerical_gradient(
        [&W1_val, &W2_val](const Tensor& inp) {
            Tensor h = at::native::mm(W1_val, inp).relu();
            return at::native::mm(W2_val, h).tanh();
        }, x_val, 1e-3);

    check_gradients_close(gx.contiguous(), numerical_gx, 5e-3f, 5e-2f, "multilayer_x");
}

TEST(AutogradFullTest, LogSumExpPattern) {
    // f(x) = log(sum(exp(x))) -- logsumexp
    // df/dx_i = exp(x_i) / sum(exp(x))  = softmax(x)_i
    Tensor x_val = at::tensor({1.0f, 2.0f, 3.0f, 0.5f});
    Tensor x = x_val.clone().set_requires_grad(true);

    Tensor e = exp_autograd(x);
    Tensor s = sum_autograd(e);
    Tensor y = log_autograd(s);
    tensor_backward(y);

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    // Expected: softmax
    const float* xd = x_val.data_ptr<float>();
    float sum_exp = 0.0f;
    for (int64_t i = 0; i < 4; ++i) {
        sum_exp += std::exp(xd[i]);
    }

    const float* gd = grad.data_ptr<float>();
    for (int64_t i = 0; i < 4; ++i) {
        float expected = std::exp(xd[i]) / sum_exp;
        EXPECT_NEAR(gd[i], expected, 1e-4f) << "LogSumExp element " << i;
    }
}

// ============================================================================
//  ADDITIONAL TESTS: Gradient existence and shape correctness
// ============================================================================

TEST(AutogradFullTest, SigmoidGradNumerical) {
    Tensor x_val = at::tensor({-2.0f, -0.5f, 0.0f, 1.0f, 2.5f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = sigmoid_autograd(x);
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.sigmoid(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "sigmoid_numerical");
}

TEST(AutogradFullTest, ReluGradNumerical) {
    // Avoid testing exactly at 0 for numerical stability
    Tensor x_val = at::tensor({-2.0f, -0.5f, 0.1f, 1.0f, 3.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = relu_autograd(x);
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.relu(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "relu_numerical");
}

TEST(AutogradFullTest, SinGradNumerical) {
    Tensor x_val = at::tensor({0.0f, 0.7f, -1.0f, 2.5f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = sin_autograd(x);
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return at::native::sin(t); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "sin_numerical");
}

TEST(AutogradFullTest, CosGradNumerical) {
    Tensor x_val = at::tensor({0.0f, 0.7f, -1.0f, 2.5f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = cos_autograd(x);
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return at::native::cos(t); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "cos_numerical");
}

TEST(AutogradFullTest, ClampGradNumerical) {
    Tensor x_val = at::tensor({-2.0f, -0.5f, 0.0f, 0.5f, 2.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = clamp_autograd(x, Scalar(-1.0), Scalar(1.0));
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.clamp(Scalar(-1.0), Scalar(1.0)); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "clamp_numerical");
}

TEST(AutogradFullTest, PowScalarGradNumerical) {
    Tensor x_val = at::tensor({0.5f, 1.0f, 2.0f, 3.0f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = pow_autograd(x, Scalar(2.5));
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.pow(Scalar(2.5)); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "pow_scalar_numerical");
}

TEST(AutogradFullTest, NegGradNumerical) {
    Tensor x_val = at::tensor({-1.0f, 0.0f, 2.0f, -3.5f});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = neg_autograd(x);
    tensor_backward(sum_autograd(y));
    Tensor analytical = get_grad(x);

    Tensor numerical = numerical_gradient(
        [](const Tensor& t) { return t.neg(); }, x_val);

    check_gradients_close(analytical, numerical, 1e-3f, 1e-2f, "neg_numerical");
}

// ============================================================================
//  Test: Gradient accumulation (multiple paths to same input)
// ============================================================================

TEST(AutogradFullTest, GradientAccumulation) {
    // z = x + x = 2*x, dz/dx = 2
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor z = add_autograd(x, x);
    tensor_backward(sum_autograd(z));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 2.0f, 1e-5f)
            << "GradAccumulation element " << i;
    }
}

TEST(AutogradFullTest, GradientAccumulationMul) {
    // z = x * x = x^2, dz/dx = 2*x
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f}).set_requires_grad(true);
    Tensor z = mul_autograd(x, x);
    tensor_backward(sum_autograd(z));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());

    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(grad.data_ptr<float>()[i], 2.0f * xd[i], 1e-5f)
            << "GradAccumMul element " << i;
    }
}

// ============================================================================
//  Test: Operations on higher-dimensional tensors
// ============================================================================

TEST(AutogradFullTest, ExpGrad3D) {
    Tensor x_val = at::randn({2, 3, 4});
    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = exp_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.numel(), 24);

    // grad = exp(x)
    const float* gd = grad.data_ptr<float>();
    const float* xd = x_val.data_ptr<float>();
    for (int64_t i = 0; i < 24; ++i) {
        EXPECT_NEAR(gd[i], std::exp(xd[i]), 1e-4f)
            << "ExpGrad3D element " << i;
    }
}

TEST(AutogradFullTest, MulThenSigmoid) {
    // f(x, y) = sigmoid(x * y), test chain rule through mul then sigmoid
    Tensor x_val = at::tensor({0.5f, 1.0f, -0.5f});
    Tensor y_val = at::tensor({2.0f, -1.0f, 3.0f});

    Tensor x = x_val.clone().set_requires_grad(true);
    Tensor y = y_val.clone().set_requires_grad(true);
    Tensor prod = mul_autograd(x, y);
    Tensor out = sigmoid_autograd(prod);
    tensor_backward(sum_autograd(out));

    Tensor gx = get_grad(x);
    ASSERT_TRUE(gx.defined());

    // Numerical gradient check
    Tensor numerical_gx = numerical_gradient_2(
        [](const Tensor& a, const Tensor& b) {
            return a.mul(b).sigmoid();
        }, x_val, y_val, 1e-3);

    check_gradients_close(gx, numerical_gx, 2e-3f, 5e-2f, "mul_sigmoid_x");
}

// ============================================================================
//  Test: Gradient does NOT flow through detach / no-grad tensors
// ============================================================================

TEST(AutogradFullTest, NoGradTensorHasNoGrad) {
    Tensor x = at::tensor({1.0f, 2.0f, 3.0f});
    // x does NOT require grad
    Tensor y = at::tensor({4.0f, 5.0f, 6.0f}).set_requires_grad(true);
    Tensor z = add_autograd(x, y);
    tensor_backward(sum_autograd(z));

    // x should have no gradient
    Tensor gx = get_grad(x);
    EXPECT_FALSE(gx.defined());

    // y should have gradient = 1
    Tensor gy = get_grad(y);
    ASSERT_TRUE(gy.defined());
    for (int64_t i = 0; i < 3; ++i) {
        EXPECT_NEAR(gy.data_ptr<float>()[i], 1.0f, 1e-5f);
    }
}

// ============================================================================
//  Test: Large tensor gradient (stress test)
// ============================================================================

TEST(AutogradFullTest, LargeTensorGrad) {
    // 1000-element tensor with exp autograd
    Tensor x = at::randn({100, 10}).set_requires_grad(true);
    Tensor y = exp_autograd(x);
    tensor_backward(sum_autograd(y));

    Tensor grad = get_grad(x);
    ASSERT_TRUE(grad.defined());
    ASSERT_EQ(grad.numel(), 1000);

    // Spot check a few elements
    const float* gd = grad.data_ptr<float>();
    const float* xd = x.data_ptr<float>();
    for (int64_t i = 0; i < 10; ++i) {
        EXPECT_NEAR(gd[i], std::exp(xd[i]), 1e-4f)
            << "LargeTensorGrad element " << i;
    }
}

// ============================================================================
//  A03 audit regression tests (baseline 1fe1c4a fails every test below).
//  Reference values are analytic; torch 2.6.0 torch.autograd gives the same
//  numbers (audit/1fe1c4a/repro/A03/ref_*.py).
// ============================================================================

namespace a03_regression {

static Tensor leaf(std::initializer_list<float> v) {
    return at::tensor(std::vector<float>(v)).set_requires_grad(true);
}

static void expect_values(const Tensor& t, const std::vector<float>& ref,
                          float tol, const char* what) {
    ASSERT_TRUE(t.defined()) << what << ": undefined tensor";
    Tensor c = t.contiguous();
    ASSERT_EQ(c.numel(), static_cast<int64_t>(ref.size())) << what;
    const float* p = c.data_ptr<float>();
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(p[i])) << what << " non-finite at " << i;
        EXPECT_NEAR(p[i], ref[i], tol) << what << " element " << i;
    }
}

} // namespace a03_regression

using a03_regression::leaf;
using a03_regression::expect_values;

// ---- R03 / E05: grad() -----------------------------------------------------

TEST(AutogradGradApi, LeafInputValueAndNoGradSideEffect) {
    Tensor x = leaf({1, 2, 3});
    Tensor f = sum_autograd(mul_autograd(x, x));
    auto g = grad({f}, {x});
    ASSERT_EQ(g.size(), 1u);
    expect_values(g[0], {2, 4, 6}, 1e-6f, "df/dx");
    EXPECT_FALSE(get_grad(x).defined()) << "grad() must not accumulate into x.grad";
}

TEST(AutogradGradApi, NonLeafInput) {
    Tensor x = leaf({1, 2, 3});
    Tensor y = mul_autograd(x, x);
    Tensor f = sum_autograd(mul_autograd(y, y));
    auto g = grad({f}, {y});
    expect_values(g[0], {2, 8, 18}, 1e-6f, "df/dy");
    EXPECT_FALSE(get_grad(x).defined());
}

TEST(AutogradGradApi, UnusedInputHonoursAllowUnused) {
    Tensor x = leaf({1, 2, 3});
    Tensor z = leaf({5, 6, 7});
    Tensor f = sum_autograd(mul_autograd(x, x));
    EXPECT_THROW(grad({f}, {x, z}, {}, false, false, /*allow_unused=*/false), std::runtime_error);
    Tensor f2 = sum_autograd(mul_autograd(x, x));
    auto g = grad({f2}, {x, z}, {}, false, false, /*allow_unused=*/true);
    expect_values(g[0], {2, 4, 6}, 1e-6f, "df/dx");
    EXPECT_FALSE(g[1].defined());
}

TEST(AutogradGradApi, InputOrOutputWithoutGradThrows) {
    Tensor x = leaf({1, 2, 3});
    Tensor w = at::tensor(std::vector<float>{1, 1, 1});
    Tensor f = sum_autograd(mul_autograd(x, w));
    EXPECT_THROW(grad({f}, {w}), std::runtime_error);
    Tensor c = sum_autograd(at::tensor(std::vector<float>{1, 2}));
    EXPECT_THROW(grad({c}, {x}, {}, false, false, true), std::runtime_error);
}

TEST(AutogradGradApi, RepeatedRootAccumulatesBothSeeds) {
    Tensor x = leaf({1, 2, 3});
    Tensor f = sum_autograd(mul_autograd(x, x));
    Tensor g1 = at::ones_like(f), g2 = at::full(f.sizes().vec(), Scalar(2.0f));
    auto g = grad({f, f}, {x}, {g1, g2});
    expect_values(g[0], {6, 12, 18}, 1e-5f, "grad({f,f},{1,2})");

    Tensor x2 = leaf({1, 2, 3});
    Tensor f2 = sum_autograd(mul_autograd(x2, x2));
    backward({f2, f2}, {g1, g2});
    expect_values(get_grad(x2), {6, 12, 18}, 1e-5f, "backward({f,f},{1,2})");
}

TEST(AutogradGradApi, RootReachableFromAnotherRoot) {
    Tensor x = leaf({1, 2, 3});
    Tensor y = mul_autograd(x, x);
    Tensor f = sum_autograd(y);
    Tensor v = at::tensor(std::vector<float>{1, 10, 100});
    auto g = grad({f, y}, {x}, {at::ones_like(f), v});
    expect_values(g[0], {4, 44, 606}, 1e-4f, "2x + 2x*v");
}

TEST(AutogradGradApi, SharedSubgraphAndNoSideEffects) {
    Tensor x = leaf({1, 2, 3});
    Tensor w = leaf({4, 5, 6});
    Tensor y = mul_autograd(x, w);
    Tensor f = add_autograd(sum_autograd(mul_scalar_autograd(y, 2.0)),
                            sum_autograd(mul_scalar_autograd(y, 3.0)));
    auto g = grad({f}, {x, y});
    expect_values(g[0], {20, 25, 30}, 1e-5f, "df/dx = 5w");
    expect_values(g[1], {5, 5, 5}, 1e-5f, "df/dy");
    EXPECT_FALSE(get_grad(x).defined());
    EXPECT_FALSE(get_grad(w).defined()) << "grad() must not touch other leaves";
}

TEST(AutogradGradApi, SecondDerivativeThroughGrad) {
    Tensor x = leaf({1, 2, 3});
    Tensor f = sum_autograd(mul_autograd(x, x));
    auto g = grad({f}, {x}, {}, /*retain*/true, /*create*/true);
    ASSERT_TRUE(g[0].requires_grad());
    auto h = grad({sum_autograd(g[0])}, {x});
    expect_values(h[0], {2, 2, 2}, 1e-6f, "d2/dx2 sum(x*x)");
}

TEST(AutogradGradApi, BackwardWithoutGraphThrows) {
    Tensor x = leaf({1, 2, 3});
    Tensor no_graph = at::tensor(std::vector<float>{6.0f});
    EXPECT_THROW(tensor_backward(no_graph), std::runtime_error);
    EXPECT_THROW(backward({no_graph}), std::runtime_error);
    EXPECT_FALSE(get_grad(x).defined());
}

// ---- E07: retain_graph, repeated backward, exceptions ----------------------

TEST(AutogradRetainGraph, SecondBackwardWithRetainAccumulates) {
    Tensor x = leaf({1, 2, 3});
    Tensor w = leaf({4, 5, 6});
    Tensor f = sum_autograd(mul_autograd(x, w));
    tensor_backward(f, Tensor(), true);
    tensor_backward(f, Tensor(), true);
    expect_values(get_grad(x), {8, 10, 12}, 1e-6f, "x.grad = 2w");
    expect_values(get_grad(w), {2, 4, 6}, 1e-6f, "w.grad = 2x");

    Tensor z = leaf({0.0f, 1.0f});
    Tensor fe = sum_autograd(exp_autograd(z));
    tensor_backward(fe, Tensor(), true);
    tensor_backward(fe, Tensor(), true);
    expect_values(get_grad(z), {2.0f, 2.0f * std::exp(1.0f)}, 1e-5f, "z.grad = 2 exp(z)");
}

TEST(AutogradRetainGraph, SecondBackwardThroughFreedGraphThrows) {
    Tensor x = leaf({1, 2, 3});
    Tensor w = leaf({4, 5, 6});
    Tensor f = sum_autograd(mul_autograd(x, w));
    tensor_backward(f);
    EXPECT_THROW(tensor_backward(f), std::runtime_error);
    expect_values(get_grad(x), {4, 5, 6}, 1e-6f, "x.grad unchanged");
}

TEST(AutogradRetainGraph, ExceptionInHookDoesNotPoisonRetry) {
    Tensor x = leaf({1, 2, 3});
    Tensor w = leaf({1, 1, 1});
    bool armed = true;
    auto h = register_hook(w, [&armed](const Tensor& g) -> Tensor {
        if (armed) throw std::runtime_error("injected hook failure");
        return Tensor();
    });
    Tensor y = mul_autograd(x, x);
    Tensor f = add_autograd(sum_autograd(mul_autograd(y, w)), sum_autograd(y));
    EXPECT_THROW(tensor_backward(f, Tensor(), true), std::runtime_error);
    armed = false;
    x.set_grad(Tensor());
    w.set_grad(Tensor());
    tensor_backward(f, Tensor(), true);
    expect_values(get_grad(x), {4, 8, 12}, 1e-6f, "x.grad after retry");
    expect_values(get_grad(w), {1, 4, 9}, 1e-6f, "w.grad after retry");
    remove_hook(h);
}

// ---- E07: gradient buffers must not alias caller tensors -------------------

TEST(AutogradAccumulation, DoesNotMutateUserGradOutput) {
    Tensor x = leaf({1, 2, 3});
    Tensor gout = at::tensor(std::vector<float>{1, 1, 1});
    tensor_backward(add_autograd(x, x), gout);
    expect_values(get_grad(x), {2, 2, 2}, 0, "x.grad");
    expect_values(gout, {1, 1, 1}, 0, "grad_output after 1st backward");
    tensor_backward(sum_autograd(mul_scalar_autograd(x, Scalar(5.0))));
    expect_values(get_grad(x), {7, 7, 7}, 0, "x.grad accumulated");
    expect_values(gout, {1, 1, 1}, 0, "grad_output after 2nd backward");

    Tensor a = leaf({1, 2});
    Tensor g = at::tensor(std::vector<float>{1, 1});
    tensor_backward(add_scalar_autograd(a, Scalar(1.0)), g);
    tensor_backward(sum_autograd(mul_scalar_autograd(a, Scalar(2.0))));
    expect_values(get_grad(a), {3, 3}, 0, "a.grad");
    expect_values(g, {1, 1}, 0, "caller tensor aliased by a.grad");
}

// ---- Hooks / retain_grad on non-leaf tensors --------------------------------

TEST(AutogradHooks, NonLeafHookRunsAndReplacesGradient) {
    Tensor x = leaf({1, 2, 3});
    Tensor y = mul_scalar_autograd(x, Scalar(2.0));
    int calls = 0;
    auto h = register_hook(y, [&calls](const Tensor& g) { calls++; return g.mul(Scalar(10.0)); });
    tensor_backward(sum_autograd(y));
    EXPECT_EQ(calls, 1);
    expect_values(get_grad(x), {20, 20, 20}, 1e-6f, "x.grad");
    remove_hook(h);
}

TEST(AutogradHooks, RetainGradOnNonLeaf) {
    Tensor x = leaf({1, 2, 3});
    Tensor y = mul_scalar_autograd(x, Scalar(2.0));
    retain_grad(y);
    Tensor z = mul_autograd(y, y);
    tensor_backward(z, at::ones({3}));
    expect_values(y.grad(), {4, 8, 12}, 1e-6f, "y.grad = 2y");
    expect_values(get_grad(x), {8, 16, 24}, 1e-6f, "x.grad = 8x");
}

TEST(AutogradHooks, ModuleBackwardHookRemovalCoversSubmodules) {
    // the container hook is installed on every submodule parameter; removing
    // it used to leave the submodule hooks firing
    auto seq = std::make_shared<torch::nn::Sequential>();
    seq->push_back(std::make_shared<torch::nn::Linear>(3, 4));
    seq->push_back(std::make_shared<torch::nn::Linear>(4, 2));
    int calls = 0;
    auto h = seq->register_backward_hook(
        [&calls](torch::nn::Module&, const std::string&, const Tensor&) { calls++; return Tensor(); });
    Tensor x = at::ones({2, 3});
    tensor_backward(sum_autograd(seq->forward(x)));
    EXPECT_EQ(calls, 4);
    seq->remove_backward_hook(h);
    tensor_backward(sum_autograd(seq->forward(x)));
    EXPECT_EQ(calls, 4) << "hook still fired after remove_backward_hook()";
}

TEST(AutogradHooks, ModuleBackwardHookNotCalledAfterModuleDestroyed) {
    // the hook lives on the parameter tensors, which the graph keeps alive; it
    // captured the module by raw pointer and received a dangling Module&
    int calls = 0;
    Tensor y, w_handle;
    {
        auto lin = std::make_shared<torch::nn::Linear>(3, 2);
        lin->register_backward_hook(
            [&calls](torch::nn::Module&, const std::string&, const Tensor&) { calls++; return Tensor(); });
        w_handle = lin->parameters()[0]->data();  // user keeps the weight tensor (tying, logging, ...)
        y = lin->forward(at::ones({1, 3}));
    }
    tensor_backward(sum_autograd(y));
    EXPECT_EQ(calls, 0) << "hook called with a dangling Module& after the module was destroyed";
}

// ---- Custom autograd Function ------------------------------------------------

namespace a03_regression {
struct TwoOutFn : Function<TwoOutFn> {
    static variable_list forward(FunctionCtx&, variable_list&& in) {
        NoGradGuard ng;
        return {in[0].mul(Scalar(2.0)), in[0].mul(Scalar(3.0))};
    }
    static variable_list backward(FunctionCtx&, variable_list&& go) {
        if (go.size() < 2) throw std::runtime_error("expected two grad_outputs");
        Tensor r = go[0].defined() ? go[0].mul(Scalar(2.0)) : at::zeros({2});
        if (go[1].defined()) r = r.add(go[1].mul(Scalar(3.0)));
        return {r};
    }
};
struct SquareFn : Function<SquareFn> {
    static variable_list forward(FunctionCtx& ctx, variable_list&& in) {
        ctx.save_for_backward({in[0]});
        NoGradGuard ng;
        return {in[0].mul(in[0])};
    }
    static variable_list backward(FunctionCtx& ctx, variable_list&& go) {
        const auto& s = ctx.get_saved_tensors();
        if (s.empty()) throw std::runtime_error("saved tensors are gone");
        return {go[0].mul(s[0]).mul(Scalar(2.0))};
    }
};
} // namespace a03_regression

TEST(AutogradCustomFunction, TwoOutputsGetSeparateGradients) {
    Tensor x = leaf({1, 2});
    auto outs = a03_regression::TwoOutFn::apply({x});
    Tensor loss = add_autograd(sum_autograd(outs[0]),
                               mul_scalar_autograd(sum_autograd(outs[1]), Scalar(10.0)));
    tensor_backward(loss);
    expect_values(get_grad(x), {32, 32}, 1e-5f, "2*1 + 3*10");
}

TEST(AutogradCustomFunction, RetainGraphKeepsSavedTensors) {
    Tensor x = leaf({1, 2});
    Tensor l = sum_autograd(a03_regression::SquareFn::apply({x})[0]);
    tensor_backward(l, Tensor(), true);
    tensor_backward(l, Tensor(), true);
    expect_values(get_grad(x), {4, 8}, 1e-6f, "2 * 2x");
}

// ---- E08: gradient checkpointing --------------------------------------------

TEST(AutogradCheckpoint, ParametersTrainWhenInputHasNoGrad) {
    Tensor x = at::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}});
    Tensor W = at::tensor({{1.0f, 0.5f}, {-1.0f, 2.0f}}).set_requires_grad(true);
    auto fn = [&W](const Tensor& in) { return mm_autograd(in, W); };
    Tensor out = torch::utils::checkpoint(std::function<Tensor(const Tensor&)>(fn), x);
    ASSERT_TRUE(out.requires_grad());
    tensor_backward(sum_autograd(out));
    expect_values(get_grad(W), {4, 4, 6, 6}, 1e-5f, "W.grad = x^T 1");
}

TEST(AutogradCheckpoint, RecomputationReplaysDefaultGenerator) {
    std::vector<Tensor> masks;
    auto fn = [&masks](const Tensor& in) {
        Tensor m = at::rand(in.sizes());
        float* p = m.mutable_data_ptr<float>();
        for (int64_t i = 0; i < m.numel(); ++i) p[i] = p[i] > 0.5f ? 2.0f : 0.0f;
        masks.push_back(m.clone());
        return mul_autograd(in, m);
    };
    at::manual_seed(1234);
    Tensor x = at::ones({64}).set_requires_grad(true);
    Tensor out = torch::utils::checkpoint(std::function<Tensor(const Tensor&)>(fn), x);
    tensor_backward(sum_autograd(out));
    Tensor after_backward = at::rand({3});
    ASSERT_EQ(masks.size(), 2u);
    Tensor g = get_grad(x);
    ASSERT_TRUE(g.defined());
    for (int64_t i = 0; i < 64; ++i) {
        EXPECT_EQ(g.data_ptr<float>()[i], masks[0].data_ptr<float>()[i]) << i;
    }
    // The recomputation must not advance the global stream: after backward the
    // stream continues exactly where the original forward left it.
    at::manual_seed(1234);
    (void)at::rand({64});
    Tensor expected_next = at::rand({3});
    expect_values(after_backward, {expected_next.data_ptr<float>()[0],
                                   expected_next.data_ptr<float>()[1],
                                   expected_next.data_ptr<float>()[2]}, 0, "rng stream");
}

TEST(AutogradCheckpoint, RetainGraphTwice) {
    Tensor x = at::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}}).set_requires_grad(true);
    auto fn = [](const Tensor& in) { return mul_autograd(in, in); };
    Tensor l = sum_autograd(torch::utils::checkpoint(std::function<Tensor(const Tensor&)>(fn), x));
    tensor_backward(l, Tensor(), true);
    tensor_backward(l, Tensor(), true);
    expect_values(get_grad(x), {4, 8, 12, 16}, 1e-6f, "2 * 2x");
}

TEST(AutogradCheckpoint, SequentialTrainsEveryParameter) {
    at::manual_seed(7);
    auto seq = std::make_shared<torch::nn::Sequential>();
    seq->push_back(std::make_shared<torch::nn::Linear>(3, 4));
    seq->push_back(std::make_shared<torch::nn::Linear>(4, 2));
    Tensor x = at::rand({5, 3});
    Tensor out = torch::utils::checkpoint_sequential(*seq, x, 2);
    tensor_backward(sum_autograd(out));
    int with_grad = 0, total = 0;
    for (auto* p : seq->parameters()) {
        total++;
        if (p->grad().defined()) with_grad++;
    }
    EXPECT_EQ(with_grad, total);
}

TEST(AutogradCheckpoint, ConcurrentCheckpointsFromThreads) {
    // snapshot (forward) and replay (backward) of the global generator from
    // several threads: values must be right, and under the tsan preset there
    // must be no data race on the generator (checkpoint serializes its accesses)
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 4; ++t) ts.emplace_back([&bad] {
        for (int i = 0; i < 25; ++i) {
            Tensor x = at::tensor(std::vector<float>{1, 2}).set_requires_grad(true);
            auto fn = [](const Tensor& in) { return mul_autograd(in, in); };
            Tensor y = torch::utils::checkpoint(std::function<Tensor(const Tensor&)>(fn), x);
            tensor_backward(sum_autograd(y));
            const float* gp = x.grad().data_ptr<float>();
            if (gp[0] != 2.0f || gp[1] != 4.0f) bad++;
        }
    });
    for (auto& th : ts) th.join();
    EXPECT_EQ(bad.load(), 0);
}

TEST(AutogradCheckpoint, GradApiIsRefusedExplicitly) {
    Tensor x = at::tensor({{1.0f, 2.0f}}).set_requires_grad(true);
    auto fn = [](const Tensor& in) { return mul_autograd(in, in); };
    Tensor l = sum_autograd(torch::utils::checkpoint(std::function<Tensor(const Tensor&)>(fn), x));
    EXPECT_THROW(grad({l}, {x}), std::runtime_error);
}

// ---- E06: create_graph accumulation -----------------------------------------

TEST(AutogradDoubleBackward, TwoBranchLeafAccumulationKeepsGraph) {
    Tensor x = leaf({0.5f, -1.0f, 2.0f});
    Tensor f = add_autograd(sum_autograd(mul_autograd(x, x)),
                            sum_autograd(mul_autograd(mul_autograd(x, x), x)));
    auto g = grad({f}, {x}, {}, true, true);
    auto h = grad({sum_autograd(g[0])}, {x});
    expect_values(h[0], {5, -4, 14}, 1e-4f, "H*1 = 2 + 6x");
}

TEST(AutogradDoubleBackward, MultiInputSecondDerivatives) {
    Tensor x = leaf({1, 2, 3});
    Tensor y = leaf({4, 5, 6});
    Tensor f = sum_autograd(mul_autograd(mul_autograd(x, x), y));
    auto g = grad({f}, {x, y}, {}, true, true);
    auto hx = grad({sum_autograd(g[0])}, {x, y}, {}, true, false);
    expect_values(hx[0], {8, 10, 12}, 1e-5f, "d/dx sum(2xy) = 2y");
    expect_values(hx[1], {2, 4, 6}, 1e-5f, "d/dy sum(2xy) = 2x");
    auto hy = grad({sum_autograd(g[1])}, {x, y}, {}, false, false, true);
    expect_values(hy[0], {2, 4, 6}, 1e-5f, "d/dx sum(x^2) = 2x");
    EXPECT_FALSE(hy[1].defined());
}

TEST(AutogradDoubleBackward, BackwardCreateGraphReTraversesForwardGraph) {
    // needs the forward nodes' saved tensors a second time (x*x*x)
    Tensor x = leaf({0.5f, -1.0f, 2.0f});
    tensor_backward(sum_autograd(mul_autograd(mul_autograd(x, x), x)), Tensor(), true, true);
    Tensor g = get_grad(x);
    ASSERT_TRUE(g.requires_grad());
    x.set_grad(Tensor());
    tensor_backward(sum_autograd(g));
    expect_values(get_grad(x), {3, -6, 12}, 1e-4f, "d/dx sum(3x^2) = 6x");
}

// ---- R18: vmap --------------------------------------------------------------

namespace a03_regression {
static Tensor iota(std::vector<int64_t> shape) {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    Tensor t = at::empty(shape);
    for (int64_t i = 0; i < n; ++i) t.mutable_data_ptr<float>()[i] = static_cast<float>(i);
    return t;
}
static std::vector<float> flat(const Tensor& t) {
    Tensor c = t.contiguous();
    return std::vector<float>(c.data_ptr<float>(), c.data_ptr<float>() + c.numel());
}
} // namespace a03_regression

TEST(AutogradVmap, InDimMovesAxisLikeMovedim) {
    using namespace a03_regression;
    Tensor x = iota({2, 3, 4});
    Tensor y = vmap([](Tensor s) { return s.contiguous(); }, x, /*in_dim=*/2, /*out_dim=*/0);
    ASSERT_EQ(y.sizes().vec(), (std::vector<int64_t>{4, 2, 3}));
    std::vector<Tensor> ref;
    for (int64_t i = 0; i < 4; ++i) ref.push_back(at::native::select(x, 2, i).contiguous());
    expect_values(y, flat(at::native::stack(ref, 0)), 0, "slices x[:,:,i]");

    Tensor M = at::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}});
    Tensor x2 = iota({2, 2, 3});
    auto f = [M](Tensor s) { return at::native::mm(s.contiguous(), M); };
    Tensor y2 = vmap(f, x2, 2, 0);
    std::vector<Tensor> ref2;
    for (int64_t i = 0; i < 3; ++i) ref2.push_back(f(at::native::select(x2, 2, i)));
    expect_values(y2, flat(at::native::stack(ref2, 0)), 1e-5f, "non-symmetric f");
}

TEST(AutogradVmap, OutDimMovesAxisLikeMovedim) {
    using namespace a03_regression;
    Tensor x = iota({5, 2, 3});
    Tensor y = vmap([](Tensor s) { return s.contiguous(); }, x, 0, /*out_dim=*/2);
    ASSERT_EQ(y.sizes().vec(), (std::vector<int64_t>{2, 3, 5}));
    std::vector<Tensor> ref;
    for (int64_t i = 0; i < 5; ++i) ref.push_back(at::native::select(x, 0, i).contiguous());
    expect_values(y, flat(at::native::stack(ref, 2)), 0, "out_dim=2");
    Tensor yn = vmap([](Tensor s) { return s.contiguous(); }, x, 0, /*out_dim=*/-1);
    ASSERT_EQ(yn.sizes().vec(), (std::vector<int64_t>{2, 3, 5}));
}

TEST(AutogradVmap, MultiInputDifferentInDims) {
    using namespace a03_regression;
    Tensor a = iota({2, 3, 4});
    Tensor b = iota({4, 2, 3});
    auto f = [](std::vector<Tensor> v) { return at::native::add(v[0].contiguous(), v[1].contiguous(), 1); };
    Tensor y = vmap(f, {a, b}, {2, 0}, 0);
    std::vector<Tensor> ref;
    for (int64_t i = 0; i < 4; ++i)
        ref.push_back(at::native::add(at::native::select(a, 2, i).contiguous(),
                                      at::native::select(b, 0, i).contiguous(), 1));
    expect_values(y, flat(at::native::stack(ref, 0)), 0, "multi-input");
}

TEST(AutogradVmap, SerialOrderAndExceptionPropagation) {
    using namespace a03_regression;
    Tensor x = iota({16, 2});
    std::vector<int64_t> order;
    vmap([&order](Tensor s) {
        order.push_back(static_cast<int64_t>(s.data_ptr<float>()[0]) / 2);
        return s.contiguous();
    }, x, 0, 0);
    ASSERT_EQ(order.size(), 16u);
    for (size_t i = 0; i < order.size(); ++i) EXPECT_EQ(order[i], static_cast<int64_t>(i));
    EXPECT_THROW(vmap([](Tensor s) -> Tensor {
        if (static_cast<int64_t>(s.data_ptr<float>()[0]) == 6) throw std::runtime_error("f failed");
        return s.contiguous();
    }, x, 0, 0), std::runtime_error);
}

TEST(AutogradVmap, GradientFlowsThroughVmap) {
    using namespace a03_regression;
    Tensor x = iota({3, 2}).set_requires_grad(true);
    Tensor y = vmap([](Tensor s) { return mul_autograd(s, s); }, x, 0, 0);
    ASSERT_TRUE(y.requires_grad());
    tensor_backward(sum_autograd(y));
    expect_values(get_grad(x), {0, 2, 4, 6, 8, 10}, 1e-6f, "d/dx sum(x*x)");

    Tensor x3 = iota({2, 3, 4}).set_requires_grad(true);
    Tensor w = iota({4, 2});
    // slice s = x3[:,:,i] (shape [2,3]); f(s) = s * w[i] broadcast over rows
    Tensor y3 = vmap([&w](Tensor s) {
        return mul_autograd(s, at::native::select(w, 0, 0).contiguous().unsqueeze(1));
    }, x3, 2, 1);
    tensor_backward(sum_autograd(y3));
    // f(s) = s * w[0,:] as a column: d/dx3[a,b,i] = w[0, a] = a
    std::vector<float> ref;
    for (int64_t a = 0; a < 2; ++a)
        for (int64_t b = 0; b < 3; ++b)
            for (int64_t i = 0; i < 4; ++i) ref.push_back(static_cast<float>(a));
    expect_values(get_grad(x3), ref, 1e-6f, "in_dim=2 gradient");
}

// ---- R22: forward-mode AD side-map ------------------------------------------

TEST(AutogradForwardAD, DeadTensorAddressDoesNotLeakTangent) {
    namespace fwd = torch::autograd::forward_ad;
    fwd::DualLevel lvl;
    Tensor x = at::tensor(std::vector<float>{1, 2, 3, 4});
    fwd::make_dual(x, at::ones({4}));
    int stale = 0;
    for (int it = 0; it < 50; ++it) {
        { Tensor tmp = fwd::exp(x); }
        Tensor c = at::full({4}, Scalar(2.0f));
        Tensor t = fwd::unpack_dual(c).tangent;
        for (int64_t i = 0; i < 4; ++i) {
            if (t.data_ptr<float>()[i] != 0.0f) { stale++; break; }
        }
    }
    EXPECT_EQ(stale, 0);
    Tensor j = fwd::jvp([](Tensor in) { return fwd::mul(in, in); },
                        at::tensor(std::vector<float>{1, 2, 3}), at::ones({3}));
    expect_values(j, {2, 4, 6}, 1e-6f, "jvp(x*x)");
}

TEST(AutogradForwardAD, PlainTensorOpsInsideJvpAreRefused) {
    namespace fwd = torch::autograd::forward_ad;
    // Tensor::mul records reverse-mode autograd but no forward-mode tangent:
    // jvp used to return a zero tangent instead of 2*x*v
    Tensor x = at::tensor(std::vector<float>{1, 2, 3});
    EXPECT_ANY_THROW(fwd::jvp([](Tensor in) { return in.mul(in); }, x, at::ones({3})));
    Tensor j = fwd::jvp([](Tensor in) { return fwd::mul(in, in); }, x, at::ones({3}));
    expect_values(j, {2, 4, 6}, 1e-6f, "forward_ad ops still work");
}

TEST(AutogradForwardAD, OutOfOrderLevelDestructionLeavesNoActiveLevel) {
    namespace fwd = torch::autograd::forward_ad;
    auto* outer = new fwd::DualLevel();
    auto* inner = new fwd::DualLevel();
    delete outer;
    delete inner;
    EXPECT_FALSE(fwd::detail::TangentMap::instance().has_active_level());
    EXPECT_ANY_THROW(fwd::make_dual(at::ones({2}), at::ones({2})));
}

TEST(AutogradForwardAD, LevelsOfTwoThreadsAreIndependent) {
    namespace fwd = torch::autograd::forward_ad;
    std::promise<void> a_pushed, b_pushed, a_made_dual, b_popped;
    Tensor ta;
    std::thread A([&] {
        fwd::DualLevel la;
        a_pushed.set_value();
        b_pushed.get_future().wait();
        Tensor xa = at::tensor(std::vector<float>{1, 2, 3});
        fwd::make_dual(xa, at::ones({3}));
        a_made_dual.set_value();
        b_popped.get_future().wait();
        ta = fwd::unpack_dual(fwd::mul(xa, xa)).tangent.clone();
    });
    std::thread B([&] {
        a_pushed.get_future().wait();
        {
            fwd::DualLevel lb;
            b_pushed.set_value();
            a_made_dual.get_future().wait();
        }
        b_popped.set_value();
    });
    A.join();
    B.join();
    expect_values(ta, {2, 4, 6}, 1e-6f, "thread A jvp");
}

// ---- NodePool lifetime at thread exit (A05-023) -----------------------------

namespace a03_regression {
struct TlsTensorHolder {
    Tensor t;
};
static int64_t nodes_alive() {
    return torch::autograd::g_nodes_created.load() - torch::autograd::g_nodes_destroyed.load();
}
} // namespace a03_regression

TEST(AutogradNodePool, NodeReleasedAfterItsPoolWasDestroyedAtThreadExit) {
    // thread_local destructors run in reverse construction order: the holder
    // (constructed first) is destroyed AFTER this thread's NodePool<SumBackward>
    // and releases its SumBackward into the destroyed pool. The baseline pushed
    // the node into the freed free_list vector (heap-use-after-free under ASan,
    // leaked node / corrupted malloc state otherwise).
    const int64_t alive_before = a03_regression::nodes_alive();
    std::thread worker([] {
        // construction order on this thread: holder, pool<TensorMulBackward>,
        // pool<SumBackward>; destruction runs the other way round.
        static thread_local a03_regression::TlsTensorHolder holder;
        Tensor x = at::tensor(std::vector<float>{1, 2, 3}).set_requires_grad(true);
        { Tensor warm = x * x; }
        holder.t = sum_autograd(x);
        // A05-023 chain: a parked TensorMulBackward whose saved tensor owns a
        // SumBackward (baseline: TensorMulBackward kept saved tensors in the pool).
        Tensor c = at::ones({});
        { Tensor s = sum_autograd(x); Tensor z = s * c; }
    });
    worker.join();
    EXPECT_EQ(a03_regression::nodes_alive(), alive_before)
        << "a node released after its thread's pool was destroyed leaked";
}

TEST(AutogradNodePool, GraphsWithSavedOutputsAreFreedWhenDropped) {
    // exp/tanh/sigmoid/sqrt/reciprocal nodes save their own OUTPUT; holding it
    // strongly formed a node <-> output cycle, so a graph dropped without
    // backward (or after retain_graph=true) was never freed.
    Tensor w = at::tensor(std::vector<float>{0.5f, 1.0f, 1.5f}).set_requires_grad(true);
    auto forward_only = [&] {
        Tensor y = sigmoid_autograd(exp_autograd(tanh_autograd(mul_autograd(w, w))));
        Tensor z = reciprocal_autograd(sqrt_autograd(add_scalar_autograd(y, Scalar(1.0))));
        (void)z;
    };
    auto retained = [&] {
        Tensor f = sum_autograd(exp_autograd(mul_autograd(w, w)));
        tensor_backward(f, Tensor(), true);
        tensor_backward(f, Tensor(), true);
    };
    for (int i = 0; i < 3; ++i) { forward_only(); retained(); }   // warm the node pools
    const int64_t before = a03_regression::nodes_alive();
    for (int i = 0; i < 50; ++i) { forward_only(); retained(); }
    EXPECT_EQ(a03_regression::nodes_alive(), before) << "autograd nodes leaked per iteration";
    // the second derivative still flows through the saved outputs
    Tensor x = at::tensor(std::vector<float>{0.3f, -0.7f}).set_requires_grad(true);
    auto g = grad({sum_autograd(exp_autograd(x))}, {x}, {}, true, true);
    auto h = grad({sum_autograd(g[0])}, {x});
    expect_values(h[0], {std::exp(0.3f), std::exp(-0.7f)}, 1e-6f, "d2/dx2 exp");
}

// ---- Non-contiguous gradients (views returned by backward formulas) --------
// SumDim/MeanDim/Expand backward return expand()ed stride-0 views, T/Transpose
// backward return transposed views. Reference values: torch 2.6.0
// (audit/1fe1c4a/repro/A03/ref_noncontig_grad.py).

TEST(AutogradNonContiguousGrad, ReluReadsExpandedGradient) {
    Tensor x = at::tensor({{1.0f, -2.0f, 3.0f}, {-4.0f, 5.0f, 6.0f}}).set_requires_grad(true);
    tensor_backward(sum_autograd(relu_autograd(x), 1, false), at::ones({2}));
    expect_values(get_grad(x), {1, 0, 1, 0, 1, 1}, 0, "x.grad = (x > 0)");
}

TEST(AutogradNonContiguousGrad, ReluReadsTransposedGradient) {
    Tensor x = at::tensor({{1.0f, -2.0f, 3.0f}, {-4.0f, 5.0f, 6.0f}}).set_requires_grad(true);
    Tensor w = at::tensor({{1.0f, 10.0f}, {100.0f, 1000.0f}});
    tensor_backward(sum_autograd(mm_autograd(t_autograd(relu_autograd(x)), w)));
    expect_values(get_grad(x), {11, 0, 11, 0, 1100, 1100}, 1e-3f, "(x > 0) * rowsum(w)");
}

TEST(AutogradNonContiguousGrad, FusedLinearReadsExpandedGradient) {
    auto lin = std::make_shared<torch::nn::Linear>(3, 2);
    Tensor x = at::tensor({{0.5f, -1.0f, 0.3f}, {0.2f, 0.7f, -0.4f}, {1.0f, 2.0f, 3.0f}});
    tensor_backward(sum_autograd(sum_autograd(lin->forward(x), 1, false)));
    expect_values(lin->parameters()[0]->grad(), {1.7f, 1.7f, 2.9f, 1.7f, 1.7f, 2.9f}, 1e-5f,
                  "W.grad = column sums of x");
    expect_values(lin->parameters()[1]->grad(), {3, 3}, 1e-6f, "b.grad = M");
}

TEST(AutogradNonContiguousGrad, ExpandedGradientArrivingFirstIsNotWrittenInPlace) {
    // SumDimBackward (newer node, runs first) delivers an expanded gradient to
    // x's accumulator; the dense contribution of x*d must not be added in place
    // into that stride-0 view.
    Tensor x = at::tensor({{0.5f, -1.0f, 2.0f}, {1.5f, 0.25f, -0.75f}}).set_requires_grad(true);
    Tensor d = at::tensor({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
    Tensor c = at::tensor(std::vector<float>{10.0f, 20.0f});
    Tensor a = sum_autograd(mul_autograd(x, d));
    Tensor s1 = sum_autograd(x, 1, false);
    Tensor b = sum_autograd(mul_autograd(s1, c));
    tensor_backward(add_autograd(a, b));
    expect_values(get_grad(x), {11, 12, 13, 24, 25, 26}, 0, "x.grad = d + c[:, None]");
}

TEST(AutogradNonContiguousGrad, ReluOfTransposedAndNarrowedViews) {
    // the SAVED input is a view: ReluBackward read it in storage order
    Tensor x = at::tensor({{1.0f, -2.0f, 3.0f}, {-4.0f, 5.0f, 6.0f}}).set_requires_grad(true);
    tensor_backward(sum_autograd(relu_autograd(t_autograd(x))));
    expect_values(get_grad(x), {1, 0, 1, 0, 1, 1}, 0, "relu(x.t())");

    Tensor z = at::tensor({{1.0f, -2.0f, 3.0f, 7.0f}, {-4.0f, 5.0f, -6.0f, 8.0f}}).set_requires_grad(true);
    tensor_backward(sum_autograd(relu_autograd(narrow_autograd(z, 1, 0, 2))));
    expect_values(get_grad(z), {1, 0, 0, 0, 0, 1, 0, 0}, 0, "relu(z[:, :2])");
}

TEST(AutogradNonContiguousGrad, ActivationOfTransposedView) {
    // leaky_relu(x.t()): d/dx = 1 where x > 0, else slope
    Tensor x = at::tensor({{1.0f, -2.0f, 3.0f}, {-4.0f, 5.0f, 6.0f}}).set_requires_grad(true);
    tensor_backward(sum_autograd(leaky_relu_autograd(t_autograd(x), 0.1)));
    expect_values(get_grad(x), {1, 0.1f, 1, 0.1f, 1, 1}, 1e-7f, "leaky_relu(x.t())");
}

// ---- Float64 graphs (A05-018: dtype of the gradients) -----------------------

namespace a03_regression {
static Tensor dleaf(std::initializer_list<double> v) {
    Tensor t = at::empty({static_cast<int64_t>(v.size())},
                         at::TensorOptions().dtype(c10::ScalarType::Double));
    int64_t i = 0;
    for (double x : v) t.mutable_data_ptr<double>()[i++] = x;
    return t.set_requires_grad(true);
}
static void expect_double(const Tensor& t, const std::vector<double>& ref, double tol, const char* what) {
    ASSERT_TRUE(t.defined()) << what << ": undefined";
    ASSERT_EQ(t.dtype(), c10::ScalarType::Double) << what << ": gradient is not Float64";
    Tensor c = t.contiguous();
    ASSERT_EQ(c.numel(), static_cast<int64_t>(ref.size())) << what;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(c.data_ptr<double>()[i])) << what << " non-finite at " << i;
        EXPECT_NEAR(c.data_ptr<double>()[i], ref[i], tol) << what << " element " << i;
    }
}
} // namespace a03_regression

TEST(AutogradDtype, SumOfDoubleGraphKeepsFloat64) {
    using namespace a03_regression;
    // A05-018: SumBackward produced a Float gradient, MulBackward then read it
    // as double: x.grad = [0.078125, 5.79e-314, 0] instead of w
    Tensor x = dleaf({1.0, 2.0, 3.0});
    Tensor w = dleaf({10.0, 11.0, 12.0});
    tensor_backward(sum_autograd(mul_autograd(x, w)));
    expect_double(get_grad(x), {10, 11, 12}, 1e-12, "d/dx sum(x*w)");
    Tensor m = dleaf({1.0, 2.0, 3.0, 4.0});
    tensor_backward(mean_autograd(mul_autograd(m, m)));
    expect_double(get_grad(m), {0.5, 1.0, 1.5, 2.0}, 1e-12, "d/dm mean(m*m)");
}

TEST(AutogradDtype, SecondOrderInFloat64) {
    using namespace a03_regression;
    // f = sum(x^3): g = 3x^2 (graph), s = sum(g) -> h = 6x (second backward runs
    // SumBackward's first-order path)
    Tensor x = dleaf({0.5, -1.25, 2.0});
    Tensor f = sum_autograd(mul_autograd(mul_autograd(x, x), x));
    auto g = grad({f}, {x}, {}, true, true);
    expect_double(g[0], {0.75, 4.6875, 12.0}, 1e-12, "3x^2");
    auto h = grad({sum_autograd(g[0])}, {x});
    expect_double(h[0], {3.0, -7.5, 12.0}, 1e-12, "6x");
}

TEST(AutogradDtype, ShapeAndReductionNodesKeepFloat64) {
    using namespace a03_regression;
    Tensor a = dleaf({1, 2, 3, 4, 5, 6});
    Tensor a2 = reshape_autograd(a, {2, 3});
    Tensor v = add_autograd(sum_autograd(select_autograd(a2, 1, 1)),
                            sum_autograd(narrow_autograd(a2, 1, 1, 2)));
    tensor_backward(v);
    expect_double(get_grad(a), {0, 2, 1, 0, 2, 1}, 1e-12, "select + narrow");

    Tensor b = dleaf({1, 2, 3, 4});
    tensor_backward(trace_autograd(reshape_autograd(b, {2, 2})));
    expect_double(get_grad(b), {1, 0, 0, 1}, 1e-12, "trace");
}

TEST(AutogradDtype, ActivationsInFloat64MatchClosedForms) {
    using namespace a03_regression;
    const std::vector<double> xv = {-1.5, -0.25, 0.4, 1.7};
    auto run = [&](const char* name, std::function<Tensor(const Tensor&)> op,
                   std::function<double(double)> fwd, std::function<double(double)> dfdx) {
        Tensor x = dleaf({xv[0], xv[1], xv[2], xv[3]});
        Tensor y = op(x);
        ASSERT_EQ(y.dtype(), c10::ScalarType::Double) << name;
        std::vector<double> yref, gref;
        for (double v : xv) { yref.push_back(fwd(v)); gref.push_back(dfdx(v)); }
        Tensor yc = y.detach().contiguous();
        for (size_t i = 0; i < xv.size(); ++i)
            EXPECT_NEAR(yc.data_ptr<double>()[i], yref[i], 1e-12) << name << " forward " << i;
        tensor_backward(sum_autograd(y));
        expect_double(get_grad(x), gref, 1e-12, name);
    };
    const double slope = 0.1;
    run("leaky_relu", [&](const Tensor& t) { return leaky_relu_autograd(t, slope); },
        [&](double v) { return v > 0 ? v : slope * v; },
        [&](double v) { return v > 0 ? 1.0 : slope; });
    run("elu", [](const Tensor& t) { return elu_autograd(t, 1.0); },
        [](double v) { return v > 0 ? v : std::exp(v) - 1.0; },
        [](double v) { return v > 0 ? 1.0 : std::exp(v); });
    run("silu", [](const Tensor& t) { return silu_autograd(t); },
        [](double v) { return v / (1.0 + std::exp(-v)); },
        [](double v) { double s = 1.0 / (1.0 + std::exp(-v)); return s * (1.0 + v * (1.0 - s)); });
    run("softplus", [](const Tensor& t) { return softplus_autograd(t, 1.0, 20.0); },
        [](double v) { return std::log(1.0 + std::exp(v)); },
        [](double v) { return 1.0 / (1.0 + std::exp(-v)); });
    run("gelu", [](const Tensor& t) { return gelu_autograd(t, false); },
        [](double v) { return 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))); },
        [](double v) {
            return 0.5 * (1.0 + std::erf(v / std::sqrt(2.0))) +
                   v * std::exp(-0.5 * v * v) / std::sqrt(2.0 * std::acos(-1.0));
        });
    run("relu", [](const Tensor& t) { return relu_autograd(t); },
        [](double v) { return v > 0 ? v : 0.0; },
        [](double v) { return v > 0 ? 1.0 : 0.0; });
}

TEST(AutogradDtype, FusedLinearWithFloat64InputsIsNotReinterpreted) {
    using namespace a03_regression;
    // y = x W^T + b in double; the fused float kernel must not be used
    Tensor x = reshape_autograd(dleaf({1, 2, 3, 4}), {2, 2});
    Tensor W = reshape_autograd(dleaf({0.5, -1, 2, 0.25}), {2, 2});
    Tensor b = dleaf({0.1, -0.2});
    Tensor y = fused_linear_autograd(x, W, b, true);
    ASSERT_EQ(y.dtype(), c10::ScalarType::Double);
    expect_values(y.to(c10::ScalarType::Float), {-1.4f, 2.3f, -2.4f, 6.8f}, 1e-6f, "x W^T + b");
    tensor_backward(sum_autograd(y));
    expect_double(get_grad(b), {2, 2}, 1e-12, "b.grad");
}

TEST(AutogradNonContiguousGrad, FusedLinearHessianVectorProduct) {
    // f = sum(c * y^2), y = x W^T + b; s = <g_x,v0> + <g_W,v1> + <g_b,v2>.
    // The g_b branch (SumDim) contributes an expanded gradient to the shared
    // dL/dy accumulator of the second backward.
    Tensor x = at::tensor({{0.5f, -1.0f, 0.3f}, {0.2f, 0.7f, -0.4f}}).set_requires_grad(true);
    Tensor W = at::tensor({{0.1f, 0.2f, -0.3f}, {0.4f, -0.5f, 0.6f}}).set_requires_grad(true);
    Tensor b = at::tensor(std::vector<float>{0.05f, -0.1f}).set_requires_grad(true);
    Tensor c = at::tensor({{1.0f, -2.0f}, {0.5f, 3.0f}});
    Tensor y = fused_linear_autograd(x, W, b, true);
    Tensor f = sum_autograd(mul_autograd(mul_autograd(y, y), c));
    auto g = grad({f}, {x, W, b}, {}, true, true);
    Tensor v0 = at::tensor({{1.0f, 0.5f, -1.0f}, {2.0f, -0.5f, 0.25f}});
    Tensor v1 = at::tensor({{-1.0f, 1.5f, 0.5f}, {0.75f, 1.0f, -2.0f}});
    Tensor v2 = at::tensor(std::vector<float>{1.5f, -0.5f});
    Tensor s = add_autograd(add_autograd(sum_autograd(mul_autograd(g[0], v0)),
                                         sum_autograd(mul_autograd(g[1], v1))),
                            sum_autograd(mul_autograd(g[2], v2)));
    auto h = grad({s}, {x, W, b});
    expect_values(h[0], {1.55f, -7.98f, 11.18f, 2.7825f, -9.78f, 15.2925f}, 1e-4f, "Hv wrt x");
    expect_values(h[1], {0.865f, 0.8675f, -0.3175f, -3.27f, 1.44f, -0.825f}, 1e-4f, "Hv wrt W");
    expect_values(h[2], {2.475f, 22.8f}, 1e-4f, "Hv wrt b");
}

// ============================================================================
// A tensor saved for backward must not change before backward
// ============================================================================

TEST(AutogradSavedTensors, InplaceWriteAfterForwardIsAnError) {
    auto check = [](const char* what, const std::function<void(Tensor&)>& write, bool must_throw) {
        Tensor x = at::randn({3, 4}), w = at::randn({3, 4});
        x.set_requires_grad(true);
        w.set_requires_grad(true);
        Tensor y = mul_autograd(x, w);
        {
            NoGradGuard no_grad;
            write(w);
        }
        if (must_throw) EXPECT_THROW(tensor_backward(y, at::ones({3, 4})), std::exception) << what;
        else EXPECT_NO_THROW(tensor_backward(y, at::ones({3, 4}))) << what;
    };
    check("nothing", [](Tensor&) {}, false);
    check("a copy", [](Tensor& w) { Tensor c = w.clone(); c.mul_(Scalar(2.0)); }, false);
    check("mul_", [](Tensor& w) { w.mul_(Scalar(2.0)); }, true);
    check("add_ tensor", [](Tensor& w) { w.add_(at::ones({3, 4})); }, true);
    check("zero_", [](Tensor& w) { w.zero_(); }, true);
    check("fill_", [](Tensor& w) { w.fill_(Scalar(1.0)); }, true);
    check("copy_", [](Tensor& w) { w.copy_(at::ones({3, 4})); }, true);
    check("through a view", [](Tensor& w) { w.select(0, 1).fill_(Scalar(0.0)); }, true);
    check("masked_fill_", [](Tensor& w) { at::native::masked_fill_(w, w.gt(Scalar(0.0)), Scalar(0.0)); }, true);
}

TEST(AutogradSavedTensors, OperationsThatSaveNothingAllowInplace) {
    Tensor x = at::randn({4});
    x.set_requires_grad(true);
    Tensor two = at::ones({4});
    Tensor y = add_autograd(x, two);
    two.mul_(Scalar(3.0));
    tensor_backward(y, at::ones({4}));
    for (int i = 0; i < 4; ++i) EXPECT_EQ(x.grad().data_ptr<float>()[i], 1.0f);
}
