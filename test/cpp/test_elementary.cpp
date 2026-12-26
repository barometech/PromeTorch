// Elementary guarantees every model relies on: special values, Bool/integer dtypes,
// conversions, copies into views, module hooks. Expected values are PyTorch 2.6 behaviour.
#include "torch/nn/nn.h"
#include <gtest/gtest.h>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

using at::Scalar;
using at::Tensor;
using c10::ScalarType;
namespace native = at::native;

namespace {
constexpr float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

Tensor floats(const std::vector<float>& v, std::vector<int64_t> shape = {}) {
    if (shape.empty()) shape = {static_cast<int64_t>(v.size())};
    Tensor t = at::empty(shape);
    std::copy(v.begin(), v.end(), t.mutable_data_ptr<float>());
    return t;
}
std::vector<double> values(const Tensor& t) {
    const Tensor d = t.to(ScalarType::Double).contiguous();
    return {d.data_ptr<double>(), d.data_ptr<double>() + d.numel()};
}
using V = std::vector<double>;
}  // namespace

// Each input goes through the SIMD body (repeated 40 times) and through the scalar tail (alone).
TEST(SpecialValues, UnaryOpsMatchLibm) {
    struct Case { const char* name; std::function<Tensor(const Tensor&)> op; double (*ref)(double); };
    const std::vector<Case> cases = {
        {"exp", [](const Tensor& t) { return t.exp(); }, [](double x) { return std::exp(x); }},
        {"log", [](const Tensor& t) { return t.log(); }, [](double x) { return std::log(x); }},
        {"log2", [](const Tensor& t) { return t.log2(); }, [](double x) { return std::log2(x); }},
        {"sin", [](const Tensor& t) { return t.sin(); }, [](double x) { return std::sin(x); }},
        {"cos", [](const Tensor& t) { return t.cos(); }, [](double x) { return std::cos(x); }},
        {"tanh", [](const Tensor& t) { return t.tanh(); }, [](double x) { return std::tanh(x); }},
        {"sigmoid", [](const Tensor& t) { return t.sigmoid(); }, [](double x) { return 1.0 / (1.0 + std::exp(-x)); }},
        {"round", [](const Tensor& t) { return t.round(); }, [](double x) { return std::nearbyint(x); }},
        {"softplus", [](const Tensor& t) { return torch::nn::Softplus().forward(t); }, [](double x) { return x > 700 ? x : std::log1p(std::exp(x)); }},
        {"sqrt", [](const Tensor& t) { return t.pow(Scalar(0.5)); }, [](double x) { return std::sqrt(x); }},
    };
    const std::vector<float> xs = {0.f, 1e-10f, -1e-10f, 1e-3f, 0.5f, -0.5f, 1.5f, 2.5f, -8.295f, -20.5f, 30.f, -50.f, -80.f,
                                   -87.f, 88.5f, 89.f, 200.f, -200.f, 1e5f, 1e10f, 1e-40f, kInf, -kInf, kNaN};
    for (const auto& c : cases) {
        for (float x : xs) {
            const float want = static_cast<float>(c.ref(x));
            for (int64_t n : {1, 40}) {
                const Tensor out = c.op(floats(std::vector<float>(n, x)));
                for (int64_t i = 0; i < n; ++i) {
                    const float got = out.data_ptr<float>()[i];
                    if (std::isnan(want)) ASSERT_TRUE(std::isnan(got)) << c.name << "(" << x << ") = " << got << " n=" << n;
                    else if (std::isinf(want)) ASSERT_EQ(got, want) << c.name << "(" << x << ") n=" << n;
                    else ASSERT_NEAR(got, want, 1e-6 * std::fabs(want) + 1e-44) << c.name << "(" << x << ") n=" << n;
                }
            }
        }
    }
}

TEST(SpecialValues, ExtremaPropagateNaN) {
    for (int64_t n : {3, 100}) {
        for (int64_t at : {int64_t(0), n / 2, n - 1}) {
            Tensor t = at::ones({n});
            t.mutable_data_ptr<float>()[at] = kNaN;
            EXPECT_TRUE(std::isnan(t.max().data_ptr<float>()[0]));
            EXPECT_TRUE(std::isnan(t.min().data_ptr<float>()[0]));
            EXPECT_EQ(values(t.argmax())[0], at);
            EXPECT_TRUE(std::isnan(std::get<0>(t.max(0)).data_ptr<float>()[0]));
            EXPECT_TRUE(std::isnan(at::maximum(at::ones({n}), t).data_ptr<float>()[at]));
            EXPECT_TRUE(std::isnan(t.norm(Scalar(static_cast<double>(kInf))).data_ptr<float>()[0]));
        }
    }
}

TEST(SpecialValues, CrossEntropyIsNotClamped) {
    Tensor target = at::zeros({1}, at::TensorOptions().dtype(ScalarType::Long));
    auto loss = [&](std::vector<float> row) {
        return torch::nn::CrossEntropyLoss().forward(floats(row, {1, static_cast<int64_t>(row.size())}), target).data_ptr<float>()[0];
    };
    EXPECT_NEAR(loss({100.f, 200.f}), 100.f, 1e-4);
    EXPECT_TRUE(std::isnan(loss({kNaN, 1.f})));
}

TEST(Reductions, LongSumsKeepTheirPrecision) {
    // One single-precision running sum of 4e6 terms is off by 5e-5 here.
    const int64_t n = 4000000;
    at::manual_seed(3);
    const Tensor t = at::rand({n});
    const float* p = t.data_ptr<float>();
    double sum = 0, squares = 0, dev = 0;
    for (int64_t i = 0; i < n; ++i) { sum += p[i]; squares += static_cast<double>(p[i]) * p[i]; }
    for (int64_t i = 0; i < n; ++i) dev += (p[i] - sum / n) * (p[i] - sum / n);
    const double var = dev / (n - 1), norm = std::sqrt(squares);
    auto close = [](const Tensor& a, double want) { EXPECT_NEAR(a.contiguous().data_ptr<float>()[0] / want, 1.0, 2e-6); };
    close(t.sum(), sum);
    close(t.sum(0), sum);
    close(t.view({n / 2, 2}).sum(0).sum(0), sum);
    close(t.var(true), var);
    close(t.var(int64_t(0), true, false), var);
    close(t.norm(), norm);
    close(native::norm(t, Scalar(2.0), 0, false), norm);
    close(native::norm(t, Scalar(1.0), 0, false), sum);
}

TEST(DTypes, BoolAndIntegerOps) {
    const Tensor f = floats({0, 1, 2, 0, 1, 2}, {2, 3});
    const Tensor b = f.to(ScalarType::Bool), k = f.to(ScalarType::Int);
    EXPECT_EQ(b.dtype(), ScalarType::Bool);
    EXPECT_EQ(values(b), (V{0, 1, 1, 0, 1, 1}));
    struct Case { Tensor got; ScalarType dtype; V want; };
    const std::vector<Case> cases = {
        {b.sum(), ScalarType::Long, {4}},
        {b.sum(1), ScalarType::Long, {2, 2}},
        {b.cumsum(1), ScalarType::Long, {0, 1, 2, 0, 1, 2}},
        {b.max(), ScalarType::Bool, {1}},
        {b.t().contiguous(), ScalarType::Bool, {0, 0, 1, 1, 1, 1}},
        {at::cat({b, b}, 1), ScalarType::Bool, {0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1}},
        {native::nonzero(b), ScalarType::Long, {0, 1, 0, 2, 1, 1, 1, 2}},
        {native::where(b, b, b), ScalarType::Bool, {0, 1, 1, 0, 1, 1}},
        {b.eq(b), ScalarType::Bool, {1, 1, 1, 1, 1, 1}},
        {b.add(b), ScalarType::Bool, {0, 1, 1, 0, 1, 1}},
        {b.add(Scalar(1)), ScalarType::Long, {1, 2, 2, 1, 2, 2}},
        {f.mul(b), ScalarType::Float, {0, 1, 2, 0, 1, 2}},
        {b.sqrt(), ScalarType::Float, {0, 1, 1, 0, 1, 1}},
        {k.neg(), ScalarType::Int, {0, -1, -2, 0, -1, -2}},
        {k.sigmoid().sub(k.to(ScalarType::Float).sigmoid()), ScalarType::Float, {0, 0, 0, 0, 0, 0}},
        {k.pow(Scalar(3)), ScalarType::Int, {0, 1, 8, 0, 1, 8}},
        {k.mm(k.t()), ScalarType::Int, {5, 5, 5, 5}},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        EXPECT_EQ(cases[i].got.dtype(), cases[i].dtype) << i;
        EXPECT_EQ(values(cases[i].got), cases[i].want) << i;
    }
    EXPECT_ANY_THROW(b.sub(b));
    EXPECT_ANY_THROW(b.neg());
    EXPECT_ANY_THROW(k.clone().exp_());
    EXPECT_ANY_THROW(k.pow(Scalar(-1)));
}

TEST(CopyInto, ConvertsBroadcastsAndRespectsStrides) {
    Tensor d = at::zeros({2, 3});
    d.copy_(floats({1, 2, 3}).to(ScalarType::Long));
    EXPECT_EQ(values(d), (V{1, 2, 3, 1, 2, 3}));
    d.select(1, 1).copy_(floats({8, 9}));
    EXPECT_EQ(values(d), (V{1, 8, 3, 1, 9, 3}));
    Tensor h = at::zeros({3, 2}, at::TensorOptions().dtype(ScalarType::Half));
    h.copy_(d.t());
    EXPECT_EQ(values(h.to(ScalarType::Float)), (V{1, 1, 8, 9, 3, 3}));
    d = floats({0, 1, 2, 3});
    d.narrow(0, 0, 3).copy_(d.narrow(0, 1, 3).reshape({3, 1}).squeeze(1).clone());
    EXPECT_EQ(values(d), (V{1, 2, 3, 3}));
    EXPECT_ANY_THROW(d.copy_(floats({1, 2, 3})));
}

TEST(ModuleHooks, FireForMultiInputCalls) {
    struct Two : torch::nn::Module {
        Tensor forward(const Tensor& a, const Tensor& b) override { return a.add(b); }
    } m;
    int pre = 0, post = 0;
    m.register_forward_pre_hook([&](torch::nn::Module&, const Tensor&) { ++pre; });
    m.register_forward_hook([&](torch::nn::Module&, const Tensor&, const Tensor&) { ++post; });
    m.register_forward_hook_with_return([](torch::nn::Module&, const Tensor&, const Tensor& o) { return o.mul(Scalar(10)); });
    EXPECT_EQ(values(m(floats({1}), floats({2}))), (V{30}));
    EXPECT_EQ(pre, 1);
    EXPECT_EQ(post, 1);
}
