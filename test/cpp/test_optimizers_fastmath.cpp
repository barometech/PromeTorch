// ============================================================================
// Optimizer hyperparameter inheritance in a finite-math translation unit
// ============================================================================
// ParamGroup used to encode "inherit this hyperparameter from the optimizer
// options" as a quiet NaN tested with std::isnan (momentum, betas, eps and, on
// fix/A06, weight_decay). E2K builds compile every translation unit with LCC
// -ffast (CMakeLists.txt, a superset of -ffast-math), and under
// -ffinite-math-only a compiler may fold std::isnan() to `false`: every
// inherited hyperparameter then became NaN (SGD crashed in the fused kernel,
// Adam produced NaN weights). "Not set" is now an empty std::optional.
//
// This executable is compiled with -ffast-math (implies -ffinite-math-only; see
// CMakeLists.txt).
// Floating-point ==, isnan and isfinite may be folded in this TU as well, so the
// checks below use bit patterns for finiteness / exact equality and EXPECT_NEAR
// (implemented inside the gtest library) for closeness to FP64 references.

#include "torch/optim/optim.h"
#include "torch/nn/parameter.h"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace torch;
using namespace torch::optim;
using at::Tensor;

namespace {

constexpr double kAtol = 2e-6;
constexpr double kRtol = 2e-5;

std::uint64_t bits64(double v) {
    std::uint64_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

bool finite_bits(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    return (b & 0x7f800000u) != 0x7f800000u;
}

Tensor make_vec(const std::vector<float>& v) {
    Tensor t = at::zeros({static_cast<int64_t>(v.size())});
    float* p = t.mutable_data_ptr<float>();
    for (size_t i = 0; i < v.size(); ++i) p[i] = v[i];
    return t;
}

std::vector<float> to_vec(const Tensor& t) {
    Tensor c = t.contiguous();
    const float* p = c.data_ptr<float>();
    return std::vector<float>(p, p + c.numel());
}

void expect_close(const std::vector<float>& got, const std::vector<double>& ref, const std::string& what) {
    ASSERT_EQ(got.size(), ref.size()) << what;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(finite_bits(got[i])) << what << " [" << i << "] is not finite";
        EXPECT_NEAR(got[i], ref[i], kAtol + kRtol * std::fabs(ref[i])) << what << " [" << i << "]";
    }
}

const std::vector<float> kInit{1.0f, -2.0f, 0.5f};
const std::vector<std::vector<float>> kGrads{
    {0.5f, 0.25f, -1.0f}, {0.1f, -0.2f, 0.3f}, {-0.4f, 0.6f, 0.05f}};

// FP64 SGD (PyTorch semantics: L2 term added to the gradient, first momentum step v_1 = g_1).
std::vector<double> sgd_ref(double lr, double momentum, double wd) {
    std::vector<double> w(kInit.begin(), kInit.end()), v(w.size(), 0.0);
    for (size_t s = 0; s < kGrads.size(); ++s) {
        for (size_t i = 0; i < w.size(); ++i) {
            double g = kGrads[s][i] + wd * w[i];
            if (momentum != 0.0) {
                v[i] = (s == 0) ? g : momentum * v[i] + g;
                g = v[i];
            }
            w[i] -= lr * g;
        }
    }
    return w;
}

// FP64 Adam / AdamW (decoupled weight decay applied before the moment update).
std::vector<double> adam_ref(double lr, double b1, double b2, double eps, double wd, bool decoupled) {
    std::vector<double> w(kInit.begin(), kInit.end()), m(w.size(), 0.0), v(w.size(), 0.0);
    for (size_t s = 0; s < kGrads.size(); ++s) {
        const double t = static_cast<double>(s + 1);
        const double bc1 = 1.0 - std::pow(b1, t), bc2 = 1.0 - std::pow(b2, t);
        for (size_t i = 0; i < w.size(); ++i) {
            double g = kGrads[s][i];
            if (decoupled) w[i] *= (1.0 - lr * wd); else g += wd * w[i];
            m[i] = b1 * m[i] + (1.0 - b1) * g;
            v[i] = b2 * v[i] + (1.0 - b2) * g * g;
            w[i] -= lr / bc1 * m[i] / (std::sqrt(v[i]) / std::sqrt(bc2) + eps);
        }
    }
    return w;
}

void run(Optimizer& opt, nn::Parameter& p) {
    for (const auto& g : kGrads) {
        p.set_grad(make_vec(g));
        opt.step();
    }
}

}  // namespace

// A default-constructed group resolves every inherited hyperparameter to the optimizer
// default; an assigned value (including 0) wins. Baseline: "inherit" was a NaN tested
// with !std::isnan(v) -> folded to `true` here, so inherited momentum / betas / eps
// resolved to NaN.
TEST(OptimizersA06FastMath, InheritedValuesResolveToDefaults) {
    ParamGroup g;
    EXPECT_EQ(bits64(g.resolve_momentum(0.9)), bits64(0.9));
    EXPECT_EQ(bits64(g.resolve_beta1(0.9)), bits64(0.9));
    EXPECT_EQ(bits64(g.resolve_beta2(0.999)), bits64(0.999));
    EXPECT_EQ(bits64(g.resolve_eps(1e-8)), bits64(1e-8));
    g.momentum = 0.0;
    g.betas[0] = 0.5;
    g.eps = 1e-6;
    EXPECT_EQ(bits64(g.resolve_momentum(0.9)), bits64(0.0));
    EXPECT_EQ(bits64(g.resolve_beta1(0.9)), bits64(0.5));
    EXPECT_EQ(bits64(g.resolve_beta2(0.999)), bits64(0.999));
    EXPECT_EQ(bits64(g.resolve_eps(1e-8)), bits64(1e-6));
}

// (params, options) constructors: the default group inherits everything from options.
// (SGD last: on the baseline it crashed in the fused kernel, which would hide the rest.)
TEST(OptimizersA06FastMath, DefaultGroupMatchesReference) {
    {
        nn::Parameter p(make_vec(kInit));
        Adam opt(std::vector<nn::Parameter*>{&p}, AdamOptions(0.05));
        run(opt, p);
        expect_close(to_vec(p.data()), adam_ref(0.05, 0.9, 0.999, 1e-8, 0.0, false), "Adam");
    }
    {
        nn::Parameter p(make_vec(kInit));
        AdamW opt(std::vector<nn::Parameter*>{&p}, AdamWOptions(0.05));
        run(opt, p);
        expect_close(to_vec(p.data()), adam_ref(0.05, 0.9, 0.999, 1e-8, 0.01, true), "AdamW");
    }
    {
        nn::Parameter p(make_vec(kInit));
        SGDOptions o(0.1);
        o.momentum = 0.9;
        o.weight_decay = 0.01;
        SGD opt(std::vector<nn::Parameter*>{&p}, o);
        run(opt, p);
        expect_close(to_vec(p.data()), sgd_ref(0.1, 0.9, 0.01), "SGD momentum");
    }
    {
        nn::Parameter p(make_vec(kInit));
        SGD opt(std::vector<nn::Parameter*>{&p}, SGDOptions(0.1));
        run(opt, p);
        expect_close(to_vec(p.data()), sgd_ref(0.1, 0.0, 0.0), "SGD");
    }
}

// ParamGroup constructors: unset fields inherit options, explicit values are honored.
TEST(OptimizersA06FastMath, GroupInheritanceMatchesReference) {
    {
        nn::Parameter p(make_vec(kInit));
        std::vector<ParamGroup> groups;
        groups.emplace_back(std::vector<nn::Parameter*>{&p}, 0.05);  // weight_decay / betas / eps unset
        AdamWOptions o(0.05);
        o.weight_decay = 0.1;
        AdamW opt(std::move(groups), o);
        run(opt, p);
        expect_close(to_vec(p.data()), adam_ref(0.05, 0.9, 0.999, 1e-8, 0.1, true), "AdamW group inherits");
    }
    {
        nn::Parameter p(make_vec(kInit));
        std::vector<ParamGroup> groups;
        groups.emplace_back(std::vector<nn::Parameter*>{&p}, 0.05);  // only weight_decay is inherited
        groups.back().betas[0] = 0.9;
        groups.back().betas[1] = 0.999;
        groups.back().eps = 1e-8;
        AdamWOptions o(0.05);
        o.weight_decay = 0.1;
        AdamW opt(std::move(groups), o);
        run(opt, p);
        expect_close(to_vec(p.data()), adam_ref(0.05, 0.9, 0.999, 1e-8, 0.1, true), "AdamW group inherits weight_decay");
    }
    {
        nn::Parameter p(make_vec(kInit)), q(make_vec(kInit));
        std::vector<ParamGroup> groups;
        groups.emplace_back(std::vector<nn::Parameter*>{&p}, 0.1);   // momentum unset -> 0.9
        groups.emplace_back(std::vector<nn::Parameter*>{&q}, 0.1);
        groups.back().momentum = 0.0;                                // explicit 0
        SGDOptions o(0.1);
        o.momentum = 0.9;
        SGD opt(std::move(groups), o);
        for (const auto& g : kGrads) {
            p.set_grad(make_vec(g));
            q.set_grad(make_vec(g));
            opt.step();
        }
        expect_close(to_vec(p.data()), sgd_ref(0.1, 0.9, 0.0), "SGD group momentum inherited");
        expect_close(to_vec(q.data()), sgd_ref(0.1, 0.0, 0.0), "SGD group momentum = 0");
    }
}
