// ============================================================================
// GradScaler inf/nan detection in a finite-math build.
//
// This executable is compiled with -ffinite-math-only (see CMakeLists.txt,
// amp_fastmath_tests). E2K builds compile every TU with LCC's -ffast (a
// superset of -ffast-math), under which std::isinf/std::isnan may be folded to
// `false`; the scaler must still skip an overflowed step. Assertions here only
// look at flags and raw bit patterns, never at isinf/isnan.
// ============================================================================

#include "torch/amp/amp.h"
#include "torch/optim/optimizer.h"
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {
uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
at::Tensor filled(int64_t n, float v) {
    at::Tensor t = at::empty({n});
    for (int64_t i = 0; i < n; ++i) t.mutable_data_ptr<float>()[i] = v;
    return t;
}
// Plain p -= lr * g. Deliberately NOT torch::optim::SGD: its ParamGroup
// "inherit" sentinels are NaN tested with std::isnan, which -ffinite-math-only
// folds away (separate finding, owner A06) — this binary only tests GradScaler.
struct PlainSGD : torch::optim::Optimizer {
    PlainSGD(std::vector<torch::nn::Parameter*> ps, double lr) : Optimizer(std::move(ps), lr) {}
    void step() override {
        for (auto& group : param_groups_)
            for (auto* p : group.params) {
                at::Tensor g = p->grad();
                if (!g.defined()) continue;
                float* w = p->data().mutable_data_ptr<float>();
                const float* d = g.data_ptr<float>();
                for (int64_t i = 0; i < g.numel(); ++i) w[i] -= static_cast<float>(group.lr) * d[i];
            }
    }
};
}

TEST(AmpFiniteMathBuild, OverflowedStepIsSkipped) {
    const uint32_t specials[3] = {0x7f800000u, 0xff800000u, 0x7fc00000u};   // +inf, -inf, qNaN
    for (uint32_t sb : specials) {
        float special; std::memcpy(&special, &sb, 4);
        torch::nn::Parameter p(filled(4, 1.0f));
        at::Tensor g = filled(4, 8.0f);
        std::memcpy(g.mutable_data_ptr<float>() + 2, &special, 4);
        p.set_grad(g);
        PlainSGD opt({&p}, 1.0);
        torch::amp::GradScaler s;
        s.unscale(opt);
        EXPECT_TRUE(s.found_inf()) << std::hex << sb;
        EXPECT_FALSE(s.step(opt)) << std::hex << sb;
        for (int i = 0; i < 4; ++i) EXPECT_EQ(bits(p.data().data_ptr<float>()[i]), bits(1.0f));
        s.update();
        EXPECT_EQ(s.get_scale(), 32768.0);
    }
}

TEST(AmpFiniteMathBuild, FiniteStepIsApplied) {
    torch::nn::Parameter p(filled(2, 1.0f));
    p.set_grad(filled(2, 65536.0f * 0.25f));
    PlainSGD opt({&p}, 1.0);
    torch::amp::GradScaler s;
    EXPECT_TRUE(s.step(opt));
    EXPECT_FALSE(s.found_inf());
    EXPECT_EQ(p.data().data_ptr<float>()[0], 0.75f);
    EXPECT_EQ(p.data().data_ptr<float>()[1], 0.75f);
}
