// ============================================================================
// Tests for the GradScaler API added with the A05 fix (not present at 1fe1c4a):
// found_inf(const Optimizer&), update(new_scale), option getters. Regression
// tests that only use the pre-existing API live in test_amp.cpp.
// ============================================================================

#include "torch/amp/grad_scaler.h"
#include "torch/optim/sgd.h"
#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>
#include <vector>

namespace {
at::Tensor vec1(float v) {
    at::Tensor t = at::empty({1});
    t.mutable_data_ptr<float>()[0] = v;
    return t;
}
torch::amp::GradScalerOptions opts1024() {
    torch::amp::GradScalerOptions o;
    o.init_scale = 1024.0;
    o.growth_interval = 2;
    return o;
}
} // namespace

TEST(AmpGradScalerApi, FoundInfIsTrackedPerOptimizer) {
    torch::nn::Parameter a(vec1(1.0f)), b(vec1(1.0f));
    a.set_grad(vec1(std::numeric_limits<float>::infinity()));
    b.set_grad(vec1(1024.0f));
    torch::optim::SGD optA({&a}, 1.0), optB({&b}, 1.0);
    torch::amp::GradScaler s(opts1024());
    EXPECT_FALSE(s.found_inf(optA));          // nothing unscaled yet
    s.unscale(optA);
    s.unscale(optB);
    EXPECT_TRUE(s.found_inf(optA));
    EXPECT_FALSE(s.found_inf(optB));
    EXPECT_TRUE(s.found_inf());
    s.update();
    EXPECT_FALSE(s.found_inf(optA));          // bookkeeping reset by update()
    EXPECT_FALSE(s.found_inf());
}

TEST(AmpGradScalerApi, UpdateWithExplicitScale) {
    torch::nn::Parameter p(vec1(0.0f));
    torch::optim::SGD opt({&p}, 1.0);
    torch::amp::GradScaler s(opts1024());
    p.set_grad(vec1(1.0f));
    s.step(opt);
    s.update();                                 // tracker 1
    EXPECT_EQ(s.get_growth_tracker(), 1);
    p.set_grad(vec1(1.0f));
    s.step(opt);
    s.update(8.0);                              // explicit scale; tracker kept
    EXPECT_EQ(s.get_scale(), 8.0);
    EXPECT_EQ(s.get_growth_tracker(), 1);
    p.set_grad(vec1(8.0f));
    EXPECT_TRUE(s.step(opt));                   // per-optimizer state was reset by update(8.0)
    EXPECT_THROW(s.update(0.0), std::runtime_error);
    EXPECT_THROW(s.update(-2.0), std::runtime_error);
    EXPECT_THROW(s.update(std::numeric_limits<double>::quiet_NaN()), std::runtime_error);
    EXPECT_THROW(s.update(std::numeric_limits<double>::infinity()), std::runtime_error);
}

TEST(AmpGradScalerApi, OptionGettersReflectSetters) {
    torch::amp::GradScaler s(opts1024());
    EXPECT_EQ(s.get_growth_factor(), 2.0);
    EXPECT_EQ(s.get_backoff_factor(), 0.5);
    EXPECT_EQ(s.get_growth_interval(), 2);
    s.set_growth_factor(4.0);
    s.set_backoff_factor(0.25);
    s.set_growth_interval(7);
    EXPECT_EQ(s.get_growth_factor(), 4.0);
    EXPECT_EQ(s.get_backoff_factor(), 0.25);
    EXPECT_EQ(s.get_growth_interval(), 7);
}
