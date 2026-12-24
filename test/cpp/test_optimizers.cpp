// ============================================================================
// PromeTorch Optimizer Tests - Comprehensive tests for all 9 optimizers
// ============================================================================
// Tests: SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta, RAdam, NAdam, Adamax
//
// Each optimizer is tested for:
//   1. Convergence on a quadratic objective f(x) = (x - 3)^2
//   2. State initialization (step count, internal buffers)
//   3. Weight decay effect
//   4. zero_grad correctness

#include "torch/optim/optim.h"
#include "torch/optim/adamkiller.h"
#include "torch/optim/ema.h"
#include "torch/nn/parameter.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace torch;
using namespace torch::optim;
using at::Tensor;

// ============================================================================
// Helper: Manually compute gradient of f(x) = (x - target)^2
// gradient = 2 * (x - target)
// ============================================================================

static void set_quadratic_gradient(nn::Parameter& param, float target) {
    Tensor grad = (param.data() - at::scalar_tensor(at::Scalar(target)))
                      .mul(at::Scalar(2.0f));
    param.set_grad(grad.clone());
}

// ============================================================================
// SGD Tests
// ============================================================================

TEST(OptimizersSGD, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    SGDOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    SGD optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersSGD, StateNotCreatedWithoutMomentum) {
    // SGD without momentum does not create state
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    SGDOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    SGD optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    // Without momentum, no state should be created
    auto* state = optimizer.get_state<SGDParamState>(&param);
    EXPECT_EQ(state, nullptr);
}

TEST(OptimizersSGD, MomentumBufferCreated) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    SGDOptions opts(0.1);
    opts.momentum_(0.9);
    std::vector<nn::Parameter*> params = {&param};
    SGD optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<SGDParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_TRUE(state->momentum_buffer.defined());
}

TEST(OptimizersSGD, WeightDecay) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    SGDOptions opts(0.1);
    opts.weight_decay_(0.01);
    std::vector<nn::Parameter*> params = {&param};
    SGD optimizer(params, opts);

    // Set zero gradient to isolate weight decay effect
    param.set_grad(at::zeros({1}));
    optimizer.step();

    // x_new = x - lr * (grad + wd * x) = 1.0 - 0.1 * (0 + 0.01 * 1.0) = 0.999
    EXPECT_NEAR(param.data().data_ptr<float>()[0], 0.999f, 1e-6f);
}

TEST(OptimizersSGD, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    SGDOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    SGD optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// Adam Tests
// ============================================================================

TEST(OptimizersAdam, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersAdam, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    Adam optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<AdamParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->exp_avg.defined());
    EXPECT_TRUE(state->exp_avg_sq.defined());
}

TEST(OptimizersAdam, WeightDecay) {
    Tensor x = at::full({1}, 2.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamOptions opts(0.1);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    // Should still converge, but weight decay pulls toward 0
    // The equilibrium shifts slightly from 3.0 toward 0
    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersAdam, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    AdamOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    Adam optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// AdamW Tests
// ============================================================================

TEST(OptimizersAdamW, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamWOptions opts(0.1);
    opts.weight_decay_(0.0);  // Disable weight decay for clean convergence test
    std::vector<nn::Parameter*> params = {&param};
    AdamW optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersAdamW, DecoupledWeightDecay) {
    // Verify decoupled weight decay: with zero grad, only weight decay acts
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamWOptions opts(0.1);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    AdamW optimizer(params, opts);

    param.set_grad(at::zeros({1}));
    optimizer.step();

    // Decoupled: x_new = x * (1 - lr * wd) = 1.0 * (1 - 0.1*0.1) = 0.99
    EXPECT_NEAR(param.data().data_ptr<float>()[0], 0.99f, 1e-5f);
}

TEST(OptimizersAdamW, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamWOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    AdamW optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<AdamParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->exp_avg.defined());
    EXPECT_TRUE(state->exp_avg_sq.defined());
}

TEST(OptimizersAdamW, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    AdamWOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    AdamW optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// RMSprop Tests
// ============================================================================

TEST(OptimizersRMSprop, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RMSpropOptions opts(0.05);
    std::vector<nn::Parameter*> params = {&param};
    RMSprop optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersRMSprop, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RMSpropOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    RMSprop optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<RMSpropParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_TRUE(state->square_avg.defined());
}

TEST(OptimizersRMSprop, WeightDecay) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RMSpropOptions opts(0.01);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    RMSprop optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    // Should still converge reasonably
    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersRMSprop, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    RMSpropOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    RMSprop optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// Adagrad Tests
// ============================================================================

TEST(OptimizersAdagrad, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdagradOptions opts(0.5);
    std::vector<nn::Parameter*> params = {&param};
    Adagrad optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersAdagrad, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdagradOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    Adagrad optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<AdagradParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->sum.defined());
}

TEST(OptimizersAdagrad, AccumulatorGrows) {
    // Adagrad accumulates squared gradients, so the sum should grow
    Tensor x = at::full({1}, 0.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdagradOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adagrad optimizer(params, opts);

    for (int i = 0; i < 10; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, 3.0f);
        optimizer.step();
    }

    auto* state = optimizer.get_state<AdagradParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 10);
    // Accumulated sum should be positive (sum of squared gradients)
    EXPECT_GT(state->sum.data_ptr<float>()[0], 0.0f);
}

TEST(OptimizersAdagrad, WeightDecay) {
    Tensor x = at::full({1}, 2.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdagradOptions opts(0.5);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adagrad optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersAdagrad, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    AdagradOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    Adagrad optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// Adadelta Tests
// ============================================================================

TEST(OptimizersAdadelta, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdadeltaOptions opts(50.0);
    opts.rho_(0.9);
    std::vector<nn::Parameter*> params = {&param};
    Adadelta optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 500; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersAdadelta, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdadeltaOptions opts(1.0);
    std::vector<nn::Parameter*> params = {&param};
    Adadelta optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<AdadeltaParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->square_avg.defined());
    EXPECT_TRUE(state->acc_delta.defined());
}

TEST(OptimizersAdadelta, WeightDecay) {
    Tensor x = at::full({1}, 2.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdadeltaOptions opts(1.0);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adadelta optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersAdadelta, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    AdadeltaOptions opts(1.0);
    std::vector<nn::Parameter*> params = {&param};
    Adadelta optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// RAdam Tests
// ============================================================================

TEST(OptimizersRAdam, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RAdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    RAdam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersRAdam, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RAdamOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    RAdam optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<RAdamParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->exp_avg.defined());
    EXPECT_TRUE(state->exp_avg_sq.defined());
}

TEST(OptimizersRAdam, EarlyStepsUseSGDFallback) {
    // RAdam uses SGD-like update when rho_t <= 5 (first few steps)
    // Just verify it doesn't crash and makes progress in the right direction
    Tensor x = at::full({1}, 0.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RAdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    RAdam optimizer(params, opts);

    float target = 3.0f;
    // First step: rho_t should be < 5, so SGD fallback
    optimizer.zero_grad();
    set_quadratic_gradient(param, target);
    optimizer.step();

    // x should have moved toward 3.0 (from 0.0)
    EXPECT_GT(param.data().data_ptr<float>()[0], 0.0f);
}

TEST(OptimizersRAdam, WeightDecay) {
    Tensor x = at::full({1}, 2.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RAdamOptions opts(0.1);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    RAdam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersRAdam, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    RAdamOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    RAdam optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// NAdam Tests
// ============================================================================

TEST(OptimizersNAdam, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    NAdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    NAdam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersNAdam, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    NAdamOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    NAdam optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<NAdamParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->exp_avg.defined());
    EXPECT_TRUE(state->exp_avg_sq.defined());
    // mu_product should have been updated from initial 1.0
    EXPECT_NE(state->mu_product, 1.0);
}

TEST(OptimizersNAdam, WeightDecay) {
    Tensor x = at::full({1}, 2.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    NAdamOptions opts(0.1);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    NAdam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersNAdam, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    NAdamOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    NAdam optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// Adamax Tests
// ============================================================================

TEST(OptimizersAdamax, ConvergesToTarget) {
    Tensor x = at::zeros({1});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamaxOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adamax optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    EXPECT_NEAR(param.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersAdamax, StateInitialized) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamaxOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    Adamax optimizer(params, opts);

    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    auto* state = optimizer.get_state<AdamaxParamState>(&param);
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->step, 1);
    EXPECT_TRUE(state->exp_avg.defined());
    EXPECT_TRUE(state->exp_inf.defined());
    // Infinity norm should be positive after seeing a gradient
    EXPECT_GT(state->exp_inf.data_ptr<float>()[0], 0.0f);
}

TEST(OptimizersAdamax, WeightDecay) {
    Tensor x = at::full({1}, 2.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamaxOptions opts(0.1);
    opts.weight_decay_(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adamax optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float result = param.data().data_ptr<float>()[0];
    EXPECT_GT(result, 1.0f);
    EXPECT_LT(result, 4.0f);
}

TEST(OptimizersAdamax, ZeroGrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    set_quadratic_gradient(param, 3.0f);

    AdamaxOptions opts(0.01);
    std::vector<nn::Parameter*> params = {&param};
    Adamax optimizer(params, opts);

    optimizer.zero_grad();

    Tensor g = param.grad();
    if (g.defined()) {
        EXPECT_NEAR(g.data_ptr<float>()[0], 0.0f, 1e-6f);
    }
}

// ============================================================================
// Multi-dimensional convergence test (all optimizers on {4} tensor)
// ============================================================================

TEST(OptimizersMultiDim, SGDConvergesMultiDim) {
    Tensor x = at::zeros({4});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    SGDOptions opts(0.1);
    opts.momentum_(0.9);
    std::vector<nn::Parameter*> params = {&param};
    SGD optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float* data = param.data().data_ptr<float>();
    for (int j = 0; j < 4; ++j) {
        EXPECT_NEAR(data[j], target, 0.5f);
    }
}

TEST(OptimizersMultiDim, AdamConvergesMultiDim) {
    Tensor x = at::zeros({4});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    Adam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float* data = param.data().data_ptr<float>();
    for (int j = 0; j < 4; ++j) {
        EXPECT_NEAR(data[j], target, 0.5f);
    }
}

TEST(OptimizersMultiDim, AdagradConvergesMultiDim) {
    Tensor x = at::zeros({4});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    AdagradOptions opts(0.5);
    std::vector<nn::Parameter*> params = {&param};
    Adagrad optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float* data = param.data().data_ptr<float>();
    for (int j = 0; j < 4; ++j) {
        EXPECT_NEAR(data[j], target, 0.5f);
    }
}

TEST(OptimizersMultiDim, RAdamConvergesMultiDim) {
    Tensor x = at::zeros({4});
    x.set_requires_grad(true);
    nn::Parameter param(x);

    RAdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&param};
    RAdam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(param, target);
        optimizer.step();
    }

    float* data = param.data().data_ptr<float>();
    for (int j = 0; j < 4; ++j) {
        EXPECT_NEAR(data[j], target, 0.5f);
    }
}

// ============================================================================
// Multi-parameter test (two parameter groups)
// ============================================================================

TEST(OptimizersMultiParam, AdamTwoParameters) {
    Tensor x1 = at::zeros({1});
    Tensor x2 = at::full({1}, 5.0f);
    x1.set_requires_grad(true);
    x2.set_requires_grad(true);
    nn::Parameter p1(x1);
    nn::Parameter p2(x2);

    AdamOptions opts(0.1);
    std::vector<nn::Parameter*> params = {&p1, &p2};
    Adam optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(p1, target);
        set_quadratic_gradient(p2, target);
        optimizer.step();
    }

    EXPECT_NEAR(p1.data().data_ptr<float>()[0], target, 0.5f);
    EXPECT_NEAR(p2.data().data_ptr<float>()[0], target, 0.5f);
}

TEST(OptimizersMultiParam, AdagradTwoParameters) {
    Tensor x1 = at::zeros({1});
    Tensor x2 = at::full({1}, 5.0f);
    x1.set_requires_grad(true);
    x2.set_requires_grad(true);
    nn::Parameter p1(x1);
    nn::Parameter p2(x2);

    AdagradOptions opts(0.5);
    std::vector<nn::Parameter*> params = {&p1, &p2};
    Adagrad optimizer(params, opts);

    float target = 3.0f;
    for (int i = 0; i < 200; ++i) {
        optimizer.zero_grad();
        set_quadratic_gradient(p1, target);
        set_quadratic_gradient(p2, target);
        optimizer.step();
    }

    EXPECT_NEAR(p1.data().data_ptr<float>()[0], target, 0.5f);
    EXPECT_NEAR(p2.data().data_ptr<float>()[0], target, 0.5f);
}

// ============================================================================
// Step counter test (verify step increments correctly)
// ============================================================================

TEST(OptimizersStepCount, AllOptimizersIncrementStep) {
    // Test that step count increments for optimizers that track it
    auto run_steps = [](auto& optimizer, nn::Parameter& param, int n) {
        for (int i = 0; i < n; ++i) {
            optimizer.zero_grad();
            set_quadratic_gradient(param, 3.0f);
            optimizer.step();
        }
    };

    // Adam
    {
        Tensor x = at::full({1}, 1.0f);
        x.set_requires_grad(true);
        nn::Parameter param(x);
        Adam opt({&param}, AdamOptions(0.01));
        run_steps(opt, param, 5);
        auto* s = opt.get_state<AdamParamState>(&param);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(s->step, 5);
    }

    // Adagrad
    {
        Tensor x = at::full({1}, 1.0f);
        x.set_requires_grad(true);
        nn::Parameter param(x);
        Adagrad opt({&param}, AdagradOptions(0.01));
        run_steps(opt, param, 7);
        auto* s = opt.get_state<AdagradParamState>(&param);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(s->step, 7);
    }

    // Adadelta
    {
        Tensor x = at::full({1}, 1.0f);
        x.set_requires_grad(true);
        nn::Parameter param(x);
        Adadelta opt({&param}, AdadeltaOptions(1.0));
        run_steps(opt, param, 3);
        auto* s = opt.get_state<AdadeltaParamState>(&param);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(s->step, 3);
    }

    // RAdam
    {
        Tensor x = at::full({1}, 1.0f);
        x.set_requires_grad(true);
        nn::Parameter param(x);
        RAdam opt({&param}, RAdamOptions(0.01));
        run_steps(opt, param, 10);
        auto* s = opt.get_state<RAdamParamState>(&param);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(s->step, 10);
    }

    // NAdam
    {
        Tensor x = at::full({1}, 1.0f);
        x.set_requires_grad(true);
        nn::Parameter param(x);
        NAdam opt({&param}, NAdamOptions(0.01));
        run_steps(opt, param, 4);
        auto* s = opt.get_state<NAdamParamState>(&param);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(s->step, 4);
    }

    // Adamax
    {
        Tensor x = at::full({1}, 1.0f);
        x.set_requires_grad(true);
        nn::Parameter param(x);
        Adamax opt({&param}, AdamaxOptions(0.01));
        run_steps(opt, param, 6);
        auto* s = opt.get_state<AdamaxParamState>(&param);
        ASSERT_NE(s, nullptr);
        EXPECT_EQ(s->step, 6);
    }
}

// ============================================================================
// Factory function tests (from optim.h convenience wrappers)
// ============================================================================

TEST(OptimizersFactory, MakeAdagrad) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    auto optimizer = make_adagrad({&param}, 0.5);
    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    // Should have moved toward target (from 1.0 toward 3.0)
    EXPECT_GT(param.data().data_ptr<float>()[0], 1.0f);
}

TEST(OptimizersFactory, MakeAdadelta) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    auto optimizer = make_adadelta({&param}, 1.0, 0.9);
    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    // Should have moved toward target
    EXPECT_GT(param.data().data_ptr<float>()[0], 1.0f);
}

TEST(OptimizersFactory, MakeRAdam) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    auto optimizer = make_radam({&param}, 0.1);
    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    EXPECT_GT(param.data().data_ptr<float>()[0], 1.0f);
}

TEST(OptimizersFactory, MakeNAdam) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    auto optimizer = make_nadam({&param}, 0.1);
    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    EXPECT_GT(param.data().data_ptr<float>()[0], 1.0f);
}

TEST(OptimizersFactory, MakeAdamax) {
    Tensor x = at::full({1}, 1.0f);
    x.set_requires_grad(true);
    nn::Parameter param(x);

    auto optimizer = make_adamax({&param}, 0.1);
    set_quadratic_gradient(param, 3.0f);
    optimizer.step();

    EXPECT_GT(param.data().data_ptr<float>()[0], 1.0f);
}

// ============================================================================
// A06 audit regression tests (baseline 1fe1c4a)
// ============================================================================
// Each test pins a contract that the baseline violated silently. References are
// independent FP64 closed-form computations (no PromeTorch code) unless the
// contract itself is an equivalence of two configurations.
// Float32 parameters vs FP64 reference, <= 12 steps, |x| <= ~3, lr <= 0.1:
// |err| <= 2e-6 + 2e-5 * |ref| (a few float32 ulps per step, fixed up front).

namespace a06 {

constexpr double kAtol = 2e-6;
constexpr double kRtol = 2e-5;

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

// Deterministic values in [-1, 1] (LCG; independent of std::rand state).
std::vector<float> det_vals(int64_t n, uint32_t seed) {
    std::vector<float> v(static_cast<size_t>(n));
    uint32_t s = 2166136261u ^ (seed * 16777619u);
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = static_cast<float>((s >> 8) & 0xFFFFu) / 32767.5f - 1.0f;
    }
    return v;
}

void expect_close(const std::vector<float>& got, const std::vector<double>& ref, const std::string& what) {
    ASSERT_EQ(got.size(), ref.size()) << what;
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_TRUE(std::isfinite(got[i])) << what << " [" << i << "] is not finite";
        EXPECT_NEAR(got[i], ref[i], kAtol + kRtol * std::fabs(ref[i])) << what << " [" << i << "]";
    }
}

// FP64 Adam / AdamW (optionally AMSGrad) with its own per-element step counter.
struct AdamRef {
    std::vector<double> w, m, v, vmax;
    int64_t t = 0;
    explicit AdamRef(const std::vector<float>& init)
        : w(init.begin(), init.end()), m(init.size(), 0.0), v(init.size(), 0.0), vmax(init.size(), 0.0) {}
    void step(const std::vector<float>& g, double lr, double b1, double b2, double eps, double wd,
              bool decoupled, bool amsgrad) {
        ++t;
        const double bc1 = 1.0 - std::pow(b1, static_cast<double>(t));
        const double bc2 = 1.0 - std::pow(b2, static_cast<double>(t));
        for (size_t i = 0; i < w.size(); ++i) {
            double gi = g[i];
            if (decoupled) w[i] *= (1.0 - lr * wd); else gi += wd * w[i];
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            double vv = v[i];
            if (amsgrad) { vmax[i] = std::max(vmax[i], v[i]); vv = vmax[i]; }
            w[i] -= lr / bc1 * m[i] / (std::sqrt(vv) / std::sqrt(bc2) + eps);
        }
    }
};

// Gradients for one step; a missing entry means "undefined gradient this step".
using GradPlan = std::vector<std::vector<std::pair<int, std::vector<float>>>>;

void apply_grads(const std::vector<nn::Parameter*>& ps, const std::vector<std::pair<int, std::vector<float>>>& gs) {
    for (auto* p : ps) p->set_grad(Tensor());
    for (auto& g : gs) ps[static_cast<size_t>(g.first)]->set_grad(make_vec(g.second));
}

// Runs an Adam-family optimizer (one param group) over a plan where the two
// parameters receive gradients at different steps, comparing each step to two
// independent FP64 references with their own step counters.
template <class Opt, class Opts>
void check_per_param_step(Opts opts, bool decoupled, int64_t n, const std::string& tag) {
    const double lr = opts.lr, b1 = opts.beta1, b2 = opts.beta2, eps = opts.eps, wd = opts.weight_decay;
    const bool ams = opts.amsgrad;
    std::vector<float> ip = n == 1 ? std::vector<float>{0.5f} : det_vals(n, 1);
    std::vector<float> iq = n == 1 ? std::vector<float>{-0.3f} : det_vals(n, 2);
    nn::Parameter p(make_vec(ip)), q(make_vec(iq));
    std::vector<nn::Parameter*> ps{&p, &q};
    Opt opt(ps, opts);
    AdamRef rp(ip), rq(iq);
    // step1: p only; step2: both; step3: q only; step4: both; step5: p only; step6: both
    GradPlan plan(6);
    for (int s = 0; s < 6; ++s) {
        const bool has_p = (s != 2), has_q = (s != 0 && s != 4);
        if (has_p) plan[s].push_back({0, n == 1 ? std::vector<float>{s == 0 ? 0.7f : -0.2f} : det_vals(n, 100 + s)});
        if (has_q) plan[s].push_back({1, n == 1 ? std::vector<float>{s == 1 ? 0.4f : 0.9f} : det_vals(n, 200 + s)});
    }
    for (int s = 0; s < 6; ++s) {
        apply_grads(ps, plan[s]);
        opt.step();
        for (auto& g : plan[s]) (g.first == 0 ? rp : rq).step(g.second, lr, b1, b2, eps, wd, decoupled, ams);
        expect_close(to_vec(p.data()), rp.w, tag + " p after step " + std::to_string(s + 1));
        expect_close(to_vec(q.data()), rq.w, tag + " q after step " + std::to_string(s + 1));
        auto* sp = opt.template get_state<AdamParamState>(&p);
        auto* sq = opt.template get_state<AdamParamState>(&q);
        ASSERT_NE(sp, nullptr);
        EXPECT_EQ(sp->step, rp.t) << tag;
        if (rq.t > 0) { ASSERT_NE(sq, nullptr); EXPECT_EQ(sq->step, rq.t) << tag; }
    }
}

// One factory per optimizer that accepts ParamGroups (weight_decay option given).
using GroupFactory = std::function<std::unique_ptr<Optimizer>(std::vector<ParamGroup>)>;

std::vector<std::pair<std::string, GroupFactory>> group_factories(double wd) {
    std::vector<std::pair<std::string, GroupFactory>> f;
    f.push_back({"SGD", [wd](std::vector<ParamGroup> g) {
        SGDOptions o(0.1); o.momentum = 0.9; o.weight_decay = wd;
        return std::unique_ptr<Optimizer>(new SGD(std::move(g), o)); }});
    f.push_back({"Adam", [wd](std::vector<ParamGroup> g) {
        AdamOptions o(0.05); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new Adam(std::move(g), o)); }});
    f.push_back({"AdamW", [wd](std::vector<ParamGroup> g) {
        AdamWOptions o(0.05); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new AdamW(std::move(g), o)); }});
    f.push_back({"RMSprop", [wd](std::vector<ParamGroup> g) {
        RMSpropOptions o(0.01); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new RMSprop(std::move(g), o)); }});
    f.push_back({"Adagrad", [wd](std::vector<ParamGroup> g) {
        AdagradOptions o(0.1); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new Adagrad(std::move(g), o)); }});
    f.push_back({"Adadelta", [wd](std::vector<ParamGroup> g) {
        AdadeltaOptions o(1.0); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new Adadelta(std::move(g), o)); }});
    f.push_back({"Adamax", [wd](std::vector<ParamGroup> g) {
        AdamaxOptions o(0.02); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new Adamax(std::move(g), o)); }});
    f.push_back({"ASGD", [wd](std::vector<ParamGroup> g) {
        ASGDOptions o(0.05); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new ASGD(std::move(g), o)); }});
    f.push_back({"NAdam", [wd](std::vector<ParamGroup> g) {
        NAdamOptions o(0.02); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new NAdam(std::move(g), o)); }});
    f.push_back({"RAdam", [wd](std::vector<ParamGroup> g) {
        RAdamOptions o(0.05); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new RAdam(std::move(g), o)); }});
    f.push_back({"Lion", [wd](std::vector<ParamGroup> g) {
        LionOptions o(0.01); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new Lion(std::move(g), o)); }});
    f.push_back({"SophiaG", [wd](std::vector<ParamGroup> g) {
        SophiaGOptions o(0.05); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new SophiaG(std::move(g), o)); }});
    f.push_back({"LAMB", [wd](std::vector<ParamGroup> g) {
        LAMBOptions o(0.01); o.weight_decay = wd; return std::unique_ptr<Optimizer>(new LAMB(std::move(g), o)); }});
    f.push_back({"Adafactor", [wd](std::vector<ParamGroup> g) {
        AdafactorOptions o; o.weight_decay = wd; return std::unique_ptr<Optimizer>(new Adafactor(std::move(g), o)); }});
    return f;
}

void drive(Optimizer& opt, const std::vector<nn::Parameter*>& ps, int steps, uint32_t seed) {
    for (int s = 0; s < steps; ++s) {
        for (size_t i = 0; i < ps.size(); ++i) {
            ps[i]->set_grad(make_vec(det_vals(ps[i]->numel(), seed + 100u * static_cast<uint32_t>(s) +
                                                               static_cast<uint32_t>(i))));
        }
        opt.step();
    }
}

}  // namespace a06

// R05 (task card A06): p, q in ONE group; grads step1 p only, step2 both, step3 q only
// (+3 more steps). Baseline passed the last packed parameter's step count to the fused
// CPU kernel for the whole group -> p after step 2: 0.340908 instead of 0.356027.
TEST(OptimizersA06, AdamPerParameterStepCountR05) {
    a06::check_per_param_step<Adam>(AdamOptions(0.1), false, 1, "Adam scalar");
    AdamOptions wd(0.1); wd.weight_decay = 0.05;
    a06::check_per_param_step<Adam>(wd, false, 1, "Adam wd scalar");
    AdamOptions ams(0.1); ams.amsgrad = true;
    a06::check_per_param_step<Adam>(ams, false, 1, "Adam amsgrad scalar");
    AdamWOptions w(0.1); w.weight_decay = 0.01;
    a06::check_per_param_step<AdamW>(w, true, 1, "AdamW scalar");
}

// Same pattern on 45-element tensors: fused AVX2 4x8 body + 8-wide tail + scalar tail.
TEST(OptimizersA06, AdamPerParameterStepCountR05Vector) {
    a06::check_per_param_step<Adam>(AdamOptions(0.05), false, 45, "Adam vec45");
    AdamOptions ams(0.05); ams.amsgrad = true; ams.weight_decay = 0.01;
    a06::check_per_param_step<Adam>(ams, false, 45, "Adam amsgrad+wd vec45");
    AdamWOptions w(0.05); w.weight_decay = 0.02;
    a06::check_per_param_step<AdamW>(w, true, 45, "AdamW vec45");
}

// A parameter appended to an existing group after 3 steps has step count 1 while the
// others have 4; every parameter must still use its own bias correction.
TEST(OptimizersA06, AdamParameterAppendedToGroupLater) {
    nn::Parameter p(a06::make_vec({0.5f})), q(a06::make_vec({-0.3f}));
    Adam opt(std::vector<nn::Parameter*>{&p}, AdamOptions(0.1));
    a06::AdamRef rp({0.5f}), rq({-0.3f});
    for (int s = 0; s < 3; ++s) {
        p.set_grad(a06::make_vec({0.7f}));
        opt.step();
        rp.step({0.7f}, 0.1, 0.9, 0.999, 1e-8, 0.0, false, false);
    }
    opt.param_groups()[0].params.push_back(&q);
    p.set_grad(a06::make_vec({0.7f}));
    q.set_grad(a06::make_vec({0.4f}));
    opt.step();
    rp.step({0.7f}, 0.1, 0.9, 0.999, 1e-8, 0.0, false, false);
    rq.step({0.4f}, 0.1, 0.9, 0.999, 1e-8, 0.0, false, false);
    a06::expect_close(a06::to_vec(p.data()), rp.w, "p (4th step)");
    a06::expect_close(a06::to_vec(q.data()), rq.w, "q (1st step)");
}

// ParamGroup contract (optimizer.h): lr is concrete and honored as-is, so lr = 0
// freezes the group even when options.lr > 0. Baseline: `group.lr > 0 ? group.lr
// : options.lr` in every optimizer -> the lr=0 group trained with options.lr.
// (Adafactor excluded: lr <= 0 documents its relative-step schedule.)
TEST(OptimizersA06, GroupLrZeroFreezesGroup) {
    for (auto& nf : a06::group_factories(0.1)) {
        if (nf.first == "Adafactor") continue;
        const auto init_f = a06::det_vals(9, 1), init_l = a06::det_vals(9, 2);
        nn::Parameter frozen(a06::make_vec(init_f)), live(a06::make_vec(init_l));
        std::vector<ParamGroup> groups;
        groups.emplace_back(std::vector<nn::Parameter*>{&frozen}, 0.0);
        groups.emplace_back(std::vector<nn::Parameter*>{&live}, 0.05);
        auto opt = nf.second(std::move(groups));
        a06::drive(*opt, {&frozen, &live}, 3, 7);
        EXPECT_EQ(a06::to_vec(frozen.data()), init_f) << nf.first << ": lr=0 group was updated";
        EXPECT_NE(a06::to_vec(live.data()), init_l) << nf.first << ": lr>0 group did not move";
    }
    // AdamKiller has no ParamGroup constructor; the default group's lr is public.
    const auto init = a06::det_vals(9, 3);
    nn::Parameter k(a06::make_vec(init));
    AdamKiller ak(std::vector<nn::Parameter*>{&k}, AdamKillerOptions(0.01));
    ak.param_groups()[0].lr = 0.0;
    a06::drive(ak, {&k}, 3, 9);
    EXPECT_EQ(a06::to_vec(k.data()), init) << "AdamKiller: lr=0 group was updated";
}

// ParamGroup weight_decay = 0 must mean "no weight decay" even when options carry a
// non-zero default (standard "no decay for biases / norms" group). Contract checked as
// an equivalence: {group wd = 0, options wd = 0.1} == {group wd unset, options wd = 0}.
// Baseline: `group.weight_decay > 0 ? ... : options.weight_decay` applied 0.1.
TEST(OptimizersA06, GroupWeightDecayZeroHonored) {
    auto with = a06::group_factories(0.1), without = a06::group_factories(0.0);
    for (size_t k = 0; k < with.size(); ++k) {
        const auto init = a06::det_vals(9, 4);
        nn::Parameter a(a06::make_vec(init)), b(a06::make_vec(init));
        std::vector<ParamGroup> ga, gb;
        ga.emplace_back(std::vector<nn::Parameter*>{&a}, 0.05);
        ga.back().weight_decay = 0.0;
        gb.emplace_back(std::vector<nn::Parameter*>{&b}, 0.05);
        auto oa = with[k].second(std::move(ga));
        auto ob = without[k].second(std::move(gb));
        a06::drive(*oa, {&a}, 4, 11);
        a06::drive(*ob, {&b}, 4, 11);
        EXPECT_EQ(a06::to_vec(a.data()), a06::to_vec(b.data())) << with[k].first << ": group wd=0 not honored";
    }
}

// A group that does not set weight_decay inherits options.weight_decay (unchanged
// behaviour; guards the sentinel default), and the decay really is applied.
TEST(OptimizersA06, GroupWeightDecayInheritedWhenUnset) {
    auto with = a06::group_factories(0.1), without = a06::group_factories(0.0);
    for (size_t k = 0; k < with.size(); ++k) {
        const auto init = a06::det_vals(9, 5);
        nn::Parameter a(a06::make_vec(init)), b(a06::make_vec(init)), c(a06::make_vec(init));
        std::vector<ParamGroup> ga, gb, gc;
        ga.emplace_back(std::vector<nn::Parameter*>{&a}, 0.05);            // unset -> options (0.1)
        gb.emplace_back(std::vector<nn::Parameter*>{&b}, 0.05);
        gb.back().weight_decay = 0.1;                                       // explicit 0.1
        gc.emplace_back(std::vector<nn::Parameter*>{&c}, 0.05);            // options wd = 0
        auto oa = with[k].second(std::move(ga));
        auto ob = without[k].second(std::move(gb));
        auto oc = without[k].second(std::move(gc));
        a06::drive(*oa, {&a}, 3, 13);
        a06::drive(*ob, {&b}, 3, 13);
        a06::drive(*oc, {&c}, 3, 13);
        EXPECT_EQ(a06::to_vec(a.data()), a06::to_vec(b.data())) << with[k].first;
        EXPECT_NE(a06::to_vec(a.data()), a06::to_vec(c.data())) << with[k].first << ": decay had no effect";
    }
}

// LBFGS must use the (single) group's lr so that set_lr()/LR schedulers act on it.
// Baseline used options_.lr, so set_lr(0) still moved the parameters.
TEST(OptimizersA06, LBFGSUsesGroupLearningRate) {
    const std::vector<float> init{1.0f, -2.0f, 0.5f};
    nn::Parameter x(a06::make_vec(init));
    LBFGS opt(std::vector<nn::Parameter*>{&x}, LBFGSOptions(1.0));
    opt.set_lr(0.0);
    auto closure = [&]() -> float {
        opt.zero_grad();
        const float* v = x.data().data_ptr<float>();
        float loss = 0.0f;
        std::vector<float> g(3);
        for (int i = 0; i < 3; ++i) { g[i] = 2.0f * v[i]; loss += v[i] * v[i]; }
        x.set_grad(a06::make_vec(g));
        return loss;
    };
    closure();  // gradient defined before the first step (independent of LBFGSFreshParameters)
    opt.step(closure);
    EXPECT_EQ(a06::to_vec(x.data()), init);
}

namespace a06 {

// FP64 SGD with momentum / dampening / Nesterov / L2 weight decay (documented algorithm,
// identical to torch.optim.SGD): v_1 = g_1, v_t = mu v_{t-1} + (1 - d) g_t.
struct SGDRef {
    std::vector<double> w, buf;
    bool has_buf = false;
    explicit SGDRef(const std::vector<float>& init) : w(init.begin(), init.end()), buf(init.size(), 0.0) {}
    void step(const std::vector<float>& g, double lr, double mu, double damp, double wd, bool nesterov) {
        for (size_t i = 0; i < w.size(); ++i) {
            double gi = g[i] + wd * w[i];
            double d = gi;
            if (mu != 0.0) {
                buf[i] = has_buf ? mu * buf[i] + (1.0 - damp) * gi : gi;
                d = nesterov ? gi + mu * buf[i] : buf[i];
            }
            w[i] -= lr * d;
        }
        if (mu != 0.0) has_buf = true;
    }
};

}  // namespace a06

// SGD with momentum, CPU float fused path: the first step must use v_1 = g_1.
// Baseline initialized the buffer with g and then applied the recurrence again on the
// same step (v_1 = (mu + 1 - d) g, i.e. 1.9x the step for mu = 0.9), for every
// momentum configuration (plain, dampening, Nesterov, weight decay).
TEST(OptimizersA06, SGDMomentumFirstStepMatchesAlgorithm) {
    struct Cfg { double mu, damp, wd; bool nesterov; const char* name; };
    const Cfg cfgs[] = {{0.9, 0.0, 0.0, false, "momentum"}, {0.9, 0.1, 0.0, false, "dampening"},
                        {0.9, 0.0, 0.0, true, "nesterov"}, {0.8, 0.0, 0.1, true, "nesterov+wd"},
                        {0.9, 0.0, 0.01, false, "momentum+wd"}};
    for (const auto& c : cfgs) {
        const auto init = a06::det_vals(45, 21);
        nn::Parameter p(a06::make_vec(init));
        SGDOptions o(0.05);
        o.momentum = c.mu; o.dampening = c.damp; o.weight_decay = c.wd; o.nesterov = c.nesterov;
        SGD opt(std::vector<nn::Parameter*>{&p}, o);
        a06::SGDRef ref(init);
        for (int s = 0; s < 5; ++s) {
            const auto g = a06::det_vals(45, 300 + static_cast<uint32_t>(s));
            p.set_grad(a06::make_vec(g));
            opt.step();
            ref.step(g, 0.05, c.mu, c.damp, c.wd, c.nesterov);
            a06::expect_close(a06::to_vec(p.data()), ref.w, std::string(c.name) + " step " + std::to_string(s + 1));
            auto* st = opt.get_state<SGDParamState>(&p);
            ASSERT_NE(st, nullptr);
            a06::expect_close(a06::to_vec(st->momentum_buffer), ref.buf, std::string(c.name) + " buffer");
        }
    }
}

// AdamW(amsgrad=true) must normalize by max(v_1..v_t) (torch.optim.AdamW semantics).
// Baseline routed amsgrad to a per-parameter path that ignored the flag entirely
// (max_exp_avg_sq stayed 0, update identical to plain AdamW). Gradients shrink after
// step 1 so that max(v) != v.
TEST(OptimizersA06, AdamWAmsgradUsesMaxSecondMoment) {
    const auto init = a06::det_vals(45, 31);
    nn::Parameter p(a06::make_vec(init));
    AdamWOptions o(0.05);
    o.weight_decay = 0.1;
    o.amsgrad = true;
    AdamW opt(std::vector<nn::Parameter*>{&p}, o);
    a06::AdamRef ref(init);
    for (int s = 0; s < 6; ++s) {
        auto g = a06::det_vals(45, 400 + static_cast<uint32_t>(s));
        const float scale = s == 0 ? 2.0f : 0.1f;
        for (auto& x : g) x *= scale;
        p.set_grad(a06::make_vec(g));
        opt.step();
        ref.step(g, 0.05, 0.9, 0.999, 1e-8, 0.1, /*decoupled=*/true, /*amsgrad=*/true);
        a06::expect_close(a06::to_vec(p.data()), ref.w, "AdamW amsgrad step " + std::to_string(s + 1));
        auto* st = opt.get_state<AdamParamState>(&p);
        ASSERT_NE(st, nullptr);
        ASSERT_TRUE(st->max_exp_avg_sq.defined());
        a06::expect_close(a06::to_vec(st->max_exp_avg_sq), ref.vmax, "max_exp_avg_sq");
    }
}

namespace a06 {

using ParamFactory = std::function<std::unique_ptr<Optimizer>(std::vector<nn::Parameter*>)>;

// Every step()-driven optimizer through its (params, options) constructor.
std::vector<std::pair<std::string, ParamFactory>> param_factories() {
    std::vector<std::pair<std::string, ParamFactory>> f;
    for (auto& g : group_factories(0.01)) {
        auto make_group = g.second;
        f.push_back({g.first, [make_group](std::vector<nn::Parameter*> ps) {
            std::vector<ParamGroup> groups;
            groups.emplace_back(std::move(ps), 0.05);
            return make_group(std::move(groups));
        }});
    }
    f.push_back({"AdamKiller", [](std::vector<nn::Parameter*> ps) {
        return std::unique_ptr<Optimizer>(new AdamKiller(std::move(ps), AdamKillerOptions(0.01))); }});
    return f;
}

Tensor make_double(const std::vector<float>& v) {
    return make_vec(v).to(c10::ScalarType::Double);
}

std::vector<double> to_dvec(const Tensor& t) {
    Tensor c = t.contiguous().to(c10::ScalarType::Double);
    const double* p = c.data_ptr<double>();
    return std::vector<double>(p, p + c.numel());
}

// logical [r, c] values held by a transposed (non-contiguous) view of a [c, r] buffer
Tensor make_transposed_view(const std::vector<float>& v, int64_t r, int64_t c) {
    Tensor store = at::zeros({c, r});
    float* p = store.mutable_data_ptr<float>();
    for (int64_t i = 0; i < r; ++i)
        for (int64_t j = 0; j < c; ++j) p[j * r + i] = v[static_cast<size_t>(i * c + j)];
    return store.t();
}

}  // namespace a06

// Float64 parameters (reachable via Module::double()) must be updated in FP64.
// Baseline: state was created as float32 and the fused / raw-pointer paths read the
// double buffers as float -> NaN or garbage in every optimizer except SGD.
// (1) Adam, AdamW, AdamW+AMSGrad, SGD+momentum against the FP64 closed form (1e-12).
TEST(OptimizersA06, DoubleParametersMatchFP64Reference) {
    const auto init = a06::det_vals(45, 41);
    {
        nn::Parameter p(a06::make_double(init));
        AdamOptions o(0.05); o.weight_decay = 0.01;
        Adam opt(std::vector<nn::Parameter*>{&p}, o);
        a06::AdamRef ref(init);
        for (int s = 0; s < 5; ++s) {
            const auto g = a06::det_vals(45, 500 + static_cast<uint32_t>(s));
            p.set_grad(a06::make_double(g));
            opt.step();
            ref.step(g, 0.05, 0.9, 0.999, 1e-8, 0.01, false, false);
        }
        const auto got = a06::to_dvec(p.data());
        for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], ref.w[i], 1e-12) << "Adam double [" << i << "]";
    }
    for (bool ams : {false, true}) {
        nn::Parameter p(a06::make_double(init));
        AdamWOptions o(0.05); o.weight_decay = 0.1; o.amsgrad = ams;
        AdamW opt(std::vector<nn::Parameter*>{&p}, o);
        a06::AdamRef ref(init);
        for (int s = 0; s < 5; ++s) {
            auto g = a06::det_vals(45, 600 + static_cast<uint32_t>(s));
            if (s > 0) for (auto& x : g) x *= 0.1f;
            p.set_grad(a06::make_double(g));
            opt.step();
            ref.step(g, 0.05, 0.9, 0.999, 1e-8, 0.1, true, ams);
        }
        const auto got = a06::to_dvec(p.data());
        for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], ref.w[i], 1e-12) << "AdamW double ams=" << ams;
    }
    {
        nn::Parameter p(a06::make_double(init));
        SGDOptions o(0.05); o.momentum = 0.9; o.weight_decay = 0.01;
        SGD opt(std::vector<nn::Parameter*>{&p}, o);
        a06::SGDRef ref(init);
        for (int s = 0; s < 5; ++s) {
            const auto g = a06::det_vals(45, 700 + static_cast<uint32_t>(s));
            p.set_grad(a06::make_double(g));
            opt.step();
            ref.step(g, 0.05, 0.9, 0.0, 0.01, false);
        }
        const auto got = a06::to_dvec(p.data());
        for (size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], ref.w[i], 1e-12) << "SGD double [" << i << "]";
    }
}

// (2) Every optimizer: a Float64 run either matches the Float32 run of the same inputs
// to float32 precision, or (float32-only optimizers) is rejected with an exception.
TEST(OptimizersA06, DoubleParametersAllOptimizers) {
    for (auto& nf : a06::param_factories()) {
        const auto init = a06::det_vals(12, 43);
        nn::Parameter pf(a06::make_vec(init)), pd(a06::make_double(init));
        auto of = nf.second({&pf});
        auto od = nf.second({&pd});
        bool rejected = false;
        for (int s = 0; s < 4 && !rejected; ++s) {
            const auto g = a06::det_vals(12, 800 + static_cast<uint32_t>(s));
            pf.set_grad(a06::make_vec(g));
            pd.set_grad(a06::make_double(g));
            of->step();
            try {
                od->step();
            } catch (const std::exception&) {
                rejected = true;
            }
        }
        if (rejected) {
            EXPECT_EQ(nf.first, "AdamKiller") << nf.first << " rejected float64 parameters";
            continue;
        }
        const auto f = a06::to_vec(pf.data());
        const auto d = a06::to_dvec(pd.data());
        for (size_t i = 0; i < f.size(); ++i) {
            ASSERT_TRUE(std::isfinite(d[i])) << nf.first << " float64 update is not finite";
            EXPECT_NEAR(d[i], f[i], 1e-5 + 1e-5 * std::fabs(f[i])) << nf.first << " [" << i << "]";
        }
    }
}

// Unsupported parameter dtypes must be rejected explicitly. Baseline Adam ran its fused
// float32 kernel over a Float16 buffer (heap-buffer-overflow under ASan; see
// audit logs baseline_asan_misc_half_adam.log).
TEST(OptimizersA06, UnsupportedParameterDtypeRejected) {
    for (auto& nf : a06::param_factories()) {
        nn::Parameter p(at::zeros({64}, at::TensorOptions().dtype(c10::ScalarType::Half)));
        p.set_grad(at::zeros({64}, at::TensorOptions().dtype(c10::ScalarType::Half)));
        auto opt = nf.second({&p});
        EXPECT_THROW(opt->step(), std::exception) << nf.first << " accepted a Float16 parameter";
    }
    nn::Parameter p(at::zeros({4}, at::TensorOptions().dtype(c10::ScalarType::Half)));
    p.set_grad(at::zeros({4}, at::TensorOptions().dtype(c10::ScalarType::Half)));
    LBFGS lbfgs(std::vector<nn::Parameter*>{&p}, LBFGSOptions(1.0));
    EXPECT_THROW(lbfgs.step([]() { return 0.0f; }), std::exception) << "LBFGS accepted a Float16 parameter";
}

// A gradient whose dtype or shape differs from its parameter must be rejected: the fused
// kernels index the gradient with the parameter's numel (baseline: silent reinterpretation
// of a float64 gradient / out-of-bounds read of a smaller gradient).
TEST(OptimizersA06, GradientDtypeOrShapeMismatchRejected) {
    for (auto& nf : a06::param_factories()) {
        {
            nn::Parameter p(a06::make_vec(a06::det_vals(16, 1)));
            p.set_grad(a06::make_double(a06::det_vals(16, 2)));
            auto opt = nf.second({&p});
            EXPECT_THROW(opt->step(), std::exception) << nf.first << ": float64 grad for float32 param";
        }
        {
            nn::Parameter p(a06::make_vec(a06::det_vals(16, 3)));
            p.set_grad(a06::make_vec(a06::det_vals(8, 4)));
            auto opt = nf.second({&p});
            EXPECT_THROW(opt->step(), std::exception) << nf.first << ": 8-element grad for 16-element param";
        }
    }
}

// Optimizer state loaded from another model (load_optimizer_state) must be rejected
// before any kernel indexes it. Baseline Adam ran a 4096-element step on 2048-element
// exp_avg / exp_avg_sq buffers (heap-buffer-overflow under ASan,
// baseline_asan_misc_state_mismatch.log).
TEST(OptimizersA06, MismatchedLoadedStateRejected) {
    const std::string path = ::testing::TempDir() + "a06_mismatched_state.ptor";
    for (auto& nf : a06::param_factories()) {
        {
            nn::Parameter small(at::ones({2048}));
            auto opt = nf.second({&small});
            small.set_grad(at::ones({2048}));
            opt->step();
            opt->save_optimizer_state(path);
        }
        nn::Parameter big(at::ones({4096}));
        auto opt = nf.second({&big});
        big.set_grad(at::ones({4096}));
        bool loaded_state = false;
        try {
            opt->load_optimizer_state(path);
            loaded_state = !opt->state_dict().param_states.empty();
        } catch (const std::exception&) {
            continue;  // rejected at load time: fine
        }
        if (!loaded_state) continue;  // nothing to mismatch (optimizer keeps no state)
        EXPECT_THROW(opt->step(), std::exception) << nf.first << " stepped with mismatched loaded state";
    }
    std::remove(path.c_str());
}

// A non-contiguous parameter (transposed view) and a non-contiguous gradient must be
// updated element-for-element like their contiguous copies. Baseline: fused kernels and
// several in-place ops walked the physical buffer, mixing elements (8 of 16 optimizers
// wrong for a transposed parameter, 9 of 16 for a transposed gradient, RMSprop -> NaN).
TEST(OptimizersA06, NonContiguousParameterAndGradient) {
    const int64_t r = 5, c = 9;
    for (auto& nf : a06::param_factories()) {
        for (int mode = 1; mode <= 2; ++mode) {
            const auto init = a06::det_vals(r * c, 51);
            nn::Parameter ref_p(a06::make_vec(init).reshape({r, c}).contiguous());
            nn::Parameter nc_p(mode == 1 ? a06::make_transposed_view(init, r, c)
                                         : a06::make_vec(init).reshape({r, c}).contiguous());
            ASSERT_EQ(nc_p.data().is_contiguous(), mode != 1);
            auto o_ref = nf.second({&ref_p});
            auto o_nc = nf.second({&nc_p});
            for (int s = 0; s < 3; ++s) {
                const auto g = a06::det_vals(r * c, 900 + static_cast<uint32_t>(s));
                ref_p.set_grad(a06::make_vec(g).reshape({r, c}).contiguous());
                nc_p.set_grad(mode == 2 ? a06::make_transposed_view(g, r, c)
                                        : a06::make_vec(g).reshape({r, c}).contiguous());
                o_ref->step();
                o_nc->step();
            }
            // Fused CPU kernels (contiguous) and the per-parameter tensor path
            // (non-contiguous) round differently: compare to float32 tolerance.
            const auto want = a06::to_vec(ref_p.data());
            a06::expect_close(a06::to_vec(nc_p.data()), std::vector<double>(want.begin(), want.end()),
                              nf.first + (mode == 1 ? ": transposed parameter" : ": transposed gradient"));
        }
    }
}

// EMA of float64 parameters: shadow = decay * shadow + (1 - decay) * w in FP64.
// Baseline read both buffers as float32 (garbage).
TEST(OptimizersA06, EMAFloat64Parameters) {
    nn::Parameter p(a06::make_double({1.0f, -2.0f, 0.5f}));
    EMA ema(std::vector<nn::Parameter*>{&p}, 0.5f);
    p.data().copy_(a06::make_double({3.0f, 0.0f, -0.5f}));
    ema.update();
    const auto sh = a06::to_dvec(ema.shadow().at(&p));
    const std::vector<double> expect{2.0, -1.0, 0.0};
    for (size_t i = 0; i < 3; ++i) EXPECT_NEAR(sh[i], expect[i], 1e-12) << i;
}

// E14: N continuous steps == K steps + save_optimizer_state -> new optimizer ->
// load_optimizer_state + (N - K) steps, for every optimizer. Baseline AdamKiller had
// no state serialization: the resumed run silently restarted m, v and the step count
// (|delta w| ~ 1e-2 right after the resume).
TEST(OptimizersA06, ResumeMatchesContinuousRun) {
    const std::string path = ::testing::TempDir() + "a06_resume.ptor";
    for (auto& nf : a06::param_factories()) {
        const auto init = a06::det_vals(33, 61);
        nn::Parameter pc(a06::make_vec(init)), pr(a06::make_vec(init));
        auto oc = nf.second({&pc});
        auto orr = nf.second({&pr});
        for (int s = 0; s < 6; ++s) {
            const auto g = a06::det_vals(33, 1000 + static_cast<uint32_t>(s));
            pc.set_grad(a06::make_vec(g));
            oc->step();
            pr.set_grad(a06::make_vec(g));
            orr->step();
            if (s == 2) {
                orr->save_optimizer_state(path);
                orr = nf.second({&pr});
                orr->load_optimizer_state(path);
            }
        }
        const auto want = a06::to_vec(pc.data());
        a06::expect_close(a06::to_vec(pr.data()), std::vector<double>(want.begin(), want.end()),
                          nf.first + " resumed after 3 steps");
    }
    std::remove(path.c_str());
}

// Each parameter must be updated exactly once per step(). Baseline: a parameter listed
// twice in a group, or two Parameter handles of one tensor (tied weights), were updated
// twice per step (SGD lr 0.1, grad 1: 1.0 -> 0.8 instead of 0.9); a parameter present in
// two groups was updated twice with both groups' hyperparameters.
TEST(OptimizersA06, DuplicateParametersUpdatedOnce) {
    {   // same handle twice in one group
        nn::Parameter p(a06::make_vec({1.0f}));
        SGD opt(std::vector<nn::Parameter*>{&p, &p}, SGDOptions(0.1));
        p.set_grad(a06::make_vec({1.0f}));
        opt.step();
        EXPECT_FLOAT_EQ(a06::to_vec(p.data())[0], 0.9f);
    }
    {   // two handles of one tensor (tied weights)
        Tensor shared = a06::make_vec({1.0f});
        nn::Parameter a(shared), b(shared);
        SGD opt(std::vector<nn::Parameter*>{&a, &b}, SGDOptions(0.1));
        a.set_grad(a06::make_vec({1.0f}));
        opt.step();
        EXPECT_FLOAT_EQ(a06::to_vec(a.data())[0], 0.9f);
    }
    {   // Adam: duplicate handle behaves exactly like a single occurrence
        nn::Parameter p1(a06::make_vec({0.5f, -0.25f})), p2(a06::make_vec({0.5f, -0.25f}));
        Adam dup(std::vector<nn::Parameter*>{&p1, &p1}, AdamOptions(0.1));
        Adam one(std::vector<nn::Parameter*>{&p2}, AdamOptions(0.1));
        for (int s = 0; s < 3; ++s) {
            p1.set_grad(a06::make_vec({0.3f, -0.7f}));
            p2.set_grad(a06::make_vec({0.3f, -0.7f}));
            dup.step();
            one.step();
        }
        EXPECT_EQ(a06::to_vec(p1.data()), a06::to_vec(p2.data()));
        ASSERT_NE(dup.get_state<AdamParamState>(&p1), nullptr);
        EXPECT_EQ(dup.get_state<AdamParamState>(&p1)->step, 3);
    }
    {   // one parameter in two groups: rejected (constructor and add_param_group)
        nn::Parameter p(a06::make_vec({1.0f})), q(a06::make_vec({2.0f}));
        std::vector<ParamGroup> groups;
        groups.emplace_back(std::vector<nn::Parameter*>{&p}, 0.1);
        groups.emplace_back(std::vector<nn::Parameter*>{&p, &q}, 0.01);
        EXPECT_THROW(Adam opt(groups, AdamOptions(0.1)), std::exception);
        Adam opt(std::vector<nn::Parameter*>{&p}, AdamOptions(0.1));
        EXPECT_THROW(opt.add_param_group(ParamGroup(std::vector<nn::Parameter*>{&q, &p}, 0.01)), std::exception);
        EXPECT_EQ(opt.param_groups().size(), 1u);
        opt.add_param_group(ParamGroup(std::vector<nn::Parameter*>{&q}, 0.01));
        EXPECT_EQ(opt.param_groups().size(), 2u);
    }
}

// LBFGS used exactly as documented (closure: zero_grad -> loss -> gradient) on a FRESH
// parameter must evaluate the closure and minimize. f(x) = 0.5 x^T A x - b^T x with SPD
// A; x* = A^{-1} b computed in FP64 (Gauss). Baseline gathered parameters with a gradient
// BEFORE calling the closure, found none, and returned 0.0 without ever calling it:
// training silently did nothing and reported loss 0.
TEST(OptimizersA06, LBFGSFreshParametersCallsClosureAndConverges) {
    const int N = 5;
    const double A[N][N] = {{4, 1, 0, 0, 0.5}, {1, 3, 0.5, 0, 0}, {0, 0.5, 2, 0.3, 0},
                            {0, 0, 0.3, 5, 1}, {0.5, 0, 0, 1, 6}};
    const double b[N] = {1, -2, 0.5, 3, -1};
    double M[N][N + 1];
    for (int i = 0; i < N; ++i) { for (int j = 0; j < N; ++j) M[i][j] = A[i][j]; M[i][N] = b[i]; }
    for (int c = 0; c < N; ++c)
        for (int r = c + 1; r < N; ++r) {
            const double f = M[r][c] / M[c][c];
            for (int k = c; k <= N; ++k) M[r][k] -= f * M[c][k];
        }
    double xs[N];
    for (int r = N - 1; r >= 0; --r) {
        double s = M[r][N];
        for (int k = r + 1; k < N; ++k) s -= M[r][k] * xs[k];
        xs[r] = s / M[r][r];
    }
    nn::Parameter x(a06::make_vec({0.25f, 0.5f, 0.75f, 1.0f, 1.25f}));
    ASSERT_FALSE(x.grad().defined());
    LBFGS opt(std::vector<nn::Parameter*>{&x}, LBFGSOptions(1.0));
    int calls = 0;
    auto closure = [&]() -> float {
        ++calls;
        opt.zero_grad();
        const auto v = a06::to_vec(x.data());
        std::vector<float> g(N);
        double loss = 0.0;
        for (int i = 0; i < N; ++i) {
            double ax = 0.0;
            for (int j = 0; j < N; ++j) ax += A[i][j] * v[j];
            g[i] = static_cast<float>(ax - b[i]);
            loss += 0.5 * v[i] * ax - b[i] * v[i];
        }
        x.set_grad(a06::make_vec(g));
        return static_cast<float>(loss);
    };
    // f(x*) = -0.5 b^T x* (FP64); PromeTorch's step() returns the loss at the end of the
    // step (torch.optim.LBFGS returns the loss at its start -- documented difference).
    double fstar = 0.0;
    for (int i = 0; i < N; ++i) fstar -= 0.5 * b[i] * xs[i];
    const float first = opt.step(closure);
    EXPECT_GT(calls, 0) << "closure never evaluated";
    EXPECT_NEAR(first, fstar, 1e-4) << "loss after the first LBFGS step";
    for (int s = 0; s < 4; ++s) opt.step(closure);
    const auto v = a06::to_vec(x.data());
    double err = 0.0;
    for (int i = 0; i < N; ++i) err += (v[i] - xs[i]) * (v[i] - xs[i]);
    EXPECT_LT(std::sqrt(err), 1e-4) << "LBFGS did not reach the minimizer";
}

// OneCycleLR (documented: linear warmup to max_lr, cosine annealing to
// min_lr = max_lr / div_factor / final_div_factor over total_steps). Steps past
// total_steps must keep min_lr: baseline continued the cosine (lr climbed back to
// 0.0495, 0.188, ... of max_lr) and with pct_start = 1 divided by zero (NaN).
TEST(OptimizersA06, OneCycleLRStaysAtMinAfterTotalSteps) {
    nn::Parameter p(a06::make_vec({0.0f}));
    SGD opt(std::vector<nn::Parameter*>{&p}, SGDOptions(0.1));
    OneCycleLR sched(opt, /*max_lr=*/1.0, /*total_steps=*/10, /*pct_start=*/0.3, 25.0, 1e4);
    const double min_lr = 1.0 / 25.0 / 1e4;
    for (int s = 1; s <= 15; ++s) {
        sched.step();
        if (s >= 10) EXPECT_NEAR(sched.get_last_lr(), min_lr, 1e-15) << "after step " << s;
    }
    SGD opt2(std::vector<nn::Parameter*>{&p}, SGDOptions(0.1));
    OneCycleLR all_warmup(opt2, 1.0, 10, /*pct_start=*/1.0, 25.0, 1e4);
    for (int s = 1; s <= 12; ++s) {
        all_warmup.step();
        EXPECT_TRUE(std::isfinite(all_warmup.get_last_lr())) << "pct_start=1, step " << s;
    }
}

// Step counters survive a checkpoint exactly, also beyond 2^24 where the previous 0-dim
// float32 encoding rounded (16777217 -> 16777216); a checkpoint written with the old
// float32 encoding still loads. Every optimizer that keeps a step counter (12 of 15).
TEST(OptimizersA06, StepCountSavedExactly) {
    const int64_t big = (int64_t(1) << 24) + 1;
    auto i64 = [](int64_t v) {
        Tensor t = at::zeros({}, at::TensorOptions().dtype(c10::ScalarType::Long));
        t.mutable_data_ptr<int64_t>()[0] = v;
        return t;
    };
    auto read_step = [](const Tensor& t) -> int64_t {
        Tensor c = t.contiguous();
        if (c.dtype() == c10::ScalarType::Long) return c.data_ptr<int64_t>()[0];
        if (c.dtype() == c10::ScalarType::Double) return static_cast<int64_t>(c.data_ptr<double>()[0]);
        return static_cast<int64_t>(c.data_ptr<float>()[0]);
    };
    const std::string path = ::testing::TempDir() + "a06_step_exact.ptor";
    int with_step = 0;
    for (auto& nf : a06::param_factories()) {
        nn::Parameter p(a06::make_vec(a06::det_vals(4, 71)));
        auto opt = nf.second({&p});
        p.set_grad(a06::make_vec(a06::det_vals(4, 72)));
        opt->step();
        OptimizerStateDict sd = opt->state_dict();
        if (sd.param_states.count("0") == 0 || sd.param_states["0"].count("step") == 0) continue;
        ++with_step;
        sd.param_states["0"]["step"] = i64(big);
        opt->load_state_dict(sd);
        opt->save_optimizer_state(path);
        nn::Parameter q(a06::make_vec(a06::det_vals(4, 71)));
        auto restored = nf.second({&q});
        restored->load_optimizer_state(path);
        EXPECT_EQ(read_step(restored->state_dict().param_states["0"]["step"]), big) << nf.first;
        // checkpoint written with the old 0-dim float32 encoding
        OptimizerStateDict legacy = opt->state_dict();
        Tensor f32 = at::zeros({});
        f32.mutable_data_ptr<float>()[0] = 12345.0f;
        legacy.param_states["0"]["step"] = f32;
        auto old = nf.second({&q});
        old->load_state_dict(legacy);
        EXPECT_EQ(read_step(old->state_dict().param_states["0"]["step"]), 12345) << nf.first;
    }
    EXPECT_EQ(with_step, 12);
    std::remove(path.c_str());
}
// Parameter / state validation is cached per parameter (dtype, device, sizes, strides and
// identity of the parameter tensor): it must be redone after load_state_dict and when the
// parameter tensor changes, also after steps have been taken with a valid state.
TEST(OptimizersA06, ValidationRedoneAfterLoadOrParameterChange) {
    for (auto& nf : a06::param_factories()) {
        {   // state of a 4-element parameter loaded into an 8-element one after two steps
            nn::Parameter p(a06::make_vec(a06::det_vals(8, 81)));
            auto opt = nf.second({&p});
            for (int s = 0; s < 2; ++s) {
                p.set_grad(a06::make_vec(a06::det_vals(8, 82 + static_cast<uint32_t>(s))));
                opt->step();
            }
            nn::Parameter small(a06::make_vec(a06::det_vals(4, 83)));
            auto other = nf.second({&small});
            small.set_grad(a06::make_vec(a06::det_vals(4, 84)));
            other->step();
            OptimizerStateDict sd = other->state_dict();
            if (sd.param_states.count("0") == 0) continue;   // no per-parameter buffers (e.g. plain SGD)
            opt->load_state_dict(sd);
            p.set_grad(a06::make_vec(a06::det_vals(8, 85)));
            EXPECT_THROW(opt->step(), std::exception) << nf.first << ": mismatched state loaded after steps";
        }
        {   // the parameter tensor is replaced by one of another shape after two steps
            nn::Parameter p(a06::make_vec(a06::det_vals(8, 86)));
            auto opt = nf.second({&p});
            for (int s = 0; s < 2; ++s) {
                p.set_grad(a06::make_vec(a06::det_vals(8, 87 + static_cast<uint32_t>(s))));
                opt->step();
            }
            if (opt->state_dict().param_states.count("0") == 0) continue;
            p.set_data(a06::make_vec(a06::det_vals(16, 89)));
            p.set_grad(a06::make_vec(a06::det_vals(16, 90)));
            EXPECT_THROW(opt->step(), std::exception) << nf.first << ": parameter replaced by another shape";
        }
    }
}
