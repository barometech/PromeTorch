// ============================================================================
// AMP regression tests: torch::amp::GradScaler, autocast state and the autocast
// cast path (to_autograd / ToBackward / Linear+Conv2d preamble), CPU only.
//
// References are independent host loops (FP64) or exact bit patterns; loss
// scales are powers of two, so scaled->unscaled gradients are bit-exact and
// trajectories are compared with EXPECT_EQ, not with a tolerance.
// Semantics mirror torch.amp.GradScaler (PyTorch 2.x): per-optimizer found_inf,
// update() backs off if any optimizer saw inf/nan, unscaled gradients are
// written back into param.grad, a second step() before update() is an error.
// ============================================================================

// First include on purpose: autocast_policy.h -> autocast.h must be self-contained.
#include "torch/amp/autocast_policy.h"
#include "torch/amp/amp.h"
#include "torch/nn/nn.h"
#include "torch/nn/modules/linear.h"
#include "torch/nn/modules/conv.h"
#include "torch/nn/utils/clip_grad.h"
#include "torch/optim/sgd.h"
#include "torch/optim/adam.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/engine.h"
#include "torch/csrc/autograd/functions/ToBackward.h"
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using at::Tensor;
using c10::ScalarType;
using torch::nn::Parameter;
using torch::amp::GradScaler;
using torch::amp::GradScalerOptions;

// Defined in test_amp_second_tu.cpp (a TU that includes grad_scaler.h first and
// alone, then amp.h, then nn.h — the include order that used to break).
double amp_second_tu_default_scale();
bool amp_second_tu_detects_inf();

namespace {

const float kInf = std::numeric_limits<float>::infinity();
const float kNaN = std::numeric_limits<float>::quiet_NaN();

Tensor vec_f(std::vector<float> v) {
    Tensor t = at::empty({(int64_t)v.size()}, at::TensorOptions().dtype(ScalarType::Float));
    for (size_t i = 0; i < v.size(); ++i) t.mutable_data_ptr<float>()[i] = v[i];
    return t;
}
Tensor vec_d(std::vector<double> v) {
    Tensor t = at::empty({(int64_t)v.size()}, at::TensorOptions().dtype(ScalarType::Double));
    for (size_t i = 0; i < v.size(); ++i) t.mutable_data_ptr<double>()[i] = v[i];
    return t;
}
Tensor mat_f(int64_t r, int64_t c, float base, float step = 1.0f) {
    Tensor t = at::empty({r, c}, at::TensorOptions().dtype(ScalarType::Float));
    for (int64_t i = 0; i < r * c; ++i) t.mutable_data_ptr<float>()[i] = base + step * float(i);
    return t;
}
float f(const Tensor& t, int64_t i) { return t.data_ptr<float>()[i]; }
uint32_t bits(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }
// strided 2-D read (independent of to()/contiguous())
template <typename T> double at2(const Tensor& t, int64_t i, int64_t j) {
    return (double)t.data_ptr<T>()[i * t.stride(0) + j * t.stride(1)];
}

GradScalerOptions opts(double init = 1024.0, int interval = 2) {
    GradScalerOptions o;
    o.init_scale = init;
    o.growth_interval = interval;
    return o;
}

} // namespace

// ============================================================================
// Header hygiene (E02 / R01): a second TU compiled and linked into this binary.
// ============================================================================

TEST(AmpHeaders, SecondTranslationUnitLinksAndWorks) {
    EXPECT_EQ(amp_second_tu_default_scale(), 65536.0);
    EXPECT_TRUE(amp_second_tu_detects_inf());
}

// ============================================================================
// GradScaler
// ============================================================================

TEST(AmpGradScaler, UnscaleWritesUnscaledGradBackIntoParameter) {
    Parameter p(vec_f({1.0f, 2.0f}));
    p.set_grad(vec_f({512.0f, 256.0f}));              // 1024 * {0.5, 0.25}
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts());
    s.unscale(opt);
    EXPECT_EQ(f(p.grad(), 0), 0.5f);
    EXPECT_EQ(f(p.grad(), 1), 0.25f);
    EXPECT_FALSE(s.found_inf());
    EXPECT_TRUE(s.step(opt));
    EXPECT_EQ(f(p.data(), 0), 0.5f);
    EXPECT_EQ(f(p.data(), 1), 1.75f);
}

TEST(AmpGradScaler, UnscaleDoesNotTouchAliasedGradientStorage) {
    // A gradient tensor that is also held elsewhere must not be modified in place.
    Tensor shared = vec_f({2048.0f});
    Parameter p(vec_f({0.0f}));
    p.set_grad(shared);
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts());
    s.unscale(opt);
    EXPECT_EQ(f(p.grad(), 0), 2.0f);
    EXPECT_EQ(f(shared, 0), 2048.0f);
}

TEST(AmpGradScaler, UnscaleThenClipSeesUnscaledNorm) {
    Parameter p(vec_f({0.0f, 0.0f}));
    p.set_grad(vec_f({3.0f * 1024.0f, 4.0f * 1024.0f}));    // true grad {3,4}, |g| = 5
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts());
    s.unscale(opt);
    float n = torch::nn::utils::clip_grad_norm_(std::vector<Parameter*>{&p}, 1.0f);
    EXPECT_NEAR(n, 5.0f, 1e-5f);
    ASSERT_TRUE(s.step(opt));
    EXPECT_NEAR(f(p.data(), 0), -0.6f, 1e-5f);
    EXPECT_NEAR(f(p.data(), 1), -0.8f, 1e-5f);
}

// R06: optimizer A sees inf, optimizer B is finite; every call order.
TEST(AmpGradScaler, TwoOptimizersUnscaleBothThenStep) {
    Parameter a(vec_f({1.0f})), b(vec_f({1.0f}));
    a.set_grad(vec_f({kInf}));
    b.set_grad(vec_f({1024.0f}));
    torch::optim::SGD optA({&a}, 1.0), optB({&b}, 1.0);
    GradScaler s(opts());
    s.unscale(optA);
    s.unscale(optB);
    EXPECT_TRUE(s.found_inf());
    EXPECT_FALSE(s.step(optA));
    EXPECT_TRUE(s.step(optB));
    EXPECT_EQ(bits(f(a.data(), 0)), bits(1.0f));   // A untouched
    EXPECT_EQ(f(b.data(), 0), 0.0f);               // B stepped with grad 1
    s.update();
    EXPECT_EQ(s.get_scale(), 512.0);
    EXPECT_FALSE(s.found_inf());
}

TEST(AmpGradScaler, TwoOptimizersStepInfFirst) {
    Parameter a(vec_f({1.0f})), b(vec_f({1.0f}));
    a.set_grad(vec_f({kNaN}));
    b.set_grad(vec_f({1024.0f}));
    torch::optim::SGD optA({&a}, 1.0), optB({&b}, 1.0);
    GradScaler s(opts());
    EXPECT_FALSE(s.step(optA));
    EXPECT_TRUE(s.step(optB));
    EXPECT_EQ(bits(f(a.data(), 0)), bits(1.0f));
    EXPECT_EQ(f(b.data(), 0), 0.0f);
    s.update();
    EXPECT_EQ(s.get_scale(), 512.0);
}

TEST(AmpGradScaler, TwoOptimizersStepInfLast) {
    Parameter a(vec_f({1.0f})), b(vec_f({1.0f}));
    a.set_grad(vec_f({-kInf}));
    b.set_grad(vec_f({1024.0f}));
    torch::optim::SGD optA({&a}, 1.0), optB({&b}, 1.0);
    GradScaler s(opts());
    EXPECT_TRUE(s.step(optB));
    EXPECT_FALSE(s.step(optA));
    EXPECT_EQ(bits(f(a.data(), 0)), bits(1.0f));
    EXPECT_EQ(f(b.data(), 0), 0.0f);
    s.update();
    EXPECT_EQ(s.get_scale(), 512.0);
}

TEST(AmpGradScaler, SecondStepBeforeUpdateThrowsAndDoesNotStepTwice) {
    Parameter p(vec_f({1.0f}));
    p.set_grad(vec_f({1024.0f}));
    torch::optim::SGD opt({&p}, 0.5);
    GradScaler s(opts());
    EXPECT_TRUE(s.step(opt));
    EXPECT_THROW(s.step(opt), std::runtime_error);
    EXPECT_EQ(f(p.data(), 0), 0.5f);
    s.update();
    p.set_grad(vec_f({1024.0f}));
    EXPECT_TRUE(s.step(opt));                  // allowed again after update()
    EXPECT_EQ(f(p.data(), 0), 0.0f);
}

TEST(AmpGradScaler, RepeatedUnscaleIsIdempotent) {
    Parameter p(vec_f({0.0f}));
    p.set_grad(vec_f({2048.0f}));
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts());
    s.unscale(opt);
    s.unscale(opt);
    EXPECT_EQ(f(p.grad(), 0), 2.0f);
}

TEST(AmpGradScaler, ParameterListedTwiceIsUnscaledOnce) {
    Parameter p(vec_f({0.0f}));
    p.set_grad(vec_f({2048.0f}));
    torch::optim::SGD opt({&p, &p}, 1.0);
    GradScaler s(opts());
    s.unscale(opt);
    EXPECT_EQ(f(p.grad(), 0), 2.0f);
}

TEST(AmpGradScaler, FiniteDoubleAboveFloatMaxIsNotInf) {
    Parameter p(vec_d({0.0}));
    p.set_grad(vec_d({1e39 * 1024.0}));
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts());
    s.unscale(opt);
    EXPECT_FALSE(s.found_inf());
    EXPECT_EQ(p.grad().dtype(), ScalarType::Double);
    EXPECT_EQ(p.grad().data_ptr<double>()[0], 1e39);   // exact: scale is a power of two
}

TEST(AmpGradScaler, HalfAndBFloat16GradientsOnCpu) {
    for (ScalarType dt : {ScalarType::Half, ScalarType::BFloat16}) {
        for (int with_inf = 0; with_inf < 2; ++with_inf) {
            SCOPED_TRACE(std::string(c10::toString(dt)) + (with_inf ? " with inf" : " finite"));
            Tensor g = at::empty({2}, at::TensorOptions().dtype(dt));
            const float second = with_inf ? kInf : 512.0f;
            if (dt == ScalarType::Half) {
                g.mutable_data_ptr<c10::Half>()[0] = c10::Half(1024.0f);
                g.mutable_data_ptr<c10::Half>()[1] = c10::Half(second);
            } else {
                g.mutable_data_ptr<c10::BFloat16>()[0] = c10::BFloat16(1024.0f);
                g.mutable_data_ptr<c10::BFloat16>()[1] = c10::BFloat16(second);
            }
            Parameter p(at::zeros({2}, at::TensorOptions().dtype(dt)));
            p.set_grad(g);
            torch::optim::SGD opt({&p}, 1.0);
            GradScaler s(opts());
            ASSERT_NO_THROW(s.unscale(opt));
            EXPECT_EQ(s.found_inf(), (bool)with_inf);
            Tensor u = p.grad();
            ASSERT_EQ(u.dtype(), dt);
            float u0 = dt == ScalarType::Half ? (float)u.data_ptr<c10::Half>()[0] : (float)u.data_ptr<c10::BFloat16>()[0];
            float u1 = dt == ScalarType::Half ? (float)u.data_ptr<c10::Half>()[1] : (float)u.data_ptr<c10::BFloat16>()[1];
            EXPECT_EQ(u0, 1.0f);
            if (with_inf) EXPECT_EQ(bits(u1) & 0x7f800000u, 0x7f800000u);
            else EXPECT_EQ(u1, 0.5f);
        }
    }
}

// Underflow: with scale 2^24 the unscaled Half gradients are Half subnormals
// (2^-24 == smallest subnormal). The multiply must happen in FP32 — an inverse
// scale materialised in Half (2^-24 and below) would flush them to zero.
TEST(AmpGradScaler, HalfGradientsUnscaleIntoSubnormalsWithoutUnderflow) {
    Tensor g = at::empty({3}, at::TensorOptions().dtype(ScalarType::Half));
    g.mutable_data_ptr<c10::Half>()[0] = c10::Half(1.0f);
    g.mutable_data_ptr<c10::Half>()[1] = c10::Half(3.0f);
    g.mutable_data_ptr<c10::Half>()[2] = c10::Half(1024.0f);
    Parameter p(at::zeros({3}, at::TensorOptions().dtype(ScalarType::Half)));
    p.set_grad(g);
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts(16777216.0));                          // 2^24
    s.unscale(opt);
    EXPECT_FALSE(s.found_inf());
    const c10::Half* u = p.grad().data_ptr<c10::Half>();
    EXPECT_EQ(u[0].x, 0x0001);                               // 2^-24
    EXPECT_EQ(u[1].x, 0x0003);                               // 3 * 2^-24
    EXPECT_EQ(u[2].x, 0x0400);                               // 2^-14: smallest normal
}

TEST(AmpGradScaler, UnsupportedGradientDtypeFailsBeforeModifyingAnything) {
    Parameter good(vec_f({0.0f}));
    good.set_grad(vec_f({2048.0f}));
    Parameter bad(vec_f({0.0f}));
    Tensor lg = at::zeros({1}, at::TensorOptions().dtype(ScalarType::Long));
    bad.set_grad(lg);
    torch::optim::SGD opt({&good, &bad}, 1.0);
    GradScaler s(opts());
    EXPECT_THROW(s.unscale(opt), std::runtime_error);
    EXPECT_EQ(f(good.grad(), 0), 2048.0f);      // untouched: no partial unscale
}

TEST(AmpGradScaler, UndefinedGradientIsSkipped) {
    Parameter p(vec_f({1.0f})), q(vec_f({1.0f}));
    p.set_grad(vec_f({1024.0f}));
    torch::optim::SGD opt({&p, &q}, 1.0);
    GradScaler s(opts());
    EXPECT_TRUE(s.step(opt));
    EXPECT_EQ(f(p.data(), 0), 0.0f);
    EXPECT_EQ(f(q.data(), 0), 1.0f);
    EXPECT_FALSE(q.grad().defined());
}

TEST(AmpGradScaler, GrowthAndBackoff) {
    Parameter p(vec_f({0.0f}));
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts(1024.0, 2));
    for (int it = 0; it < 2; ++it) { p.set_grad(vec_f({1.0f})); s.step(opt); s.update(); }
    EXPECT_EQ(s.get_scale(), 2048.0);
    EXPECT_EQ(s.state_dict().growth_tracker, 0);
    p.set_grad(vec_f({kInf}));
    EXPECT_FALSE(s.step(opt));
    s.update();
    EXPECT_EQ(s.get_scale(), 1024.0);
    EXPECT_EQ(s.state_dict().growth_tracker, 0);
}

TEST(AmpGradScaler, StateDictRestoreContinuesGrowthSchedule) {
    Parameter p(vec_f({0.0f}));
    torch::optim::SGD opt({&p}, 1.0);
    GradScaler s(opts(1024.0, 2));
    p.set_grad(vec_f({1.0f})); s.step(opt); s.update();          // tracker = 1
    GradScaler::State st = s.state_dict();
    EXPECT_EQ(st.scale, 1024.0);
    EXPECT_EQ(st.growth_tracker, 1);
    GradScaler r(opts(1.0, 2));
    r.load_state_dict(st);
    p.set_grad(vec_f({1.0f})); r.step(opt); r.update();
    EXPECT_EQ(r.get_scale(), 2048.0);
    EXPECT_THROW(r.load_state_dict(GradScaler::State(-1.0, 0)), std::runtime_error);
    EXPECT_THROW(r.load_state_dict(GradScaler::State(1.0, -3)), std::runtime_error);
}

TEST(AmpGradScaler, InvalidOptionsRejected) {
    auto make = [](double init, double g, double b, int iv) {
        GradScalerOptions o; o.init_scale = init; o.growth_factor = g; o.backoff_factor = b; o.growth_interval = iv;
        return GradScaler(o);
    };
    EXPECT_THROW(make(0.0, 2.0, 0.5, 10), std::runtime_error);
    EXPECT_THROW(make(-1.0, 2.0, 0.5, 10), std::runtime_error);
    EXPECT_THROW(make(std::numeric_limits<double>::infinity(), 2.0, 0.5, 10), std::runtime_error);
    EXPECT_THROW(make(1.0, 1.0, 0.5, 10), std::runtime_error);
    EXPECT_THROW(make(1.0, 2.0, 1.0, 10), std::runtime_error);
    EXPECT_THROW(make(1.0, 2.0, 0.0, 10), std::runtime_error);
    EXPECT_THROW(make(1.0, 2.0, 0.5, 0), std::runtime_error);
    EXPECT_NO_THROW(make(1.0, 2.0, 0.5, 1));
    GradScaler s;
    EXPECT_THROW(s.set_growth_factor(0.9), std::runtime_error);
    EXPECT_THROW(s.set_backoff_factor(1.5), std::runtime_error);
    EXPECT_THROW(s.set_growth_interval(-1), std::runtime_error);
    GradScalerOptions od; od.enabled = false; od.growth_factor = 0.1;   // not validated when disabled (PyTorch)
    EXPECT_NO_THROW(GradScaler{od});
}

TEST(AmpGradScaler, DisabledScalerIsPassThrough) {
    GradScalerOptions od; od.enabled = false;
    GradScaler d(od);
    Tensor loss = vec_f({3.0f});
    Tensor sl = d.scale(loss);
    EXPECT_EQ(sl.getIntrusivePtr().get(), loss.getIntrusivePtr().get());
    Parameter p(vec_f({0.0f}));
    p.set_grad(vec_f({kInf}));
    torch::optim::SGD opt({&p}, 1.0);
    d.unscale(opt);
    EXPECT_EQ(bits(f(p.grad(), 0)), bits(kInf));
    p.set_grad(vec_f({1.0f}));
    EXPECT_TRUE(d.step(opt));
    EXPECT_EQ(f(p.data(), 0), -1.0f);
    d.update();
    EXPECT_EQ(d.get_scale(), 65536.0);
}

TEST(AmpGradScaler, ScaleMultipliesAndKeepsAutogradGraph) {
    Parameter w(vec_f({2.0f, -3.0f}));
    Tensor x = vec_f({0.5f, 4.0f});
    GradScaler s(opts(256.0));
    Tensor loss = torch::autograd::sum_autograd(torch::autograd::mul_autograd(w.data(), x));  // 1 - 12 = -11
    Tensor sl = s.scale(loss);
    EXPECT_EQ(sl.dtype(), ScalarType::Float);
    EXPECT_EQ(sl.data_ptr<float>()[0], -11.0f * 256.0f);
    torch::autograd::tensor_backward(sl);
    ASSERT_TRUE(w.grad().defined());
    EXPECT_EQ(f(w.grad(), 0), 0.5f * 256.0f);
    EXPECT_EQ(f(w.grad(), 1), 4.0f * 256.0f);
    Tensor hl = at::empty({}, at::TensorOptions().dtype(ScalarType::Half));
    EXPECT_THROW(s.scale(hl), std::runtime_error);   // explicit, not an overflowing Half scale
}

// E12 / E14: end-to-end toy training with two optimizers, one injected overflow
// in optimizer A only, compared step by step with an unscaled FP32 reference run
// in which A's step is skipped at the same iteration. Then checkpoint/resume of
// weights + scaler state reproduces the continuous run bit-exactly.
namespace {
struct Toy {
    Parameter W1, W2;
    Toy() : W1(mat_f(3, 4, -0.5f, 0.07f)), W2(mat_f(1, 3, 0.3f, -0.11f)) {}
    Tensor loss(const Tensor& x) {
        using namespace torch::autograd;
        Tensor h = mm_autograd(x, t_autograd(W1.data()));     // [B,3]
        Tensor y = mm_autograd(h, t_autograd(W2.data()));     // [B,1]
        return sum_autograd(mul_autograd(y, y));
    }
};
Tensor toy_batch(int it) {
    Tensor x = at::empty({2, 4}, at::TensorOptions().dtype(ScalarType::Float));
    for (int i = 0; i < 8; ++i) x.mutable_data_ptr<float>()[i] = 0.25f * float((i * 7 + it * 3) % 11) - 1.0f;
    return x;
}
std::vector<float> snapshot(Toy& m) {
    std::vector<float> v;
    for (Parameter* p : {&m.W1, &m.W2})
        for (int64_t i = 0; i < p->data().numel(); ++i) v.push_back(p->data().data_ptr<float>()[i]);
    return v;
}
void load(Toy& m, const std::vector<float>& v) {
    size_t k = 0;
    for (Parameter* p : {&m.W1, &m.W2})
        for (int64_t i = 0; i < p->data().numel(); ++i) p->data().mutable_data_ptr<float>()[i] = v[k++];
}
} // namespace

TEST(AmpGradScaler, TwoOptimizerTrainingMatchesFp32ReferenceAndResumes) {
    const int kIters = 8, kInjectAt = 3, kCkpt = 5;
    Toy ref, amp, resumed;
    torch::optim::SGD refA({&ref.W1}, 0.05), refB({&ref.W2}, 0.05);
    torch::optim::SGD ampA({&amp.W1}, 0.05), ampB({&amp.W2}, 0.05);
    GradScaler scaler(opts(1024.0, 2));
    std::vector<float> ckpt_w; GradScaler::State ckpt_s;
    std::vector<std::vector<float>> amp_traj;
    std::vector<double> scales;

    for (int it = 0; it < kIters; ++it) {
        Tensor x = toy_batch(it);
        // reference: plain FP32
        refA.zero_grad(); refB.zero_grad();
        torch::autograd::tensor_backward(ref.loss(x));
        if (it != kInjectAt) refA.step();          // reference skips A exactly where AMP overflows
        refB.step();
        // AMP
        ampA.zero_grad(); ampB.zero_grad();
        torch::autograd::tensor_backward(scaler.scale(amp.loss(x)));
        if (it == kInjectAt) amp.W1.grad().mutable_data_ptr<float>()[5] = kInf;
        const bool sa = scaler.step(ampA), sb = scaler.step(ampB);
        EXPECT_EQ(sa, it != kInjectAt) << "iter " << it;
        EXPECT_TRUE(sb) << "iter " << it;
        scaler.update();
        scales.push_back(scaler.get_scale());
        amp_traj.push_back(snapshot(amp));
        const auto rs = snapshot(ref), as = amp_traj.back();
        for (size_t i = 0; i < rs.size(); ++i) {
            ASSERT_EQ(bits(rs[i]), bits(as[i])) << "iter " << it << " param elem " << i;
        }
        if (it == kCkpt) { ckpt_w = as; ckpt_s = scaler.state_dict(); }
    }
    // 1024 -> 2048 (it1) -> backoff 1024 (it3) -> 2048 (it5) -> 4096 (it7)
    const std::vector<double> expect_scales = {1024, 2048, 2048, 1024, 1024, 2048, 2048, 4096};
    EXPECT_EQ(scales, expect_scales);

    // Resume from the checkpoint taken after iteration kCkpt.
    load(resumed, ckpt_w);
    torch::optim::SGD resA({&resumed.W1}, 0.05), resB({&resumed.W2}, 0.05);
    GradScaler rs(opts(1.0, 2));
    rs.load_state_dict(ckpt_s);
    for (int it = kCkpt + 1; it < kIters; ++it) {
        Tensor x = toy_batch(it);
        resA.zero_grad(); resB.zero_grad();
        torch::autograd::tensor_backward(rs.scale(resumed.loss(x)));
        rs.step(resA); rs.step(resB); rs.update();
        EXPECT_EQ(rs.get_scale(), scales[it]);
        const auto s1 = snapshot(resumed);
        for (size_t i = 0; i < s1.size(); ++i) ASSERT_EQ(bits(s1[i]), bits(amp_traj[it][i])) << "resumed iter " << it;
    }
}

// ============================================================================
// Autocast state
// ============================================================================

TEST(AmpAutocast, GuardNestingThreadLocalAndExceptionRestore) {
    using namespace torch::amp;
    ASSERT_FALSE(is_autocast_enabled(c10::DeviceType::CPU));
    {
        AutocastGuard g1(ScalarType::BFloat16, true, c10::DeviceType::CPU);
        {
            AutocastGuard g2(ScalarType::Half, false, c10::DeviceType::CPU);
            EXPECT_FALSE(is_autocast_enabled(c10::DeviceType::CPU));
        }
        EXPECT_TRUE(is_autocast_enabled(c10::DeviceType::CPU));
        EXPECT_EQ(get_autocast_dtype(c10::DeviceType::CPU), ScalarType::BFloat16);
        EXPECT_FALSE(is_autocast_enabled(c10::DeviceType::CUDA));
        bool other = true;
        std::thread th([&] { other = is_autocast_enabled(c10::DeviceType::CPU); });
        th.join();
        EXPECT_FALSE(other);
    }
    try { AutocastGuard g(ScalarType::Half, true, c10::DeviceType::CPU); throw std::runtime_error("x"); }
    catch (const std::runtime_error&) {}
    EXPECT_FALSE(is_autocast_enabled(c10::DeviceType::CPU));
    EXPECT_EQ(get_autocast_dtype(c10::DeviceType::CPU), ScalarType::Half);
}

TEST(AmpAutocast, OtherDevicesReportDisabledInsteadOfThrowing) {
    using namespace torch::amp;
    for (auto dt : {c10::DeviceType::PrivateUse1, c10::DeviceType::MPS, c10::DeviceType::XLA}) {
        EXPECT_NO_THROW(EXPECT_FALSE(is_autocast_enabled(dt)));
    }
    // enabling autocast where it is not supported stays an explicit error
    EXPECT_ANY_THROW(AutocastGuard(ScalarType::Half, true, c10::DeviceType::PrivateUse1));
}

namespace {
struct HostBackedAllocator : c10::Allocator {
    static void del(void* p, void*) { std::free(p); }
    c10::DataPtr allocate(size_t n) override {
        return c10::DataPtr(std::malloc(n ? n : 1), nullptr, &del, c10::Device(c10::DeviceType::PrivateUse1, 0));
    }
    void raw_deallocate(void* p) override { std::free(p); }
    c10::DeleterFn raw_deleter() const override { return &del; }
};
} // namespace

TEST(AmpAutocast, LinearRunsOnPrivateUse1DeviceTensor) {
    // NMCard (PrivateUse1) keeps device memory in host RAM in emulator mode; a
    // host-backed allocator is enough to exercise the Linear preamble.
    static HostBackedAllocator alloc;
    if (!c10::AllocatorRegistry::get().hasAllocator(c10::DeviceType::PrivateUse1))
        c10::AllocatorRegistry::get().registerAllocator(c10::DeviceType::PrivateUse1, &alloc);
    torch::nn::Linear lin(3, 2, true);
    Tensor W = lin.get_parameter("weight")->data(), b = lin.get_parameter("bias")->data();
    for (int i = 0; i < 6; ++i) W.mutable_data_ptr<float>()[i] = 0.5f * i - 1.0f;
    b.mutable_data_ptr<float>()[0] = 0.25f; b.mutable_data_ptr<float>()[1] = -0.5f;
    Tensor x = at::empty({2, 3}, at::TensorOptions().dtype(ScalarType::Float)
                                     .device(c10::Device(c10::DeviceType::PrivateUse1, 0)));
    for (int i = 0; i < 6; ++i) x.mutable_data_ptr<float>()[i] = 1.0f + i;
    Tensor y;
    ASSERT_NO_THROW(y = lin.forward(x));
    for (int r = 0; r < 2; ++r) for (int o = 0; o < 2; ++o) {
        double ref = b.data_ptr<float>()[o];
        for (int k = 0; k < 3; ++k) ref += (double)x.data_ptr<float>()[r * 3 + k] * W.data_ptr<float>()[o * 3 + k];
        EXPECT_NEAR(y.data_ptr<float>()[r * 2 + o], ref, 1e-5);
    }
}

TEST(AmpAutocast, PromoteTypesFollowsPyTorch) {
    auto t = [](ScalarType dt) { return at::empty({1}, at::TensorOptions().dtype(dt)); };
    using torch::amp::promote_types;
    EXPECT_EQ(promote_types({t(ScalarType::Half), t(ScalarType::BFloat16)}), ScalarType::Float);
    EXPECT_EQ(promote_types({t(ScalarType::BFloat16), t(ScalarType::Half)}), ScalarType::Float);
    EXPECT_EQ(promote_types({t(ScalarType::Half), t(ScalarType::Half)}), ScalarType::Half);
    EXPECT_EQ(promote_types({t(ScalarType::BFloat16), t(ScalarType::Long)}), ScalarType::BFloat16);
    EXPECT_EQ(promote_types({t(ScalarType::Half), t(ScalarType::Float)}), ScalarType::Float);
    EXPECT_EQ(promote_types({t(ScalarType::Float), t(ScalarType::Double)}), ScalarType::Double);
}

TEST(AmpAutocast, AutocastSoftmaxComputesSoftmax) {
    Tensor x = mat_f(2, 3, 1.0f);     // rows {1,2,3}, {4,5,6}
    for (int64_t dim : {1, -1}) {
        Tensor s = torch::amp::autocast_softmax(x, dim);
        ASSERT_EQ(s.dtype(), ScalarType::Float);
        for (int r = 0; r < 2; ++r) {
            double z = 0; for (int k = 0; k < 3; ++k) z += std::exp(double(r * 3 + k + 1));
            for (int k = 0; k < 3; ++k)
                EXPECT_NEAR(s.data_ptr<float>()[r * 3 + k], std::exp(double(r * 3 + k + 1)) / z, 1e-6);
        }
    }
    Tensor s0 = torch::amp::autocast_softmax(x, 0);   // along rows
    for (int k = 0; k < 3; ++k) {
        double z = std::exp(double(k + 1)) + std::exp(double(k + 4));
        EXPECT_NEAR(s0.data_ptr<float>()[k], std::exp(double(k + 1)) / z, 1e-6);
        EXPECT_NEAR(s0.data_ptr<float>()[3 + k], std::exp(double(k + 4)) / z, 1e-6);
    }
    EXPECT_ANY_THROW(torch::amp::autocast_softmax(x, 2));
}

// Linear under autocast when the input ALREADY has the autocast dtype: the FP32
// weight/bias must be cast as well (before: weight left FP32, input buffer read
// as float -> garbage / OOB). Double is used because it is the only non-Float
// dtype with CPU kernels; the check is on forward values only (the Double
// backward chain has separate defects, owned by A03/A02).
TEST(AmpAutocast, LinearCastsWeightWhenInputAlreadyHasTargetDtype) {
    torch::nn::Linear lin(3, 2, true);
    Tensor W = lin.get_parameter("weight")->data(), b = lin.get_parameter("bias")->data();
    for (int i = 0; i < 6; ++i) W.mutable_data_ptr<float>()[i] = 0.5f * (i + 1) - 1.0f;
    b.mutable_data_ptr<float>()[0] = 0.25f; b.mutable_data_ptr<float>()[1] = -0.75f;
    Tensor x = at::empty({4, 3}, at::TensorOptions().dtype(ScalarType::Double));
    for (int i = 0; i < 12; ++i) x.mutable_data_ptr<double>()[i] = -5.0 + i;
    Tensor y;
    {
        torch::amp::AutocastGuard g(ScalarType::Double, true, c10::DeviceType::CPU);
        y = lin.forward(x);
    }
    ASSERT_EQ(y.dtype(), ScalarType::Double);
    for (int r = 0; r < 4; ++r) for (int o = 0; o < 2; ++o) {
        double ref = b.data_ptr<float>()[o];
        for (int k = 0; k < 3; ++k) ref += x.data_ptr<double>()[r * 3 + k] * (double)W.data_ptr<float>()[o * 3 + k];
        EXPECT_NEAR(at2<double>(y, r, o), ref, 1e-12) << r << "," << o;
    }
}

TEST(AmpAutocast, Conv2dCpuRefusesNonFloatInsteadOfGarbage) {
    torch::nn::Conv2d conv(1, 1, 1, 1, 0, 1, 1, /*bias=*/false);
    Tensor x = at::empty({1, 1, 2, 2}, at::TensorOptions().dtype(ScalarType::Float));
    for (int i = 0; i < 4; ++i) x.mutable_data_ptr<float>()[i] = 1.0f + i;
    {
        torch::amp::AutocastGuard g(ScalarType::Double, true, c10::DeviceType::CPU);
        EXPECT_THROW(conv.forward(x), std::runtime_error);
    }
    Tensor xd = at::empty({1, 1, 2, 2}, at::TensorOptions().dtype(ScalarType::Double));
    for (int i = 0; i < 4; ++i) xd.mutable_data_ptr<double>()[i] = 1.0 + i;
    EXPECT_THROW(conv.forward(xd), std::runtime_error);
    // Float path unchanged
    conv.get_parameter("weight")->data().mutable_data_ptr<float>()[0] = 2.0f;
    Tensor y = conv.forward(x);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(y.data_ptr<float>()[i], 2.0f * (1.0f + i));
}

// Lower-precision autocast on CPU, as in PyTorch: output in the autocast dtype, values within its
// rounding of the FP32 run, gradients of the FP32 parameters in FP32.
TEST(AmpAutocast, LowerPrecisionCpuAutocastMatchesFloat) {
    torch::nn::Linear lin(4, 2, true);
    torch::nn::Conv2d conv(1, 2, 2);
    Tensor x = mat_f(3, 4, 0.1f, 0.1f);
    Tensor im = x.reshape({1, 1, 3, 4});
    const Tensor yl = lin.forward(x), yc = conv.forward(im);
    EXPECT_EQ(yl.dtype(), ScalarType::Float);
    for (ScalarType dt : {ScalarType::Half, ScalarType::BFloat16}) {
        const double rel = dt == ScalarType::Half ? 1.0 / 256 : 1.0 / 32;   // a few ulps
        auto near = [&](const Tensor& got, const Tensor& want) {
            ASSERT_EQ(got.dtype(), dt);
            EXPECT_LE(got.to(ScalarType::Float).sub(want).abs().max().item().toDouble(),
                      rel * (1.0 + want.abs().max().item().toDouble()));
        };
        lin.zero_grad();
        Tensor y;
        {
            torch::amp::AutocastGuard g(dt, true, c10::DeviceType::CPU);
            y = lin.forward(x);
            near(y, yl);
            near(conv.forward(im), yc);
        }
        torch::autograd::tensor_backward(torch::autograd::sum_autograd(y));
        const Tensor gw = lin.get_parameter("weight")->grad();
        ASSERT_TRUE(gw.defined());
        ASSERT_EQ(gw.dtype(), ScalarType::Float);
        for (int c = 0; c < 4; ++c) {   // d(sum)/dW[r][c] = sum of column c
            double want = 0;
            for (int r = 0; r < 3; ++r) want += x.data_ptr<float>()[r * 4 + c];
            for (int r = 0; r < 2; ++r) EXPECT_NEAR(gw.data_ptr<float>()[r * 4 + c], want, rel * (1 + want));
        }
    }
    EXPECT_EQ(lin.forward(x).dtype(), ScalarType::Float);   // after the guards: plain FP32 again
}

// One dtype per matrix product: a silent Half x Float result would hide a missing cast.
TEST(AmpAutocast, MatrixProductsRejectMixedDtypes) {
    const Tensor f = mat_f(3, 3, 0.1f, 0.1f), h = f.to(ScalarType::Half);
    EXPECT_THROW(f.mm(h), std::runtime_error);
    EXPECT_THROW(h.mm(f), std::runtime_error);
    EXPECT_EQ(h.mm(h).dtype(), ScalarType::Half);
}

// amp.h module helpers iterate named_parameters() -> Parameter*; they used to
// fail to compile as soon as they were instantiated. The casts convert values;
// a cast module takes 16-bit input and refuses FP32 input, as in PyTorch.
TEST(AmpHelpers, ModuleCastHelpersConvertValuesAndBack) {
    for (ScalarType dt : {ScalarType::Half, ScalarType::BFloat16}) {
        torch::nn::Linear lin(3, 2, true);
        torch::amp::float32(lin);                          // Float params: no-op
        auto* w = lin.get_parameter("weight");
        const Tensor before = w->data().clone();
        if (dt == ScalarType::Half) torch::amp::half(lin); else torch::amp::bfloat16(lin);
        EXPECT_EQ(w->data().dtype(), dt);
        EXPECT_EQ(lin.get_parameter("bias")->data().dtype(), dt);
        EXPECT_TRUE(w->data().requires_grad());
        EXPECT_ANY_THROW(lin.forward(mat_f(4, 3, 0.1f, 0.1f)));
        EXPECT_EQ(lin.forward(mat_f(4, 3, 0.1f, 0.1f).to(dt)).dtype(), dt);

        torch::amp::float32(lin);
        ASSERT_EQ(w->data().dtype(), ScalarType::Float);
        const float rel = dt == ScalarType::Half ? 1.0f / 2048 : 1.0f / 256;   // half an ulp
        for (int64_t i = 0; i < before.numel(); ++i) {
            const float a = before.data_ptr<float>()[i];
            EXPECT_NEAR(w->data().data_ptr<float>()[i], a, std::fabs(a) * rel + 1e-7f) << i;
        }
        EXPECT_NO_THROW(lin.forward(mat_f(4, 3, 0.1f, 0.1f)));
    }
}

// ============================================================================
// Cast path: to_autograd / ToBackward with non-contiguous tensors
// ============================================================================

TEST(AmpCastPath, ToAutogradForwardOnTransposedView) {
    Tensor x = mat_f(2, 3, 1.0f);
    Tensor xt = x.t();
    Tensor c = torch::autograd::to_autograd(xt, ScalarType::Double);
    ASSERT_EQ(c.dtype(), ScalarType::Double);
    for (int64_t i = 0; i < 3; ++i) for (int64_t j = 0; j < 2; ++j)
        EXPECT_EQ(at2<double>(c, i, j), at2<float>(xt, i, j)) << i << "," << j;
}

TEST(AmpCastPath, ToBackwardCastsNonContiguousGradElementwise) {
    Tensor g = at::empty({3, 2}, at::TensorOptions().dtype(ScalarType::Double));
    for (int i = 0; i < 6; ++i) g.mutable_data_ptr<double>()[i] = 10.0 + i;
    Tensor gt = g.t();                          // [2,3], strides {1,2}
    torch::autograd::ToBackward node(ScalarType::Float);
    auto out = node.apply({gt});
    ASSERT_EQ(out.size(), 1u);
    ASSERT_EQ(out[0].dtype(), ScalarType::Float);
    for (int64_t i = 0; i < 2; ++i) for (int64_t j = 0; j < 3; ++j)
        EXPECT_EQ(at2<float>(out[0], i, j), at2<double>(gt, i, j)) << i << "," << j;
}

TEST(AmpCastPath, GradientThroughCastAndTransposeReachesLeafUnpermuted) {
    // Double leaf -> Float cast -> t() -> mul(W) -> sum: grad_x must be W^T.
    // TBackward hands a non-contiguous Float grad to ToBackward.
    Tensor x = at::empty({2, 3}, at::TensorOptions().dtype(ScalarType::Double));
    for (int i = 0; i < 6; ++i) x.mutable_data_ptr<double>()[i] = 1.0 + i;
    x.set_requires_grad(true);
    Tensor W = mat_f(3, 2, 10.0f);                  // [[10,11],[12,13],[14,15]]
    Tensor xf = torch::autograd::to_autograd(x, ScalarType::Float);
    Tensor loss = torch::autograd::sum_autograd(
        torch::autograd::mul_autograd(torch::autograd::t_autograd(xf), W));
    torch::autograd::tensor_backward(loss);
    Tensor g = x.grad();
    ASSERT_TRUE(g.defined());
    ASSERT_EQ(g.dtype(), ScalarType::Double);
    for (int64_t i = 0; i < 2; ++i) for (int64_t j = 0; j < 3; ++j)
        EXPECT_EQ(at2<double>(g, i, j), at2<float>(W, j, i)) << i << "," << j;
}
