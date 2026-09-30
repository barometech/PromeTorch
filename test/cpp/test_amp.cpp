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

#include "torch/amp/grad_scaler.h"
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
