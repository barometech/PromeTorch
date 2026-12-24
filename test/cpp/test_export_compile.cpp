// Compilers and exporters must either reproduce eager execution or throw:
// torch::jit, PromePile, the mobile executor, ONNX and MLIR export; plus
// load_state_dict() and NaN propagation, which the compiled paths rely on.
// The files written by the ONNX/MLIR exporters are executed by onnxruntime/IREE
// outside this suite; here their structure and the refusals are checked.
#include <gtest/gtest.h>

#include "torch/nn/nn.h"
#include "torch/csrc/autograd/autograd.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "torch/jit/compile.h"
#include "torch/jit/codegen_cpp.h"
#include "torch/compile/promepile.h"
#include "torch/mlir/export.h"
#include "torch/mobile/executor.h"
#include "torch/onnx/export.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>

using at::Tensor;
namespace nn = torch::nn;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

Tensor wave(std::vector<int64_t> shape, float phase = 0.3f) {
    Tensor t = at::empty(shape);
    for (int64_t i = 0; i < t.numel(); ++i)
        t.mutable_data_ptr<float>()[i] = 1.5f * std::sin(1.3f * static_cast<float>(i) + phase);
    return t;
}

std::shared_ptr<nn::Sequential> seq(std::initializer_list<nn::ModulePtr> mods) {
    auto s = std::make_shared<nn::Sequential>();
    for (auto& m : mods) s->push_back(m);
    float phase = 0.0f;
    for (auto* p : s->parameters()) p->data().copy_(wave(p->data().sizes().vec(), phase += 0.7f));
    s->eval();
    return s;
}

Tensor eager(nn::Module& m, const Tensor& x) {
    torch::autograd::NoGradGuard ng;
    return m.forward(x);
}

void expect_close(const Tensor& got0, const Tensor& want0, float tol = 1e-4f) {
    ASSERT_EQ(got0.sizes().vec(), want0.sizes().vec());
    Tensor got = got0.contiguous(), want = want0.contiguous();
    for (int64_t i = 0; i < got.numel(); ++i)
        ASSERT_NEAR(got.data_ptr<float>()[i], want.data_ptr<float>()[i], tol) << "at " << i;
}

std::string tmp(const char* name) { return ::testing::TempDir() + "pt_export_" + name; }

} // namespace

// ---------------------------------------------------------------- NaN, state

TEST(NanPropagation, ClampingOpsKeepNaN) {
    Tensor x = at::full({19}, at::Scalar(kNaN));   // SIMD body and scalar tail
    nn::Linear lin(19, 19);
    std::vector<Tensor> outs = {x.relu(), x.tanh(), x.sigmoid(), x.exp(), x.clamp(at::Scalar(-1.0), at::Scalar(1.0)),
                                nn::LeakyReLU(0.1).forward(x), nn::ReLU6().forward(x), nn::GELU("tanh").forward(x)};
    Tensor bias = at::zeros({19}), row = x.clone();
    at::native::hot::bias_relu_fused(row.mutable_data_ptr<float>(), bias.data_ptr<float>(), 1, 19);
    outs.push_back(row);
    for (size_t k = 0; k < outs.size(); ++k)
        for (int64_t i = 0; i < 19; ++i)
            EXPECT_TRUE(std::isnan(outs[k].data_ptr<float>()[i])) << "op " << k << " at " << i;
}

TEST(LoadStateDict, CopiesInPlaceAndIsAtomic) {
    nn::Linear a(3, 2), b(3, 2);
    const float* storage = b.get_parameter("weight")->data().data_ptr<float>();
    b.load_state_dict(a.state_dict());
    EXPECT_EQ(b.get_parameter("weight")->data().data_ptr<float>(), storage);
    expect_close(b.get_parameter("weight")->data(), a.get_parameter("weight")->data(), 0.0f);

    const Tensor before = b.get_parameter("bias")->data().clone();
    auto bad = a.state_dict();
    for (int64_t i = 0; i < 2; ++i) bad["bias"].mutable_data_ptr<float>()[i] += 1.0f;
    bad["weight"] = at::zeros({2, 4});                       // wrong shape
    EXPECT_THROW(b.load_state_dict(bad, /*strict=*/false), std::runtime_error);
    auto extra = a.state_dict();
    extra["surprise"] = at::zeros({1});
    EXPECT_THROW(b.load_state_dict(extra), std::runtime_error);
    auto missing = a.state_dict();
    missing.erase("weight");
    EXPECT_THROW(b.load_state_dict(missing), std::runtime_error);
    expect_close(b.get_parameter("bias")->data(), before, 0.0f);
    EXPECT_NO_THROW(b.load_state_dict(extra, false));
    EXPECT_NO_THROW(b.load_state_dict(missing, false));
}

// ---------------------------------------------------------------- jit

TEST(JitCompile, MatchesEagerAndKeepsEarlierResults) {
    auto fn = torch::jit::compile([](torch::jit::TracedTensor x) {
        return torch::jit::traced_relu(torch::jit::traced_add(torch::jit::traced_mul(x, 2.0f), 1.0f));
    }, wave({3, 5}));
    Tensor x1 = wave({3, 5}, 1.0f), x2 = wave({3, 5}, 2.0f);
    auto want = [](const Tensor& x) { return x.mul(at::Scalar(2.0f)).add(at::Scalar(1.0f)).relu(); };
    Tensor y1 = fn(x1), y2 = fn(x2);
    expect_close(y2, want(x2), 1e-6f);
    expect_close(y1, want(x1), 1e-6f);                        // not overwritten by the second call
    expect_close(fn(wave({5, 3}).t()), want(wave({5, 3}).t()), 1e-6f);
    Tensor nan = at::full({3, 5}, at::Scalar(kNaN));
    EXPECT_TRUE(std::isnan(fn(nan).data_ptr<float>()[7]));
}

TEST(JitCompile, BroadcastOperand) {
    Tensor b = wave({5}, 0.9f);
    auto fn = torch::jit::compile([b](torch::jit::TracedTensor x) {
        auto y = torch::jit::traced_add(torch::jit::traced_mul(x, 0.5f), torch::jit::traced_const(b));
        return torch::jit::traced_relu(y);
    }, wave({4, 5}));
    Tensor x = wave({4, 5}, 2.2f);
    expect_close(fn(x), x.mul(at::Scalar(0.5f)).add(b).relu(), 1e-6f);
}

TEST(JitCompile, RefusesWhatItCannotReplay) {
    using torch::jit::TracedTensor;
    auto twice = [](TracedTensor x) { return torch::jit::traced_mul(x, 2.0f); };
    auto fn = torch::jit::compile(twice, wave({2, 3}));
    EXPECT_ANY_THROW(fn(wave({3, 2})));
    EXPECT_ANY_THROW(fn(at::zeros({2, 3}, at::TensorOptions().dtype(c10::ScalarType::Double))));
    Tensor leaf = wave({2, 3});
    leaf.set_requires_grad(true);
    EXPECT_ANY_THROW(fn(leaf));
    { torch::autograd::NoGradGuard ng; EXPECT_NO_THROW(fn(leaf)); }

    // data-dependent branch: the trace of one input is wrong for another
    EXPECT_ANY_THROW(torch::jit::compile([](TracedTensor x) {
        return torch::jit::traced_mul(x, x.value.data_ptr<float>()[0] > 0 ? 2.0f : 3.0f);
    }, wave({2, 3})));
    // a throwing function leaves no recorder behind
    EXPECT_ANY_THROW(torch::jit::compile([](TracedTensor) -> TracedTensor { throw std::runtime_error("user"); },
                                         wave({2, 3})));
    EXPECT_EQ(torch::jit::current_recorder(), nullptr);
}

TEST(JitCodegen, ConstantsKeepTheirExactValue) {
    auto fn = torch::jit::compile([](torch::jit::TracedTensor x) {
        return torch::jit::traced_mul(torch::jit::traced_add(x, 0.0f), 1000001.0f);
    }, wave({1 << 17}));
    auto fn2 = torch::jit::compile([](torch::jit::TracedTensor x) {
        return torch::jit::traced_mul(torch::jit::traced_add(x, 0.0f), 1000002.0f);
    }, wave({1 << 17}));
    Tensor one = at::ones({1 << 17});
    EXPECT_EQ(fn(one).data_ptr<float>()[5], 1000001.0f);
    EXPECT_EQ(fn2(one).data_ptr<float>()[5], 1000002.0f);
}

// ---------------------------------------------------------------- PromePile

TEST(PromePile, MatchesEagerAcrossSupportedModules) {
    struct Case { std::shared_ptr<nn::Sequential> m; std::vector<int64_t> shape; };
    auto fused = std::make_shared<nn::Linear>(8, 6);
    fused->set_fused_relu(true);
    std::vector<Case> cases = {
        {seq({std::make_shared<nn::Linear>(8, 6), std::make_shared<nn::ReLU>(), std::make_shared<nn::Linear>(6, 3)}), {5, 8}},
        {seq({std::make_shared<nn::Linear>(8, 6, false), std::make_shared<nn::ReLU>()}), {5, 8}},
        {seq({fused, std::make_shared<nn::Tanh>()}), {5, 8}},
        {seq({std::make_shared<nn::Linear>(8, 6), std::make_shared<nn::GELU>(), std::make_shared<nn::SiLU>()}), {5, 8}},
        {seq({std::make_shared<nn::Linear>(8, 6), std::make_shared<nn::GELU>("tanh"), std::make_shared<nn::Sigmoid>()}), {5, 8}},
        {seq({std::make_shared<nn::Linear>(8, 6), std::make_shared<nn::BatchNorm1d>(6), std::make_shared<nn::ReLU>()}), {5, 8}},
        {seq({std::make_shared<nn::BatchNorm1d>(4)}), {2, 4, 3}},
        {seq({std::make_shared<nn::Linear>(8, 6), std::make_shared<nn::Softmax>(-1)}), {2, 3, 8}},
        {seq({std::make_shared<nn::Flatten>(), std::make_shared<nn::Dropout>(0.5), std::make_shared<nn::Linear>(12, 2)}), {2, 3, 4}},
        {seq({std::make_shared<nn::ReLU>()}), {3, 4}},
        {seq({std::make_shared<nn::Identity>()}), {3, 4}},
    };
    for (size_t k = 0; k < cases.size(); ++k) {
        SCOPED_TRACE(k);
        auto cf = torch::compile::promepile(*cases[k].m, wave(cases[k].shape));
        Tensor x = wave(cases[k].shape, 2.0f), keep = x.clone();
        expect_close(cf.run(x), eager(*cases[k].m, x));
        expect_close(x, keep, 0.0f);                          // in-place ops never touch the input
    }
}

TEST(PromePile, SeesWeightUpdates) {
    auto m = seq({std::make_shared<nn::Linear>(4, 3), std::make_shared<nn::BatchNorm1d>(3)});
    auto cf = torch::compile::promepile(*m, wave({2, 4}));
    for (auto* p : m->parameters()) p->set_data(p->data().mul(at::Scalar(1.5f)));
    Tensor x = wave({2, 4}, 1.1f);
    expect_close(cf.run(x), eager(*m, x));
}

TEST(PromePile, RefusesUnsupported) {
    using torch::compile::promepile;
    EXPECT_ANY_THROW(promepile(*seq({std::make_shared<nn::LeakyReLU>(0.1)}), wave({2, 4})));
    EXPECT_ANY_THROW(promepile(*seq({std::make_shared<nn::Softmax>(0)}), wave({2, 4})));
    auto bn = seq({std::make_shared<nn::BatchNorm1d>(4)});
    auto cf = promepile(*bn, wave({3, 4}));
    EXPECT_ANY_THROW(cf.run(wave({2, 4})));
    EXPECT_ANY_THROW(cf.run(at::zeros({3, 4}, at::TensorOptions().dtype(c10::ScalarType::Double))));
    bn->train();
    EXPECT_ANY_THROW(cf.run(wave({3, 4})));
    EXPECT_ANY_THROW(promepile(*bn, wave({3, 4})));
}

TEST(PromePileTrain, GradientsMatchAutograd) {
    auto m = seq({std::make_shared<nn::Linear>(4, 5), std::make_shared<nn::ReLU>(), std::make_shared<nn::Linear>(5, 3)});
    auto step = torch::compile::promepile_train(*m, 2, 4, 3);
    Tensor x = wave({2, 4}, 0.4f);
    std::vector<int64_t> y = {2, 0};
    const float loss = step.step(x.data_ptr<float>(), y.data(), *m);
    step.write_gradients();
    std::vector<Tensor> got;
    for (auto* p : m->parameters()) got.push_back(p->grad().clone());

    m->zero_grad();
    Tensor target = at::empty({2}, at::TensorOptions().dtype(c10::ScalarType::Long));
    for (int i = 0; i < 2; ++i) target.mutable_data_ptr<int64_t>()[i] = y[i];
    Tensor want = nn::CrossEntropyLoss().forward(m->forward(x), target);
    torch::autograd::backward({want});
    EXPECT_NEAR(loss, want.data_ptr<float>()[0], 1e-5f);
    auto params = m->parameters();
    for (size_t i = 0; i < params.size(); ++i) expect_close(got[i], params[i]->grad(), 1e-5f);

    y[0] = 3;
    EXPECT_ANY_THROW(step.step(x.data_ptr<float>(), y.data(), *m));
    EXPECT_ANY_THROW(torch::compile::promepile_train(
        *seq({std::make_shared<nn::Linear>(4, 5), std::make_shared<nn::Tanh>(), std::make_shared<nn::Linear>(5, 3)}), 2, 4, 3));
}

// ---------------------------------------------------------------- mobile

TEST(MobileExecutor, RoundTripMatchesEager) {
    auto fused = std::make_shared<nn::Linear>(4, 6);
    fused->set_fused_relu(true);
    using A2 = std::array<int64_t, 2>;
    struct Case { std::shared_ptr<nn::Sequential> m; std::vector<int64_t> shape; };
    std::vector<Case> cases = {
        {seq({fused, std::make_shared<nn::Dropout>(0.5), std::make_shared<nn::Softmax>(-1)}), {3, 4}},
        {seq({std::make_shared<nn::Linear>(4, 2)}), {2, 3, 4}},
        {seq({std::make_shared<nn::Conv2d>(2, 4, 3, 1, 1), std::make_shared<nn::BatchNorm2d>(4), std::make_shared<nn::ReLU>(),
              std::make_shared<nn::MaxPool2d>(A2{2, 3}, A2{2, 1}, A2{1, 1}, A2{1, 1}, true),
              std::make_shared<nn::Flatten>(2, 3)}), {2, 2, 5, 6}},
    };
    const std::string path = tmp("model.ptmb");
    for (size_t k = 0; k < cases.size(); ++k) {
        SCOPED_TRACE(k);
        Tensor x = wave(cases[k].shape);
        ASSERT_TRUE(torch::mobile::export_model(*cases[k].m, x, path));
        torch::mobile::MobileExecutor ex;
        ASSERT_TRUE(ex.load(path));
        expect_close(ex.forward(x), eager(*cases[k].m, x));
    }
    std::remove(path.c_str());
}

TEST(MobileExecutor, RejectsDamagedFilesAndMisuse) {
    torch::mobile::MobileExecutor ex;
    EXPECT_ANY_THROW(ex.forward(wave({1, 4})));               // nothing loaded
    auto m = seq({std::make_shared<nn::Conv2d>(1, 2, 3), std::make_shared<nn::Flatten>(), std::make_shared<nn::Linear>(8, 2)});
    const std::string path = tmp("damaged.ptmb");
    Tensor x = wave({1, 1, 4, 4});
    ASSERT_TRUE(torch::mobile::export_model(*m, x, path));
    std::string bytes;
    { std::ifstream f(path, std::ios::binary); bytes.assign(std::istreambuf_iterator<char>(f), {}); }
    ASSERT_TRUE(ex.load(path));
    auto rewrite = [&](const std::string& s) { std::ofstream(path, std::ios::binary) << s; };
    for (size_t n = 8; n < bytes.size(); n += 5) {            // every truncation throws
        rewrite(bytes.substr(0, n));
        EXPECT_ANY_THROW(ex.load(path)) << n;
    }
    for (size_t off = 8; off + 4 <= bytes.size(); off += 4) { // hostile integers never crash
        for (int32_t v : {-1, 0, 0x7fffffff}) {
            std::string s = bytes;
            std::memcpy(&s[off], &v, 4);
            rewrite(s);
            torch::mobile::MobileExecutor other;
            try { if (other.load(path)) other.forward(x); } catch (const std::exception&) {}
        }
    }
    expect_close(ex.forward(x), eager(*m, x));                // failed loads kept the old model
    std::remove(path.c_str());

    EXPECT_ANY_THROW(torch::mobile::export_model(
        *seq({std::make_shared<nn::BatchNorm2d>(2, 1e-5, 0.1, true, false)}), wave({1, 2, 3, 3}), path));
}

// ---------------------------------------------------------------- ONNX / MLIR

TEST(OnnxExport, StructureAndRefusals) {
    const std::string path = tmp("m.onnx");
    auto nodes = [&](nn::Module& m, const Tensor& x) {
        EXPECT_TRUE(torch::onnx::export_model(m, x, path, "input", "output"));
        std::ifstream f(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), {});
    };
    EXPECT_NE(nodes(*seq({std::make_shared<nn::Flatten>(2, 3)}), wave({2, 3, 4, 5})).find("Reshape"), std::string::npos);
    EXPECT_NE(nodes(*seq({std::make_shared<nn::Linear>(4, 2)}), wave({2, 3, 4})).find("MatMul"), std::string::npos);
    auto fused = std::make_shared<nn::Linear>(4, 2);
    fused->set_fused_relu(true);
    EXPECT_NE(nodes(*seq({fused}), wave({3, 4})).find("Relu"), std::string::npos);
    bool ok = true;
    try { ok = torch::onnx::export_model(*seq({std::make_shared<nn::BatchNorm2d>(2, 1e-5, 0.1, true, false)}),
                                         wave({1, 2, 3, 3}), path, "input", "output"); }
    catch (const std::exception&) { ok = false; }
    EXPECT_FALSE(ok);
    std::remove(path.c_str());
}

TEST(MlirExport, EmbedsWeightsAndRefusesUnsupported) {
    using torch::mlir::export_mlir;
    auto big = seq({std::make_shared<nn::Linear>(80, 80)});   // above the old inline limit
    std::string text = export_mlir(*big, {2, 80});
    EXPECT_GT(text.size(), size_t(80 * 80 * 8));
    EXPECT_EQ(text.find("externally"), std::string::npos);
    EXPECT_NE(export_mlir(*seq({std::make_shared<nn::Conv2d>(2, 4, 3, 1, 1)}), {1, 2, 5, 5}).find("tensor.pad"), std::string::npos);
    EXPECT_ANY_THROW(export_mlir(*seq({std::make_shared<nn::LeakyReLU>(0.1)}), {2, 4}));
    EXPECT_ANY_THROW(export_mlir(*seq({std::make_shared<nn::BatchNorm2d>(2)}), {2, 2}));
    EXPECT_ANY_THROW(export_mlir(*big, {2, 80}, tmp("no_such_dir") + "/x.mlir"));
}
