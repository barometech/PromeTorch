#include <gtest/gtest.h>
#include "aten/src/ATen/ATen.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace at;
using namespace torch;

// ============================================================================
// Scalar (0-dim) Tensor Tests
// ============================================================================

TEST(EdgeCases, ScalarTensorCreation) {
    Tensor s = scalar_tensor(Scalar(3.14));
    EXPECT_EQ(s.dim(), 0);
    EXPECT_EQ(s.numel(), 1);
    EXPECT_NEAR(s.item<float>(), 3.14f, 1e-5);
}

TEST(EdgeCases, ScalarArithmetic) {
    Tensor a = scalar_tensor(Scalar(2.0));
    Tensor b = scalar_tensor(Scalar(3.0));
    Tensor c = a + b;
    EXPECT_EQ(c.dim(), 0);
    EXPECT_NEAR(c.item<float>(), 5.0f, 1e-5);
}

TEST(EdgeCases, ScalarReduction) {
    Tensor s = scalar_tensor(Scalar(7.0));
    Tensor r = s.sum();
    EXPECT_EQ(r.dim(), 0);
    EXPECT_NEAR(r.item<float>(), 7.0f, 1e-5);
}

TEST(EdgeCases, ScalarUnary) {
    Tensor s = scalar_tensor(Scalar(4.0));
    Tensor r = at::native::sqrt(s);
    EXPECT_EQ(r.dim(), 0);
    EXPECT_NEAR(r.item<float>(), 2.0f, 1e-5);
}

// ============================================================================
// Single Element Tensor Tests
// ============================================================================

TEST(EdgeCases, SingleElementView) {
    Tensor t = tensor({42.0f});
    Tensor v = t.view({1, 1});
    EXPECT_EQ(v.dim(), 2);
    EXPECT_EQ(v.size(0), 1);
    EXPECT_EQ(v.size(1), 1);
    EXPECT_NEAR(v.data_ptr<float>()[0], 42.0f, 1e-5);
}

TEST(EdgeCases, SingleElementMm) {
    Tensor a = tensor({{2.0f}});
    Tensor b = tensor({{3.0f}});
    Tensor c = at::native::mm(a, b);
    EXPECT_NEAR(c.data_ptr<float>()[0], 6.0f, 1e-5);
}

// ============================================================================
// Non-contiguous Tensor Tests
// ============================================================================

TEST(EdgeCases, TransposeIsNonContiguous) {
    Tensor t = tensor({{1.0f, 2.0f}, {3.0f, 4.0f}});
    Tensor tt = t.t();
    // Transpose creates a view, not a copy
    EXPECT_FALSE(tt.is_contiguous());
    // Making contiguous should fix it
    Tensor tc = tt.contiguous();
    EXPECT_TRUE(tc.is_contiguous());
    EXPECT_NEAR(tc.data_ptr<float>()[0], 1.0f, 1e-5);
    EXPECT_NEAR(tc.data_ptr<float>()[1], 3.0f, 1e-5);
    EXPECT_NEAR(tc.data_ptr<float>()[2], 2.0f, 1e-5);
    EXPECT_NEAR(tc.data_ptr<float>()[3], 4.0f, 1e-5);
}

TEST(EdgeCases, NonContiguousMm) {
    // mm on transposed tensors should work correctly
    Tensor a = tensor({{1.0f, 2.0f}, {3.0f, 4.0f}});
    Tensor b = tensor({{5.0f, 6.0f}, {7.0f, 8.0f}});
    // a.t() is non-contiguous
    Tensor c = at::native::mm(a.t(), b);
    EXPECT_EQ(c.size(0), 2);
    EXPECT_EQ(c.size(1), 2);
    // a.t() = [[1,3],[2,4]], b = [[5,6],[7,8]]
    // c[0,0] = 1*5 + 3*7 = 26
    EXPECT_NEAR(c.data_ptr<float>()[0], 26.0f, 1e-5);
}

TEST(EdgeCases, NonContiguousUnary) {
    Tensor t = tensor({{1.0f, 2.0f}, {3.0f, 4.0f}});
    Tensor s = t.select(1, 0); // column 0: {1, 3} -- non-contiguous
    Tensor r = at::native::exp(s);
    EXPECT_EQ(r.numel(), 2);
    EXPECT_NEAR(r.data_ptr<float>()[0], std::exp(1.0f), 1e-5);
    EXPECT_NEAR(r.data_ptr<float>()[1], std::exp(3.0f), 1e-5);
}

TEST(EdgeCases, NarrowIsView) {
    Tensor t = tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
    Tensor n = t.narrow(0, 1, 3); // {2, 3, 4}
    EXPECT_EQ(n.numel(), 3);
    EXPECT_NEAR(n.data_ptr<float>()[0], 2.0f, 1e-5);
    // Shares storage
    EXPECT_EQ(n.storage_offset(), 1);
}

// ============================================================================
// Broadcasting Edge Cases
// ============================================================================

TEST(EdgeCases, BroadcastScalarToTensor) {
    Tensor t = tensor({1.0f, 2.0f, 3.0f});
    Tensor s = scalar_tensor(Scalar(10.0));
    Tensor r = t + s;
    EXPECT_EQ(r.numel(), 3);
    EXPECT_NEAR(r.data_ptr<float>()[0], 11.0f, 1e-5);
    EXPECT_NEAR(r.data_ptr<float>()[2], 13.0f, 1e-5);
}

TEST(EdgeCases, BroadcastDifferentDims) {
    Tensor a = tensor({{1.0f}, {2.0f}, {3.0f}}); // [3,1]
    Tensor b = tensor({10.0f, 20.0f});            // [2]
    Tensor c = a + b;                              // [3,2]
    EXPECT_EQ(c.size(0), 3);
    EXPECT_EQ(c.size(1), 2);
    EXPECT_NEAR(c.data_ptr<float>()[0], 11.0f, 1e-5); // 1+10
    EXPECT_NEAR(c.data_ptr<float>()[1], 21.0f, 1e-5); // 1+20
}

// ============================================================================
// Dtype Promotion Tests
// ============================================================================

TEST(EdgeCases, FloatPlusDouble) {
    Tensor a = tensor({1.0f, 2.0f}); // float
    Tensor b = at::tensor({3.0, 4.0}, TensorOptions().dtype(c10::ScalarType::Double));
    // Result should be Double (higher precision)
    Tensor c = a.to(c10::ScalarType::Double) + b;
    EXPECT_EQ(c.dtype(), c10::ScalarType::Double);
    EXPECT_NEAR(c.data_ptr<double>()[0], 4.0, 1e-10);
}

TEST(EdgeCases, IntToFloat) {
    Tensor a = at::tensor({1, 2, 3}, TensorOptions().dtype(c10::ScalarType::Long));
    Tensor b = a.to(c10::ScalarType::Float);
    EXPECT_EQ(b.dtype(), c10::ScalarType::Float);
    EXPECT_NEAR(b.data_ptr<float>()[0], 1.0f, 1e-5);
    EXPECT_NEAR(b.data_ptr<float>()[2], 3.0f, 1e-5);
}

// ============================================================================
// Large Tensor Stress Tests
// ============================================================================

TEST(EdgeCases, LargeTensorSum) {
    Tensor t = ones({1000, 1000});
    Tensor s = t.sum();
    EXPECT_NEAR(s.item<float>(), 1000000.0f, 1.0f);
}

TEST(EdgeCases, LargeTensorMean) {
    Tensor t = full({500, 500}, Scalar(3.0));
    Tensor m = t.mean();
    EXPECT_NEAR(m.item<float>(), 3.0f, 1e-4);
}

// ============================================================================
// Copy and Clone Edge Cases
// ============================================================================

TEST(EdgeCases, CloneIndependence) {
    Tensor a = tensor({1.0f, 2.0f, 3.0f});
    Tensor b = a.clone();
    b.mutable_data_ptr<float>()[0] = 99.0f;
    // a should be unchanged
    EXPECT_NEAR(a.data_ptr<float>()[0], 1.0f, 1e-5);
    EXPECT_NEAR(b.data_ptr<float>()[0], 99.0f, 1e-5);
}

TEST(EdgeCases, DetachStopsGrad) {
    Tensor a = tensor({1.0f, 2.0f}).set_requires_grad(true);
    Tensor b = a.detach();
    EXPECT_FALSE(b.requires_grad());
}

TEST(EdgeCases, FillAndZero) {
    Tensor t = empty({5});
    t.fill_(Scalar(7.0));
    for (int i = 0; i < 5; ++i) {
        EXPECT_NEAR(t.data_ptr<float>()[i], 7.0f, 1e-5);
    }
    t.zero_();
    for (int i = 0; i < 5; ++i) {
        EXPECT_NEAR(t.data_ptr<float>()[i], 0.0f, 1e-5);
    }
}

// ============================================================================
// Repeat and Expand Edge Cases
// ============================================================================

TEST(EdgeCases, ExpandDoesNotCopy) {
    Tensor t = tensor({1.0f, 2.0f, 3.0f}).unsqueeze(0); // [1, 3]
    Tensor e = t.expand({4, 3}); // [4, 3]
    EXPECT_EQ(e.size(0), 4);
    EXPECT_EQ(e.size(1), 3);
    // All rows should be the same
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(e.data_ptr<float>()[0], 1.0f, 1e-5); // stride[0]=0 for expanded dim
    }
}

TEST(EdgeCases, RepeatCopies) {
    Tensor t = tensor({1.0f, 2.0f}); // [2]
    Tensor r = t.repeat({3}); // [6]
    EXPECT_EQ(r.numel(), 6);
    EXPECT_NEAR(r.data_ptr<float>()[0], 1.0f, 1e-5);
    EXPECT_NEAR(r.data_ptr<float>()[1], 2.0f, 1e-5);
    EXPECT_NEAR(r.data_ptr<float>()[2], 1.0f, 1e-5);
}

// ============================================================================
// Slice Step Edge Cases
// ============================================================================

TEST(EdgeCases, SliceWithStep) {
    Tensor t = at::arange(Scalar(0), Scalar(10), Scalar(1)); // {0,1,...,9}
    Tensor s = t.slice(0, 0, 10, 2); // {0, 2, 4, 6, 8} — non-contiguous view!
    EXPECT_EQ(s.numel(), 5);
    EXPECT_EQ(s.stride(0), 2); // step=2 means stride=2
    Tensor sc = s.contiguous(); // make contiguous to read sequentially
    EXPECT_NEAR(sc.data_ptr<float>()[0], 0.0f, 1e-5);
    EXPECT_NEAR(sc.data_ptr<float>()[1], 2.0f, 1e-5);
    EXPECT_NEAR(sc.data_ptr<float>()[4], 8.0f, 1e-5);
}

// ============================================================================
// Channels-Last Memory Format
// ============================================================================

TEST(EdgeCases, ChannelsLastContiguous) {
    Tensor t = randn({1, 3, 4, 4}); // NCHW
    Tensor cl = t.contiguous(c10::MemoryFormat::ChannelsLast);
    EXPECT_TRUE(cl.is_contiguous(c10::MemoryFormat::ChannelsLast));
    EXPECT_EQ(cl.sizes(), t.sizes());
}

// ============================================================================
// Eye and Arange Edge Cases
// ============================================================================

TEST(EdgeCases, EyeRectangular) {
    Tensor e = eye(3, 5);
    EXPECT_EQ(e.size(0), 3);
    EXPECT_EQ(e.size(1), 5);
    EXPECT_NEAR(e.data_ptr<float>()[0], 1.0f, 1e-5); // [0,0]
    EXPECT_NEAR(e.data_ptr<float>()[1], 0.0f, 1e-5); // [0,1]
}

TEST(EdgeCases, ArangeNegativeStep) {
    Tensor t = at::arange(Scalar(5.0), Scalar(0.0), Scalar(-1.0));
    EXPECT_EQ(t.numel(), 5);
    EXPECT_NEAR(t.data_ptr<float>()[0], 5.0f, 1e-5);
    EXPECT_NEAR(t.data_ptr<float>()[4], 1.0f, 1e-5);
}

// ============================================================================
// A02 audit — tensor/storage/dtype/strides memory-safety regressions.
// Each of these FAILS on the base SHA 1fe1c4a (silent wrong value, or a missing
// guard that lets an out-of-range read/write proceed) and PASSES after the A02 fixes.
// ============================================================================

// Read element [i0,i1,...] of a tensor through its own strides (independent reference).
static double a02_at(const at::Tensor& t, std::vector<int64_t> idx) {
    int64_t off = 0;
    for (size_t d = 0; d < idx.size(); ++d) off += idx[d] * t.stride((int64_t)d);
    const char* base = static_cast<const char*>(t.data_ptr());
    if (t.dtype() == c10::ScalarType::Double) return reinterpret_cast<const double*>(base)[off];
    return reinterpret_cast<const float*>(base)[off];
}

// R07 sibling on CPU: to(dtype) must honour source strides (was a linear read).
TEST(A02MemSafety, ToDtypeHonoursStrides) {
    Tensor m = at::zeros({2, 3}, TensorOptions().dtype(c10::ScalarType::Float));
    for (int i = 0; i < 6; ++i) m.mutable_data_ptr<float>()[i] = (float)i;   // 0..5 row-major
    Tensor mt = at::native::transpose(m, 0, 1);          // logical [3,2], strides [1,3]
    Tensor md = mt.to(c10::ScalarType::Double);
    // md[0,1] must equal mt[0,1] == m[1,0] == 3
    EXPECT_DOUBLE_EQ(a02_at(md, {0, 1}), 3.0);
    EXPECT_DOUBLE_EQ(a02_at(md, {2, 1}), 5.0);
}

// trusted_ must not survive a layout change to channels-last, else the elementwise fast
// path reads the buffer linearly and ignores the NHWC strides.
TEST(A02MemSafety, TrustedClearedOnChannelsLast) {
    Tensor x = at::zeros({1, 2, 2, 2}, TensorOptions().dtype(c10::ScalarType::Float));
    for (int i = 0; i < 8; ++i) x.mutable_data_ptr<float>()[i] = (float)i;
    Tensor xcl = at::native::contiguous(x, c10::MemoryFormat::ChannelsLast);
    EXPECT_FALSE(xcl.is_trusted());                       // trusted must be dropped
    Tensor z = at::zeros({1, 2, 2, 2}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor sum = at::native::add(xcl, z);                 // must equal xcl logically
    EXPECT_FLOAT_EQ((float)a02_at(sum, {0, 1, 0, 0}), (float)a02_at(xcl, {0, 1, 0, 0}));
}

// where() with mixed dtypes must promote (previously read the narrower buffer as the wider
// type: heap-buffer-overflow + garbage).
TEST(A02MemSafety, WhereMixedDtypePromotes) {
    Tensor a = at::zeros({8}, TensorOptions().dtype(c10::ScalarType::Float));
    for (int i = 0; i < 8; ++i) a.mutable_data_ptr<float>()[i] = (float)(i + 1);   // 1..8
    Tensor b = at::zeros({8}, TensorOptions().dtype(c10::ScalarType::Double));
    Tensor c = at::empty({8}, TensorOptions().dtype(c10::ScalarType::Bool));
    for (int i = 0; i < 8; ++i) c.mutable_data_ptr<bool>()[i] = true;
    Tensor r = at::native::where(c, a, b);
    EXPECT_EQ(r.dtype(), c10::ScalarType::Double);
    EXPECT_DOUBLE_EQ(r.data_ptr<double>()[0], 1.0);
    EXPECT_DOUBLE_EQ(r.data_ptr<double>()[7], 8.0);
}

// Missing operand-size validation → out-of-range read/write. After the fix these throw.
TEST(A02MemSafety, ScatterRejectsOversizedIndex) {
    Tensor self = at::zeros({2, 2}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor index = at::zeros({5, 2}, TensorOptions().dtype(c10::ScalarType::Long)); // dim0 5>2
    Tensor src = at::ones({5, 2}, TensorOptions().dtype(c10::ScalarType::Float));
    EXPECT_ANY_THROW(at::native::scatter_(self, 1, index, src));  // OOB write on base
}

TEST(A02MemSafety, ScatterRejectsSmallSrc) {
    Tensor self = at::zeros({10}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor index = at::zeros({8}, TensorOptions().dtype(c10::ScalarType::Long));
    Tensor src = at::zeros({2}, TensorOptions().dtype(c10::ScalarType::Float));
    EXPECT_ANY_THROW(at::native::scatter_(self, 0, index, src));  // OOB read of src on base
}

TEST(A02MemSafety, GatherRejectsOversizedIndex) {
    Tensor self = at::zeros({2, 2}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor index = at::zeros({5, 1}, TensorOptions().dtype(c10::ScalarType::Long)); // dim0 5>2
    EXPECT_ANY_THROW(at::native::gather(self, 1, index));         // OOB read on base
}

TEST(A02MemSafety, MaskedSelectRejectsShapeMismatch) {
    Tensor self = at::zeros({4}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor mask = at::empty({64}, TensorOptions().dtype(c10::ScalarType::Bool));
    for (int i = 0; i < 64; ++i) mask.mutable_data_ptr<bool>()[i] = true;
    EXPECT_ANY_THROW(at::native::masked_select(self, mask));      // OOB read of self on base
}

TEST(A02MemSafety, BooleanIndexPutRejectsSmallValues) {
    Tensor self = at::zeros({64}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor mask = at::empty({64}, TensorOptions().dtype(c10::ScalarType::Bool));
    for (int i = 0; i < 64; ++i) mask.mutable_data_ptr<bool>()[i] = true;
    Tensor values = at::zeros({2}, TensorOptions().dtype(c10::ScalarType::Float));
    EXPECT_ANY_THROW(at::native::boolean_index_put_(self, mask, values));  // OOB read on base
}

TEST(A02MemSafety, IndexPutRejectsSmallValues) {
    Tensor self = at::zeros({1000, 64}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor index = at::zeros({1000}, TensorOptions().dtype(c10::ScalarType::Long));
    Tensor values = at::ones({1}, TensorOptions().dtype(c10::ScalarType::Float));
    EXPECT_ANY_THROW(at::native::index_put_(self, 0, index, values));  // OOB read on base
}

// mm/mv trusted fast path (the normal Float path) must validate shape.
TEST(A02MemSafety, MmRejectsInnerDimMismatch) {
    Tensor a = at::randn({2, 5});
    Tensor b = at::randn({3, 4});                          // 5 != 3
    EXPECT_ANY_THROW(at::native::mm(a, b));               // OOB read of B on base
}

TEST(A02MemSafety, MvRejectsLengthMismatch) {
    Tensor a = at::randn({4, 8});
    Tensor x = at::randn({3});                             // 8 != 3
    EXPECT_ANY_THROW(at::native::mv(a, x));               // OOB read of x on base
}

TEST(A02MemSafety, MmRejectsDtypeMismatch) {
    Tensor a = at::ones({2, 3}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor b = at::ones({3, 2}, TensorOptions().dtype(c10::ScalarType::Double));
    EXPECT_ANY_THROW(at::native::mm(a, b));               // reads Float as double on base
}

// cat with mixed dtypes promotes like PyTorch (float32 + float64 -> float64). The base took
// the first tensor's dtype and memcpy'd the Double input's 32 bytes into a 16-byte slot
// (heap OOB write) — an earlier revision of this fix rejected mixed dtypes instead.
TEST(A02MemSafety, CatPromotesMixedDtype) {
    Tensor a = at::ones({4}, TensorOptions().dtype(c10::ScalarType::Float));
    Tensor b = at::full({4}, Scalar(2.5), TensorOptions().dtype(c10::ScalarType::Double));
    Tensor r = at::native::cat({a, b}, 0);
    ASSERT_EQ(r.dtype(), c10::ScalarType::Double);
    ASSERT_EQ(r.numel(), 8);
    const double* rp = r.data_ptr<double>();
    EXPECT_DOUBLE_EQ(rp[0], 1.0);
    EXPECT_DOUBLE_EQ(rp[3], 1.0);
    EXPECT_DOUBLE_EQ(rp[4], 2.5);
    EXPECT_DOUBLE_EQ(rp[7], 2.5);
    Tensor s = at::native::stack({a, b}, 0);              // stack goes through cat
    EXPECT_EQ(s.dtype(), c10::ScalarType::Double);
}

// ============================================================================
// A02 contract regressions — continuation of the audit (coordinator decisions, 2026-09-30).
// Expected values are PyTorch 2.6 (audit/1fe1c4a/logs/A02/torch26_reference*.log).
// Every test FAILS on the base SHA 1fe1c4a (wrong value or dtype, a missing error, or a crash)
// and PASSES after the A02 fixes. Only APIs that exist on the base are used, so this file
// also builds against the base sources for the before/after comparison.
// ============================================================================

namespace {
using ST = c10::ScalarType;

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// Contiguous tensor of dtype `dt` holding `v` (converted with static_cast).
at::Tensor a02_t(ST dt, std::vector<int64_t> shape, std::vector<double> v) {
    at::Tensor t = at::empty(shape, at::TensorOptions().dtype(dt));
    EXPECT_EQ(t.numel(), static_cast<int64_t>(v.size()));
    void* p = t.mutable_data_ptr();
    for (size_t i = 0; i < v.size(); ++i) {
        switch (dt) {
            case ST::Float:  static_cast<float*>(p)[i]   = static_cast<float>(v[i]); break;
            case ST::Double: static_cast<double*>(p)[i]  = v[i]; break;
            case ST::Long:   static_cast<int64_t*>(p)[i] = static_cast<int64_t>(v[i]); break;
            case ST::Int:    static_cast<int32_t*>(p)[i] = static_cast<int32_t>(v[i]); break;
            case ST::Short:  static_cast<int16_t*>(p)[i] = static_cast<int16_t>(v[i]); break;
            case ST::Char:   static_cast<int8_t*>(p)[i]  = static_cast<int8_t>(v[i]); break;
            case ST::Byte:   static_cast<uint8_t*>(p)[i] = static_cast<uint8_t>(v[i]); break;
            case ST::Bool:   static_cast<bool*>(p)[i]    = (v[i] != 0.0); break;
            default: ADD_FAILURE() << "a02_t: unsupported dtype"; break;
        }
    }
    return t;
}

// Half / BFloat16 tensor from raw 16-bit patterns.
at::Tensor a02_bits(ST dt, std::vector<int64_t> shape, std::vector<uint16_t> bits) {
    at::Tensor t = at::empty(shape, at::TensorOptions().dtype(dt));
    EXPECT_EQ(t.numel(), static_cast<int64_t>(bits.size()));
    if (!bits.empty()) std::memcpy(t.mutable_data_ptr(), bits.data(), bits.size() * sizeof(uint16_t));
    return t;
}

std::vector<uint16_t> a02_bits16(const at::Tensor& t) {   // contiguous 16-bit tensor
    std::vector<uint16_t> out(static_cast<size_t>(t.numel()));
    if (!out.empty()) std::memcpy(out.data(), t.data_ptr(), out.size() * sizeof(uint16_t));
    return out;
}

double a02_elem(const at::Tensor& t, int64_t off) {
    const void* p = t.data_ptr();
    switch (t.dtype()) {
        case ST::Float:    return static_cast<const float*>(p)[off];
        case ST::Double:   return static_cast<const double*>(p)[off];
        case ST::Long:     return static_cast<double>(static_cast<const int64_t*>(p)[off]);
        case ST::Int:      return static_cast<const int32_t*>(p)[off];
        case ST::Short:    return static_cast<const int16_t*>(p)[off];
        case ST::Char:     return static_cast<const int8_t*>(p)[off];
        case ST::Byte:     return static_cast<const uint8_t*>(p)[off];
        case ST::Bool:     return static_cast<const bool*>(p)[off] ? 1.0 : 0.0;
        case ST::Half:     return static_cast<float>(static_cast<const c10::Half*>(p)[off]);
        case ST::BFloat16: return static_cast<float>(static_cast<const c10::BFloat16*>(p)[off]);
        default: ADD_FAILURE() << "a02_elem: unsupported dtype"; return 0.0;
    }
}

// Logical row-major values of `t`, read through its own strides (independent of the ops
// under test).
std::vector<double> a02_vals(const at::Tensor& t) {
    std::vector<double> out;
    const int64_t n = t.numel();
    const int64_t nd = t.dim();
    std::vector<int64_t> idx(static_cast<size_t>(nd), 0);
    for (int64_t i = 0; i < n; ++i) {
        int64_t off = 0;
        for (int64_t d = 0; d < nd; ++d) off += idx[static_cast<size_t>(d)] * t.stride(d);
        out.push_back(a02_elem(t, off));
        for (int64_t d = nd - 1; d >= 0; --d) {
            if (++idx[static_cast<size_t>(d)] < t.size(d)) break;
            idx[static_cast<size_t>(d)] = 0;
        }
    }
    return out;
}

std::vector<int64_t> a02_shape(const at::Tensor& t) {
    std::vector<int64_t> s;
    for (int64_t d = 0; d < t.dim(); ++d) s.push_back(t.size(d));
    return s;
}

void a02_expect_vals(const at::Tensor& t, const std::vector<double>& expected, double tol = 0.0) {
    const std::vector<double> got = a02_vals(t);
    ASSERT_EQ(got.size(), expected.size());
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isnan(expected[i])) { EXPECT_TRUE(std::isnan(got[i])) << "i=" << i; continue; }
        if (tol == 0.0 || std::isinf(expected[i])) EXPECT_EQ(got[i], expected[i]) << "i=" << i;
        else EXPECT_NEAR(got[i], expected[i], tol) << "i=" << i;
    }
}

std::vector<double> a02_iota(int n) {
    std::vector<double> v(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) v[static_cast<size_t>(k)] = k;
    return v;
}
}  // namespace

// ---- A02-010: mixed dtypes follow PyTorch promotion (or a PyTorch-style error) ------------

TEST(A02Contract, AddMulMixedDtypePromote) {
    Tensor a = a02_t(ST::Float, {3}, {1, 2, 3});
    Tensor b = a02_t(ST::Double, {3}, {0.5, 0.5, 0.5});
    Tensor r = at::native::add(a, b);                       // base: Float read as double (OOB)
    EXPECT_EQ(r.dtype(), ST::Double);
    a02_expect_vals(r, {1.5, 2.5, 3.5});
    Tensor m = at::native::mul(a, b);
    EXPECT_EQ(m.dtype(), ST::Double);
    a02_expect_vals(m, {0.5, 1.0, 1.5});
}

TEST(A02Contract, IntegerTrueDivisionReturnsFloat) {
    Tensor x = a02_t(ST::Long, {3}, {1, 2, 3});
    Tensor q = at::native::div(x, Scalar(static_cast<int64_t>(2)));   // base: Long zeros
    EXPECT_EQ(q.dtype(), ST::Float);
    a02_expect_vals(q, {0.5, 1.0, 1.5});
    Tensor q2 = at::native::div(x, a02_t(ST::Long, {3}, {2, 2, 2}));  // base: int64 read as float
    EXPECT_EQ(q2.dtype(), ST::Float);
    a02_expect_vals(q2, {0.5, 1.0, 1.5});
    EXPECT_ANY_THROW(at::native::div_(x, Scalar(static_cast<int64_t>(2))));
    a02_expect_vals(x, {1, 2, 3});
}

TEST(A02Contract, IntegerTensorWithScalarFollowsWrappedNumberRule) {
    Tensor x = a02_t(ST::Long, {3}, {1, 2, 3});
    Tensor h = at::native::mul(x, Scalar(0.5));             // base: 0.5 truncated to 0
    EXPECT_EQ(h.dtype(), ST::Float);
    a02_expect_vals(h, {0.5, 1.0, 1.5});
    Tensor p = at::native::add(x, Scalar(2.5));             // base: +2, Long
    EXPECT_EQ(p.dtype(), ST::Float);
    a02_expect_vals(p, {3.5, 4.5, 5.5});
    Tensor d = at::native::mul(x, Scalar(static_cast<int64_t>(2)));
    EXPECT_EQ(d.dtype(), ST::Long);
    a02_expect_vals(d, {2, 4, 6});
    Tensor s = at::native::sub(x, Scalar(static_cast<int64_t>(1)));
    EXPECT_EQ(s.dtype(), ST::Long);
    a02_expect_vals(s, {0, 1, 2});
    EXPECT_ANY_THROW(at::native::mul_(x, Scalar(0.5)));     // in place cannot become Float
    EXPECT_ANY_THROW(at::native::add_(x, Scalar(2.5)));
    a02_expect_vals(x, {1, 2, 3});
    EXPECT_ANY_THROW(at::native::add(x, x, Scalar(0.5)));   // fractional alpha, integral result
}

TEST(A02Contract, ComparisonsUsePromotedValues) {
    Tensor x = a02_t(ST::Long, {3}, {1, 2, 3});
    a02_expect_vals(at::native::lt(x, Scalar(2.5)), {1, 1, 0});   // base: 2.5 -> 2
    a02_expect_vals(at::native::eq(x, Scalar(2.5)), {0, 0, 0});
    Tensor i = a02_t(ST::Int, {3}, {1, 2, 3});
    Tensor f = a02_t(ST::Float, {3}, {1.5, 2.0, 2.5});
    a02_expect_vals(at::native::lt(i, f), {1, 0, 0});              // base: float bits as int32
    a02_expect_vals(at::native::eq(i, f), {0, 1, 0});
}

TEST(A02Contract, ClampOnIntegerTensorAndOneSidedBounds) {
    Tensor x = a02_t(ST::Long, {3}, {-5, 0, 7});
    Tensor r = at::native::clamp_min(x, Scalar(static_cast<int64_t>(0)));   // base: INT64_MIN
    EXPECT_EQ(r.dtype(), ST::Long);
    a02_expect_vals(r, {0, 0, 7});
    Tensor c = at::native::clamp(x, Scalar(0.5), Scalar(2.5));             // base: Long [0,0,2]
    EXPECT_EQ(c.dtype(), ST::Float);
    a02_expect_vals(c, {0.5, 0.5, 2.5});
    Tensor inf = a02_t(ST::Float, {2}, {kInf, -kInf});
    a02_expect_vals(at::native::clamp(inf, std::optional<Scalar>(Scalar(0.0)), std::optional<Scalar>()),
                    {kInf, 0.0});                                          // base: FLT_MAX
}

TEST(A02Contract, InplaceAddBroadcastsAndRefusesNarrowing) {
    Tensor x = at::zeros({3, 4});
    Tensor bias = a02_t(ST::Float, {4}, {1, 2, 3, 4});
    at::native::add_(x, bias);                              // base: axpy over 12 floats of bias
    a02_expect_vals(x, {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4});
    Tensor y = a02_t(ST::Long, {2}, {1, 2});
    EXPECT_ANY_THROW(at::native::add_(y, a02_t(ST::Float, {2}, {0.5, 0.5})));
    a02_expect_vals(y, {1, 2});
    Tensor small = at::zeros({4});
    EXPECT_ANY_THROW(at::native::add_(small, at::zeros({3, 4})));   // result shape != self shape
}

TEST(A02Contract, FmodRemainderBroadcast) {
    Tensor a = a02_t(ST::Float, {4}, {5, 7, 9, 11});
    Tensor b = a02_t(ST::Float, {1}, {4});
    a02_expect_vals(at::native::fmod(a, b), {1, 3, 1, 3});   // base: b read past its 1 element
    a02_expect_vals(at::native::remainder(a02_t(ST::Float, {2}, {-1, 5}), b), {3, 1});
}

TEST(A02Contract, MaximumMinimumHonourStridesBroadcastPromotion) {
    Tensor t = a02_t(ST::Float, {2, 2}, {1, 5, 7, 2});
    Tensor tt = at::native::transpose(t, 0, 1);                       // [[1,7],[5,2]]
    a02_expect_vals(at::native::maximum(tt, a02_t(ST::Float, {2, 2}, {3, 3, 3, 3})), {3, 7, 5, 3});
    a02_expect_vals(at::native::minimum(tt, a02_t(ST::Float, {1}, {3})), {1, 3, 3, 2});
    Tensor md = at::native::maximum(a02_t(ST::Float, {2}, {1, 4}), a02_t(ST::Double, {2}, {2, 3}));
    EXPECT_EQ(md.dtype(), ST::Double);
    a02_expect_vals(md, {2, 4});
}

TEST(A02Contract, AddcmulPowHonourStridesAndPromote) {
    Tensor t = a02_t(ST::Float, {2, 2}, {1, 2, 3, 4});
    Tensor tt = at::native::transpose(t, 0, 1);                       // [[1,3],[2,4]]
    Tensor self = at::zeros({2, 2});
    at::native::addcmul_(self, tt, at::ones({2, 2}), Scalar(1.0));    // base: tt read linearly
    a02_expect_vals(self, {1, 3, 2, 4});
    a02_expect_vals(at::native::pow(tt, a02_t(ST::Float, {2, 2}, {2, 2, 2, 2})), {1, 9, 4, 16});
    Tensor r = at::native::addcmul(a02_t(ST::Float, {2}, {1, 1}), a02_t(ST::Double, {2}, {2, 3}),
                                   a02_t(ST::Double, {2}, {1, 1}));
    EXPECT_EQ(r.dtype(), ST::Double);
    a02_expect_vals(r, {3, 4});
}

TEST(A02Contract, ToComplexFromReal) {
    Tensor c = a02_t(ST::Float, {2}, {1, 2}).to(ST::ComplexFloat);     // base: throws
    ASSERT_EQ(c.dtype(), ST::ComplexFloat);
    const auto* z = static_cast<const c10::complex<float>*>(c.data_ptr());
    EXPECT_EQ(z[1].re, 2.0f);
    EXPECT_EQ(z[1].im, 0.0f);
    Tensor s = at::native::add(a02_t(ST::Float, {2}, {1, 2}), c);      // real operand promoted
    ASSERT_EQ(s.dtype(), ST::ComplexFloat);
    const auto* sz = static_cast<const c10::complex<float>*>(s.data_ptr());
    EXPECT_EQ(sz[1].re, 4.0f);
    EXPECT_EQ(sz[1].im, 0.0f);
}

// ---- Tensor::to(Half / BFloat16) on CPU (coordinator request) ----------------------------
// IEEE round-to-nearest-even from float32, NaN/Inf/subnormals kept, strided sources; other
// sources go through float32 first exactly like PyTorch 2.6 (torch_ref3.log).

TEST(A02Contract, ToHalfRoundsToNearestEven) {
    const std::vector<double> in = {
        1 + std::ldexp(1.0, -11), 1 + 3 * std::ldexp(1.0, -11), 65504.0, 65519.0, 65520.0,
        std::ldexp(1.0, -24), std::ldexp(1.0, -25), 1.5 * std::ldexp(1.0, -25),
        std::ldexp(1.0, -14) - std::ldexp(1.0, -25), -0.0, kInf, -kInf, 0.1, 3.14159};
    const std::vector<uint16_t> expect = {0x3c00, 0x3c02, 0x7bff, 0x7bff, 0x7c00, 0x0001, 0x0000,
                                          0x0001, 0x0400, 0x8000, 0x7c00, 0xfc00, 0x2e66, 0x4248};
    Tensor h = a02_t(ST::Float, {static_cast<int64_t>(in.size())}, in).to(ST::Half);   // base: throws
    ASSERT_EQ(h.dtype(), ST::Half);
    EXPECT_EQ(a02_bits16(h), expect);
    const uint16_t nan_bits = a02_bits16(a02_t(ST::Float, {1}, {kNaN}).to(ST::Half))[0];
    EXPECT_EQ(nan_bits & 0x7C00, 0x7C00);
    EXPECT_NE(nan_bits & 0x03FF, 0);
}

TEST(A02Contract, ToBFloat16RoundsToNearestEven) {
    const std::vector<double> in = {
        1 + std::ldexp(1.0, -8), 1 + 3 * std::ldexp(1.0, -8), 3.3895313892515355e38, 3.4e38,
        std::ldexp(1.0, -133), std::ldexp(1.0, -134), 1.5 * std::ldexp(1.0, -134), -0.0, kInf,
        0.1, 3.14159, 1e-40};
    const std::vector<uint16_t> expect = {0x3f80, 0x3f82, 0x7f7f, 0x7f80, 0x0001, 0x0000, 0x0001,
                                          0x8000, 0x7f80, 0x3dcd, 0x4049, 0x0001};
    Tensor b = a02_t(ST::Float, {static_cast<int64_t>(in.size())}, in).to(ST::BFloat16);
    ASSERT_EQ(b.dtype(), ST::BFloat16);
    EXPECT_EQ(a02_bits16(b), expect);
    const uint16_t nan_bits = a02_bits16(a02_t(ST::Float, {1}, {kNaN}).to(ST::BFloat16))[0];
    EXPECT_EQ(nan_bits & 0x7F80, 0x7F80);
    EXPECT_NE(nan_bits & 0x007F, 0);
}

TEST(A02Contract, ReducedFloatConversionsMatchPyTorch) {
    // Half -> Float is exact (incl. subnormals); Half -> Long truncates toward zero.
    std::vector<double> fv = a02_vals(a02_bits(ST::Half, {4}, {0x0001, 0xC100, 0x7BFF, 0x7E00}).to(ST::Float));
    ASSERT_EQ(fv.size(), 4u);
    EXPECT_EQ(fv[0], std::ldexp(1.0, -24));
    EXPECT_EQ(fv[1], -2.5);
    EXPECT_EQ(fv[2], 65504.0);
    EXPECT_TRUE(std::isnan(fv[3]));
    a02_expect_vals(a02_bits(ST::Half, {2}, {0xC100, 0x4180}).to(ST::Long), {-2, 2});   // -2.5, 2.75
    EXPECT_EQ(a02_bits16(a02_bits(ST::Half, {1}, {0x2E66}).to(ST::BFloat16))[0], 0x3DCD);
    // Double goes through float32 first, like PyTorch: 1 + 2^-11 + 2^-40 -> 1.0.
    EXPECT_EQ(a02_bits16(a02_t(ST::Double, {1}, {1 + std::ldexp(1.0, -11) + std::ldexp(1.0, -40)})
                             .to(ST::Half))[0], 0x3C00);
    a02_expect_vals(a02_t(ST::Long, {4}, {65519, 65520, 70000, -3}).to(ST::Half), {65504, kInf, kInf, -3});
    a02_expect_vals(a02_t(ST::Long, {2}, {257, 259}).to(ST::BFloat16), {256, 260});
    // Strided sources in both directions.
    Tensor m = a02_t(ST::Float, {2, 3}, {0, 1, 2, 3, 4, 5});
    Tensor mt_h = at::native::transpose(m, 0, 1).to(ST::Half);
    EXPECT_EQ(a02_shape(mt_h), (std::vector<int64_t>{3, 2}));
    a02_expect_vals(mt_h, {0, 3, 1, 4, 2, 5});
    a02_expect_vals(at::native::transpose(mt_h, 0, 1).to(ST::Float), {0, 1, 2, 3, 4, 5});
    a02_expect_vals(at::native::transpose(mt_h, 0, 1).to(ST::BFloat16).to(ST::Double), {0, 1, 2, 3, 4, 5});
}

// ---- TensorFactory -------------------------------------------------------------------------

TEST(A02Contract, RandintRandpermHonourDtype) {
    Tensor f = at::randint(0, 10, {64}, TensorOptions().dtype(ST::Float));   // base: int64 into float*
    EXPECT_EQ(f.dtype(), ST::Float);
    for (double v : a02_vals(f)) {
        EXPECT_GE(v, 0.0);
        EXPECT_LT(v, 10.0);
        EXPECT_EQ(v, std::floor(v));
    }
    for (double v : a02_vals(at::randint(0, 10, {64}, TensorOptions().dtype(ST::Int)))) {
        EXPECT_GE(v, 0.0);
        EXPECT_LT(v, 10.0);
    }
    std::vector<double> pv = a02_vals(at::randperm(6, TensorOptions().dtype(ST::Int)));
    std::sort(pv.begin(), pv.end());
    EXPECT_EQ(pv, (std::vector<double>{0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(at::randperm(0).numel(), 0);                   // base: "invalid range"
}

TEST(A02Contract, MultinomialRejectsDegenerateDistributions) {
    EXPECT_ANY_THROW(at::multinomial(at::zeros({3}), 1));                            // all-zero row
    EXPECT_ANY_THROW(at::multinomial(a02_t(ST::Float, {3}, {0.2, 0.3, 0.5}), 0));   // no samples
    a02_expect_vals(at::multinomial(a02_t(ST::Float, {3}, {0.0, 1.0, 0.0}), 2, true), {1, 1});
}

TEST(A02Contract, EmptyRejectsByteSizeOverflow) {
    EXPECT_ANY_THROW(at::empty({int64_t(1) << 62, 8}));                                  // numel overflow
    EXPECT_ANY_THROW(at::empty({int64_t(1) << 61}, TensorOptions().dtype(ST::Double)));   // bytes overflow
}

// ---- A02-011: integral reductions accumulate and return Int64 ------------------------------

TEST(A02Contract, IntegerReductionsAccumulateInInt64) {
    Tensor b = a02_t(ST::Byte, {2}, {200, 100});
    Tensor s = at::native::sum(b);                           // base: Byte 44
    EXPECT_EQ(s.dtype(), ST::Long);
    a02_expect_vals(s, {300});
    Tensor sd = at::native::sum(a02_t(ST::Int, {1, 2}, {2147483647, 1}), static_cast<int64_t>(1), false);
    EXPECT_EQ(sd.dtype(), ST::Long);
    a02_expect_vals(sd, {2147483648.0});
    Tensor p = at::native::prod(a02_t(ST::Char, {4}, {5, 5, 5, 5}));
    EXPECT_EQ(p.dtype(), ST::Long);
    a02_expect_vals(p, {625});
    Tensor pd = at::native::prod(a02_t(ST::Int, {2, 2}, {65536, 65536, 3, 4}), static_cast<int64_t>(1), false);
    EXPECT_EQ(pd.dtype(), ST::Long);
    a02_expect_vals(pd, {4294967296.0, 12});
    Tensor cs = at::native::cumsum(b, 0);
    EXPECT_EQ(cs.dtype(), ST::Long);
    a02_expect_vals(cs, {200, 300});
    Tensor cp = at::native::cumprod(a02_t(ST::Int, {2}, {65536, 65536}), 0);
    EXPECT_EQ(cp.dtype(), ST::Long);
    a02_expect_vals(cp, {65536, 4294967296.0});
}

// ---- A02-009 / A02-013: reductions on views and on empty inputs ----------------------------

TEST(A02Contract, ArgmaxMaxHonourStrides) {
    Tensor t = a02_t(ST::Float, {2, 3}, {1, 9, 3, 8, 2, 7});
    Tensor tt = at::native::transpose(t, 0, 1);              // [[1,8],[9,2],[3,7]]
    a02_expect_vals(at::native::argmax(tt, static_cast<int64_t>(1), false), {1, 0, 1});   // base: [1,1,1]
    a02_expect_vals(at::native::argmin(tt, static_cast<int64_t>(1), false), {0, 1, 0});
    auto mx = at::native::max(tt, static_cast<int64_t>(1), false);
    a02_expect_vals(std::get<0>(mx), {8, 9, 7});
    a02_expect_vals(std::get<1>(mx), {1, 0, 1});
    auto mn = at::native::min(tt, static_cast<int64_t>(1), false);
    a02_expect_vals(std::get<0>(mn), {1, 2, 3});
}

TEST(A02Contract, ReductionOverEmptyDims) {
    // Only an empty REDUCTION dim is an error (PyTorch); an empty other dim is an empty result.
    Tensor am = at::native::argmax(at::zeros({0, 3}), static_cast<int64_t>(1), false);   // base: throws
    EXPECT_EQ(a02_shape(am), (std::vector<int64_t>{0}));
    Tensor e30 = at::zeros({3, 0});
    EXPECT_ANY_THROW(at::native::max(e30, static_cast<int64_t>(1), false));   // base: reads empty dim
    EXPECT_ANY_THROW(at::native::min(e30, static_cast<int64_t>(1), false));
    EXPECT_ANY_THROW(at::native::argmax(e30, static_cast<int64_t>(1), false));
    EXPECT_ANY_THROW(at::native::argmin(e30, static_cast<int64_t>(1), false));
    a02_expect_vals(at::native::logsumexp(at::zeros({2, 0}), static_cast<int64_t>(1), false), {-kInf, -kInf});
    a02_expect_vals(at::native::logsumexp(at::zeros({0})), {-kInf});
}

TEST(A02Contract, VarianceWithoutDegreesOfFreedomIsNaN) {
    a02_expect_vals(at::native::var(at::ones({3, 1}), static_cast<int64_t>(1), true, false),
                    {kNaN, kNaN, kNaN});                     // base: divisor clamped -> 0
    a02_expect_vals(at::native::var(at::zeros({0})), {kNaN});
}

TEST(A02Contract, NormZeroAndNegativeInfinity) {
    a02_expect_vals(at::native::norm(a02_t(ST::Float, {4}, {0, 2, 0, 3}), Scalar(0.0)), {2});   // base: inf
    a02_expect_vals(at::native::norm(a02_t(ST::Float, {3}, {-4, 2, 3}), Scalar(-kInf)), {2});   // base: 4
    Tensor m = a02_t(ST::Float, {2, 2}, {0, 2, -4, 3});
    a02_expect_vals(at::native::norm(m, Scalar(0.0), static_cast<int64_t>(1), false), {1, 2});
    a02_expect_vals(at::native::norm(m, Scalar(-kInf), static_cast<int64_t>(1), false), {0, 3});
}

TEST(A02Contract, SortOrdersNaNAsLargest) {
    auto asc = at::native::sort(a02_t(ST::Float, {4}, {3, kNaN, 1, 2}), -1, false);
    a02_expect_vals(std::get<0>(asc), {1, 2, 3, kNaN});      // base: [1,3,nan,2]
    a02_expect_vals(std::get<1>(asc), {2, 3, 0, 1});
    auto desc = at::native::sort(a02_t(ST::Float, {3}, {3, kNaN, 1}), -1, true);
    a02_expect_vals(std::get<0>(desc), {kNaN, 3, 1});
}

// ---- Shape / misc ops ----------------------------------------------------------------------

TEST(A02Contract, RollOfEmptyDimIsNoop) {
    Tensor r = at::native::roll(at::zeros({0, 3}), {1}, {0});   // base: shift % 0 (SIGFPE)
    EXPECT_EQ(a02_shape(r), (std::vector<int64_t>{0, 3}));
}

TEST(A02Contract, UniqueUnsortedRemovesAllDuplicates) {
    Tensor u = std::get<0>(at::native::unique(a02_t(ST::Float, {5}, {3, 1, 3, 2, 1}), false, false, false));
    std::vector<double> v = a02_vals(u);
    std::sort(v.begin(), v.end());
    EXPECT_EQ(v, (std::vector<double>{1, 2, 3}));            // base: 5 values
}

TEST(A02Contract, Im2colKeepsDtypeAndValidates) {
    Tensor x = a02_t(ST::Double, {1, 1, 3, 3}, a02_iota(9));
    Tensor cols = at::native::unfold_im2col(x, {2, 2});      // base: double read as float
    EXPECT_EQ(cols.dtype(), ST::Double);
    ASSERT_EQ(a02_shape(cols), (std::vector<int64_t>{1, 4, 4}));
    const std::vector<double> c = a02_vals(cols);            // [N, C*kH*kW, L]
    EXPECT_EQ(c[0], 0.0);                                    // patch 0 = [0, 1, 3, 4]
    EXPECT_EQ(c[4], 1.0);
    EXPECT_EQ(c[8], 3.0);
    EXPECT_EQ(c[12], 4.0);
    EXPECT_EQ(c[15], 8.0);                                   // last patch, last element
    EXPECT_ANY_THROW(at::native::unfold_im2col(x, {2, 2}, {1, 1}, {0, 0}, {0, 0}));   // stride 0
    EXPECT_ANY_THROW(at::native::fold_col2im(cols, {3, 3}, {0, 0}));                  // kernel 0
}

TEST(A02Contract, ItemConvertsFromActualDtype) {
    const int64_t big = (int64_t(1) << 53) + 1;
    Tensor l = at::empty({1}, TensorOptions().dtype(ST::Long));
    l.mutable_data_ptr<int64_t>()[0] = big;
    EXPECT_EQ(l.item().toLong(), big);                       // base: rounded through double
    EXPECT_EQ(l.item<int64_t>(), big);
    EXPECT_FLOAT_EQ(at::native::sum(a02_t(ST::Long, {3}, {1, 2, 3})).item<float>(), 6.0f);
    EXPECT_DOUBLE_EQ(a02_t(ST::Int, {1}, {7}).item<double>(), 7.0);   // base: 8-byte read of int32
}

TEST(A02Contract, CopyRejectsPartialSelfOverlap) {
    Tensor x = a02_t(ST::Float, {6}, {0, 1, 2, 3, 4, 5});
    Tensor a = x.slice(0, 0, 5);
    Tensor b = x.slice(0, 1, 6);
    EXPECT_ANY_THROW(a.copy_(b));                            // base: overlapping memcpy (UB)
    a02_expect_vals(x, {0, 1, 2, 3, 4, 5});
    EXPECT_NO_THROW(x.copy_(x));                             // identical view: no-op
    a02_expect_vals(x, {0, 1, 2, 3, 4, 5});
}

TEST(A02Contract, PrintUsesLogicalOrder) {
    std::ostringstream os;
    at::native::transpose(a02_t(ST::Float, {2, 2}, {1, 2, 3, 4}), 0, 1).print(os);
    EXPECT_NE(os.str().find("[1, 3, 2, 4]"), std::string::npos) << os.str();   // base: [1, 2, 3, 4]
}

TEST(A02Contract, GeluIsExactErfForm) {
    a02_expect_vals(torch::gelu(a02_t(ST::Float, {3}, {1.0, -1.0, 0.0})),
                    {0.8413447, -0.1586553, 0.0}, 1e-6);     // base: SiLU (0.731 at 1)
}

// ---- IndexOps -------------------------------------------------------------------------------

TEST(A02Contract, ScatterReadsSrcAtIndexCoordinates) {
    // PyTorch: self[index[i][j]][j] = src[i][j]; src is larger than index with another shape.
    Tensor src = a02_t(ST::Float, {4, 4}, a02_iota(16));
    Tensor index = a02_t(ST::Long, {2, 2}, {1, 0, 0, 1});
    Tensor self = at::zeros({2, 4});
    at::native::scatter_(self, 0, index, src);               // base: src read linearly
    a02_expect_vals(self, {4, 1, 0, 0, 0, 5, 0, 0});
    Tensor self2 = at::zeros({2, 4});
    at::native::scatter_add_(self2, 0, index, src);
    a02_expect_vals(self2, {4, 1, 0, 0, 0, 5, 0, 0});
}

TEST(A02Contract, ScatterReduceMeanIncludesSelf) {
    Tensor self = a02_t(ST::Float, {1}, {10});
    at::native::scatter_reduce_(self, 0, a02_t(ST::Long, {2}, {0, 0}), a02_t(ST::Float, {2}, {1, 1}), "mean");
    a02_expect_vals(self, {4});                              // (10 + 1 + 1) / 3; base: 6
}

TEST(A02Contract, MaskedSelectBroadcastsMask) {
    Tensor self = a02_t(ST::Float, {2, 4}, a02_iota(8));
    Tensor mask = a02_t(ST::Bool, {4}, {1, 0, 1, 1});
    a02_expect_vals(at::native::masked_select(self, mask), {0, 2, 3, 4, 6, 7});   // base: 3 values
}

TEST(A02Contract, BooleanIndexSelectsLeadingRows) {
    Tensor r = at::native::boolean_index(a02_t(ST::Float, {4, 3}, a02_iota(12)),
                                         a02_t(ST::Bool, {4}, {1, 0, 1, 0}));
    EXPECT_EQ(a02_shape(r), (std::vector<int64_t>{2, 3}));  // base: 2 scalars
    a02_expect_vals(r, {0, 1, 2, 6, 7, 8});
}

TEST(A02Contract, IndexSelectHonoursIndexStrides) {
    Tensor idx = a02_t(ST::Long, {4}, {3, 0, 1, 2}).slice(0, 0, 4, 2);    // [3, 1], stride 2
    a02_expect_vals(at::native::index_select(a02_t(ST::Float, {4}, {10, 11, 12, 13}), 0, idx),
                    {13, 11});                               // base: [13, 10]
}

TEST(A02Contract, NarrowSliceSizeArithmeticDoesNotOverflow) {
    const int64_t big = std::numeric_limits<int64_t>::max();
    EXPECT_ANY_THROW(at::native::narrow(at::zeros({4}), 0, 1, big));   // base: start+length wraps
    Tensor t = a02_t(ST::Float, {10}, a02_iota(10));
    Tensor s = at::native::slice(t, 0, 0, 10, big);          // base: size 0
    EXPECT_EQ(s.numel(), 1);
    a02_expect_vals(s, {0});
    a02_expect_vals(at::native::slice(t, 0, 3, 10, big - 1), {3});
}

TEST(A02Contract, SearchsortedPromotesValues) {
    a02_expect_vals(at::native::searchsorted(a02_t(ST::Double, {3}, {1, 2, 3}),
                                             a02_t(ST::Float, {2}, {2.5, 0.5}), false),
                    {2, 0});                                 // base: float values read as double
}

// ---- LinearAlgebra / einsum -----------------------------------------------------------------

TEST(A02Contract, MatmulFamilyRejectsMixedDtype) {
    const TensorOptions dbl = TensorOptions().dtype(ST::Double);
    EXPECT_ANY_THROW(at::native::bmm(at::ones({1, 2, 2}), at::ones({1, 2, 2}, dbl)));
    EXPECT_ANY_THROW(at::native::dot(at::ones({3}), at::ones({3}, dbl)));
    EXPECT_ANY_THROW(at::native::addmm(at::ones({2, 2}, dbl), at::ones({2, 2}), at::ones({2, 2})));
    EXPECT_ANY_THROW(at::native::matmul(at::ones({2, 2}), at::ones({2, 2}, dbl)));
}

TEST(A02Contract, SolveLstsqEinsumRejectMixedDtype) {
    Tensor Ad = a02_t(ST::Double, {2, 2}, {2, 0, 0, 2});
    EXPECT_ANY_THROW(at::native::solve(Ad, a02_t(ST::Float, {2}, {1, 1})));
    EXPECT_ANY_THROW(at::native::lstsq(Ad, a02_t(ST::Float, {2, 1}, {1, 1})));
    EXPECT_ANY_THROW(torch::einsum("ij,jk->ik", {at::ones({2, 2}), Ad}));
    EXPECT_ANY_THROW(at::einsum("ij,jk->ik", {at::ones({2, 2}), Ad}));
}

TEST(A02Contract, ElementwiseHelpersRejectMixedDtype) {
    Tensor f = a02_t(ST::Float, {3}, {1, 2, 3});
    Tensor d = a02_t(ST::Double, {3}, {1, 2, 3});
    const TensorOptions dbl = TensorOptions().dtype(ST::Double);
    EXPECT_ANY_THROW(at::native::isclose(f, d));
    EXPECT_ANY_THROW(at::native::lerp(f, d, Scalar(0.5)));
    Tensor idx = a02_t(ST::Long, {1}, {0});
    EXPECT_ANY_THROW(at::native::index_add(at::zeros({3, 2}), 0, idx, at::ones({1, 2}, dbl)));
    EXPECT_ANY_THROW(at::native::index_copy(at::zeros({3, 2}), 0, idx, at::ones({1, 2}, dbl)));
    EXPECT_ANY_THROW(at::native::masked_scatter(f, a02_t(ST::Bool, {3}, {1, 1, 1}), d));
    EXPECT_ANY_THROW(at::native::cartesian_prod({f, d}));
    // index_copy memcpy'd whole rows from a source of any shape.
    EXPECT_ANY_THROW(at::native::index_copy(at::zeros({4, 8}), 0, a02_t(ST::Long, {3}, {0, 1, 2}),
                                            at::ones({1, 8})));
}

TEST(A02Contract, BinaryHelpersPromote) {
    Tensor o = at::native::outer(a02_t(ST::Float, {2}, {1, 2}), a02_t(ST::Double, {2}, {3, 4}));
    EXPECT_EQ(o.dtype(), ST::Double);
    a02_expect_vals(o, {3, 4, 6, 8});
    Tensor k = at::native::kron(a02_t(ST::Double, {1, 1}, {2}), a02_t(ST::Float, {1, 2}, {3, 4}));
    EXPECT_EQ(k.dtype(), ST::Double);
    a02_expect_vals(k, {6, 8});
    Tensor h = at::native::hypot(a02_t(ST::Double, {1}, {3}), a02_t(ST::Float, {1}, {4}));
    EXPECT_EQ(h.dtype(), ST::Double);
    a02_expect_vals(h, {5});
    Tensor a2 = at::native::atan2(a02_t(ST::Float, {1}, {1}), a02_t(ST::Double, {1}, {1}));
    EXPECT_EQ(a2.dtype(), ST::Double);
    a02_expect_vals(a2, {std::atan2(1.0, 1.0)}, 1e-12);
}

TEST(A02Contract, EinsumValidatesSubscriptsAndContracts) {
    EXPECT_ANY_THROW(torch::einsum("ij->j", {at::zeros({2, 3, 4})}));   // rank mismatch
    Tensor a = a02_t(ST::Float, {2, 3, 4}, a02_iota(24));
    Tensor b = a02_t(ST::Float, {2, 5, 4}, a02_iota(40));
    Tensor r = torch::einsum("bij,bkj->bik", {a, b});
    ASSERT_EQ(a02_shape(r), (std::vector<int64_t>{2, 3, 5}));
    EXPECT_DOUBLE_EQ(a02_at(r, {0, 1, 2}), 214.0);
    Tensor x = a02_t(ST::Float, {2, 3}, a02_iota(6));
    Tensor y = a02_t(ST::Float, {3, 4}, a02_iota(12));
    a02_expect_vals(torch::einsum("ij,jk->k", {x, y}), {76, 91, 106, 121});
    a02_expect_vals(torch::einsum("ij,jk->", {x, y}), {394});
    // Implicit output of "ii" is the trace (a label repeated inside one operand is summed).
    a02_expect_vals(at::einsum("ii", {a02_t(ST::Float, {3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1})}), {3});
}

TEST(A02Contract, LstsqPinverseDegenerateShapes) {
    Tensor A = a02_t(ST::Float, {2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor x = at::native::lstsq(A, a02_t(ST::Float, {2, 1}, {1, 2}));   // under-determined
    EXPECT_EQ(a02_shape(x), (std::vector<int64_t>{3, 1}));
    a02_expect_vals(x, {-0.0555556, 0.1111111, 0.2777778}, 1e-3);          // minimum-norm solution
    Tensor x0 = at::native::lstsq(at::zeros({0, 3}), at::zeros({0, 1}));
    EXPECT_EQ(a02_shape(x0), (std::vector<int64_t>{3, 1}));
    a02_expect_vals(x0, {0, 0, 0});
    EXPECT_EQ(a02_shape(at::native::pinverse(at::zeros({0, 3}))), (std::vector<int64_t>{3, 0}));
}

TEST(A02Contract, LanczosRequiresEnoughIterations) {
    EXPECT_ANY_THROW(at::native::lanczos_svd(at::randn({6, 5}), 3, 2));
}

// ---- A02-014: OpsExpansion -----------------------------------------------------------------

TEST(A02Contract, PadNegativeCropsAndReflectBounds) {
    a02_expect_vals(at::native::pad(a02_t(ST::Float, {4}, {0, 1, 2, 3}), {-1, 0}), {1, 2, 3});
    Tensor p2 = at::native::pad(a02_t(ST::Float, {2, 3}, {0, 1, 2, 3, 4, 5}), {-1, 0, 0, 1});
    EXPECT_EQ(a02_shape(p2), (std::vector<int64_t>{3, 2}));
    a02_expect_vals(p2, {1, 2, 4, 5, 0, 0});                // base: [1, 3, 4, 5, 0, 0] + OOB write
    Tensor r = a02_t(ST::Float, {1, 1, 3}, {0, 1, 2});
    EXPECT_ANY_THROW(at::native::pad(r, {5, 0}, "reflect"));
    a02_expect_vals(at::native::pad(r, {2, 1}, "reflect"), {2, 1, 0, 1, 2, 1});
    EXPECT_ANY_THROW(at::native::pad(a02_t(ST::Float, {4}, {0, 1, 2, 3}), {-3, -2}));
}

TEST(A02Contract, UnfoldFoldWindowLayout) {
    Tensor w = at::native::unfold_window(a02_t(ST::Float, {3, 4}, a02_iota(12)), 0, 2, 1);
    EXPECT_EQ(a02_shape(w), (std::vector<int64_t>{2, 4, 2}));   // like Tensor.unfold(0, 2, 1)
    a02_expect_vals(w, {0, 4, 1, 5, 2, 6, 3, 7, 4, 8, 5, 9, 6, 10, 7, 11});
    Tensor wy = at::native::unfold_window(a02_t(ST::Float, {4, 3}, a02_iota(12)), 0, 2, 2);
    Tensor back = at::native::fold_window(wy, 0, 4, 2);     // non-overlapping windows: identity
    EXPECT_EQ(a02_shape(back), (std::vector<int64_t>{4, 3}));
    a02_expect_vals(back, a02_iota(12));
    EXPECT_ANY_THROW(at::native::fold_window(wy, 0, 4, 0));
}

TEST(A02Contract, CartesianProdKeepsContiguousCopiesAlive) {
    // Non-contiguous inputs whose contiguous copies exceed 4 KB (bucket-cached, not the
    // small-tensor arena): on the base the first copy was freed inside the loop and its block
    // reused for the second, so column 0 read the second input (use-after-free).
    const int64_t n = 1100;
    std::vector<double> av(static_cast<size_t>(2 * n)), bv(static_cast<size_t>(2 * n));
    for (int64_t i = 0; i < 2 * n; ++i) {
        av[static_cast<size_t>(i)] = static_cast<double>(i);
        bv[static_cast<size_t>(i)] = 100000.0 + static_cast<double>(i);
    }
    Tensor a = a02_t(ST::Float, {2 * n}, av).slice(0, 0, 2 * n, 2);   // 0, 2, 4, ...
    Tensor b = a02_t(ST::Float, {2 * n}, bv).slice(0, 0, 2 * n, 2);   // 100000, 100002, ...
    ASSERT_FALSE(a.is_contiguous());
    Tensor r = at::native::cartesian_prod({a, b});
    ASSERT_EQ(a02_shape(r), (std::vector<int64_t>{n * n, 2}));
    const float* rp = r.data_ptr<float>();
    EXPECT_EQ(rp[0], 0.0f);                // row 0 = (a[0], b[0])
    EXPECT_EQ(rp[1], 100000.0f);
    EXPECT_EQ(rp[3], 100002.0f);           // row 1 = (a[0], b[1])
    EXPECT_EQ(rp[2 * n], 2.0f);            // row n = (a[1], b[0])
    EXPECT_EQ(rp[2 * n + 1], 100000.0f);
}

TEST(A02Contract, IscloseInfinitySemantics) {
    a02_expect_vals(at::native::isclose(a02_t(ST::Float, {3}, {kInf, 5, kInf}),
                                        a02_t(ST::Float, {3}, {kInf, kInf, -kInf})),
                    {1, 0, 0});                              // base: [0, 1, 0]
}

TEST(A02Contract, FloorDivideMatchesPyTorch) {
    a02_expect_vals(at::native::floor_divide(a02_t(ST::Float, {3}, {1, -1, 7}),
                                             a02_t(ST::Float, {3}, {0.1, kInf, -2})),
                    {9, -1, -4});                            // base: [10, -0, -4]
}
