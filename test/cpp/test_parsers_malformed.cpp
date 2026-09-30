// ============================================================================
// test_parsers_malformed.cpp  —  A11 regression tests for serialization and
// model-parser robustness against malformed / hostile inputs.
//
// Covers audit signals R14 (GGUF bounds/arith/alignment/state/recursion) and
// R16 (PyTorch ZIP 32-bit fields, restricted unpickler, roundtrip), plus PTOR
// checkpoint hardening, PT8 span overflow, and Ollama path traversal.
//
// Each test asserts the FIXED behaviour: it fails/crashes on the pre-fix code
// and passes after the fix.
// ============================================================================

#include <gtest/gtest.h>

#include "torch/io/gguf_loader.h"
#include "torch/io/pt8_reader.h"
#include "torch/io/ollama.h"
#include "torch/serialization.h"
#include "torch/serialization_pytorch.h"
#include "aten/src/ATen/ATen.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace torch::io::gguf;

// ---- little-endian byte builders -------------------------------------------
static void put_u32(std::vector<uint8_t>& b, uint32_t v){ for(int i=0;i<4;i++) b.push_back((v>>(i*8))&0xFF); }
static void put_u64(std::vector<uint8_t>& b, uint64_t v){ for(int i=0;i<8;i++) b.push_back((v>>(i*8))&0xFF); }
static void put_str(std::vector<uint8_t>& b, const std::string& s){ put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

// GGUF value types / ggml types
enum { T_UINT32=4, T_STRING=8, T_ARRAY=9, T_UINT8=0 };
enum { GGML_F32=0, GGML_Q4_K=12 };

static std::string write_temp(const std::string& name, const std::vector<uint8_t>& bytes){
    std::string dir =
#ifdef _WIN32
        std::string(std::getenv("TEMP") ? std::getenv("TEMP") : ".");
#else
        "/tmp";
#endif
    std::string path = dir + "/a11_" + name;
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    f.close();
    return path;
}

static void put_kv_str(std::vector<uint8_t>& b, const std::string& k, const std::string& v){
    put_str(b, k); put_u32(b, T_STRING); put_str(b, v);
}
static void put_kv_u32(std::vector<uint8_t>& b, const std::string& k, uint32_t v){
    put_str(b, k); put_u32(b, T_UINT32); put_u32(b, v);
}
static void put_tinfo(std::vector<uint8_t>& b, const std::string& name,
                      const std::vector<uint64_t>& dims, uint32_t type, uint64_t offset){
    put_str(b, name); put_u32(b, (uint32_t)dims.size());
    for (auto d : dims) put_u64(b, d);
    put_u32(b, type); put_u64(b, offset);
}
static uint64_t align_up(uint64_t n, uint64_t a){ return ((n + a - 1)/a)*a; }

// header: magic 'GGUF', version 3, tensor_count, kv_count
static void put_header(std::vector<uint8_t>& b, uint64_t nt, uint64_t nkv){
    put_u32(b, 0x46554747u); put_u32(b, 3u); put_u64(b, nt); put_u64(b, nkv);
}

// ---------------------------------------------------------------------------
// GGUF: valid file loads and dequantizes correctly.
// ---------------------------------------------------------------------------
TEST(A11_GGUF, ValidFileLoads) {
    std::vector<uint8_t> b;
    put_header(b, 1, 1);
    put_kv_str(b, "general.architecture", "llama");
    put_tinfo(b, "blk.0.attn_q.weight", {2,2}, GGML_F32, 0);
    uint64_t pad = align_up(b.size(), 32) - b.size();
    b.insert(b.end(), pad, 0);
    float vals[4] = {1,2,3,4};
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(vals);
    b.insert(b.end(), vp, vp + 16);
    auto path = write_temp("valid.gguf", b);

    GGUFReader r;
    ASSERT_NO_THROW(r.open(path));
    auto t = r.load_tensor("blk.0.attn_q.weight");
    float* d = t.mutable_data_ptr<float>();
    EXPECT_FLOAT_EQ(d[0], 1.0f);
    EXPECT_FLOAT_EQ(d[3], 4.0f);
}

// R14: dims product overflows int64 -> must throw, not return a wrapped value.
TEST(A11_GGUF, DimsOverflowRejected) {
    std::vector<uint8_t> b;
    put_header(b, 1, 1);
    put_kv_str(b, "general.architecture", "llama");
    put_tinfo(b, "w", {(uint64_t)1<<60, (uint64_t)1<<60}, GGML_F32, 0);
    uint64_t pad = align_up(b.size(), 32) - b.size();
    b.insert(b.end(), pad, 0);
    b.insert(b.end(), 16, 0);
    auto path = write_temp("overflow_dims.gguf", b);
    GGUFReader r;
    EXPECT_THROW(r.open(path), std::exception);  // span/element validation rejects
}

// R14: tensor data extends beyond EOF -> open() must reject.
TEST(A11_GGUF, DataBeyondEofRejected) {
    std::vector<uint8_t> b;
    put_header(b, 1, 1);
    put_kv_str(b, "general.architecture", "llama");
    put_tinfo(b, "big", {1024,1024}, GGML_F32, 0);   // claims 4 MiB
    uint64_t pad = align_up(b.size(), 32) - b.size();
    b.insert(b.end(), pad, 0);
    b.insert(b.end(), 64, 0);                          // only 64 data bytes
    auto path = write_temp("beyond_eof.gguf", b);
    GGUFReader r;
    EXPECT_THROW(r.open(path), std::exception);
}

// R14: additive offset overflow must not yield an in-bounds pointer.
TEST(A11_GGUF, OffsetOverflowRejectedAtOpen) {
    std::vector<uint8_t> b;
    put_header(b, 1, 1);
    put_kv_str(b, "general.architecture", "llama");
    put_tinfo(b, "w", {2,2}, GGML_F32, (uint64_t)0 - 16);  // 2^64-16
    uint64_t pad = align_up(b.size(), 32) - b.size();
    b.insert(b.end(), pad, 0);
    b.insert(b.end(), 16, 0);
    auto path = write_temp("offset_overflow.gguf", b);
    GGUFReader r;
    EXPECT_THROW(r.open(path), std::exception);  // span validation catches it
}

// R14: general.alignment must be honoured (data at a 64-aligned offset).
TEST(A11_GGUF, CustomAlignmentHonored) {
    // Tune a filler kv so end-of-infos is 32-aligned but not 64-aligned.
    for (int fl = 0; fl < 200; ++fl) {
        std::vector<uint8_t> b;
        put_header(b, 1, 3);
        put_kv_str(b, "general.architecture", "llama");
        put_kv_u32(b, "general.alignment", 64);
        put_kv_str(b, "pad", std::string(fl, 'X'));
        put_tinfo(b, "w", {2,2}, GGML_F32, 0);
        if (b.size() % 64 != 32) continue;
        uint64_t pos = b.size();
        uint64_t do64 = align_up(pos, 64);
        b.insert(b.end(), do64 - pos, 0xAA);           // filler between 32- and 64-aligned
        float vals[4] = {1,2,3,4};
        const uint8_t* vp = reinterpret_cast<const uint8_t*>(vals);
        b.insert(b.end(), vp, vp + 16);
        auto path = write_temp("align.gguf", b);
        GGUFReader r;
        ASSERT_NO_THROW(r.open(path));
        EXPECT_EQ(r.data_offset, do64);
        auto t = r.load_tensor("w");
        float* d = t.mutable_data_ptr<float>();
        EXPECT_FLOAT_EQ(d[0], 1.0f);
        EXPECT_FLOAT_EQ(d[3], 4.0f);
        return;
    }
    FAIL() << "could not construct alignment fixture";
}

// R14: reopening a reader on a different file must clear stale index entries.
TEST(A11_GGUF, RepeatedOpenClearsState) {
    auto build_multi = [](int nt){
        std::vector<uint8_t> b;
        put_header(b, nt, 1);
        put_kv_str(b, "general.architecture", "llama");
        uint64_t off = 0;
        for (int i=0;i<nt;i++){ put_tinfo(b, "t"+std::to_string(i), {2,2}, GGML_F32, off); off += 16; }
        uint64_t pad = align_up(b.size(), 32) - b.size();
        b.insert(b.end(), pad, 0);
        b.insert(b.end(), (size_t)nt*16, 0);
        return b;
    };
    auto p3 = write_temp("multi3.gguf", build_multi(3));
    auto p1 = write_temp("multi1.gguf", build_multi(1));
    GGUFReader r;
    ASSERT_NO_THROW(r.open(p3));
    EXPECT_EQ(r.tensors.size(), 3u);
    ASSERT_NO_THROW(r.open(p1));
    EXPECT_EQ(r.tensors.size(), 1u);
    EXPECT_EQ(r.tensor_index.size(), 1u);          // no stale t1/t2
    EXPECT_FALSE(r.has_tensor("t2"));
}

// R14: deeply nested metadata arrays must be rejected (no stack overflow).
TEST(A11_GGUF, NestedArrayDepthRejected) {
    std::vector<uint8_t> b;
    put_header(b, 0, 2);
    put_kv_str(b, "general.architecture", "llama");
    put_str(b, "deep"); put_u32(b, T_ARRAY);
    const int DEPTH = 200;                          // > GGUF_MAX_ARRAY_DEPTH (64)
    for (int i=0;i<DEPTH;i++){ put_u32(b, T_ARRAY); put_u64(b, 1); }
    put_u32(b, T_UINT8); put_u64(b, 0);             // innermost empty
    auto path = write_temp("nested.gguf", b);
    GGUFReader r;
    EXPECT_THROW(r.open(path), std::exception);
}

// R14: quantized tensor whose element count isn't a block multiple -> reject.
TEST(A11_GGUF, QuantBlockMismatchRejected) {
    std::vector<uint8_t> b;
    put_header(b, 1, 1);
    put_kv_str(b, "general.architecture", "llama");
    put_tinfo(b, "qk", {100}, GGML_Q4_K, 0);        // 100 not multiple of 256
    uint64_t pad = align_up(b.size(), 32) - b.size();
    b.insert(b.end(), pad, 0);
    b.insert(b.end(), 144, 0);
    auto path = write_temp("q4k_bad.gguf", b);
    GGUFReader r;
    EXPECT_THROW(r.open(path), std::exception);
}

// R14: truncated header must throw cleanly.
TEST(A11_GGUF, TruncatedHeaderThrows) {
    std::vector<uint8_t> b; put_header(b, 1, 1);
    b.resize(12);                                   // mid counts
    auto path = write_temp("trunc.gguf", b);
    GGUFReader r;
    EXPECT_THROW(r.open(path), std::exception);
}

// ---------------------------------------------------------------------------
// R16: PyTorch ZIP writer/reader + restricted unpickler.
// ---------------------------------------------------------------------------
static at::Tensor mkf(std::vector<int64_t> shape, float base){
    auto t = at::empty(shape);
    float* d = t.mutable_data_ptr<float>();
    int64_t n=1; for(auto s:shape) n*=s;
    for (int64_t i=0;i<n;i++) d[i]=base+(float)i;
    return t;
}

// R16: our save_pytorch output must be readable by our load_pytorch (the broken
// GLOBAL byte-scan pre-pass rejected valid files with "unsafe class ...").
TEST(A11_PytorchZip, RoundTrip) {
    std::unordered_map<std::string, at::Tensor> sd;
    sd["a.weight"] = mkf({2,3}, 1.0f);
    sd["a.bias"]   = mkf({3}, 100.0f);
    std::string p = write_temp("rt.pt", {});
    ASSERT_TRUE(torch::save_pytorch(sd, p));
    std::unordered_map<std::string, at::Tensor> back;
    ASSERT_NO_THROW(back = torch::load_pytorch(p));
    ASSERT_EQ(back.size(), 2u);
    auto w = back.at("a.weight").contiguous();
    float* d = w.mutable_data_ptr<float>();
    double s=0; for(int i=0;i<6;i++) s+=d[i];
    EXPECT_DOUBLE_EQ(s, 1+2+3+4+5+6);
}

// R16: byteorder record must be exactly "little" (no newline) for torch compat.
TEST(A11_PytorchZip, ByteorderNoNewline) {
    std::unordered_map<std::string, at::Tensor> sd;
    sd["w"] = mkf({2,2}, 0.0f);
    std::string p = write_temp("bo.pt", {});
    ASSERT_TRUE(torch::save_pytorch(sd, p));
    torch::pt_pickle::ZipReader zr(p);
    std::string entry = zr.find_suffix("/byteorder");
    ASSERT_FALSE(entry.empty());
    auto d = zr.get(entry);
    std::string bo(reinterpret_cast<const char*>(d.first), d.second);
    EXPECT_EQ(bo, "little");
}

// R16: >65535 zip entries must be refused before writing a wrapped EOCD count.
TEST(A11_PytorchZip, TooManyEntriesRejected) {
    std::string p = write_temp("many.pt", {});
    torch::pt_pickle::ZipWriter zw(p);
    char two[2] = {1,2};
    // Add up to just under the limit quickly, then cross it.
    bool threw = false;
    try {
        for (int i = 0; i < 70000; ++i) zw.add_entry("data/"+std::to_string(i), two, 2);
        zw.finish();
    } catch (const std::exception&) { threw = true; }
    EXPECT_TRUE(threw);
}

// ---------------------------------------------------------------------------
// PTOR: roundtrip + malformed rejection + atomic save.
// ---------------------------------------------------------------------------
TEST(A11_PTOR, RoundTripStateDict) {
    torch::StateDict sd;
    sd["w"] = mkf({4,4}, 0.5f);
    std::string p = write_temp("sd.ptor", {});
    ASSERT_NO_THROW(torch::save_state_dict(sd, p));
    torch::StateDict back;
    ASSERT_NO_THROW(back = torch::load_state_dict(p));
    ASSERT_EQ(back.count("w"), 1u);
    auto a = sd["w"].contiguous(); auto b = back["w"].contiguous();
    float* da=a.mutable_data_ptr<float>(); float* db=b.mutable_data_ptr<float>();
    for (int i=0;i<16;i++) EXPECT_FLOAT_EQ(da[i], db[i]);
}

TEST(A11_PTOR, AtomicSavePreservesOldOnBadPath) {
    // Save a good checkpoint, then attempt to save to a path whose temp file
    // can't be created (directory doesn't exist). The original must survive.
    torch::StateDict sd; sd["w"] = mkf({2,2}, 7.0f);
    std::string good = write_temp("keep.ptor", {});
    ASSERT_NO_THROW(torch::save_state_dict(sd, good));
    // Bad destination: sub-dir that does not exist -> temp open fails.
    std::string bad = good + "/nope/x.ptor";
    EXPECT_THROW(torch::save_state_dict(sd, bad), std::exception);
    // Original still loads.
    torch::StateDict back;
    ASSERT_NO_THROW(back = torch::load_state_dict(good));
    EXPECT_EQ(back.count("w"), 1u);
}

TEST(A11_PTOR, NegativeDimRejected) {
    // Hand-craft a PTOR file with a negative dimension.
    std::vector<uint8_t> b;
    b.insert(b.end(), {'P','T','O','R'});
    put_u32(b, 1);            // version
    put_u64(b, 1);            // count
    put_u32(b, 1); b.push_back('w');       // name_len=1, name
    b.push_back((uint8_t)6); // dtype Float
    put_u32(b, 1);           // ndim=1
    put_u64(b, (uint64_t)(-1));  // size = -1
    auto path = write_temp("negdim.ptor", b);
    EXPECT_THROW(torch::load_state_dict(path), std::exception);
}

// ---------------------------------------------------------------------------
// PT8: span overflow must not produce an out-of-bounds pointer.
// ---------------------------------------------------------------------------
TEST(A11_PT8, SpanOverflowReturnsNull) {
    // Minimal PT8: 256-byte header + one record whose data_offset+data_size wrap.
    std::vector<uint8_t> b;
    put_u32(b, 0x00385450u);   // magic PT8\0
    put_u32(b, 1u);            // version
    put_u64(b, 0);             // flags
    put_u64(b, 256);           // tensor_table_offset (== header end)
    put_u64(b, 1);             // tensor_count
    b.resize(256, 0);          // pad header
    // one record: name_len=1 'w', type F32, ndims=0, data_offset=2^64-8,
    // data_size=64, row_stride=0, meta_len=0
    put_u32(b, 1); b.push_back('w');
    put_u32(b, 0);             // pt8_type F32
    put_u32(b, 0);             // n_dims
    put_u64(b, (uint64_t)0 - 8); // data_offset near UINT64_MAX
    put_u64(b, 64);            // data_size -> offset+size wraps
    put_u64(b, 0);             // row_stride
    put_u32(b, 0);             // meta_len
    auto path = write_temp("span.pt8", b);
    torch::io::PT8Reader r;
    ASSERT_TRUE(r.open(path));
    EXPECT_EQ(r.tensor_data("w"), nullptr);   // must reject, not wrap in-bounds
}

// ---------------------------------------------------------------------------
// Ollama: model name path traversal must be rejected.
// ---------------------------------------------------------------------------
TEST(A11_Ollama, PathTraversalRejected) {
    EXPECT_THROW(torch::io::ollama::resolve_model("../../../../etc/passwd:latest"),  // privacy-check: allow (синтетический путь в тесте traversal)
                 std::exception);
    EXPECT_FALSE(torch::io::ollama::is_safe_ollama_component(".."));
    EXPECT_FALSE(torch::io::ollama::is_safe_ollama_component("a/../b"));
    EXPECT_TRUE(torch::io::ollama::is_safe_ollama_component("qwen3"));
    EXPECT_TRUE(torch::io::ollama::is_safe_ollama_component("library/qwen3"));
}

}  // namespace
