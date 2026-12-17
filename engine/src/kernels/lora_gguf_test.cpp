// src/kernels/lora_gguf_test.cpp - the --lora reader (synthetic adapters, no model, no GPU).
//
//   1. llama.cpp's merged matrices are split by rows in its order (qkv then gate; beta then alpha), B carries
//      alpha / rank * scale, and the key changes with the numbers;
//   2. a layer past the trunk (the in-file drafting block) is ignored only while its B is all zeros;
//   3. refused by name or reason: a matrix no hook covers, wrong dimensions, a state-space matrix on an attention
//      layer, a lora_a without its lora_b, a matrix adapted twice, a file that is not a LoRA adapter.
#include "strata/kernels/lora_gguf.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using strata::kernels::LoopTarget;
using strata::kernels::LoraDims;
using strata::kernels::LoraHost;
using strata::kernels::LoraHostPair;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Tensor {
    std::string name;
    uint64_t ne0, ne1;           // GGUF order: lora_a is [in, rank], lora_b is [rank, out]
    std::vector<float> data;
};

// A GGUF v3 adapter with F32 tensors, 32-byte alignment.
std::string write_adapter(const std::vector<Tensor>& ts, float alpha, const char* type = "adapter") {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, 4);             // n_kv
    const auto kv_str = [&](const char* k, const char* v) { put_str(b, k); put<uint32_t>(b, 8); put_str(b, v); };
    kv_str("general.type", type);
    kv_str("general.architecture", "qwen4exp");
    kv_str("adapter.type", "lora");
    put_str(b, "adapter.lora.alpha"); put<uint32_t>(b, 6); put<float>(b, alpha);
    uint64_t off = 0;
    for (const Tensor& t : ts) {
        put_str(b, t.name);
        put<uint32_t>(b, 2);
        put<uint64_t>(b, t.ne0);
        put<uint64_t>(b, t.ne1);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, off);
        off += (t.data.size() * 4 + 31) / 32 * 32;
    }
    b.resize((b.size() + 31) / 32 * 32, 0);
    for (const Tensor& t : ts) {
        for (float v : t.data) put<float>(b, v);
        b.resize((b.size() + 31) / 32 * 32, 0);
    }
    const auto path = std::filesystem::temp_directory_path() / "strata_lora_gguf_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path.string();
}

// 4 layers, every second one attention (layers 1 and 3).
LoraDims dims() {
    LoraDims d;
    d.n_embd = 4; d.n_layers = 4; d.qsa_interval = 2;
    d.qkv = 6; d.z = 3; d.v_heads = 2;
    d.q = 8; d.kv = 2; d.attn = 4;
    d.n_expert = 5; d.n_ff_shexp = 7;
    return d;
}

// The pair of `name` with rank 2 and in -> out; B's row r holds base + r.
std::vector<Tensor> pair(const std::string& name, uint64_t in, uint64_t out, float base = 1.0f) {
    const uint64_t rank = 2;
    Tensor a{name + ".lora_a", in, rank, std::vector<float>((size_t) (in * rank), 0.5f)};
    Tensor b{name + ".lora_b", rank, out, {}};
    for (uint64_t r = 0; r < out; ++r)
        for (uint64_t k = 0; k < rank; ++k) b.data.push_back(base == 0.0f ? 0.0f : base + (float) r);
    return {a, b};
}

std::vector<Tensor> join(std::vector<Tensor> x, const std::vector<Tensor>& y) {
    x.insert(x.end(), y.begin(), y.end());
    return x;
}

const LoraHostPair* find(const LoraHost& h, int64_t layer, LoopTarget t) {
    for (const LoraHostPair& p : h.pairs)
        if (p.layer == layer && p.target == (int) t) return &p;
    return nullptr;
}

bool refused(const std::vector<Tensor>& ts, const char* needle, const char* type = "adapter") {
    LoraHost h;
    std::string err;
    const bool ok = strata::kernels::lora_gguf_read(write_adapter(ts, 8.0f, type), 1.0f, dims(), h, err);
    if (ok || err.find(needle) == std::string::npos) {
        std::printf("    got: %s\n", ok ? "(accepted)" : err.c_str());
        return false;
    }
    return true;
}
}  // namespace

int main() {
    std::printf("lora_gguf_test\n");

    {
        const auto ts = join(pair("blk.0.attn_qkv_gate.weight", 4, 9), pair("blk.2.ssm_beta_alpha.weight", 4, 4));
        const std::string path = write_adapter(join(ts, pair("blk.1.attn_output.weight", 4, 4)), 8.0f);
        LoraHost h;
        std::string err;
        const bool ok = strata::kernels::lora_gguf_read(path, 0.5f, dims(), h, err);
        check(ok, "a merged-name adapter is read");
        if (!ok) std::printf("    %s\n", err.c_str());
        const LoraHostPair* qkv = find(h, 0, LoopTarget::kGdnQkv);
        const LoraHostPair* z = find(h, 0, LoopTarget::kGdnZ);
        const LoraHostPair* beta = find(h, 2, LoopTarget::kGdnB);
        const LoraHostPair* alpha = find(h, 2, LoopTarget::kGdnA);
        check(h.pairs.size() == 5 && qkv && z && beta && alpha && find(h, 1, LoopTarget::kQsaO), "five hooks from three pairs");
        const float s = 8.0f / 2.0f * 0.5f;   // alpha / rank * scale
        check(qkv && qkv->out_dim == 6 && qkv->b_eff.front() == 1.0f * s && qkv->b_eff.back() == 6.0f * s, "qkv: the first 6 rows");
        check(z && z->out_dim == 3 && z->b_eff.front() == 7.0f * s && z->b_eff.back() == 9.0f * s, "gate: the last 3 rows");
        check(beta && beta->b_eff.front() == 1.0f * s && alpha && alpha->b_eff.front() == 3.0f * s, "beta rows first, then alpha");
        LoraHost other;
        check(strata::kernels::lora_gguf_read(path, 1.0f, dims(), other, err) && other.key != h.key && h.key >= 2,
              "another scale gives another cache key");
    }
    {
        const auto trunk = pair("blk.0.ssm_out.weight", 3, 4);
        const std::string path = write_adapter(join(trunk, pair("blk.4.attn_q.weight", 4, 8, 0.0f)), 8.0f);
        LoraHost h;
        std::string err;
        check(strata::kernels::lora_gguf_read(path, 1.0f, dims(), h, err) && h.pairs.size() == 1 && h.skipped_zero == 1,
              "an all-zero matrix past the trunk is ignored");
        check(refused(join(trunk, pair("blk.4.attn_q.weight", 4, 8)), "past the 4"), "a nonzero one is refused");
    }
    check(refused(pair("blk.0.ffn_gate_exps.weight", 4, 5), "cannot adapt"), "routed experts are refused by name");
    check(refused(pair("output.weight", 4, 5), "cannot adapt"), "the output matrix is refused");
    check(refused(pair("blk.0.ssm_out.weight", 4, 4), "the model's matrix is"), "wrong dimensions are refused");
    check(refused(pair("blk.1.ssm_out.weight", 3, 4), "no such matrix"), "a state-space matrix on an attention layer is refused");
    check(refused({pair("blk.0.ssm_out.weight", 3, 4)[0]}, "has no"), "lora_a without lora_b is refused");
    check(refused(join(pair("blk.0.attn_qkv_gate.weight", 4, 9), pair("blk.0.attn_gate.weight", 4, 3)), "adapted twice"),
          "a matrix adapted twice is refused");
    check(refused(pair("blk.0.ssm_out.weight", 3, 4), "not a llama.cpp LoRA adapter", "model"), "a model file is refused");

    std::filesystem::remove(std::filesystem::temp_directory_path() / "strata_lora_gguf_test.gguf");
    std::printf(g_fail ? "FAILED (%d)\n" : "passed\n", g_fail);
    return g_fail ? 1 : 0;
}
