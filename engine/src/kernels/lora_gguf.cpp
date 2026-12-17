// src/kernels/lora_gguf.cpp - see include/strata/kernels/lora_gguf.hpp
#include "strata/kernels/lora_gguf.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

namespace strata::kernels {
namespace {

enum class LayerKind { kAny, kGdn, kQsa };

// one hook a stored matrix feeds: `rows` of its output, in the order the merged matrix holds its parts
struct Part {
    LoopTarget target;
    int64_t in, out;
};

bool parts_of(const std::string& name, const LoraDims& d, std::vector<Part>& parts, LayerKind& kind) {
    const Part qkv{LoopTarget::kGdnQkv, d.n_embd, d.qkv}, z{LoopTarget::kGdnZ, d.n_embd, d.z};
    const Part alpha{LoopTarget::kGdnA, d.n_embd, d.v_heads}, beta{LoopTarget::kGdnB, d.n_embd, d.v_heads};
    kind = LayerKind::kGdn;
    if (name == "attn_qkv_gate") { parts = {qkv, z}; return true; }
    if (name == "attn_qkv") { parts = {qkv}; return true; }
    if (name == "attn_gate") { parts = {z}; return true; }
    if (name == "ssm_beta_alpha") { parts = {beta, alpha}; return true; }   // llama.cpp's merged order: beta first
    if (name == "ssm_beta") { parts = {beta}; return true; }
    if (name == "ssm_alpha") { parts = {alpha}; return true; }
    if (name == "ssm_out") { parts = {{LoopTarget::kGdnOut, d.z, d.n_embd}}; return true; }
    kind = LayerKind::kQsa;
    if (name == "attn_q") { parts = {{LoopTarget::kQsaQ, d.n_embd, d.q}}; return true; }
    if (name == "attn_k") { parts = {{LoopTarget::kQsaK, d.n_embd, d.kv}}; return true; }
    if (name == "attn_v") { parts = {{LoopTarget::kQsaV, d.n_embd, d.kv}}; return true; }
    if (name == "attn_output") { parts = {{LoopTarget::kQsaO, d.attn, d.n_embd}}; return true; }
    kind = LayerKind::kAny;
    if (name == "ffn_gate_inp") { parts = {{LoopTarget::kMoeGate, d.n_embd, d.n_expert}}; return true; }
    if (name == "ffn_gate_shexp") { parts = {{LoopTarget::kShGate, d.n_embd, d.n_ff_shexp}}; return true; }
    if (name == "ffn_up_shexp") { parts = {{LoopTarget::kShUp, d.n_embd, d.n_ff_shexp}}; return true; }
    if (name == "ffn_down_shexp") { parts = {{LoopTarget::kShDown, d.n_ff_shexp, d.n_embd}}; return true; }
    return false;
}

bool to_f32(const GgufFile& g, const TensorInfo& t, std::vector<float>& out, std::string& err) {
    const uint64_t n = t.elements();
    const uint64_t width = t.type == 0 ? 4 : (t.type == 1 || t.type == 30) ? 2 : 0;   // F32, F16, BF16
    if (width == 0) { err = t.name + " is " + t.type_name() + "; an adapter's tensors must be F32, F16 or BF16"; return false; }
    if (g.data_start() + t.offset + n * width > g.file_size()) { err = t.name + " runs past the end of the file"; return false; }
    const uint8_t* p = g.tensor_data(t);
    out.resize((size_t) n);
    for (uint64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        if (t.type == 0) {
            std::memcpy(&v, p + 4 * i, 4);
        } else {
            uint16_t h = 0;
            std::memcpy(&h, p + 2 * i, 2);
            if (t.type == 30) {
                const uint32_t u = (uint32_t) h << 16;
                std::memcpy(&v, &u, 4);
            } else {
                const uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
                v = e == 0 ? std::ldexp((float) m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float) (m | 0x400u), (int) e - 25);
                if (h & 0x8000u) v = -v;
            }
        }
        if (!std::isfinite(v)) { err = t.name + " holds a value that is not finite"; return false; }
        out[(size_t) i] = v;
    }
    return true;
}

uint64_t fnv1a(uint64_t h, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

bool read(const std::string& path, float scale, const LoraDims& d, LoraHost& out, std::string& err) {
    const GgufFile g(path);
    auto str = [&](const char* k) {
        const MetaValue* v = g.get(k);
        return v ? v->s : std::string();
    };
    if (str("general.type") != "adapter" || str("adapter.type") != "lora") {
        err = "not a llama.cpp LoRA adapter (general.type = adapter, adapter.type = lora): " + path;
        return false;
    }
    if (!str("general.architecture").empty() && str("general.architecture") != "qwen4exp") {
        err = "the adapter is for " + str("general.architecture") + ", not qwen4exp";
        return false;
    }
    if (g.get("adapter.alora.invocation_tokens")) { err = "activated (aLoRA) adapters are not supported"; return false; }
    const float alpha = g.get("adapter.lora.alpha") ? (float) g.get("adapter.lora.alpha")->num() : 0.0f;
    if (!std::isfinite(alpha) || !std::isfinite(scale)) { err = "adapter.lora.alpha and the scale must be finite"; return false; }

    std::set<std::pair<int64_t, int>> seen;
    size_t used = 0;
    for (const TensorInfo& ta : g.tensors()) {
        static const std::string kA = ".weight.lora_a", kB = ".weight.lora_b";
        const std::string& n = ta.name;
        if (n.size() > kB.size() && n.compare(n.size() - kB.size(), kB.size(), kB) == 0) continue;   // read with its A
        if (n.size() <= kA.size() || n.compare(n.size() - kA.size(), kA.size(), kA) != 0) {
            err = "unexpected tensor in the adapter: " + n;
            return false;
        }
        const std::string stem = n.substr(0, n.size() - kA.size());
        const TensorInfo* tb = g.find(stem + kB);
        if (!tb) { err = n + " has no " + stem + kB; return false; }
        used += 2;

        char* end = nullptr;
        const long long layer = stem.rfind("blk.", 0) == 0 ? std::strtoll(stem.c_str() + 4, &end, 10) : -1;
        std::vector<Part> parts;
        LayerKind kind = LayerKind::kAny;
        if (layer < 0 || !end || *end != '.' || !parts_of(end + 1, d, parts, kind)) {
            err = "the adapter changes " + stem +
                  ", which this engine cannot adapt (only the state-space and attention projections, the router and the shared expert)";
            return false;
        }
        if (ta.shape.size() != 2 || tb->shape.size() != 2 || ta.shape[1] != tb->shape[0] || ta.shape[1] == 0) {
            err = stem + ": lora_a and lora_b do not form a low-rank pair";
            return false;
        }
        const int64_t rank = (int64_t) ta.shape[1], in = (int64_t) ta.shape[0], rows = (int64_t) tb->shape[1];
        std::vector<float> a, b;
        if (!to_f32(g, ta, a, err) || !to_f32(g, *tb, b, err)) return false;

        if (layer >= d.n_layers) {   // llama.cpp's in-file drafting block: this engine never runs it from the model file
            for (float v : b)
                if (v != 0.0f) {
                    err = "the adapter changes " + stem + ", a layer past the " + std::to_string(d.n_layers) + " this engine runs";
                    return false;
                }
            ++out.skipped_zero;
            continue;
        }
        const bool qsa = layer % d.qsa_interval == d.qsa_interval - 1;
        if ((kind == LayerKind::kQsa && !qsa) || (kind == LayerKind::kGdn && qsa)) {
            err = stem + ": layer " + std::to_string(layer) + " has no such matrix in this model";
            return false;
        }
        int64_t want = 0;
        for (const Part& p : parts) want += p.out;
        if (in != parts.front().in || rows != want) {
            err = stem + " is " + std::to_string(in) + " -> " + std::to_string(rows) + ", the model's matrix is " +
                  std::to_string(parts.front().in) + " -> " + std::to_string(want);
            return false;
        }
        const float s = (alpha != 0.0f ? alpha / (float) rank : 1.0f) * scale;
        size_t row0 = 0;
        for (const Part& p : parts) {
            if (!seen.insert({layer, (int) p.target}).second) { err = stem + ": the matrix is adapted twice"; return false; }
            LoraHostPair h;
            h.layer = layer;
            h.target = (int) p.target;
            h.in_dim = (int) in;
            h.out_dim = (int) p.out;
            h.rank = (int) rank;
            h.a = a;
            h.b_eff.assign(b.begin() + (std::ptrdiff_t) (row0 * (size_t) rank), b.begin() + (std::ptrdiff_t) ((row0 + (size_t) p.out) * (size_t) rank));
            for (float& v : h.b_eff) v *= s;
            row0 += (size_t) p.out;
            if (h.rank > out.max_rank) out.max_rank = h.rank;
            if (h.in_dim > out.max_in_dim) out.max_in_dim = h.in_dim;
            out.pairs.push_back(std::move(h));
        }
    }
    if (used != g.tensors().size()) { err = "the adapter holds a lora_b without its lora_a"; return false; }
    if (out.pairs.empty()) { err = "the adapter changes nothing"; return false; }

    uint64_t k = 1469598103934665603ull;
    for (const LoraHostPair& h : out.pairs) {
        const int64_t id[4] = {h.layer, h.target, h.rank, h.out_dim};
        k = fnv1a(k, id, sizeof id);
        k = fnv1a(k, h.a.data(), h.a.size() * sizeof(float));
        k = fnv1a(k, h.b_eff.data(), h.b_eff.size() * sizeof(float));
    }
    out.key = k < 2 ? k + 2 : k;
    return true;
}

}  // namespace

bool lora_gguf_read(const std::string& path, float scale, const LoraDims& dims, LoraHost& out, std::string& err) {
    out = LoraHost{};
    if (dims.n_layers <= 0 || dims.qsa_interval <= 0) { err = "no model shape to check the adapter against"; return false; }
    try {
        return read(path, scale, dims, out, err);
    } catch (const std::exception& e) {
        err = std::string("cannot read the adapter: ") + e.what();
        return false;
    }
}

}  // namespace strata::kernels
