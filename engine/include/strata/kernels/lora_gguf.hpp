// include/strata/kernels/lora_gguf.hpp - a llama.cpp GGUF LoRA adapter (general.type = adapter, adapter.type = lora)
// read into the per-projection pairs the adapter hooks apply (loop_adapter.hpp): y += B_eff (A x), B_eff = B * (alpha / rank) * scale,
// which is llama.cpp's own rule (alpha 0: B * scale).  Host only, no CUDA.  --lora FILE [--lora-scale F].
//
// Accepted: the dense projections a hook exists for (the state-space qkv / z / alpha / beta / out, the attention
// q / k / v / output, the router and the shared expert), in llama.cpp's merged names (attn_qkv_gate, ssm_beta_alpha)
// or split ones.  Anything else (routed experts, hyper-connections, embeddings, output, per-layer embeddings, the image
// tower) is refused by name: an adapter that is applied in part gives wrong answers that look right.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::kernels {

/// The model's shape, as far as an adapter's tensors must agree with it.
struct LoraDims {
    int64_t n_embd = 0, n_layers = 0, qsa_interval = 0;
    int64_t qkv = 0, z = 0, v_heads = 0;          ///< state-space: conv channels, value width, time-step heads
    int64_t q = 0, kv = 0, attn = 0;              ///< attention: n_head*2*head_dim, n_head_kv*head_dim, n_head*head_dim
    int64_t n_expert = 0, n_ff_shexp = 0;
};

struct LoraHostPair {
    int64_t layer = 0;
    int target = 0;                    ///< a LoopTarget
    int in_dim = 0, out_dim = 0, rank = 0;
    std::vector<float> a;              ///< [rank, in_dim]
    std::vector<float> b_eff;          ///< [out_dim, rank], scaled
};

struct LoraHost {
    std::vector<LoraHostPair> pairs;
    uint64_t key = 0;                  ///< identifies the adapter's numbers (>= 2): conversations saved under another are not reused
    int max_rank = 0, max_in_dim = 0;
    int skipped_zero = 0;              ///< tensor pairs of layers past the trunk whose B is all zeros (no effect)
};

/// False with `err` on a file that is not a LoRA adapter for this model, or that changes anything the hooks cannot.
bool lora_gguf_read(const std::string& path, float scale, const LoraDims& dims, LoraHost& out, std::string& err);

}  // namespace strata::kernels
