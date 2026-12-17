# LoRA adapters (`--lora`)

Opt-in: run a llama.cpp GGUF LoRA adapter on a Qwen4-35B-A3B model. Without `--lora` nothing changes.

```bash
strata --pack <pack> --native <model.gguf> ... --lora adapter.gguf [--lora-scale 1.0]
```

In a run config, add it to `user_args` so that setup and the app keep it:

```json
"user_args": ["--lora", "/path/to/adapter.gguf"]
```

The adapter is applied while the model runs: `y += (alpha / rank) * scale * B (A x)`, llama.cpp's rule. The model file and the pack
are not changed. Conversations saved under one adapter (or scale) are not reused under another.

## What an adapter may change

| Matrices | llama.cpp names |
|---|---|
| State-space layers | `attn_qkv_gate` (or `attn_qkv`, `attn_gate`), `ssm_beta_alpha` (or `ssm_beta`, `ssm_alpha`), `ssm_out` |
| Attention layers | `attn_q`, `attn_k`, `attn_v`, `attn_output` |
| Every layer | `ffn_gate_inp`, `ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp` |

An adapter that changes anything else (routed experts, hyper-connections, embeddings, output, per-layer embeddings, the image
tower) is refused with the matrix's name, so that no adapter is applied in part. Entries for the file's drafting layer (`blk.40`)
are ignored when they are all zeros and refused otherwise. Activated LoRA (aLoRA) is refused.

## Limits

- The `q4_lite` build (`-DSTRATA_GEOMETRY=q4_lite`) on CUDA. HIP compiles the same code and has not been run. SYCL and Metal
  refuse the flag.
- Not with `--loop-adapter`, `--batch` or `--no-capture`.
- One adapter at a time.
- The draft layer (MTP) does not use the adapter. Its guesses are checked by the adapted model, so only the acceptance rate can
  change.

## Tests

`lora_gguf_test` (build with `-DSTRATA_BUILD_CONVERSATION_TESTS=ON`) checks the reader on synthetic files.

Compared with llama.cpp (CPU) on Qwen4-35B-A3B Q4_K_M, on one RTX 5070 Ti, with a rank-16 adapter of 310 matrices (attention,
state-space and shared expert) from a training run:

- A 783-token prompt, 24 greedy tokens with the adapter: the same tokens as llama.cpp. The mean difference of the top-5
  log-probabilities was 0.21, and 0.22 without any adapter.
- Fixed contexts, one matrix kind at a time: the change in log-probabilities that the adapter causes correlated with llama.cpp's
  change at 0.92 to 0.999 for every kind, the router through a synthetic adapter. Several kinds had to be scaled up (12x to
  200x) before their effect rose above the difference the two engines have without any adapter.
- With the attention, state-space and shared-expert matrices rewritten as BF16 in the model file (the layout of the Q8_K_XL
  files; the engine serves such matrices as Q8_0, another code path): the same 24 tokens as llama.cpp, correlation 0.99 for the
  whole adapter and 0.95 to 0.998 for one kind at a time, except `ssm_out`, run there only at 3x (0.88 to 0.91). The router
  was not run there.

Not measured: a Q8_K_XL file itself, more than one GPU (`--layer-split`), pictures, the Python server.
