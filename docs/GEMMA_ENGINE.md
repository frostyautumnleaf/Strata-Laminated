# strata-gemma: Gemma 4 and Muse-Glimmer

One CUDA program, `strata-gemma` (`engine/src/gemma`), reads a GGUF of **Gemma 4** (E2B / E4B shape, text and pictures) or **Muse-Glimmer** (dense 30B, text) and speaks the same
`--serve` line protocol as `strata-ling32`, so `serve/server.py` drives it with the same sampling keys, STAT / DONE lines, prefix reuse and `image=` keys
(`serve/gemma_kind.py` lists the differences).

```
cmake -S engine/src/gemma -B build-gemma -DGEMMA_CUDA_ARCH="86;89;120" -DCMAKE_BUILD_TYPE=Release && cmake --build build-gemma -j     # or -DSTRATA_BUILD_GEMMA=ON in the engine tree
python terminal/tools/gemma_adopt.py --model gemma-4-E4B-it-UD-Q8_K_XL.gguf --mmproj mmproj-BF16.gguf --engine build-gemma/strata-gemma --out ~/gemma-run
python terminal/serve/server.py --engine strata --config ~/gemma-run/run.json
```

## What the engine does

* Quantized matrix-vector kernels straight from the GGUF: Q8_0, Q4_0, Q4_K, Q5_K, Q6_K (dp4a on an int8-quantized activation) and F16 / BF16 / F32 (float path).  The weights are mapped from the
  file and uploaded once; no conversion step and no second copy on disk.
* Gemma 4: 42 layers, sliding-window (512, head 256, rope 10000) and full-attention layers (every 6th, head 512, rope 1e6 divided by `rope_freqs`), the last 18 layers share the K/V of the
  last sliding / full layer before them, per-layer embeddings (PLE), per-head q/k RMS norm and an unweighted V norm, GELU-tanh, final logit softcap 30, embedding scaled by sqrt(n_embd).
* Muse-Glimmer: 52 dense layers, 3 sliding : 1 full, rope (500000, adjacent pairs) on the sliding layers only (the full layers have no position encoding), a sigmoid gate on the attention
  output, post-norms with eps 1e-8, a parameter-free norm after the embedding, logit scale 0.196 and softcap 20.
* Attention: split-KV online softmax over a half-precision cache; sliding layers keep a ring of `window + max(chunk, 4096)` positions, so a request that shares a prefix with the last one
  rewinds instead of re-reading (`session_reuse=1`).
* Pictures (Gemma 4, `--mmproj`): the `gemma4v` tower (16 blocks, 12 heads, 16-pixel patches, 3x3 merge, 70..1120 tokens per picture) runs on the first card; the picture is resized to a
  multiple of 48 pixels (Catmull-Rom) and the template's `<|image|>` expands to `<|image>` + N x `<|image|>` + `<image|>`.
* Layers split over cards by free memory (`--gpu 0,1,2`, `--layer-split a,b,c`); Gemma 4 stays on one card because of the shared K/V.

## LoRA adapters (`--lora FILE [--lora-scale F]`)

An ordinary LoRA adapter GGUF (llama.cpp's format: `general.type=adapter`, `blk.N.<module>.weight.lora_a/_b`, `adapter.lora.alpha`; an Autumn Conditioning `adapter.gguf` is one) is applied
to the attention (`attn_q/k/v/output`) and feed-forward (`ffn_gate/up/down`) weights, on the GPU, next to the quantized weights (they are not merged).  Its scale is alpha/rank times
`--lora-scale`.  The adapter must be made for the same architecture; a tensor the engine cannot apply (vision tower, other modules) is an error, not silently left out.  Rank 64 at most.
On a looped model (`--loop-adapter`) the LoRA acts on every pass of a layer, and the two adapters of a module are stacked into one of the sum of their ranks.
Checked against llama.cpp with the same adapter (an Autumn Conditioning computer-use adapter, 28 prompt tokens, Q8_K_XL): the adapter changes the logits by 13.0% in both engines;
the engine's difference from llama.cpp is 2.06% with the adapter and 1.98% without, and the top five tokens of the last position are identical.
The `INFO` line says `lora=1`.  Pictures are not touched (the adapter is for the language model).  The vision path of an adapter that was trained with picture rows is the same as without it.

## Serve side

`serve/gemma_kind.py` (kind, end tokens `<turn|>` 106, `<eos>` 1, `<|tool_response>` 50), `serve/gemma_dialect.py` (thought channel -> reasoning, `<|tool_call>call:NAME{...}<tool_call|>` ->
the XML form `OutputParser` reads, the `enable_thinking` switch; thinking is on unless the config says `"thinking": "off"`), `frontend.GemmaOutputParser`, and the raw-text BPE of Gemma 4 in
`tools/strata_tokenizer.py` (`pre = gemma4`: split `[^\n]+|[\n]+`, spaces as U+2581, `<0xXX>` byte fallback; the merges file escapes newlines, `merges_escaped` in tokenizer.json).

## Checked against llama.cpp

| check | result |
| --- | --- |
| Gemma 4 E4B Q8_K_XL, 47 tokens, all positions | top-1 47/47, logit rel. error 0.021 |
| same, 900 tokens (past the 512 window, shared K/V) | top-1 99.6 %, rel. error 0.047 |
| picture features vs mtmd (480x480) | rel. error 0.0045, min cosine 0.99991 |
| Muse-Glimmer Q4_K_XL, first 4 layers (3 sliding + 1 full), 424 tokens | top-1 99.1 %, rel. error 0.0099 |
| same, 2700 tokens (ring cache past the 2048 window) | top-1 97.7 % (random text), rel. error 0.0104 |
| tokenizer vs `llama-tokenize`, 324 strings (ASCII, CJK, emoji, control, newline runs, specials) | identical ids |

Not checked: the full 52-layer Muse-Glimmer (the 4-layer slice was compared), the layer split over several cards, Q5_K / Q6_K kernels (no model in use needs them), the unused
audio tower of Gemma 4.
