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
* Pictures (Gemma 4, `--mmproj`): the `gemma4v` tower (16 blocks, 12 heads, 16-pixel patches, 3x3 merge, 70..1120 tokens per picture) runs on the first card (`--vision-gpus 1,2` puts a copy of the tower on helper cards too; pictures go to whichever card would finish one first); the picture is resized to a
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

## MTP: multi-token prediction (`--mtp DRAFTER.gguf [--mtp-draft N] [--mtp-min-p P]`)

Gemma 4 E2B/E4B come with a small drafter (`mtp-gemma-4-E4B-it.gguf`, architecture `gemma4-assistant`, 78M parameters: 4 layers of width 256).  It has no keys and values of its own: its sliding layers
read the cache of the model's last sliding layer and its full layer reads the cache of the last full one (layers 22 and 23 of the E4B), and it is fed the embedding of the last token joined with the model's
hidden state (after the final norm) of the row before it.  Every guess of a round is made at the same position, as in the reference implementation (llama.cpp's `gemma4-assistant`, read for this, not
modified).  The engine drafts `--mtp-draft` tokens (default 3), then runs the model once over [last token, guesses] and samples every row with the request's own sampler: each token is a draw from the
model's own distribution, a guess only decides whether the next row was already computed.  So the text has the model's distribution at any temperature (not an approximation like rejection sampling
with the drafter's distribution); at temperature 0 the stream is the plain one except where two tokens are within float noise of a tie (a row of 4 and a row of 1 are not summed in exactly the same order):
checked on 4 prompts of 400 tokens, 2 identical, the others first differ at token 249 and 264 where the top two logits were 0.007 and 0.086 apart.
It needs the whole model on one card and is refused with `--loop-adapter`.  `GEN ... mtp=0` turns it off for a request, `INFO` says `mtp=1 mtp_draft=N`, `STAT` ends with `mtp_drafted=` `mtp_accepted=`.
RTX 5070 Ti, E4B Q8_K_XL, 400 generated tokens: plain 91 tok/s; MTP with 2 / 3 / 4 / 6 guesses 137 / 142 / 123 / 110 tok/s (acceptance 52 / 43 / 38 / 25 %), so 3 is the default;
with the computer-use LoRA loaded (an unmerged adapter costs speed): plain 68, MTP 104-127 tok/s.  Prompt pictures are fine (they are in the cache like any token).

## Speed of a long prompt (tensor cores)

An agent step is a prompt of ~1800 tokens (four 1296x720 pictures at ~420 tokens each) and ~20 generated tokens, so prompt reading and picture encoding decide the latency, not decoding.

* A product with 32 or more columns (a prompt chunk, the picture tower) does not use the mat-vec kernels: the weight is dequantized to fp16 (a LoRA adapter of rank <= 32 is merged into it while it is built) and multiplied
  with cuBLAS (fp16 in, fp32 accumulate). Activations carry a per-row power-of-two scale. The 262144-row output head stays on the mat-vec kernels. Against an exact fp32 product this is closer than the quantized
  path was: mean logit error 0.12% against 1.36% (top-1 agreement 100% against 98.9%); with the LoRA 0.15% against 1.17%.
* Prompt attention (`launch_attention_tc`) and the picture tower's attention are batched cuBLAS products (scores, a masked softmax kernel, probabilities times V); the logits stay within 0.11% of the scalar kernel.
* `--chunk N` (default 256): a wider chunk keeps the tensor cores busier; 2048 is the fastest measured (a chunk above 512 used to overrun the attention scratch buffer, which is fixed). The text before the first
  picture is read as a chunk of its own while the cards encode the pictures; the prompt waits for a picture only when it reaches its rows.
* Switches for checking: `GEMMA_NO_GEMM=1` (the old kernels), `GEMMA_ATT_OLD=1` (the scalar attention), `GEMMA_GEMM_FP32=1` (exact fp32, also merges the LoRA in fp32), `GEMMA_GEMM_CHECK=1` (compares each product
  with the old kernels), `GEMMA_VIS_OLD=1`, `GEMMA_PROF=1` (time per kind of operation, printed at exit), `GEMMA_TRACE=1` (one `[trace]` line per request: pictures, prompt, decode).
* Measured, one agent step (4 pictures, 1795 prompt tokens, 19 generated, LoRA + MTP): RTX 5070 Ti 5.6 s -> 1.2 s; RTX 3060 (card 0 for the model, cards 1 and 2 for pictures) 16.4 s -> 2.0 s.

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
