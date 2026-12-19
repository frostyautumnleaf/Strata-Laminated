# Looped Gemma 4 (strata-gemma `--loop-adapter`)

Status: engine support and tools are in; the trained adapters are not shipped yet (testing is paused). Read "What was measured" before relying on it.

## What it is
A looped Gemma 4 is the stock GGUF plus one small file (about 66 MB for E4B, under 1% of the 10.6 GB model). The core layers [12, 22) are visited twice
(virtual order 0..21, 12..21, 22..41); the second visit shares the weights, has its own KV cache, its own low-rank adapters, and a trained per-channel
gate: `x = x_in + gate * (layer(x_in) - x_in)`. The gate starts near 0, so the looped model starts as the stock one. Per-layer inputs (PLE) use the physical layer.
The core must end before the layers whose keys and values later layers reuse (22 and 23 on E4B).

    strata-gemma --model gemma-4-E4B-it.gguf --loop-adapter loop/gemma-4-e4b-loop.gguf [--loop-passes 1|2]

`GEN ... loop_passes=1` (per request) runs one pass: the repeated layers are skipped and the adapters of the other layers still apply.
`INFO` carries `loop_passes= loop_max_passes= loop_core=`.

## Making one
1. `tools/gemma_virtual_loop.py SRC.gguf virt.gguf --core 12 22 --passes 2` writes the training input (the core's tensors duplicated, gates added at 0.05).
2. Train a LoRA on `virt.gguf` with the autumn trainer (target modules `blk.N.attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down`, N >= 12; the trainer
   trains the `loop_gate` tensors too and writes `loop_gates.gguf`).
3. `tools/gemma_loop_pack.py --adapter adapter.gguf --gates loop_gates.gguf --core 12 22 --passes 2 --out loop/xxx.gguf` (F16 adapters).

## What was checked
- One pass through a loop file is bit-identical to the stock model (logits).
- The adapters match llama.cpp: stock GGUF + adapter in llama.cpp vs the engine, relative logit error 0.022 (the engine's own error against llama.cpp without an adapter is 0.02).
- The two-pass gate path was not compared against a reference; it is checked only through the trained model's behaviour below.

## What was measured (E4B Q8_K_XL, thinking on, temp 0.6; GSM8K test first 100, MATH-500 problems 300..359; one run each, so +-5 points is noise)
Training data: the model's own correct samples on GSM8K-train / MATH-500[0:300], shortest per prompt, sampled with a "think efficiently" system prompt (round 1), then again from the round-1 model (round 2).

| model | GSM8K acc | GSM8K thinking tok | MATH acc | MATH thinking tok |
|---|---|---|---|---|
| stock | 94% | 425 | 68% | 1363 |
| round 1, two passes | 96% | 236 (-44%) | 68% | 1120 (-18%) |
| round 1, one pass (same data, plain LoRA) | 94% | 243 | 73% | 1228 |
| round 2, two passes | 94% | 209 (-51%) | 73% | 1066 (-22%) |

The token reduction comes from the fine-tuning on short traces; the second pass gave no measurable gain over one pass with the same data (the gates stayed near 0.02-0.04),
and costs about +24% compute per token. The MATH reduction is below the 35% goal. The round-2 one-pass MATH numbers and later checkpoints were not finished.
