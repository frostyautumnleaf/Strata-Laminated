# Qwen4-35B-A3B on 3x Tesla V100 (q4_lite)

Qwen4-35B-A3B is the first public model on the `qwen4exp` architecture at the `q4_lite` shape.  The engine has the
shape (`-DSTRATA_GEOMETRY=q4_lite`); Unsloth's published files are used as they are (section 2).  This page is the recipe that
ran on 3x V100-PCIE-16GB (GPUs 1-3, 48 GiB total), CUDA 12.6, engine 0.1.73.

## 1. Build

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite --target strata -j 10
```

## 2. The pack

Unsloth's files are used as published (UD-Q4_K_XL and the other UD quants of the same layout): no converted copy of the
model is written.  The pack is the usual small index beside it, as for Unsloth's Flash-Next files:

```sh
python terminal/tools/iq_pack.py \
    --gguf Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out pack-q4-35b --compat-bf16
```

The published file is `block_count` 41 (40 trunk + the in-file MTP block `blk.40`) and uses llama.cpp's merged tensors
(`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).  The engine and the packer show each merged trunk tensor as its
parts, in place: a part is a run of whole rows of the stored tensor, the same bytes at an offset.  `blk.40` stays as
stored and is not packed.

(`terminal/tools/qwen4_split_gguf.py`, which wrote a split 40-block copy of the file, is no longer needed.)

## 3. Run

```JSON
{
 "exe": "build-q4lite/strata",
 "args": ["--pack", "pack-q4-35b",
          "--native", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
          "--expert-profile", "expert-profile.bin",
          "--expert-cache", "auto", "--prefill", "4096",
          "--max-context", "32768", "--kv", "fp16",
          "--spec", "2", "--vram-reserve-mib", "512"],
 "env": {"STRATA_NO_ARENA_THP": "1"}
}
```

`--native` names shard 1; the engine finds the other shard and the n-gram table (`per_layer_token_embd.weight`) in it.

The expert profile is a uniform 40 x 256 ranking (the pack's table; `tools/make_profile.py --no-base --n-layer 40 --n-expert 256`).
On one card add no `gpu` / `layer_split` keys; the 3x V100 runs below used `"gpu": [1, 2, 3], "layer_split": "auto"`.

## 4. Measured

3x V100-PCIE-16GB, layer split 12/14/14 (0-11, 12-25, 26-39), `--kv fp16`, `--prefill 4096`, Q4_K_M.
`tools/strata_bench.py`, 2 runs, thinking off:

| Test | Result |
| --- | --- |
| chat decode (100 tokens) | 100.6-104.3 tok/s, first token 0.30-0.42 s |
| 4K prompt | 2,550-2,626 tok/s, first token 1.55-1.60 s |
| 16K prompt | 4,490-4,756 tok/s, first token 3.41-3.61 s |
| agent turn decode | 98.8 tok/s median, cache hit 70.7% |

Native context (`--max-context 1048576 --kv int8 --kv-resident 20480`): 1,048,576 cells live; a 1,035,830-token
prompt answered its needle correctly after reading 560,694 new tokens at 2,883 tok/s (475,136 reused), 110 tok/s
decode.  480,822-token prompt: 4,583 tok/s, 87 s.  94,518-token prompt: 6,327 tok/s, 15 s.  Pinned K/V for the full
context is 3.09 GiB.

Raw report: [2026-12-03-qwen4-35b-a3b-3x-v100](bench-results/2026-12-03-qwen4-35b-a3b-3x-v100/README.md).

## 5. Not yet

- **MTP drafting.** The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` sidecar is a 41-block `qwen4exp` file whose
  block uses `nextn.hc_head_down/up/norm`; the current runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout.  The
  engine runs without it (`--spec 2` still gives lookup drafting; 2-5 drafts/check accepted on the probes above).
- **KV formats.** `--kv fp16|int8|fp8|k8v4|q4_0`. Only the 10 full-attention layers have a cache (2 KV heads x 256), so the cache is small: per token 20,480 B in fp16,
  10,560 B in int8 and fp8 (one fp16 scale per 64 values), 8,160 B in k8v4 (int8 K, rotated 4-bit V), 5,760 B in q4_0; at 32K tokens 0.62 / 0.32 / 0.32 / 0.25 / 0.18 GiB, at 256K 5.0 / 2.6 / 2.6 / 2.0 / 1.4 GiB.
  fp8 is E4M3 with the int8 pool layout (CUDA, builds with the q4_lite geometry). Measured on UD-Q4_K_XL (RTX A6000, 36 probes, KL against the fp16-KV run of the same engine):
  int8 0.0070, fp8 0.0080, k8v4 0.0101, q4_0 0.0113; the needle at 4K and 32K is found in every format; int8 prompt processing is the fastest (3,604 against 2,841 tok/s at 32K), decode is the same within noise.
  The recommended default for this path is int8.

## 6. Multi-GPU and parallel slots (all measured)

Every run is `--kv int8`, thinking off, GPUs 1-3 (GPU 0 stays on the production NAMD job), stock `strata_bench.py`
suite unless marked "concurrency" (8 simultaneous 128-token requests through `/v1/chat/completions`).

### Default suite, one request at a time (c=1), 256K context

| Cards | chat decode | 4K prompt | 16K prompt | agent decode |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 101.7 tok/s (TTFT 0.28 s) | 2,548 tok/s (1.61 s) | 4,083 tok/s (3.98 s) | 96.7 tok/s |
| 1x V100 | 77.8 tok/s | 2,498 tok/s | 2,606 tok/s | 81.0 tok/s |

Raw reports: [2x V100](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100/README.md),
[1x V100](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100/README.md).

### Parallel streams (3x V100)

| Config | Total KV | Per stream | Aggregate decode | Per stream |
| --- | ---: | ---: | ---: | ---: |
| 4 slots, 256K total | 262,144 | 65,536 | 166.6 tok/s | 47-72 tok/s |
| 8 slots, 256K total (mini) | 262,144 | 32,768 | 205.0 tok/s | 28-50 tok/s |
| 8 slots, 1M total | 1,048,576 | 131,072 | 200.2 tok/s | 24-51 tok/s |

The 8-slot 1M run keeps the K/V in 1.29 GiB of pinned RAM per slot (10.3 GiB total), the expert arena in
RAM, and lands at 10.2 / 11.5 / 13.1 GiB of the three cards' 16 GiB.  Two cards at the same 256K/8 slots:
218.5 tok/s aggregate, 13.9 / 14.5 GiB used.

## 7. 2M total KV across 8 streams (optimization pass)

Target: 8 slots x 262,144 cells = 2,097,152 total, int8 KV, KV pinned in RAM, prefill strong, decode good for
several users.  Config: `strata-qwen4-35b-a3b-2m-8s.json` (8 slots, `--kv int8 --kv-resident 20480
--prefill 2048 --no-prefill-borrow --vram-reserve-mib 256`, `STRATA_BATCH_DECODE_SHARE=2.0`, GPUs 1-3).

`--expert-cache auto` fits **all 10,240 profiled pairs** (3,072 + 3,584 + 3,584 slots, 5.31 / 6.34 / 7.11 GiB), so
no expert misses are left to buy with VRAM; the free 2.4-4.5 GiB per card is prompt-path headroom.  Cards sit at
11.5 / 12.8 / 13.6 GiB of 16.

### Long decode (512 new tokens each)

| Streams | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 | 145-181 tok/s | 62-75 tok/s (one outlier at 42) |
| 8 | 224-250 tok/s | 35-58 tok/s |

c=4 is the per-stream sweet spot (62-75 tok/s, the 50-60 target at 256K context); c=8 trades per-stream for
aggregate throughput.

### One reader + writers (45K-token prompt while 3 streams decode)

The reader runs at ~5,900 tok/s (7.5 s for 44.6K tokens) and the writers fall to 9-33 tok/s during it (aggregate
28-65 across runs).  This is compute contention, not expert-cache thrash: every expert is resident.  Tried and
measured, none fixed it: `--batch-groups 2` (worse solo), `--prefill 8192` (same prompt speed, worse solo),
`STRATA_BATCH_DECODE_SHARE=2.0` + `--no-prefill-borrow` (no gain here).  Interleaving decode inside a prefill
chunk is the next engine change, not a flag.

## 8. Production profile for 8 concurrent users

`strata-qwen4-35b-a3b-2m-8s.json`: 8 slots x 262,144 (2M total), `--kv int8 --kv-resident 65536`,
`--prefill 2048`, `--no-prefill-borrow`, `STRATA_BATCH_DECODE_SHARE=2.0`, `--vram-reserve-mib 256`, GPUs 1-3.
All 10,240 expert pairs resident; cards at 11.8 / 13.1 / 15.1 GiB of 16.

| Workload (512-token decodes) | Aggregate | Per stream |
| ---: | ---: | ---: |
| 4 streams | 136-176 tok/s | 51-81 tok/s |
| 8 streams | 232-266 tok/s | 38-54 tok/s |

### The known limit: one reader beside writers

A 45K-token prompt read beside 3 decoding streams still slows the writers to 9-33 tok/s (reader ~5,900-6,000
tok/s).  Not a cache problem: every expert is resident.  Measured and rejected: `--batch-groups 2` (solo decode
-25%), `--batch-groups 1` (reader 2,061 tok/s, writers 4.5), `--prefill 512`/8192, decode-share 4.0,
`STRATA_BATCH_YIELD_CHUNKS=1`, and a server-side decode-aware BYIELD (the pipelined read, which is what
`--batch-groups > 1` uses, never yields by design; the non-pipelined path is ~3x slower end to end).

The fix is engine-level continuous batching: split a prefill piece into sub-pieces and run a decode window
between them *inside the pipeline*, with a token budget per step (the SGLang/vLLM chunked-prefill model), not a
timer outside it.  No engine change for this is shipped here; the measurements above are the baseline for it.

## 9. MTP draft layer (the published sidecar)

The published `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` is a full `blk.40` + `nextn.*` block, not Flash-Next's `fc_*`
layout.  `tools/mtp_qwen4_rt.py` converts it into a drafter runtime without engine changes:

- `nextn.eh_proj` `[2N, N]` is split into `fc_embedding` (columns 0..N-1, applied to `enorm(e)`) and `fc_hidden`
  (columns N..2N-1, per hc stream): `eh_proj·[e;h] = E·e + H·h`, which is what the runtime already computes.
- `hc_attn_*` / `hc_ffn_*` become `attn_hyper_connection.*` / `mlp_hyper_connection.*`; the sidecar's fused
  `down_inject` `[hc_dim, hc_lr+hc]` is split into the down matrix and the 4-row inject.
- `nextn.hc_head_*` becomes `hyper_connection_mixer.*`; `ffn_*_shexp` becomes `mlp.shared_expert.*`; the 256 Q8_0
  gate/up/down experts are sliced into the native `[gate | up | down]` blob (0.86 GB).

Run: `python terminal/tools/mtp_qwen4_rt.py --gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt`, then
`--mtp mtp/rt --spec 4`.  The drafter is 1.96 GB of VRAM; with `STRATA_MTP_STAGE0=1` it sits on the first card.

Measured (standard suite, c=1, 256K ctx, int8; MTP vs no MTP):

| Cards | chat decode | agent decode | 4K prompt | 16K prompt |
| --- | ---: | ---: | ---: | ---: |
| 2x V100 | 116.8 vs 101.7 tok/s (+15%) | 122.6 vs 96.7 (+27%) | 2,443 vs 2,548 | 3,794 vs 4,083 |
| 1x V100 | 82.7 vs 77.8 (+6%) | 102.5 vs 81.0 (+27%) | 2,406 vs 2,498 | 2,527 vs 2,606 |

Draft acceptance is 40.3% at `--spec 4` (129 drafts, 52 accepted in the smoke request).  Decode-heavy work wins;
long prompts pay a few percent for the verify windows.

Raw reports: [2x MTP](bench-results/2026-12-03-qwen4-35b-a3b-2x-v100-mtp/README.md),
[1x MTP](bench-results/2026-12-03-qwen4-35b-a3b-1x-v100-mtp/README.md).

## 10. Vision (picture reader) on the CPU, resident in RAM

Qwen4-35B-A3B ships `mmproj-BF16.gguf` (0.9 GB, `qwen3vl_merger`).  The reader that works with this model is the
0.2.25 own-tower `strata-vision` (no llama.cpp inside); the 0.1.59 `strata-vision` binary fails on the file's
`qwen4` tokenizer ("unknown pre-tokenizer type").  Build it from the source tree:

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j 8
```

Run it on the CPU and keep it resident (no VRAM, no unload between pictures):

```json
"vision": {
  "exe": "build-vision/bin/strata-vision",
  "mmproj": "mmproj-BF16.gguf",
  "model": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
  "gpu": false, "max_tokens": 300, "threads": 28
}
```

The server adds `--vision` to the engine's arguments when the section is present.  Verified with a four-quadrant
image: "Top-left: Red / Top-right: Green / Bottom-left: Blue / Bottom-right: Yellow", 1.0 s for encode + answer,
reader at 916 MB RSS, `images: true` in `/health`.

### Concurrent read + decode (`STRATA_PIPED_CONCURRENT=1`)

The engine's reader-thread path (`generate.cpp:21161`, documented in BATCHING.md) decodes while a prompt is being
read.  It was not on in the earlier runs; with it on:

| Mixed workload | Writers before | Writers now | Reader now |
| --- | ---: | ---: | ---: |
| 3 writers + one 45K read | 9-33 tok/s | **29-47 tok/s** | 4,442 tok/s (was 5,900) |
| 7 writers + one 45K read | 7-14 tok/s | **22-38 tok/s** | 4,260 tok/s (was 5,900) |

Solo throughput does not regress; the 8-stream 512-token decode reaches **277.7 tok/s aggregate** (best measured),
4 streams 132 tok/s at 53-72 per stream.  The trade is the reader: it reads about 25% slower while the slots
decode.  This is the zero-engine-change answer to "one user reading must not stop the others"; the offline
chunked-prefill work (a decode window between chunks) is only needed if the remaining gap matters.

## 11. Mixed-workload matrix, split balance, and DFlash2

All on the 2M/8-stream config (8 x 256K, int8, KV pinned, MTP, vision, `STRATA_PIPED_CONCURRENT=1`).  Writers
decode a forced 600-token counting prompt (no early EOS); readers send a unique ~45K-token prompt.

| Writers + readers | Writer tok/s each | Reader prompt tok/s |
| --- | ---: | ---: |
| 8 + 0 | **51.7-54.1** (407-412 aggregate steady; 317 on the first run after a restart) | - |
| 7 + 1 | 34.2-37.0 | 3,166 |
| 6 + 2 | 32.4-32.8 | 4,156 / 4,405 |
| 5 + 3 | 34.0-34.4 | 4,210 / 4,446 / 5,188 |
| 4 + 4 | 41.0-41.5 | 4,133-5,201 |

The 8-writer run is the target: **52-54 tok/s per stream at 256K context** (407-412 tok/s aggregate; warm runs).  Readers cost the writers throughput
(they share the cards), but with `STRATA_PIPED_CONCURRENT=1` no writer falls below ~32 tok/s.

**Split balance.** `--layer-split 12,28` (16 layers on CUDA1, 12 on the head card CUDA2) measured 389.9 tok/s
aggregate, 50.4-53.9 per stream - slightly *worse* than the automatic split's steady 407-412.  `--batch-mtp` is
refused on a layer split ("the pipelined groups run no slot drafts") and measured 315.7.  Both stay off.

**DFlash2.** The RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint (395M, 5 GQA layers, taps [19,23,27,31,35], width 8)
packs with the existing `tools/dflash2_pack.py`: 81 tensors, 539.4 MB, taps carried in the pack and read by
`df2.tap_layers()`.  Section 13 has the server keys, the corrected block-input tap and the engine geometry port
that still blocks it; the numbers above are raw decode, no slot drafting.

## 12. 16 x 128K profile (more users, same aggregate KV)

16 slots x 131,072 = 2,097,152 cells total, `--kv int8 --kv-resident 20480`, 16K answer cap, vision off.
The win over the first 16-slot attempt is the **split and the prefill chunk**, not new engine code:

- split **12,28** (CUDA1 layers 12-27, CUDA2 28-39 + head) instead of auto: every stage's expert cache now
  holds all of its pairs (4,096 / 3,072), 16 writers **477.4 tok/s aggregate, 30.6-33.4 per stream** (auto was
  435.9 / 28-30; `--batch-groups 4` was 413.0; prefill 4096 was 425.0; prefill 8192 + kv-resident 65536 was 162.3).
- prefill 2048 stays the best chunk at this slot count.

**Prefill (unique 32K prompts, 8 concurrent):** 5,464-5,817 tok/s per stream, **5,238 tok/s overall**.
**16 streams x ~45.7K-token prompts (64K-context profile):** **5,214 tok/s aggregate prefill**, then **39.4-46.4
tok/s decode per stream (one 88.3 outlier) = 751 tok/s aggregate decode** for 128-token answers.
A fixed prompt sent from 8 streams returns byte-identical answers (conversation-cache hits make its measured
prefill number meaningless, so only the equality is reported).

### 16-slot mix matrix (128K slots, split 12,28, prefill 2048)

Writers force 600-token decodes; readers send unique ~45K prompts. Per-stream figures are each request's own engine
timings.

| Writers + readers | Writer tok/s each | Reader tok/s each |
| --- | ---: | ---: |
| 16 + 0 | 30.6-33.4 | - |
| 15 + 1 | 28.9-33.6 | 4,051 |
| 14 + 2 | 23.5-34.5 | 3,849-3,994 |
| 8 + 8 | **35.1-35.9** | 5,180-6,120 |
| 4 + 12 | **78.2-80.1** | 5,852-6,296 |

The even mix is the best writer experience: eight readers prefilling serially while eight slots decode costs the
writers nothing (35+ tok/s each, above the all-decode 30.6-33.4), and every reader still reads at 5.2-6.1K tok/s.
Fewer writers buy much faster per-stream decode (4+12: 78-80 tok/s). This is the profile to optimize for.

## 13. DFlash2 through the server: a config-chosen pack, the Qwen4 tap, and what still blocks it

Since this section was first written the server takes a run config's own drafter (strata_control/drafting.py):
`"drafting": "dflash2"` with either `"draft_model": "<path>"` or
`"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`.  Naming the pack lifts the
Qwen3.8-Flash-Next family gate for that config only; `pack_ready()` checks the exact file (a whole DF2P v1 pack:
magic, version, an index whose tensors lie inside the file, and its own size + SHA-256 kept in a `.ok` marker
beside it - there is no repository pin to compare a locally made pack with), and nothing is fetched or converted
for it.  The pinned Flash-Next flow is byte-identical when none of the keys is present.  `"tap": "block-input"`
adds the engine's `--draft-tap block-input`.

**The tap is the one thing that had to change in the engine.**  A pinned pack reads each target layer's completed
output, averaged over the hyper-connection streams (`df2_tap_gr`).  The Qwen4/RadixArk checkpoint (and SGLang's
DFLASH taps) was trained on the *next* layer's input instead: after the hyper-connection mix and per-stream
GemmaRMSNorm, immediately before attention, shape [tokens, 2048] - vLLM captures it at `layer + 1`
(`aux_hidden_state_layers`, qwen4_dflash2_taps.diff).  The CUDA/HIP verifier now has `--draft-tap output|block-input`
(core/tap_plan.hpp): the default keeps the measured Flash-Next tap exactly, and block-input takes that tensor from
the verifier's `mixed` buffer of layer `target + 1` and shifts the layer split's per-stage share and slot0 with it.
The Metal engine refuses the flag (its window writes output taps only).

**What still blocks the Qwen4 drafter in Strata's engine (not fixed here):** `Dflash2Drafter::load` refuses the
pack's geometry outright - `NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560` - and that is not a
conservative check: the attention kernel is written for 8 K/V heads x 4 query heads (32 queries) and the ring log's
activation row is 2560 bytes.  The Qwen4 pack is 16 heads / 2 K/V heads / hidden 2048.  Running it needs a second
kernel instantiation (64 queries per K/V head, a 2048-byte log row), a port, not a flag.  So a Qwen4 config now
reaches the engine with the right flags and fails there with the engine's own message until that port lands.

**The vLLM Qwen4 notes that do not apply to Strata:** the draft K/V is already a fixed ring (`kRing` 2064 slots per
layer, ~84 MB total, independent of the context; the "1520 MiB of draft head and buffers" in the old log is the
248320-row draft head, not K/V), so there is no full-sequence allocation to cap; the ring is the drafter's own and
has no attention-page divisibility constraint; and the selector reads exactly the rows it computed (`ndraft_`), so
there are no unfilled gathers to clamp.  The one measured opportunity left is QSA index sharing: Strata builds the
top-k per verify row, where vLLM's `index_share_for_mtp_iteration` reuses the anchor's blocks for the draft rows
(a speed/accuracy trade-off to measure, not a correctness fix).  Per-slot DFlash2 drafts on a layer split still
need serial windows (`--batch-groups 1`), where a draft-carrying window holds 8 rows: at 16 slots every row is a
slot's token, so nothing is left to draft with - the reason `--batch-mtp` reads the same there.

## 14. What the 0.2.28 engine does for the Unsloth GGUF files, by card

These are the changes upstream's 0.2.28 brought to the `--native <shard 1>` path (the `strata` engine built with
`-DSTRATA_GEOMETRY=q4_lite`, the one this page builds). They are in the source and need no flag unless the table says so.
Numbers are upstream's, measured on the cards named; nothing here was measured on an RTX 3060 (compute capability 8.6).

| Change | Switch | Default on 8.6 (RTX 30) | Default on 8.9 / 12.0 (RTX 40 / 50) | Measured by upstream |
| --- | --- | --- | --- | --- |
| Prompt experts on the fused tensor-core kernels: Q4_K / Q5_K gate/up with a Q5_K / Q6_K down (UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL), and UD-IQ4_XS | `STRATA_PF_FUSED_KQD` | on | on | RTX 3090 (8.6), 4090, 5090 |
| Decode experts on 16 warps a block (K-quant and Q8_0 experts of an n_embd 2048 model). Same bits | `STRATA_GU_NT512` | **off** (no gain on an RTX 3090) | on | RTX 5090 +4.6 % (UD-Q4_K_XL), RTX 4090 +1.9 %; RTX 3090 +0 % |
| Hyper-connection down kernel, one row per warp for a one-token step (more blocks on a big card). Same bits | `STRATA_GR_DOWN_RPW` (1, 2 or 4) | 1 at one token, 4 for windows | same | RTX 5090 UD-Q4_K_XL plain decode 281 to 289 tok/s (+3 %); 8.6 not measured |
| Suffix drafter with a consensus lookup and a numeric progression, for answers that repeat earlier text (JSON, tables, counting) | `STRATA_SUFFIX_CONS`, `STRATA_SUFFIX_DIGIT0` | off | off | opt-in; read by the server's GGUF path (`generate.cpp`), not measured here |
| The PLE table counts only the experts the card will not hold when the engine decides whether to keep it in RAM | none | on (Linux) | on | |

To try the 16-warp decode kernels on a 30-series card, start the engine with `STRATA_GU_NT512=1` and compare decode speed
with it unset, alternating the two several times: upstream found no gain on the RTX 3090, and the 3060 has not been measured.
The logits are the same either way (upstream checked all 36 golden probes on an RTX 5090).

The Strata packs of the `strata-q4-lite` engine (the `.strata` builds) have their own, separate work in 0.2.28 (pictures,
batching, an int8 prefill on AMD cards, Volta prompts). It does not apply to these files. See the settings page for every switch.

This fork also carries, for this path, `STRATA_KQ_MULTI` (CPU experts for several tokens at once) and `STRATA_PF_PIN_GEMM`
(the same bits whatever the chunk width); see the README.

## 15. Repeatable answers on this path

`--deterministic` / `STRATA_DETERMINISTIC=1` is read by the same `main()` that serves the GGUF files at the `q4_lite` shape,
before the model is dispatched, so it applies here. By its code it does three things: every missed expert runs on the card
(`--pcie-frac 1`), the prompt does not use CPU experts (`STRATA_PREFILL_CPU_SHARE=0`) and the draft window sizes follow a fixed
cost table (`STRATA_SPEC_FIXED=1`). Details and the measurements (Qwen3.8-Flash-Next, RTX A6000) are in
[DETERMINISTIC.md](DETERMINISTIC.md).

- **An explicit `--pcie-frac` wins.** A run config that names one (for example `--pcie-frac 0.05`) keeps it, the engine prints
  "deterministic mode: --pcie-frac 0.05 is kept ... the answers may not repeat exactly", and some experts still run on the CPU.
  Remove the flag from the arguments of a run that must repeat.
- It was **not measured on Qwen4** here: no run of two identical prompts was compared on the Unsloth files.
- The pinned prompt GEMM (`STRATA_PF_PIN_GEMM=1`, this fork) makes a row's bits independent of how a prompt is chunked; it is a
  separate switch and is not set by `--deterministic`.
