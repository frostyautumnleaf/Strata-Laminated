# Qwen4-35B-A3B on 3x Tesla V100 (q4_lite)

Qwen4-35B-A3B is the first public model on the `qwen4exp` architecture at the `q4_lite` shape.  The engine has the
shape (`-DSTRATA_GEOMETRY=q4_lite`); Unsloth's published files are used as they are (section 2).  This page is the recipe that
ran on 3x V100-PCIE-16GB (GPUs 1-3, 48 GiB total), CUDA 12.6, engine 0.1.73.

## 0. One engine (release 0.2.32; AMD release 0.2.34)

Owner decisions 2026-12-14 (NVIDIA, Intel Arc, Mac) and 2026-12-16 (AMD): every Qwen4-35B-A3B case runs on the main `strata` engine, and `strata-q4-lite` is in no package.

| Backend | Compact / Balanced / Ultra (`.strata`) | UD and GSQ-RCO GGUF builds |
|---|---|---|
| NVIDIA (CUDA) | main `strata`, always: the dense half is converted once at install, the routed experts run in place from the `.strata` file (the ones that do not fit the card stay in host RAM and run on the CPU pool). No rule about the card, the RAM, the file (v2 or v3), pictures or several requests at once. | `strata` |
| AMD (HIP) | main `strata`, always (0.2.34): every card class, one request or several (the main route's `--batch N`; the default stays one request, as strata-q4-lite's was). Loop on the AMD main route comes with its own gate. 0.2.33 moved only the gated classes (gfx12, gfx11 + gfx1151, gfx103) and kept strata-q4-lite for any other card, several requests and `STRATA_QWEN4_ON_MAIN=0`. | `strata` |
| Intel Arc (SYCL) | main `strata`, always, with pictures read by the package's CPU `strata-vision` (capability word `strata_vision`; an older 0.1.79 / 0.1.80 package has no reader: pictures off until the engine is updated) and no Loop. The tiers are listed after the UD builds, which stay the recommendation. | `strata` |
| Mac (Metal) | `strata` through the converted GGUF (unchanged) | `strata` |

- The switch in code is `qwen4_family.Q4LITE_BACKENDS = ()`; in packaging it is `package_engine.Q4LITE_PACKAGE_BACKENDS = ()` (a q4_lite package that contains `strata-q4-lite` is refused), and no build script builds it. A hip q4_lite package needs `MIN_RUNTIME` (0.1.84): an older Control keeps its older package.
- A saved run config that still names `strata-q4-lite` moves to the main engine by itself (first Load in the app, `strata models move-to-main`, `strata update`, or the server start itself: serve/qwen4_kind.move_before_start); nothing is downloaded for the move, and a start never runs strata-q4-lite (a move that cannot happen ends the start with one line).
  An installed engine older than the main route (no `strata_on_main` word) holds the move back and the Models page says "needs a newer engine".
- The default number of requests at once on NVIDIA is the fitted one (`qwen4_family.parallel_for`: the q4-lite rule's number for the card and context, at most 8, the batch window); on AMD it is one (`MAIN_PARALLEL_DEFAULT_ONE`). The person can ask for more (`--batch N`, see "Several requests at once on the main route" below). The rule's inputs are q4-lite's and are used as they are: the conservative side for the main route.
- `STRATA_QWEN4_ON_MAIN` is retired (0.2.34): no code reads it.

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

### Several requests at once on the main route (`--batch N`, NVIDIA)

A tier that runs on the main `strata` engine (v3 Compact and Balanced where they do not fit the card, installed v2 files on NVIDIA) takes several chats at once with the engine's batch slots (`"parallel": N`, the Terminal's
`--parallel N`, the app's Concurrent requests; the server writes `--batch N`, up to 8 slots). The MTP drafter runs while one chat is active; with several, every chat decodes one token a step (`--batch-mtp` is opt-in and did not help
when every expert is in VRAM). Pictures work in any chat; the reader runs beside the slots. The slots' K/V is mapped on demand (the engine's default for `.strata` tiers since 0.1.80): before, every slot reserved the whole context
(1.55 GiB at 128K) and 4 chats on a 24 GB card ran at 17 tok/s each.

Measured 2026-12-14, RTX 4090 24 GB, Linux, v3 Compact, through the real server (`serve/server.py --engine strata`), greedy, thinking off, 200 tokens, N chats started together, prompts of about 1K and 8K tokens, three
repetitions after a warm-up one, medians. Aggregate tok/s includes reading the prompts; per-chat decode tok/s at the 1K prompt. The card held to 16 and 12 GB by a VRAM ballast.

| card | N | main, aggregate 1K / 8K | main, per chat | strata-q4-lite `--parallel N`, aggregate 1K / 8K | q4-lite, per chat |
|---|---|---|---|---|---|
| 24 GB | 2 | 182 / 89 | 117 | 170 / 84 | 105 |
| 24 GB | 3 | 218 / 94 | 96 | 214 / 98 | 88 |
| 24 GB | 4 | 239 / 95 | 80 | 245 / 103 | 79 |
| 16 GB | 2 | 145 / 76 | 95 | 120 / 46 | 80 |
| 16 GB | 3 | 163 / 62 | 73 | 123 / 40 | 58 |
| 16 GB | 4 | 181 / 82 | 64 | 120 / 36 | 45 |
| 12 GB | 2 | 106 / 63 | 71 | 51 / 15 | 40 |
| 12 GB | 3 | 117 / 66 | 54 | 56 / 16 | 28 |
| 12 GB | 4 | 122 / 66 | 42 | 43 / 13 | 15 |

Answers: with the whole experts in VRAM, three of four chats equal their solo answers under greedy decoding (the engine's `tools/batch_test.py`, 200 tokens, 4 slots and 2 slots); the fourth flips at token 7 in the batch window, also with
the old static slots at 2 slots. Where the experts do not fit the card, CPU and GPU round misses differently and a chat's tokens can differ from run to run.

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

### Explicit standalone MTP sidecars, manual BF16 fetch, and Dec 7 (`1207`) notes

- **Explicit standalone MTP sidecar between releases.**  To test or pin an updated or custom MTP checkpoint between Strata releases without editing pins, pass `--mtp-sidecar PATH` to `terminal/setup.py` or set `STRATA_QWEN4_MTP_SIDECAR=PATH` (a `--gguf-file mtp=PATH` is not a sidecar: the app passes the files its folder scan recognised that way).  Precedence is `--mtp off` > `--mtp-sidecar` > `STRATA_QWEN4_MTP_SIDECAR` > pinned default.  Supported inputs: a standalone `.gguf` sidecar (packed into `<prepared>/mtp-rt-sidecar` via `tools/qwen4_mtp_rt.py --experts native`), a standalone `.safetensors` MTP checkpoint (packed via `--experts q8_0`), an already-packed runtime folder containing `dense.bin` (used directly without modifying it), or a `.strata` MTP sidecar for `.strata` / Mac Metal builds.  Setup records `qwen4_mtp_sidecar` in the run config so automatic `strata drafting refresh` / `--refresh-draft-layer` never overwrites an explicit sidecar.
- **Manual BF16 MTP fetch, Unsloth `252c8a4e` pins, and in-place shard 1 graft.**  To pull only the 31 BF16 `mtp.*` tensors (`1,717,249,536 B`) from Qwen4-35B-A3B by HTTP range requests, pass `--family qwen4-35b-a3b` (or `--family qwen4`) to `terminal/tools/mtp_fetch.py`: `python terminal/tools/mtp_fetch.py fetch --family qwen4-35b-a3b --out <dir>` (omitting `--family`/`--repo` defaults to `Qwen/Qwen3.8-Flash-Next`).  Strata pins Unsloth's `252c8a4e` (`1207`) shard 1s and standalone MTP sidecar while continuing to accept earlier `85a51187` (`1204`) files without re-downloading, because `blk.0..39`, `output`, `token_embd`, all three PLE shard 2 files, and `mmproj-BF16.gguf` are byte-identical across both revisions.  For external tools that read `blk.40.*` inside an Unsloth shard 1 GGUF directly, Unsloth's `MTP/graft_mtp.py` patches only `blk.40.*` in place and verifies cleanly afterward; when pointing `strata launch --model-path` at a local Qwen4-35B-A3B GGUF, pass `--family qwen4-35b-a3b --model <QUANT>` alongside it.
- **Docker Compose note.**  When adding or changing a drafter mount (such as `/mtp`) in Docker Compose, recreate the container with `docker compose up -d` instead of `docker compose restart`: `restart` reuses the existing container and its original mounts.
- **Dec 7 (`1207`) `q4_0` packing & `--spec` note (RTX 5090 paired A/B, `UD-Q4_K_XL`, `--kv int8`, `--spec-min-p 0.5`).**  Packing `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` with `tools/qwen4_mtp_rt.py --experts q4_0` shrinks the MTP runtime from `923.4 MB` to `520.7 MB` (`-402.7 MB` VRAM, freeing space for `+193` resident experts on `UD-Q4_K_XL`, `+236` on `UD-IQ4_XS`, or `+291` on `UD-IQ3_XXS`) while running `+2.0%` faster at `T=0` (`848.7` vs `831.5 tok/s`, equal/higher acceptance `87.3%` vs `87.0%`).  Strata keeps `qwen4_fit.MTP_SPEC_DEFAULT = 3` globally because 12-24 GB cards can regress prose or code at `--spec 4`; on high-bandwidth 32 GB+ cards such as RTX 5090, `--spec 4` with `--spec-min-p 0.5` gained `+7.3%` at `T=0` (`777.0 -> 833.9 tok/s`, 6/6 workloads) and `+7.1%` at `T=0.6` (`693.6 -> 742.9 tok/s`).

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

### Picture reader speed (2026-12-10)

Three changes to `strata-vision`, none of which changes what the engine reads (the preparation is bit for bit the old one; the GPU tower is as close to the float32 CPU tower as before, or closer):

- **Fused attention on NVIDIA cards of compute capability 8.0 and up** (`k_attn_fa_mma`, on by default; `STRATA_VIT_FA=0` gives the three-launch path back). The score product, the softmax and the value product were three
  launches over a score matrix of N x N per head; now one flash-attention launch on the tensor cores keeps the scores in float32 and never writes them. The result is the same on every run.
- **Picture preparation on a few threads**: the Pillow-exact bicubic resize runs its rows on up to 8 threads (and its vertical pass tap by tap in int32 where that cannot overflow), and the normalisation reads each
  channel's 256 values from a table. Every byte and float is the old one (checked on 15 sizes from 1 x 1 to 5000 x 100, one thread and many; the frozen Pillow vectors still pass).
  `STRATA_VIT_PREP_THREADS=1` runs it on one thread.
- **CPU reader: one thread per physical core** (Linux; `STRATA_VIT_CPU_PIN=0` leaves the threads to the scheduler). Two of the team's threads on the two halves of one core shared its execution units.

Measured on an RTX 5070 Ti and a Ryzen 7 5800X (8 cores, AVX2), `mmproj-BF16.gguf` of Qwen4-35B-A3B, median of 10 encodes after the first (CPU: 5), time from the file to the embeddings:

| Picture | Reader | Before | After |
| --- | --- | ---: | ---: |
| 512 x 512 JPEG, 256 tokens | GPU | 22 ms | 20 ms |
| 1344 x 896, 1,014 tokens | GPU | 170 ms | 98 ms |
| 1536 x 1536 (to 1024 x 1024), 1,024 tokens | GPU | 165 ms | 104 ms |
| 3000 x 2000, 4,056 tokens | GPU | 1,985 ms | 752 ms |
| 512 x 512 JPEG, 256 tokens | CPU, 8 threads | 1,395 ms | 1,228 ms |

Against the float32 CPU tower every row of every picture read at least 0.9998 (cosine) before and after. On eight pictures from 12 to 4,056 tokens the fused path's overall error (relative L2) was smaller than the old
path's on seven and a little larger on the 512 x 512 one (0.00209 against 0.00185); its worst row was higher on five and lower by at most 3.5e-5 on three; and every encode was byte-identical to the next.
`fa_check.py` in `terminal/tools/vision/own` runs the check on any pictures.
Not measured: the AMD, Intel and Mac readers (the fused kernel is NVIDIA-only here; AMD has its own on gfx1151), and cards below compute capability 8.0 keep the old path. CPU readers on a Windows or Mac PC get the faster preparation but not the core pinning.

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

**DFlash2.** The `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoint (395M, 5 GQA layers, taps `[19,23,27,31,35]`, width 8,
Apache-2.0) packs with `tools/dflash2_pack.py`: 81 tensors, 405.4 MB (`--q4_0`) or 222.7 MB (`--q4_0 --q4_0-selector`),
taps carried in the pack and read by `df2.tap_layers()`.  Section 13 covers the opt-in NVIDIA support on both `strata`
(GGUF) and `strata-q4-lite` (`.strata`), the server keys, and the block-input tap; the numbers above on V100 (`sm_70`)
are raw decode without slot drafting.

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

## 13. DFlash2 through the server: opt-in NVIDIA drafting, config-chosen packs, and the Qwen4 tap

**Built-in opt-in support on NVIDIA (`sm_75+`).**  MTP remains the `Auto` default for Qwen4-35B-A3B everywhere; on
NVIDIA GPUs (`sm_75+`, Turing through Blackwell and DGX Spark `sm_121`) users can opt into **DFlash2** in the app's
Drafting menu (`"drafting": "dflash2"` in the run config, or `strata drafting fetch` / `strata launch --drafting dflash2`).
Control pins `RadixArk/Qwen4-35B-A3B-Dflash2` at revision `e2d573467f835d61d460885e34eb2b0fdd52f187` (Apache-2.0),
verifies the SHA-256 of `config.json` and `model.safetensors`, packs `qwen4-35b-a3b-dflash2.q4_0.pack` (405.4 MB, 81
tensors) and converts its selector codebooks locally to `qwen4-35b-a3b-dflash2.q4_0-selq4.pack` (222.7 MB) with a `.ok`
marker under `<data_dir>/dflash2/` (separate from Flash-Next's pack files so both families coexist in one data folder).

Both NVIDIA Qwen4 engine programs run the pack natively when DFlash2 is selected (and remain byte-identical to `0.1.76`
when DFlash2 is not selected):

- **`strata` (GGUF builds: Unsloth `UD-*` and ISTA-DASLab `GSQ-RCO-*`):** `Dflash2Drafter::load` (`engine/src/core/dflash2.cpp`)
  and the CUDA DFlash2 kernels (`engine/src/kernels/cuda/dflash2.cu`) support the Qwen4 geometry (`NH=16, NKV=2, HD=128,
  hidden=2048`, 512-wide GEMM tiles, `sm_75+`), defaulting to `--spec 6 --draft-conf 0.35` (measured best across `sm_120`,
  `sm_89`, and 12 GB `sm_86`), including per-slot drafting under `--batch N` and narrower-window retry when a wide verify
  window runs out of VRAM.
- **`strata-q4-lite` (`.strata` builds: `Compact`, `Balanced`, `Ultra`):** `Q4Dflash2` (`engine/src/q4lite/q4_dflash2_bw.cu`)
  reports `dflash2=1` in `strata-q4-lite --features` on CUDA, runs on `sm_75+` without `STRATA_NV_Q4`, defaults to
  `--spec 5 --draft-conf 0.5`, streams tokens after every draft/verify round (`--serve`), honours `STOP` per round, drafts
  both greedy and sampled chat requests, sizes the VRAM reserve before expert placement, and falls back cleanly to MTP (or
  plain decode) with one log line if the pack is missing/damaged or if `--parallel > 1` is explicitly requested.

AMD (`hip`), Mac (`metal`), Intel (`sycl`), and pre-Turing NVIDIA (`sm_70` V100) are not offered Qwen4 DFlash2 in the
UI and fall back cleanly to MTP if a config requests it.

**Custom config-chosen packs.**  The server also takes a run config's own drafter (`strata_control/drafting.py`):
`"drafting": "dflash2"` with either `"draft_model": "<path>"` or
`"dflash2": {"pack": "<path>", "family": "qwen4", "tap": "block-input"}`.  Naming the pack lifts the
Qwen3.8-Flash-Next family gate for that config only; `pack_ready()` checks the exact file (a whole DF2P v1 pack:
magic, version, an index whose tensors lie inside the file, and its own size + SHA-256 kept in a `.ok` marker
beside it - there is no repository pin to compare a locally made pack with), and nothing is fetched or converted
for it.  The pinned Flash-Next flow is byte-identical when none of the keys is present.  `"tap": "block-input"`
adds the engine's `--draft-tap block-input`.

**The tap in the engine.**  A pinned Flash-Next pack reads each target layer's completed
output, averaged over the hyper-connection streams (`df2_tap_gr`).  The Qwen4/RadixArk checkpoint (and SGLang's
DFLASH taps) was trained on the *next* layer's input instead: after the hyper-connection mix and per-stream
GemmaRMSNorm, immediately before attention, shape [tokens, 2048] - vLLM captures it at `layer + 1`
(`aux_hidden_state_layers`, qwen4_dflash2_taps.diff).  Both `strata` (`core/tap_plan.hpp`) and `strata-q4-lite`
(`q4_dflash2_bw.cu`) support `--draft-tap output|block-input`: Flash-Next keeps `output`, and Qwen4 DFlash2 uses
`block-input` (capturing the post-HC-mix block input of layer `target + 1`).  The Metal engine refuses the flag
(its window writes output taps only).

**The vLLM Qwen4 notes that do not apply to Strata:** the draft K/V is already a fixed ring (`kRing` 2064 slots per
layer, ~84 MB total, independent of the context; the "1520 MiB of draft head and buffers" in the old log is the
248320-row draft head, not K/V), so there is no full-sequence allocation to cap; the ring is the drafter's own and
has no attention-page divisibility constraint; and the selector reads exactly the rows it computed (`ndraft_`), so
there are no unfilled gathers to clamp.  The one measured opportunity left is QSA index sharing: Strata builds the
top-k per verify row, where vLLM's `index_share_for_mtp_iteration` reuses the anchor's blocks for the draft rows
(a speed/accuracy trade-off to measure, not a correctness fix).  Per-slot DFlash2 drafts on a layer split still
need serial windows (`--batch-groups 1`), where a draft-carrying window holds 8 rows: at 16 slots every row is a
slot's token, so nothing is left to draft with - the reason `--batch-mtp` reads the same there.

## 14. ISTA-DAS GSQ-RCO files (IQ2_S, IQ3_XXS, IQ3_S)

[ISTA-DASLab's](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) GSQ-RCO GGUFs of Qwen4-35B-A3B (Apache-2.0, IST Austria) are
ordinary GGUFs that give every tensor its own type: GSQ quantizes each tensor, RCO picks the type per tensor under a size budget.  The files
are made with GSQ ([arXiv:2604.18556](https://arxiv.org/abs/2604.18556)) and RCO ([arXiv:2605.00649](https://arxiv.org/abs/2605.00649)); the
model card asks users to cite both.  Strata runs three of the four sizes (the fourth, Q2_K_XL, has not been checked) on NVIDIA (CUDA) and AMD (HIP) cards:

| File | bpw | Size | Routed gate/up types (40 layers) | Routed down types (40 layers) |
| --- | ---: | ---: | --- | --- |
| `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | 2.75 | 13.39 GB | IQ1_S 3, IQ1_M 3, IQ2_XXS 15, IQ2_XS 9, IQ2_S 3, IQ3_S 7 | IQ2_XXS 3, IQ2_XS 10, IQ2_S 9, IQ3_XXS 2, IQ3_S 16 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 3.25 | 15.54 GB | IQ1_M 1, IQ2_XXS 5, IQ2_XS 4, IQ2_S 9, IQ3_XXS 3, IQ3_S 18 | IQ2_XXS 1, IQ2_XS 1, IQ2_S 4, IQ3_XXS 4, IQ3_S 30 |
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 3.50 | 16.61 GB | IQ1_M 1, IQ2_XXS 2, IQ2_XS 1, IQ2_S 2, IQ3_XXS 7, IQ3_S 27 | IQ2_S 1, IQ3_XXS 2, IQ3_S 37 |

Gate and up always share a type in a layer.  The attention and shared-expert tensors are IQ4_XS / Q4_K / Q5_K / Q6_K / Q8_0, the token embedding is
BF16.  The file's "second shard" is the n-gram table, which the model card stores once in `ngram/` (BF16 40.96 GB or Q8_0 21.76 GB); the Q8_0
table is the same file Control already uses as the PLE table of the Q6/Q8 quants, so it is passed with `--ple-gguf` like the other GGUF builds.

**What the engine needs.**  The IQ2_XXS / IQ2_XS / IQ2_S down experts (`STRATA_D_FMTS`, #7896 and community #8051's tests) and the IQ1_S gate/up
kernels (#8365) are in the shared CUDA/HIP source, so one source serves both vendors; the parity tests at the files' shape (n_embd 2048, expert
FF 512, every gate/up x down pair of the two files) are `native_expert_parity_q4ista_*`, `native_grouped_parity`, `iq_multi_parity`,
`native_expert_down_ref_test`.  Nothing about Metal or SYCL: their kernel lists lack these types, so Control does not offer the builds there.
An engine without IQ1_S expert kernels can still read the IQ2_S file if `qwen4_split_gguf.py --iq1s-as-iq1m` writes the six IQ1_S tensors as
IQ1_M with the same values (opt-in, #8498; the shipped engine needs no flag).

**In this fork** no trunk view is written: the engine and `iq_pack.py` read the file as published (section 2), so `--iq1s-as-iq1m` has no step here and the
IQ2_S file runs on the engine's own IQ1_S kernels. Not run on these files here.

**Preparing them** is the steps of section 2: the trunk view (`qwen4_split_gguf.py`, the MTP block `blk.40` is left out), `iq_pack.py --compat-bf16`,
the uniform 40 x 256 expert profile.  Control does this at install for the builds `GSQ-RCO-IQ2_S`, `GSQ-RCO-IQ3_XXS` and `GSQ-RCO-IQ3_S` (and the abliterated versions below).

**The draft layer is in the file.**  `blk.40` (Q4_K matrices, F32 norms, 0.49 GB) is the MTP block of the base model and is the same in all three files.
Control packs it with `python terminal/tools/qwen4_mtp_rt.py --gguf <file> --out mtp-rt-blk40 --experts native` and copies `terminal/data/draft_vocab.bin`
beside it: no sidecar download, about 0.5 GB on disk and 545 to 576 MiB of VRAM.  The start line is `--mtp mtp-rt-blk40 --spec 3 --spec-min-p 0.5`.

**Measured** (R9700 32 GB, gfx1201, all 10,240 experts in VRAM, `--kv fp16`, `--spec 3`; community report
[bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco](bench-results/2026-12-06-community-r9700-qwen4-35b-a3b-ista-gsq-rco/README.md),
rik150188 / AI Run Lab, #8499; median short-chat decode, tok/s, with the drafter from the file; the card also drove a desktop):

| File | No MTP | MTP, `--spec 3` | Engine VRAM, no MTP / MTP |
| --- | ---: | ---: | --- |
| IQ2_S | 85.9 | 128.9 | 13,170 / 13,892 MiB |
| IQ3_XXS | 84.6 | 120.5 | 15,170 / 15,932 MiB |

The text at temperature 0 was byte-identical with and without MTP in every start of that report.  We repeated it on an idle R9700 with the files and
Control's own run config (`--kv int8`, 32K context, drafter packed from `blk.40`; one start per row, so read the numbers as a check, not a benchmark):

| File | Variant | code / prose decode | 951-token prompt, decode | 15,675-token prompt, decode | Drafts accepted |
| --- | --- | --- | --- | --- | ---: |
| IQ2_S | no MTP (lookup drafts only) | 92.1 / 87.5 | 112.6 | 95.1 | 61% |
| IQ2_S | `--spec 3` (Control's default) | 153.7 / 130.4 | 149.6 | 126.5 | 81% |
| IQ3_XXS | no MTP | 88.6 / 85.3 | 112.0 | 91.1 | 57% |
| IQ3_XXS | `--spec 3` | 148.8 / 126.8 | 145.0 | 124.9 | 79% |

Every variant (no MTP, `--spec 2`, 3, 4 on IQ2_S; no MTP and 3 on IQ3_XXS) returned the same text on all 8 requests.  `--spec` on IQ2_S: 2 was
clearly slower (code / prose 146.5 / 124.8, 951-token prompt 145.9), 3 and 4 were level (153.7 / 130.4 and 154.1 / 127.3; prompt decode 149.6 / 126.5
against 153.2 / 124.8).  Section 9 above says `--spec 4` (measured on V100 with the 1.96 GB sidecar); Control's default for a Qwen4 GGUF with MTP is
`--spec 3`, which #8499 found best of 2, 3 and 4 on one R9700.  Both numbers stand as measured; the default is unchanged.

**IQ3_S and the switches tuned on Flash-Next's IQ3_S** (2026-12-07; R9700 gfx1201 and RTX 5090 sm_120, Control's run config, `--spec 3`, one start per row unless "pairs").
`GSQ-RCO-IQ3_S` (3.50 bpw, 16.61 GB, gate/up IQ3_S 27 of 40 layers, down IQ3_S 37) runs on both cards with the same kernels as the other two; its
types are a subset of what the 35 parity pairs already cover.  Decode tok/s, code / prose / 951-token prompt / 15,968-token prompt:

| Card | File | No MTP | `--spec 3` | `--spec 3` + `STRATA_SPEC_COST=1` (pairs) |
| --- | --- | --- | --- | --- |
| R9700 | IQ3_S | 85.4 / 83.2 / 110.3 / 91.5 | 145.9 / 127.4 / 143.4 / 119.7 | 146.3 / 129.7 / 150.0 / 121.4 (5 pairs: +0.5 / +2.4 / +4.9 / +1.6 %, every pair up) |
| R9700 | IQ2_S | 92.1 / 87.5 / 112.6 / 95.1 | 153.8 / 130.3 / 150.5 / 125.3 | 157.5 / 135.1 / 154.2 / 124.2 (3 pairs: +2.4 / +3.7 / +2.5 / -0.9 %) |
| R9700 | IQ3_XXS | 88.6 / 85.3 / 112.0 / 91.1 | 148.8 / 126.7 / 144.3 / 128.9 | 147.6 / 132.2 / 142.0 / 127.8 (5 pairs: -0.8 / +4.3 / -1.6 / -0.9 %: mixed) |
| 5090 | IQ3_S | 308.6 / 302.1 / 403.8 / 352.4 | 504.4 / 433.6 / 528.1 / 495.1 | 514.4 / 439.5 / 564.3 / 502.6 (5 pairs: +2.1 / +1.5 / +3.8 / +2.7 %) |
| 5090 | IQ2_S | 337.9 / 322.2 / 417.7 / 397.5 | 540.9 / 437.6 / 590.3 / 511.4 | 552.4 / 453.2 / 586.5 / 543.2 (3 pairs: +3.3 / +3.6 / +2.2 / +6.2 %) |
| 5090 | IQ3_XXS | 310.6 / 304.8 / 416.9 / 363.7 | 520.9 / 449.7 / 563.2 / 508.1 | 515.4 / 448.5 / 582.3 / 533.4 (5 pairs: -0.3 / +0.4 / -0.6 / +2.4 %: mixed) |

The text was identical with and without MTP on all 8 requests for all three files on both cards.  Which of Flash-Next's IQ3_S switches does the Qwen4 build already have, and
which are worth turning on for these files:

- The NVIDIA tables (sm_86 / 89 / 120) were tuned on IQ3_S and apply to the q4_lite build as they are: turning two of them off on the 5090 costs -4% to -9% (`STRATA_EXP_MODE=0`) and
  -9% to -10% (`STRATA_SIDE_MIXER=0`) decode on IQ3_S.
- Switches screened on top of the defaults (IQ3_S, text identical, one start each against two base starts that agreed within 0.5%) that gave nothing: on the R9700 `STRATA_EXP_MODE=8`,
  `STRATA_GU_SWIGLU`, `STRATA_HC_UPMIX`, `STRATA_EXPERT_V2`, `STRATA_PF_FUSED`, `STRATA_QFUSE`, `STRATA_Q80_ROWS1`, `STRATA_B6_MMVQ_ROWS`, `STRATA_GR_UP75`, `STRATA_QSA_ROWS`
  (and `STRATA_LFUSE` -3%, `STRATA_SIDE_MIXER=2` -63%, `STRATA_ATTN_DAILY` slower prompt reading); on the 5090 `STRATA_GU_SWIGLU`, `STRATA_GR_UP75`, `STRATA_ATTN_DAILY`,
  `STRATA_QSA_ROWS`, `STRATA_B6_MMVQ_ROWS`, `STRATA_PF_FUSED`.
- `STRATA_SPEC_COST=1` (the cost-aware MTP window, Flash-Next's +4.7% on GB10) is the one that pays: it only changes which drafts are tried, every draft is still verified, and the
  text was identical in all 10 starts of each pair run.  Control writes it into the run config of `GSQ-RCO-IQ2_S` and `GSQ-RCO-IQ3_S` only (IQ3_XXS measured mixed on both cards; the UD
  builds and the `.strata` builds are untouched).
- `--prefill 8192` (Control uses 4096): 15,968-token prompt reading 3,116 -> 4,184 tok/s on the R9700 and +8% on the 5090, but on the 5090 the answer to the long prompt changed
  (a different chunking rounds differently), so it stays an opt-in and Control keeps 4096.  `--prefill 2048` is slower and also changed the long answer; `--kv fp16` changed several
  answers and is slower to read prompts than int8.
- Not taken from open PRs, see the lane notes: #8517 (SWAR sign decode and sub-16 / sub-8 kernels: int-0176 already carries the sub-16 kernels and it touches every build's default
  kernels), #7353 (HIP wave32 decode: 10 conflicts, default HIP path), #8518 / #8473 / #8401 (CUDA prefill kernels: conflicts, or already in as `iq_down_format`).

### Abliterated (uncensored) versions by SC117

[SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF) (Apache-2.0) is
ISTA-DASLab's IQ3_XXS and IQ2_S with fewer refusals. Only 78 tensors in layers 8 to 33 are changed. Every other tensor, the draft layer `blk.40`
included, is byte-identical to ISTA's file, and the files are the same size. So Strata prepares and runs them exactly like the ISTA builds above.

| Build | File | Size |
| --- | --- | ---: |
| `GSQ-RCO-IQ3_XXS-abliterated` | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf` | 15.54 GB |
| `GSQ-RCO-IQ2_S-abliterated` | `Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf` | 13.39 GB |

The second file (the PLE table) and the picture reader are the same Unsloth files the ISTA builds use. The app lists them as
"GSQ-RCO-IQ3_XXS uncensored (SC117 GGUF)" and "GSQ-RCO-IQ2_S uncensored (SC117 GGUF)". Pick one by name; Strata never
recommends it by itself:

```sh
strata launch --family qwen4-35b-a3b --model GSQ-RCO-IQ3_XXS-abliterated
```

**Measured** by a community tester, not by us (issue #9237, RTX 4080 SUPER, IQ3_XXS, set up as a custom build): refusals on 24 gray-area
prompts went from 14 to 1 with thinking off, a 45-task quality check scored 135/135 like ISTA's file, and the speed was the same.

## 15. EXACT by default on a Strix Halo and an RX 7900 (the .strata builds)

The Compact, Balanced and Ultra builds (strata-q4-lite, HIP, engine 0.1.76 or newer) start with the engine's EXACT form on two cards. The Control sets the switches in the engine's environment at every start; the engine itself stays opt-in for a bare command line.

| Card | What the start sets |
|---|---|
| Ryzen AI Max (Radeon 8060S, gfx1151, 40 CUs / 20 WGPs, integrated; an 8050S or 8040S is not matched) | `STRATA_HALO_Q4=1` and `STRATA_HALO_Q4_EXACT=1` |
| Radeon RX 7900 XT / XTX / GRE (discrete gfx1100) | `STRATA_RDNA23=1` and `STRATA_RDNA23_EXACT=1` (the engine's own card guard then takes the RX 7900 XT it was measured on and runs every other card as before) |
| RX 7800 / 7700 / 7600 (gfx1101 / gfx1102), RX 6000, RX 9000, NVIDIA, Apple, Intel, a PC with a mixed set of Radeons | nothing |

EXACT gives the same greedy answers and golden top-1 / KL inside the band as the engine without it. Measured on the Strix Halo against the released 0.1.75.1 engine (Compact, Balanced, Ultra, 3 interleaved pairs): decode +15 to +16 %, MTP (`--spec 2`) +19 to +21 %, prompt +9 to +11 %, answers and logits byte-identical, 11 GB less RAM at the start. `--spec 4` to `8` is new with the switch and its MTP output is not guaranteed identical to plain decode. The FAST form (lossy parts: prompt x2) stays an opt-in: `STRATA_HALO_Q4=1` without `STRATA_HALO_Q4_EXACT`.

Turning it off: put `STRATA_HALO_Q4=0` (Strix Halo) or `STRATA_RDNA23=0` (RX 7900) in the run config's `env` section or in the environment of the Control. A value of your own for either name of a pair, whatever it is, is kept and the Control adds nothing to that pair. The GGUF builds (Unsloth UD, GSQ-RCO) get no default.

## 16. What the 0.2.28 engine does for the Unsloth GGUF files, by card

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

Upstream's main of 2026-12-07 (after 0.2.28) changes this path only a little for a 30-series card: the NVIDIA parts of its pull request
#8211 (sm_120 defaults, Volta and Turing changes, graph priorities) are opt-in on every card (`STRATA_NV8211=1` or `STRATA_SM120_PERF=1` turn them
on); the sm_86 default table (`STRATA_SM86_PERF`, measured on an RTX 3060 and an RTX A4000 by upstream) is unchanged. The engine's serve
loop no longer loses a STOP sent right after a GEN line (#8275) and a conversation borrow whose donor is gone prefills plainly instead of ending
the process (#7648). Upstream reverted its root-checkpoint split (#7919) for 0.1.76 because it cost 16 to 38 percent of 4K prompt speed where a model spills.
None of this was run on a model here.

From Lamina (2026-12-09 sync): the prompt router picks experts with two warp reductions (sm_80 and newer; see the README). Not ported, with the
reason: Lamina's `3b19d07c4` (hyper-connection down read for 8 tokens in one launch) and `d81b4d707` (one launch a window for the FP16 K/V append) change
kernels Strata has rebuilt on its own and run inside captured graphs; `b0b427624` (dispatch chains) is host-side, about 0.02 ms a dispatch by Lamina's
numbers, on Strata's far longer dispatch code with no synthetic test; the draft-layer cell fix (`3c08efdda`) concerns cells that Strata's draft layer
restores or floors itself. Basalt's Qwen4 work runs in its own engine (`qwen4exp/serve`, its tiers and attention kernels); its CPU commits since the
last sync are for its STQ and i-quant types, not the Q4_K / Q5_K / Q6_K experts of the Unsloth files.

Which program reads these switches: the Unsloth GGUF files run on the main `strata` engine built with `-DSTRATA_GEOMETRY=q4_lite` (`engine/src/program/generate.cpp`, which sets the
card's defaults with `apply_nv_defaults` and reads `STRATA_ADAPT_FETCH` and `STRATA_DETERMINISTIC`). There is one Qwen4 engine: the standalone `strata-q4-lite` program is retired (section 0), so these switches reach every Qwen4-35B-A3B file, the `.strata` builds and the GGUF files alike.

The 0.2.28 work on the `.strata` builds (pictures, batching, an int8 prefill on AMD cards, Volta prompts) now runs on that same engine. See the settings page for every switch.

This fork also carries, for this path, `STRATA_KQ_MULTI` (CPU experts for several tokens at once) and `STRATA_PF_PIN_GEMM`
(the same bits whatever the chunk width); see the README.

## 17. Draft-layer (MTP) files of any quant

Unsloth publishes the draft layer as `mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB); smaller quants of the same file, such as a Q4_K one (1.6 GB), work too. All of them are a qwen4exp
GGUF with the block `blk.40` and its `nextn` tensors, and `tools/qwen4_mtp_rt.py` packs any of them as they are (`--experts native`: the routed experts keep their own quant, the dense
tensors are written as Q8_0 / BF16 / F32). The engine reads the token embedding and the output head from the main model, so the runtime holds neither.

By hand (what Autumn Natter can point its `qwen4_mtp` key at):

```sh
python terminal/tools/qwen4_mtp_rt.py --gguf mtp-Qwen4-35B-A3B-Q4_K.gguf --out mtp-rt-mtp-Qwen4-35B-A3B-Q4_K --experts native
cp terminal/data/draft_vocab.bin mtp-rt-mtp-Qwen4-35B-A3B-Q4_K/
```

Set the run config's `qwen4_mtp` to that folder; the server adds `--mtp <folder> --spec 3 --spec-min-p 0.5`.

In setup (`strata launch`, `setup.py`), an MTP file of your own is used instead of the download: name it with `--gguf-file mtp=PATH` (`strata scan` finds it by content), or leave a
`mtp-Qwen4-35B-A3B-<quant>.gguf` in the model folder or its `MTP/` folder under another name than Unsloth's Q8_0 file (that one still takes the BF16 route, as before). The file is checked first
(a Qwen4-35B-A3B draft layer or a plain warning), packed into `mtp-rt-<file name>` beside the model, reused until the file changes, and found again when an install is adopted.

**Shared MTP drafters (Unsloth).**  A draft layer file that has no `token_embd.weight` and no `output.weight` of its own (the GGUF key `qwen4exp.nextn_shared_target_tensors` is true; Unsloth's
llama.cpp, unslothai/llama.cpp#240; for example `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, 2.8 GB instead of 4.9 GB) borrows both from the model it drafts for.  Strata's draft layer always
did: the engine reads the embedding and the output from the main model, and `dense.bin` never carries them, so the same converter packs such a file (`tools/qwen4_mtp_rt.py --experts native`,
which also reads the file's separate `hc_*_down` / `hc_*_inject` tensors as well as the merged form).  What is new is the check and the way in: `strata_control/shared_drafter.py` says in plain
words why a file is not usable (not shared, no draft block, or another width, expert count or vocabulary than the model's), and the Flash-Next install uses
one named with `--gguf-file mtp=PATH`, or a `mtp-*-shared-*.gguf` beside the model or in its `MTP/` folder, instead of fetching the ~5 GB of MTP tensors.  The runtime is `mtp-rt-<file name>`
next to the usual `rt` folder, which is left as it was.  The draft layer only works beside the model of the same width and vocabulary (as in llama.cpp, where it runs as an MTP draft only).

**A draft block marked compress ratio 4** (the Swift fine-tunes' own `blk.40`, which carries `indexer.*` tensors like the model's attention layers) is packed like any other: the runtime does not use its indexer, so the draft
layer attends densely over its window of recent tokens. That is the model's own attention while the context is within 2051 tokens (the indexer then selects every token) and an approximation of it beyond; the target
verifies every draft, so the text never changes, only the acceptance can. Measured on Swift-Qwen4-35B-A3B-Q8_K_XL (three RTX 3060, `--spec 4`): 59-73% of the drafts accepted, 62-73 tokens/s against 51 without drafting, and
72% accepted after a 14k-token prompt. A block whose experts are BF16, F16 or F32 in the file (the Swift Q8 file keeps them BF16) is quantized to Q8_0 by `tools/qwen4_mtp_rt.py --experts native`, for the engine has no native kernel for them.

Measured on an RTX 5070 Ti (UD-Q4_K_XL, `--spec 3`, the bench's two runs, 26 requests each, temperature 0), the same converter on both files:

| Draft-layer file | Runtime | VRAM the engine reports | Drafts accepted |
| --- | ---: | ---: | ---: |
| Q8_0 sidecar | 881 MB | 1,225 MiB | 622 of 860 (72.3%) |
| Q4_K file | 498 MB | 841 MiB | 670 of 992 (67.5%) |

The Q4_K layer saves 384 MiB of VRAM and accepts about 5 points fewer drafts. Decode speed was not separable from the run-to-run spread in two runs (short chat 66 and 81 tok/s, agent
session 110 and 106 tok/s, Q4_K then Q8_0), so no speed claim is made. The runtime Natter made from the Q8_0 file here holds the token embedding and head as well (2.0 GB in all);
the converter above leaves them out because the engine does not read them from it.

**Callers that use `tools/mtp_qwen4_rt.py` directly** (for example `--gguf FILE --out DIR`, as Natter does): since 2026-12-09 that tool no longer stops with "gate experts are 12, not Q8_0" on a
draft layer whose experts are not Q8_0. With no `--experts` given it keeps the file's own expert type, the same runtime `tools/qwen4_mtp_rt.py --experts native` writes (checked byte for byte on
Unsloth's `mtp-Qwen4-35B-A3B-Q4_K.gguf`: `experts.bin` 452,984,832 B of Q4_K, `dense.bin` 67,713,024 B). An explicit `--experts q4_0|iq4_nl|q8_0` still requantizes from a Q8_0 file only.

## 18. Repeatable answers on this path

`--deterministic` / `STRATA_DETERMINISTIC=1` is read by the same `main()` that serves the GGUF files at the `q4_lite` shape, before the model is
dispatched, so it applies here. It takes every missed expert to the card (`--pcie-frac 1`), keeps CPU experts out of the prompt
(`STRATA_PREFILL_CPU_SHARE=0`), fixes the draft window sizes (`STRATA_SPEC_FIXED=1`) and, in this fork since 2026-12-09, switches the adaptive expert
tier off (`--adapt-every 0`) and sets `STRATA_ADAPT_FETCH=0`, each only where you gave no value yourself.

Measured on UD-Q4_K_XL, an RTX 5070 Ti (16 GiB), `--mmap-experts --ple-io direct`, temperature 0, a 3,980-token prompt and 160 generated tokens,
three identical requests a server (the second and third resume 3,975 tokens from the prompt cache):

| Setting | Result |
| --- | --- |
| `STRATA_DETERMINISTIC=1` alone (before this change) | the three texts differ |
| plus `STRATA_ADAPT_FETCH=0` | the three texts the same once, different in two later starts |
| plus `STRATA_PF_PIN_GEMM=1` | different, and the first text differed between starts too |
| prompt cache off, adaptive tier on | different |
| plus `--adapt-every 0` (what `--deterministic` now does) | the three texts the same in every start tried (4 starts); the text of two separate starts the same in one pair and different in another |

- **Between starts the text can differ.** The expert cache is sized from the free VRAM when the engine starts (2,890 slots in one start, 2,918 in the next), so which experts sit on
  the card changes with what else uses it. Within one running server the answers repeated, cold or resumed from the cache.
- **`STRATA_ADAPT_FETCH` and `--deterministic`:** `STRATA_ADAPT_FETCH` (the PCIe share fills the expert cache) works through the adaptive tier, so `--deterministic` wins: with the tier off it
  has nothing to run on, even when the card's default or your own setting is `2`. The engine says so at start. To keep both, give `--adapt-every N` as well; the answers then may not repeat.
  Setting `STRATA_ADAPT_FETCH=0` beside `STRATA_DETERMINISTIC=1` changes nothing, and a run that is not deterministic keeps the card's default.
- **An explicit `--pcie-frac` or `--adapt-every` wins** (the engine says so at start). A run config with `--pcie-frac 0.05` keeps CPU experts in play: remove it for a run that must repeat.
- **What it costs:** the adaptive tier no longer learns the text, so the expert cache stays as the start filled it. Speed was not measured with it off here.
- One prompt, 160 tokens, one card: this is a first check, not a guarantee. The pinned prompt GEMM (`STRATA_PF_PIN_GEMM=1`) is a separate switch and did not help.

## 19. Unsloth UD-Q2_K_XL

`UD-Q2_K_XL` is the smallest file in Unsloth's [Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) repository that Strata offers. It is listed after
`UD-Q8_K_XL`, takes the same install steps as the other Unsloth files (`strata launch --family qwen4-35b-a3b --model UD-Q2_K_XL`, or the app's model list), and is never the default pick.

| File | Size | sha256 (the Hub's LFS id) |
| --- | ---: | --- |
| `UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` | 16.16 GB | `3f2281d1…ef0f75a` |
| `UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf` (the n-gram table) | 11.52 GB | the same file as UD-Q4_K_XL's second shard, so it is not downloaded twice |

What the header holds (read with `tools/qwen4_intake.py --hf unsloth/Qwen4-35B-A3B-GGUF --dir UD-Q2_K_XL`, which reads only the file header over HTTP, at the pinned revision):

- routed experts gate/up/down: IQ3_XXS/IQ3_XXS/IQ3_S in 24 layers, IQ3_XXS/IQ3_XXS/IQ4_XS in 16 layers, Q4_K in the one layer with dense experts;
- dense tensors: Q8_0, Q5_K, Q4_K, Q6_K and IQ4_XS; the draft layer (`blk.40`) is inside the file.

Despite the name, the experts are mostly 3-bit types. They are exactly the expert pairs UD-IQ3_XXS already uses, so the same kernels run them: the intake check says
NVIDIA (CUDA), AMD (HIP) and Mac (Metal) hold every type, and Intel Arc (SYCL) lacks IQ3_XXS / IQ3_S experts, the same as for UD-IQ3_XXS.

**Checked:** the file sizes and hashes come from the Hub; the type check is the header-only intake above; the trunk-view size in the table of
`terminal/strata_control/qwen4_family.py` is the header's trunk tensors plus the header, and the same sum gives the measured views of UD-IQ3_XXS and UD-Q4_K_XL to the byte.
**Not checked:** the model was not downloaded or run here, so there is no speed, quality (top-1 / KL) or VRAM number for it, and the pack size and the 15 GiB card floor are estimates
taken from UD-IQ3_XXS. Run it once and report the numbers (see [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md)).

## 20. Unsloth's DFlash2 drafter file (`dflash-Qwen4-35B-A3B-Q4_K_M.gguf`)

A GGUF with `general.architecture = dflash` (395 M weights: 5 layers, 16 heads, 2 K/V heads, hidden 2048, a 248,320-row selector; Q4_K with a few Q6_K tensors) is llama.cpp's layout of the same drafter as
RadixArk's `Qwen4-35B-A3B-Dflash2` checkpoint. The engine reads its own pack, not a GGUF, so Strata converts it once, on your computer, with no download:

```sh
python terminal/tools/dflash2_gguf_pack.py dflash-Qwen4-35B-A3B-Q4_K_M.gguf drafter.pack      # 3 s, 539 MB: Q8_0 matrices, bfloat16 selector (--q4_0 / --q4_0-selector make it smaller)
```

or name the GGUF in the run config and let the start make it (`drafting.convert_gguf_drafters`, once; the pack goes in the model data folder's `dflash2` folder, else beside the file, else `~/.cache/strata/dflash2`):

```json
"drafting": "dflash2",
"dflash2": {"pack": "/path/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "family": "qwen4"}
```

`"draft_model": "<gguf>"`, or `--draft-model <gguf>` in `args` / `user_args`, works the same. The conversion renames the tensors to the checkpoint's, changes nothing else in them, and sets the taps one layer
before the GGUF's `target_layers` (the GGUF says 20, 24, 28, 32, 36, the checkpoint 19, 23, 27, 31, 35: llama.cpp counts the layer whose input is read), so the start adds `--draft-tap block-input` unless you named a tap.
DFlash2 stays opt-in: nothing picks it for you, and the MTP layer is still the default drafter.

**Checked:** the file's tensor shapes against the checkpoint's safetensors header (read over HTTP, header only: every shape lines up, `use_gemma_norm` is false so no norm offset is needed); the pack passes
`custom_pack_ok` and the engine's own load; `dflash2_load_check` (a new test program, `cmake --build <dir> --target dflash2_load_check`) loads it on an RTX 5070 Ti with no target model, feeds random tap rows, and gets 7
finite, repeatable drafts in 0.59 ms a round with 528 MiB of VRAM; the flags `drafting.apply` builds carry the pack and `--draft-tap block-input`.
**Not checked:** the drafts were not compared with the checkpoint's own (its weights were not downloaded, so there is no numeric reference), and the drafter was not run against Qwen4-35B-A3B, so there are no
acceptance or speed numbers. Treat it as working but unmeasured until someone runs it with the model and compares it with MTP.
