<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Strata Autumn Edition</h3>
<p align="center">Run powerful AI on your own computer. A fork of <a href="https://github.com/Niko1221/Strata">Strata</a>.</p>

<p align="center">
  <a href="#whats-different">What's different</a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> · <a href="#help">Help</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/based_on-Strata_0.2.28%2B-0ab887" alt="Based on Strata 0.2.28 and its main of 2026-12-07">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
</p>

<p align="center"><sub><b>English</b> · Upstream Strata, without this fork's changes: <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Chat, code and work with images, locally. No account needed.

## What's different

Everything in upstream Strata up to its main of 2026-12-07 (7f7dda380, after 0.2.28 and Control 0.1.75.2), plus these changes.

| Change | What you get | Default |
| --- | --- | --- |
| [Qwen4 files as published](#qwen4-files-as-published) | Unsloth's Qwen4-35B-A3B files run without a converted copy | On |
| [System messages mid-chat](#system-messages-mid-chat) | Later instructions reach the model as system turns | On, if the model's template allows it |
| [Tools switched on mid-chat](#tools-switched-on-mid-chat) | A new tool is callable without changing the prompt's start | When the app asks |
| [Live speed counters](#live-speed-counters) | Prompt and generation speeds while a reply streams, and in the log | Log: on. Stream: when the app asks |
| [Faster small batches on Qwen3.6](#faster-small-batches-on-qwen36) | Tensor-core math for 2 to 8 tokens at a time, and a held kernel where a last wave would leave multiprocessors idle | On |
| [Draft-layer files of any quant](#draft-layer-files-of-any-quant) | A Q4_K (or other) MTP file of your own is packed and used, 384 MiB less VRAM than the Q8_0 one | On, when you name the file or leave it beside the model |
| [Expert fetching on a layer split](#expert-fetching-on-a-layer-split) | The PCIe share fills each stage's expert cache, as on one card | On where it is on for one card |
| [Prompt router, two reductions](#prompt-router-two-reductions) | The prompt path picks each token's experts with two warp reductions | On, sm_80 and newer |
| [Stop unsure drafts](#stop-unsure-drafts) | Skips drafts that are unlikely to be accepted | Off |
| [CPU expert math](#cpu-expert-math) | Several tokens share one read of an expert | On, AVX2 without AVX-512 |
| [Steadier prompt math](#steadier-prompt-math) | The same bits however a prompt is split | Off |
| [Q2_0 packs without AVX-512](#q2_0-packs-without-avx-512) | The Q2_0 pack starts on an AVX2 processor instead of stopping | On |

Ready-made downloads come from upstream and do **not** contain these changes. [Build this fork from source](#install).

<details>
<summary><b>Details and measurements</b></summary>

### Qwen4 files as published

Setup and the engine read the Unsloth shards directly, including with `--model-path`. No 40-block split copy is written.
[Build and run Qwen4](#qwen4).

### System messages mid-chat

On `/v1/chat/completions`, a `system` or `developer` message later in a chat stays a system turn. Strata checks the loaded
template once at start. Qwen4-35B-A3B writes such a turn itself. Qwen3.5 and Qwen3.8 templates refuse one ("System message
must be at the beginning"), so Strata replaces just that refusal with the system turn. Qwen3.6's template leaves one out
without a word, so Strata writes it where it is. Nothing else renders differently.
A template that cannot place such a turn gets it as a user message, as upstream does. The Messages and Responses APIs are
unchanged.

### Tools switched on mid-chat

On `/v1/chat/completions`, `chat_template_kwargs.tools` is the list written into the prompt, and `tools` is every tool the
model may call. Calls are read against `tools` and its schemas. `[]` writes no tools section. `/health` reports
`"chat_template_tools_override": true`.

### Live speed counters

Ported from [Autumn Inference](https://github.com/frostyautumnleaf/autumn-inference). On `/v1/chat/completions`, `"timings_per_token": true` puts llama.cpp's `timings` on every streamed
piece of text and progress, and `"return_progress": true` sends the prompt's length at once. With `include_usage` the last chunk
carries `timings` too. After each request the log shows llama.cpp's prompt and generation speed lines. With `--batch` slots,
only the final numbers are sent.

### Faster small batches on Qwen3.6

Ported from [Lamina](https://github.com/eddoursul/Lamina), for NVIDIA cards of compute capability 8.0 and newer. Output matches the old math to float rounding, not bit for bit.
`STRATA_Q36_IL=exact` keeps the bitwise kernels.

Since 2026-12-07 a 1-tile kernel with its registers held to five blocks an SM (Lamina 1ff54433f) takes products whose last wave
of blocks would leave multiprocessors idle (for example 5,120 rows on a 70-SM card). Lamina measured the 27B's Q6_K products
into 5,120 rows 15% sooner on an RTX 5070 Ti (decode +0.5 to 0.7%) and slower than the old kernel where the last wave was
already full, so the launch checks the occupancy of each card first. Here the parity test passes with the new shape
(RTX 5070 Ti, bitwise against the interleaved kernels); the speed has not been measured in this fork. It does not touch
Qwen4's path.

Measured on an RTX 5070 Ti with Qwen3.6-35B-A3B UD-Q2_K_XL: single products were 1.5 to 2.8 times as fast, and a
1,011-token prompt read in small batches went from about 710 to 838 tok/s. [Qwen3.6 guide](docs/QWEN36.md#speed-and-exactness).

### Draft-layer files of any quant

Setup used only Unsloth's Q8_0 draft layer (built from a download). It now also packs an MTP GGUF of your own, of any quant the draft-layer tool takes: a Q4_K file is 498 MB on disk and
841 MiB of VRAM against 881 MB and 1,225 MiB for the Q8_0 one, and accepted 67.5% of its drafts against 72.3% on an RTX 5070 Ti (26 requests each). How to name it, and the by-hand
commands: [docs/QWEN4_35B.md](docs/QWEN4_35B.md#17-draft-layer-mtp-files-of-any-quant). Not measured on a split or on 3060s.

### Expert fetching on a layer split

`STRATA_ADAPT_FETCH=2` (the PCIe share also fills the expert cache; on by default for a card of 16 GiB or less, or an RTX 30/40 card of 13 GiB or less) was
switched off by the engine whenever `--layer-split` ran across cards. In `strata serve` it now runs on a split: each stage admits into its own card's cache and the
residency table of every card is patched before its next window. `STRATA_ADAPT_FETCH_SPLIT=0` brings the old behaviour back; `--batch`, helper
cards, a peer tier and the other cases the start-up line names still turn it off. Checked here only with one card split in two stages
(`--layer-split 20`, RTX 5070 Ti, UD-Q4_K_XL, a short decode): 256 windows, 0 mismatches between the host's and each stage's residency table
(`STRATA_ADAPT_CHECKRES=1`). **It has not been run on two or more real cards**, and the speed gain on a split was not measured. The text it
gives is not bit-for-bit the same as without it (see [repeatable answers](docs/DETERMINISTIC.md): `--deterministic` turns it off).

### Prompt router, two reductions

Ported from [Lamina](https://github.com/eddoursul/Lamina) 7daddf8b4, for NVIDIA cards of compute capability 8.0 and newer (the RTX 30 series and up).
The prompt path's router now keeps each lane's best probability and finds each pick with two integer warp reductions, where it ran a
ten-step shuffle search for every pick. It picks the same experts with the same weights: the new `route_parity` test, against a host reference at
the compiled shape's 256 experts and 8 picks, passes (RTX 5070 Ti, sm_120); older cards keep the shuffle code. The speed was not measured here, and
Lamina's message gives no number for it. Qwen4 and Qwen3.6 use it for every prompt chunk.

### Stop unsure drafts

`--spec-min-p P` ends a step's drafts before the first one whose probability is below `P`. It needs a model file with an
MTP block. It has not been measured.

### CPU expert math

Ported from [Basalt](https://github.com/jesdga95/basalt), for Q4_K, Q5_K and Q6_K experts. `STRATA_KQ_MULTI=0` turns it off.
Q4_K and Q5_K give the same bits as before. Q6_K differs at float rounding.

In a benchmark of the math on its own, it was about 1.4 to 2 times as fast with four or more tokens per expert
(Ryzen 7 5800X).

If the engine runs out of memory, try `STRATA_KQ_MULTI=0`.

### Steadier prompt math

Also from Basalt (by Giveen). `STRATA_PF_PIN_GEMM=1` keeps the dense prompt math independent of how many tokens are
read together. On an RTX 5070 Ti, all 10 shapes in the test gave identical bits with it on, and none did with it off.
Some calls are slower. A shape with no suitable method keeps the old behaviour. Its effect on overall speed has not been measured.

### Q2_0 packs without AVX-512

Upstream's Q2_0 pack (a pack folder without `native_experts.txt`) stops with "this CPU cannot run the expert kernel" on a
processor without AVX-512, such as an Intel Xeon E5 v4. Here its experts run on AVX2. In a benchmark of the math on its own,
on a Ryzen 7 5800X, it was as fast as Strata's AVX2 math for the other Q2_0 layout. A whole model has not been run this way.

</details>

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS, UD-Q2_K_XL (the smallest file), UD-Q5_K_XL, UD-Q6_K_XL, UD-Q8_K_XL.

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

### This fork, from source

You need an NVIDIA driver and the CUDA toolkit on Linux. Other systems: see [source install](docs/SOURCE_INSTALL.md).

```sh
git clone https://github.com/frostyautumnleaf/strata-autumn-edition.git
```

```sh
cd strata-autumn-edition && ./setup.sh --build
```

`--build` matters: without it, setup may fetch a ready-made upstream engine that has none of the engine changes above.

> [!IMPORTANT]
> Setup cannot compile the Qwen4-35B-A3B engine. Even with `--build` it looks for upstream's ready-made one, without
> these changes. Build Qwen4 by hand, as below.

<a id="qwen4"></a>

### Qwen4-35B-A3B, with pictures and drafting

For Linux with an NVIDIA card, the CUDA toolkit, CMake, Ninja, a C++ compiler and Python 3.10 or newer. Run every command
from the `strata-autumn-edition` folder. Nothing here downloads a model.

[Autumn Natter](https://github.com/frostyautumnleaf/autumn-natter) users can skip this: **Install** for Strata under Program in the
settings does the building and preparing.

**1. Model files.** Put these from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) in
`models/`:

| File | For |
| --- | --- |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | The model |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | The model's second half, found beside the first |
| `mmproj-BF16.gguf` | Pictures (optional) |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` (in `MTP/`) | Drafting (optional) |

**2. Python packages**

```sh
python3 -m venv .venv
```

```sh
.venv/bin/pip install -r terminal/requirements.txt
```

**3. The engine.** It is compiled for Qwen4's shape (`q4_lite`) and runs no other model family.

```sh
cmake -S engine -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=native
```

```sh
cmake --build build-q4lite --target strata -j8
```

`./build-q4lite/strata --geometry` should print `q4_lite`. `native` builds for the cards in this PC. For another PC, name
them: `75` (RTX 20), `86` (RTX 30), `89` (RTX 40), `120` (RTX 50), or a list such as `"86;120"`. Pascal and Volta cards
also need `-DSTRATA_EXPERIMENTAL_SM60=ON` and a CUDA 12 toolkit.

**4. The picture reader** (skip without pictures)

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
```

```sh
cmake --build build-vision --target strata-vision -j8
```

This one reads pictures on the CPU and uses no graphics memory. For one that runs on the card, add
`-DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native` to the first command, then set `"gpu": true` below.

**5. Prepare the model.** The pack is a small index beside the files, about 0.8 GB. The model itself is not copied.

```sh
.venv/bin/python terminal/tools/iq_pack.py --gguf models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out pack-qwen4 --compat-bf16
```

```sh
PYTHONPATH=terminal .venv/bin/python -c "from strata_control import qwen4_family as q; q.write_uniform_profile('expert-profile.bin')"
```

For drafting, also make the draft layer (about 1.9 GB):

```sh
.venv/bin/python terminal/tools/mtp_qwen4_rt.py --gguf models/mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp-qwen4
```

**6. Save this as `qwen4.json`**

```json
{
  "exe": "build-q4lite/strata",
  "arch": "qwen4exp_q4_lite",
  "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
  "tokenizer": "pack-qwen4/tokenizer",
  "args": ["--pack", "pack-qwen4",
           "--native", "models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
           "--expert-profile", "expert-profile.bin",
           "--expert-cache", "auto", "--prefill", "4096",
           "--max-context", "32768", "--kv", "fp16",
           "--spec", "2", "--vram-reserve-mib", "512", "--vision"],
  "qwen4_mtp": "mtp-qwen4",
  "qwen4_mtp_mode": "on",
  "qwen4_mtp_spec": 3,
  "vision": {
    "exe": "build-vision/bin/strata-vision",
    "mmproj": "models/mmproj-BF16.gguf",
    "model": "models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "gpu": false,
    "max_tokens": 300
  },
  "env": {"STRATA_NO_ARENA_THP": "1"}
}
```

- **No pictures:** remove `"--vision"` and the `"vision"` section.
- **No drafting:** remove the three `qwen4_mtp` lines.
- **Several cards:** add `"gpu": [0, 1, 2]`. The layers are split between them.

**7. Start it**

```sh
.venv/bin/python terminal/serve/server.py --engine strata --config qwen4.json --port 8095
```

Then open `http://127.0.0.1:8095/` to chat, or point an app at `http://127.0.0.1:8095/v1`. After a `git pull`, repeat
steps 3 and 4. [Measurements and tuning](docs/QWEN4_35B.md).

### Upstream release builds

The app and the one-line installers below are **upstream Strata**, without this fork's changes.

<a id="option-a-the-strata-app"></a>

#### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.31-windows-x64-setup.exe` · `Strata-0.2.31-linux-x86_64.AppImage` · `Strata-0.2.31-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

#### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report an upstream bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

Please do not report problems with this fork's changes upstream.

## Credits

- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and contributors: the project this fork is built on (MIT).
- **[Lamina](https://github.com/eddoursul/Lamina)** by eddoursul: Qwen3.6 tensor-core math and the draft cutoff ([MIT notice](notices/LAMINA-MIT.txt)).
- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo and contributors, including Giveen: CPU expert math and steadier prompt math ([MIT notice](notices/BASALT-MIT.txt)).

## Sponsors of Strata

The sponsors and supporters below back **upstream Strata**, not this fork.

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee goes to the author of Strata and helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations with Strata:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

