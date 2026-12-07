<div align="center">

**English** | [简体中文](README.zh-CN.md)

# KVMem

**Virtualizing Million-Token Long Context & Deep Reasoning on Consumer GPUs (6–16 GB VRAM).**

[![Release](https://img.shields.io/github/v/release/kvmem/kvmem?label=Release&color=2563eb)](https://github.com/kvmem/kvmem/releases/latest)
[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2609.04852-b31b1b)](https://arxiv.org/abs/2609.04852)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-475569)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%7C%20AMD%20ROCm%2FHIP-0f766e)

[Latest Release (v0.20.poly1)](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) · [Quick Start](#quick-start) · [Choose a Backend](#backends) · [Benchmarks](#performance) · [Docs](#documentation) · [Paper](#paper)

</div>

---

> [!TIP]
> **New in [v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) — Qwen4-35B-A3B up to 256K on 6 GB+ GPUs:** Run full `UD-Q4_K_M` (`32.77 GiB`) across **6 GB / 8 GB / 16 GB** VRAM at **33.5–60.9 tok/s** with **3/3 (100%)** recall, zero-CLI **Speed (`16K/2K`) / Quality (`32K/4K + 10K Sink`)** presets, embedded MTP-2, and opt-in **GPU Overlay** vision ([Qwen4 256K Report](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)).

## How KVMem Works

KVMem keeps full native KV history in system RAM (and optional SSD) while bounding the active GPU working set, unifying **PolyStrata, NInfer, Radiance, and llama.cpp** behind one console and OpenAI-compatible API.

<div align="center">

![KVMem architecture: long history with a bounded GPU working set](docs/assets/kvmem-flow.svg)

</div>

- **Bounded VRAM, More GPU Experts:** Recalls only relevant KV blocks into GPU memory, avoiding WDDM RAM spillovers and keeping VRAM free for **MoE routed experts** (`73.8×` more initial GPU experts on 8 GB Qwen4).
- **Sustained `xhigh` Reasoning:** Recycles GPU generation space as tokens stream—**Gen Reserve is reusable workspace, not an output cap**.
- **One-Click Presets & GPU Overlay Vision:** Zero-CLI **Speed / Quality** presets with auto model adaptation (`Q8_0` KV, embedded MTP), live prefill ETA, and opt-in **GPU Overlay** vision (`0 VRAM` idle on single NVIDIA GPU).
- **Agent-Ready APIs:** Exposes `/v1/chat/completions` & `/v1/responses` with prefix reuse and a `10K` pinned system-prompt sink (`Quality` preset) for **OpenCode**, **Cline**, and coding agents.

---

## News

<!-- Maintenance: Keep both News sections in sync. Use Beijing time for release dates and link to the release pages. Keep package URLs, sizes, and checksums on Releases. -->

- **2026-12-05 · PolyStrata · Qwen4-35B-A3B Windows (5 NVIDIA & AMD Packages):** Rebased onto `v0.2.20-poly.10` with native **Qwen4-35B-A3B** (`qwen4exp`) KVMem (QSA indexer, GDN+PLE checkpoints, embedded MTP, SSD tier), 6 GB+ **Speed** (`16K/2K`, `Prefill=512`) and **Quality** (`32K/4K + 10K Sink`) presets, opt-in **GPU Overlay** vision, and 5 standalone packages covering RTX 20–50 / V100 and AMD RX 6000 / 7000 / 9000 / Strix Halo; 6 / 8 / 16 GB 256K **3/3** recall (`33.5–60.9 tok/s`, `2.24×` prefill / `1.89×` steady decode vs. native on 8 GB). [v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) · [Qwen4 256K Report](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)
- **2026-12-04 · PolyStrata · NVIDIA & AMD Windows:** Unified CUDA & Radeon HIP packages with **Inkling 2 Mini** (optional dSpark), **Gemma 4 26B-A4B**, `Q8_0` KV, WDDM budget guardrails, live prefill ETA, and vision input. [v0.19.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2)
- **2026-11-14 · Radiance · AMD RX 9060 / 9070 XT Windows:** 256K 16 GB preset with DFlash2, multimodal vision, and live GPU telemetry (`gfx1200` / `gfx1201`). [v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1)
- **2026-10-31 · NInfer & PolyStrata · NVIDIA Windows:** Shared console UI, auto VRAM sizing, multi-GPU NInfer DFlash2 splitting, and experimental V100 support. [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1)

[All releases](https://github.com/kvmem/kvmem/releases)

---

<a id="backends"></a>
<a id="downloads"></a>

## Choose Your Backend & Download

**[Latest Release (v0.20.poly1)](https://github.com/kvmem/kvmem/releases/latest)** · **[All Releases](https://github.com/kvmem/kvmem/releases)**

| Backend | Supported Models | Format | GPUs | Release |
| --- | --- | --- | --- | --- |
| **[PolyStrata](docs/polystrata-integration.md)** | **Qwen4-35B-A3B** (`qwen4exp`), **Inkling 2 Mini**, **Qwen3.6-35B-A3B** (`qwen35moe`), **Gemma 4 26B-A4B** | `.gguf` | NVIDIA RTX 20–50, V100 (CUDA); AMD RX 6000 / 7000 / 9000, Strix Halo (HIP) | **[v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1)** · [v0.19.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **[NInfer](docs/multi-backend-differences.md)** | **Qwen3.5–3.8 Dense** (0.8B–27B), **Bonsai 2 27B** | `.ninfer` | NVIDIA RTX 20–50, TITAN RTX, V100 (CUDA) | [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1) · [Docker](docs/docker-image.md) |
| **[Radiance](docs/radiance-integration.md)** | **Qwen3.5 / 3.8 Dense** (`IQ3R-S`, `MXFP4`) | `.rad` | AMD RX 9060 XT (`gfx1200`), RX 9070 / XT / R9700 (`gfx1201`) | [v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1) · Source (Linux) |
| **[llama.cpp](docs/multi-backend.md)** | **Qwen3.5–3.8 Dense**, **Bonsai 2 27B**, full-attention GGUF | `.gguf` | NVIDIA RTX 20–50 (CUDA); AMD RX 6800–9070 XT (HIP/ROCm) | Source / older releases |

> [!NOTE]
> **Scope, Drivers & Qualification:** Actual max context depends on available VRAM and host RAM; verify SHA-256 hashes and driver requirements on each release page (for `v0.20.poly1`: CUDA 13 driver `>= 580` for RTX 50, CUDA 12 for RTX 20/30/40 & V100, latest Adrenalin driver for AMD RX 6000/7000/9000 & Strix Halo; **Pre-release** = preview; **model weights supplied separately**). Qwen4 256K inference is runtime-qualified on 6 / 8 / 16 GB NVIDIA setups; AMD `v0.20.poly1` HIP packages pass full compilation and clean-PATH checks while AMD Qwen4 runtime qualification is in progress. Guides: [Qwen3.5 Dense](docs/qwen35-dense-family.md) · [Bonsai](docs/bonsai-integration.md) · [PolyStrata](docs/polystrata-integration.md) · [Radiance](docs/radiance-integration.md) · [ROCm](docs/rocm.md).

---

<a id="quick-start"></a>

## Quick Start

1. **Extract to ASCII Path:** Unzip the [Release](https://github.com/kvmem/kvmem/releases) package to a short English path (e.g., `D:\KVMem`; keep model paths ASCII-only too).
2. **Launch & Pick Model:** Run **`START-HERE-EN.bat`** (or **`START-HERE-CN.bat`**), press Enter for the port, choose your local model (first shard `00001-of-...` for split GGUFs), preset, and GPU.
3. **Start & Monitor:** Click **Check configuration → Start service**, then open **Chat** or **Monitor** (keep the console window open while serving).

> [!NOTE]
> **Qwen4-35B-A3B (`v0.20.poly1`) Quick Tips:** Download any quantization that fits your RAM/disk (e.g., `UD-Q3_K_XL`, `UD-Q4_K_M`, `UD-Q4_K_XL`, `Q8_0`) from [Hugging Face (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) or [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF)—`Q8_0` KV, thinking effort, and embedded MTP auto-adapt. All 6 GB+ GPUs default to **Speed** (`16K/2K`, `Prefill=512`; set `256` if 6 GB desktop VRAM is tight), or pick **Quality** (`32K/4K + 10K Sink`, 6 GB+) for deeper recall and long Agent system prompts. For vision, place `mmproj-F16/BF16.gguf` beside the GGUF and enable it in **Templates & vision** (**`GPU Overlay`** on single NVIDIA GPU; **`CPU`** on AMD or tight 6 GB).

Model formats: `.gguf` (**PolyStrata / llama.cpp**), `.ninfer` (**NInfer**), `.rad` (**Radiance**). Docs: [Windows](docs/windows-one-click.md) · [Linux](docs/linux-launcher.md) · [Console](docs/unified-console.md).

---

<a id="performance"></a>
<a id="defaults"></a>

## Benchmarks & Demos

### Qwen4-35B-A3B at 256K on 6–16 GB VRAM (v0.20.poly1)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-qwen4-256k-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-qwen4-256k-en-light.svg">
  <img alt="Qwen4-35B-A3B at 256K on 6-16 GB VRAM and 8 GB Controlled A/B vs Native PolyStrata" src="docs/assets/benchmarks/bench-qwen4-256k-en-light.svg" width="100%">
</picture>

<details>
<summary>Raw Qwen4-35B-A3B 256K Tables · 6 / 8 / 16 GB Scaling &amp; Controlled 8 GB A/B vs. Native PolyStrata</summary>

#### 6 GB / 8 GB / 16 GB 256K Ladder (`Qwen4-35B-A3B-UD-Q4_K_M`, `Q8_0` KV, Embedded MTP-2, Thinking `high`)

| Tier & Preset | 64K→256K Prefill | 64K→256K Decode | 256K 3-Needle Recall | Peak / Steady VRAM | Initial GPU Experts |
| --- | ---: | ---: | --- | ---: | ---: |
| **6 GB Cap (`Speed 16K/2K`, `Prefill=256`)** | `323.6–325.5 tok/s` | `33.5–37.9 tok/s` | **3/3 (100%)** · TTFT `5.28 s` · `37.3 tok/s` | **5.13** / `5.03 GiB` | `763 / 10,496` (`1.4 GiB`) |
| **6 GB Cap (`Quality 32K/4K + 10K Sink`, `P=256`)** | `319.9–324.8 tok/s` | `33.1–34.7 tok/s` | **3/3 (100%)** · TTFT `5.82 s` · `37.8 tok/s` | **5.18** / `5.04 GiB` | `745 / 10,496` (`1.4 GiB`) |
| **8 GB RTX 5050 35 W (`Speed 16K/2K`, `P=512`)** | `375.5–379.2 tok/s` | `39.0–42.9 tok/s` | **3/3 (100%)** · TTFT `3.97 s` · `40.4 tok/s` | **6.66** / `6.32 GiB` | `1,771 / 10,496` (`3.3 GiB`) |
| **8 GB RTX 5050 35 W (`Quality 32K/4K + 10K Sink`, `P=256`)** | `323.1–327.2 tok/s` | `33.3–44.2 tok/s` | **3/3 (100%)** · TTFT `5.16 s` · `37.5 tok/s` | **6.66** / `6.29 GiB` | `1,834 / 10,496` (`3.4 GiB`) |
| **16 GB RTX 3080 Ti (`Speed 16K/2K`, `P=512`)** | `567.5–677.5 tok/s` | `49.6–60.9 tok/s` | **3/3 (100%)** · TTFT `3.20 s` · `55.3 tok/s` | **14.70** / `14.33 GiB` | `6,102 / 10,496` (`11.2 GiB`) |

#### Controlled 8 GB A/B on Same RTX 5050 35 W (`Qwen4-35B-A3B-UD-Q4_K_M`, Same `strata-poly.exe`)

| Workload & Arm | 256K Prefill | Decode | Wall Time | Startup Pinned RAM | Initial GPU Experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Multi-Turn 256K + MTP + High · KVMem (`16K/2K`)** | **375.5 tok/s** (`2.24×`) | **40.5 tok/s** avg (`1.89×`) | **10m 19s** steady (`2.04×` faster) | **0 MiB** | **1,771 / 10,496** (`73.8×`) |
| Multi-Turn 256K + MTP + High · Native `--kv-resident 32K` | `167.8 tok/s` | `21.4 tok/s` avg | `21m 03s` steady | Static 262K cells | `24 / 10,496` |
| **Single-Shot 256K (`--no-draft`) · KVMem (`B=2K, R=1K`)** | **418.3 tok/s** | **21.75 tok/s** (`1.51×–2.89×`) | **10m 28s** | **0 MiB** | **1,775 / 10,240** |
| Single-Shot 256K (`--no-draft`) · BasinKV (`sphere+INT4`) | `187.6 tok/s` | `14.38 tok/s` | `23m 00s` | `1,320 MiB` | `1,073 / 10,240` |
| Single-Shot 256K (`--no-draft`) · Native `--kv-resident 2K` | `187.0 tok/s` | `8.27 tok/s` | `23m 05s` | `~2,720 MiB` | `138 / 10,240` |
| Single-Shot 256K (`--no-draft`) · BasinKV (`quest+INT8`) | `185.1 tok/s` | `7.52 tok/s` | `23m 19s` | `2,600 MiB` | `327 / 10,240` |

</details>

[Qwen4 256K Report](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md) · [Raw JSON](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.json)

### Qwen3.8-27B Dense at 256K on 16 GB VRAM (AMD Radiance & NVIDIA NInfer)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-qwen38-27b-256k-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-qwen38-27b-256k-en-light.svg">
  <img alt="Qwen3.8-27B Dense at 256K on 16 GB VRAM: AMD RX 9070 XT Radiance and NVIDIA RTX 5060 Ti NInfer" src="docs/assets/benchmarks/bench-qwen38-27b-256k-en-light.svg" width="100%">
</picture>

<details>
<summary>Full Cross-Backend 256K Table &amp; Source Reports (Radiance / NInfer / PolyStrata / llama.cpp)</summary>

| Backend | Qualified GPU & Model | 256K Prefill / Decode | Peak VRAM | Report |
| --- | --- | ---: | ---: | --- |
| **Radiance** | RX 9070 XT 16 GB · Qwen3.8-27B `IQ3R-v4` + DFlash2-7 (`FP8` KV · Task 2) | **764.9 / 103.9** tok/s (final **109.2**) | **14.31 GiB** | [Task 2 JSON](docs/radiance/evidence/windows-gfx1201-dflash7-task2-256k.json) · [Comparison](docs/radiance/PERFORMANCE-COMPARISON.md) |
| **NInfer** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ3_S` + DFlash2-5 `Q4_K_M` (`INT8` KV · Task 2)<br>RTX 5060 Ti 16 GB · Qwen3.8-27B `GSQ-RCO IQ3_S` + Adaptive MTP (`INT8` KV · 256K A/B) | — / **62.1** tok/s (final **67.5–84.3**)<br>**568.8 / 52.2** tok/s (**3/3** recall, `78.6` recall dec.) | **14.83 GiB**<br>**13.50 GiB** | [DFlash2 report](docs/dflash2-kvmem-integration.md)<br>[256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) |
| **PolyStrata** | RTX 3080 Ti Laptop 16 GB · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2 (`Q8_0` KV · `v0.20.poly1`)<br>RTX 5050 Laptop 8 GB (35 W) · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2 (`Q8_0` KV · `v0.20.poly1`)<br>RTX 5050 6 GB sim (`Prefill=256`) · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2 (`Q8_0` KV)<br>RTX 3080 Ti Laptop 16 GB · Inkling 2 Mini `IQ3_S`, solo (`FP8` KV · 256K A/B)<br>RX 7800M 12 GB · Inkling 2 Mini `IQ3_S`, solo (`Q8_0` KV) | **670.2 / 60.9** tok/s (**3/3** recall)<br>**375.5 / 39.1** tok/s (**3/3** recall)<br>**323.6 / 33.5** tok/s (**3/3** recall)<br>**677.2 / 48.9** tok/s (**3/3** recall)<br>**205.8 / 43.7** tok/s (**3/3** recall) | **14.70 GiB**<br>**6.66 GiB**<br>**5.13 GiB**<br>**14.72 GiB**<br>< 12 GB | [Qwen4 256K report](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)<br>[Qwen4 256K JSON](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.json)<br>[v0.20.poly1 notes](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1)<br>[256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md)<br>[v0.19.poly2 notes](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **llama.cpp** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ4_XS` + MTP3 (`Q5_0` KV · Task 2) | **253.4 / 33.3** tok/s (final **38.2**) | **15.23 GiB** | [Performance report](docs/recommended-config-performance.md) |

</details>

*Metrics reflect each report's exact hardware, quantization, speculative mode, and workload.*

### 16 GB VRAM: Without KVMem vs. With KVMem (Dense 27B & MoE 26B)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-256k-ab-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-256k-ab-en-light.svg">
  <img alt="256K Context on 16 GB VRAM: Without KVMem vs. With KVMem" src="docs/assets/benchmarks/bench-256k-ab-en-light.svg" width="100%">
</picture>

<details>
<summary>Raw 256K A/B Tables · NInfer 5060 Ti (OOM / Solo / MTP / DFlash2) &amp; PolyStrata Inkling 2 Mini 32K → 256K</summary>

#### RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S` (`NInfer v0.19.1`, `INT8` KV, `--ngram-draft-tokens 0`)

| Configuration | Peak VRAM | Turns 1–5 Avg | Turn 5 (254K) Prefill / Decode | Speedup vs. Solo | Draft Accept (T1–T5 / Recall) | Turn 6 Recall (254K) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Without KVMem** (`--no-kvmem`) | `15.64 GiB` (OOM) | — | **Startup OOM (`rc=1`)** | — | — | Cannot launch |
| **KVMem · Solo** (`--spec none`) | **`12.73 GiB`** | `28.7 tok/s` | `573.6` / `28.7 tok/s` | `1.00×` | — | TTFT `2.86 s` · `28.8 tok/s` · **3/3** |
| **KVMem · Adaptive MTP (★ Fastest)** | **`13.50 GiB`** | **`49.4 tok/s`** | `568.8` / **`52.2 tok/s`** | **`1.82×`** (`1.72×` avg) | **`52.5%`** / **`96.7%`** | TTFT `3.00 s` · **`78.6 tok/s`** · **3/3** |
| **KVMem · DFlash2-5 (`Q3_K_M`)** | `14.40 GiB` | `43.1 tok/s` | `569.6` / `49.4 tok/s` | `1.72×` (`1.50×` avg) | `29.7%` / `40.0%` | TTFT **`2.61 s`** · `51.2 tok/s` · **3/3** |

#### RTX 3080 Ti Laptop 16 GB · `Inkling 2 Mini IQ3_S` (`PolyStrata v0.19.poly2`, `FP8` KV, Solo `--no-draft`)

| Checkpoint | Without KVMem (`Dynamic`, `3,072 -> 2,737` experts) | With KVMem (`B=32K, R=4K`, `3,072/3,072` experts) |
| --- | ---: | ---: |
| **32K** | 1133.5 / 48.27 tok/s (`100.0%`) | 949.7 / **49.50 tok/s** (`100.0%`) |
| **64K** | 840.7 / 39.97 tok/s (`100.0%`) | 706.2 / **46.27 tok/s** (`100.0%`) |
| **128K** | 399.0 / 26.20 tok/s (`97.6%`) | 698.5 / **43.34 tok/s** (`100.0%`) |
| **192K** | 310.3 / 21.62 tok/s (`97.4%`) | 699.8 / **44.89 tok/s** (`100.0%`) |
| **256K** | 249.4 / 18.16 tok/s (`95.0%`) | **677.2 / 48.94 tok/s** (`100.0%`, `14.72 GiB`) |
| **256K Recall** | Wall `7.80 s` / 19.55 tok/s · `3/3` | Prompt **1.36 s** / **47.26** tok/s · **3/3 (100%)** |

</details>

[Full 256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [Raw JSON](docs/benchmarks/kvmem-on-vs-off-256k-20261204.json)

### `xhigh` Deep Reasoning on 16 GB VRAM (Pelican Cycling Demo)

| `medium` | `xhigh` |
| :---: | :---: |
| ![Pelican cycling HTML output with medium reasoning](docs/assets/pelican-reasoning/medium.gif) | ![Pelican cycling HTML output with xhigh reasoning](docs/assets/pelican-reasoning/xhigh.gif) |

RTX 5060 Ti 16 GB · 27B IQ3 local runs under bounded Gen Reserve ([demo notes](docs/demos/pelican-reasoning.md)).

---

<a id="apis"></a>

## OpenAI-Compatible APIs & Agent Integration

Streaming `/v1/chat/completions` and `/v1/responses` at `http://127.0.0.1:18200/v1` (model IDs via `/v1/models`) for **OpenCode**, **Cline**, and local agents; set listen host `0.0.0.0` + API key for LAN access. See [Runtime guide](docs/multi-backend.md) and [Backend differences](docs/multi-backend-differences.md).

---

<a id="source"></a>

## Build from Source & Docker

```sh
git clone --recurse-submodules https://github.com/kvmem/kvmem.git
cd kvmem
python scripts/prepare-backends.py
python scripts/prepare-backends.py --check
```

Uses pinned submodules and ordered patches (`backends/versions.json`; GitHub ZIPs omit submodules). See [Build guide](docs/multi-backend-repository.md), [ROCm guide](docs/rocm.md), and [Docker image](docs/docker-image.md).

---

<a id="documentation"></a>

## Documentation

| Topic | Guides |
| --- | --- |
| Startup & Console | [Windows](docs/windows-one-click.md) · [Linux](docs/linux-launcher.md) · [Console](docs/unified-console.md) |
| Backends & Tuning | [Runtime](docs/multi-backend.md) · [Differences](docs/multi-backend-differences.md) · [PolyStrata](docs/polystrata-integration.md) · [Qwen3.5 Dense](docs/qwen35-dense-family.md) · [Bonsai](docs/bonsai-integration.md) · [ROCm](docs/rocm.md) |
| AMD Radiance | [Integration](docs/radiance-integration.md) · [Comparisons](docs/radiance/PERFORMANCE-COMPARISON.md) · [Overhead](docs/radiance-execution-overhead-20261107.md) |
| KV Memory Design | [Architecture](docs/architecture.md) · [Graph recall](docs/graph-recall.md) · [RAM / SSD tiering](docs/active-kv-tiering.md) · [Contract](docs/memory-backend-contract.md) |
| Validation & Data | [Workflow](docs/multi-backend-repository.md) · [Versions](backends/versions.json) · [Docker](docs/docker-image.md) · [Qwen4 256K](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md) · [256K A/B](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [Records](docs/multi-backend-validation.md) · [Performance](docs/recommended-config-performance.md) · [Benchmarks](docs/benchmarks/) |

---

## Community, Privacy, Credits & Citation

- **Community:** **QQ group `1040777853`** · [GitHub Issues](https://github.com/kvmem/kvmem/issues) (include KVMem version, GPU, driver, model, flags, and sanitized logs).
- **Update Checks & Privacy:** The console checks `updates.kvmem.ai` at most once every 24h using only version, channel, OS, mode, and `first_install` / `first_version` flags (**no device ID, hardware, paths, or prompts**; IPs stripped at edge; never auto-downloads). Opt out via UI or `KVMEM_NO_UPDATE_CHECK=1` / `DO_NOT_TRACK=1` ([details](scripts/windows/README.md#automatic-update-checks--自动检查更新), [source](scripts/launcher/update_check.py)).
- **Credits & Licenses:** KVMem code & docs are [Apache License 2.0](LICENSE). Thanks to [PolyStrata](https://github.com/simplexai-labs/PolyStrata), [llama.cpp](https://github.com/ggml-org/llama.cpp), [Neroued/ninfer](https://github.com/Neroued/ninfer), [ninfer-all](https://github.com/iamwavecut/ninfer-all), Ryan-gsq, [kvmem-actkv](https://github.com/melis2023/kvmem-actkv), and community contributors & testers (including melis and redsnow23). Backends, cuBLAS, and weights follow their own licenses ([backends/versions.json](backends/versions.json)).

<a id="paper"></a>

### Paper & Citation

[KVMem: Virtualizing Million-Token Agent Workspaces on a Consumer GPU](https://arxiv.org/abs/2609.04852)

<details>
<summary>BibTeX</summary>

```bibtex
@misc{chai2026kvmem,
  title         = {{KVMem}: Virtualizing Million-Token Agent Workspaces on a Consumer {GPU}},
  author        = {Di Chai and Leye Wang and Zeshen Su and Zhiguo Xia and Zhihang Yu},
  year          = {2026},
  eprint        = {2609.04852},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.04852}
}
```

</details>
