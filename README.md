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

## How KVMem Works

KVMem keeps full native KV history in system RAM (and optional SSD) while bounding the active GPU working set, unifying **PolyStrata, NInfer, Radiance, and llama.cpp** behind one console and OpenAI-compatible API.

<div align="center">

![KVMem architecture: long history with a bounded GPU working set](docs/assets/kvmem-flow.svg)

</div>

- **Bounded VRAM, Full History:** Recalls only relevant KV blocks into GPU memory, avoiding slow WDDM RAM spillovers.
- **Sustained `xhigh` Reasoning:** Recycles GPU generation space as tokens stream—**Gen Reserve is reusable workspace, not an output cap**.
- **One-Click Console & Monitor:** Bundles Windows runtime (`START-HERE-EN.bat`), live VRAM/prefill ETA, recall hits, and speculative stats.
- **Agent-Ready APIs:** Exposes `/v1/chat/completions` & `/v1/responses` with prefix reuse for **OpenCode**, **Cline**, and coding agents.

---

## News

<!-- Maintenance: Keep both News sections in sync. Use Beijing time for release dates and link to the release pages. Keep package URLs, sizes, and checksums on Releases. -->

- **2026-12-05 · PolyStrata · Qwen4-35B-A3B Windows:** Rebased onto `v0.2.20-poly.10` with native **Qwen4-35B-A3B** (`qwen4exp`) KVMem (QSA indexer, GDN+PLE checkpoints, embedded MTP, SSD tier), 6 GB+ Speed (`16K/2K`, `Prefill=512`) and Quality (`32K/4K`, `10K Sink`) presets plus opt-in GPU Overlay vision, and 256K **3/3** recall across 6 GB / 8 GB / 16 GB GPUs (`2.24×` prefill / `1.89×` decode vs. native on 8 GB). [v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) · [Qwen4 256K Report](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)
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
| **[PolyStrata](docs/polystrata-integration.md)** | **Qwen4-35B-A3B** (`qwen4exp`), **Inkling 2 Mini**, **Qwen3.6-35B-A3B** (`qwen35moe`), **Gemma 4 26B-A4B** | `.gguf` | NVIDIA RTX 20–50, V100 (CUDA); AMD RX 7000 / 9000, Strix Halo (HIP) | [v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) · [v0.19.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **[NInfer](docs/multi-backend-differences.md)** | **Qwen3.5–3.8 Dense** (0.8B–27B), **Bonsai 2 27B** | `.ninfer` | NVIDIA RTX 20–50, TITAN RTX, V100 (CUDA) | [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1) · [Docker](docs/docker-image.md) |
| **[Radiance](docs/radiance-integration.md)** | **Qwen3.5 / 3.8 Dense** (`IQ3R-S`, `MXFP4`) | `.rad` | AMD RX 9060 XT (`gfx1200`), RX 9070 / XT / R9700 (`gfx1201`) | [v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1) · Source (Linux) |
| **[llama.cpp](docs/multi-backend.md)** | **Qwen3.5–3.8 Dense**, **Bonsai 2 27B**, full-attention GGUF | `.gguf` | NVIDIA RTX 20–50 (CUDA); AMD RX 6800–9070 XT (HIP/ROCm) | Source / older releases |

> [!NOTE]
> **Scope & Checksums:** Actual max context depends on available VRAM and host RAM; verify SHA-256 hashes, driver minimums (e.g., driver `>= 580` for CUDA 13 RTX 50 `v0.20.poly1`, CUDA 12 / `sm_70` for V100), and test scope on each release page (**Pre-release** = preview; **model weights supplied separately**). Guides: [Qwen3.5 Dense](docs/qwen35-dense-family.md) · [Bonsai](docs/bonsai-integration.md) · [PolyStrata](docs/polystrata-integration.md) · [Radiance](docs/radiance-integration.md) · [ROCm](docs/rocm.md).

---

<a id="quick-start"></a>

## Quick Start

1. **Extract to ASCII Path:** Unzip the [Release](https://github.com/kvmem/kvmem/releases) package to a short English path (e.g., `D:\KVMem`; keep model paths ASCII-only too).
2. **Launch Console:** Run **`START-HERE-EN.bat`** (or **`START-HERE-CN.bat`**), press Enter for the port, select your local model and GPU/preset.
3. **Start & Monitor:** Click **Check configuration → Start service**, then open **Chat** or **Monitor** (keep the console window open while serving).

Model formats: `.gguf` (**PolyStrata / llama.cpp**), `.ninfer` (**NInfer**), `.rad` (**Radiance**). Docs: [Windows](docs/windows-one-click.md) · [Linux](docs/linux-launcher.md) · [Console](docs/unified-console.md).

---

<a id="performance"></a>
<a id="defaults"></a>

## Benchmarks & Demos

### 256K on 16 GB VRAM: Without KVMem vs. With KVMem (Same GPU, Same Model)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-256k-ab-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-256k-ab-en-light.svg">
  <img alt="256K Context on 16 GB VRAM: Without KVMem vs. With KVMem" src="docs/assets/benchmarks/bench-256k-ab-en-light.svg" width="100%">
</picture>

<details>
<summary>Raw 256K A/B Tables · NInfer 5060 Ti (OOM / Solo / MTP / DFlash2) &amp; PolyStrata 32K → 256K</summary>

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

### 256K Across All Four Backends on 12–16 GB GPUs (With KVMem)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-4backends-256k-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-4backends-256k-en-light.svg">
  <img alt="256K Long-Context Across All Four Backends on 12-16 GB GPUs" src="docs/assets/benchmarks/bench-4backends-256k-en-light.svg" width="100%">
</picture>

<details>
<summary>Full Cross-Backend Table &amp; Source Reports</summary>

| Backend | Qualified GPU & Model | 256K Prefill / Decode | Peak VRAM | Report |
| --- | --- | ---: | ---: | --- |
| **Radiance** | RX 9070 XT 16 GB · Qwen3.8-27B `IQ3R-v4` + DFlash2-7 (`FP8` KV · Task 2) | **764.9 / 103.9** tok/s (final **109.2**) | **14.31 GiB** | [Task 2 JSON](docs/radiance/evidence/windows-gfx1201-dflash7-task2-256k.json) · [Comparison](docs/radiance/PERFORMANCE-COMPARISON.md) |
| **NInfer** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ3_S` + DFlash2-5 `Q4_K_M` (`INT8` KV · Task 2)<br>RTX 5060 Ti 16 GB · Qwen3.8-27B `GSQ-RCO IQ3_S` + Adaptive MTP (`INT8` KV · 256K A/B) | — / **62.1** tok/s (final **67.5–84.3**)<br>**568.8 / 52.2** tok/s (**3/3** recall, `78.6` recall dec.) | **14.83 GiB**<br>**13.50 GiB** | [DFlash2 report](docs/dflash2-kvmem-integration.md)<br>[256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) |
| **PolyStrata** | RTX 3080 Ti Laptop 16 GB · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2 (`Q8_0` KV · `v0.20.poly1`)<br>RTX 5050 Laptop 8 GB (35 W) · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2 (`Q8_0` KV · `v0.20.poly1`)<br>RTX 5050 6 GB sim (`Prefill=256`) · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2 (`Q8_0` KV)<br>RTX 3080 Ti Laptop 16 GB · Inkling 2 Mini `IQ3_S`, solo (`FP8` KV · 256K A/B)<br>RX 7800M 12 GB · Inkling 2 Mini `IQ3_S`, solo (`Q8_0` KV) | **670.2 / 60.9** tok/s (**3/3** recall)<br>**375.5 / 39.1** tok/s (**3/3** recall)<br>**323.6 / 33.5** tok/s (**3/3** recall)<br>**677.2 / 48.9** tok/s (**3/3** recall)<br>**205.8 / 43.7** tok/s (**3/3** recall) | **14.70 GiB**<br>**6.66 GiB**<br>**5.13 GiB**<br>**14.72 GiB**<br>< 12 GB | [Qwen4 256K report](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)<br>[Qwen4 256K JSON](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.json)<br>[v0.20.poly1 notes](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1)<br>[256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md)<br>[v0.19.poly2 notes](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **llama.cpp** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ4_XS` + MTP3 (`Q5_0` KV · Task 2) | **253.4 / 33.3** tok/s (final **38.2**) | **15.23 GiB** | [Performance report](docs/recommended-config-performance.md) |

</details>

*Metrics reflect each report's exact hardware, quantization, speculative mode, and workload.*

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
| Validation & Data | [Workflow](docs/multi-backend-repository.md) · [Versions](backends/versions.json) · [Docker](docs/docker-image.md) · [256K A/B](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [Records](docs/multi-backend-validation.md) · [Performance](docs/recommended-config-performance.md) · [Benchmarks](docs/benchmarks/) |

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
