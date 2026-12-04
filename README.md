<div align="center">

**English** | [简体中文](README.zh-CN.md)

# KVMem

**Virtualizing Million-Token Long Context & Deep Reasoning on Consumer GPUs (8–16 GB VRAM).**

[![Release](https://img.shields.io/github/v/release/kvmem/kvmem?label=Release&color=2563eb)](https://github.com/kvmem/kvmem/releases/latest)
[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2609.04852-b31b1b)](https://arxiv.org/abs/2609.04852)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-475569)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%7C%20AMD%20ROCm%2FHIP-0f766e)

[Latest Release (v0.19.poly2)](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) · [Quick Start](#quick-start) · [Choose a Backend](#backends) · [Benchmarks](#performance) · [Docs](#documentation) · [Paper](#paper)

</div>

---

## How KVMem Works

KVMem preserves complete native KV history in system RAM (with optional SSD tiering) while keeping the active GPU working set strictly bounded. A local browser console, chat workspace, live telemetry monitor, and OpenAI-compatible APIs unify four inference backends (**PolyStrata, NInfer, Radiance, and llama.cpp**) across NVIDIA and AMD GPUs.

<div align="center">

![KVMem architecture: long history with a bounded GPU working set](docs/assets/kvmem-flow.svg)

</div>

- **Bounded GPU Working Set, Full Native History:** Recall only the relevant historical KV blocks into a fixed GPU budget alongside RAM and optional SSD tiering, avoiding silent WDDM spillovers into shared system memory.
- **Sustained `xhigh` Deep Reasoning:** KVMem recycles GPU generation space as tokens stream—so **Gen Reserve is reusable workspace, not a cumulative output cap**, keeping long reasoning chains responsive on 8–16 GB VRAM.
- **Unified Console & Live Monitor:** Standalone one-click Windows launchers (`START-HERE-EN.bat` / `START-HERE-CN.bat`), in-page local file browser, template-driven reasoning effort presets, and real-time GPU VRAM, prefill ETA, cache recall, and speculative acceptance telemetry.
- **Agent-Ready State Reuse & OpenAI APIs:** Local `/v1/chat/completions` and `/v1/responses` endpoints with multi-session prefix caching and tool-continuation checkpoints for OpenCode, Cline, and local coding agents.

---

## News

<!-- Maintenance: Keep both News sections in sync. Use Beijing time for release dates and link to the release pages. Keep package URLs, sizes, and checksums on Releases. -->

- **2026-12-04 · PolyStrata · NVIDIA RTX 20 / 30 / 40 / 50, Tesla V100 & AMD Radeon RX 7000 / 9000 · Windows**\
  Standalone Windows packages for PolyStrata now cover both NVIDIA CUDA and AMD Radeon HIP GPUs (including Strix Halo), adding **Inkling 2 Mini** (with optional dSpark graph-replay acceleration) and **Gemma 4 26B-A4B** alongside Qwen3.6 MoE, `Q8_0` KV cache, WDDM VRAM budget guardrails, live prefill progress & ETA, and NVIDIA / AMD multimodal vision input. [v0.19.poly2 downloads and notes](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2)
- **2026-11-14 · Radiance · AMD Radeon RX 9060 XT / 9070 / 9070 XT · Windows**\
  The Radiance pre-release adds a 256K context preset for 16 GB GPUs with DFlash2 speculative decoding, multimodal image input, and live GPU utilization, VRAM, temperature, and power monitoring (`gfx1200` for RX 9060 XT; `gfx1201` for RX 9070 / 9070 XT). [v0.19.rad1 downloads and notes](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1)
- **2026-10-31 · NInfer & PolyStrata · NVIDIA RTX 20 / 30 / 40 / 50 & Tesla V100 · Windows**\
  Stable dual-backend release uniting NInfer and PolyStrata behind one console and chat UI with automatic VRAM budget estimation and multi-GPU DFlash2 layer splitting on NInfer (experimental PolyStrata support on V100). [v0.19.1 downloads and notes](https://github.com/kvmem/kvmem/releases/tag/v0.19.1)

[All releases](https://github.com/kvmem/kvmem/releases)

---

<a id="backends"></a>
<a id="downloads"></a>

## Choose Your Backend & Download

**[Latest Release (v0.19.poly2)](https://github.com/kvmem/kvmem/releases/latest)** · **[All Releases (previews & older versions)](https://github.com/kvmem/kvmem/releases)**

Pick the backend and package matching your GPU, OS, and target model family:

| Backend | Models (KVMem-enabled) | Format | GPUs | Prebuilt Release |
| --- | --- | --- | --- | --- |
| **[PolyStrata](docs/polystrata-integration.md)** | **Inkling 2 Mini**, **Qwen3.6-35B-A3B** (Ornith 1.5, Tiel / Cyber-Tiel Coder, `qwen35moe`), **Gemma 4 26B-A4B** | `.gguf` (+ `mmproj` for vision) | NVIDIA RTX 20 / 30 / 40 / 50, Tesla V100 (CUDA); AMD RX 7000 / 9000, Strix Halo (HIP/ROCm) | [v0.19.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) (NVIDIA & AMD) · [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1) (NVIDIA) |
| **[NInfer](docs/multi-backend-differences.md)** | **Qwen3.5 Dense** (0.8B / 2B / 4B / 9B / 27B), **Qwen3.6 / Qwen3.8 27B**, **Ternary Bonsai 2 27B** & compatible fine-tunes | `.ninfer` | NVIDIA RTX 20 / 30 / 40 / 50, TITAN RTX, Tesla V100 (CUDA) | [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1) (Windows) · [Docker](docs/docker-image.md) (Linux) |
| **[Radiance](docs/radiance-integration.md)** | **Qwen3.5 / Qwen3.8 Dense** (`IQ3R-S`, `MXFP4`) | `.rad` | AMD Radeon RX 9060 XT (`gfx1200`), RX 9070 / 9070 XT / R9700 (`gfx1201`) | [v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1) (Windows preview) · Source (Linux) |
| **[llama.cpp](docs/multi-backend.md)** | **Qwen3.5 Dense**, **Qwen3.6 / Qwen3.8 27B**, **Ternary Bonsai 2 27B**, other compatible full-attention GGUF models | `.gguf` | NVIDIA RTX 20–50 (CUDA); AMD RX 6800–9070 XT (HIP/ROCm) | Source build / older releases |

> [!NOTE]
> **Hardware & Qualification Scope:** Architecture support does not guarantee every card tier, quantization, or feature combination has been hardware-qualified; compiled targets remain constrained by available VRAM and host RAM. Check each release page for SHA-256 checksums, driver requirements (for example CUDA 13 NVIDIA driver `>= 580` for RTX 50 `v0.19.poly2`, `sm_70` / CUDA 12 builds for V100), and validation scope. **Model weights are supplied separately.** Releases marked **Pre-release** are for testing.
> See [Qwen3.5 Dense family](docs/qwen35-dense-family.md), [Bonsai integration](docs/bonsai-integration.md), [PolyStrata integration](docs/polystrata-integration.md), [Radiance integration](docs/radiance-integration.md), and the [ROCm guide](docs/rocm.md).

---

<a id="quick-start"></a>

## Quick Start

Standalone Windows packages bundle Python and runtime dependencies—no external Python, Node.js, CUDA Toolkit, or ROCm SDK installation is required:

1. **Extract to an ASCII Path:** Download the matching package from [Releases](https://github.com/kvmem/kvmem/releases) and extract it to a short **English (ASCII-only) directory** such as `D:\KVMem`. Keep both the package and model paths free of non-ASCII / Chinese characters.
2. **Launch the Console:** Double-click **`START-HERE-EN.bat`** (or **`START-HERE-CN.bat`** for Chinese), press Enter to confirm the port, pick your local model file via the in-page browser, apply a preset (or choose your GPU and budgets manually), and adapt reasoning effort from the model template.
3. **Start & Monitor:** Click **Check configuration → Start service**. Once ready, open **Chat** from the top bar, connect an OpenAI client, or inspect live VRAM, prefill progress & ETA, cache recall, and speculative throughput in **Monitor**. *(Keep the startup console window open while the service is running; closing it stops inference cleanly.)*

Use `.gguf` models for **PolyStrata / llama.cpp**, `.ninfer` for **NInfer**, and `.rad` for **Radiance**. See [Windows one-click startup](docs/windows-one-click.md), the [Linux launcher](docs/linux-launcher.md), and the [Console guide](docs/unified-console.md).

---

<a id="performance"></a>
<a id="defaults"></a>

## Benchmarks & Demos

### 256K on 16 GB VRAM: Without KVMem vs. With KVMem (Same GPU, Same Model)

Why KVMem matters at **256K context** on a 16 GB GPU (single-stream, greedy, controlled same-GPU & same-model runs):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-256k-ab-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-256k-ab-en-light.svg">
  <img alt="256K Context on 16 GB VRAM: Without KVMem vs. With KVMem" src="docs/assets/benchmarks/bench-256k-ab-en-light.svg" width="100%">
</picture>

- **Dense 27B (`NInfer v0.19.1` · RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S`):** Native 256K **OOMs at startup** (`3.86 GiB` left after weights vs. `8.51–9.80 GiB` required). With KVMem (`B=32K, R=4K`), all three configurations fit inside 16 GB and pass **3/3 recall**—and with `--ngram-draft-tokens 0` to compare pure neural drafting on the identical 27B base, **Adaptive MTP wins at `52.2 tok/s`** at 254K (`49.4` avg, `78.6` recall, **`13.50 GiB`** VRAM, **`1.82×`** over Solo `28.7 tok/s`), beating `Q3_K_M` **DFlash2-5** (`49.4 tok/s` at 254K, `43.1` avg, `14.40 GiB` VRAM).
- **MoE 26.4B (`PolyStrata v0.19.poly2` · RTX 3080 Ti Laptop 16 GB · `Inkling 2 Mini IQ3_S`):** Without KVMem, 16 GB VRAM fills by 128K and evicts routed experts (`3,072 -> 2,737`), dropping 256K decode to `18.16 tok/s`; KVMem pins **100% (`3,072/3,072`) experts** in VRAM for **`48.94 tok/s`** decode (**`2.70×` faster**) and **`677.2 tok/s`** inc. prefill (**`2.72×` faster**).
- **Verified Long-Range Accuracy:** Every KVMem 256K run achieves **3/3 (100%)** needle recall spanning early (32K), mid (128K), and late (256K) turns.

<details>
<summary>Raw 256K A/B Tables: NInfer 5060 Ti (OOM / Solo / MTP / DFlash2) &amp; PolyStrata 32K → 256K Scaling</summary>

#### RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S` (`NInfer v0.19.1`, `INT8` KV, `--ngram-draft-tokens 0`)

| Configuration | Peak VRAM | Turns 1–5 Avg Decode | Turn 5 (254K) Prefill / Decode | Speedup vs. Solo | Draft Accept (T1–T5 / Recall) | Turn 6 Recall (254K) |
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

*Full commands, OOM logs, and per-turn raw data: [256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) ([JSON](docs/benchmarks/kvmem-on-vs-off-256k-20261204.json)).*

### 256K Across All Four Backends on 12–16 GB GPUs (With KVMem)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-4backends-256k-en-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-4backends-256k-en-light.svg">
  <img alt="256K Long-Context Across All Four Backends on 12-16 GB GPUs" src="docs/assets/benchmarks/bench-4backends-256k-en-light.svg" width="100%">
</picture>

<details>
<summary>Full Cross-Backend Benchmark Table &amp; Source Reports</summary>

| Backend | Qualified GPU & Model | 256K Prefill / Decode | Peak VRAM | Report |
| --- | --- | ---: | ---: | --- |
| **Radiance** | RX 9070 XT 16 GB · Qwen3.8-27B `IQ3R-v4` + DFlash2-7 (`FP8` KV · Task 2) | **764.9 / 103.9** tok/s (final **109.2**) | **14.31 GiB** | [Task 2 JSON](docs/radiance/evidence/windows-gfx1201-dflash7-task2-256k.json) · [Comparison](docs/radiance/PERFORMANCE-COMPARISON.md) |
| **NInfer** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ3_S` + DFlash2-5 `Q4_K_M` (`INT8` KV · Task 2)<br>RTX 5060 Ti 16 GB · Qwen3.8-27B `GSQ-RCO IQ3_S` + Adaptive MTP (`INT8` KV · 256K A/B) | — / **62.1** tok/s (final **67.5–84.3**)<br>**568.8 / 52.2** tok/s (**3/3** recall, `78.6` recall dec.) | **14.83 GiB**<br>**13.50 GiB** | [DFlash2 report](docs/dflash2-kvmem-integration.md)<br>[256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) |
| **PolyStrata** | RTX 3080 Ti Laptop 16 GB · Inkling 2 Mini `IQ3_S`, solo (`FP8` KV · 256K A/B)<br>RX 7800M 12 GB · Inkling 2 Mini `IQ3_S`, solo (`Q8_0` KV) | **677.2 / 48.9** tok/s (**3/3** recall)<br>**205.8 / 43.7** tok/s (**3/3** recall) | **14.72 GiB**<br>< 12 GB | [256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md)<br>[v0.19.poly2 notes](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **llama.cpp** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ4_XS` + MTP3 (`Q5_0` KV · Task 2) | **253.4 / 33.3** tok/s (final **38.2**) | **15.23 GiB** | [Performance report](docs/recommended-config-performance.md) |

</details>

*These measurements reflect each report's specific hardware, quantization, speculative mode, and launch settings and do not imply identical performance on other cards or configurations.*

### `xhigh` Deep Reasoning on a 16 GB GPU (Pelican Cycling Demo)

**RTX 5060 Ti 16 GB · 27B IQ3 model · real local runs.** Original HTML outputs from the release video comparing `medium` vs. `xhigh` reasoning settings under bounded Gen Reserve:

| `medium` | `xhigh` |
| :---: | :---: |
| ![Pelican cycling HTML output with medium reasoning](docs/assets/pelican-reasoning/medium.gif) | ![Pelican cycling HTML output with xhigh reasoning](docs/assets/pelican-reasoning/xhigh.gif) |

Context limits, request caps, and model stop conditions still apply. See [demo notes](docs/demos/pelican-reasoning.md) for provenance and scope.

---

<a id="apis"></a>

## OpenAI-Compatible APIs & Agent Integration

KVMem exposes streaming OpenAI-compatible `/v1/chat/completions` and `/v1/responses` endpoints (default base URL `http://127.0.0.1:18200/v1`, query `/v1/models` for the loaded model ID), ready for **OpenCode**, **Cline**, and custom coding agents. Tool calling and multimodal image support vary by backend and model.

For LAN access, switch the console listen host to `0.0.0.0` and set an API key. See the [Runtime guide](docs/multi-backend.md) and [Backend differences](docs/multi-backend-differences.md) for parameters, defaults, and supported combinations.

---

<a id="source"></a>

## Build from Source & Docker

```sh
git clone --recurse-submodules https://github.com/kvmem/kvmem.git
cd kvmem
python scripts/prepare-backends.py
python scripts/prepare-backends.py --check
```

Engines use pinned submodules and ordered local patches (`backends/versions.json`); GitHub-generated source ZIPs omit submodule contents. See [source preparation and builds](docs/multi-backend-repository.md), the [ROCm guide](docs/rocm.md) for AMD builds, and [Docker image](docs/docker-image.md) (`scripts/docker/build.sh` for building the NInfer Linux worker container).

---

<a id="documentation"></a>

## Documentation

| Topic | Guides |
| --- | --- |
| Startup & Console | [Windows one-click startup](docs/windows-one-click.md) · [Linux launcher](docs/linux-launcher.md) · [Console guide](docs/unified-console.md) |
| Backends & Settings | [Runtime guide](docs/multi-backend.md) · [Backend differences](docs/multi-backend-differences.md) · [PolyStrata integration](docs/polystrata-integration.md) · [Qwen3.5 Dense family](docs/qwen35-dense-family.md) · [Bonsai integration](docs/bonsai-integration.md) · [ROCm guide](docs/rocm.md) |
| Radiance on AMD | [Windows & Linux integration guide](docs/radiance-integration.md) · [Benchmark comparisons](docs/radiance/PERFORMANCE-COMPARISON.md) · [Execution overhead notes](docs/radiance-execution-overhead-20261107.md) |
| KV Retrieval & Memory | [Architecture](docs/architecture.md) · [Graph recall](docs/graph-recall.md) · [RAM / SSD tiering](docs/active-kv-tiering.md) · [Memory backend contract](docs/memory-backend-contract.md) |
| Builds & Validation | [Development workflow](docs/multi-backend-repository.md) · [Backend versions & licenses](backends/versions.json) · [Docker image](docs/docker-image.md) · [256K A/B report](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [Validation records](docs/multi-backend-validation.md) · [Performance report](docs/recommended-config-performance.md) · [Benchmark data](docs/benchmarks/) |

Reports retain their original versions, hardware, and settings. Browse [docs/](docs/) for all topics.

---

## Community, Privacy, Credits & Citation

### Community & Feedback

**QQ group: 1040777853** · [GitHub Issues](https://github.com/kvmem/kvmem/issues)

When reporting an issue, please include your KVMem version, GPU, driver version, model, launch configuration, and logs (with any private conversation content removed).

### Update Checks & Privacy

By default, the local console checks `updates.kvmem.ai` at most once every 24 hours for new KVMem releases (sending only the KVMem version, release package channel, OS platform, check mode, and boolean `first_install` / `first_version` flags—**no device/install ID, hardware details, model paths, or prompts**; client IPs are stripped at the edge and the server only returns release metadata and aggregates version distribution; updates are never downloaded or installed automatically). Disable automatic checks in the console UI or set `KVMEM_NO_UPDATE_CHECK=1` / `DO_NOT_TRACK=1`. See [Automatic update checks](scripts/windows/README.md#automatic-update-checks--自动检查更新) and [update_check.py](scripts/launcher/update_check.py).

### Credits & Licenses

KVMem's own source code and documentation are licensed under the [Apache License, Version 2.0](LICENSE).

Thanks to [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata), [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [Neroued/ninfer](https://github.com/Neroued/ninfer), [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all), and community contributors—including Ryan-gsq and contributors to 3090/4090 adaptations, adaptive MTP, fast prefill, and n-gram drafting. LRFU / GQA max references [melis2023/kvmem-actkv](https://github.com/melis2023/kvmem-actkv). Thanks to testers including melis and redsnow23.

Each backend retains its upstream license and third-party notices; see [backends/versions.json](backends/versions.json) and bundled package licenses. cuBLAS follows the NVIDIA CUDA EULA. Model weights are distributed separately under their own licenses.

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
