<div align="center">

[English](README.md) | **简体中文**

# KVMem

**在 6–16 GB 消费级显存上，虚拟化百万级长上下文与持续深度推理。**

[![Release](https://img.shields.io/github/v/release/kvmem/kvmem?label=Release&color=2563eb)](https://github.com/kvmem/kvmem/releases/latest)
[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2609.04852-b31b1b)](https://arxiv.org/abs/2609.04852)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-475569)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%7C%20AMD%20ROCm%2FHIP-0f766e)

[最新版本 (v0.20.poly2)](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2) · [快速开始](#quick-start) · [后端与下载](#backends) · [实测性能](#performance) · [文档索引](#documentation) · [论文引用](#paper)

</div>

---

> [!TIP]
> **[v0.20.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2) 升级 PolyStrata `v0.2.20-poly.13`，Qwen4 256K 预填充再提速 2.06×–2.54×：** 同机 8 GB RTX 5050 Laptop（35 W）256K 预填充跃升至 **950.8 tok/s**（`2.54×`）、64K–256K 稳态解码 **49.53 tok/s**（`+21.6%`，四轮总用时 **-59.2%**）、内存抖动清零且三针召回 **3/3**；同步带来原生 **Qwen4 DMTP**、开箱 **Auto-Vision**、**Agent 工具轮工作集刷新**、极速 **8K** / 质量 **16K** 思考上限、监控台**纯预填充 / KVMem 耗时拆分**与实验性 **GTX 10 / 16** CUDA 12 支持。

## 工作原理与核心能力

KVMem 将完整原生 KV 历史保存在系统内存（可选 SSD）中，把活跃 GPU 工作集锁定在固定显存预算内，以统一控制台和 OpenAI API 串联 **PolyStrata、NInfer、Radiance、llama.cpp** 四大引擎。

<div align="center">

![KVMem 架构图：有界显存工作集承载超长历史](docs/assets/kvmem-flow.svg)

</div>

- **有界显存，腾出更多 MoE 专家：** 仅按需召回相关 KV 块进入 GPU，避免 Windows WDDM 静默溢入共享内存导致骤降，同时把宝贵显存留给 **MoE 路由专家**（8 GB 跑 Qwen4 初始常驻专家达原版 **73.8×**）。
- **支持 `xhigh` 持续推理：** 生成空间循环回收，**Gen Reserve 是可复用工作区而非输出上限**。
- **双预设免调参 + 自动识图 + 拆分监控：** 提供 6 GB+ **极速 / 质量** 双预设并自动适配模型（`Q8_0` KV、内置 MTP / 显存感知 DMTP、**8K / 16K** 思考上限），监控台将**纯预填充算力**与 **KVMem 耗时**拆列显示，并支持开箱 **Auto-Vision**（≥ 8 GB NVIDIA 单卡自动 **GPU Overlay** 无图 0 显存占用）。
- **Agent 友好 API：** 提供 `/v1/chat/completions` 与 `/v1/responses`，支持前缀复用、**工具轮工作集刷新**及 `8K + 8K` 首尾保留（质量档），直连 **OpenCode**、**Cline** 等工具。

---

## News · 最新发布

<!-- 维护约定：中英文 News 同步更新。发布日期使用北京时间，并链接到对应发布页。下载直链、包大小和校验值放在 Releases。 -->

- **2026-12-13 · PolyStrata · v0.20.poly2 Windows（5 套 A/N 卡整合包）：** 底层升级至 `v0.2.20-poly.13`，新增解码期预填充暂存显存回收（`two_scratch_`）、自适应 WDDM 显存借用（`auto`）、默认 `STRATA_POLY_MIRROR=0`、原生 **Qwen4 DMTP**（最高 7 步草稿、显存感知自动适配）、开箱 **Auto-Vision**、**Agent 工具轮工作集刷新**、极速 **8K** / 质量 **16K** 思考上限、监控台**纯预填充 / KVMem 耗时拆分**与实验性 **Pascal / GTX 16** CUDA 12 支持；同机 RTX 5050 8 GB 256K 预填充提速 **2.06×–2.54×**（`950.8 tok/s`）、稳态解码 **+19.5%–21.6%**（`49.53 tok/s`）、四轮总用时减少 **47.6%–59.2%**，内存抖动清零且 **3/3** 精准召回。[v0.20.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2)
- **2026-12-05 · PolyStrata · Qwen4-35B-A3B Windows（5 套 A/N 卡整合包）：** 升级至 `v0.2.20-poly.10`，原生接入 **Qwen4-35B-A3B**（`qwen4exp`，含 QSA 索引器、GDN+PLE 检查点、内置 MTP 与 SSD 溢出）、6 GB+ **极速档**（`16K/2K`、`Prefill=512`）与 **质量档**（`32K/4K + 10K 保留前缀`）及按需 **GPU Overlay** 视觉；一次打包覆盖 RTX 20–50 / V100 与 AMD RX 6000 / 7000 / 9000 / Strix Halo，6 / 8 / 16 GB 256K 实测 **33.5–60.9 tok/s** 且召回均 **3/3**（8 GB 对比原版 Prefill **2.24×**、稳态 Decode **1.89×**）。[v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) · [Qwen4 256K 实测报告](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)
- **2026-12-04 · PolyStrata · NVIDIA & AMD Windows：** 同时覆盖 CUDA 与 Radeon HIP（含 Strix Halo），新增 **Inkling 2 Mini**（可选 dSpark）、**Gemma 4 26B-A4B**、`Q8_0` KV、显存防溢出、Prefill ETA 与视觉输入。[v0.19.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2)
- **2026-11-14 · Radiance · AMD RX 9060 / 9070 XT Windows：** 新增 16 GB 256K 预设、DFlash2、图文输入与 GPU 实时遥测（`gfx1200` / `gfx1201`）。[v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1)
- **2026-10-31 · NInfer & PolyStrata · NVIDIA Windows：** 统一双后端控制台、显存自动预算与 NInfer 多卡 DFlash2 拆分（V100 PolyStrata 为实验支持）。[v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1)

[查看全部 Release](https://github.com/kvmem/kvmem/releases)

---

<a id="backends"></a>
<a id="downloads"></a>

## 后端矩阵与运行包下载

**[最新正式版 (v0.20.poly2)](https://github.com/kvmem/kvmem/releases/latest)** · **[全部发布](https://github.com/kvmem/kvmem/releases)**

| 后端 | 支持模型 | 格式 | 支持显卡 | 下载 / 获取 |
| --- | --- | --- | --- | --- |
| **[PolyStrata](docs/polystrata-integration.md)** | **Qwen4-35B-A3B**（`qwen4exp`）、**Inkling 2 Mini**、**Qwen3.6-35B-A3B**（`qwen35moe`）、**Gemma 4 26B-A4B** | `.gguf` | NVIDIA RTX 20–50、V100、GTX 10/16 与 P100/P40*（CUDA）；AMD RX 6000 / 7000 / 9000、Strix Halo（HIP） | **[v0.20.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2)** · [v0.20.poly1](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly1) |
| **[NInfer](docs/multi-backend-differences.md)** | **Qwen3.5–3.8 Dense**（0.8B–27B）、**Bonsai 2 27B** | `.ninfer` | NVIDIA RTX 20–50、TITAN RTX、V100（CUDA） | [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1) · [Docker](docs/docker-image.md) |
| **[Radiance](docs/radiance-integration.md)** | **Qwen3.5 / 3.8 Dense**（`IQ3R-S`、`MXFP4`） | `.rad` | AMD RX 9060 XT（`gfx1200`）、RX 9070 / XT / R9700（`gfx1201`） | [v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1) · 源码（Linux） |
| **[llama.cpp](docs/multi-backend.md)** | **Qwen3.5–3.8 Dense**、**Bonsai 2 27B** 等全注意力 GGUF | `.gguf` | NVIDIA RTX 20–50（CUDA）；AMD RX 6800–9070 XT（HIP/ROCm） | 源码编译 / 历史发布 |

> [!NOTE]
> **范围、驱动与验证说明：** 可用上下文仍受显存与系统内存容量限制；下载前请在 Release 页面核对 SHA-256、驱动要求（如 `v0.20.poly2` 中 RTX 50 需 CUDA 13 驱动 `>= 580`，RTX 20/30/40、V100 与*实验性* GTX 10/16、P100/P40 需 CUDA 12 驱动 `>= 525`，AMD RX 6000/7000/9000 与 Strix Halo 需最新 Adrenalin 驱动；**Pre-release** 为预览版；**模型权重需自行下载**）。Qwen4 256K 已在 NVIDIA 平台完成实机验证；AMD `v0.20.poly2` HIP 整合包已通过全量编译与 clean-PATH 依赖校验。详见 [Qwen3.5 Dense](docs/qwen35-dense-family.md) · [Bonsai](docs/bonsai-integration.md) · [PolyStrata](docs/polystrata-integration.md) · [Radiance](docs/radiance-integration.md) · [ROCm](docs/rocm.md)。

---

<a id="quick-start"></a>

## 快速开始

1. **解压至纯英文路径：** 从 [发布页](https://github.com/kvmem/kvmem/releases) 下载对应运行包，解压到简短纯英文目录（如 `D:\KVMem`；模型路径同样勿含中文）。
2. **启动并选模型：** 双击 **`START-HERE-CN.bat`**（英文 **`START-HERE-EN.bat`**），回车确认端口，在页面内选定本地模型（分片模型选首个 `00001-of-...` 即可）、预设与显卡。
3. **启动与监控：** 点击 **检查配置 → 启动服务**，随后进入 **聊天** 或 **监控** 查看实时遥测（运行期间请勿关闭启动窗口）。

> [!NOTE]
> **Qwen4-35B-A3B（`v0.20.poly2`）选型提示：** 可从 [Hugging Face (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 或 [ModelScope](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) 按内存与硬盘空间自选量化版本（如 `UD-Q3_K_XL`、`UD-Q4_K_M`、`UD-Q4_K_XL`、`Q8_0` 等），控制台会自动适配 `Q8_0` KV、思考分档、自适应 WDDM 显存借用（`auto`）与 `MTP=3`。6 GB+ 显卡均可在 **极速档**（`16K/2K`，`Prefill=1024`，**8K** 思考上限）与 **质量档**（`32K/4K`，`8K+8K` 首尾保留，`CacheMin=2048`，`Prefill=2048`，**16K** 思考上限，侧重 Agent 多轮与长思考）间自由切换。在模型同目录放置 `mmproj-F16.gguf` 或 [Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) 即可零配置自动启用识图（≥ 8 GB NVIDIA 单卡自动 **`GPU Overlay`**，6 GB 或 AMD 自动 **`CPU`**）与 DMTP（≥ 10 GB 显存自动开启）。

模型格式：`.gguf`（**PolyStrata / llama.cpp**）、`.ninfer`（**NInfer**）、`.rad`（**Radiance**）。详见 [Windows 指南](docs/windows-one-click.md) · [Linux 启动](docs/linux-launcher.md) · [控制台](docs/unified-console.md)。

---

<a id="performance"></a>
<a id="defaults"></a>

## 实测性能与效果演示

### 8–16 GB 显存跑满 256K：Qwen4-35B-A3B（v0.20.poly2 实测）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-qwen4-256k-poly2-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-qwen4-256k-poly2-zh-light.svg">
  <img alt="Qwen4-35B-A3B 256K 实测（v0.20.poly2）：8 GB RTX 5050 相对 v0.20.poly1 与原版跃升及 8/16 GB 稳态曲线" src="docs/assets/benchmarks/bench-qwen4-256k-poly2-zh-light.svg" width="100%">
</picture>

<details>
<summary>展开 Qwen4-35B-A3B 256K 原始数据 · v0.20.poly2（RTX 5050 8 GB &amp; RTX 3080 Ti 16 GB）与 v0.20.poly1 6 GB / BasinKV 基线</summary>

#### RTX 5050 Laptop 8 GB (35 W) 同机复测（`UD-Q4_K_M`，`Q8_0` KV，`16K/2K`，`high` 思考，每轮 160 token，内置 MTP；增幅均相对 `v0.20.poly1`）

| 测试版本与配置 | 256K 续读 Prefill | 64K–256K 稳态 Decode | 32K 首轮冷启动 | 64K–256K 四轮耗时 | 256K 三针召回 / `ramP` | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v0.20.poly2 极速档（`P=1024, MTP-3, auto`）** | **950.8 tok/s**（`2.54×`） | **49.53 tok/s**（`+21.6%`） | 42.36 tok/s（`+63.4%`） | **4 分 13.4 秒**（`-59.2%`） | **3/3（`2.71 s`）/ 0 次** | **7.13 GiB** |
| **v0.20.poly2 同参数（`P=512, MTP-2, 128 MiB`）** | **772.7 tok/s**（`2.06×`） | **48.69 tok/s**（`+19.5%`） | **45.37 tok/s**（`+75.0%`） | **5 分 26.1 秒**（`-47.6%`） | **3/3（`2.82 s`）/ 0 次** | **7.11 GiB** |
| v0.20.poly1 正式包（`P=512, MTP-2, 128 MiB`） | 374.5 tok/s | 40.73 tok/s | 25.92 tok/s | 10 分 21.9 秒 | 3/3（`3.67 s`）/ 116 次 | 6.66 GiB |
| 原版 PolyStrata `--kv-resident 32K`（`v0.20.poly1` 对照） | 167.8 tok/s | 21.40 tok/s | — | 21 分 03 秒 | — | 仅 24 个 GPU 专家 |

#### RTX 3080 Ti Laptop 16 GB · `v0.20.poly2`（`UD-Q4_K_M`，`Q8_0` KV，`16K/2K`，`high` 思考，极速档常驻 `6,102` 专家；倍数均相对 `v0.20.poly1`）

| 模式 | 32K 首轮冷启动 | 64K / 128K / 192K / 256K Decode | 64K–256K 稳态 | 256K 读入 | 256K 三针召回 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v0.20.poly2 · 极速档（`P=1024, MTP-3, auto`）** | **43.05 tok/s**（`2.58×`） | `54.0 / 55.5 / 60.0 / 61.3` | **57.52 tok/s**（`3m 39.6s`） | **1,097.1 tok/s**（`1.64×`） | **3/3（`2.79 s`）/ `ramP 0`** | **15.26 GiB** |
| v0.20.poly2 · MTP-3（`P=512`，两轮合并） | 45.16 tok/s | `54.4 / 57.1 / 62.1 / 55.8` | 57.20 tok/s | 855.6 tok/s | **3/3（`2.69–2.82 s`）** | 15.16 GiB |
| v0.20.poly2 · MTP-2（`P=512`，两轮合并） | 36.04 tok/s | `54.3 / 59.0 / 58.0 / 58.9` | 57.50 tok/s | 857.4 tok/s | **3/3（`2.59–2.79 s`）** | 15.19 GiB |
| v0.20.poly2 · DMTP-7（`P=512`，Q8，少约 400 专家） | 43.77 tok/s | `51.4 / 51.0 / 55.6 / 53.2` | 52.74 tok/s | 803.4 tok/s | **3/3（`2.81–2.99 s`）** | 15.19 GiB |
| v0.20.poly1 · MTP-2（`P=512`，历史基线） | 16.68 tok/s | `49.6 / 56.2 / 52.5 / 60.9` | 54.49 tok/s | 670.2 tok/s | 3/3（`3.20 s`） | 14.70 GiB |

#### 历史 `v0.20.poly1` 基线：6 GB 模拟显存与单轮 256K 对照 BasinKV / 原版

| 档位 / 方案（`v0.20.poly1`） | 256K 读入 | 生成速度 | 耗时 / 召回 | 峰值显存 / 锁页内存 | 初始 GPU 专家 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **6 GB 模拟（极速档 `16K/2K`，`P=256`，MTP-2）** | `323.6 tok/s` | `33.5–37.9 tok/s` | **3/3 (100%)** · TTFT `5.28 s` | **5.13 GiB** / **0 MiB** | `763 / 10,496` |
| **6 GB 模拟（质量档 `32K/4K`，`P=256`，MTP-2）** | `319.9 tok/s` | `33.1–34.7 tok/s` | **3/3 (100%)** · TTFT `5.82 s` | **5.18 GiB** / **0 MiB** | `745 / 10,496` |
| **8 GB 单轮（`--no-draft`）· KVMem（`B=2K, R=1K`）** | **418.3 tok/s** | **21.75 tok/s**（`1.51×–2.89×`） | **10m 28s** | **0 MiB** 锁页 | **1,775 / 10,240** |
| 8 GB 单轮（`--no-draft`）· BasinKV（`sphere+INT4`） | `187.6 tok/s` | `14.38 tok/s` | `23m 00s` | `1,320 MiB` 锁页 | `1,073 / 10,240` |
| 8 GB 单轮（`--no-draft`）· 原版 `--kv-resident 2K` | `187.0 tok/s` | `8.27 tok/s` | `23m 05s` | `~2,720 MiB` 锁页 | `138 / 10,240` |
| 8 GB 单轮（`--no-draft`）· BasinKV（`quest+INT8`） | `185.1 tok/s` | `7.52 tok/s` | `23m 19s` | `2,600 MiB` 锁页 | `327 / 10,240` |

</details>

[v0.20.poly2 发布说明](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2) · [v0.20.poly1 Qwen4 256K 实测报告](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md) · [原始 JSON 数据](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.json)

### 16 GB 显存跑满 256K：Qwen3.8-27B 稠密模型（AMD Radiance & NVIDIA NInfer）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-qwen38-27b-256k-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-qwen38-27b-256k-zh-light.svg">
  <img alt="16 GB 显存跑满 256K：Qwen3.8-27B 稠密模型双平台实测（AMD RX 9070 XT Radiance 与 NVIDIA RTX 5060 Ti NInfer）" src="docs/assets/benchmarks/bench-qwen38-27b-256k-zh-light.svg" width="100%">
</picture>

<details>
<summary>展开四大后端完整配置表与原始报告链接（Radiance / NInfer / PolyStrata / llama.cpp）</summary>

| 后端 | 测试平台、模型与 KV 格式 | 256K Prefill / Decode | 峰值显存 | 详细报告 |
| --- | --- | ---: | ---: | --- |
| **Radiance** | RX 9070 XT 16 GB · Qwen3.8-27B `IQ3R-v4` + DFlash2-7（`FP8` KV · Task 2） | **764.9 / 103.9** tok/s（终轮 **109.2**） | **14.31 GiB** | [Task 2 日志](docs/radiance/evidence/windows-gfx1201-dflash7-task2-256k.json) · [性能对比](docs/radiance/PERFORMANCE-COMPARISON.md) |
| **NInfer** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ3_S` + DFlash2-5 `Q4_K_M`（`INT8` KV · Task 2）<br>RTX 5060 Ti 16 GB · Qwen3.8-27B `GSQ-RCO IQ3_S` + 自适应 MTP（`INT8` KV · 256K 对比） | — / **62.1** tok/s（终轮 **67.5–84.3**）<br>**568.8 / 52.2** tok/s（**3/3** 召回，召回 **78.6**） | **14.83 GiB**<br>**13.50 GiB** | [DFlash2 报告](docs/dflash2-kvmem-integration.md)<br>[256K A/B 报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) |
| **PolyStrata** | RTX 3080 Ti Laptop 16 GB · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-3（`Q8_0` KV · `v0.20.poly2` 极速档）<br>RTX 5050 Laptop 8 GB (35 W) · Qwen4-35B-A3B `UD-Q4_K_M` + MTP-3（`Q8_0` KV · `v0.20.poly2` 极速档）<br>RTX 5050 模拟 6 GB（`Prefill=256`）· Qwen4-35B-A3B `UD-Q4_K_M` + MTP-2（`Q8_0` KV · `v0.20.poly1`）<br>RTX 3080 Ti Laptop 16 GB · Inkling 2 Mini `IQ3_S`，无草稿（`FP8` KV · 256K 对比）<br>RX 7800M 12 GB · Inkling 2 Mini `IQ3_S`，无草稿（`Q8_0` KV） | **1,097.1 / 57.5** tok/s（**3/3** 召回）<br>**950.8 / 49.5** tok/s（**3/3** 召回）<br>**323.6 / 33.5** tok/s（**3/3** 召回）<br>**677.2 / 48.9** tok/s（**3/3** 召回）<br>**205.8 / 43.7** tok/s（**3/3** 召回） | **15.26 GiB**<br>**7.13 GiB**<br>**5.13 GiB**<br>**14.72 GiB**<br>< 12 GB | [v0.20.poly2 说明](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2)<br>[v0.20.poly2 说明](https://github.com/kvmem/kvmem/releases/tag/v0.20.poly2)<br>[Qwen4 256K 报告](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md)<br>[256K A/B 报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md)<br>[v0.19.poly2 说明](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **llama.cpp** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ4_XS` + MTP3（`Q5_0` KV · Task 2） | **253.4 / 33.3** tok/s（终轮 **38.2**） | **15.23 GiB** | [性能报告](docs/recommended-config-performance.md) |

</details>

*以上数值均保留各自报告中的硬件、量化精度、投机模式与测试负载条件。*

### 16 GB 显存跑 256K：不用 KVMem vs. 开启 KVMem（稠密 27B 与 MoE 26B）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-256k-ab-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-256k-ab-zh-light.svg">
  <img alt="16 GB 显存跑满 256K：关闭 vs 开启 KVMem（NInfer RTX 5060 Ti 与 PolyStrata RTX 3080 Ti）" src="docs/assets/benchmarks/bench-256k-ab-zh-light.svg" width="100%">
</picture>

<details>
<summary>展开 256K 原始对照表 · NInfer 5060 Ti（OOM / 无草稿 / MTP / DFlash2）与 PolyStrata Inkling 2 Mini 32K → 256K</summary>

#### RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S`（`NInfer v0.19.1`，`INT8` KV，`--ngram-draft-tokens 0`）

| 测试模式 | 峰值显存 | 32K–254K 均值生成 | 254K 终轮 Prefill / Decode | 相对无草稿提速 | 草稿接受率（T1–T5 / 召回） | 254K 召回表现 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **关闭 KVMem**（`--no-kvmem`） | `15.64 GiB`（OOM） | — | **启动即 OOM (`rc=1`)** | — | — | 无法启动 |
| **KVMem · 无草稿**（`--spec none`） | **`12.73 GiB`** | `28.7 tok/s` | `573.6` / `28.7 tok/s` | `1.00×` | — | TTFT `2.86 s` · `28.8 tok/s` · **3/3** |
| **KVMem · 自适应 MTP（★ 最快）** | **`13.50 GiB`** | **`49.4 tok/s`** | `568.8` / **`52.2 tok/s`** | **`1.82×`**（均值 `1.72×`） | **`52.5%`** / **`96.7%`** | TTFT `3.00 s` · **`78.6 tok/s`** · **3/3** |
| **KVMem · DFlash2-5（`Q3_K_M`）** | `14.40 GiB` | `43.1 tok/s` | `569.6` / `49.4 tok/s` | `1.72×`（均值 `1.50×`） | `29.7%` / `40.0%` | TTFT **`2.61 s`** · `51.2 tok/s` · **3/3** |

#### RTX 3080 Ti Laptop 16 GB · `Inkling 2 Mini IQ3_S`（`PolyStrata v0.19.poly2`，`FP8` KV，关闭草稿）

| 上下文阶段 | 关闭 KVMem（动态模式，`3,072 -> 2,737` 专家） | 开启 KVMem（`B=32K, R=4K`，`3,072/3,072` 专家） |
| --- | ---: | ---: |
| **32K** | 1133.5 / 48.27 tok/s (`100.0%`) | 949.7 / **49.50 tok/s** (`100.0%`) |
| **64K** | 840.7 / 39.97 tok/s (`100.0%`) | 706.2 / **46.27 tok/s** (`100.0%`) |
| **128K** | 399.0 / 26.20 tok/s (`97.6%`) | 698.5 / **43.34 tok/s** (`100.0%`) |
| **192K** | 310.3 / 21.62 tok/s (`97.4%`) | 699.8 / **44.89 tok/s** (`100.0%`) |
| **256K** | 249.4 / 18.16 tok/s (`95.0%`) | **677.2 / 48.94 tok/s** (`100.0%`, `14.72 GiB`) |
| **256K 召回** | 墙钟 `7.80 s` / 19.55 tok/s · `3/3` | 读入 **1.36 s** / **47.26** tok/s · **3/3 (100%)** |

</details>

[完整 256K 同卡 A/B 实测报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [原始 JSON 数据](docs/benchmarks/kvmem-on-vs-off-256k-20261204.json)

### 16 GB 显卡上的 `xhigh` 深度推理演示（鹈鹕骑行）

| `medium` | `xhigh` |
| :---: | :---: |
| ![medium 推理档位生成的鹈鹕骑行 HTML](docs/assets/pelican-reasoning/medium.gif) | ![xhigh 推理档位生成的鹈鹕骑行 HTML](docs/assets/pelican-reasoning/xhigh.gif) |

RTX 5060 Ti 16 GB · 27B IQ3 模型在有界 Gen Reserve 下的本地实测对比（[示例说明](docs/demos/pelican-reasoning.md)）。

---

<a id="apis"></a>

## OpenAI 兼容 API 与 Agent 接入

默认在 `http://127.0.0.1:18200/v1` 提供流式 `/v1/chat/completions` 与 `/v1/responses`（通过 `/v1/models` 查询模型 ID），直连 **OpenCode**、**Cline** 等工具；局域网访问可切换监听 `0.0.0.0` 并配置 API 密钥。详见 [运行指南](docs/multi-backend.md) 与 [后端差异](docs/multi-backend-differences.md)。

[Live Compact L1 内置插件](docs/live-compact-l1.md#中文)可缩短编程 Agent 的长工具日志，支持按需回查原文和实验性的 pytest 失败补回。默认关闭，启用后仍需独立验证代码回归。

---

<a id="source"></a>

## 从源码构建与 Docker

```sh
git clone --recurse-submodules https://github.com/kvmem/kvmem.git
cd kvmem
python scripts/prepare-backends.py
python scripts/prepare-backends.py --check
```

使用固定子模块与补丁清单（[backends/versions.json](backends/versions.json)，Source ZIP 不含子模块）。详见 [源码构建](docs/multi-backend-repository.md) · [ROCm 指南](docs/rocm.md) · [Docker 镜像](docs/docker-image.md)。

在 Linux 上单独编译 PolyStrata，参见 [CUDA 构建与接口验证](docs/linux-launcher.md#polystrata-cuda)。

---

<a id="documentation"></a>

## 文档索引

| 主题 | 文档入口 |
| --- | --- |
| 启动与控制台 | [Windows](docs/windows-one-click.md) · [Linux](docs/linux-launcher.md) · [控制台](docs/unified-console.md) |
| 后端与调优 | [运行指南](docs/multi-backend.md) · [后端差异](docs/multi-backend-differences.md) · [PolyStrata](docs/polystrata-integration.md) · [Qwen3.5 Dense](docs/qwen35-dense-family.md) · [Bonsai](docs/bonsai-integration.md) · [ROCm](docs/rocm.md) |
| 社区集成 | [Basalt / Basalt-Ada Ada 16 GB 移植](docs/basalt-kvmem-ada.md) |
| AMD Radiance | [接入指南](docs/radiance-integration.md) · [性能对比](docs/radiance/PERFORMANCE-COMPARISON.md) · [执行开销](docs/radiance-execution-overhead-20261107.md) |
| KV 内存架构 | [系统架构](docs/architecture.md) · [图召回](docs/graph-recall.md) · [RAM / SSD 分层](docs/active-kv-tiering.md) · [内存契约](docs/memory-backend-contract.md) |
| 构建与测试数据 | [开发流程](docs/multi-backend-repository.md) · [版本清单](backends/versions.json) · [Docker](docs/docker-image.md) · [Qwen4 256K](docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.md) · [256K 对比](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [验证记录](docs/multi-backend-validation.md) · [性能报告](docs/recommended-config-performance.md) · [测试数据](docs/benchmarks/) |

---

## 社区、隐私、致谢与论文引用

- **社区反馈：** **QQ 交流群 `1040777853`** · [GitHub Issues](https://github.com/kvmem/kvmem/issues)（请附版本、GPU、驱动、模型、启动参数与脱敏日志）。
- **检查更新与隐私**　手动或自动检查成功后，控制台在 UTC+8 当天不再自动检查。发往 `updates.kvmem.ai` 的请求仅含版本号、渠道、系统、检查模式、首次标记和活跃间隔 `active_gap_days`（`new` 或 `0`–`31`），**不含设备标识、硬件信息、日期、路径或对话内容**。边缘节点剥离 IP。控制台不会自动下载更新。可在界面关闭自动检查，或设置 `KVMEM_NO_UPDATE_CHECK=1` 或 `DO_NOT_TRACK=1`（[说明](scripts/windows/README.md#automatic-update-checks--自动检查更新) · [源码](scripts/launcher/update_check.py)）。
- **致谢与协议：** KVMem 自有代码与文档采用 [Apache License 2.0](LICENSE)。感谢 [PolyStrata](https://github.com/simplexai-labs/PolyStrata)、[llama.cpp](https://github.com/ggml-org/llama.cpp)、[Neroued/ninfer](https://github.com/Neroued/ninfer)、[ninfer-all](https://github.com/iamwavecut/ninfer-all)、Ryan-gsq、[kvmem-actkv](https://github.com/melis2023/kvmem-actkv) 及各位社区贡献者与测试者（含 melis、redsnow23 等）。各后端、cuBLAS 与模型权重分别遵循各自许可（[backends/versions.json](backends/versions.json)）。

<a id="paper"></a>

### 论文与引用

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
