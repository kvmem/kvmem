<div align="center">

[English](README.md) | **简体中文**

# KVMem

**在 8–16 GB 消费级显存上，虚拟化百万级长上下文与持续深度推理。**

[![Release](https://img.shields.io/github/v/release/kvmem/kvmem?label=Release&color=2563eb)](https://github.com/kvmem/kvmem/releases/latest)
[![License](https://img.shields.io/badge/License-Apache--2.0-16a34a)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2609.04852-b31b1b)](https://arxiv.org/abs/2609.04852)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-475569)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%7C%20AMD%20ROCm%2FHIP-0f766e)

[最新版本 (v0.19.poly2)](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) · [快速开始](#quick-start) · [后端与下载](#backends) · [实测性能](#performance) · [文档索引](#documentation) · [论文引用](#paper)

</div>

---

## 工作原理与核心能力

KVMem 将完整原生 KV 历史保留在系统内存（可选下沉至 SSD）中，把活跃 GPU 工作集严格控制在固定显存预算之内，并通过统一的本地 Web 控制台、聊天界面、实时监控和 OpenAI 兼容 API，串联 **PolyStrata、NInfer、Radiance、llama.cpp** 四大后端，同时覆盖 NVIDIA 与 AMD 显卡。

<div align="center">

![KVMem 架构图：有界显存工作集承载超长历史](docs/assets/kvmem-flow.svg)

</div>

- **有界显存，完整历史：** 结合系统 RAM 与可选 SSD 分层，只将当前请求召回的关联历史块调入固定 GPU 预算；自动遵守 Windows 显存可用额度，避免静默溢出到共享系统内存导致的掉速卡顿。
- **支持 `xhigh` 持续长推理：** KVMem 会在生成过程中持续循环回收空间——**Gen Reserve 是可复用的工作空间，而非累计输出上限**，在 8–16 GB 显存上稳定跑完长思考与完整回复。
- **统一控制台与实时监控：** Windows 预编译包自带运行环境，双击 `START-HERE-CN.bat` / `START-HERE-EN.bat` 即可启动；提供页内本地文件浏览、随模型模板动态读取的思考强度、实时显存/Prefill 进度与 ETA、缓存命中及投机接收率监控。
- **面向 Agent 的状态复用与标准 API：** 原生提供 `/v1/chat/completions` 与 `/v1/responses` 接口，支持多会话前缀复用与工具调用断点续接，可直接接入 OpenCode、Cline 等本地 Coding Agent。

---

## News · 最新发布

<!-- 维护约定：中英文 News 同步更新。发布日期使用北京时间，并链接到对应发布页。下载直链、包大小和校验值放在 Releases。 -->

- **2026-12-04 · PolyStrata · NVIDIA RTX 20 / 30 / 40 / 50、Tesla V100 与 AMD Radeon RX 7000 / 9000 · Windows**\
  PolyStrata Windows 独立预编译包首次同时覆盖 NVIDIA CUDA 与 AMD Radeon HIP 显卡（含 Strix Halo），在 Qwen3.6 MoE 基础上新增 **Inkling 2 Mini**（支持可选 dSpark Graph Replay 加速）与 **Gemma 4 26B-A4B**，并带来 `Q8_0` KV 缓存、Windows 显存预算保护、Prefill 实时进度与 ETA 监控及 NVIDIA / AMD 图文视觉输入。[v0.19.poly2 下载与说明](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2)
- **2026-11-14 · Radiance · AMD Radeon RX 9060 XT / 9070 / 9070 XT · Windows**\
  Radiance 预发布版为 16 GB 显卡提供 256K 上下文预设，支持 DFlash2、图文输入及 GPU 利用率、显存、温度与功耗监控（**RX 9060 XT** 选 `gfx1200`，**RX 9070 / 9070 XT** 选 `gfx1201`）。[v0.19.rad1 下载与说明](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1)
- **2026-10-31 · NInfer & PolyStrata · NVIDIA RTX 20 / 30 / 40 / 50、Tesla V100 · Windows**\
  双后端稳定版，NInfer 与 PolyStrata 共用控制台与聊天界面，新增显存预算自动测算，NInfer 支持 DFlash2 多卡按层拆分（V100 上的 PolyStrata 为实验支持）。[v0.19.1 下载与说明](https://github.com/kvmem/kvmem/releases/tag/v0.19.1)

[查看全部 Release](https://github.com/kvmem/kvmem/releases)

---

<a id="backends"></a>
<a id="downloads"></a>

## 后端矩阵与运行包下载

**[最新正式版 (v0.19.poly2)](https://github.com/kvmem/kvmem/releases/latest)** · **[全部发布（含预发布与历史版本）](https://github.com/kvmem/kvmem/releases)**

请根据你的显卡型号、操作系统和目标模型选择对应的后端与运行包：

| 后端 | 支持的模型（启用 KVMem） | 模型格式 | 支持显卡 | 预编译包 / 获取方式 |
| --- | --- | --- | --- | --- |
| **[PolyStrata](docs/polystrata-integration.md)** | **Inkling 2 Mini**、**Qwen3.6-35B-A3B**（Ornith 1.5、Tiel / Cyber-Tiel Coder 等 `qwen35moe`）、**Gemma 4 26B-A4B** | `.gguf`（视觉需配套 `mmproj`） | NVIDIA RTX 20 / 30 / 40 / 50、Tesla V100（CUDA）；AMD RX 7000 / 9000、Strix Halo（HIP/ROCm） | [v0.19.poly2](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2)（N 卡 & A 卡） · [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1)（N 卡） |
| **[NInfer](docs/multi-backend-differences.md)** | **Qwen3.5 Dense**（0.8B / 2B / 4B / 9B / 27B）、**Qwen3.6 / Qwen3.8 27B**、**Ternary Bonsai 2 27B** 等兼容微调 | `.ninfer` | NVIDIA RTX 20 / 30 / 40 / 50、TITAN RTX、Tesla V100（CUDA） | [v0.19.1](https://github.com/kvmem/kvmem/releases/tag/v0.19.1)（Windows） · [Docker](docs/docker-image.md)（Linux） |
| **[Radiance](docs/radiance-integration.md)** | **Qwen3.5 / Qwen3.8 Dense**（如 `IQ3R-S`、`MXFP4`） | `.rad` | AMD Radeon RX 9060 XT（`gfx1200`）、RX 9070 / 9070 XT / R9700（`gfx1201`） | [v0.19.rad1](https://github.com/kvmem/kvmem/releases/tag/v0.19.rad1)（Windows 预览版） · 源码（Linux） |
| **[llama.cpp](docs/multi-backend.md)** | **Qwen3.5 Dense**、**Qwen3.6 / Qwen3.8 27B**、**Ternary Bonsai 2 27B** 及其他兼容全注意力 GGUF 模型 | `.gguf` | NVIDIA RTX 20–50（CUDA）；AMD RX 6800–9070 XT（HIP/ROCm） | 源码编译 / 历史发布 |

> [!NOTE]
> **实卡验证与范围说明：** 架构支持不代表每个尺寸、量化和功能组合均已实卡验收；具体能跑的上下文和精度仍受实际显存与系统内存容量限制。下载前请在对应 Release 页面核对 SHA-256 校验值、驱动要求（如 RTX 50 `v0.19.poly2` 需 CUDA 13 兼容驱动 `>= 580`，V100 需 `sm_70` / CUDA 12 构建）及验证范围；**模型权重需自行下载**；标记为 **Pre-release** 的版本用于试用测试。
> 详见 [Qwen3.5 Dense 家族](docs/qwen35-dense-family.md)、[Bonsai 接入](docs/bonsai-integration.md)、[PolyStrata 接入](docs/polystrata-integration.md)、[Radiance 接入](docs/radiance-integration.md) 与 [ROCm 指南](docs/rocm.md)。

---

<a id="quick-start"></a>

## 快速开始

Windows 独立运行包已内置 Python 与运行时依赖，无需提前安装 Python、Node.js、CUDA Toolkit 或 ROCm SDK：

1. **解压到纯英文目录：** 在 [发布页](https://github.com/kvmem/kvmem/releases) 下载对应运行包并完整解压至较短的**全英文路径**（例如 `D:\KVMem`）。请确保运行包路径与模型文件路径中均不含中文字符。
2. **启动控制台：** 双击根目录 **`START-HERE-CN.bat`**（英文界面为 **`START-HERE-EN.bat`**），回车确认端口；在页面内选择本地模型文件、套用内置预设并勾选显卡（系统会自动从模型模板读取支持的思考强度档位）。
3. **启动与查看：** 点击 **检查配置 → 启动服务**。服务就绪后可直接点击顶部 **聊天** 开始对话、接入外部客户端，或在 **监控** 页面实时观察显存、Prefill 进度与 ETA、召回命中及投机加速数据。*(使用期间请保持黑色命令行启动窗口开启，关闭窗口会自动停止推理服务。)*

**PolyStrata / llama.cpp** 使用 `.gguf` 模型，**NInfer** 使用 `.ninfer`，**Radiance** 使用 `.rad`。详见 [Windows 一键启动](docs/windows-one-click.md)、[Linux 启动](docs/linux-launcher.md) 和 [控制台指南](docs/unified-console.md)。

---

<a id="performance"></a>
<a id="defaults"></a>

## 实测性能与效果演示

### 16 GB 显存跑 256K：不用 KVMem vs. 开启 KVMem（同卡、同模型实测）

在 16 GB 消费级显卡上跑满 **256K 长上下文**（单并发、贪婪解码、严格同卡同模型对照），KVMem 决定了“**直接 OOM 爆显存 / 速度雪崩**”与“**显存稳锁预算内、全程高效推理**”的区别：

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-256k-ab-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-256k-ab-zh-light.svg">
  <img alt="16 GB 显存跑满 256K：关闭 vs 开启 KVMem（NInfer RTX 5060 Ti 与 PolyStrata RTX 3080 Ti）" src="docs/assets/benchmarks/bench-256k-ab-zh-light.svg" width="100%">
</picture>

- **稠密 27B（`NInfer v0.19.1` · RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S`）：** 不用 KVMem 时加载完权重仅余 `3.86 GiB`，原生 256K 所需 `8.51–9.80 GiB` **启动即 OOM 无法运行**；开启 KVMem（`B=32K, R=4K`）后三组配置均稳锁 16 GB 内通过 **3/3 召回**。在同一 27B 基座下关闭 n-gram（`--ngram-draft-tokens 0`）对比纯神经网络投机解码，**自适应 MTP 以 254K `52.2 tok/s` 胜出**（五轮均值 `49.4`、召回 `78.6`、峰值显存 **`13.50 GiB`**、相对无草稿 `28.7 tok/s` 提速 **`1.82×`**），领先 `Q3_K_M` 版 **DFlash2-5**（`49.4 tok/s`、五轮均值 `43.1`、峰值显存 `14.40 GiB`）。
- **MoE 26.4B（`PolyStrata v0.19.poly2` · RTX 3080 Ti Laptop 16 GB · `Inkling 2 Mini IQ3_S`）：** 不用 KVMem 时到 128K 显存即吃紧并被迫驱逐专家（`3,072 -> 2,737`），256K 跌至 `18.16 tok/s`；开启 KVMem 后 **3,072/3,072 专家 100% 常驻显存**，256K 保持 **`48.94 tok/s`** 生成（**`2.70×` 提速**）与 **`677.2 tok/s`** 增量 Prefill（**`2.72×` 提速**）。
- **长程召回零失真：** 所有开启 KVMem 的 256K 实测在 32K、128K、256K 三段大海捞针提问中全部取得 **3/3 (100%)** 精准命中。

<details>
<summary>展开 256K 详细对照表：NInfer 5060 Ti（OOM / 无草稿 / MTP / DFlash2）与 PolyStrata 32K → 256K 逐段曲线</summary>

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

*完整启动命令、OOM 报错原文及逐轮原始记录：[256K 同卡 A/B 实测报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md)（[JSON 原始数据](docs/benchmarks/kvmem-on-vs-off-256k-20261204.json)）。*

### 四大后端 12–16 GB 显卡 256K 实测总览（开启 KVMem）

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks/bench-4backends-256k-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks/bench-4backends-256k-zh-light.svg">
  <img alt="四大原生后端 256K 长上下文实测总览（12-16 GB 消费级显卡）" src="docs/assets/benchmarks/bench-4backends-256k-zh-light.svg" width="100%">
</picture>

<details>
<summary>展开四大后端 256K 详细配置表与原始报告链接</summary>

| 后端 | 测试平台、模型与 KV 格式 | 256K Prefill / Decode | 峰值显存 | 详细报告 |
| --- | --- | ---: | ---: | --- |
| **Radiance** | RX 9070 XT 16 GB · Qwen3.8-27B `IQ3R-v4` + DFlash2-7（`FP8` KV · Task 2） | **764.9 / 103.9** tok/s（终轮 **109.2**） | **14.31 GiB** | [Task 2 日志](docs/radiance/evidence/windows-gfx1201-dflash7-task2-256k.json) · [性能对比](docs/radiance/PERFORMANCE-COMPARISON.md) |
| **NInfer** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ3_S` + DFlash2-5 `Q4_K_M`（`INT8` KV · Task 2）<br>RTX 5060 Ti 16 GB · Qwen3.8-27B `GSQ-RCO IQ3_S` + 自适应 MTP（`INT8` KV · 256K 对比） | — / **62.1** tok/s（终轮 **67.5–84.3**）<br>**568.8 / 52.2** tok/s（**3/3** 召回，召回 **78.6**） | **14.83 GiB**<br>**13.50 GiB** | [DFlash2 报告](docs/dflash2-kvmem-integration.md)<br>[256K A/B 报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) |
| **PolyStrata** | RTX 3080 Ti Laptop 16 GB · Inkling 2 Mini `IQ3_S`，无草稿（`FP8` KV · 256K 对比）<br>RX 7800M 12 GB · Inkling 2 Mini `IQ3_S`，无草稿（`Q8_0` KV） | **677.2 / 48.9** tok/s（**3/3** 召回）<br>**205.8 / 43.7** tok/s（**3/3** 召回） | **14.72 GiB**<br>< 12 GB | [256K A/B 报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md)<br>[v0.19.poly2 说明](https://github.com/kvmem/kvmem/releases/tag/v0.19.poly2) |
| **llama.cpp** | RTX 5060 Ti 16 GB · Qwen3.8-27B `IQ4_XS` + MTP3（`Q5_0` KV · Task 2） | **253.4 / 33.3** tok/s（终轮 **38.2**） | **15.23 GiB** | [性能报告](docs/recommended-config-performance.md) |

</details>

*以上每行均对应各自报告中的特定硬件、量化精度、投机模式与测试负载，不代表跨显卡或不同配置下的通用表现。*

### 16 GB 显卡上的 `xhigh` 深度推理演示（鹈鹕骑行）

**RTX 5060 Ti 16 GB · 27B IQ3 模型 · 本地实测。** 下图展示发布视频中在有界 Gen Reserve 下分别使用 `medium` 与 `xhigh` 思考强度生成的原始 HTML 动画对比：

| `medium` | `xhigh` |
| :---: | :---: |
| ![medium 推理档位生成的鹈鹕骑行 HTML](docs/assets/pelican-reasoning/medium.gif) | ![xhigh 推理档位生成的鹈鹕骑行 HTML](docs/assets/pelican-reasoning/xhigh.gif) |

实际生成仍受上下文上限、请求限制与模型停止条件约束。采样来源与条件见 [示例说明](docs/demos/pelican-reasoning.md)。

---

<a id="apis"></a>

## OpenAI 兼容 API 与 Agent 接入

KVMem 默认在 `http://127.0.0.1:18200/v1` 提供流式 `/v1/chat/completions` 与 `/v1/responses` 接口（模型 ID 可从 `/v1/models` 查询），可直接接入 **OpenCode**、**Cline** 等本地 Agent 工具；工具调用与多模态视觉支持随后端与模型而定。

如需局域网访问，可在控制台将监听地址设为 `0.0.0.0` 并配置 API 访问密钥。参数含义、默认值与兼容组合见 [运行指南](docs/multi-backend.md) 和 [后端差异](docs/multi-backend-differences.md)。

---

<a id="source"></a>

## 从源码构建与 Docker

```sh
git clone --recurse-submodules https://github.com/kvmem/kvmem.git
cd kvmem
python scripts/prepare-backends.py
python scripts/prepare-backends.py --check
```

引擎使用固定版本的子模块和有序集成补丁（[后端清单](backends/versions.json)），GitHub 自动打包的 Source ZIP 不包含子模块内容。构建流程详见 [源码准备与构建](docs/multi-backend-repository.md)；AMD 用户另见 [ROCm 指南](docs/rocm.md)；Linux 下也可使用 `scripts/docker/build.sh` 将 NInfer worker 打包为 [Docker 镜像](docs/docker-image.md)。

---

<a id="documentation"></a>

## 文档索引

| 主题 | 文档入口 |
| --- | --- |
| 启动与控制台 | [Windows 一键启动](docs/windows-one-click.md) · [Linux 启动](docs/linux-launcher.md) · [控制台指南](docs/unified-console.md) |
| 后端与参数 | [运行指南](docs/multi-backend.md) · [后端差异](docs/multi-backend-differences.md) · [PolyStrata 接入](docs/polystrata-integration.md) · [Qwen3.5 Dense 家族](docs/qwen35-dense-family.md) · [Bonsai 接入](docs/bonsai-integration.md) · [ROCm 指南](docs/rocm.md) |
| AMD Radiance | [Windows 与 Linux 接入指南](docs/radiance-integration.md) · [性能对比](docs/radiance/PERFORMANCE-COMPARISON.md) · [Radiance 1.17 执行开销测量](docs/radiance-execution-overhead-20261107.md) |
| KV 召回与内存设计 | [系统架构](docs/architecture.md) · [图召回](docs/graph-recall.md) · [RAM / SSD 分层](docs/active-kv-tiering.md) · [内存后端契约](docs/memory-backend-contract.md) |
| 构建与测试报告 | [开发工作流](docs/multi-backend-repository.md) · [后端版本与许可证](backends/versions.json) · [Docker 镜像](docs/docker-image.md) · [256K A/B 实测报告](docs/benchmarks/kvmem-on-vs-off-256k-20261204.md) · [验证记录](docs/multi-backend-validation.md) · [性能报告](docs/recommended-config-performance.md) · [测试数据](docs/benchmarks/) |

各报告保留其原始版本、硬件和参数条件；完整目录见 [docs/](docs/)。

---

## 社区、隐私声明、致谢与论文引用

### 交流与反馈

**QQ 交流群：1040777853** · [GitHub Issues](https://github.com/kvmem/kvmem/issues)

反馈问题时请附带 KVMem 版本、GPU 型号、驱动版本、模型名称、启动参数及错误日志，并先移除日志中的私有对话内容。

### 自动检查更新与隐私

本地控制台默认每 24 小时最多向 `updates.kvmem.ai` 检查一次新版本（仅发送当前版本号、安装包类型、操作系统、检查方式以及用于首次去重的布尔标记 `first_install` / `first_version`，**不含设备标识、硬件信息、模型路径或对话内容**；边缘节点会剥离 IP，服务端仅用于返回新版提示与聚合版本分布；不会自动下载或安装）。可在控制台界面关闭，或设置 `KVMEM_NO_UPDATE_CHECK=1` / `DO_NOT_TRACK=1`。详见 [自动检查更新说明](scripts/windows/README.md#automatic-update-checks--自动检查更新) 与源码 [update_check.py](scripts/launcher/update_check.py)。

### 致谢与许可证

KVMem 的自有源代码和文档采用 [Apache License 2.0](LICENSE) 授权。

感谢 [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata)、[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)、[Neroued/ninfer](https://github.com/Neroued/ninfer)、[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) 及社区贡献者，包括 Ryan-gsq 以及 3090/4090 适配、自适应 MTP、快速 prefill 和 n-gram 的贡献者；LRFU / GQA max 参考了 [melis2023/kvmem-actkv](https://github.com/melis2023/kvmem-actkv)；感谢 melis、redsnow23 等测试者。

各后端保留其上游许可证与第三方声明，详见 [后端清单](backends/versions.json) 与随包许可证。cuBLAS 遵循 NVIDIA CUDA EULA；模型另行分发并遵循各自授权条款。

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
