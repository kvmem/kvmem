# Muse Glimmer 1.5 30B 与 NInfer KVMem

使用仓库锁定的 NInfer 源码及三层补丁（`ninfer-kvmem-2026-12-19.patch`、`ninfer-glimmer-kvmem.patch` 和 `ninfer-glimmer-dflash2-kvmem.patch`）。先运行 `python3 scripts/prepare-backends.py --backend ninfer`，再按仓库 CUDA 构建流程重编译服务。

## 控制台与启动脚本

- **NInfer** 根据模型目录中的 `MuseGlimmerForCausalLM` 识别架构。启用 KVMem 时选择单卡、`bf16` KV，关闭快速预填充。图像输入需要模型自带视觉组件，选择 GPU 常驻或 overlay。
- **NInfer 推测解码** 可关闭，也可在模型内置 `dflash2` 组件时将下方示例中的 `--spec none` 换为 `--spec dflash2 --draft-tokens 5`。不要额外指定 GGUF 草稿。
- **llama.cpp** 使用配套的主模型和草稿 GGUF 时，在控制台选择 DFlash2 并填写草稿路径。要将草稿模型的 GPU 层数设为零，在原生选项中填入 `["--spec-draft-ngl","0"]`。主模型的 GPU 层数保持不变，能否装入显存仍取决于模型和缓存配置。

## 运行示例（推荐 32k/4k 与低资源 16k/2k）

```sh
unset KVMEM_GLIMMER_QSA_DIR
ninfer-kvmem-server "$GLIMMER_NATIVE" --host 127.0.0.1 --port 18602 \
  --kvmem --kvmem-recall-strategy legacy --kvmem-budget 32768 \
  --kvmem-gen-reserve 4096 --kvmem-host-mib 8192 --kvmem-sessions 1 \
  --max-context 131072 --max-concurrency 1 --prefill-chunk 512 \
  --kv-dtype bf16 --spec none --no-thinking
```

- 切换逐层动态检索：将 `--kvmem-recall-strategy legacy` 改为 `--kvmem-recall-strategy layerwise`。
- 启用 SSD 实时分页落盘：压低 `--kvmem-host-mib` 并追加 `--kvmem-disk-path /path/to/swap --kvmem-disk-mib 2048`。
- 开启审计日志：设置 `GLIMMER_AUDIT_PAGES=1` 可输出选页、图传播、压力重选、回放与实时磁盘峰值。

## 与原生 KVMem 共享的架构设计

Muse Glimmer 1.5 30B（39 层 SWA + 13 层全局 NoPE）通过共享头文件 `src/models/legacy_query_span.h` 和 `src/models/legacy_recall.h` 与 Qwen 系列共用原生 KVMem 检索算法：

- **检索评分与图传播**：复用 `kvmem::RawKvStore`（64-token Mean-K）、`kvmem::PageSoftmaxCuda` / `kvmem::mean_key_retrieval_scores`、`kvmem::KvMemStore`（必选页 + 预算 + LRFU）、预填充与解码期注意力反馈（`AttentionPageMassAccumulator` + `kvmem::AttentionFeedback`）以及图传播（`kvmem::propagate_query_scores`）。
- **逐层检索与压力重选**：支持 `Legacy` 与 `Layerwise`（13 层独立选页）；长输出跨过生成预留窗口时触发 `kvmem::pressure_selection` 压力重选。
- **GPU 常驻工作集 + Host/SSD 分层**：13 个全注意力层在 GPU 侧常驻 `B + R` 槽位（仅在预填充结束、Query 回放结束或压力重选时换入/写回，解码步零 PCIe/SSD 拷贝且全程走 CUDA Graph）；全量历史 KV 由 `kvmem::HostKvStorage` + 可选 `kvmem::SpillFile` 管理。
- **前缀复用、Query 回放与多并发**：支持内存/磁盘前缀快照复用与 Query 回放（`GLIMMER_REPLAY`），支持多并发独立会话槽位隔离。

## A100 80GB 实测结果（NVFP4，8 条随机访问码）

| 上下文 | 输入 token | 策略 | 预算 / 预留 | 正确数 | TTFT | 生成速度 | GPU KV / Host KV / 磁盘峰值 |
|---|---:|---|---|---:|---:|---:|---|
| 32k（实时 SSD 落盘） | 31,692 | Legacy + SSD | 16k / 2k | **8/8** | 25.8 s | **48.8 tok/s** | 317 MiB / 215.5 MiB / **187.5 MiB** |
| 64k | 64,491 | Legacy | 16k / 2k | **8/8** | 58.1 s | **51.5 tok/s** | 317 MiB / 939 MiB / 0 |
| 64k | 64,491 | Legacy | 32k / 4k | **8/8** | 58.2 s | **49.7 tok/s** | 551 MiB / 939 MiB / 0 |
| 64k | 64,491 | Layerwise | 32k / 4k | **8/8** | 64.3 s | **49.7 tok/s** | 551 MiB / 939 MiB / 0 |
| 128k | 130,491 | Legacy | 16k / 2k | **8/8** | 171.2 s | **51.2 tok/s** | 317 MiB / 1,771 MiB / 0 |
| 128k | 130,491 | Legacy | 32k / 4k | **8/8** | 171.4 s | **49.5 tok/s** | 551 MiB / 1,771 MiB / 0 |
| 128k | 130,491 | Layerwise | 32k / 4k | **8/8** | 183.9 s | **49.5 tok/s** | 551 MiB / 1,771 MiB / 0 |
| 256k | 263,293 | Legacy | 32k / 4k | **8/8** | 561.1 s | **49.5 tok/s** | 551 MiB / 3,435 MiB / 0 |

- **长输出压力重选**：32k 输入 + 2,220 生成 token（16k/2k 预算）跨过 2k 预留边界触发 `GLIMMER_PRESSURE`，解码速度 **51.2 tok/s**。
- **双并发与快照/回放**：双并发 6/6 正确；内存与磁盘快照命中均复用 4,800 token，换前缀正确失效。

## 限制与后续

NInfer 启用 KVMem 时需要单卡、`--kv-dtype bf16`，并关闭快速预填充。模型带内置草稿时可按上方示例启用 DFlash2。SSD 实时落盘模式与多模态输入会禁用前缀快照复用。可选的 KVQSA 路由器将作为独立的增量补丁在后续 PR 中重挂。
