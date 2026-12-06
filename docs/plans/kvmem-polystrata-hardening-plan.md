# KVMem × PolyStrata 接入加固计划（KVMem 为主）

状态：计划（未实施）。日期 2026-12-06。基线：`backends/polystrata` = `df2c3ff3002c` + 5 层补丁（工作树）。
口径：**KVMem 为主**——上游能力与 KVMem 冲突时停用/忽略上游；不得因上游改动反向修改 KVMem 的语义、账本或既有能力。
参考实现：ninfer 接入（`backends/patches/ninfer-*.patch`）——只抄**机制**，不抄参数。

行号均指当前打补丁后的工作树。

---

## 1. 本轮核实结果（此前"未核实"项已全部落地）

| # | 待核实项 | 结论 | 证据 |
|---|---|---|---|
| V1 | Linux HIP 上 Inkling KVMem 是否有旁路入口 | **无旁路，能力被守卫挡死** | 所有 Engine 构造都走 `Engine::open()`（main.cpp:3400；tools: poly_elastic_test:174、poly_gemma_kvmem_test:77、poly_kvmem_mtp_test:140、poly_kvmem_snapshot_test:38）；`open()` 内部自己调 `load()`（engine.cpp:2941/2945/2969）；守卫在 `open()` 2792-2795，`#if !defined(_WIN32)` → Linux HIP 必抛错，2796 的 HIP 分支是死代码 |
| V2 | `poly_elastic_test` 在 KVMem+elastic 下的断言覆盖 | **约 20 条，KVMem-first 契约已成型** | 161-162 同开 `elastic_experts` + `memory.budget=512/reserve=128/host_mib=1024`；42-44 预算切换不得改变 KVMem 的 state/KV/statistics；47/51 预填与 KV 扩张必须归还借用的预算（`vram_free_mib()>=256`）；61-80 分配故障必须回收专家（`arena_.mapped<before`）、记一次 backoff、恢复保守预算、不得重长失败区；93-104 `trim_kv` 不得卸载已接受驻留行（`kv_rows_>=visible_tokens()`）、不得改 KV/统计/state、短会话必须回到初始 KV 范围（`kv_rows_==4096`） |
| V3 | KVMem 自用缓冲的规模 | **已量化，feedback 项是 O(C²/B)** | 见 §1.1 |
| V4 | `docs/BACKENDS.md` 与代码是否一致 | **一致，且明确把 KVMem+elastic 记为支持** | docs/BACKENDS.md:199「KVMem retained owners」、:255「Managed KVMem MTP … supports both elastic flags」、:262 `poly_kvmem_mtp_test MODEL.gguf --elastic-experts [--window 2..4] [--no-graphs] [--q8]`、:271「elastic mode trims unused KV on the first shorter request」 |
| V5 | A1/A2 的实际风险面 | **上限已由 KVMem 封住，剩"准入策略/池归属"仍在上游** | `cache_capacity()=budget+reserve`（engine.hpp:287）封住 KV 行数（1343/1960/2179/3896/4669/5091/9405）；`shrink_cache()`(2306) 只动专家 arena，不动 KV；`trim_kv()`(2255) 是上游的、但测试钉住 `kv_rows_>=visible_tokens()`；`kv_grow` 只影响映射粒度不影响上限；`vram_budget_config()`(1362) 只有 `reserve_mib_`/`asked_reserve_mib_`/`pool_on_`，**无 KVMem 项** |
| V6 | 辅助缓冲的序列倍数 | **按活动槽 `batch+1`，与 sessions 无关** | `seqs_.resize(opt_.batch+1)`(5126) → `sequences()=batch+1`；`memory_feedback_.resize(opt_.batch+1)`、`memory_stats_all_` 按 `(batch+1)` 定尺，索引用 `bound_`/`seq` ∈ [0,batch]，无越界 |

### 1.1 V3 量化（Qwen4-35B-A3B 实测维度）

GGUF 元数据：`block_count=41`、`head_count=16`、`head_count_kv=2`、`key_length=value_length=256`、`full_attention_interval=4`（→ `n_attn_≈10`）、indexer `head_count=4/key_length=128`。

- `memory_stats_stride_ = groups*n_attn*n_kv*head_dim + n_attn*n_head*head_dim`，`groups = C/B + 1`（C=`budget+reserve`，B=`block_tokens`）；
  设备 `= stride*(batch+1)*4`，**主机 staging 同量**。
  C=32K/B=64 → 10.7 MB/槽；C=256K → 84 MB/槽；C=1M → 336 MB/槽。
- feedback `mass/host = ((C/32)+8) * ceil(C/B) * 4`，**每槽设备+主机各一份，O(C²/B)**：
  C=32K/B=64 → 2.0 MiB；C=256K → 128 MiB；C=1M → 2.0 GiB（B=32 再翻倍）。
- MTP 窗口键 `n_attn*window*n_kv*head_dim*4` ≈ 82 KB，可忽略。
- 对照 KV 载荷（Qwen4 q8+QSA ≈ 13.4 KB/token）：**KVMem 自用缓冲在 256K ≈ 6%、1M ≈ 18% 的 KV 载荷（设备），另加等量 pinned 主机内存——且全部不在 `budget+reserve` 与 `HostMiB` 之内**（走 `dmalloc`/`hmalloc`）。

### 1.2 本机实测（2026-12-06，7900XT `card1` 20464 MiB，HIP gfx1100，59 GiB RAM）

环境：`build-poly10-hip-linux/strata-poly`（Release/HIP/`STRATA_KVMEM_SOURCE_DIR=/mnt/ai/llm/kvmem/kvmem`），
模型 `Qwen4-35B-A3B-UD-Q4_K_XL`（两分片 33.75 GiB，`block_count=41`，含 PLE 与内嵌 MTP blk.40；
`trunk40` 变体缺 `per_layer_token_embd.weight`，KVMem 不可用）。
公共参数：`--kv q8_0 --max-context 65536 --prompt-batch 512 --vram-reserve-mib 256 --kvmem-budget 36864
--kvmem-gen-reserve 4096 --kvmem-host-mib 12288 --kvmem-block-tokens 32 --kvmem-sink-tokens 12288
--kvmem-recent-tokens 1024 --lookup 0 --tokens 1,2,3 --max-new 8`。串行执行，RSS 硬护栏 50 GiB（未触发）。

| 组 | rc | peak VRAM | peak RSS | 关键日志 |
|---|---|---|---|---|
| A-base | 0 | 20228.6 MiB | 30.40 GiB | 7987/10240 专家在 VRAM(15.6 GiB)；`pressure guard: cuda_free=234 MiB -> arena=15872 MiB`；15.15 tok/s |
| B-vrampool | 0 | 20237.5 MiB | 31.08 GiB | `VRAM pool: 16346 MiB claimed（卡空闲 16602 MiB，池外留 256 MiB）`；运行中 `vpool 100→80, released=34/20 MiB`；51.07 tok/s |
| C-elastic（无 MTP） | 0 | 20222.6 MiB | 31.51 GiB | **`elastic experts inactive`（requires CUDA VMM, solo Qwen35 or managed Gemma4 MoE…）** |
| D-lazykv | 0 | 20224.1 MiB | 32.03 GiB | 与 base 同构；75.15 tok/s |
| E-elastic-mtp | 0 | 20236.2 MiB | 33.17 GiB | **elastic 仍 inactive（HIP 无 CUDA VMM）**；MTP 1/1 猜中；pressure guard 3 次，arena 16240→16208，`cuda_free 227→254` |
| inkling-neg（当前树） | 1 | — | — | **`KVMem Inkling 2 requires Windows CUDA or HIP`**（A5 动态确认） |
| inkling-pos（临时 1 行守卫修复） | 0 | 18943.6 MiB | 17.30 GiB | 18.5s 加载；2560/3072 专家在 VRAM(10.7 GiB)；KVMEM_SCORING/LIMITS/KEEP/QUERY 齐全；MTP 1/2 猜中；5.67 tok/s |

结论（写入 Phase 1/2 的依据）：

1. **上游把卡填到 `reserve_mib_`，KVMem 只剩 ~230 MiB 余量**：四组 peak VRAM 20222–20237 MiB，`cuda_free` 223–254 MiB。
   加载顺序是 `alloc()` → `init_memory()`（KVMem aux）→ `fill_expert_cache()`（arena 填满）→ `cover(cache_capacity())`（KV 映射，靠 `shrink_cache` 挤 arena）。
   即 **KVMem 的 KV/aux 不被预留，只能让专家 arena 当缓冲垫**；arena 被挤多少由上游决定。
   > **执行后修正（层 6）**：`kv_grow` 在 KVMem 下无条件关闭后，`kv_alloc()` 走 `dmalloc(all)` 分支（engine.cpp:1977），
   > **KV 全量 payload 在 `alloc()`（早于 `fill_expert_cache()`）就已分配**，上游 arena 因此天然看得到 KVMem 的 KV；
   > 只有 `STRATA_KVMEM_LAZY_KV=1` 仍保留上游的惰性映射，此时层 10 把 payload+aux 加进 `reserve_mib_`（实测 256→773 MiB，
   > peak VRAM 20230→19713 MiB）。故"账本前置"在默认路径上已由分配顺序保证，在 lazy 路径上由层 10 保证。
2. **`--vram-pool` 在 KVMem 不知情下吞吐 VRAM**：加载即认领 16346 MiB，运行中释放 34/20 MiB（A2 实测成立）。
3. **长上下文会顶破余量（按公式，未实测以避免撑爆）**：C=294912/B=32 时 KVMem aux = 555 MiB > 实测余量 ~230 MiB；
   C=1M 时 aux 2.4 GiB（B=64）/4.8 GiB（B=32），加上 KV 13.7 GiB 已超过 15.6 GiB 的 arena 总量。
4. **elastic×KVMem 在本机不可测——原因是编译期禁用，不是 VMM 缺失**：整块 elastic 启用逻辑被
   `#if !defined(__HIP_PLATFORM_AMD__)` 包住（engine.cpp:5070-5081），本机 HIP 构建的 DEFINES 含
   `-D__HIP_PLATFORM_AMD__=1`（build.ninja:183/196）→ `elastic_enabled_` 恒为 false；打印语句在 `#if` 之外，
   所以 HIP 仍打印 "requires CUDA VMM…"，**文案对 HIP 有误导**。VMM 本身在 HIP 上可用（B 组 `--vram-pool` 生效即证
   `vmm_==true`）。即使在 CUDA 上，arch 白名单只有 `qwen35moe` 或（KVMem budget 下的）`gemma4`，
   **qwen4exp 永远不启用 elastic**；`--elastic-experts-headroom` 自述为 Windows steady-decode 借用。
   `poly_elastic_test` 目标在本 HIP 构建里存在但断言 `elastic_extra_>0` 等 → 在 HIP 上必失败；CI 两个 polystrata job
   都不执行它（CUDA job 的 ctest 只跑 `poly_kvmem_(history|sessions)_test`）→ **KVMem+elastic 契约目前无 CI 覆盖**。
5. **A5 是 1 行修复且正路径可用**：把 `#if !defined(_WIN32)` 改为 `#if !defined(_WIN32) && !defined(STRATA_USE_HIP)` 后，
   Inkling 2 KVMem 在 Linux HIP 上加载+生成正常（rc=0）。测完已还原基线（`engine.cpp` md5 `f70ddc5d…`，
   `prepare-backends --check` rc=0）。
6. **分层加载当前未撑爆**：peak RSS 17.3–33.2 GiB / 59 GiB；但余量随 `--kvmem-host-mib` 与冷专家池增长，
   需在 Phase 1 加启动期硬校验（见 P1.5）。
7. `PageSoftmaxCuda` 工作区按 **`max_context`**（非 budget）定尺（kvmem.cpp:176 `pages(engine.max_context())`）：
   64K → 10.5 MiB，1M → ~101 MiB（`planned_sizes` + 256 对齐，page_softmax.cu:42-53）。

---

## 2. 可从 ninfer 抄的机制

| 机制 | ninfer 锚点 | 映射到 PolyStrata 的动作 |
|---|---|---|
| **预算可规划/可报价**：`Engine::plan_kvmem_budget()` → `KvmemBudgetPlan{budget, minimum_budget, maximum_budget, reserve, prefill, context, concurrency, kv_storage, available_bytes, runtime_bytes, safety_bytes, planning_us}`；`--plan-budget`「load once, quote maximum KVMem budget, then exit; no server」；能力位 `budget_planning_version: 1`；`safety_bytes = max(128 MiB, available/20)`；`maximum_budget = min(max, context-reserve)/64*64` | `ninfer-memory-planning.patch`、`ninfer-layerwise-auto-budget.patch`（`src/runtime/engine/budget_plan.cpp`、`memory_recovery.h`） | P1.1/P1.2：把 KVMem 预算变成"设备字节 − 上游 runtime 字节 − safety"的**前置规划**，并可报价 |
| **自用缓冲分类入账**：`KvmemMemorySummary` 明确有 `statistics_bytes`、`checkpoint_bytes`、`transfer_staging_bytes`、`host/disk/retained_payload_budget_bytes` | `ninfer-host-kv-capacity-warning.patch`（`include/ninfer/observability/resources.h`） | P1.3：把 stats/feedback/window/scoring 四类纳入账本并在 `/props` 报出 |
| **host 容量按公式算 + 启动告警**：`compute_kvmem_host_capacity(retained_budget, text_stride+backend_stride, capacity, page_size, mtp_extra)` → `{page_bytes, full_context_bytes, max_retained_tokens, covers_full_context}`，注释「Mirrors request_plan.cpp's … so startup warnings and /props match admission」 | 同上 + `src/models/qwen3_5/program/storage/kvmem_payload_budget.h` | P4.1：任何上游 RAM 准入都要扣 KVMem host/SSD；启动与 `/props` 给同源数字 |
| **请求边界按容量裁决 + 明确定义降级**：`prompt_end > capacity` → `ContextLengthExceeded`；`output_tokens = min(output_tokens, capacity - prompt_end)`；预留完整输出会导致末检查点无 selectable block 时改走 `rolling_active_window`（有界 resident-only pressure） | `ninfer-layerwise-output-budget.patch`（`native_layerwise_frontend.cpp`） | P2.3：PolyStrata 侧同样在请求边界裁决，不静默截断 |
| **显式 owner / 账本转移**：`enforce_memory_payload_budget(...)`、"Program-owned Waiting admission, transferred to the active owner only…"、"Only execution owners and in-flight readers can block Waiting" | `ninfer-history-ownership.patch`、`ninfer-chat-cache-owner.patch` | P3.1：KVMem 侧 owner 语义显式化（谁持有、谁让出） |
| **保留身份与复用分开**：`prompt_cache_key` 绑定 cache lineage，但「Every restore still validates the token/media prefix and native KV/state; a matching key alone does not make incompatible inputs reusable」 | `ninfer-chat-cache-owner.patch`（docs/serving.md） | 与现有 KVMem 渲染前缀身份一致，作为不可退让项写入 P5 |

---

## 3. 计划

结构：**新增补丁层（层 6+）**，不改层 1–5（`after_tree` 保持不变），回滚 = 去掉新层。
顺序：**先在 poly.10 上加固，再一次性 rebase 到 poly.11**（避免在 158 文件上游变动 + 3 处语义冲突里混加固改动，失败无法归因）。

### Phase 1 — 账本权威化（A1/A2/A3）

| 项 | 动作 | 落点 | 验收 |
|---|---|---|---|
| P1.1 | KVMem 预算前置：`budget+reserve` 按 plane 布局换算成字节，在 `alloc()`(4619) **之前**声明；上游 `reserve_mib_`(3176)、`vram_budget_config()`(1362)、`stage_bytes_`/`widen_stage`(3791)、elastic headroom 一律以 `VRAM − (KVMem budget+reserve) − KVMem aux − safety` 计算；`fill_expert_cache/trim_stage/ensure_stage`(4625-4633) 不得压缩 KVMem 已映射 KV | engine.cpp；kvmem.cpp | 账本对账：VRAM 峰值 = 上游 runtime + KVMem budget+reserve + KVMem aux + safety，误差 ≤ 记账粒度 |
| P1.2 | 预算可报价：`--kvmem-plan-budget`（或等价）输出 `KVMEM_BUDGET_PLAN{budget,minimum_budget,maximum_budget,reserve,prefill,context,concurrency,available_bytes,runtime_bytes,safety_bytes,planning_us}`；能力位 `budget_planning_version=1`；`safety = max(128 MiB, available/20)` | main.cpp；engine.cpp；kvmem.hpp | 与实际启动同参数下的峰值一致；`--kvmem-capabilities` 可见 |
| P1.3 | 自用缓冲入账：stats / feedback / window / scoring 四类纳入 KVMem 账本并在 `/props` 报出（对应 ninfer 的 `statistics_bytes`/`checkpoint_bytes`/`transfer_staging_bytes`）；feedback 的 O(C²/B) 项加启动告警，并评估改为按 page 采样上界 | kvmem.cpp/hpp；init_memory（qwen35.cpp:557-580、qwen4.cpp:883+、gemma4.cpp:484+、inkling2.cpp:2101+） | `/props` 四类字节数与实测一致；1M 档启动告警可触发 |
| P1.4 | KV 归属收口：KVMem 下 `kv_grow=false` 无条件（4377-4379）；`pool_on_`(4556) 在 KVMem 下不成立；`STRATA_KVMEM_LAZY_KV` 若保留则显式入账 | engine.cpp | 三种例外组合（`vram_pool` / `elastic_experts` / `LAZY_KV=1`）各跑一次，账本不超卖（**B/D 已实测：pool 认领 16346 MiB 并运行中释放**） |
| P1.5 | 分层加载硬护栏：启动期校验 `冷专家池 + KVMem host_mib + spill 工作集 ≤ 可用 RAM`，超限即报错或按 ninfer 方式给同源告警；KVMem aux（stats/feedback/PageSoftmax）在 `/props` 可见 | kvmem.cpp/hpp、engine.cpp | 20 GiB 卡 + 59 GiB RAM 下四组实测 RSS 17.3–33.2 GiB；护栏需在 host_mib 调大时拦住 |

Gate **G-ledger**：`poly_elastic_test`（全断言）、`poly_kvmem_mtp_test --elastic-experts`、四 arch 各一档 + 三种例外组合的 VRAM/RSS 账本对账。

### Phase 2 — 能力修复（A5/A4）

| 项 | 动作 | 落点 | 验收 |
|---|---|---|---|
| P2.1 | 修 Inkling 平台守卫：`#if !defined(_WIN32)` → `#if !defined(_WIN32) && !defined(STRATA_USE_HIP)`，使 2796 的 HIP 分支可达；同步 docs/multi-backend.md:202 与 versions.json 描述 | engine.cpp:2792-2795 | **已实测通过**：改后 Inkling 2 KVMem 在 Linux HIP 加载+生成正常（rc=0，peak VRAM 18943.6 MiB / RSS 17.30 GiB，2560/3072 专家在 VRAM，MTP 1/2 猜中）；Windows CUDA 不回归 |
| P2.2 | q8 判定改为 plane 权威：`attn`/`attn_stream`/`attn_piece` 用 `B.k_codes != nullptr`（或显式传 `Kvq8`），不再依赖全局 `codes_read()`（qwen35.hpp:143、qwen4.hpp:198） | qwen35.cpp、qwen4.cpp | 四 arch q8 召回 + 校验和对照；q8/fp16 混合 plane 不误判 |
| P2.3 | 请求边界裁决：`prompt+max_new` 超 `capacity` 时按 ninfer 方式显式报错或走有界 resident-only pressure，不静默截断 | main.cpp / engine.cpp | 超限请求行为确定且有日志 |

Gate **G-cap**：四 arch 加载 + 召回（qwen4exp 64K/256K 3/3、qwen35moe 64K、gemma4、inkling2），MTP on/off；Inkling Linux HIP 新增项。

### Phase 3 — 结构性隔离与 ABI 权威（A6/A7/A8/A10）

| 项 | 动作 | 落点 | 验收 |
|---|---|---|---|
| P3.1 | 同类方案**构建级**隔离：BasinKV / loop / elastic 在 KVMem 构建里用编译期或断言级隔离（不只靠 `open()` 选项校验），避免守卫被绕过后静默错 | engine.cpp、inkling2.cu、qwen4.cpp | 负测试：绕过选项校验的组合仍被断言拦住 |
| P3.2 | ABI 权威化：补丁内 `kPolyEngineAbiRev` +1，使未打补丁/未带宏对象必然失配 | engine.hpp | 用未打补丁对象链接时必然报错 |
| P3.3 | 基类默认实现与文案更新到 4 arch（engine.hpp:560 现仍写 "KVMem currently requires qwen35moe"） | engine.hpp | 文案与 arch 门（2784）一致 |
| P3.4 | **保留 KVMem+elastic**（docs/BACKENDS.md:255/262/271 已文档化、`poly_elastic_test` 已钉契约）；若上游 staging 与 KVMem 冲突，钳制 staging 而不是关 elastic。**范围限定**：elastic 在 HIP 上被编译期禁用、arch 白名单仅 `qwen35moe`/KVMem `gemma4`，故本项只对 CUDA 宿主有效 | engine.cpp | CUDA 宿主上 `poly_elastic_test` 全绿、`--elastic-experts` 组合不回归；HIP 上不作为门（弹性恒不启用） |

Gate **G-iso**：负测试 + `poly_elastic_test` + ABI 失配检测 + 四 arch 加载无 ABI 报错。

### Phase 4 — host/SSD 账本（A9）

| 项 | 动作 | 落点 | 验收 |
|---|---|---|---|
| P4.1 | 任何上游 RAM 准入（poly.11 的 `host_ram_available()`/`pending_cold_expert_ram_bytes()`/`should_warm_ple_table()`，poly.10 尚无）必须扣 KVMem `host_mib` + spill 工作集；按 ninfer `compute_kvmem_host_capacity()` 的做法给出同源数字并在启动与 `/props` 报出（`payload_page_bytes`/`full_context_payload_bytes`/`max_retained_tokens`/`covers_full_context`） | engine.cpp、kvmem.cpp、qwen4.cpp | RAM 紧张档位下 warmer/冷专家与 KVMem host tier 不互相挤占；RSS/swap 记录 |

Gate **G-host**：8 GB（book）与 24 GB（本机）各一档，记录 RSS/swap 与首 token。

### Phase 5 — 冻结为 poly.11 升级的验收契约

把 P1–P4 的不变量写成可执行门（每条一个测试或日志断言），与现有 C1–C12 对齐；poly.11 升级时逐条跑，任一退化即阻断。

---

## 4. 门与顺序

1. **G-ledger**（Phase 1）→ 2. **G-cap**（Phase 2）→ 3. **G-iso**（Phase 3）→ 4. **G-host**（Phase 4）→ 5. 冻结契约（Phase 5）→ 6. 才启动 poly.11 rebase。
- 同一端口不并发跑；每阶段独立提交、独立回滚（新补丁层可整体丢弃）。
- 现有 5 层 `after_tree` 在加固期间保持不变（`prepare-backends --check` 持续 rc=0）。

### 4.1 可验证性分级与"未验证"声明规则

本机（HIP gfx1100）能编译并执行的范围有限，先分级再决定能不能"先写后声明"。

| 类 | 定义 | 规则 |
|---|---|---|
| **A** | 本机编译 **且** 可执行 | **必须本机实测通过**，否则不得进入结论 |
| **B** | 本机编译，但行为恒定（如 HIP 上 `elastic_enabled_` 恒 false） | 必须实测"行为未变"：分支未被进入、输出逐位相同（核 mtime/运行值/读取点，不能只看"没报错"） |
| **C** | 本机**不编译**（CUDA/Windows 专属块） | 允许先写后声明，但必须满足下面 4 条 |

本机不编译的区域（engine.cpp 实测）：`472-490` pinned host mirror、`503-513` `free_pieces`、`5070-5081` **elastic 启用块（其中 5073 是唯一与 KVMem 相关的行）**、
`8716-8788` `lock_loop()`、`3121` 起 Windows DXGI/WDDM 预算。

**C 类四条硬规则**
1. **单独成层 / 单独 commit**，可整体丢弃；不得与 A/B 类改动混在同一提交。
2. **不得进入权威结论**：不能因为改了 C 类就宣称对应契约仍成立。
3. **不得触及 A/B 类会编译到的公共路径**（如 `mind_card_vram`/`shrink_cache`/`fill_expert_cache`/`vram_budget_config` 里 `#if` 之外的语句）。
4. **能不改就不改**：优先保持现状，把缺口写成"未验证 + 关闭条件"。

**报告固定格式（禁止合并成一句"应该没问题"）**
```
已做（本机实测）：…
已做（仅编译 / 未执行）：…
未验证（本机不编译）：…  关闭条件：<宿主 + arch + 命令>
未做：…
```

**本轮适用**：P3.4（保留 KVMem+elastic）**不需要写代码**——保持现状即满足 KVMem-first，
因此本轮没有 C 类改动；只有当上游（poly.11）改到 elastic 内部时才按上面 4 条处理。
P1.1/P1.3/P1.4/P1.5/P2.1/P2.2/P2.3/P3.2/P3.3/P4.1 全部落在 A 类（本机可编译可执行），必须实测。

## 5. 代价与风险

| 阶段 | 估算 | 主要风险 |
|---|---|---|
| Phase 1 账本 | 3–5 人日 | 改准入顺序触及上游专家缓存/staging/elastic 路径，回归面大；需四 arch × 三种例外组合实测 |
| Phase 2 能力 | 1–2 人日 | Inkling Linux HIP 首次实测可能暴露新问题（该路径从未跑过） |
| Phase 3 隔离/ABI | 1–2 人日 | 断言位置需覆盖运行期重入（`take_bound`/`move_memory_seq` 2067/2159 会再调 `init_memory()`） |
| Phase 4 host | 1–2 人日 | poly.10 无上游 RAM 准入，需随 poly.11 落地；本阶段先落 KVMem 侧扣减与 `/props` |
| Phase 5 冻结 | 0.5–1 人日 | — |
| 合计 | **约 7–12 人日** | 与 poly.11 升级（9–15 人日）串行；先加固可避免在升级中二次返工 |

## 6. 仍需实测 / 未决（实测后更新）

- ~~Inkling Linux HIP 是否跑通~~ → **已实测**：负测 rc=1（`KVMem Inkling 2 requires Windows CUDA or HIP`）；1 行守卫修复后正测 rc=0（peak VRAM 18943.6 MiB / RSS 17.30 GiB，2560/3072 专家在 VRAM，MTP 1/2 猜中）。测完已还原基线并 `prepare-backends --check` rc=0。
- ~~三种 `kv_grow` 例外组合的 VRAM 峰值~~ → **已实测**（A/B/D + E）：peak VRAM 20222–20237 MiB，`cuda_free` 223–254 MiB；`--vram-pool` 加载认领 16346 MiB、运行中释放 34/20 MiB；`STRATA_KVMEM_LAZY_KV=1` 与 base 同构。
- **elastic×KVMem 账本：本机不可测**——整块被 `#if !defined(__HIP_PLATFORM_AMD__)` 编译掉（engine.cpp:5070-5081），
  `elastic_enabled_` 恒假；VMM 在 HIP 上可用（`--vram-pool` 实测生效），所以不是 VMM 问题。
  且 arch 白名单只含 `qwen35moe` / KVMem 下的 `gemma4`，qwen4exp 不启用。`poly_elastic_test` 目标存在但断言
  `elastic_extra_>0` → HIP 上必失败；CI 从不执行它。→ Phase 1/3 的 elastic 相关门标记为"CUDA 宿主 + qwen35moe/gemma4"。
- **长上下文（C≥294912）aux vs 余量的动态验证**：按公式 aux 555 MiB > 实测余量 ~230 MiB；为避免撑爆显存**未实测**，留作 Phase 1 验收项（在账本前置或 `--vram-reserve-mib` 调大后执行）。
- Inkling 2 KVMem 的长上下文召回（needle）尚未测；本次只验证加载 + 短生成 + KVMem 账本日志。
- book 宿主：按用户指示**不测**，全部在本机完成。
- poly.11 计划里仍待确认的三项（flint/lfm2moe 接管、发布版本号、验收宿主顺序）不受本计划影响，保持原状待定。

---

## 7. 执行结果（2026-12-06，本机 HIP gfx1100，串行）

新补丁层 6–14 已导出，`scripts/prepare-backends.py --backend polystrata --check` →
`polystrata: df2c3ff3002c + 14 patches ready`（rc=0）；层 1–5 的 `after_tree` 未变。

| 层 | 项 | 内容 | 本机证据 |
|---|---|---|---|
| 6 `kvmem-kv-ownership` | P1.4 | KVMem 下 `kv_grow` 无条件关（`STRATA_KVMEM_LAZY_KV=1` 显式保留并告警）；`pool_on_` 恒假 | B-vrampool 复测：无池认领，peak VRAM 20228.6；A-base 不变（7987 专家） |
| 7 `kvmem-host-guard` | P1.5 / P4.1(KVMem 侧) | `KVMEM_HOST host_mib/disk_mib/ram_available_mib` + 超限告警 | `host_mib=12288 disk_mib=0 ram_available_mib=49845` |
| 8 `kvmem-aux-ledger` | P1.3 | `init_memory()` 期间的 device/host 分配入账（`KVMEM_AUX`），超上游 reserve 时告警 | `device_mib=41 host_mib=31`（解析值 42.0/31.5） |
| 9 `kvmem-arch-guards` | P2.1 / P3.3 | Inkling 守卫改为 `#if !defined(_WIN32) && !defined(STRATA_USE_HIP)`；基类 `init_memory()` 文案改真条件 | inkling-pos rc=0（2560/3072 专家，MTP 2/3，peak VRAM 18943.6 / RSS 17.65） |
| 10 `kvmem-ledger` | P1.1 | `KVMEM_LEDGER payload/aux/arena_reserve`；batch outputs 入账；lazy 路径把 payload+aux 加进 `reserve_mib_` | eager：`payload_mib=475 mapped_before_arena=1 arena_reserve_mib=256`；lazy：`arena_reserve_mib=773`，peak VRAM 19713.3 |
| 11 `kvmem-budget-plan` | P1.2 | `--kvmem-plan-budget` → `KVMEM_BUDGET_PLAN{…}`（ninfer 字段 + `maximum_budget_arena_yields`/`payload_bytes_per_token`/`arena_bytes`）；`--kvmem-capabilities` 增 `budget_planning_version:1` | `budget=36864 minimum_budget=13312 maximum_budget=45888 …`；按 45888 实跑 rc=0（payload 579 MiB，7914 专家） |
| 12 `kvmem-plane-q8` | P2.2 | qwen35/qwen4 的 `attn/attn_stream/attn_piece` 改按 plane（`B.k_codes` / 传入的 `Kvq8`）判定 q8 | q8_0 与 fp16 各一档，生成 ids 与改前逐位相同（`348,10,4838,…,33898`） |
| 13 `kvmem-admit` | P2.3 | 请求边界输出 `KVMEM_ADMIT device=resident|pressure …`；host 超限异常带 token/字节数 | resident（24/40960）与 pressure（2008/1280）各一档 rc=0；host 超限 rc=1 且报 `needs 91077640 payload bytes, over the 8388608` |
| 14 `kvmem-isolation` | P3.1 | `KvmemMemory` 构造期断言 BasinKV / `--kv-resident` / Q4_0 / layer split；KVMem 下不再静默清掉 `kv_resident` | 临时移除 5 处选项守卫后：三者分别被断言拦下（rc=1）；还原后 `--check` rc=0、正常路径 ids 不变 |

本表按合并前逐层记录证据；poly.11 链上这四层已并为单层 `kvmem-ledger`（见 §8），`after_tree` 不变。

未做 / 未验证（见 §6 与本节）：`layer_split` 断言（本机单卡，未触发）、`--kvmem-plan-budget` 在未启用 KVMem 时的 rc=2 分支、
非 KVMem 构建的 `main.cpp`（仅 `-fsyntax-only` 通过）、P3.2 ABI rev（poly.10 无 `kPolyEngineAbiRev`，随 poly.11）、
P3.4 elastic（CUDA 宿主，HIP 编译期禁用）、长上下文 C≥294912 动态验证、Inkling 长上下文召回。

P5 冻结契约：`tools/polystrata/kvmem_invariants.py`（串行、日志断言、不比对模型输出），12 条不变量各自标注所属契约
（C1/C2/C5/C11/C12），每条对应上面某一层的可观测证据；poly.11 rebase 后整门跑一次，任一 FAIL 即阻断。

---

## 8. poly.11 rebase（2026-12-06，已实施）

基线从 `df2c3ff3002c`（v0.2.20-poly.10）换到 `7cef9524a6e9`（v0.2.20-poly.11 = origin/main）。
补丁链在 `tmp/poly11-rebase` 重放，层 1–5 的冲突逐块裁决、层 6–14 原样重放，另加层 15：

| 层 | poly.11 上的冲突 | 裁决 |
|---|---|---|
| 1 `kvmem` | engine.cpp 7 块 / engine.hpp 1 / inkling2.cu 3 / main.cpp 2（与审核计数一致） | `sync_st()` 采纳上游并保留我方 `elastic_extra_` 记账；冷池与 `was_all` 告警两段并存；`widen_stage(bool two_layers)` 取上游签名 + 我方 `max_miss` 定尺 + `available_vram_bytes()`；engine.hpp 上游 ABI 块与我方 KVMem 块双保留；inkling2.cu 保留上游空指针守卫 + 我方 KVMem 行号映射，BasinKV/KVMem 距离两分支并存并加 `assert(!(a.hot_slot_blk && a.page_starts))` |
| 2 `kvmem-frontend` | 0 | 直接应用 |
| 3 `polystrata-qwen4-kvmem` | qwen4.cpp 9 块 | poly.11 把 KV 搬到 `CacheSlot`：写/读/QSA/page-mass 一律改用槽（`S.`/`CS.`），行号仍用 KVMem 的 `compact`；`head_key` 先走 KVMem 键再走上游 loop 键；`init_memory()` 改从 `slots_[il]` 取 plane 并在 loop 开启时直接抛错 |
| 4 / 5 | 0（层 4 依赖层 1–3 的文件，层 5 的 server.py 冲突被层 4 先行解决） | 直接应用 |
| 6–14 | 0 | 原样重放 |
| 12 `kvmem-plane-q8` | qwen35.cpp / qwen4.cpp 各 1 块 | 上游 `attn_piece` 已是 `(kq8.codes && vq8.codes)`，采纳上游更严的判定；槽化路径的 `q8` 判定指向槽 |
| 15 `kvmem-inkling-hip-capability` | 新增 | `--kvmem-capabilities` 在 HIP 上报 `inkling2_loop`（f16/q8_0）与 `inkling2_dspark`；未在 HIP 上验证的 multi-session / dspark-batch / vision / fp8 仍为 false |
| 16 `kvmem-loop-refusal` | 新增 | 开启 KVMem 即拒绝 looped Qwen4：`--loop-adapter` / `--loop-passes` / `--loopcd-ref`（任意 arch）与 `--loopcd-hidden`（仅 qwen4exp）；`--loopcd-hidden` 仍是 Inkling 2 自己的功能 |
| 17 `kvmem-regression-target` | 新增（P1-4） | `poly_regression_test` 改为"有 GPU 后端即构建"，不再受 `STRATA_BUILD_TESTS` 限制；两个 polystrata CI job 的 target 列表已加入它 |

两处裁决后修正并入所属层：engine.hpp 残留冲突标记（层 1）、Qwen4 plane/page-mass 绑槽 + loop 拒绝（层 3）。

合并（同一文件同一位置）：层 7–10（`kvmem-host-guard` / `kvmem-aux-ledger` / `kvmem-arch-guards` /
`kvmem-ledger`）改的是同一批行——`aux-ledger` 加的 `kvmem_aux_accounting_ = false; memory_ready_ = true;`
被 `ledger` 挪到 batch outputs 之后，`KVMEM_AUX` 与 `KVMEM_LEDGER` 两段打印相邻，engine.hpp 上三者落在同一个
`#ifdef STRATA_KVMEM` 成员块里——合并为单层 `kvmem-ledger`，链由 17 层变 14 层。合并后的 patch 由
`git diff <层6 after_tree> <层10 after_tree>` 生成并回环校验，`patched_tree` 仍是 `a27c167dd6a1`：
提交 `c4fb50a8`（17 层）与合并后（14 层）各自从 base 重放，`diff -r` 逐字节相同。
未合并的两组同位置补丁（层 6 `kv-ownership` 与 `kvmem-isolation` 的 engine.cpp 相距 5 行；
`kvmem-budget-plan` 与 `kvmem-inkling-hip-capability` 的 main.cpp capabilities 块）在链上不相邻，
合并需重排后续各层，未做。逐层丢弃试验：17 层中任去一层，要么后续补丁打不上，要么 `patched_tree` 改变，
故没有可放弃的层。

验收（本机 HIP gfx1100，串行）：

- `scripts/prepare-backends.py --backend polystrata --check` → `polystrata: 7cef9524a6e9 + 14 patches ready`，rc=0；
  每层 patch 均做 read-tree + apply + write-tree 回环校验，工作树 == `patched_tree` `a27c167dd6a1`。
- `build-poly11-hip-linux/strata-poly`（22:38 构建，含层 16）链接通过；`tools/polystrata/kvmem_invariants.py`
  13/13（rc=0，`gate-poly11-16.log`，22:39，跑的就是这份构建）。
- P1-4：`poly_regression_test` 在 **tests=OFF**（CI 的配置）下也能构建并链接；本机执行 22 项中 20 项通过，
  失败的 2 项是上游 poly.11 自身在 HIP 上丢弃 `--batch`（`inkling2.cpp:139`
  `#if defined(STRATA_USE_HIP) one_sequence(false, "on AMD")`），与本链无关。CI 两个 runner 无 GPU，
  故 CI 只得构建/链接覆盖，执行覆盖留在本机。
- loop 拒绝实测：qwen4exp + KVMem 下 `--loop-passes 2` / `--loop-adapter <path>` / `--loopcd-ref prev` /
  `--loopcd-hidden 0.5` 四种各 rc=1，报 `KVMem does not support the looped Qwen4 model: …`；
  Inkling 2 + KVMem + `--loopcd-hidden 0.5` + dSpark MTP 仍 rc=0（峰值 VRAM 18951.8 MiB，1/3 猜中）。
- 长上下文（Qwen4，budget 65536+8192，context 262144）：236,125 token 提示、中段 needle **命中**，
  168.4 s，**peak VRAM 20233.8 MiB**（与短请求同量级——长历史在 Host tier，不占显存），worker RSS 39.82 GiB。
  **这份证据跑在 poly.10 二进制上**（`build-poly10-hip-linux`，22:15；poly.11 构建目录 22:19 才创建），
  poly.11 上尚未重跑。
- Inkling 2 长上下文（budget 32768+4096，context 131072，dSpark MTP）：117,840 token 提示、中段 needle **命中**，
  265.7 s，peak VRAM 19404.4 MiB / RSS 24.14 GiB。跑在**较早的 poly.11 构建**上（22:32，早于层 16；
  `--kvmem-capabilities` 报 `inkling2_loop` / `inkling2_dspark` 证明不是 poly.10），当前 22:38 构建未重跑。
- poly.10 链完整保留：`tmp/poly10-chain-backup/versions-polystrata.json` + `backends/patches/polystrata-*.patch`
  （不含 `poly11-` 前缀），回滚 = `git -C backends/polystrata checkout -f df2c3ff3` 后按该文件重放。



