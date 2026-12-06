# PolyStrata 上游升级计划：v0.2.20-poly.10 → v0.2.20-poly.11

状态：**已实施（2026-12-06）**。基线日期 2026-12-06。
实施结果见 `docs/plans/kvmem-polystrata-hardening-plan.md` §8：补丁链 14 层（合并前 17 层）、
`prepare-backends --check` → `7cef9524a6e9 + 14 patches ready`（rc=0）、不变量门 13/13、
Qwen4 236K 与 Inkling 118K 长上下文 needle 均命中。审核报告
`docs/plans/polystrata-poly11-upgrade-audit.md` 的 P0-1/P0-2/P1-2/P1-3 已在裁决中落实
（层 1 非机械合并、inkling2.cu 语义合并 + 互斥断言、`widen_stage` 签名级合并、层 3/4 在本机可重放）；
P0-3（loop 守卫两点落点）由 `kvmem-loop-refusal` 落地，P1-4（`STRATA_BUILD_TESTS=OFF`）由
`kvmem-regression-target` 落地（构建/链接进两个 CI job，执行覆盖需 GPU runner）。

## 1. 目标

把 `backends/polystrata` 从 `v0.2.20-poly.10`（`df2c3ff30`）升级到上游最新 tag
`v0.2.20-poly.11`（`7cef9524a6e938cc12a62da17e0380333938b05d`，tag 名
`v0.2.20-poly.11`，即 origin/main），在保留全部 KVMem 能力的前提下：

- 继续支持 qwen35moe / qwen4exp / gemma4 / inkling2（FP16/Q8_0/FP8 KV）的
  KVMem 驻留/溢出/召回、MTP、视觉与 Linux 控制台；
- 吸收 poly.11 的上游修复与新能力（Qwen4 #444 多轮修复、ABI rev2、
  八查询头 QSA、`--stage-next`/`--pin-workers`、looped Qwen4 等）；
- 更新 `backends/versions.json` 的 base/patch/tree 记录与文档版本行。

已定行为裁决（详见 2.2）：KVMem 开启时 loop 不支持且参数无效；BasinKV 与 KVMem 互斥；
弹性预算在 KVMem 下不启用。任何上游改动不得削弱 2.1 的 KVMem 契约。

本次只做计划，代码改动待批准后执行。

## 2. 基线现状（已核实）

- 子模块 pin：`df2c3ff3002cd8af4c914c7fe4ee21379a5210d3`，工作树 dirty = 5 层补丁；
  `python3 scripts/prepare-backends.py --backend polystrata --check` → `df2c3ff3002c + 5 patches ready`，rc=0。
- 补丁链（串行，每层 `requires` 前一层）：
  1. `kvmem` → `polystrata-v0220-poly10-kvmem-engine.patch`（10,424 行；after_tree `7aeddf5d`）
  2. `kvmem-frontend`（after `84a8a852`）
  3. `polystrata-qwen4-kvmem` → `polystrata-qwen4-kvmem.patch`（819 行；after `f554d16c`）
  4. `polystrata-kvmem-thinking-pressure`（after `7fe37705`）
  5. `polystrata-vision-overlay` → patched_tree `bff28457`
- 分支：`poly10`（PR #413）与 `feat/linux-console-polystrata`（86c66934）都 pin `df2c3ff3`；
  后者相对 poly10 仅 8 个文件 +730 行（`scripts/console_hardware.py`、`scripts/launcher/{export,plan,polystrata}.py`、
  `scripts/local-console.py`、3 个测试文件）。
- PR #414（kvmem/kvmem，`feat/linux-console-polystrata`）：OPEN、MERGEABLE，全部 CI 绿
  （含 polystrata-cuda-build-linux、polystrata-hip-build-linux gfx1100/gfx1201、polystrata-python）。
- 版本引用点：`docs/multi-backend.md:202`、`docs/polystrata-integration.md:3,32`、
  `README.md:42`、`README.zh-CN.md:42`；poly.10 基准报告为历史记录，保留不改。
- `v0.2.20-poly.10-hotfix` == `df2c3ff3`（无新提交），升级目标唯一。
- poly.10→poly.11：158 文件，+28,611/−982；**无 gitlink/子模块变更**，
  vendored `third_party/strata-ggml` 0 文件变更（ggml 侧零风险）。
- 侦察 worktree：`tmp/poly11-probe`（detached at `7cef9524a`，干净），可直接复用作 rebase 场地或删除。

### 2.1 KVMem 接入契约（不可妥协项）

原则：上游升级只能“增加能力或保持”，不得使下列任一契约退化。与上游新功能冲突时，**停用/忽略上游能力**，
不得改写 KVMem 语义。每项在 G3/G5 有对应验收，失败即阻断升级。

| # | 契约 | 现有载体/锚点 | poly.11 必须保留 |
|---|---|---|---|
| C1 | 紧凑 KV + 启动即定额预算 | `KvmemOptions{budget,reserve,block_tokens 32/64,sink,recent(0=auto),sessions,cache_min_tokens,host_mib,disk_mib,disk_path,lrfu,history_reuse,mtp,scorer,query/replay...}`；`KvmemOptions::normalize()/validate()` | 预算/保留/块粒度/keep bands 语义不变；Qwen4 槽化后 `cache_capacity()`、`compact_position()`、stats stride/plane 仍按预算与物理层 |
| C2 | Host RAM + SSD 分层、进程共享 | `storage()` → `HostKvStorage(host_mib<<20)` + `SpillFile(disk_mib<<20)`；parked 历史仅 RAM | 三层（GPU/Host/SSD）账本不合并、不超卖；SSD 读路径保留 |
| C3 | 检查点/归档 | `KvmemCheckpoint`（KV snapshot + state + identity + LRFU/图/反馈）；tiered/RAM record；`KvmemParked` | 各类 state 尺寸与安全边界不变（如 Gemma 全窗 200/106.25/153.125 MiB + 11 KiB） |
| C4 | 历史/会话 | `sessions 1..16`、`history_reuse`、`cache_min_tokens`、活跃序列隔离 | Inkling 8 活跃/16 保留、Gemma 双活跃、Qwen4 `Concurrency>1` 上限不变 |
| C5 | 检索/评分/Query | PageSoftmax、graph alpha、LRFU、`query_max_tokens/replay_max_tokens`、`query_begin/end`、resident-only Pressure、thinking 采样 | 捕获/重放边界、工具续写 Pressure、无 Query 哨兵语义不变 |
| C6 | Qwen4 QSA + 递归状态 + MTP | `idx_pool` 作为 KVMem `RawKey` plane、`idx_raw_ring` 每检查点保存/恢复、`qwen4-gdn-ple-f32-v1`、内嵌 MTP `blk.40`、多会话 | 槽化后以（物理层, 槽）标识 plane，重复物理层各自独立；MTP head KV 每槽有效 |
| C7 | Gemma 4 | int8/int8k、5 全局 block 召回 + 25 局部 1024 ring、`twin_cover` WDDM、图片/assistant 边界检查点、`(0,0)` no-Query | 全部保留（本轮上游不改这些路径，合并也不得静默改变） |
| C8 | Inkling 2 | 48 槽/8 full-attn 槽各自 plane、重复物理层、40 滑窗 ring+conv 状态、FP16/Q8(HIP)/FP8(CUDA)、SSD full-attn 页、vision chunk、dSpark 每槽 | 槽-plane 对应关系不因上游 BasinKV/Inkling2 改动而错位 |
| C9 | Qwen35MoE | F16/Q8_0 KV、MTP、64K 召回 | 不变 |
| C10 | 预填/写回一致性 | Tier-2 `attend_batch()` logical `page_starts`（CUDA/HIP）、按容量而非逻辑长度取 seq buffer、in-place D2D compaction、chunked spill-only D2H | #444 流同步合并后仍“先同步后复用”；字节/校验和一致 |
| C11 | 启动互斥守卫 | `--basinkv`、`--kv-resident`、`--kv q4_0`、外部 `--draft-model`/`--dflash2`、prefill > draft ring、state > 配额 | 全部保留，并扩展到 Inkling2/BasinKV 与 loop/elastic（见 2.2） |
| C12 | 前端/控制台 | Terminal KVMem frontend（`/props` auto keep、monitor、live prefill、多模态 GeneratedHistory、binary token IPC、Windows CreatePipe）；Linux console（PR #414）；`--kvmem-capabilities` 握手；vision CPU/GPU overlay | 上游 frontend 仅 xhigh 变更；控制台行为与能力探测不得被引擎升级破坏 |

### 2.2 行为裁决（用户已定，2026-12-06）

1. **Looped Qwen4 在 KVMem 下不支持**：`memory.budget != 0` 时强制清空 `loop_adapter`、`loop_n_pass_=1`；
   用户即使传 `--loop-adapter/--loop-passes/--loopcd-*` 也**无效**（记一条 warn 日志，不报错）。本次不实现 per-pass 检查点。
2. **BasinKV 与 KVMem 互斥**：两者都是“稀疏/分层 KV 卸载 + 独立预算”的同类方案，不得叠加；同时设置时启动即报错
   （覆盖 qwen35moe/qwen4exp/inkling2）。
3. **弹性预算不启用**：KVMem 启动即按 `budget+reserve` 分配自己的显存账本，`elastic_experts`/`elastic_experts_headroom`
   在 KVMem 下强制关闭；上游 `--stage-next`/`--pin-workers` 保持 opt-in、不得自动开启，只做组合验证。
4. **契约优先**：上游新增能力（loop、BasinKV、elastic、stage_next 等）与 KVMem 冲突时，停用/忽略上游能力；
   2.1 任一契约退化视为升级失败。

## 3. 上游 poly.11 关键变更与冲击矩阵

### 3.1 关键变更

| 主题 | 内容 | 对 KVMem 的影响 |
|---|---|---|
| Qwen4 CacheSlot 重构 | `qwen4.hpp` 新增 `#include "qwen4_loop.hpp"`、`CacheSlot{il,pass,extra_off,past,s,next_attn_slot}`、`slots_`、`slot_of/active_slot`、`n_gdn/attn/qsa_slots_`；`gdn/attn/attn_rows/attn_store/idx_store_pool` 签名改为收 `CacheSlot&`；qwen4.cpp 3040→3389 行 | **高**：与 KVMem qwen4 补丁锚点大规模重合 |
| Looped Qwen4 sidecar | opt-in `--loop-passes/--loop-depth`、`--loopcd-hidden`，`LoopDev` | **已裁决（2.2）**：KVMem 下 loop 强制无效，不实现 per-pass 检查点 |
| Qwen4 #444 修复 | 80K+ 多轮腐坏/SIGSEGV；PLE warmer 预算；`on_loaded()` 延迟启动 warmer；`attn_piece` q8 改用 `kq8.codes/vq8.codes`（qwen4.cpp/qwen35.cpp） | 中：修正我方 attn 路径的 q8 判定；`init_memory`/warmer 调用时序需合并 |
| ABI rev2 | `kPolyEngineAbiRev=2`；`core_abi_layout()/check_tu_abi()`，各模型 `load_geometry()` 调用；`Options` 加 `loop_passes/loopcd_set`；Engine 加 `bell_pending_`/`sync_st` | 中：与我方 engine.hpp 新增 virtual 块同处冲突，必须双保留 |
| QSA 八查询头/批内核、prompt row 表 kernel | 同 bit 等价实现 | 低：我方补丁不碰 `qwen4.cu` |
| 专家/IQ4/NVFP4 4-row、`--stage-next`、`--pin-workers` | opt-in 专家/权重路径 | **已裁决**：KVMem 下 elastic 预算关闭；stage_next/pin_workers 保持 opt-in，仅做组合验证 |
| BasinKV Inkling2 | opt-in 稀疏 KV 卸载，inkling2.cpp +250 | **已裁决**：与 KVMem 互斥（启动报错），覆盖 qwen35/qwen4/inkling2 |
| 其他 | `--custom-gguf`、logit_bias、hipBLASLt gfx1101、Mac 修复 | 低 |

### 3.2 补丁 × 上游冲突（`git apply --3way` 实测）

| 补丁 | 冲突 | 结论 |
|---|---|---|
| 1 `kvmem`（10,424 行） | engine.cpp 7 块 / engine.hpp 1 块 / inkling2.cu 3 块 / main.cpp 2 块（34 文件中 12 个被上游改） | 可机械重放 + 逐块合并，engine.hpp 需同时保留上游 ABI 块与我方 KVMem virtual 块（`init_memory`/`prepare_memory_capture`/`memory_capture_call`/`stage_memory_capture`/`commit_memory_*`、`memory_*` 字段与 flags） |
| 2 `kvmem-frontend` | 0（`terminal/serve/server_parts/http_api.py` 上游仅加 xhigh reasoning_effort） | 直接重放 |
| 3 `polystrata-qwen4-kvmem`（819 行，22 hunk） | engine.cpp/main.cpp unmerged；`kvmem.cpp/kvmem.hpp` 依赖层 1；qwen4.cpp 锚点 `load_layer/alloc_caches/assign_scratch/idx_store_pool/attn_store/head_key/attn/attn_rows/on_keep/block_rows/card_row_bytes/save_card_rows` 全部位于被重写区域 | **不可文本合并，需语义重写**（只实现非 loop 单槽 1:1 路径；loop 不承载 KVMem，见 2.2） |
| 4 `thinking-pressure` | 被层 3 阻塞（9 文件中 3 个与上游重合） | 层 3 重写后重放 |
| 5 `vision-overlay` | `terminal/serve/server.py` 1 块 | 手工合并 |
| 孤儿 `polystrata-flint-lfm-q8-kv.patch`（untracked） | 路径为旧 `src/poly/`，不在 chain；poly.10 基线已有 flint/lfm2moe q8 KV（`engine.cpp:2815`） | 判定为旧链遗留，本次不携带；flint/lfm2moe 的 KVMem 内存接管本就未接线（`engine.hpp:560` 仍抛 `KVMem currently requires qwen35moe`） |

## 4. 迁移策略

采用 **git 提交重放 + rebase**，而不是逐补丁 `patch -p1`：

1. 在 `tmp/poly11-rebase` 新建本地分支 `poly11-rebase` 于 `df2c3ff30`，
   按 versions.json 顺序对每层补丁执行 `git apply` 并各自提交一个 commit
   （得到与 5 个 `after_tree` 一致的本地链，先 `git write-tree` 校验）。
2. `git rebase --onto v0.2.20-poly.11 df2c3ff30 poly11-rebase`：
   - 层 1/2/4/5：解冲突（层 1 的 engine.hpp 双保留；层 4 视层 3 结果）；
   - 层 3：停在冲突处，**以 poly.11 的 CacheSlot API 为骨架重写 KVMem 部分**：
     * 索引池/尾部环形（`idx_pool`/`idx_raw_ring`/`extra_off`）以 `(物理层, 槽)` 标识，非 loop 时与 block 1:1；
     * `attn/attn_rows/attn_store/idx_store_pool` 调用点传入 `CacheSlot&`，保留 KVMem 的
       query span / 捕获 / Tier-2 / 压缩路径；
     * 仅实现单槽路径（`slots_[il]` 与 `blocks_[il]` 1:1）：GDN/PLE 检查点按物理层/槽重定义；
       **不实现 pass 维度**，KVMem 下 `loop_on()` 必须为 false；内嵌 MTP head 的 KV 复用逐槽验证；
     * 采纳上游 `attn_piece` q8 判定修复，若我方路径仍需 `codes_read()` 语义，
       改为显式传 `Kvq8`；
     * 选项归一化固化 2.2 裁决：`memory.budget` 时清空 loop 参数并 warn；
       `memory.budget && basinkv` 直接 throw；`elastic_experts*` 强制 false。
3. 每层 rebase 完成后导出：
   - 层 diff = `git diff --binary --full-index <前一commit> <本commit>`；
   - `after_tree` = 本 commit 的 tree，`patched_tree` = 末层 tree；
   - 补丁文件按新命名 `polystrata-v0220-poly11-*.patch` 落盘 `backends/patches/`。
4. `tools/polystrata/export_patch.py` 目前硬断言单层（`layers[0]["id"]=="kvmem"`），
   需改为按链迭代：`read-tree base` → 逐层 `apply --cached` 并校验 `after_tree` →
   逐层 `git diff` 导出、更新 sha256/after_tree/patched_tree；`local_changes` 文案不再硬编码。
   `tests/test_prepare_backends.py` 的单层 fixture 仍兼容。
5. 更新 `backends/versions.json`：`base_commit=7cef9524a...`、5 个新 patch 路径/sha256/
   after_tree、`patched_tree`、`local_changes` 描述（补上 poly.11 与 loop 限制）。
6. 分支/PR 顺序：**先合并 PR #414**（已全绿、MERGEABLE）→ 由 master 新建
   `feat/polystrata-poly11` → 放入新补丁链 + versions.json/文档 → 控制台 8 文件改动
   rebase 到新分支（无引擎耦合）→ 提 PR。若 #414 不能先合，则在 poly10 分支完成引擎升级后
   再把 console PR rebase 到升级分支，二者择一，避免引擎补丁与 console 同时漂移。

## 5. 构建矩阵

| 目标 | 环境 | 要点 |
|---|---|---|
| Linux HIP（主 E2E） | 本机 7900XT gfx1100，ROCm `/opt/rocm` | 全新 build dir；`STRATA_ENABLE_HIP=ON`、`STRATA_PORTABLE=ON`、`STRATA_KVMEM_SOURCE_DIR=<kvmem>`；避免旧对象（ABI rev2 + `check_tu_abi` 尺寸校验） |
| Linux CUDA（床首验） | `book` 192.168.1.2 RTX 4070 8GB，CUDA 13.4.3 | clean-room：scp 升级后整树到 `/mnt/data/project/kvmem-poly11`，不复用叠加目录；qwen4 用 6GB/速度档（模型 32.77 GiB > 8 GiB，按 remote-first 规则只做 CUDA 冒烟 + 召回档） |
| CI Linux CUDA | `cmake -S backends/polystrata/engine ... -DSTRATA_ENABLE_CUDA=ON -DSTRATA_KVMEM_SOURCE_DIR=... -DCMAKE_CUDA_ARCHITECTURES=120a-real` | 新增上游 target：`poly_regression_test`、`poly_cpu_x4_test_iq4xs_v2`；保留 `strata-poly`、`poly_kvmem_*_test`、`poly_elastic_test` |
| CI HIP gfx1100/gfx1201 | 已有 job | poly.11 新增 gfx1101 表，不改动既有档 |
| Windows CUDA | CI 120a | 沿用；注意 terminal setup 测试更新 |
| CPU/TUI | 本地 | `strata-poly` + TUI setup 修复验证 |

## 6. 验证门（依次，不并发跑同一端口）

- **G0 源一致性**：`prepare-backends --backend polystrata` + `--check`；`tests/test_prepare_backends.py`；
  逐层 `after_tree`/`patched_tree` 与导出补丁回放一致。
- **G1 原生测试**：`poly_regression_test`、Qwen4 loop/QSA 相关上游测试、`poly_kvmem_{kernel,mtp,history,sessions}_test`、
  `poly_elastic_test`、`poly_gdn_mma_state_test`、`poly_cpu_x4_test_iq4xs_v2`；`ctest` 全绿；四模型加载日志无 `check_tu_abi` 报错（R6）。
- **G2 Python/UI**：CI `polystrata-python` 全套（`tools/polystrata/test_*.py` 13 个 +
  `terminal` 下 `serve.test_kvmem/test_gemma/test_server.VisionShutdown/test_web_sampling/test_inkling` +
  `test_attention_rows.py`/`test_sequence_buffers.py` + `node ui/test-polystrata-{contract,stream}.cjs`）；
  另跑 `terminal/tools/test_setup_qwen4.py` 等上游新增 setup 测试（console 资产路径）。
- **G3 E2E（book CUDA 冒烟 + 本机 HIP 主验）**：
  - qwen4exp 64K/256K 三段召回 3/3（6GB 档）、MTP on/off、thinking/工具协议；
  - qwen35moe 64K 召回 + MTP；gemma4 / inkling2 冒烟（FP16/Q8_0；FP8 仅 Windows CUDA）；
  - vision：CPU 程序与 HIP GPU overlay（`strata-vision`/`-hip`）；
  - 多轮 80K+（#444 修复回归）；loop 参数 + KVMem：启动成功、warn 忽略、输出与纯 KVMem 一致；
    BasinKV × KVMem（含 inkling2）启动即报错；KVMem 下 elastic 确认关闭（日志 + VRAM 账本）。
- **G4 控制台**：Linux 控制台启动/停止 PolyStrata、GPU 监控快照、launch contract；
  Windows console 相关 job 保持绿。
- **G5 性能 A/B（客户端墙钟）**：poly.10 vs poly.11 同提示、同 `max_tokens`（≥256 tok 稳态）：
  prefill/decode/首 token；4 模型抽查；记录 VRAM（含 ctx/KV 驻留）。基准报告新建
  `docs/benchmarks/polystrata-poly11-*-2026xxxx.{md,json}`，poly.10 报告保留为历史。
- **G6 文档/版本**：versions.json、`docs/multi-backend.md:202`、`docs/polystrata-integration.md:3,32`、
  README 中英版本行；`local_changes` 说明 loop 在 KVMem 下无效、BasinKV 互斥、elastic 不启用，
  并按 2.1 列出保留的契约（C1–C12）。
- **准入门（hard gate）**：G0+G1+G2 全绿前不进入 E2E；G3 任一召回失败即回滚分支，不带病合入。

## 7. 风险与处置（细化）

### R1 Qwen4 CacheSlot 重构 × KVMem qwen4 补丁 — 高

机制：poly.11 把 Qwen4 的 KV/GDN/PLE/索引状态从“每层一份”改为 `slots_`（`CacheSlot{il,pass,extra_off,past,s,next_attn_slot}`），
`slots_.assign(layers_.size()+n_extra)`（`qwen4.cpp:54`），`active_slot(il)` 按 `(il,pass)` 取槽；
`gdn/attn/attn_rows/attn_store/idx_store_pool` 签名都改为携带 `CacheSlot& S`；`n_gdn/attn/qsa_slots_` 单独计数。
非 loop 模式下 `loop_n_pass_=1`，`slots_[il]` 与 `blocks_[il]` 1:1，但**所有热点函数仍被重写**。我方 qwen4 补丁
819 行、22 个 hunk 正好盖在 `load_layer/alloc_caches/assign_scratch/idx_store_pool/attn_store/head_key/attn/attn_rows/on_keep/block_rows/card_row_bytes/save_card_rows`，
并新增 `B.memory_layer`、按 `n_attn_` 定尺的 stats 缓冲、`memory_page_stride_`、索引池 plane、Query 捕获与 `compact_position`。

失败形态（按严重度）：
1. 编译期签名不匹配（可发现，成本低）；
2. **静默错误**：索引池偏移/`extra_off`（尾部 raw indexer）仍按旧 block 布局计算 → 召回分数错位、长上下文召回假通过；
3. stats 缓冲/plane 编号仍假设“整数层号即槽号”，未走 `slot_of/active_slot` → 状态串层或越界；
4. `compact_position`/block 压缩与 `B.memory_layer` 映射不一致 → 恢复的物理行与逻辑位置错配；
5. MTP head KV 保存/恢复未走 `active_slot` → 重启/续写草稿概率退化。

检测：`poly_kvmem_{kernel,mtp,history,sessions}_test`；非 loop 配置下 KV/日志与 poly.10 同 seed 逐位比对；
`--dump` stage 校验和；qwen4 64K/256K 三段召回 3/3。
处置：按新 API 语义重写，拆成三个可独立验证的提交：①槽感知的内存核算；②按槽的索引尾部/`extra_off`；
③按槽检查点（仅单槽路径）。禁止用“文本 merge 后能编译”作为通过标准。

### R2 Looped Qwen4 × KVMem — 低（已裁决：参数无效）

机制：loop 仅在 `--loop-adapter PATH`（`Options::loop_adapter`，`engine.hpp:163`）载入 sidecar 后启用；
`loop_n_pass_>1` 时核心层区间每层复制额外槽（`qwen4.cpp:53-61`），GDN 状态按槽扩容
（`qwen4.cpp:424`），另有 `LoopDev` ~22.8 MB VRAM。KVMem 的检查点不感知 pass。

裁决与实现：`memory.budget != 0` 时在选项归一化处**强制关闭 loop**——清空 `loop_adapter`、`loop_passes=0`、
`loopcd_set=false`；若用户显式传 loop 参数，记一条 warn（“ignored under KVMem”）但**不报错**；
`Qwen4::load_geometry` 在 `memory_` 存在时断言 `!loop_on()`。本次不实现 per-pass 检查点（移出 scope）。
检测：`--loop-adapter ... --kvmem-budget ...` 启动成功、走非 loop 路径、输出与纯 KVMem 运行一致；
不带 KVMem 的 loop 冒烟仍通过（上游能力不受影响）。
风险剩余：仅“归一化漏点导致 loop 逻辑仍被读取”，由断言与启动日志兜底。

### R3 BasinKV × KVMem（Inkling 2 / Qwen4） — 中（已裁决：互斥报错）

机制：poly.11 把 `--basinkv` 扩展到 `qwen35moe/clover_moe/qwen4exp/inkling2`（`engine.cpp:2567-2583`），
Inkling2 新增 +250 行 `attn_basinkv` 路径；两套机制同类（稀疏/分层 KV 卸载 + 独立预算），都拥有 KV 存储与 host tier。

裁决与实现：**硬互斥**——`o.memory.budget && o.basinkv → throw`（补丁 1，`engine.cpp` 选项校验段），
并覆盖全部 `basinkv*` 选项字段与新增 arch 判断；守卫必须位于 `init_memory()`（`engine.cpp:2067/2159/4622`）之前。
合并后重放守卫并在 `init_memory()` 入口加 debug `assert(!basinkv_on())`。
失败形态：守卫被上游新分支绕过 → 双份 KV 账本/双份 host tier、VRAM 超预算、读到对方数据。
检测：qwen4exp/inkling2 组合负测试（期望启动即报错）；单独 BasinKV（无 KVMem）与单独 KVMem 仍各自可用。

### R4 elastic 弹性预算 × stage_next / pin_workers — 低中（elastic 已裁决）

机制：`Options::elastic_experts/elastic_experts_headroom`（我方补丁）会把空闲预填工作区借给专家；
KVMem 在启动即按 `budget+reserve` 固定自己的显存账本，二者对同一 VRAM 池重复规划。
`Options::stage_next`（`engine.hpp:96`）让 staging 变两层（`layers_wide=2`，`engine.cpp:5066`）；
#444 又新增 `up_` 与 `stage_/ev_free_/shrink_cache()/mirror_give()` 的同步及 `ahead_` 失效，
与我方补丁重写的 `stage_`/`elastic_alloc`/`narrow_stage`（补丁 1 行 780-839、538-540）重叠。

裁决与实现：KVMem 下 `elastic_experts=false`、`elastic_experts_headroom=false` 强制关闭（即使上游/包装层试图开启），
不参与弹性预算；`--stage-next`/`--pin-workers` 保持 opt-in、不得自动打开，仅做组合验证。
失败形态：elastic 若被误开 → 账本超卖、OOM（此前 chunk≥2048 已出现过 500 OOM）；
stage_next 与 KVMem staging 共用流 → resize 与异步拷贝竞争。
检测：8 GB（book）与 24 GB（本机）各跑一轮 `stage_next × kvmem budget × prompt 长度`，核对 VRAM 账本
（HostMiB + GPU 驻留）；日志确认 elastic 在 KVMem 下为关闭；不兼容则显式拒绝组合，不静默降级。

### R5 attn_piece q8 判定改动 — 中

机制：上游把 `const bool q8 = codes_read()` 改为 `(kq8.codes != nullptr && vq8.codes != nullptr)`
（`qwen35.cpp:1228` 附近；qwen4 同样）。我方补丁在同一 3 行上下文里插入了
`compact = memory_->compact_position(pos)` 并保留 `codes_read()`（补丁 1 行 8067 前后；qwen4 补丁行 517 同构）。
失败形态：KVMem q8 存储路径若传 `Kvq8` 但 `codes` 为空（或反之传了陈旧 codes），注意力会按错误布局解读
`uint16` codes → 分数噪声/NaN，或 f16 路径读 q8 缓冲 → 召回静默错误。
处置：合并时采纳上游表达式；逐一审计我方新增的 `attn_piece/attn_store` 调用点（qwen35/qwen4/gemma4/inkling2），
确保 q8 时传实际 codes/scales，非 q8 传 null；保留 `compact_position` 的压缩语义（压缩位置索引必须与槽/块一致）。
检测：四模型 q8 KV 召回 + `--dump` 校验和对照 poly.10；`attn_piece` 双层布局单测。

### R6 ABI rev2 × `STRATA_KVMEM` 宏作用域 — 中高（本次新识别）

机制：poly.11 新增 `kPolyEngineAbiRev=2`、`core_abi_layout()`/`check_tu_abi()`（`engine.hpp:264-265,578-583`），
每个模型 `load_geometry()` 调用 `check_tu_abi("qwen35"/...)`；校验 `sizeof(Options/Layer/Stats/Engine)` 与关键字段偏移
是否与 engine.cpp 一致（`verify_poly_engine_abi<...>`，`engine.hpp:1717`）。
我方补丁的 `Options::memory`（KvmemOptions）与 Engine 的 `memory_*` 字段**都在 `#ifdef STRATA_KVMEM` 内**，
而 CMake 只给 `strata-poly` 与 KVMem 测试加 `STRATA_KVMEM=1`（补丁 1 行 169/191）。poly.11 新增
`poly_regression_test`、`route_test.cu`、`workers_test.cpp`、metal `unported.cpp` 等 target/TU；
若某 target 混用“带宏的 engine.cpp/模型 TU”与“不带宏的调用方”，`Options/Engine` 尺寸不同 →
加载模型时 `check_tu_abi` 直接抛错，或更糟：check 被绕过时按错位读取 `opt_.memory`（UB）。
另外 poly.10 旧 build dir 的 ccache/Ninja 对象可能被复用。
处置：审计所有包含 `engine.hpp` 的 target 与源文件列表，统一 `STRATA_KVMEM` 定义（或把 KvmemOptions 改为
指针/独立结构以稳定 `Options` 尺寸）；可选地在补丁内把 `kPolyEngineAbiRev` 提到 3，强制隔离“poly.11 未打补丁”对象；
全新 build dir；在 G1 增跑 `poly_regression_test`，并在四模型加载日志确认无 ABI 报错。

### R7 #444 长上下文行为变化 × KVMem 基准 — 中

机制：上游修复 Qwen4 80K+ 多轮腐坏/SIGSEGV、32 GB PLE warmer 预算，把 `start_ple_warmer()` 延后到
`on_loaded()`（`qwen4.cpp:1371-1382`），并改为按 `host_ram_available()` / `pending_cold_expert_ram_bytes()` 判断；
KVMem 的 host tier（共享进程 RAM/SSD）不进入该估算。warmer 只是 `madvise`+读，不新增分配，但可能造成 I/O/RSS 抬升。
失败形态：长上下文结果与 poly.10 不再逐位可比（预期内），若沿用旧基准宣称“持平”会误判；
RAM 紧张时 warmer 与 KVMem host tier 竞争，首 token 延迟抖动。
处置：80K/128K/256K 多轮与召回全部重跑；记录 RSS/swap 与首 token；基准报告明确标注“poly.11 基线”，
不与 poly.10 数值做等价性承诺。

### R8 旧 flint patch 遗留 — 低

7 个文件、旧 `src/poly/` 布局，不在 versions.json、未应用；poly.10 基线已原生支持 flint/lfm2moe q8 KV
（`engine.cpp:2815`），而 flint/lfm2moe 的 KVMem 内存接管未接线（`engine.hpp:560` 仍抛
`KVMem currently requires qwen35moe`）。失败形态：误以为已支持 flint KVMem 而在验收中启用 → 启动即报错。
处置：明确 retire（保留文件但不入链，或移入历史目录）；若需 flint KVMem，按 poly.11 新布局另立任务。

### R9 terminal/setup 与资产面变化 — 低中

poly.11 修改 `terminal/tools/test_setup_*`（`test_setup_qwen4.py` +174 行）等，涉及 loop sidecar/safetensors 发现；
控制台资产规划（`scripts/launcher/polystrata.py`）与 `tools/polystrata/test_assets.py`/`test_console_routes.py` 需保持通过。
处置：G2 中增跑上游 setup 测试；控制台启动一次核对资产清单/launch contract；frontend 补丁的 `http_api.py` 冲突按上游
xhigh 枚举合并。

### R10 PR 顺序与双线漂移 — 中

#414（console）已全绿、MERGEABLE。若引擎升级先落地，console 8 文件改动需 rebase 到新补丁树；
禁止同时修改同一补丁链。处置：先合 #414 → 从 master 建 `feat/polystrata-poly11` → 引擎升级 + 文档 → console rebase。
回滚：升级分支打 tag；回退子模块指针 + versions.json + 补丁文件即可，poly.10（PR #413）始终是可用回退点。

### R11 上游新增测试未纳入 CI — 低中

poly.11 新增 `poly_regression_test`、`route_test.cu`、`workers_test.cpp`、`poly_cpu_x4_test_iq4xs_v2`、loop sidecar 测试
（`STRATA_TEST_LOOP_ADAPTER_DIR`）。若 CI target 清单不更新，回归会静默遗漏。
处置：在 `server-compat.yml` 的 `inspect_ninja`/build/ctest 列表加入新 target（至少 `poly_regression_test` 与
Qwen4 路由测试）；loop 测试若需外部 fixture，标注 opt-in 并在本地执行。

## 8. 工作量估算

| 阶段 | 人日 |
|---|---|
| 层 1/2/4/5 重放与冲突合并（含 engine.hpp ABI×KVMem 双保留） | 2–3 |
| 层 3 Qwen4 KVMem 语义重写（单槽 indexer/checkpoint/MTP，不含 loop） | 2.5–5 |
| 契约矩阵验收（2.1 × C1–C12 的 E2E/回归取样） | 0.5–1 |
| `STRATA_KVMEM` 宏/ABI 作用域审计与 CI target 补齐（R6/R11） | 0.5–1 |
| exporter/versions.json/docs 更新 | 0.5–1 |
| 构建矩阵（HIP/CUDA/Windows）+ G1/G2 | 1–2 |
| G3–G5 E2E 与性能/报告 | 2–3 |
| 合计 | **约 9–15 人日（1.5–2 周）** |

## 9. 需确认的决策

已裁决（2026-12-06，见 2.2）：

- Loop：KVMem 下不支持，用户传参也无效（warn 不报错），不做 per-pass 检查点。
- BasinKV：与 KVMem 同类方案，互斥，启动即报错。
- 弹性预算：KVMem 下不启用；stage_next/pin_workers 保持 opt-in 仅做组合验证。

仍待确认：

1. flint/lfm2moe 的 KVMem 接管：本次不做（推荐，patch 已遗失于旧布局）还是重写携带？
2. 发布版本号：沿用 `v0.20.poly2`（poly.10 = `v0.20.poly1`）？
3. 验收宿主顺序：book CUDA 冒烟 + 本机 HIP 主验（推荐）还是先 Windows 全量资格？
