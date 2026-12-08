# 审核报告：polystrata-poly11-upgrade.md

审核日期：2026-12-06。审核对象：`docs/plans/polystrata-poly11-upgrade.md`（计划稿，未实施）。
方法：静态核实 + 只读实测（`git apply --3way` 冲突探针、5 层链重放、`gh` PR/检查查询）。
未做任何代码改动；临时 worktree（`tmp/audit-poly11-apply`、`tmp/audit-chain-replay`）已删除，仓库状态与审核前一致。

## 1. 结论

**计划可执行，但需先修订 5 处 P0/P1 事实与落点错误**；其中 3 处会直接改变实施方式（层 1 不是机械合并、
2.2 裁决 1 的 loop 守卫落点当前不可行、R11 的 CI 处置不成立）。基线事实（§2）全部核实为真，§4.1 的重放前提实测成立。

## 2. 已核实为真（无需改动）

| 计划断言 | 核实结果 |
|---|---|
| 子模块 pin `df2c3ff3002c` + 5 层补丁，`prepare-backends --check` rc=0 | ✅ `polystrata: df2c3ff3002c + 5 patches ready`，rc=0 |
| `v0.2.20-poly.11` = `7cef9524a6e938cc12a62da17e0380333938b05d` = `origin/main` | ✅ 两者同为该 SHA |
| `v0.2.20-poly.10-hotfix` == `df2c3ff3`（无新提交） | ✅ |
| poly.10→poly.11：158 文件，+28,611/−982 | ✅ `--shortstat` 完全一致 |
| 无 gitlink 变更；`third_party/strata-ggml` 0 文件变更 | ✅ 两者均为空 |
| `tmp/poly11-probe` detached at `7cef9524a`、干净 | ✅ 存在且 `git status` 空 |
| 层 1：34 文件、其中 12 个被上游改 | ✅ 34 / 12（重叠清单与计划描述一致） |
| 层 1 冲突：engine.cpp 7 块 / engine.hpp 1 / inkling2.cu 3 / main.cpp 2 | ✅ 逐块计数完全一致 |
| 层 2：0 冲突 | ✅ rc=0，无冲突 |
| 层 5：`terminal/serve/server.py` 1 块 | ✅ 1 文件 1 块 |
| 层 1 patch 行 538-540 / 780-839 为我方 elastic 同步与 `elastic_alloc` staging | ✅ 内容吻合 |
| 我方补丁不碰 `qwen4.cu` | ✅ patch1/patch3 均 0 命中 |
| qwen4.cpp 3040→3389 行 | ✅ |
| poly.11：`CacheSlot`/`slots_`/`slot_of`/`active_slot`/`n_{gdn,attn,qsa}_slots_`；`qwen4.cpp:54` `slots_.assign`、`:424` `n_gdn_slots_` | ✅ 全部命中 |
| ABI rev2：`kPolyEngineAbiRev=2`（engine.hpp:265）、`core_abi_layout()`/`check_tu_abi()`（:578-583）、`verify_poly_engine_abi`（:1717）；各模型 `load_geometry()` 调 `check_tu_abi` | ✅ 另核实 qwen4/deepseek4/flint/gemma4/glm5next/inkling2/kolibri1/laguna/lfm2moe/qwen35 全部调用 |
| `loop_adapter`（engine.hpp:163）、`stage_next`（:96）、`layers_wide`（engine.cpp:5066）、basinkv arch 校验（engine.cpp:2567 起） | ✅ 均为 poly.11 行号 |
| #444：`start_ple_warmer()` 延后到 `on_loaded()`（qwen4.cpp:1371），按 `host_ram_available()`/`pending_cold_expert_ram_bytes()` 判定 | ✅ |
| R5 锚点：poly.11 `qwen35.cpp:1228` = `const bool q8 = (kq8.codes != nullptr && vq8.codes != nullptr);` | ✅ 行号精确 |
| engine.hpp 冲突需"上游 ABI 块 + 我方 KVMem virtual 块"双保留 | ✅ 冲突块正是 `core_abi_layout/check_tu_abi` vs `#ifdef STRATA_KVMEM` 块 |
| main.cpp 2 块为 additive（`#include "sampler.hpp"` / `check_options_abi(o,"main")` vs 我方 KVMem 块） | ✅ |
| 孤儿 `polystrata-flint-lfm-q8-kv.patch`：7 文件、旧 `src/poly/` 布局、未入链 | ✅ |
| 版本引用点：`docs/multi-backend.md:202`、`docs/polystrata-integration.md:3,32`、`README.md:42`、`README.zh-CN.md:42` | ✅ 逐行核对 |
| console 分支相对 poly10：8 文件 +730（−23） | ✅ |
| 两分支子模块 pin 均 `df2c3ff3` | ✅ |
| §4.1 前提：5 层按序重放可复现 `after_tree` | ✅ **实测 5/5 逐位 MATCH**（`7aeddf5d`/`84a8a852`/`f554d16c`/`7fe37705`/`bff28457`） |
| PR #414：OPEN、MERGEABLE、CI 全绿 | ✅ CLEAN，19 项检查全 pass（含 polystrata-cuda/hip-gfx1100/hip-gfx1201/python） |

## 3. 必须修订的问题

### P0-1 R5 前提错误：上游改的 `attn_piece` 里没有我方插入

计划 R5 称"我方补丁在同一 3 行上下文里插入了 `compact = memory_->compact_position(pos)` 并保留 `codes_read()`（补丁 1 行 8067 前后；qwen4 补丁行 517 同构）"。

实测：
- 我方补丁对 `attn_piece` **零命中**（patch1、patch3 均为 0）。
- 上游唯一改动的 q8 判定点就在 `attn_piece`（qwen35.cpp:1228；qwen4.cpp 的 `Qwen4::attn_piece`）。
- 我方 `compact_position` 插入实际位于 **`Qwen35::attn`**（patch1 hunk `@@ -1509,24 +1756,34 @@ void Qwen35::attn`，patch 行 ~8060-8067）与 **`Qwen4::attn`**（patch3 hunk `@@ -2080,8 +2293,12 @@ void Qwen4::attn`，patch 行 ~517），其相邻的 `codes_read()` 上游**未改**（poly.11 仍保留 3 处 `const bool q8 = codes_read();`）。

影响：R5 描述的"同 3 行上下文冲突"不存在，合并时无需在该处做取舍（直接采纳上游表达式即可）。
但 R5 的**语义**风险仍成立且应保留：判定从全局 `codes_read()` 改为按调用传入的 `kq8.codes/vq8.codes` 后，
任何 KVMem 路径若在 `codes_read()` 为真时传入空 `Kvq8{}`，会从 q8 路径静默切到 fp16 路径（把 uint16 codes 当 fp16 读）。
修订建议：把 R5 机制段改为"无文本冲突；风险为语义切换"，并把"审计全部 `attn_piece` 调用点的 codes 传参"升级为 G1 必查项。

### P0-2 层 1 不是"可机械重放 + 逐块合并"：`inkling2.cu` 3 块是语义冲突

计划 §3.2 把层 1 归为机械合并。实测 3 个 `inkling2.cu` 冲突块（`ours`=poly.11，`theirs`=我方补丁）：

1. **块 1/2（store 路径）**：poly.11 新增 `uint16_t* dst_cache = is_v ? a.vals : a.keys; if (dst_cache) { ... }` 空指针守卫
   （poly.10 无 `dst_cache`，我方补丁也无）。我方版本改为按 `physical = a.at ? a.at[0] : a.managed_positions ? a.cache_pos : a.pos`
   计算行号并**无条件写入**。合并若照抄我方侧，会丢掉 poly.11 新增的空指针守卫 → 在"缓存为空"的新路径上变成空指针写。
   反之若保留守卫，需确认 KVMem 路径下 `a.keys/a.vals` 恒非空。
2. **块 3（score 路径）**：poly.11 新增 BasinKV 热槽块表分支
   `if (a.hot_slot_blk) { hot_W = a.hot_cap >> 4; blk = a.hot_slot_blk[g*hot_W + (j>>4)]; dist = ...; far = false; }`
   （`a.hot_slot_blk = basinkv_->d_gpu_to_cpu(bl_basin)`，inkling2.cpp:3122/3134）。我方同一处改为
   `dist = here ? logical_distance(a, p, lo + j) : 0`（基于 `a.page_starts` 的 Tier-2 逻辑距离）。

   两条分支在 2.2 裁决 2（BasinKV×KVMem 互斥）下可以共存且各自正确（KVMem 时 `hot_cap==0/hot_slot_blk==nullptr`；
   BasinKV 时 `page_starts==nullptr` 使 `logical_distance` 退化为 `q-k`），但**正确性完全依赖互斥守卫不被绕过**。
   一旦守卫失效，两个分支同时生效 → 距离与 `far` 判定错误 → Inkling2 召回静默错误（正是 C8/C10 的失效形态）。

修订建议：把 `inkling2.cu` 从层 1 的机械合并中拆出，单列为一个语义合并子项（与 R1 同级），
并新增断言 `assert(!(a.hot_cap > 0 && a.page_starts))`（或 host 侧等价检查）作为守卫失效的兜底检测。

### P0-3 2.2 裁决 1（loop 参数 warn 不报错）在计划给出的落点上不可行

计划 §2.2/R2 要求"`memory.budget != 0` 时在选项归一化处强制关闭 loop，清空 `loop_adapter`、`loop_passes=0`、`loopcd_set=false`；
用户显式传参只记 warn 不报错"。实测三个阻断点：

1. **顺序**：poly.11 的 loop 选项校验在 `Engine::open()` 内 engine.cpp:2606-2619（含
   `--loopcd-hidden` 需 Inkling 或 qwen4+adapter、loop 参数仅限 qwen4、`--loop-passes/--loopcd-ref` 需 adapter、
   `loopcd_ref` 取值、Metal 禁用 adapter），**早于**我方 KVMem 校验块（patched engine.cpp:2784-2812）。
   因此在 KVMem 校验块或 `opt_.memory.normalize()`（patched :4373，属 `Engine::load`）处清字段，
   无法阻止上游先抛错 → 违反"不报错"。
2. **回写**：`opt_ = o;` 在 patched engine.cpp:4371（`Engine::load`），`open(const Options& o)` 是 const 引用。
   即使在 `open()` 里清字段，`load(o)` 仍会用调用方原始 `o` 覆盖回去 → loop 仍会启用。
   另 `load_qwen4_loop_config(o.loop_adapter)`（poly.11 engine.cpp:2673-2674）在 `open()` 内就会读 sidecar。
3. **字段集不完整且有共用陷阱**：poly.11 的 looped-Qwen4 字段是 `loop_adapter`、`loop_passes`、`loopcd_set`、
   `loopcd_ref`、`loopcd_hidden`（engine.hpp:160-165）。计划只列了前三个，漏了 `loopcd_ref`（string）与
   `loopcd_hidden`（float）；且 **`loopcd_hidden`/`loopcd_set` 与 Inkling 2 合法功能共用**，
   KVMem+inkling2 下绝不能无条件清空（否则破坏 C8 现有能力）。

修订建议：改为两点落点——(a) 在 `Engine::open()` 顶部（poly.11 loop 校验之前）按 arch 判定，
对 qwen4exp+KVMem 把 6 条 loop 相关 throw 条件加上 `&& !o.memory.budget`（或改为 warn+忽略），
并跳过 `load_qwen4_loop_config`；(b) 在 `Engine::load()` 的 `opt_ = o;` 之后清
`opt_.loop_adapter/loop_passes/loopcd_ref`，且仅当 arch 为 qwen4exp 时清 `loopcd_hidden/loopcd_set`。
同时把 `Qwen4::load_geometry` 的 `assert(!loop_on())` 保留为兜底。

### P1-1 R3 的 BasinKV 互斥守卫已存在；且引用的 `init_memory` 行号语义错位

- patched engine.cpp:2786-2787 已有 `if (o.memory.budget && o.basinkv) throw std::runtime_error("--kvmem-budget cannot be combined with --basinkv");`，
  位于 arch 门（:2784）之后、arch 专属块之前，**已覆盖 qwen35moe/gemma4/inkling2/qwen4exp 全部四个 arch**。
  计划把它写成"本次新增实现"，应改为"复核并保留"。
- 计划 R3 称守卫"必须位于 `init_memory()`（engine.cpp:2067/2159/4622）之前"。实测 2067 在
  `Engine::take_bound(int s)`、2159 在 `Engine::move_memory_seq(int,int)`——都是**运行期**重入路径，不是启动路径；
  唯一启动期调用是 4622（`Engine::load`）。该约束表述会误导落点选择，应改为"必须早于 `Engine::load()` 内的 `init_memory()`（:4622），
  且运行期 `take_bound`/`move_memory_seq` 的重入路径由 `assert(!basinkv_on())` 兜底"。
- 另需补一条：守卫在 `open()`，而运行期 `opt_` 来自 `load(o)`；若存在不经 `open()` 直接 `load()` 的调用方（测试/工具），守卫会被绕过——需在 G1 核对。

### P1-2 R4 严重度低估：`widen_stage` 上游改了签名

engine.cpp 7 个冲突块中，块 3/4/5（engine.cpp:3841/3888/3909）是同一簇：
poly.11 改为 `void Engine::widen_stage(bool two_layers)` 并引入 `stage_two_`、`stage_wide1_`、
`wide = two_layers || !stage_wide1_ ? stage_wide_ : min(...)`；我方补丁重写同一函数体
（`stage_ = elastic_alloc(stage_bytes_ + 256 + kTail, max(chunk_bytes_ + 256 + kTail, 32 MiB), ...)`）。
这是**签名级**变更 + 与我方 elastic staging 分配的语义重叠，不是逐块文本合并。
R4 现评级"低中"、处置仅"elastic 强制关闭 + stage_next opt-in 组合验证"，不足以覆盖；
应升为"中"，并明确：所有 `widen_stage()` 调用点需按新签名更新，且 `stage_two_` 与我方 `elastic_alloc` 的
映射/尺寸不变量需单独验证（否则触发此前 chunk≥2048 的 500 OOM 同类问题）。

其余 4 块为 `sync_st(...)` 采纳（:2374、:11455、:12482）与冷池/ring（:2385）——前三者机械，
:2385（`drop_ring_next()` + `init_unbounded_cold_pool(true)`）需语义复核。

### P1-3 §3.2 冲突表不完整，且层 3/4 在 poly.11 上是整体失败

- 层 3 除 `engine.cpp`/`main.cpp` 外，**`qwen4.cpp` 也冲突**（表中"冲突"列只列了前两个；结论列虽提到 qwen4.cpp 锚点全在重写区，但清单需补）。
- 层 4 不只"被层 3 阻塞"：它还依赖层 1 的 `kvmem.cpp/kvmem.hpp` 与层 2 的 `terminal/serve/test_kvmem.py`（探针报"不存在于索引中"），
  且自身 `main.cpp` 与 poly.11 有重叠。
- 层 3/层 4 在 poly.11 上 `git apply --3way` 是**整体失败、不留冲突标记**（`--diff-filter=U` 为空，工作树无残留），
  不是"unmerged 可继续"。因此 §4.2 的"停在冲突处"表述需改为"必须在新基线上按新 API 语义重写，无法靠 3way 产出可编译中间态"。

### P1-4 R11 的"新增 target"清单有误，且 CI 处置不成立

- poly.11 的 CMake 增量只有 3 行：`add_executable(poly_regression_test ...)`、`add_test(NAME poly_regression_test ...)`、
  `add_test(NAME poly_cpu_x4_test_iq4xs_v2 COMMAND poly_cpu_x4_test)`。
  `route_test.cu`、`workers_test.cpp` 在 poly.10 **已存在**（非新增）。真正新增文件是
  `engine/src/poly/poly_regression_test.cpp`、`qwen4_loop.hpp`、`sampler.hpp`、`src/quant/x86/x86_nvfp4_x4.inc`。
- `STRATA_TEST_LOOP_ADAPTER_DIR` 确实存在（`engine/src/poly/qwen4_test.cu:1498`），opt-in，属实。
- **处置不成立**：`poly_regression_test` 位于 `if(STRATA_BUILD_TESTS)`（strata_poly.cmake:532）内，而
  `server-compat.yml` 的 `polystrata-cuda-build-linux`（:548）与 `polystrata-hip-build-linux`（:650）
  **都配置 `-DSTRATA_BUILD_TESTS=OFF`**。因此仅把 target 加进 `inspect_ninja`/build 列表不会生成该 target；
  且 CUDA job 的 ctest 步骤被过滤为 `-R '^poly_kvmem_(history|sessions)_test$'`。
  计划 §5 "CI Linux CUDA" 行写"新增上游 target：poly_regression_test、poly_cpu_x4_test_iq4xs_v2"与现状矛盾。
  修订建议：明确二选一——(a) 新增一个 `-DSTRATA_BUILD_TESTS=ON` 的独立 job（成本：整套上游测试构建）；
  (b) 保持 OFF，把 `poly_regression_test`/`poly_cpu_x4_test_iq4xs_v2` 列为**本地 G1 必跑**并在计划中写明 CI 不覆盖。
- 另：G1 写"ctest 全绿"在 CI 语境下不成立（CI 只跑过滤后的两个 KVMem 测试），需区分"本地 ctest 全绿"与"CI 门"。

### P1-5 R6 处置建议需要收敛

- 现状自洽，无需结构性改动：带 `STRATA_KVMEM=1` 的只有 `strata-poly` 与 4 个资格 target
  （`poly_elastic_test`/`poly_kvmem_mtp_test`/`poly_gemma_kvmem_test`/`poly_kvmem_snapshot_test`，
  后者从 `strata-poly` 的 SOURCES 派生并统一加宏）；`poly_regression_test` 编译自己的 `engine.cpp`+全套模型 TU 但**不带宏**，
  目标内自洽（`check_options_abi` 在同目标内比较）。因此"混用带宏/不带宏 TU"的失效形态目前不存在。
- "把 `KvmemOptions` 改为指针/独立结构以稳定 `Options` 尺寸"是跨 34 文件的大改，收益仅在出现混用时才存在，建议从计划中删除或降为"仅当 G1 出现 ABI 报错时再议"。
- "把 `kPolyEngineAbiRev` 提到 3"：所有使用点都引用同一常量（engine.hpp:265/307/1701/1704/1717、engine.cpp:2534/2536、
  poly_regression_test.cpp:382），提值本身不会自伤，但会让本树与上游 ABI rev 分叉；而"强制隔离未打补丁对象"的目标
  已由"全新 build dir"覆盖。建议删除该可选项，保留"全新 build dir + G1 增跑 `poly_regression_test` + 四模型加载日志无 `check_tu_abi` 报错"。
- 需补一条 R6 遗漏：`check_tu_abi` 由**全部**模型 TU 调用（含 flint/lfm2moe/kolibri1/laguna/deepseek4/glm5next），
  验收不应只写"四模型"。

### P2 级（应修但不阻断）

| # | 问题 | 修订建议 |
|---|---|---|
| P2-1 | 行号引用混用两棵树：poly.11 上游（engine.hpp:96/163/264-265/578-583/1717、engine.cpp:2567-2583/5066、qwen4.cpp:53-61/424/1371-1382、qwen35.cpp:1228）与打补丁工作树（engine.hpp:560、engine.cpp:2067/2159/2815/4622）均已核实正确，但文中未标注来源树 | 每个行号后加 `(poly.11)` / `(patched)` |
| P2-2 | §4.4 exporter 重写约束不足。现脚本（40 行）要求 `HEAD == base_commit`、用临时 index `read-tree base` + `add -A` 从**脏工作树**导出**单层** patch，并输出 `{"tree","patch_sha256","roundtrip":True}`。多层模式无法从脏树推导分层 tree，必须改为读 §4.1 的提交链（或逐层 patch + 期望 `after_tree`）；且必须保留 `roundtrip` stdout 键、`patched_tree == 末层 after_tree`、不写 `patch`/`patch_sha256`（`tests/test_prepare_backends.py:124` 的单层 fixture 依赖这三条） | 在 §4.4 写明这三条契约与"HEAD 判定需从 `== base_commit` 放宽为 `== 链末提交`" |
| P2-3 | §4.3 把 5 个补丁统一改名 `polystrata-v0220-poly11-*.patch`，会打断历史基准 `docs/benchmarks/polystrata-poly10-qwen4-256k-20261205.json` 内嵌的 3 个 patch 路径引用（层 3/4/5 现名并无 `v0220-poly10-` 前缀） | 只改必要项，或保留旧文件/在历史 JSON 加注 |
| P2-4 | PR 事实需更新：#413 **已 MERGED**（head `b0e377b9`，分支 `fix/polystrata-preset-copy`；本地 `poly10` 是 `f2200851`）；#414 OPEN/MERGEABLE/CLEAN、19 项检查全绿，但 head `86c66934` **落后 `origin/master` 72 个提交**（`origin/master` = `0adbe6b7`） | §2/§4.6 补状态；R10 补"合并前先 rebase 到最新 master 并重跑 CI" |
| P2-5 | 未覆盖的新面：poly.11 新增 `engine/src/poly/sampler.hpp`（采样 + `logit_bias` #436），`main.cpp` 新增 `#include "sampler.hpp"`；我方层 4（thinking-pressure）在 `main.cpp` 有采样相关改动（探针显示层 4 `main.cpp` 与 poly.11 重叠） | 在 §3.1/R5 附近加一行：核对 KVMem thinking 采样开关（`--[no-]kvmem-sample-thinking`）在 `sampler.hpp` 重构后仍生效，纳入 G2 |
| P2-6 | 工作树有未跟踪产物会污染干净重放：`tests/poly_kvmem_{history,kernel,sessions}_test`（已构建二进制）、`bin/`、`local_config/`、`workers/`、`tmp/` | §4.1 加"在干净 worktree/clean-room 中重放，不复用当前工作树" |

## 4. 无法核实项（需你确认或补测）

| 项 | 状态 |
|---|---|
| §5 book 宿主事实（CUDA 13.4.3、`/mnt/data/project/kvmem-poly11`、RTX 4070 8 GB） | **未核实**：`ssh book`（192.168.1.2:22）连接超时，宿主当前不可达 |
| §5 "qwen4 模型 32.77 GiB" | **与本地不符**：本地 `/mnt/ai/models/Qwen4-35B-A3B` 的 UD-Q4_K_XL 两分片合计 36,239,364,384 B = **33.75 GiB**；`qwen4-35b-a3b-trunk40-q4kxl.gguf` 单文件 22.47 GiB；MTP `Q8_0` 1.87 GiB。需确认 book 上实际用哪个 GGUF |
| §3.1 "其他：`--custom-gguf`" | 在 poly.11 的 `main.cpp`/`engine.hpp` 未找到 `custom_gguf`（`logit_bias` 属实，main.cpp:849）。可能位于 terminal 侧或名称不同 |
| R2 "另有 `LoopDev` ~22.8 MB VRAM" | 未核实（`LoopDev` 结构存在于 qwen4.hpp:191/402，尺寸未验） |
| §8 工作量估算（9–15 人日） | 无法静态核实；P0-2/P0-3/P1-2/P1-4 修订后建议重估（层 1 语义合并、loop 守卫两点落点、CI 决策各需加量） |
| §5 本机 HIP 环境 | 已核实：KFD node1 = gfx1100（simd 168，device 29772，7900 XT）、node2 = gfx1036 iGPU；`/opt/rocm` → `llm-router-new/toolchains/rocm-10.1.0`；`rocminfo` 不可用（不影响结论） |

## 5. 建议的最小修订清单

1. R5：改机制描述（无文本冲突，风险为 q8 判定语义切换），把 `attn_piece` 调用点 codes 传参审计升为 G1 必查。
2. §3.2/§4.2：把 `inkling2.cu` 从层 1 机械合并中拆出为语义子项；补层 3 的 `qwen4.cpp` 冲突、层 4 的依赖（层 1+2）与自身 `main.cpp` 重叠；写明层 3/4 无法靠 3way 产出中间态。
3. §2.2/R2：改为 `open()` 顶部（loop 校验之前）+ `load()` 的 `opt_ = o` 之后两点落点；补 `loopcd_ref`；`loopcd_hidden/loopcd_set` 仅对 qwen4exp 清空（与 Inkling 2 共用）。
4. R3：标注守卫已存在（patched engine.cpp:2786），改为复核+保留；修正 `init_memory` 行号语义（启动期仅 :4622）；补"不经 `open()` 直接 `load()` 的调用方"核对。
5. R4：升为"中"，写明 `widen_stage(bool two_layers)` 签名变更 + `stage_two_` 与我方 `elastic_alloc` 的不变量验证。
6. R11：更正新增 target 清单（仅 `poly_regression_test` + `poly_cpu_x4_test_iq4xs_v2`）；补 `STRATA_BUILD_TESTS=OFF` 事实并给出二选一决策；G1 的"ctest 全绿"区分本地/CI。
7. R6：删除"改 `KvmemOptions` 为指针"与"提 `kPolyEngineAbiRev` 到 3"两个可选项；`check_tu_abi` 验收扩到全部模型 TU。
8. §2/§4.6：更新 PR 事实（#413 已合、#414 落后 master 72 提交）；§4.4 补 exporter 三条契约与 HEAD 判定放宽；§4.3 补改名对历史基准 JSON 的影响；§4.1 补"干净 worktree 重放"。
9. 全文行号加注来源树（poly.11 / patched）。

## 6. 本次审核的复现命令

```bash
# 基线与版本
cd /mnt/ai/llm/kvmem/backends/polystrata
git rev-parse v0.2.20-poly.11^{commit} v0.2.20-poly.10-hotfix^{commit}
git diff --shortstat v0.2.20-poly.10 v0.2.20-poly.11
python3 scripts/prepare-backends.py --backend polystrata --check   # rc=0

# 5 层链重放（逐层 write-tree 与 versions.json after_tree 比对）
git worktree add --detach ../../tmp/audit-chain-replay df2c3ff3
# 逐层：git apply --binary --index <patch> && git write-tree

# 冲突矩阵（逐层独立 --3way）
git worktree add --detach ../../tmp/audit-poly11-apply v0.2.20-poly.11
# 逐层：git apply --3way <patch>；git diff --name-only --diff-filter=U；grep -c '^<<<<<<<' <file>

# R5 事实
grep -c attn_piece backends/patches/polystrata-v0220-poly10-kvmem-engine.patch \
                      backends/patches/polystrata-qwen4-kvmem.patch        # 均为 0
grep -n "compact_position\|codes_read()" backends/polystrata/engine/src/poly/qwen35.cpp

# PR（需代理）
HTTPS_PROXY=http://127.0.0.1:10809 gh pr view 413 --repo kvmem/kvmem --json state,headRefOid
HTTPS_PROXY=http://127.0.0.1:10809 gh pr checks 414 --repo kvmem/kvmem
```
