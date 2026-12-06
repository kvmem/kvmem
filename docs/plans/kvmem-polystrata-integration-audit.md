# KVMem × PolyStrata 当前接入审核（v0.2.20-poly.10 + 5 层补丁）

审核日期：2026-12-06。范围：**只看当前这一版接入本体**（`backends/polystrata` 工作树 = `df2c3ff3` + 5 层补丁），
不评估 poly.11 升级方案。口径：**KVMem 为主**——上游能力与 KVMem 冲突时停用/忽略上游；
不得因上游改动反向修改 KVMem 的语义、账本或既有能力。

所有行号均指**当前打补丁后的工作树**（非 poly.10 上游、也非 poly.11）。

## 1. 接入形态（事实）

- 5 层串行补丁（`backends/versions.json`），基线 `df2c3ff3002c`；`prepare-backends --check` rc=0；
  5 层按序重放 `write-tree` 与 `after_tree` 逐位一致（`7aeddf5d`/`84a8a852`/`f554d16c`/`7fe37705`/`bff28457`）。
- 覆盖 4 个 arch：`qwen35moe`/`gemma4`/`inkling2(_loop)`/`qwen4exp`；4 个 `init_memory()` 实现
  （qwen35.cpp:539、qwen4.cpp:883、inkling2.cpp:2101、gemma4.cpp:484）；engine.cpp 内约 68 处 `memory`/`memory_` 引用。
- `Engine::load()` 的关键顺序：
  `opt_=o`(4371) → `memory.normalize()`(4373) → `kv_grow=false`(4377-4379) → `memory.validate()`(4408)
  → **`alloc()`(4619) → `init_memory()`(4622)** → `fill_expert_cache()`/`fill_expert_card()`/`trim_stage()`/`ensure_stage()`(4625-4633)。
- **KVMem 不分配 KV 张量**：`init_memory()` 把上游已分配的 `b.keys/b.vals/b.k_codes/b.k_scales/b.v_codes/b.v_scales`
  收集为 `KvmemPlane` 后 `rebind()`/构造 `KvmemMemory`（qwen35.cpp:541-546）。KVMem 掌握的是**行数上限**：
  `cache_capacity() = budget + reserve`（engine.hpp:287，非 KVMem 时为 `max_context`，:290），
  被用于 1343/1960/2179/3896/4669/5091/9405 裁剪上游映射与缓冲尺寸。

## 2. KVMem 已掌握的控制点（正向，勿退让）

| 控制点 | 锚点 |
|---|---|
| KV 行数上限 = `budget+reserve` | engine.hpp:287；engine.cpp:1343、1960、2179、3896、4669、5091、9405 |
| 注意力 score 缓冲按 capacity 定尺 | qwen35.cpp:335（`chunk_*n_head_*cache_capacity()`） |
| 位置压缩覆盖逻辑位置 | `compact_position()`：qwen35.cpp:1129/1748、qwen4.cpp:1582/1624/2298、2452、2546 |
| Inkling 逻辑距离（Tier-2 page_starts） | `logical_distance()`（patch1，inkling2.cu score 内核） |
| 弹性 decode 参与判定 | engine.cpp:5073（`elastic_decode |= memory.budget && memory.mtp && …`） |
| 预填/驻留布局收窄 | engine.cpp:5181-5192（HIP/Metal 直接关 `two_scratch_`；CUDA 按 `sessions==1`/`mtp` 收窄） |
| 启动互斥守卫 | engine.cpp:2784-2812（arch/basinkv/kv_resident/qwen4 外部 draft/Inkling 平台与 KV 格式/layer_split/q4_0）、4374、4444、2936 |
| 入口侧守卫与配置覆盖 | main.cpp:3390-3398（拒绝 `--batch-mtp`、`lookup`/`dump`；**把上游 `checkpoints/park_slots/park_mib` 归零**） |
| 会话内存所有权 | `move_memory_seq()`(2131)、`take_bound()`、`sequence_memory()`、`memory_ksums_` 按 `bound_` 切片 |
| 模型自猜块策略被 KVMem 接管 | engine.cpp:4616（`block_guess_ = (… || own_blocks()) && window>1`） |
| 前端/控制台契约 | 层 2/4/5：`/props` auto keep、monitor、live prefill、GeneratedHistory、binary token IPC、thinking 采样不被强制 greedy、GPU elastic vision、pressure 保护活动 query 与尾部块 |

## 3. 上游仍能约束 / 挤压 KVMem 的地方（问题清单）

### A1（高）显存准入顺序：KVMem 定额之后，上游仍继续吃显存

`init_memory()`(4622) 之后仍执行 `fill_expert_cache()`、`fill_expert_card()`、`trim_stage()`、`ensure_stage()`(4625-4633)。
准入区 engine.cpp:3170-3900（`fill_expert_cache` 3167、`mind_card_vram` 3589、`shrink_cache` 2306、`freeze_experts_` 3869/4484/5498）
对 `memory`/`memory.budget` **零引用**（唯一命中 3609 是无关的 `gpu_local_memory_budget`）。
`reserve_mib_`(3176)、`pool_on_`(4556)、`stage_bytes_`/`widen_stage`(3791)、elastic headroom(`held_is_budget`) 都不扣 KVMem 的 `budget+reserve`。

→ 结论：**KVMem 的账本目前不是权威**。上游可以在 KVMem 定额之后继续扩专家缓存/staging/弹性工作区，
直到显存紧张；届时失败会落在 KVMem 的后续分配或上游 OOM 上，而不是被 KVMem 预算拦住。

### A2（高）KV 张量归属在上游，`kv_grow` 在三种情况下保持开启

4377-4379：仅当 `!vram_pool && !elastic_experts && STRATA_KVMEM_LAZY_KV!=1` 时才 `kv_grow=false`；
`pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow`(4556)。
→ `vram_pool`、`elastic_experts`、`STRATA_KVMEM_LAZY_KV=1` 任一成立，上游的 KV 增长/池化策略就在 KVMem 下继续生效。

### A3（中）KVMem 自用缓冲不在 `budget+reserve` 内

`init_memory()` 里的 stats/feedback/window staging（qwen35.cpp:557-580 等）、`PageSoftmaxCuda`(kvmem.cpp:177)
全部走上游 `dmalloc/hmalloc`。所谓"启动即定额预算"**不包含 KVMem 自身的元数据与评分缓冲**。

### A4（中）q8 判定权在上游全局选项，不在 KVMem 每 plane 状态

`codes_read()` 只读 `opt_.kv_format`（qwen35.hpp:143、qwen4.hpp:198）；`attn`/`attn_stream`/`attn_piece` 用它决定 q8，
而 codes 来自 KVMem 管理的 `B.k_codes/B.k_scales/B.v_codes/B.v_scales`（qwen35.cpp:1803-1806）。
→ KVMem 恢复/压缩某 plane 后若格式与全局选项不一致，判定仍按上游选项走。

### A5（高，缺陷）KVMem Inkling 2 在任何非 Windows 构建上不可达

```cpp
// engine.cpp:2792-2795
if (o.memory.budget && kvmem_inkling) {
#if !defined(_WIN32)
        throw std::runtime_error("KVMem Inkling 2 requires Windows CUDA or HIP");
#endif
#if defined(STRATA_USE_HIP)          // 2796：Linux HIP 永远到不了这里
        if (o.kv_format != kFp16 && != kQ8_0) throw "KVMem Inkling 2 on HIP requires FP16 or Q8_0 KV";
```

- 报错文案自称支持 HIP，但条件是 `!defined(_WIN32)` → **Linux HIP（gfx1100/gfx1201）必然抛错**，2796 的 HIP 分支是死代码。
- 与 `docs/multi-backend.md:202`（"AMD HIP 支持 FP16/Q8_0 KV"）和 versions.json 层 1 描述矛盾。
- CI `polystrata-hip-build-linux` 只 build 不 run（"Do not execute HIP binaries without an AMD GPU"），所以从未暴露。
- 影响：KVMem 4 个 arch 中，Inkling 2 在 Linux 上完全没有可用入口；G3 若在 book（Linux CUDA）做 inkling2 冒烟会直接失败。

### A6（中）KVMem + elastic 是既有能力，不是待关项

`engine/tools/poly_elastic_test.cpp:161-162` 同时设 `o.elastic_experts=true` 与 `o.memory.budget=512; reserve=128; host_mib=1024`，
:234 断言 `e->memory().visible_tokens() <= budget+reserve`（"physical KV budget exceeded"）。
→ 当前接入**有意**支持 KVMem+elastic 并以 KVMem 物理 KV 预算为准。
任何"因为上游 elastic/stage_next 变了，所以在 KVMem 下关掉 elastic"的做法，都是**用上游变化削 KVMem 的既有能力**；
KVMem-first 的对应做法是让 KVMem 账本成为权威、保留组合（必要时钳制上游 staging，而不是关 KVMem 侧能力）。

### A7（中）宏门控把 KVMem 降为"可选附加项"

KVMem 的 `Options::memory`、Engine 的 `memory_*` 字段与全部 `memory_*` 虚函数都在 `#ifdef STRATA_KVMEM` 内
（engine.hpp:557-580 等）；带宏的只有 `strata-poly` 与 4 个资格 target。
→ `sizeof(Options)/sizeof(Engine)` 随 target 变化；上游一旦引入跨 TU ABI 校验，KVMem 的布局就受上游规则约束。

### A8（低）默认实现与文案仍停在单 arch 时代

`engine.hpp:560`：`virtual void init_memory() { throw std::runtime_error("KVMem currently requires qwen35moe"); }`
——arch 门（2784）已放行 4 个 arch，基类默认实现与文案未同步。

### A9（中，前瞻）KVMem 的 host/SSD 层不在任何上游 RAM 预算里

KVMem 在 kvmem.cpp:29-30 分配 `HostKvStorage(host_mib<<20)` + `SpillFile(disk_mib<<20)`；
poly.10 工作树内**没有** `host_ram_available()`/`pending_cold_expert_ram_bytes()`/`should_warm_ple_table()`（这些是 poly.11 新增）。
→ 一旦上游引入 RAM 准入，它不知道 KVMem 已占的 host/SSD。KVMem-first：KVMem 先占，上游可用量 = `avail − host_mib − spill 工作集`。

### A10（低）守卫只在 `open()`，运行期重入与旁路

`take_bound()`(2067)、`move_memory_seq()`(2159) 会再次 `init_memory()`；守卫位于 `Engine::open()`(2784-2812)，
不经 `open()` 直接 `load()` 的调用方（测试/工具）可绕过全部 KVMem 守卫。

## 4. 建议的加固顺序（KVMem-first）

| # | 动作 | 代价 |
|---|---|---|
| 1 | **账本前置**：KVMem 在 `alloc()` 之前声明 `budget+reserve`；`reserve_mib_`/pool/stage/elastic headroom 一律以 `VRAM − (budget+reserve)` 计算；`fill_expert_cache/trim_stage/ensure_stage` 不得压缩 KVMem 已映射 KV | 中（改准入顺序 + 全量回归） |
| 2 | **KV 归属收紧**：`kv_grow=false` 在 KVMem 下无条件（或仅在 KVMem 显式授权时开），`pool_on_` 在 KVMem 下不成立 | 中 |
| 3 | **修 A5 守卫**：`#if !defined(_WIN32) && !defined(STRATA_USE_HIP)`；补 Linux HIP（gfx1100）Inkling KVMem 实测 | 小 + 一次 E2E |
| 4 | **q8 判定改为 plane 权威**：用 `B.k_codes != nullptr`（或显式传 `Kvq8`），不再依赖 `codes_read()` | 小（与上游演进方向一致） |
| 5 | **KVMem 自用缓冲入账**：stats/feedback/staging/PageSoftmax 计入 KVMem 预算或单列 `kvmem_aux` 并纳入 VRAM/HostMiB 账本 | 中 |
| 6 | **同类方案结构性隔离**：BasinKV / loop / elastic 在 KVMem 构建里用编译期或断言级隔离，不只靠选项校验（避免守卫被绕过后静默错） | 小-中 |
| 7 | **ABI 权威化**：在补丁内把 `kPolyEngineAbiRev` +1，使未打补丁/未带宏对象必然失配 | 小 |
| 8 | **保留 KVMem+elastic**：以 KVMem 账本为准；若上游 staging 与 KVMem 冲突，钳制 staging 而不是关 elastic | 中 |

## 5. 对 poly.11 计划与我上一份审核的修正

1. 计划 §2.2 裁决 3「弹性预算不启用」需要**重新裁决**：现状是既有能力且有测试（`poly_elastic_test`），
   按 KVMem-first 口径应改为"KVMem 账本优先 + 保留组合"；若仍决定关闭，必须记为**能力回退**并同步改 `poly_elastic_test`（其 :234 断言会失去场景）。
2. 我上一份审核 P1-5 建议「删除把 `kPolyEngineAbiRev` 提到 3 的可选项」——在 KVMem-first 口径下**改为保留**（作为 KVMem ABI 权威化手段，见本报告加固 #7）。
3. 上一份审核 P0-2（`inkling2.cu` 内核级双分支）与本报告 A5 叠加：**Inkling 2 是当前接入最薄弱的一环**（守卫缺陷 + 内核级语义重叠）。
4. 计划 R7（PLE warmer / host RAM）从「记录 RSS 与首 token」升级为「KVMem host/SSD 先占，上游可用量扣减」（本报告 A9）。

## 6. 未核实 / 需实测

- Linux HIP 上 Inkling KVMem 是否曾通过其他入口跑通（按 2792-2795 的条件应为不可能，需确认无旁路）。
- `poly_elastic_test` 在 KVMem+elastic 下的完整断言覆盖（本次只核到 :234 一条）。
- KVMem 自用缓冲（stats/feedback/staging/PageSoftmax）的实际显存占比，需跑一次账本实测。
- `docs/BACKENDS.md`（层 1 修改）对 KVMem 账本/预算的描述是否与当前代码一致。
- A1/A2 的实际风险幅度需实测：`vram_pool`、`elastic_experts`、`STRATA_KVMEM_LAZY_KV=1` 三种组合下的 VRAM 峰值与 KVMem 预算余量。
