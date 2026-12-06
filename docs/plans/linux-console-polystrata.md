# 方案：Linux 控制台启动 PolyStrata

日期：2026-12-05　状态：已实施（2026-12-06 按方案 A 落地，代码见 PR #419；本文件保留为设计记录）

## 1. 目标

让 `START-HERE-CN.sh` / `scripts/linux/start-ui.sh` 启动的本地控制台像 llama.cpp、NInfer 一样选择并启动 PolyStrata：填模型、显存预算、KV 格式等参数后生成启动计划、探活、监控、停止，全程不依赖 Windows launcher。

范围（第一版）：
- 单卡 AMD（HIP，gfx1100 本机 7900 XT / gfx1036 iGPU），GGUF 模型（qwen35moe / gemma4 / flint / lfm2moe），KVMem 各档预算、q8_0/f16/int8/int8k KV、MTP 1..3、batch 1..8、history reuse、disk tier。
- 不含 Windows 专属打包路径；不新增 Python 依赖。
- Vision 放第二版（需要额外构建 `strata-vision`）。

## 2. 现状审计（为什么现在不可用）

1. `scripts/local-console.py:171` Linux 白名单写死：
   `self.backends = [name for name in manifest['backends'] if name in ('ninfer','llamacpp','radiance')]`
   `polystrata` 永远不进入可用列表，UI（`ui/monitor/launcher.js:795`）对所有不可用后端追加「未安装」。
2. `scripts/launcher/plan.py:175`：
   `if backend == 'polystrata': raise ValueError('Portable PolyStrata plan generation is not available yet; use the Windows launcher')`
   Linux 完全没有生成 PolyStrata 启动计划的实现。
3. 控制台探测能力时用 `result['argv'][0]`（`local-console.py:377/426/812/1034`）。PolyStrata 的 argv[0] 将来是 python，`python3 --kvmem-capabilities` 必然失败，需要把「启动程序」与「能力探测程序」分开。

已具备、可直接复用的部件（这是本方案的关键）：
- **KVMem 适配器**：`tools/polystrata/server.py`（302 行）。输入 `--source <PolyStrata 树> --worker <strata-poly> --model <gguf> --gpu <n>` 及控制台参数，生成 `strata.json` 配置，`--dry-run` 打印完整 config JSON；非 dry-run 时以 `--engine strata --config ... --host --port` 启动 `serve/server.py`。HIP 路径已实现：`--backend hip --gpu <ordinal>`（第 48-49、165-170、208-219、2985-3007 行）。
- **HTTP 前端**：`backends/polystrata/serve/server.py` 已有 `/health`、`/props`（含 `props.kvmem`+`execution`）、`/slots`、`/metrics`、`/api/monitor/snapshot`（`serve/kvmem_monitor.py` 输出 `schema_version=1, backend='polystrata'`），正是控制台监控所需；`HIP_VISIBLE_DEVICES` 由前端按 KFD 顺序写入环境。
- **能力探针**：`workers/polystrata/strata-poly --kvmem-capabilities` 已输出合规模块（schema_version 1、backend polystrata、query_scoring_revision 2、独立 graph LRFU、签名 LRFU hits），满足 `launcher/worker.py:probe_worker` 的契约。
- **参数规范化**：`scripts/launcher/config.py:normalize` 已完整支持 polystrata（BlockTokens 32/64、KvType f16/q8_0/int8/int8k、单 GPU、MTP 强制 adaptive、禁用 StageLayers/TensorParallel/KvTypeK/V 等），控制台表单校验不用重写。
- **token 对齐/评分**：`plan.py:token_settings`、`scoring_args`、`scoring_settings` 已有 polystrata 分支语义；`local-console` 的 scoring 观察可沿用（适配器把 `KVMEM_SCORING/KVMEM_LIMITS/KVMEM_BLOCKS` 转发行）。
- **Windows 参考实现**：`scripts/windows/start-polystrata.ps1`（124 行）是适配器参数的事实标准；本方案把它 1:1 移植进 `plan.py`。

## 3. 方案选型

**推荐 A：在 `plan.py` 中新增 polystrata 分支，启动 `python tools/polystrata/server.py ...`。**
与 Windows 走同一适配器、同一前端、同一监控数据，控制台只多认一种 argv。

否决：
- B 在 `strata-poly` 内直接实现 OpenAI HTTP：等于重写 `serve/server.py`（8k 行，含会话、工具、MTP、图片、监控），维护两份分叉。
- C 直接驱动 line-protocol：控制台需要 HTTP（/health、/props、快照），还得自建协议桥，等于重写适配器。

## 4. 设计

### 4.1 plan.py：`build_polystrata_plan`（新函数，约 120–160 行）

输入解析顺序：
1. `Worker`：默认 `root/workers/polystrata/strata-poly`（探测目标，不存在则报错）。
2. `PolystrataSource`：默认 `root/backends/polystrata`；要求含 `serve/server.py`、`serve/kvmem.py`。
3. `Python`：默认 `sys.executable`（控制台进程的 python3，已含 psutil；打包环境用 `KVMEM_PYTHON`）。
4. `Model`：`.gguf`；`MtpDrafts>0` 且 Gemma 时要求 `DraftModel`。

GPU：控制台给的是 `GPU-<uuid>`（`scripts/console_hardware.py` 的 rocminfo 顺序）。plan 内做 UUID→HIP ordinal 映射（新增纯函数，读 `/sys/class/kfd/kfd/topology/nodes/*/properties` 与 `/sys/class/drm/card*/device/unique_id`，回退 rocminfo 顺序），输出：
- `--backend hip --gpu <ordinal>`；
- 环境不放 `HIP_VISIBLE_DEVICES`（由前端按 ordinal 设置），也不放 `CUDA_VISIBLE_DEVICES`。

argv 模板：
```
[Python, tools/polystrata/server.py,
 --source <tree> --worker <strata-poly> --model <gguf> --gpu <ordinal>
 --backend hip
 --kvmem-block-tokens <BlockTokens>
 --thinking-mode <default|on|off> [--thinking-budget N] [--reasoning-effort <none|low|medium|high>]
 (--preserve-thinking|--no-preserve-thinking)
 [--tokenizer DIR]
 --host <ListenHost> --port <Port> --context <Context> --budget <Budget> --reserve <Reserve>
 --host-mib <HostMiB> --prefill <Prefill> --max-tokens <MaxTokens> --vram-reserve-mib <VramReserveMiB>
 --sink <SinkTokens> --recent <RecentTokens> --retained-sessions <RetainedSessions> --concurrency <Concurrency>
 [--model-alias <ModelAlias>] [--chat-template-file <file>]
 [--disk-path <dir> --disk-mib <MiB>]
 --kv-type <KvType> --mtp-drafts <1..3> [--draft-model <gguf>]
 --query-scorer ... --score-agg ... (--lrfu|--no-lrfu) --lrfu-lambda ... --lrfu-top-frac ...
 --graph-alpha ... --query-max-tokens ... --replay-max-tokens ...
 [--vision-worker ... --mmproj ... --vision-tokens ... --vision-device cpu|gpu]   # 第二版
 [-- <WorkerArgs>]]
```
翻译规则（照抄 `start-polystrata.ps1`）：
- `ReasoningEffort=xhigh → high`（适配器只收 none..high）。
- `ThinkingMode=on 且未设 effort` 时，适配器默认 medium；`off` 强制 none（保持一致）。
- 评分 flags：`--kvmem-query-scorer→--query-scorer`、`--kvmem-score-agg→--score-agg`、`--kvmem-lrfu→--lrfu`、`--no-kvmem-lrfu→--no-lrfu`、其余 `--kvmem-X→--X`；`--kvmem-query-replay-max-tokens→--replay-max-tokens`。
- 禁止项（由 `normalize` 先拦）：StageLayers/TensorParallel/TensorSplit/FastPrefill/Ngram*/DeviceProfile/KvTypeK/V/AdaptiveMtp/LogLevel/Vision(第一版)。
- `WorkerArgs` 原样追加在 `--` 之后（适配器拒绝覆盖受管 flags）。

环境：
- `ApiKey` → `STRATA_API_KEY`（前端非环回监听时强制需要；export/systemd 也带上）。
- 其余交给前端（`STRATA_FATTN/STRATA_FDEC` 由适配器 dry-run 回填值）。
- Linux 不需要 `LD_LIBRARY_PATH` 指向 workers（前端进程仅用 python），但保留 `Worker` 同目录的 `LD_LIBRARY_PATH` 也无害；实现时沿用现有逻辑即可。

返回计划对象：在现有字段上追加
- `worker_probe`: `<strata-poly 绝对路径>`（控制台探测用）
- `frontend`: `tools/polystrata/server.py`
- `resolved_scoring` 继续从 argv 推导（适配器默认值与 `scoring_settings` 对齐：page-softmax/mean/0.2/512/2048）。

### 4.2 local-console.py（约 30–40 行）

1. 白名单加入 `polystrata`（第 171 行）。`worker_defaults` 已有 `workers/polystrata/strata-poly` 候选，无需改。
2. 探测改用计划给出的探测程序：
   ```python
   probe = plan.get('worker_probe', plan['argv'][0])
   result['worker'] = self.worker_capabilities(probe, params['Backend'], result.get('environment'))
   ```
   影响 4 处（375/426/812/1034 附近），统一走 helper。
3. 错误文案：`plan.py` 不再抛「Portable … not available」；若 `PolystrataSource`/`Python` 缺失，给出可操作提示（填「PolyStrata 源码目录」/「Python 解释器」）。
4. 启动/停止/日志沿用现有进程管理：pid、日志文件即前端 stdout（含转发的 `KVMEM_*` 行）。
5. systemd 导出：argv 与 `STRATA_API_KEY` 已包含；校验导出脚本字段哈希。

### 4.3 UI（ui/monitor/launcher.js，约 20–30 行）

- 下拉项由 `info.backends` 驱动，白名单打开后自动可用；把 disabled 追加的「未安装」改为「不支持/需完整包」（避免再误导）。
- PolyStrata 只允许单选 GPU：`Gpu` 选择器在该后端下禁用多选（后端本身只支持单卡）。
- 第一版隐藏/禁用 Vision 与 Ngram、StageLayers、TensorParallel 等字段（normalize 已会拒绝，需 UI 不展示死路）。
- 「后端程序」字段提示为 `strata-poly` 路径（探测用）；新增只读提示：适配器与 PolyStrata 源码位置来自 `tools/polystrata/server.py` 与 `backends/polystrata`。
- 启动模板：现有 `polystrata-default` 模板可保留（DraftTokens=2、q8_0、elastic WorkerArgs）。

### 4.4 适配器/前端（预期零改动）

需要只验证、不改变的契约：
- `--dry-run` 输出字段（exe/args/env/tokenizer 准备方式/kvmem_default_max_tokens/preserve_thinking/kvmem_vram_reserve_mib）与 `plan.py` 的期望一致。
- `/health`、`/props.kvmem`、`/api/monitor/snapshot`、`/slots` 在真机可用。
- `--kvmem-capabilities` 不带 GPU 时可用（已验证）。

## 5. 参数映射表（控制台 → 适配器）

| 控制台 | 适配器 |
|---|---|
| Context / Budget / Reserve | `--context / --budget / --reserve` |
| HostMiB / Prefill / MaxTokens | `--host-mib / --prefill / --max-tokens`（MaxTokens=0 → 传 0，表示不限） |
| VramReserveMiB | `--vram-reserve-mib`（256..65536） |
| SinkTokens / RecentTokens | `--sink / --recent`（32/64 对齐，合计 ≤ Budget） |
| RetainedSessions / Concurrency | `--retained-sessions / --concurrency`（>1 需 history reuse，前端默认开） |
| BlockTokens | `--kvmem-block-tokens`（32 或 64，启动固定） |
| KvType | `--kv-type`（f16/q8_0/int8/int8k） |
| MtpDrafts/DraftTokens + DraftPolicy | `--mtp-drafts`（0..3；>0 即自适应 MTP）+ `--draft-model` |
| ModelAlias / ChatTemplateFile | `--model-alias` / `--chat-template-file` |
| DiskPath / DiskMiB | `--disk-path` / `--disk-mib`（必须成对） |
| ThinkingMode / ThinkingBudget / ReasoningEffort / PreserveThinking | `--thinking-mode / --thinking-budget / --reasoning-effort / --preserve-thinking|--no-preserve-thinking` |
| QueryScorer / ScoreAggregation / Lrfu / lambda / top-frac / GraphAlpha / QueryMaxTokens / ReplayMaxTokens | `--query-scorer / --score-agg / --lrfu|--no-lrfu / --lrfu-lambda / --lrfu-top-frac / --graph-alpha / --query-max-tokens / --replay-max-tokens` |
| WorkerArgs | `-- ...`（适配器拒绝受管 flags） |
| ApiKey | 环境 `STRATA_API_KEY` |

适配器自身校验（plan 生成后仍会执行，覆盖最终边界）：Budget/Reserve 是 BlockTokens 整数倍；`Budget+Reserve ≤ Context`；`Prefill ≤ Reserve`；`Sink+Recent ≤ Budget`；HostMiB ≤ 2^24；Port 1..65535；MTP 0..3；单卡；非环回 host 需 API key。

## 6. 改动清单

| 文件 | 内容 | 预估 |
|---|---|---|
| `scripts/launcher/plan.py` | `build_polystrata_plan`；UUID→HIP ordinal 映射；`_speculative` 支持 polystrata（上限 3，adaptive 固定）；计划对象加 `worker_probe`/`frontend`；去掉 raise | +150~200 行 |
| `scripts/local-console.py` | 白名单加 polystrata；4 处探测改走 `worker_probe`；错误文案 | +30~40 行 |
| `ui/monitor/launcher.js` | 文案、「未安装」修正、poly 单 GPU、隐藏不适用字段 | +20~30 行 |
| `tests/test_launcher_plan.py` | Linux/HIP polystrata 用例：argv 精确比对、ordinal 映射（合成 KFD/drm fixture）、非法组合拒绝、WorkerArgs 透传、dry-run 一致性 | +150~220 行 |
| `tools/polystrata/test_backend_launch.py` | 增加 hip dry-run 用例（不依赖 pwsh 的部分拆成纯 Python 断言） | +80~120 行 |
| `tests/test_console_*` | 新增 polystrata 计划→探测→启动门用例（fake worker/frontend） | +120~180 行 |
| `docs/unified-console.md`、`docs/linux-launcher.md`、`docs/rocm.md` | 支持矩阵更新：Linux 控制台支持 PolyStrata（HIP、单卡、无 Vision v1）；构建/部署说明 | 文案 |

不改：`tools/polystrata/server.py`、`backends/polystrata/serve/*`（除发现缺口）；不改 Windows 路径。

## 7. 验证计划

G0 静态：
- `python -m pytest tests/test_launcher_plan.py tests/test_launcher_export.py tests/test_launcher_package.py -q`
- `python -m pytest tests/test_console_logs.py tests/test_console_hardware.py -q`
- `python tools/polystrata/test_backend_launch.py`（Linux 部分）

G1 计划生成 + 适配器 dry-run（无 GPU 加载）：
- 用真实 `workers/polystrata/strata-poly`、Geforce… -> ordinal fixture，生成 plan；
- 执行 `python tools/polystrata/server.py ... --dry-run`，断言 JSON 中 `exe/args/env/model_name/kvmem_vram_reserve_mib` 与 plan 一致；MTP=0 时 `--no-draft`、`--window 1`。

G2 能力探测与控制台路由：
- `CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 strata-poly --kvmem-capabilities` → 通过 `probe_worker` 契约；
- 起控制台（不启动引擎），`/api/launcher/plan` 以 Backend=polystrata 返回 200；UI 下拉无「未安装」。

G3 E2E（需要 GPU 空闲；目前用户的 Strata qwen4-35b 占着 20 GB，需先停）：
1. `START-HERE-CN.sh` → 选 qwen35moe/flint GGUF、q8_0、Budget 4096、MTP 2、batch 1；
2. 启动后检查：`/health` 200；`/props` 含 `kvmem.enabled=true`；`/api/monitor/snapshot` `backend='polystrata'`；
3. 发一条 chat completion（流式+非流式各一次）；
4. 召回门：固定探针 3/3（与 `feedback-kvmem-benchmark-protocol` 一致，多轮重复 3 次，取稳定胜利）；
5. 停止：进程组退出、VRAM 回到启动前 ±50 MiB、无残留 python/strata-poly；
6. 重复启动/停止 3 次，显存持平。

G4 回归：
- llamacpp 计划与启动 argv 与改动前逐字节相同（golden diff）；
- ninfer 只跑计划生成与探测（无 NInfer worker 时不启动）；
- `bash scripts/linux/start-ui.sh --check` 仍通过。

## 8. 风险与缓解

| 风险 | 影响 | 缓解 |
|---|---|---|
| 适配器对 HIP 标注 EXPERIMENTAL（打印 `KVMEM_EXPERIMENTAL`） | 结果不可信 | G3 真机多轮 + 召回门；不通过就阻断发布 |
| UUID→HIP ordinal 映射错位（iGPU 在前时） | 上错卡/OOM | 新映射函数单测（合成 fixture）+ 真机用 `HIP_VISIBLE_DEVICES` 实测两次启动比对 UUID |
| tokenizer 自动导出可能依赖模型包缓存 | 首次启动失败 | G1 dry-run + G3 首次启动观察导出日志；必要时暴露 `Tokenizer` 参数（已有字段） |
| Vision 在 Linux 未构建 `strata-vision` | 图片请求不可用 | v1 禁用 Vision；v2 增加构建 target 与测试 |
| GPU 被现有 Strata 引擎占用 | 无法 E2E | 需用户给出停引擎窗口；控制台自身不抢占 |
| 日志仅转发 3 条 `KVMEM_*` | 排障信息少 | 保持与 Windows 一致；需要时 `--log` 暴露 native 日志路径（后续） |
| 打包布局（backends/polystrata 是否随包） | 部署缺前端 | 文档明确包内需 `backends/polystrata`、`workers/polystrata/strata-poly`、python3+psutil |
| 控制台 `/stats` 路由对 poly 无端点 | 监控缺项 | 监控对 poly 只读 snapshot/props（`monitor.js` 已如此），无需改 |

回滚：全部改动集中在 3 个文件 + 测试；不改前端/适配器。出问题移除白名单项即回到现状（polystrata 再次显示不可用），无数据迁移。

## 9. 里程碑与工作量

| 里程碑 | 内容 | 估算 |
|---|---|---|
| M1 | plan.py 分支 + 映射 + 单测（G0/G1） | 0.5 天 |
| M2 | local-console 白名单/探测 + 控制台路由测试（G2） | 0.3 天 |
| M3 | UI 文案/字段收敛 + 文档 | 0.3 天 |
| M4 | E2E（G3/G4，含 GPU 窗口与多轮召回） | 0.5 天 + GPU 窗口 |

## 10. 待确认

1. GPU 窗口：E2E 需停掉当前 Strata 引擎（qwen4-35b，约占 20 GB），什么时间可以？
2. Vision 是否纳入第一版（需新增 `strata-vision` HIP 构建与 mmproj 资产）？
3. 打包形态：Linux 分发是否包含 `backends/polystrata` 源码树（适配器与 tokenizer 导出需要），或改为预生成 `strata.json` + 自带 tokenizer 目录？
4. 控制台「后端程序」字段是否直接改成选择 `strata-poly` + 只读显示适配器路径，还是保留可覆盖两者（推荐后者，便于调试）。
