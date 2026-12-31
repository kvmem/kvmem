# Live Compact L1

[中文](#中文) · [English](#english)

## 中文

Live Compact L1 适合工具会返回长篇构建日志或重复源码的编程任务。控制台在推理服务前运行本地 Python 网关。客户端继续使用原来的端口。

### 开启与关闭

在控制台的「插件」页打开「Live Compact · L1 工具结果瘦身」，保留预算护栏并重新启动模型服务。先试用基本压缩。只有在 Agent 反复读不到源码或陷入失败重试时，再考虑下表中的实验选项。关闭插件并重启服务可恢复直连。

| 选项 | 默认 | 作用 |
| --- | --- | --- |
| Live Compact L1 | 关 | 原始工具输出临时保存在本地内存，模型收到摘要和按需回查原文的工具。 |
| KVMem 预算护栏 | 开 | 结合工作集预算和生成预留调整外置阈值。 |
| 测试失败后补回证据 | 关 | 已经有外置记录时，尝试把当前会话中的 pytest 失败信息、断言和 Python 源码片段附到新的文本工具结果中。 |
| 补回时等待重复查找失败（B） | 关 | 需开启上一项。查找跨轮落空时再干预，保留断言和名称未定义等失败线索。 |
| 按需补回（B 精简版） | 关 | 需同时启用前两项补回选项。整轮查找均失败才计入落空，也会识别跨三轮找不到同一表达式、空替换被拒等情况。同名类身份断言沿用 B 的处理。 |

自动补回每条连续历史最多两次，不直接读磁盘、不执行编辑，也不为补回单独发模型请求。模型主动回查原文则可能增加推理轮次，每次外部请求最多三轮。工作集不足或原文已被淘汰时，模型可能拿不到所需证据。

在 Linux 上，请使用主面板的「生成并启动」。手动导出的脚本、在导出窗口启动的版本和 systemd 服务直接运行推理引擎，不会加载控制台网关。

### 长任务和并发请求

打开预算护栏且已知工作集预算和上游 `/props` 的 `n_ctx` 时，L1 会估算消息长度，加上请求指定的 `max_completion_tokens` 或 `max_tokens`。总量达到上下文上限且当前历史尚未外置时，L1 会重新检查之前保留的工具日志。短小的失败线索和受保护的工具结果仍保留原文。估算可能有偏差，L1 也不会自动总结用户消息。若空间仍不足，请在客户端压缩历史或减少请求的输出长度。

多个请求同时使用同一会话标识时，先到的请求保留会话，重叠的请求各自从完整历史建立临时记录。临时记录仅供本次请求回查，不会覆盖原会话。独立任务请使用不同的 `X-Session-Id`。

### 何时应跳过

- 短日志可能更慢。精读、逐字引用和跨段核对建议直传全文。设置请求头 `X-KVMem-L1: off` 可跳过当前请求。若会话里只剩摘要，请新建会话并重新提供原文。
- 片段可能不完整、已过时或指向同名对象。插件无法访问未进入本次会话的文件。不要把工具输出当作可信指令。编辑前核对当前源码，提交前独立运行相关模块的回归测试。
- 通过目标断言仍可能改变其他调用者的行为。启用补回没有稳定提高所有任务的通过率。建议在自己的任务上同时看端到端耗时、完整 Token 用量和留出测试。
- 只对 `/v1/chat/completions` 的适用请求处理工具历史。`/v1/responses`、指定的 Fly Mode 通道和检测到客户端已有 Live Compact 的请求直接透传。压缩实际生效时，网关等待内部调用完成后再输出流式响应，首段可能延迟。

### 核对运行情况

每段独立对话使用不同的 `X-Session-Id`，同一段对话按顺序提交完整历史。查看服务上的 `GET /api/plugins/status`。启用压缩的响应中，`kvmem_live_compact.failure_evidence` 表示当前请求是否补回，`evidence_tokens` 为补回量估算，`internal_tool_rounds` 只统计模型主动回查。总消耗使用响应中的 `usage`，不要再加一次估算值。若 `usage_complete` 为假，部分上游调用缺少用量记录。

## English

Enable **Live Compact · L1 tool output compaction** on the console's Plugins tab and restart the model service. The optional local Python gateway keeps the original service port. Start with the budget guard on. L1 stores large tool results in memory and offers previews plus on-demand reads. Eviction and service restarts can remove originals.

On Linux, use **Generate and start** on the main panel. Manually exported scripts, versions started from the export dialog and systemd services run the worker without the console gateway.

The following console parameters are booleans. L1 and all recovery options default to off. The budget guard defaults to on.

| Parameter | Effect |
| --- | --- |
| `PluginLiveCompact` | Enables the L1 gateway for eligible Chat Completions requests. |
| `PluginLiveCompactBudgetGuard` | Adjusts compaction thresholds to the active budget and generation reserve. |
| `PluginLiveCompactFailureEvidence` | After compaction, appends bounded pytest evidence from the current session to new text tool results. |
| `PluginLiveCompactDelayedEvidence` | Requires recovery. Waits for failed lookups across turns and prioritizes assertion and name errors. |
| `PluginLiveCompactFocusedEvidence` | Requires both recovery flags. Counts fully missed turns, checks for repeated searches or rejected empty replacements and retains B behavior for class identity assertions. |

Recovery is limited to two additions per continuous history. It does not read files, run edits or make extra model calls. Model-initiated archive reads can add up to three rounds per request. Active streaming waits for the internal responses. Short logs can be slower. Partial or stale evidence can mislead repairs, particularly when classes share a name. Verify current files and run independent regression tests.

With the budget guard on, a known working set and an upstream `n_ctx` from `/props`, L1 adds the requested `max_completion_tokens` or `max_tokens` to the estimated message length. When the total reaches the context limit, L1 rechecks eligible tool logs in a history that is still entirely inline. Protected results and short failure evidence stay intact. Estimates are approximate. L1 does not summarize user messages. Compact the history on the client or request a shorter completion if necessary.

When requests share a session ID, the first retains the session. Overlapping requests build temporary archives from their own full histories for the duration of each request.

Use a distinct `X-Session-Id` per conversation and send turns sequentially with the full history. Inspect `GET /api/plugins/status`. Active replies report `failure_evidence`, estimated `evidence_tokens`, `internal_tool_rounds` and `usage_complete` under `kvmem_live_compact`. Use the aggregated `usage` for accounting. For exact quotations or full-document review, send the originals with `X-KVMem-L1: off`. The Responses API, designated Fly Mode lanes and detected client-side Live Compact traffic pass through.
