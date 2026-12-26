# 聊天题集的三轮评测

`scripts/bench_chat_rounds.py` 用 Python 标准库依次请求本机已运行的 OpenAI 兼容服务。适合答案唯一、可按文本核对的题目。程序不会执行模型生成的代码。创作、3D 场景和其他开放题需要单独设计验收项。

## 准备题集

把下面两行存为 UTF-8 编码的 `cases.jsonl`。每题的 `id` 必须唯一，`expected` 为非空字符串。输入可使用 `prompt` 或一组固定的 `messages`，后者支持 system、user 和 assistant 的文本消息。

```jsonl
{"id":"arithmetic","prompt":"只输出整数。6 乘 7 等于多少？","expected":"42"}
{"id":"route","messages":[{"role":"user","content":"A17 走 NH12 线路，B23 走 LK22 线路。"},{"role":"assistant","content":"收到。"},{"role":"user","content":"只输出 B23 的线路编号。"}],"expected":"LK22"}
```

## 运行

把模型 ID 换成本地服务 `GET /v1/models` 返回的值，按实际部署情况填写其余配置。命令中的 `--engine`、`--quantization`、`--kv`、`--context` 和 `--hardware` 只用于记录测试条件。切换后端或 KV 格式时，请先重配服务并核对启动日志。

```sh
python scripts/bench_chat_rounds.py --base-url http://127.0.0.1:8080/v1 --model local-model --engine polystrata --quantization Q4_K_M --kv q8_0 --context 262144 --hardware "RTX 5080" --cases cases.jsonl --output report.json
```

- 默认 `--rounds 3 --temperature 0 --max-tokens 64 --timeout 180`。超时单位为秒，适用于套接字操作。对长上下文相应增大超时。可选 `--reasoning-effort` 会把指定值传给支持该字段的服务。
- 仅连接 `127.0.0.1`、`localhost` 或 `[::1]` 的 HTTP 服务。每轮按文件顺序发送相同请求，不附加上一题输出，不清空服务端缓存。对比时固定题集哈希、模型版本、软件版本和预热策略，区分冷启动与缓存复用。
- 可选 `--gpu 0` 指定本机 NVIDIA 设备编号或 UUID。程序通过 `nvidia-smi` 采样整卡已用显存，两次采样间等待 0.5 秒。`vram.peak_mib` 包含其他进程，可能漏掉瞬时峰值。未启用或无法采样时为 `null`，采样中断时 `status` 为 `partial`。

## 读取报告

输出文件含配置、题集文件的 SHA-256、显存和以下各项。结果中保留了模型回答，分享之前请核对敏感信息。

| 字段 | 统计方式 |
|---|---|
| `results` | 每次请求记录题号、轮次、耗时（秒）、状态和得分。去掉首尾空白后与标准答案完全一致得 1 分，其他情况得 0 分。正常回答附带服务提供的 `usage`，可据此核对实际输入长度和缓存复用。 |
| `rounds` | 每轮统计得分、用时、得分/分钟和各项比例。 |
| `summary.mean_round_score` | 总得分除以轮数。满分等于题目数。 |
| `summary.score_per_minute` | 总得分乘以 60，再除以从第一轮开始到末轮结束的实际秒数。包含失败请求的耗时。 |
| `accuracy`、`failure_rate`、`refusal_rate` | 分母均为全部尝试次数。分别统计正确、请求失败和明确拒答的比例。正常返回但答错单列为 `wrong`。 |

仅在服务返回非空 `message.refusal` 文本时记为 `refused`，不会根据回答措辞猜测。HTTP 出错、响应结构异常、空答案或因长度上限截断等记为 `failed`。程序继续完成其余题目，若有 `failed` 则写完报告后退出码为 1。
