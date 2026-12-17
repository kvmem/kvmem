# PolyStrata Qwen4 单轮长文的 Query 提取

在戴尔 RTX 3090 上，以一条含 345,004 个 token 的聊天请求测试 20 个验证码的有序枚举。32K 历史预算、16K 生成预留下，关闭思考和开启 `xhigh` 都按顺序答对了 20 个。两种设置的旧前端分别答对 3 个和 6 个。

[逐次结果和输入生成参数](polystrata-single-turn-query-3090-20261216.json)包含提示哈希、原始回答、Query 范围、各层覆盖统计和运行配置。[早期专项](polystrata-layerwise-qwen4-20261215-needles.md)使用不同的机器、权重和打分器。这次保留其 A 组的码表、位置和任务，重建了重复正文，正文哈希有变化。只在本次配对实验内计算变化。

## 同一条用户消息的前后对照

每行都用同一个 CUDA worker 和相同的完整提示 token。新旧前端分别冷启动，通过 `/v1/chat/completions` 接收一条普通用户消息，未传 `kvmem_query`，无历史复用。按最终回答中完整的、不重复的正确验证码计数。原文顺序另行检查。

| 历史预算 / 生成预留 | 思考 | 修改前 | 自动提取 | 自动提取后 20 个码顺序全对 | 选页时从 Host 补回的页数，逐层求和 |
| --- | --- | ---: | ---: | --- | ---: |
| 32K / 16K | off | 3/20 | 20/20 | 是 | 7,238 |
| 32K / 16K | xhigh | 6/20¹ | 20/20 | 是 | 7,036 |
| 16K / 2K | off | 0/20 | 4/20 | 否 | 2,070 |
| 16K / 2K | xhigh | 0/20 | 4/20 | 否 | 2,076 |

¹ 两组都允许最多 8,192 个输出 token。前端为最终回答保留空间，思考上限为 6,144。旧前端 32K 的 `xhigh` 触及上限，分两次前向才得到最终回答。新前端本次自然结束。所有组最终都收到 `stop`。该行体现包含思考收尾的端到端差异。关闭思考的一行排除了这个因素。

旧前端把整条用户消息作为 Query。起点向下对齐到第 0 页，四次都是 `mode=prefill`，逐层 Query 打分次数为 0，未从 Host 召回冷页。新前端在 `off` 下选取 `[344978, 344997)`，在 `xhigh` 下选取 `[344979, 344998)`。两者对齐到 344960，连同模板尾部共投影 44 行。10 层各自只用 19 个问题 token 打分一次，均记录 `mode=current_q`、`probe=0`、`replay=0`。

预填充继续累计原生索引分数。新前端在 32K 档有 19 次预填充收缩，16K 档有 171 次。两档的页长和常驻首尾区也不同，不能把档位间的差距全部归因于预算。16K 档两次都在全部 200 个“验证码与层”组合中看到了完整验证码，统计口径是同层 19 行真实问题的 QSA 索引并集。并集覆盖不能证明单行关注了完整验证码，也不能保证模型会按序输出。小预算漏答仍需独立定位。

## 与 kvmem-vllm 的关系

- 参考版本为 `c452f9f3`。普通聊天的 `src/vllm_kvmem/apps/webui/chat.py::_query_begin` 在完整提示中定位最后一条用户消息，保留跨边界 token。`scripts/ruler_protocol.py::public_query` 用题干中公开的末尾提问定位基准问题。普通聊天没有通用的正文与任务语义切分器。
- 移植 `src/vllm_kvmem/apps/compaction_spans.py::turn_query.fit` 的窗口和对齐规则。PolyStrata 使用 worker 报告的真实页长、最大投影行数，把模板末尾计入上限，并给常驻页和后续滚动留出空间。用相同的 256-token 对齐值和等效窗口直接对照 vLLM，5 个上限、3 种模板尾长和 256 个页内偏移共 3,840 组一致。对真实的 32 和 64 token 页长，另以 8,000 组配置枚举可用页，自动起点和无可用页时的回退均符合投影与常驻页限制。
- 新增部分是超长首轮纯文本的尾部任务识别。只在一个可投影窗口中搜索末段任务标签、最后一行问句或末段正文。无法识别时使用有界尾段。只更新元数据，保留所有原始 token 和原始位置。显式范围优先。问题在开头或跨多个段落的消息可能定位不准。原生 token 协议仍由调用方提供 Query。
- [接入说明](../polystrata-integration.md#single-turn-document-questions)记录适用范围和回退条件。此改动不要求运行时安装 kvmem-vllm，工具执行间隙重选仍默认关闭。

## 额外验证

增加强制收尾保护后，对 32K / 16K 的两种思考模式分别再冷启动测试一次。两次都仍然按原文顺序答对 20/20。

以冻结的 256K RULER-130 输入检查默认前端。使用从 GGUF 读取的真实 tokenizer 和模板，不向接口传入已知的提问位置。130/130 题的 token 序列 SHA-256 和 Query 范围均与之前用 `public_query` 标注的输入相同。

另外通过 HTTP 在 3090 上对每个题型的第 1 题重新生成，共 13 题。其中 13 题的最终答案与先前显式给出问题范围的逐层 QSA 输出一致（忽略首尾空白）。沿用冻结的 RULER v1 评分函数，自动范围宏平均 93.85，同批显式范围 93.85。逐题比较有 0 题升分，0 题降分。此处没有重新生成完整 130 题，不能用该抽样分数代表整套 130 题。

再以约 53K 输入、128 行投影窗口和 128 token 思考上限触发强制收尾，分别验证关闭和开启历史复用。两个请求均先执行一次逐层 Query，再以 `mode=append` 续写，无新问题、无额外重选。开启历史复用的续写从第 53,182 个位置继续，关闭时重新读取完整前缀。两次都按设定在 512 个输出 token 处停止。这里只检查控制流程和引擎是否接受续写，不对强制收尾后的答案计分。

## 复现

基于 KVMem `835e132` 的 QSA worktree，所有测试使用同一版 CUDA worker。模型为 Qwen4-35B-A3B-UD-Q4_K_M，KV 为 Q8_0，上下文上限 524288，prompt batch 512，并发 1。关闭 MTP 和历史复用。主测的原生参数如下。

```sh
--kvmem-recall-strategy layerwise --kvmem-budget 32768 --kvmem-gen-reserve 16384
--kvmem-block-tokens 32 --kvmem-sink-tokens 32 --kvmem-recent-tokens 32
--kvmem-host-mib 12288 --kvmem-layerwise-query-scorer qsa_indexer
--kvmem-layerwise-prefill-scorer indexer_raw --kvmem-layerwise-decode-query-rows 0
--max-context 524288 --prompt-batch 512 --kv q8_0 --window 1 --no-draft
--lookup 0 --batch 0 --threads 12 --vram-reserve-mib 256 --ram-experts-mib -1
```

16K 对照把预算、预留、页长、首部和尾部常驻 token 分别改成 16384、2048、64、1024、1024。设置 `KVMEM_POLY_LAYER_TRACE=1` 保存选页和 QSA 区间。用下面的代码从随附 JSON 生成一份可重复使用的请求。文件路径以本目录为基准。把 `case` 换成 `32k-xhigh` 即可切换思考模式。

```python
import hashlib
import json
from pathlib import Path

data = json.loads(Path("polystrata-single-turn-query-3090-20261216.json").read_text())
fixture = data["fixture"]
text = "".join(fixture["filler"] * count + f"Verification code: {code}。\n\n"
               for count, code in fixture["records"])
text += fixture["filler"] * fixture["final_count"] + fixture["task"]
assert hashlib.sha256(text.encode()).hexdigest() == fixture["content_sha256"]
case = "32k-off"
params = next(r["request"] for r in data["paired_http"] if r["case"] == case)
request = {**params, "messages": [{"role": "user", "content": text}]}
Path("request.json").write_text(json.dumps(request, ensure_ascii=False))
```

将相同的 `request.json` 发给两版服务，按 `fixture.records` 中的顺序核对最终回答。旧前端是本次修改前、已支持原生 QSA 的版本。本表两侧都启用了逐层 QSA。
