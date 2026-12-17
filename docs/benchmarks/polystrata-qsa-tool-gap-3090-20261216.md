# PolyStrata Qwen4 逐层 QSA 和工具续写验证

2026-12-16，基于 KVMem `835e132`，参考 kvmem-vllm `f6ea96b1`。
工具间隙重选默认关闭。下列比较固定了 Query 和 prefill 打分，只改变 decode 行数。
0 行的基线沿用已驻留的逐层窗口继续追加，8 行会用上一轮末尾的 8 个已接受位置重新选页。
因此这项比较同时包含了上下文变化和换页成本，不能单独衡量异步化的收益。

## 对照范围

- Query 对照直接运行 vLLM 的 `_logits`、`_score_layer` 和 `ordinal_scores`。
  48 组包含 8/16/32/64 token 归约单元、mass/hits/raw、max/sum 和两种同分规则，
  还覆盖零分、跨历史边界的组以及可见后缀的竞争。主次分数逐项绝对误差均小于
  `1e-12`，排序一致。
- 以相同的 `RequestMemory` 预算和 `forced_first` 为参照，4 组当前问题和 2 组已生成
  Query 对照均从 65,536 token 历史中选出完全相同的 1,024 个页 ID。
  另用 `RawIndexerHistory` 跑了 64 次 prefill 提交，改变驻留集合后按逻辑页核对累积分数，全部通过。
- 这些用例从相同的 logits 或逐页峰值开始。GGUF 的原生投影和 vLLM 的 BF16 投影有不同的
  数值路径。测试不保证两边的实际模型输出逐 token 一致。
- 实机 Query 使用 Qwen4 示例中的 mass、行内 max 和 indexer 同分规则，
  最多使用 1,024 个真实问题行。固定区与必选页由现有 KVMem 策略处理。
  `indexer_raw` 从原生 QSA 的实际赢家里按页取峰值，只有已接受且发生 top-k 竞争的行才累加。
  压力回收沿用当前层的驻留候选集。输出阶段沿用注意力反馈。
- 运行时直接使用 PolyStrata 的投影、池化索引、QSA CUDA kernel 和现有换页路径。
  C++ 公共层负责打分、排序和匹配预选结果。只有对照脚本依赖 kvmem-vllm。

在启用测试的 KVMem 构建目录生成 `qsa_indexer_test` 后，从本仓库根目录运行以下命令。
`VLLM` 指向本地 kvmem-vllm 源码目录，`TEST` 指向该测试二进制。

```sh
CUDA_VISIBLE_DEVICES="" VLLM_TARGET_DEVICE=cpu PYTHONPATH="$VLLM/src" \
  "$VLLM/.venv/bin/python" -B tools/polystrata/qsa_parity.py "$TEST"
```

## 3090 上的执行路径

Dell Precision 3680，RTX 3090 24 GiB，Qwen4-35B-A3B-UD-Q4_K_M，Q8_0 KV，
单个活跃请求，32 token 页，32,768 token 选择预算，16,384 token 生成预留。
sink 和 recent 显式各保留一页。总共 10 个注意力层，原生 QSA 每组 4 token，
每行保留 512 组。

### Qwen4 原生工具模板

使用模型自带的聊天模板声明 `warehouse_lookup`。首先检查生成的完整函数调用，
随后模拟工具执行 1 秒，返回固定结果。模型必须准确输出 `ORCHID` 才算通过。
最后另发一段普通续写，检查它不会误用预选结果。运行日志和逐轮 token 摘要见
[验证记录](polystrata-qsa-tool-gap-3090-20261216.json)。

| 测试 | 首轮调用 | 工具后答案 | 后台重选命中次数 | 工具续写首 token |
| --- | --- | --- | --- | --- |
| 关闭，默认 | 正确 | ORCHID | 0 | 112.77 ms |
| 开启，8 行 | 正确 | ORCHID | 1 | 156.12 ms |
| 开启，8 行，切换会话后恢复，有回读校验 | 正确 | ORCHID | 1 | 259.12 ms |
| 开启，8 行，工具立即返回，有回读校验 | 正确 | ORCHID | 1 | 231.02 ms |

- 65,536 个历史 token 后有 29 个真实问题 token。10 层共打分 290 行，无 probe 和
  replay。历史长度为 49,056 和 65,344 时分别发生 prefill 回收，每次保留 32,768。
- 开启组的前台快照为 0.437 ms，后台选页耗时 28.273 ms，工具返回时已完成，
  等待 0.039 ms。实际换入 1,807 个层页，指 10 层各自换入的页数之和。
  换页和发布在工具结果到达后才进行，耗时 43.194 ms。本次开启比关闭多 43.35 ms。
- 开关两组的首轮工具调用和工具后答案 token 完全一致。追加的普通续写没有再次命中，
  但内容不同。重选改变了仍然驻留的上下文。
- 工具立即返回时，后台仍在计算，现场等待 16.528 ms 后取到结果。两组回读校验都通过，
  在线与跨会话的 10 层各 1,024 个页 ID 逐一相同，合计 10,240 个。
- 表中首 token 计时从发送工具结果开始，不计工具执行时间。前两项关闭传输回读。
  后两项包含回读校验，时间单独列示。每种配置各跑一次，
  这些数据只用于验证路径，无法据此推断稳定吞吐、goodput 或常规任务的准确率。

### 需要从长历史中找出工具参数

在第 32,768 个位置插入唯一的 AURORA 货运记录。模型必须先从历史中找出
`VIOLET` 并作为 `warehouse_lookup` 的 `code` 参数。关闭和开启组的工具调用逐
token 一致，答案也同为 `ORCHID`。两次工具续写首 token 分别为 113.65 ms 和
156.10 ms。开启组换入 1,836 个层页，等待 0.035 ms，恢复耗时 44.115 ms。
这个用例核对了初始 Query 对长历史的检索。工具间隙重选发生在首次函数调用之后。

## 复现工具续写

`TOKENIZER` 指向带聊天模板的 Qwen4 tokenizer-compat 目录，`ENGINE` 为已应用完整补丁的
`strata-poly`，`MODEL` 为 GGUF 第一片。生成测试输入需要 Python transformers。
脚本直接发送 token 给原生 worker。仅当模型发出符合模板的函数调用时才会回填结果。
该过程不依赖外部工具服务。

```bash
tmp=$(mktemp -d)
python tools/polystrata/qsa_smoke.py --tokenizer "$TOKENIZER" --fixture "$tmp/qa.json"
worker=("$ENGINE" --model "$MODEL" --max-context 82944 --prompt-batch 256
  --kv q8_0 --kvmem-recall-strategy layerwise --kvmem-budget 32768
  --kvmem-gen-reserve 16384 --kvmem-block-tokens 32 --kvmem-sink-tokens 32
  --kvmem-recent-tokens 32 --kvmem-host-mib 4096 --kvmem-history-reuse
  --window 1 --no-draft --lookup 0 --batch 0 --threads 12 --vram-reserve-mib 256
  --ram-experts-mib -1 --serve --kvmem-layerwise-query-scorer qsa_indexer
  --kvmem-layerwise-prefill-scorer indexer_raw)
replay=(python tools/polystrata/qsa_smoke.py --fixture "$tmp/qa.json" --history 65536 --gap 1)
"${replay[@]}" --worker-log "$tmp/off.log" -- "${worker[@]}"
"${replay[@]}" --worker-log "$tmp/on.log" -- "${worker[@]}" --kvmem-layerwise-decode-query-rows 8
"${replay[@]}" --park --worker-log "$tmp/park.log" -- "${worker[@]}" \
  --kvmem-layerwise-decode-query-rows 8 --kvmem-sessions 2 --kvmem-verify-transfers
```

开启后，每个满足预算和解码条件的回合结束时都可能准备一次候选窗口。只有明确的工具结果
且历史、页版本、层、预算和必选页都匹配时才会使用。最后一项在两轮之间插入另一条请求，
用于检查保留会话的恢复。工具立即返回的测试使用下列命令。最后两项使用带检索参数的新输入。

```bash
python tools/polystrata/qsa_smoke.py --fixture "$tmp/qa.json" --history 65536 --gap 0 \
  --worker-log "$tmp/instant.log" -- "${worker[@]}" --kvmem-layerwise-decode-query-rows 8 \
  --kvmem-verify-transfers
python tools/polystrata/qsa_smoke.py --tokenizer "$TOKENIZER" --needle --fixture "$tmp/needle.json"
needle=(python tools/polystrata/qsa_smoke.py --fixture "$tmp/needle.json" --history 65536 --gap 1)
"${needle[@]}" --worker-log "$tmp/needle-off.log" -- "${worker[@]}"
"${needle[@]}" --worker-log "$tmp/needle-on.log" -- "${worker[@]}" --kvmem-layerwise-decode-query-rows 8
```
