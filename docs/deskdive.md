# DeskDive 与 KVMem 的多模态桌面记忆

**运行分工**　[DeskDive v0.4.0](https://github.com/lymvista/DeskDive/releases/tag/v0.4.0) 负责截图、工具定义、执行、确认和结果验证。KVMem 的 PolyStrata 服务通过 `/v1/chat/completions` 接收 JPEG 和工具回执，用 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 返回工具调用或答案。无需修改 DeskDive，也无需在客户端再维护一份图片历史。

**研究问题**　桌面连续十几次变化以后，能否在固定的 GPU KV 预算下读回某一屏的小字，同时减少图片传输和重复预填充？首版将问题拆为两步。先恢复原始图文历史，让已有的视觉编码缓存、前缀和 GDN/PLE 检查点可复用。再根据当前问题调整哪些历史图像的完整 KV 页进入逐层注意力。两个步骤可以单独验证。

## 在 RTX 3090 上启动

以下命令从仓库根目录执行，在 Linux、CUDA 12.8、GCC 11、Python 3.12 上验证。需要 CMake 3.24 或更新版本。构建路径与仓库其他后端分开。

```bash
python3 scripts/prepare-backends.py --backend polystrata
python3 scripts/prepare-backends.py --backend polystrata --check
python3 -m venv .venv-desktop
source .venv-desktop/bin/activate
python -m pip install -r backends/polystrata/terminal/requirements.txt

cmake -S backends/polystrata/engine -B build/desktop-engine \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_POLY_HAS_MAVXVNNI=OFF -DSTRATA_QUANT_HAS_MAVXVNNI=OFF \
  -DSTRATA_KVMEM_SOURCE_DIR="$PWD/kvmem"
cmake --build build/desktop-engine --parallel 10 --target strata-poly
cmake -S backends/polystrata/terminal/tools/vision -B build/desktop-vision \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/desktop-vision --parallel 10 --target strata-vision
```

准备 [Unsloth 的 Qwen4 GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 两个 `UD-Q4_K_M` 分片及匹配的 `mmproj-F16.gguf`。下例假设三个文件都在 `models/`。Dell 上的旧汇编器需要关闭上面的两个可选 AVX-VNNI 构建选项。`86` 是 RTX 3090 的 CUDA 计算能力。

```bash
python tools/polystrata/server.py --source backends/polystrata \
  --worker build/desktop-engine/strata-poly \
  --model models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --gpu "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)" \
  --host 127.0.0.1 --port 18200 --context 32768 --budget 4096 --reserve 2048 \
  --prefill 1024 --max-tokens 256 --host-mib 4096 --sink 256 --recent 512 \
  --kv-type q8_0 --kvmem-block-tokens 32 --recall-strategy layerwise \
  --layerwise-query-scorer qsa_indexer --layerwise-prefill-scorer indexer_raw \
  --draft-method none --concurrency 1 --history-reuse --retained-sessions 1 \
  --thinking-mode off --vision-worker build/desktop-vision/bin/strata-vision \
  --mmproj models/mmproj-F16.gguf --vision-device gpu --vision-tokens 768 \
  --vision-threads 8 --deskdive-frames 16 --log build/desktop-engine/worker.log
```

上述配置用第一张 GPU。`--budget 4096` 限制活跃 KV 的 token 数，权重、视觉编码器和临时缓冲区另计。3090 的 24 GB 显存可能接近用满。跨机器部署时将推理服务绑定在远端回环地址，在桌面端用 `ssh -N -L 127.0.0.1:18200:127.0.0.1:18200 user@host` 转发端口。截图会送到运行模型的机器，请选择可信主机。

## 在桌面端连接

使用[示例配置](../tools/polystrata/deskdive.toml)和 DeskDive v0.4.0。`--text-only` 使用键盘输入指令，视觉输入仍然开启。

```bash
deskdive --config tools/polystrata/deskdive.toml run --text-only
```

默认 `dry_run` 适合先检查模型调用。需要在实际桌面执行时，可复制配置并在副本中使用 `execution_mode = "step_confirm"`，由 DeskDive 逐步确认。只在可信桌面和服务之间使用。KVMem 不接管本地操作权限。

在同一段工具历史里，可以输入 `@screen:3 读出第三张截图上的编号，并与当前编号比较`。编号从 1 开始，指服务收到的截图顺序，包括连续重复图。它与 DeskDive 内部的 `observation_id` 可能不同。前缀须在本轮用户文本开头，后跟空格或换行。它给选页提供线索。模型仍需要从画面中读出内容。

## 记忆是怎样复用的

1. **只传新图。** [DeskDive 的 Chat 实现](https://github.com/lymvista/DeskDive/blob/v0.4.0/src/models/brain/chat.rs#L145-L193) 在工具返回后追加单独的用户图片，后续历史只留文字或 `[prior screenshot omitted]`。服务端须同时设置 `--deskdive-frames 2..32`，请求须带 `prompt_cache_key = "kvmem-deskdive-v1"` 才会启用。默认值 0 关闭。仅处理末条用户消息含一张内联 JPEG 的格式及后续文本轮。已有多图历史走原有路径。
2. **核对工具链。** 服务检查自己发出的工具调用 ID 与名称、工具回执、已有对话前缀、模型、工具定义、鉴权域和显式会话标识。只在完整工具调用输出或已建立关联的正常回答结束时发布快照。共享配置里的标记不能单独取回截图。没有工具调用的独立问答、历史改写、超时和进程重启都会中断关联。
3. **控制重算。** 在原消息位置恢复 JPEG，利用 PolyStrata 现有的视觉特征和前缀缓存。紧跟工具的纯图片消息与上一帧字节完全相同时，只给模型添加“截图重复”的说明，保留原回执，不推断动作是否成功。新用户指令始终保留。达到帧数或字节限制时批量压缩到首帧与最新帧，必要时仅保留最新帧。逐轮删掉最早一帧会不断改变后续前缀和递归状态。
4. **按整图选 KV。** [原生补丁](../backends/patches/polystrata-poly16-deskdive.patch) 把引用编号映射到当前提示中的图像组。支持 `media_priority=1` 能力的 Layerwise 工作进程优先保留最新画面和指定历史画面的完整页组，其余按原策略处理。图像的原始 token 位置、页大小和预算保持不变。已被压缩掉的图像无法取回，整组超出预算也无法保证入选。无引用时保持原有的最近图像优先策略。

`usage.deskdive` 返回当前帧数、重复标志、本轮丢帧数和 JPEG URL 字节数。显式引用另有 `screen`、`reference`，已提交优先级时有 `media_priority`。工作进程的 `KVMEM_LAYER_MEDIA_PRIORITY` 日志可核对目标区间。它表示调整了候选顺序，不能用来证明每层都已加载或模型回答正确。

截图索引仅在进程内保存，最多 16 个快照，按每个快照中的 JPEG URL 长度保守累计 32 MiB。300 秒到期，在后续访问时清理。这个限制只约束新增的 JPEG 历史，原有视觉特征缓存、KV 和日志有各自的生命周期。图文总长仍须能放进逻辑上下文。若更换模型、图像尺寸或工具列表，需要重新核对容量。

## 复现验证

### 真实 DeskDive 点击

Linux 端需要 `xvfb-run`、`xauth`、带 Tk 的 Python 3、DejaVu 字体以及可运行的 DeskDive v0.4.0。等服务就绪后运行以下脚本。若客户端不在 PATH，可设置 `DESKDIVE` 为可执行文件的绝对路径。

```bash
bash tools/polystrata/smoke_deskdive.sh
```

[脚本](../tools/polystrata/smoke_deskdive.sh) 在独立 Xvfb 中启动合成窗口，临时配置只在虚拟桌面内使用 `standard`。模型自行选择按钮坐标。测试要求按钮回调确实触发，并读回 `5837 9264`。没有强制注入动作或答案。测试等 16 秒再退出，需要预先启动服务。操作和识字会有波动。

实测点击后的首张截图有时仍显示旧编号，只有按钮外观改变。模型曾猜出 `5838` 或尝试再次点击。指令要求单次点击后等待 600 ms 重新观察，脚本通过。跨轮追问首屏颜色也有过把当前图的 CORAL 当成首图的情况，明确询问点击前原编号旁的单词时读出 VIOLET。动作回执、画面稳定和模型识字要分别检查。

### 12 步可控回放

[回放脚本](../tools/polystrata/bench_deskdive.py) 只访问模型服务。生成 1024×576 的 JPEG，前 11 步强制空参数 `inspect` 并检查没有附带文本，回执只报告执行状态。最后一步禁用工具，要求按顺序答出历史四位数和当前四位数。两个数字都匹配才计成功。脚本打印逐轮 JSONL，需要 Pillow 和 DejaVu 字体。

```bash
python tools/polystrata/bench_deskdive.py --seed 42 --steps 12
python tools/polystrata/bench_deskdive.py --seed 42 --probe 3 --modes full memory
python tools/polystrata/bench_deskdive.py --seed 42 --probe 3 --reference --modes full memory
```

`omit` 模拟客户端裁掉旧图，`full` 每次重传全部图片，`memory` 只传新图片并带记忆标记。三种模式均走同一 KVMem 后端。`full` 也复用缓存，且受同一 4096 token 活跃 KV 预算约束。实验没有比较无限显存下的全量注意力。

## Dell RTX 3090 结果

[逐条实验数据](benchmarks/deskdive-qwen4-3090-20261221.csv) 每行汇总一次 12 步回放，含预期答案、实际答案、配置、同组执行顺序和计数。`prompt`、`cached` 按服务响应的 usage 累加，`uncached = prompt - cached`。`request_bytes` 仅含 JSON 请求体。`elapsed_ms` 累计从发送 HTTP 到读取解析完回答的时间，客户端运行在推理机本地，未计生成图片、网络隧道或实际桌面操作。下表使用整条轨迹的中位数。

### 重复画面与首尾回忆

种子 42–47，每条轨迹 7 张不同的图，5 次紧邻重复。对三种请求方式轮换全部 6 种执行顺序。问题没有提供 `@screen` 提示。

| 请求方式 | 首尾同时答对 | 累计输入 token | 缓存命中 token | 未缓存 token | 请求体字节 | 12 步毫秒 |
|---|---:|---:|---:|---:|---:|---:|
| 只发新图，服务端不恢复 | 0/6 | 11,884 | 0 | 11,884 | 464,275 | 5,137.5 |
| 每轮全量重传 | 6/6 | 49,757 | 42,256 | 7,501 | 2,856,561 | 4,257.5 |
| 只发新图，服务端保留上限 16 帧 | 6/6 | 29,982 | 25,312 | 4,670 | 464,767 | 3,096.5 |

与全量重传相比，未缓存输入减少 37.7%，请求体减少 83.7%，中位耗时降低 27.3%。这是输入复用和传输的收益，未测得相同比例的显存节省。另一次 4 帧上限实验也答对 6/6，但发生了历史压缩，未缓存输入升至 5,739。小窗口可能增加重算。

### 全部画面变化与整图选页

12 张图都不同，按顺序标为 Record 1–12。种子 42、43、44，每条轨迹最后分别查询第 2、3、4、5、6、8、10 屏之一以及当前屏。两组使用完全相同的 `@screen:N` 问题、同一个模型和页预算。保留上限 16 可容纳全部图。全量重传组不启用 DeskDive 记忆标记，按默认的最近整图优先策略选页。

| 策略 | 第 2 屏 | 第 3 屏 | 第 4 屏 | 第 5 屏 | 第 6 屏 | 第 8 屏 | 第 10 屏 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 全量重传，默认优先级 | 1/3 | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 | 3/3 | 10/21 |
| 服务端恢复，指定整图优先 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 21/21 |

两组均为 49,749 输入、42,245 命中、7,504 未缓存 token。中位耗时 4,156 和 4,146 ms，差异很小。这个实验主要体现早期视觉信息的可用性。另测第 3 屏时去掉 `@screen:3`，只用自然语言提及 Record 3，保留 16 帧仍为 0/3。4 帧上限已丢弃该屏，也为 0/3。

**下一步研究**　显式编号给出了正确目标，适合作为诊断基线。下一步应固定同一批轨迹和 KV 预算，去掉目标编号，用操作前后变化、可见文字和问题匹配选出历史图像。分别测目标页组召回率、最终答案正确率、主机到 GPU 的传输量、预填充耗时和任务完成率。还需要加入滚动、遮挡、同名窗口和长时间不变的页面，检查随任务长度增加的误召回和重算。现有数字只覆盖小规模受控测试，不能外推到通用桌面任务。
