# Muse Glimmer 1.5 30B 与 NInfer KVMem

使用仓库锁定的 NInfer 源码及两层补丁。先运行 `python3 scripts/prepare-backends.py --backend ninfer`，按仓库 CUDA 构建流程重编译服务。

## NInfer 传统 KVMem 模式（无需 QSA 权重）

使用已打补丁并重新构建的服务与原生 Glimmer 1.5 30B 模型。将 GLIMMER_NATIVE 指向模型文件。

```sh
unset KVMEM_GLIMMER_QSA_DIR
ninfer-kvmem-server "$GLIMMER_NATIVE" --host 127.0.0.1 --port 18602 \
  --kvmem --kvmem-recall-strategy legacy --kvmem-budget 2048 \
  --kvmem-gen-reserve 512 --kvmem-host-mib 4096 --max-context 32768 \
  --max-concurrency 1 --prefill-chunk 512 --kv-dtype bf16 --spec none --no-thinking
```

检查启动日志中的 `tier=mean-k`。若使用 NInfer 的直接构建产物，可将命令名替换为 ninfer-serve。只要设置了非空 KVMEM_GLIMMER_QSA_DIR 就会尝试加载 QSA，权重有误会报错。移除 --kvmem 及其参数并关闭前缀复用才是全显存稠密对照。

13 个全局层在主存保存原始 KV。预填充逐层调回 GPU 做稠密注意力，末块最多取 32 个查询位置，在 64 token 页上按 Mean-K 打分并跨层聚合。保留开头和近期页，其余由 KVMem 选页器填满预算。解码复用这组页，未满页和新生成内容共享按四个位置滑动的生成区。超出 reserve 后较早生成的内容会退出当前读取范围。39 层局部注意力仍使用原有滑窗。

这是 Glimmer 的传统选页实现。限制为单卡单序列、F16 KV（服务参数 bf16）、无投机解码。未实现 Qwen 路径的完整查询回放、会话快照或 layerwise 策略。

可在单卡机器上运行以下集成测试。它会在本机启动临时 API 服务，交替请求长短输入，并测试不同选页预算和跨生成区的连续输出。需要提前准备好二进制及模型文件。

```sh
python3 tests/kvqsa/mean_k.py /path/to/ninfer-kvmem-server "$GLIMMER_NATIVE"
```

## 可选 QSA

若已有匹配的 Glimmer QSA 模块，启动前设置 `KVMEM_GLIMMER_QSA_DIR` 指向权重目录。用上面的命令启动，检查日志中的 `tier=host-kvmem`。13 个全局层分别使用 query、key、query_norm、key_norm 四个 FP32 文件。每步按层选择四 token 块，按原始位置从主存读取 KV。索引常驻 GPU，显存开销随最大上下文增长。仓库不包含模型和路由器权重。

有 CUDA 和匹配权重时，可运行 `bash tests/kvqsa/run.sh "$KVMEM_GLIMMER_QSA_DIR"` 检查路由与注意力。请勿在其他模型的共享启动环境中全局设置该变量。
