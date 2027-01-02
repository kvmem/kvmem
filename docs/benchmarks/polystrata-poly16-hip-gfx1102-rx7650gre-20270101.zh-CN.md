# PolyStrata v0.2.20-poly.16：Windows HIP `gfx1102` 源码构建与 RX 7650 GRE 验证（2027-01-01）

本文是 [v0.20.poly2（`poly.13`）HIP 运行时验证](polystrata-poly13-hip-gfx1102-rx7650gre-20261230.md) 的后续记录：在 8 GB RDNA 3 显卡上**本地用 HIP 编译 poly.16**，给出完整的 Windows 构建配方、与已发布 `poly.13` 包同条件对比数据，以及剖析出的剩余瓶颈。**未改动上游任何源码**——`kvmem/kvmem` `master` 已自带 `poly.16` 的有序补丁栈。

- 英文版：[polystrata-poly16-hip-gfx1102-rx7650gre-20270101.md](polystrata-poly16-hip-gfx1102-rx7650gre-20270101.md)
- 配套社区预发布（含编译产物与原始数据）：https://github.com/satorill/kvmem/releases/tag/gfx1102-poly16-20270101

## 1. 机器与基线配置

| 项目 | 值 |
| --- | --- |
| 显卡 | AMD Radeon RX 7650 GRE，`gfx1102`，7.98 GiB 显存（DXGI 7.94 GiB），PCI bus 11 |
| 驱动 | Adrenalin 26.11.2，`32.0.32029.2010` |
| 主机 | AMD Ryzen 5 5600，31.93 GiB 内存，Windows 11 Pro 26H2（build 26300） |
| 模型 | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` `UD-Q3_K_XL`，两分片（`qwen4exp`，纯文本，内嵌 MTP） |
| 服务参数（两版相同） | `tools/polystrata/server.py --backend hip --gpu 0 --context 262144 --budget 16384 --reserve 2048 --host-mib 4096 --kv-type q8_0 --prefill 1024 --vram-reserve-mib 256 --retained-sessions 2 --thinking-mode on --thinking-budget 8192 --reasoning-effort high --draft-method mtp --mtp-drafts 1 -- --elastic-experts-headroom --elastic-headroom-mib auto --elastic-physical-reserve-mib 512`，环境变量 `STRATA_QWEN4_BELL=1`、`STRATA_POLY_BELL_MULTI=1` |
| 旧引擎 | 已发布 `v0.20.poly2` Windows RX 7000 包，PolyStrata `v0.2.20-poly.13`（base `7c055a76`），包内 `strata-poly.exe` SHA-256 `0bd8c90a…eed2e19` |
| 新引擎 | `kvmem/kvmem` `master` `f30e13f` + PolyStrata `v0.2.20-poly.16` base `bb3381bda362` + 54 段有序补丁，最终树 `41b3641b2372` |

两版引擎分别放在独立目录、独立测试端口（`poly.16` = 18310，`poly.13` = 18311）串行测量，生产看门狗全程未动，GPU 不同时驻留两个引擎。

## 2. Windows / HIP / `gfx1102` 构建步骤

上游已钉住并校验整套 `poly.16` 补丁栈：

```sh
git worktree add ../kvmem-poly16 origin/master
cd ../kvmem-poly16
python scripts/prepare-backends.py --backend polystrata
# -> polystrata: bb3381bda362 + 54 patches ready（逐段树哈希校验）
```

构建主机工具链：**AMD HIP SDK 7.2**（`7.2.60201-38d754472`，含 clang、`amdgcn/bitcode/oclc_isa_version_1102.bc`、hipBLASLt `gfx1102` kernel）、**MSVC 14.44.35207**（VS 2022 Build Tools 17.14）、**Windows SDK 10.0.26100.0**、CMake 4.4.5、Ninja 1.13.2。`CMAKE_HIP_ARCHITECTURES=gfx1102` 与 CI 的 `polystrata-hip7.2.4` 矩阵一致；`hip_backend.cmake` 将 `gfx1102` 列为可编译但“尚未在真卡验证”（引用 ctest #192），本文即补充真卡运行证据。

配置与编译（路径按本机示意）：

```bat
set ROCM=C:\Program Files\AMD\ROCm\7.2
set ROCM_PATH=%ROCM%
set HIP_PATH=%ROCM%
set GPU_TARGETS=gfx1102
set AMDGPU_TARGETS=gfx1102
set INCLUDE=<MSVC>\include;<SDK>\Include\10.0.26100.0\ucrt;<SDK>\Include\10.0.26100.0\um;<SDK>\Include\10.0.26100.0\shared
set LIB=<MSVC>\lib\x64;<SDK>\Lib\10.0.26100.0\ucrt\x64;<SDK>\Lib\10.0.26100.0\um\x64
cmake -S backends\polystrata\engine -B build-polystrata-hip2 -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_HIP=ON ^
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON ^
  -DCMAKE_C_COMPILER="%ROCM%\bin\clang.exe" ^
  -DCMAKE_CXX_COMPILER="%ROCM%\bin\clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%ROCM%\bin\clang++.exe" ^
  -DCMAKE_RC_COMPILER=<无空格路径>\rc.exe ^
  -DCMAKE_PREFIX_PATH="%ROCM%" -DCMAKE_HIP_ARCHITECTURES=gfx1102 ^
  -DSTRATA_KVMEM_SOURCE_DIR="<worktree>\kvmem"
cmake --build build-polystrata-hip2 --parallel 6 --target strata-poly
```

结果：**214/214 目标，exit 0**，`strata-poly.exe` 45,792,256 字节，SHA-256 `10724cd67b316b5137b9c7f2fc861cf26850606cf9bede598fcf789b1665ff25`。

本机 Windows 环境踩坑（均非上游缺陷）：

1. **CRLF**：PortableGit 系统级 `core.autocrlf=true` 经子模块克隆的子进程继承（`git -c` 不传给子进程），磁盘写成 CRLF 导致 `prepare-backends.py` 树哈希不匹配。修复：子模块内 `git config core.autocrlf false` + `git read-tree HEAD && git checkout-index -f -a`。
2. **沙盒禁用 `reg.exe`**：`vcvars64.bat` 跑不了，需手动设置 `INCLUDE`/`LIB`。
3. **`rc.exe` 路径含空格**：CMake 生成的 `CMakeRCCompiler.cmake` 语法错误，拷到无空格路径即可。
4. **HIP 架构为空**：除 `-DCMAKE_HIP_ARCHITECTURES` 外还要设环境变量 `GPU_TARGETS`/`AMDGPU_TARGETS`。
5. **打包 launcher**：`tools/polystrata/server.py` 从 `parents[2]/scripts` 导入 `launcher.*`，独立运行目录必须包含 `scripts/launcher`、`tools/polystrata`、`backends/polystrata`、`runtime/python`、`workers/polystrata`（worker exe + HIP 运行库）。

## 3. 同条件对比：poly.16 vs 已发布 poly.13

测法：`perf_test.py server --connect <端口> --contexts 261000 --outputs 128|1024 --reps 2 --warmup 1 --concurrency 1`，`temperature=0`、非流式、速度取服务端 `timings`。关思考行用 `chat_template_kwargs.enable_thinking=false`；高推理行保持服务端 `--reasoning-effort high` 并加大 `--outputs 1024`。warmup 轮丢弃，后续轮次命中相同前缀缓存，因此下表 TTFT 是**稳态缓存命中口径**，不是冷 prefill。

| 场景 | poly.16（新编译） | poly.13（已发布包） | 变化 |
| --- | --- | --- | --- |
| 256K Q8，关思考，out 128 | **51.49 tok/s**，TTFT 4,304.7 ms | 44.25 tok/s，TTFT 4,436.8 ms | decode **+16.4%**，TTFT -3.0% |
| 256K Q8，高推理，out 1024 | **48.74 tok/s**，TTFT 4,530.9 ms | 44.39 tok/s，TTFT 4,572.0 ms | decode **+9.8%**，TTFT -0.9% |
| 冷启动总耗时（含首次 261K prefill） | 7m52s（关思考）/ 10m54s（高推理） | 10m04s（关思考）/ 11m15s（高推理） | 冷 prefill 约 -20%（关思考口径） |

poly.16 其他档位（关思考，conc1 / conc4）：8K 47.0 / 48.8 tok/s、32K 46.8 / 50.8 tok/s、64K 48.4 / 48.6 tok/s。三道短题正确性（巴黎、中文解释、9.11 vs 9.9 推理）3/3 通过。本机可用的 poly.16 新能力：`--max-vram-mib`、Windows 内存压力检查、冷专家预取、层级取消、XGrammar、`--ram-experts-mib -1`（server.py 已默认传入）、自动 `STRATA_POLY_AUTO_PLE_DIRECT=1`。注意 `--elastic-experts-headroom` 在 HIP 上是空转（见下）。

## 4. 剖析与调优尝试（全部中性或负收益）

`KVMEM_POLY_STORAGE_METRICS=1 KVMEM_LEDGER=1` 揭示 8 GB 卡上的剩余瓶颈：

- `elastic experts inactive (requires CUDA VMM, ...)`：看门狗传入的弹性专家参数在 HIP 上无效，VRAM 专家驻留只有朴素的 post-cache audit，**1,265 → 1,369 / 10,496 个路由专家（约 13%）**，1.99 GiB。
- 冷 254,641-token prefill：581.7 秒（**438.6 tok/s**）。命中前缀的请求复用 254,122 token、实读约 1,031 token，但每请求仍有约 440 MiB KV 视图 H2D + 对 254K 行的 QSA `page-softmax` 查询——这就是约 4 秒 TTFT 的构成。
- 解码：约 20 ms/token，MTP window 2，投机接受率约 75–78%。每 token 有效激活专家流量约 1.4 GiB（8 专家 × 64 层 × ~2.9 MiB）≈ 70 GB/s，**已顶到本机内存带宽上限**。解码是带宽瓶颈而非算力瓶颈。
- `src/poly/engine.cpp` 中 Windows 冷专家 run-ahead 预取（`WinRunAhead` 与 `WinLayerAhead`）均被 `#if defined(_WIN32) && !defined(STRATA_USE_HIP) && ...` 排除 HIP。曾评估为 HIP 补上该路径，但**已否决**：`STRATA_READ_AHEAD=1` 实测 -5.9%，说明预取流只会与解码流争抢已饱和的总线。

同一 256K Q8 口径下，所有零成本旋钮均独立测量（poly.16 基线 51.49 tok/s，轮间波动约 6%）：

| 配置 | tok/s | vs 基线 |
| --- | ---: | ---: |
| `KVMEM_POLY_QWEN4_HIP_SOLO=1` | 51.09 | -0.8% |
| `--mtp-drafts 2` | 50.36 | -2.2% |
| `--host-mib 8192` | 48.81 | -5.2% |
| `STRATA_READ_AHEAD=1` | 48.45 | -5.9% |
| `--lrfu` | 50.00 | -2.9% |

此前记录也一致：调大 `--budget`/`--reserve` 同样让 TTFT 变慢 11.8–13.3%。因此在 RX 7650 GRE + `--host-mib 4096` 上，约 50 tok/s 是 `Qwen4-35B-A3B` `UD-Q3_K_XL` 单轮 256K 解码的实际天花板；生产多轮会话专家缓存命中更高（历史日志 78.8%），体感优于单轮冷基准（22–33%）。

## 5. 生产切换与限制

poly.16 构建被组装成独立目录（`runtime/`、`tools/polystrata/`、`scripts/launcher/`、`backends/polystrata/`、`workers/polystrata/`），先在隔离端口冒烟测试，再切换 `E:/AI/watchdog/config.json`（旧配置已备份）。经看门狗代理 `127.0.0.1:8080/v1` 的关思考与高推理端到端请求均通过，控制台显示 `[KVMem PolyStrata (HIP)]` 与 256k 档位。

限制：仅测单张 8 GB `gfx1102`；本机无 `mmproj` 权重，未测 vision；未做长时间稳定性与混合架构多卡测试；`gfx1102` 在上游仍标记为未在真卡验证（本文与 PR #605 提供运行证据）；全部数据来自同一台 Windows 11 / HIP SDK 7.2 主机。

