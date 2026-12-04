# 256K Long-Context on 16 GB VRAM: Without KVMem vs. With KVMem (2026-12-04)

This report records controlled, same-GPU, same-model 256K long-context A/B comparisons contrasting **KVMem disabled (native execution)** against **KVMem enabled (32K GPU working-set budget + 4K generation reserve)** across two representative 16 GB consumer setups:

1. **Dense 27B (`NInfer v0.19.1`)** on **RTX 5060 Ti 16 GB** (`Qwen3.8-27B-GSQ-RCO-IQ3_S-vision-mtp.ninfer`, `11.91 GiB`, `int8` KV, solo decode `--spec none`).
2. **MoE 26.4B (`PolyStrata v0.19.poly2`)** on **RTX 3080 Ti Laptop 16 GB** (`Inkling-2-Mini-abliterated-FIT-REFERENCE-13G-IQ3_S.gguf`, `12.76 GiB`, `fp8` KV, solo decode `--no-draft`).

Structured raw metrics and exact command lines are stored in [`kvmem-on-vs-off-256k-20261204.json`](kvmem-on-vs-off-256k-20261204.json).

---

## Executive Summary

| Setup (Same Card & Model) | Without KVMem (`262,144` ctx) | With KVMem (`B=32K, R=4K`, `262,144` ctx) | Observed Advantage |
| --- | --- | --- | --- |
| **Dense 27B (`NInfer`)**<br>RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S` (`int8` KV) | **OOM at startup (fails to launch)**<br>Weights leave `3.86 GiB` (`4,148 MiB`), while native 256K requires `8.51 GiB` (explicit capacity) or `9.80 GiB` (auto + headroom) | **Runs full 256K cleanly**<br>**573.6 tok/s** prefill · **28.7 tok/s** solo decode · **12.73 GiB** peak VRAM · **3/3 (100%)** needle recall (TTFT **2.90 s**) | Native 256K cannot start on 16 GB VRAM; KVMem keeps peak VRAM at `12.73 GiB` (>3.2 GiB free) with flat `28.7 tok/s` from 32K to 254K |
| **MoE 26.4B (`PolyStrata`)**<br>RTX 3080 Ti Laptop 16 GB · `Inkling 2 Mini IQ3_S` (`fp8` KV) | **Expert eviction & severe slowdown**<br>Resident experts drop (`3,072 -> 2,737` dynamic, or `2,269 -> 2,154` whole-KV); 256K drops to **249.4 tok/s** prefill · **18.16 tok/s** decode (`262.1 s` turn wall) | **100% experts resident (`3,072/3,072`)**<br>**677.2 tok/s** inc. prefill · **48.94 tok/s** solo decode (`96.5 s` turn wall) · **14.72 GiB** peak VRAM · **3/3 (100%)** needle recall (TTFT **1.36 s**) | **2.70× faster 256K decode** (`48.94` vs `18.16 tok/s`), **2.72× faster 256K prefill** (`677.2` vs `249.4 tok/s`), zero expert eviction |

---

## 1. Dense 27B: NInfer on RTX 5060 Ti 16 GB

- **GPU / Driver:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` total), driver `617.42`
- **Binary:** `kvmem-v0.19.1-windows-x64-nvidia-50-unified/workers/ninfer/ninfer-kvmem-server.exe` (`sha256: 433b5ee5a2f636ce443b8e1aaa49210e5167d3d9c971b615d0740609e3adf60e`)
- **Model:** `Qwen3.8-27B-GSQ-RCO-IQ3_S-vision-mtp.ninfer` (`11.91 GiB`, `10.9 GiB` weights loaded)
- **Common settings:** `--kv-dtype int8 --prefill-chunk 512 --max-concurrency 1 --no-thinking --greedy --spec none`

### Without KVMem (`--no-kvmem --max-context 262144`)

- **Arm 1A (`--kv-capacity 262144 --no-prefix-reuse`):** Peak VRAM `15.64 GiB` (`16,015 MiB`), exited at startup (`rc=1`, `15.56 s`):
  > `FATAL server failed during startup | requested Engine runtime reservation requires 9136384256 bytes, but only 4148166656 bytes are available for runtime capacity`
- **Arm 1A-auto (default `--kv-capacity auto`):** Peak VRAM `15.61 GiB` (`15,989 MiB`), exited at startup (`rc=1`, `14.81 s`):
  > `FATAL server failed during startup | minimum Engine runtime reservation requires 9444292864 bytes in addition to 1073741824 bytes of automatic headroom, but only 4148166656 bytes are available after weights`

### With KVMem (`--kvmem --max-context 262144 --kvmem-budget 32768 --kvmem-gen-reserve 4096 --kvmem-host-mib 10240 --kvmem-sessions 1`)

- **Peak VRAM:** `12.73 GiB` (`13,038 MiB`) across all 6 turns; load time `7.16 s`.

| Turn | Prompt Tokens | Cached Tokens | New Tokens | Prefill (tok/s) | Decode (tok/s) | Gen Tokens | TTFT | Wall Time | Needle Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,004 | 0 | 32,004 | 708.6 | 28.8 | 128 | 45.20 s | 49.73 s | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,110 | 32,131 | 31,979 | 566.2 | 28.7 | 128 | 56.54 s | 61.07 s | — |
| **Turn 3 (128K)** | 127,359 | 64,237 | 63,122 | 577.4 | 28.7 | 128 | 109.42 s | 114.00 s | `BETA-88219` planted |
| **Turn 4 (192K)** | 190,592 | 127,486 | 63,106 | 574.6 | 28.7 | 128 | 109.98 s | 114.58 s | — |
| **Turn 5 (256K)** | 253,855 | 190,719 | 63,136 | 573.6 | 28.7 | 128 | 110.32 s | 114.94 s | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 254,044 | 253,982 | 62 | 22.3 | 28.8 | 39 | 2.90 s | 4.31 s | **3/3 (100%)** |

---

## 2. MoE 26.4B: PolyStrata on RTX 3080 Ti Laptop 16 GB

- **GPU / Driver:** NVIDIA GeForce RTX 3080 Ti Laptop GPU 16 GB (`16,384 MiB`), driver `555.97`
- **Binary:** `v0.19.poly2` `strata-poly.exe` (`sha256: 561f04571d9331da9e792e484b0bd303c14d195d6c71bf82484298c4d11c1559`)
- **Model:** `Inkling-2-Mini-abliterated-FIT-REFERENCE-13G-IQ3_S.gguf` (`12.76 GiB`)
- **Common settings:** `--max-context 262144 --prompt-batch 512 --window 1 --no-draft --lookup 0 --kv fp8 --vram-reserve-mib 512 --ram-experts-mib -1`
- **Prefill convention:** Incremental new-token prefill rate `(prompt_tokens - reused_tokens) / prompt_seconds`, matching `strata serve:` stderr logs.

### Side-by-Side Checkpoint Progression (32K -> 256K + Recall)

| Turn (Prompt Tokens) | Without KVMem (`--kv-whole`, `2,269->2,154/3,072` experts)<br>Inc. Prefill / Decode / Expert Hit | Without KVMem (Dynamic default, `3,072->2,737/3,072` experts)<br>Inc. Prefill / Decode / Expert Hit | With KVMem (`B=32K, R=4K`, `3,072/3,072` experts)<br>Inc. Prefill / Decode / Expert Hit |
| --- | ---: | ---: | ---: |
| **Turn 1 · 32K** (31,835 tok) | 769.8 / 37.14 tok/s (`95.4%`) | 1133.5 / 48.27 tok/s (`100.0%`) | 949.7 / **49.50 tok/s** (`100.0%`) |
| **Turn 2 · 64K** (63,766 tok) | 672.4 / 33.67 tok/s (`97.5%`) | 840.7 / 39.97 tok/s (`100.0%`) | 706.2 / **46.27 tok/s** (`100.0%`) |
| **Turn 3 · 128K** (127,450 tok) | 350.3 / 25.84 tok/s (`96.1%`) | 399.0 / 26.20 tok/s (`97.6%`) | 698.5 / **43.34 tok/s** (`100.0%`) |
| **Turn 4 · 192K** (191,123 tok) | 295.0 / 20.57 tok/s (`96.0%`) | 310.3 / 21.62 tok/s (`97.4%`) | 699.8 / **44.89 tok/s** (`100.0%`) |
| **Turn 5 · 256K** (254,811 tok) | 246.8 / 18.47 tok/s (`96.1%`) | 249.4 / 18.16 tok/s (`95.0%`) | **677.2 / 48.94 tok/s** (`100.0%`) |
| **Turn 6 · 256K Recall** (254,994 tok) | Wall `7.90 s` / 19.48 tok/s (`3/3`*) | Wall `7.80 s` / 19.55 tok/s (`3/3`*) | Prompt `1.36 s` / **47.26 tok/s** (**3/3**, `512` max_new) |
| **Peak VRAM / Total Wall** | `14.70 GiB` / `802.11 s` | `14.71 GiB` / `740.02 s` | `14.72 GiB` / **`407.47 s`** |

*\*Note: Turn 6 in both Arm 2A runs used `max_new=128` (`3/3` hit); Arm 2B was first tested with `max_new=128` (truncated mid-answer at `2/3` with `ALPHA` & `BETA`) and re-run cleanly with `max_new=512` (shown in the table above, hitting `3/3` in full).*

At Turn 3 (`128K`), the dynamic non-KVMem run logs `warning: expert cache dropped from all-resident (3072 -> 2770 / 3072 experts) due to VRAM pressure`, forcing routed experts into host memory and scanning ever-longer resident KV, cutting 256K decode from `48.27 tok/s` down to `18.16 tok/s`. With KVMem (`B=32K, R=4K`), all `3,072 / 3,072` experts remain pinned in VRAM across the entire 256K session, keeping 256K decode at `48.94 tok/s` (**2.70× faster**) and Turn 5 wall time at `96.52 s` vs. `262.08 s`.

---

## Scope Notes

- Measurements reflect single-stream (`concurrency=1`) greedy runs (`temperature=0`) without speculative drafting (`--spec none` / `--no-draft`), isolating KVMem's memory and paging behavior on 16 GB consumer GPUs.
- Enabling speculative drafting (`DFlash2` on NInfer/Radiance or `dSpark` on PolyStrata) raises absolute decode throughput further when VRAM permits (see [DFlash2 integration](../dflash2-kvmem-integration.md) and [Radiance 256K comparison](../radiance/PERFORMANCE-COMPARISON.md)).
