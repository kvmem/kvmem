# 256K Long-Context on 16 GB VRAM: Without KVMem vs. With KVMem (2026-12-04)

This report records controlled, same-GPU, same-model 256K long-context A/B comparisons contrasting **KVMem disabled (native execution)** against **KVMem enabled (32K GPU working-set budget + 4K generation reserve)** across two representative 16 GB consumer setups—including a direct same-base comparison of **Solo (`--spec none`) vs. Adaptive MTP vs. DFlash2-5** on RTX 5060 Ti 16 GB:

1. **Dense 27B (`NInfer v0.19.1`)** on **RTX 5060 Ti 16 GB** (`Qwen3.8-27B GSQ-RCO IQ3_S`, `int8` KV; comparing `--no-kvmem` OOM vs. KVMem Solo, Adaptive MTP, and DFlash2-5 `Q3_K_M` with `--ngram-draft-tokens 0`).
2. **MoE 26.4B (`PolyStrata v0.19.poly2`)** on **RTX 3080 Ti Laptop 16 GB** (`Inkling-2-Mini-abliterated-FIT-REFERENCE-13G-IQ3_S.gguf`, `12.76 GiB`, `fp8` KV, solo decode `--no-draft`).

Structured raw metrics and exact command lines are stored in [`kvmem-on-vs-off-256k-20261204.json`](kvmem-on-vs-off-256k-20261204.json).

---

## Executive Summary

| Setup (Same Card & Model) | Without KVMem (`262,144` ctx) | With KVMem (`B=32K, R=4K`, `262,144` ctx) | Observed Advantage |
| --- | --- | --- | --- |
| **Dense 27B (`NInfer v0.19.1`)**<br>RTX 5060 Ti 16 GB · `Qwen3.8-27B GSQ-RCO IQ3_S` (`int8` KV) | **OOM at startup (fails to launch)**<br>Weights leave `3.86 GiB` (`4,148 MiB`), while native 256K requires `8.51 GiB` (explicit cap) or `9.80 GiB` (auto + headroom) | **Solo:** `28.7 tok/s` (`12.73 GiB`)<br>**Adaptive MTP (★ Fastest):** **`52.2 tok/s`** at 254K (`49.4` avg, `78.6` recall · `13.50 GiB`)<br>**DFlash2-5 (`Q3_K_M`):** `49.4 tok/s` at 254K (`43.1` avg, `51.2` recall · `14.40 GiB`) | Native 256K cannot launch; KVMem completes 256K + **3/3 (100%)** recall, and **Adaptive MTP beats DFlash2-5** (`1.82×` vs. Solo, `0.90 GiB` less VRAM) |
| **MoE 26.4B (`PolyStrata v0.19.poly2`)**<br>RTX 3080 Ti Laptop 16 GB · `Inkling 2 Mini IQ3_S` (`fp8` KV) | **Expert eviction & severe slowdown**<br>Resident experts drop (`3,072 -> 2,737` dynamic, or `2,269 -> 2,154` whole-KV); 256K drops to **249.4 tok/s** prefill · **18.16 tok/s** decode (`262.1 s` turn wall) | **100% experts resident (`3,072/3,072`)**<br>**677.2 tok/s** inc. prefill · **48.94 tok/s** solo decode (`96.5 s` turn wall) · **14.72 GiB** peak VRAM · **3/3 (100%)** recall (TTFT **1.36 s**) | **2.70× faster 256K decode** (`48.94` vs `18.16 tok/s`), **2.72× faster 256K prefill** (`677.2` vs `249.4 tok/s`), zero expert eviction |

---

## 1. Dense 27B: NInfer on RTX 5060 Ti 16 GB (OOM vs. Solo vs. MTP vs. DFlash2)

- **GPU / Driver:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` total), driver `617.42`
- **Binary:** `kvmem-v0.19.1-windows-x64-nvidia-50-unified/workers/ninfer/ninfer-kvmem-server.exe` (`sha256: 433b5ee5a2f636ce443b8e1aaa49210e5167d3d9c971b615d0740609e3adf60e`)
- **Target Model Base:** `Qwen3.8-27B-GSQ-RCO-IQ3_S-vision-mtp.ninfer` (`11.91 GiB`, `10.9 GiB` weights); DFlash2 uses `Qwen3.8-27B-IQ3_S-vision-mtp-dflash2-q3.ninfer` (`13.13 GiB`), verified in `preparation.json` (`existing_objects_verified: 1183, existing_bytes_unchanged: true`) to contain the exact same GSQ-RCO IQ3_S target/vision/MTP weights plus `Anbeeld/Qwen3.8-27B-DFlash2-GGUF` (`Q3_K_M`).
- **Common settings:** `--kv-dtype int8 --prefill-chunk 512 --max-concurrency 1 --no-thinking --greedy`, KVMem arms use `--kvmem --max-context 262144 --kvmem-budget 32768 --kvmem-gen-reserve 4096 --kvmem-host-mib 10240 --kvmem-sessions 1`, and speculative arms explicitly pass `--ngram-draft-tokens 0` to isolate pure neural drafting.

### Mode Comparison Summary

| Mode | Speculative Flags | Peak VRAM | Turns 1–5 Avg Decode | Turn 5 (254K) Prefill / Decode | Speedup vs. Solo (254K / Avg) | Turns 1–5 Draft Accept | Turn 6 Recall (254K) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Without KVMem** (`--no-kvmem`) | `--spec none` | `15.64 GiB` (OOM) | — | **Startup OOM (`rc=1`)** | — | — | Unable to launch |
| **KVMem · Solo** | `--spec none` | **`12.73 GiB`** (`13,038 MiB`) | `28.7 tok/s` | `573.6` / `28.7 tok/s` | `1.00×` / `1.00×` | — | TTFT `2.86 s` · `28.8 tok/s` · **3/3** |
| **KVMem · Adaptive MTP (★ Winner)** | `--spec mtp --draft-tokens 4 --adaptive-mtp --ngram-draft-tokens 0` | **`13.50 GiB`** (`13,824 MiB`) | **`49.4 tok/s`** | `568.8` / **`52.2 tok/s`** | **`1.82×`** / **`1.72×`** | **`52.5%`** (`391/745`) | TTFT `3.00 s` · **`78.6 tok/s`** (`96.7%`) · **3/3** |
| **KVMem · DFlash2-5 (`Q3_K_M`)** | `--spec dflash2 --draft-tokens 5 --ngram-draft-tokens 0` | `14.40 GiB` (`14,742 MiB`) | `43.1 tok/s` | `569.6` / `49.4 tok/s` | `1.72×` / `1.50×` | `29.7%` (`377/1,271`) | TTFT **`2.61 s`** · `51.2 tok/s` (`40.0%`) · **3/3** |

**Why Adaptive MTP won on this 256K GSQ-RCO IQ3_S workload:** With `--ngram-draft-tokens 0`, adaptive MTP (`3..4` drafts) maintained `48.4%–57.0%` neural draft acceptance (`96.7%` on short-phrase recall) while adding only `+0.77 GiB` over Solo (`13.50 GiB` peak). Meanwhile, the `Q3_K_M` DFlash2 companion (`29.7%` draft acceptance across the structured audit turns) used `+0.90 GiB` more VRAM (`14.40 GiB`) and trailed MTP across every single turn. *(Note: On agent tool-calling workloads using standard `IQ3_S` + `Q4_K_M` DFlash2 + thinking enabled in [DFlash2 integration](../dflash2-kvmem-integration.md), DFlash2-5 reached `62.1 tok/s` tool decode / `67.5–84.3` final at `14.83 GiB` peak VRAM.)*

### Without KVMem (`--no-kvmem --max-context 262144`)

- **Arm 1A (`--kv-capacity 262144 --no-prefix-reuse`):** Peak VRAM `15.64 GiB` (`16,015 MiB`), exited at startup (`rc=1`, `15.56 s`):
  > `FATAL server failed during startup | requested Engine runtime reservation requires 9136384256 bytes, but only 4148166656 bytes are available for runtime capacity`
- **Arm 1A-auto (default `--kv-capacity auto`):** Peak VRAM `15.61 GiB` (`15,989 MiB`), exited at startup (`rc=1`, `14.81 s`):
  > `FATAL server failed during startup | minimum Engine runtime reservation requires 9444292864 bytes in addition to 1073741824 bytes of automatic headroom, but only 4148166656 bytes are available after weights`

### Arm 1B: With KVMem · Solo (`--spec none`, Peak `12.73 GiB`, Load `7.16 s`)

| Turn | Prompt Tokens | Cached Tokens | New Tokens | Prefill (tok/s) | Decode (tok/s) | Gen Tokens | TTFT | Wall Time | Needle Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,004 | 0 | 32,004 | 708.6 | 28.8 | 128 | 45.20 s | 49.73 s | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,110 | 32,131 | 31,979 | 566.2 | 28.7 | 128 | 56.54 s | 61.07 s | — |
| **Turn 3 (128K)** | 127,359 | 64,237 | 63,122 | 577.4 | 28.7 | 128 | 109.42 s | 114.00 s | `BETA-88219` planted |
| **Turn 4 (192K)** | 190,592 | 127,486 | 63,106 | 574.6 | 28.7 | 128 | 109.98 s | 114.58 s | — |
| **Turn 5 (256K)** | 253,855 | 190,719 | 63,136 | 573.6 | 28.7 | 128 | 110.32 s | 114.94 s | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 254,044 | 253,982 | 62 | 22.3 | 28.8 | 39 | 2.86 s | 4.31 s | **3/3 (100%)** |

### Arm 1C: With KVMem · Adaptive MTP (`--spec mtp --draft-tokens 4 --adaptive-mtp --ngram-draft-tokens 0`, Peak `13.50 GiB`, Load `8.71 s`)

| Turn | Prompt Tokens | Cached Tokens | New Tokens | Prefill (tok/s) | Decode (tok/s) | Accept | TTFT | Wall Time | Needle Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,004 | 0 | 32,004 | 703.7 | **46.7** | 48.4% (`75/155`) | 45.51 s | 48.38 s | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,110 | 32,131 | 31,979 | 560.1 | **47.5** | 50.0% (`76/152`) | 57.15 s | 59.96 s | — |
| **Turn 3 (128K)** | 127,359 | 64,237 | 63,122 | 572.1 | **48.4** | 51.7% (`77/149`) | 110.44 s | 113.22 s | `BETA-88219` planted |
| **Turn 4 (192K)** | 190,592 | 127,486 | 63,106 | 570.2 | **52.5** | 55.8% (`82/147`) | 110.82 s | 113.39 s | — |
| **Turn 5 (256K)** | 253,855 | 190,719 | 63,136 | 568.8 | **52.2** | 57.0% (`81/142`) | 111.18 s | 113.77 s | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 254,044 | 253,982 | 62 | 21.2 | **78.6** | 96.7% (`29/30`) | 3.00 s | 3.56 s | **3/3 (100%)** |

### Arm 1D: With KVMem · DFlash2-5 (`--spec dflash2 --draft-tokens 5 --ngram-draft-tokens 0`, Peak `14.40 GiB`, Load `9.27 s`)

| Turn | Prompt Tokens | Cached Tokens | New Tokens | Prefill (tok/s) | Decode (tok/s) | Accept | TTFT | Wall Time | Needle Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,004 | 0 | 32,004 | 696.3 | 44.5 | 32.0% (`77/241`) | 45.99 s | 49.00 s | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,110 | 32,131 | 31,979 | 562.1 | 39.7 | 25.5% (`71/278`) | 56.94 s | 60.29 s | — |
| **Turn 3 (128K)** | 127,359 | 64,237 | 63,122 | 572.9 | 41.9 | 28.4% (`74/261`) | 110.29 s | 113.51 s | `BETA-88219` planted |
| **Turn 4 (192K)** | 190,591 | 127,486 | 63,105 | 570.4 | 41.2 | 27.4% (`73/266`) | 110.79 s | 114.05 s | — |
| **Turn 5 (256K)** | 253,854 | 190,718 | 63,136 | 569.6 | 49.4 | 36.4% (`82/225`) | 111.01 s | 113.75 s | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 254,043 | 253,981 | 62 | 24.3 | 51.2 | 40.0% (`26/65`) | 2.61 s | 3.45 s | **3/3 (100%)** |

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

- All 256K A/B arms use single-stream (`concurrency=1`) greedy decoding (`temperature=0`, `--no-thinking`). NInfer speculative arms disable n-gram copy (`--ngram-draft-tokens 0`) to isolate pure neural speculative speedups; enabling n-gram drafting or `dSpark` on PolyStrata can yield additional speedups depending on output repetitiveness.
