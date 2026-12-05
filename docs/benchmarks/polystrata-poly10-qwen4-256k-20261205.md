# PolyStrata `v0.2.20-poly.10` · Qwen4-35B-A3B (`qwen4exp`) 256K Benchmark & Qualification Report (2026-12-05)

This report records the `v0.20.poly1` hardware qualification and 256K long-context benchmarks for **Qwen4-35B-A3B-UD-Q4_K_M** (`qwen4exp`, `32.77 GiB`, 2-shard GGUF, 41 layers: 30 GDN + 10 QSA full-attention + 1 embedded MTP `blk.40`) on **PolyStrata `v0.2.20-poly.10`** (`df2c3ff3002c`, patched tree `f554d16cc626436f1e87af00aa8cf18b85c74ca8`) under Windows WDDM.

Structured, sanitized raw metrics are stored in [`polystrata-poly10-qwen4-256k-20261205.json`](polystrata-poly10-qwen4-256k-20261205.json).

---

## Executive Summary

| Configuration (Qwen4-35B-A3B `UD-Q4_K_M`, `Q8_0` KV, Embedded MTP 2, Thinking `high`) | Steady 64K→256K Prefill | Steady 64K→256K Decode | 256K 3-Needle Recall | Peak VRAM | Initial GPU Experts |
| --- | ---: | ---: | --- | ---: | ---: |
| **6 GB VRAM Tier (`16K/2K`, `Prefill=256`)** (RTX 5050 35 W + `--vram-reserve-mib 2304`, `HostMiB=8192`) | **323.6–325.5 tok/s** | **33.5–37.9 tok/s** | **3/3 (100%)** · TTFT `5.28 s` · `37.3 tok/s` | **5.13 GiB** (`5.03` steady) | `763 / 10,496` (`1.4 GiB`) |
| **6 GB VRAM Tier (`32K/4K`, `Prefill=256`)** (RTX 5050 35 W + `--vram-reserve-mib 2304`, `HostMiB=12288`) | **319.9–324.8 tok/s** | **33.1–34.7 tok/s** | **3/3 (100%)** · TTFT `5.82 s` · `37.8 tok/s` | **5.18 GiB** (`5.03–5.05` steady) | `745 / 10,496` (`1.4 GiB`) |
| **8 GB VRAM Tier (`16K/2K`, `Prefill=512`)** (RTX 5050 Laptop 35 W, DXGI `7.03 GiB`, `HostMiB=12288`) | **375.5–379.2 tok/s** | **39.0–42.9 tok/s** | **3/3 (100%)** · TTFT `3.97 s` · `40.4 tok/s` | **6.66 GiB** (`6.32` steady) | `1,771 / 10,496` (`3.3 GiB`) |
| **8 GB VRAM Tier (`32K/4K`, `Prefill=256`)** (RTX 5050 Laptop 35 W, DXGI `7.03 GiB`, `HostMiB=12288`) | **323.1–327.2 tok/s** | **33.3–44.2 tok/s** | **3/3 (100%)** · TTFT `5.16 s` · `37.5 tok/s` | **6.66 GiB** (`6.28–6.30` steady) | `1,834 / 10,496` (`3.4 GiB`) |
| **16 GB VRAM Tier (`16K/2K`, `Prefill=512`)** (RTX 3080 Ti Laptop, DXGI `15.05 GiB`, `HostMiB=12288`) | **567.5–677.5 tok/s** | **49.6–60.9 tok/s** | **3/3 (100%)** · TTFT `3.20 s` · `55.3 tok/s` | **14.70 GiB** (`14.33` steady) | `6,102 / 10,496` (`11.2 GiB`) |

* **Unified 6 GB+ Console Default & Quality Preset:** Following these measurements, `PolyStrata · Speed` (`polystrata-default`, initial default) uses `Context=262144, Budget=16384, Reserve=2048, Prefill=512, HostMiB=12288, KvType=q8_0` with elastic experts headroom enabled and automatic Qwen4 model adaptation (`Q8_0` KV, embedded MTP 2 drafts, `high` reasoning effort, default alias `kvmem-polystrata-qwen4`), serving 6 GB through 16 GB+ GPUs (6 GB GPUs can lower `Prefill` to `256` if desktop VRAM is tight). `PolyStrata · Quality` (`polystrata-quality`) offers `Budget=32768, Reserve=4096, SinkTokens=10240` for broader recall and long Agent system prompts on 8 GB+ GPUs.
* **Controlled 8 GB A/B vs. Native PolyStrata (Same RTX 5050, Same Binary):**
  * **Multi-turn 256K + MTP + Thinking `high`** (`KVMem 16K+2K` vs. native `--kv-resident 32768`): **2.24x** faster 256K prefill (`375.5` vs `167.8 tok/s`), **1.89x** faster steady 64K→256K decode (`40.5` vs `21.4 tok/s`), **2.04x** shorter steady wall time (`10m 19s` vs `21m 03s`), **0 MiB** pre-pinned startup RAM, and **73.8x** more initial GPU-resident experts (`1,771` vs `24`), with both achieving **3/3 (100%)** recall (`40.4` vs `27.2 tok/s`).
  * **Single-shot 256K Speed (`--window 1 --no-draft`, `2,048` hot resident KV)**: KVMem reaches **418.3 tok/s** prefill (**2.23x–2.26x** faster than BasinKV / `--kv-resident`) and **21.75 tok/s** decode (**1.51x** vs BasinKV INT4, **2.89x** vs BasinKV INT8 default, **2.63x** vs `--kv-resident 2048`).

---

## 1. Multi-Turn 256K Ladder & 3-Needle Recall (6 GB / 8 GB / 16 GB)

All three arms execute the same 6-turn archive workload (`32K -> 64K -> 128K -> 192K -> 256K -> 256K Pure Recall`, greedy `temperature=0`, `Budget=16384`, `Reserve=2048`, `Block=32`, `Q8_0` KV, embedded MTP `window=3`, `Thinking=on`, `ReasoningEffort=high`, `PreserveThinking=true`, `--elastic-experts-headroom --elastic-headroom-mib 128 --elastic-physical-reserve-mib 512`, `--ram-experts-mib -1`). Three cold needles (`ALPHA-31415` in Batch 1 / 32K, `BETA-88219` in Batch 3 / 128K, `GAMMA-50947` in Batch 5 / 256K) are recalled verbatim in Turn 6. Prefill rates report `strata serve:` native throughput.

### 1A. 6 GB VRAM Tier (RTX 5050 Laptop 35 W + `--vram-reserve-mib 2304`, `Prefill=256`, `HostMiB=8192`)

* **Binary:** `strata-poly.exe` (`sm_120a`), 10 CPU threads, startup `7.10 s`, initial GPU experts `763 / 10,496` (`1.4 GiB`).
* **Total 6-turn wall time:** `837.58 s` (`13m 58s`); peak VRAM `5.13 GiB` (`5,254 MiB`), steady Turns 3–5 `5.03 GiB` (`5,154 MiB`); peak host KV storage `3.94 GiB` (`4.23 GB`).

| Turn | Prompt / Cached Tokens | Native Prefill | Decode | MTP Accept | TTFT | Wall Time | Peak VRAM | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,354 / 0 | 329.5 tok/s | 27.4 tok/s | 88.0% (`66/75`) | 99.81 s | 105.68 s | 5.08 GiB | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,158 / 31,836 | **323.6 tok/s** | **37.9 tok/s** | 83.2% (`89/107`) | 101.64 s | 105.88 s | 5.13 GiB | — |
| **Turn 3 (128K)** | 128,251 / 63,640 | **325.5 tok/s** | **36.2 tok/s** | 75.7% (`84/111`) | 200.35 s | 204.81 s | 5.03 GiB | `BETA-88219` planted |
| **Turn 4 (192K)** | 192,053 / 127,733 | **324.8 tok/s** | **35.6 tok/s** | 85.1% (`80/94`) | 200.08 s | 204.63 s | 5.03 GiB | — |
| **Turn 5 (256K)** | 255,298 / 191,535 | **323.6 tok/s** | **33.5 tok/s** | 81.8% (`72/88`) | 199.14 s | 203.99 s | 5.03 GiB | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 255,367 / 254,780 | 138.1 tok/s | **37.3 tok/s** | 80.5% (`153/190`) | **5.28 s** | 12.59 s | 4.61 GiB | **3/3 (100%)** |

### 1B. 8 GB VRAM Tier (RTX 5050 Laptop 35 W, DXGI `7,195 MiB`, `Prefill=512`, `HostMiB=12288`)

* **Binary:** `strata-poly.exe` (`sm_120a`), 10 CPU threads, startup `11.69 s`, initial GPU experts `1,771 / 10,496` (`3.3 GiB`).
* **Total 6-turn wall time:** `722.63 s` (`12m 03s`); peak VRAM `6.66 GiB` (`6,820 MiB`), steady Turns 3–5 `6.32–6.33 GiB`.

| Turn | Prompt / Cached Tokens | Native Prefill | Decode | MTP Accept | TTFT | Wall Time | Peak VRAM | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,354 / 0 | 386.0 tok/s | 24.1 tok/s | 88.7% (`55/62`) | 85.24 s | 91.89 s | 6.66 GiB | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,158 / 31,836 | **375.9 tok/s** | **39.0 tok/s** | 78.3% (`72/92`) | 87.52 s | 91.64 s | 6.42 GiB | — |
| **Turn 3 (128K)** | 128,251 / 63,640 | **379.2 tok/s** | **41.4 tok/s** | 80.4% (`82/102`) | 172.01 s | 175.90 s | 6.33 GiB | `BETA-88219` planted |
| **Turn 4 (192K)** | 192,053 / 127,733 | **379.0 tok/s** | **42.9 tok/s** | 86.8% (`79/91`) | 171.49 s | 175.26 s | 6.32 GiB | — |
| **Turn 5 (256K)** | 255,298 / 191,535 | **375.5 tok/s** | **39.1 tok/s** | 81.2% (`78/96`) | 171.72 s | 175.88 s | 6.32 GiB | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 255,367 / 254,780 | 192.9 tok/s | **40.4 tok/s** | 84.7% (`171/202`) | **3.97 s** | 12.06 s | 5.90 GiB | **3/3 (100%)** |

### 1C. 16 GB VRAM Tier (RTX 3080 Ti Laptop, DXGI `15,407 MiB`, `Prefill=512`, `HostMiB=12288`)

* **Binary:** `strata-poly.exe` (`sm_86`), 9 CPU threads, startup `46.86 s`, initial GPU experts `6,102 / 10,496` (`11.2 GiB`).
* **Total 6-turn wall time:** `424.97 s` (`7m 05s`); peak VRAM `14.70 GiB` (`15,054 MiB`), steady Turns 3–5 `14.33 GiB` (`14,676 MiB`).

| Turn | Prompt / Cached Tokens | Native Prefill | Decode | MTP Accept | TTFT | Wall Time | Peak VRAM | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Turn 1 (32K)** | 32,354 / 0 | 788.9 tok/s | 16.7 tok/s | 88.4% (`84/95`) | 41.81 s | 51.41 s | 14.70 GiB | `ALPHA-31415` planted |
| **Turn 2 (64K)** | 64,158 / 31,836 | **567.5 tok/s** | **49.6 tok/s** | 75.0% (`72/96`) | 58.38 s | 61.63 s | 14.42 GiB | — |
| **Turn 3 (128K)** | 128,251 / 63,640 | **653.3 tok/s** | **56.2 tok/s** | 72.9% (`86/118`) | 100.11 s | 103.00 s | 14.33 GiB | `BETA-88219` planted |
| **Turn 4 (192K)** | 192,053 / 127,733 | **677.5 tok/s** | **52.5 tok/s** | 83.9% (`78/93`) | 96.29 s | 99.42 s | 14.33 GiB | — |
| **Turn 5 (256K)** | 255,298 / 191,535 | **670.2 tok/s** | **60.9 tok/s** | 72.4% (`76/105`) | 96.97 s | 99.67 s | 14.33 GiB | `GAMMA-50947` planted |
| **Turn 6 (256K Recall)** | 255,367 / 254,780 | 277.4 tok/s | **55.3 tok/s** | 77.0% (`197/256`) | **3.20 s** | 9.84 s | 13.94 GiB | **3/3 (100%)** |

### 1D. Quality Budget Validation (`32K / 4K`, `Prefill=256` on RTX 5050 6 GB Sim & 8 GB Native)

Doubling the active GPU KV window from `16K / 2K` to `32K / 4K` adds only ~`192 MiB` of `q8_0` KV on Qwen4 (`544 bytes/row` across 10 full-attention layers), absorbed cleanly by the VRAM pressure guard (`arena` trims from `768 -> 576 MiB` on simulated 6 GB and `1,920 -> 1,856 MiB` on native 8 GB). Conversations within `32K` stay 100% resident with zero eviction (Turn 1 prefill improves to `364.7–369.9 tok/s`), and steady 128K–256K throughput stays within ~1% of `16K/2K` at the same `Prefill=256`.

| Arm (`Budget=32768, Reserve=4096, Prefill=256, HostMiB=12288`) | Steady 128K→256K Prefill | Steady 128K→256K Decode | Turn 6 256K Recall | Peak / Steady VRAM | Steady Expert Arena |
| --- | ---: | ---: | --- | ---: | ---: |
| **RTX 5050 6 GB Sim** (`--vram-reserve-mib 2304`, `745` initial experts) | **319.9–324.8 tok/s** | **33.1–34.7 tok/s** | **3/3** · TTFT `5.82 s` · `37.8 tok/s` (`88.9%` MTP) | **5.18 / 5.03–5.05 GiB** | `576 MiB` |
| **RTX 5050 8 GB Native** (`--vram-reserve-mib 256`, `1,834` initial experts) | **323.1–327.2 tok/s** | **33.3–44.2 tok/s** | **3/3** · TTFT `5.16 s` · `37.5 tok/s` (`88.3%` MTP) | **6.66 / 6.28–6.30 GiB** | `1,856 MiB` |

---

## 2. Controlled 8 GB Comparison: KVMem vs. Native PolyStrata (`--kv-resident` & `BasinKV`)

All runs below executed on the same RTX 5050 Laptop 8 GB (`31.44 GiB` host RAM, Windows 11 WDDM, DXGI budget `7,195 MiB`), same `strata-poly.exe` (`sm_120a`), same `Qwen4-35B-A3B-UD-Q4_K_M` weights, and `--ram-experts-mib -1` to keep host expert mapping identical across arms.

### 2A. Multi-Turn 256K + Embedded MTP + Thinking `high`

| Metric | KVMem Default (`B=16K, R=2K`, `Q8_0`) | Native `--kv-resident 32768` (`Q8_0`) | KVMem Advantage |
| --- | ---: | ---: | ---: |
| **256K Prefill** | **375.5 tok/s** | 167.8 tok/s | **2.24x faster** |
| **Steady 64K→256K Decode Avg** | **40.5 tok/s** | 21.4 tok/s | **1.89x faster** |
| **Steady 64K→256K Total Wall** | **10m 19s** (`619 s`) | 21m 03s (`1,263 s`) | **2.04x shorter** |
| **6-Turn Total Wall** | **12m 03s** (`723 s`) | 22m 52s (`1,372 s`) | **1.90x shorter** |
| **Initial GPU-Resident Experts** | **1,771 / 10,496** | 24 / 10,496 | **73.8x** |
| **256K 3-Needle Recall** | **3/3 (100%)** (`40.4 tok/s`) | 3/3 (100%) (`27.2 tok/s`) | **1.49x recall decode** |

### 2B. Single-Shot 256K Speed Benchmark (`256,000` Prompt + `64` Decode, `--window 1 --no-draft`, `2,048` Resident KV)

Common flags: `--max-context 262144 --prompt-batch 1024 --window 1 --no-draft --lookup 0 --vram-reserve-mib 256 --ram-experts-mib -1 --eos-ids 99999999 --max-new 64`.

| Arm | 256K Prefill | 256K Decode | Total Wall | Initial GPU Experts | Startup Pinned RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **KVMem (`q8_0`, `B=2048, R=1024`)** | **418.3 tok/s** | **21.75 tok/s** | **628.34 s** (`10m 28s`) | **1,775 / 10,240** (`3.3 GiB`) | **0 MiB** |
| **BasinKV (`sphere + wht_int4`, `resident=2048`)** | 187.6 tok/s | 14.38 tok/s | 1,379.55 s (`23m 00s`) | 1,073 / 10,240 (`2.0 GiB`) | 1,320 MiB |
| **BasinKV (`quest + int8` default, `resident=2048`)** | 185.1 tok/s | 7.52 tok/s | 1,398.89 s (`23m 19s`) | 327 / 10,240 (`0.6 GiB`) | 2,600 MiB |
| **Native `--kv-resident 2048` (`q8_0`)** | 187.0 tok/s | 8.27 tok/s | 1,384.56 s (`23m 05s`) | 138 / 10,240 (`0.3 GiB`) | ~2,720 MiB |

*Architectural scope note:* At short context (8K), BasinKV prefill is faster (`428–475` vs `267 tok/s`) because native `read_native` batches layers across the full prompt without bounded append eviction. At 256K, BasinKV's exact $O(N^2)$ prefill and per-token PCIe retrieval degrade sharply, while KVMem holds $O(N)$ linear prefill and zero pre-pinned startup RAM—preserving GPU headroom for MoE routed experts on 6–8 GB consumer GPUs.

---

## 3. RTX 3080 Ti Functional Qualification Summary

All additional `qwen4exp` and regression checks passed on RTX 3080 Ti Laptop (`sm_86`):

1. **Incompatible Flag Guards (`4/4` PASS):** Startup cleanly rejects `--kvmem-budget` combined with `--basinkv`, `--kv-resident`, `--kv q4_0`, or external `--draft-model` / `--dflash2`.
2. **`Q8_0` KV + Embedded MTP HTTP Recall (PASS):** `KVMEM_REUSE`, `KVMEM_QUERY`, bounded replay, and exact cold needle recall verified via `/v1/chat/completions`.
3. **`F16` KV `Concurrency=2` Session Isolation (PASS):** Two concurrent Qwen4 sessions maintain isolated history and independent cold-token recall without cross-talk.
4. **NVMe SSD Spill & Restore under `220 MiB` Host Quota (PASS):** Turn 1 spilled `104.0 MB` to SSD; Turn 2 reused `11,931 / 11,963` tokens, read `31.2 MB` back (`359.1 MB` written total, `errors=0`), and recalled `EMERALD-SSD-6204` verbatim in `1.82 s`.
5. **Qwen3.6 Regression (PASS):** `qwen35moe` snapshot reuse and embedded MTP verified green on the `poly.10` build.
