# NInfer 262K on two RTX 3080 20 GB (sm_86, no P2P): KV budget ladder, drafting and concurrency (2026-12-07)

This report records a 262,144-token ladder on **NInfer** built for `sm_86` from two RTX 3080 20 GB
cards that have no peer-to-peer access, with `int8` KV, KVMem windows, DFlash2 drafting and a resident
vision tower moved to host memory. The build and launch recipe is in
[the Ampere dual-GPU runbook](../ninfer-ampere-dual-gpu-262k.md).

Structured raw metrics and the exact argv per arm are stored in
[`ninfer-ampere-dual-3080-262k-20261207.json`](ninfer-ampere-dual-3080-262k-20261207.json).

The purpose is to answer three questions for this hardware class, rather than to publish a peak
number: **how a 262K context is divided between lanes**, **what drafting width pays off**, and **what
tensor parallelism does and does not buy when the cards cannot talk to each other directly**.

---

## Executive Summary

| Question | Answer measured here | Evidence |
| --- | --- | --- |
| Does 262K fit on 2 × 20 GB? | Yes, with `int8` KV and an explicit KVMem ladder. Single-lane 262K window, 2-lane 131K window, 4-lane 61K window, all on the same 262,144-token pool (4-lane uses `245760`). | §2, §3 |
| What does the window cost at depth? | At 248K of history, the 64K KVMem window decodes at **120.98 tok/s** against **71.01 tok/s** for a native full-window run on the same build. The window is what keeps depth affordable. | §3 |
| Is tensor parallelism a speed feature here? | Not for bandwidth. One token takes **29.8 ms** without drafting, which works out to 738–785 GB/s of weight movement against a 760 GB/s single-card peak, so the pair sits near one card's bandwidth grade. Read TP here as a capacity feature. | §7 |
| Best drafting width? | **7** for new-code workloads, **15** for high-acceptance rewrites. Round time steps up between 7 and 10 drafts (37 ms → 50 ms), so the token gain beyond 7 does not pay for the longer round. | §4 |
| Is n-gram drafting worth leaving on? | No. Turning it off is worth **+7.6%** at 17K and never loses. | §5 |

---

## 1. Hardware, binary and model

- **GPU / Driver:** 2 × NVIDIA GeForce RTX 3080 20 GB (`20,480 MiB` each), driver `580.196.07`,
  `sm_86`, PCIe 4.0 ×16, **`peer access: none`** between devices 0 and 1.
- **Host:** 32-core Threadripper PRO 5955WX, 125 GiB RAM. A third card (RTX A3000 Laptop) is present
  and deliberately kept out of the process with `CUDA_VISIBLE_DEVICES`.
- **Binary:** self-built `apps/ninfer-serve`, build id `d0da397-dirty`,
  `sha256:b09b742644885c41b3890850aa0839d8e68c570263eab20f439efc1afdca068c` (857 MB), CUDA 13.2
  (`13.2.86`), GCC 13.3.0, CMake 3.28.3, Ninja 1.11.1, `CMAKE_CUDA_ARCHITECTURES=86`, Release.
- **Engine pin:** NInfer at `d0da39796697b79fd08fc570e1781d75943dddb1` plus the KVMem patch series
  whose prepared tree is `10f9fa4feb9191f604e813bb7ec20f9de05e5b2e`; KVMem core built from the same
  superproject. `sm_86` builds use the `mma.sync` compatibility path (`NINFER_SM8X_COMPAT=1`).
- **Model:** `Qwen3.8-27B-Coder390-EfficientThink-W4A4-W8A8-MTP-DFlash2.ninfer`,
  `23,773,675,264` bytes, `sha256:cccfbf0ba3ec4e86837e8e6481ec32ee3e10636633e421429f19ea3ea97926e2`
  (NVFP4 W4A4/W8A8, text + vision + MTP + DFlash2).
- **Common settings unless a row says otherwise:** `--kv-dtype int8`, `--gdn-state-fp16`,
  `--tensor-parallel --tensor-attention heads --tensor-split 0.5,0.5`, `--nvfp4-w4a8-int`,
  `--embedding-residency host`, `--spec dflash2 --draft-tokens 7 --lm-head-draft`,
  `--ngram-draft-tokens 0`, `--no-thinking`, `--device-profile auto`, `temperature=0`, greedy,
  single request, non-streaming.

The two measurement series in this report were taken on 2026-11-08 and 2026-11-09 on the same
machine and the same binary. They are reported separately where their prompt sets or KV settings
differ, and rows are never averaged across the two series.

## 2. The KV budget ladder

With KVMem on, `--kv-capacity` must be explicit and equal to `(budget + reserve) × concurrency`. The
three tiers below divide the same pool; they are the configurations actually launched.

| Tier | Concurrency | Budget | Reserve | `--kv-capacity` | Sessions | Full-attention window per lane |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single session | 1 | 245,760 | 16,384 | 262,144 | 1 | 262,144 |
| Balanced (recorded default) | 2 | 114,688 | 16,384 | 262,144 | 2 | 131,072 |
| Throughput | 4 | 45,056 | 16,384 | 245,760 | 4 | 61,440 |

The 4-lane tier cannot use 262,144: at `--kv-capacity 262144` the run missed by roughly 174 MiB and
refused to start, so the pool was set to 245,760. The identity makes that boundary predictable.

## 3. Decode at depth: KVMem window vs. native full window

Both rows are `int8`, 262,144-token logical context, DFlash2 with 7 drafts, thinking disabled,
single request, and **both resume from a cached prefix** — they are continuations over a long
history, not cold starts.

| Configuration | Decode | Draft accept | Tokens / round | Round | Prefill on that request | Source |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| KVMem, 64K window | **120.98 tok/s** | 62.5% | 5.35 | 44.22 ms | 175.8 tok/s | `bench/final-248k.jsonl:2` |
| Native, full 262K window | 71.01 tok/s | 57.6% | 5.03 | 70.87 ms | 597.1 tok/s | `bench/int8-231k.jsonl:2` |

The window row runs attention over the 64K selected history while the rest of the 248K history stays
in host memory; the native row runs attention over all 248K. The 1.70× decode difference is the price
of full coverage, not an engine regression — both arms are the same build and the same weights.

Nominal decode for the shipping configuration, for reference: 135.27 tok/s on a short prompt,
135.43 tok/s at 17K, and 120.98 tok/s at 248K of history (`bench/deploy-final.jsonl:1`,
`bench/deploy-final.jsonl:2`, `bench/final-248k.jsonl:2`).

## 4. Drafting: backend and width

Same tensor-parallel 262K configuration, `rk8v4` KV, thinking disabled, one request per cell. Short
prompts emit 512 tokens; the 17K cell emits 256.

| Draft backend | Short · code | Short · algorithm | 17K document | Accept (short · code) |
| --- | ---: | ---: | ---: | ---: |
| **DFlash2, 7 drafts (adopted)** | **129.96** | **142.88** | 127.50 | 56.3% |
| DFlash2, 5 drafts | 124.84 | 132.51 | **131.53** | 67.1% |
| MTP, 4 drafts | 93.63 | 95.78 | 93.97 | 60.6% |
| MTP, 3 drafts | 93.91 | 92.86 | 91.97 | 74.6% |
| MTP, 5 drafts | 86.96 | 90.01 | 98.21 | 46.9% |
| MTP, 3 drafts + adaptive | 92.56 | 92.00 | 90.59 | 74.6% |

DFlash2 is the better backend on this model and stays so at depth. MTP remains a usable fallback but
its ceiling is 23–33% lower across the three cells. Adaptive MTP did not help.

A separate no-speculation run reached 33.55 tok/s on the short prompt and 32.00 tok/s at 17K, but with
thinking **enabled** and `rk8v4` KV, so it is a different configuration and is not divided against the
rows above.

Width was swept across the full supported range on the second series (`int8` + KVMem, 64K window,
thinking disabled, two greedy repeats per cell, spread under 0.4%):

| Drafts | New code, tok/s | Tokens / round | Round | Algorithm task, tok/s | Tokens / round | Round |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 101.72 | 3.60 | 35.4 ms | 119.84 | 4.29 | 35.8 ms |
| 5 | 109.34 | 3.87 | 35.4 ms | 134.58 | 4.82 | 35.8 ms |
| 6 | 114.53 | 4.29 | 37.5 ms | 132.10 | 5.01 | 37.9 ms |
| **7** | **114.43** | 4.26 | 37.2 ms | **156.67** | 5.87 | 37.5 ms |
| 10 | 90.69 | 4.56 | 50.3 ms | 130.78 | 6.64 | 50.8 ms |
| 12 | 90.22 | 4.73 | 52.4 ms | 144.43 | 7.63 | 52.8 ms |
| 15 | 87.18 | 4.78 | 54.8 ms | 128.39 | 7.10 | 55.3 ms |

The useful signal is the round time, not the token rate. It is **not** a smooth cost per draft: 4–5
drafts run a round in about 35 ms, 6–7 in about 37 ms, and 10 or more in 50–55 ms. The jump sits
between 7 and 10 drafts and looks like a change of kernel path rather than a per-row cost — within
the 4–7 band one more draft is worth roughly 0.6 ms, and within the 10–15 band under 1 ms, while the
7 → 10 step alone costs 13 ms. Above 7 drafts the round grows faster than the tokens it carries, so
the token rate falls even though tokens per round keeps rising.

The exception is a workload with very high draft acceptance. On a whole-file rewrite task, the same
build decoded at **206.5 tok/s** with 7 drafts and **229.1 tok/s** with 15 (+10.9%), while new-code
generation at 15 drafts fell to 87.2 tok/s against 114.4 tok/s at 7 (-23.8%). The engine has no
per-request width, so this is a service-level trade-off, not a free win.

## 5. n-gram drafting

The n-gram copy drafter runs alongside DFlash2. It was measured on the `int8` + KVMem configuration
with DFlash2 at 7 drafts and thinking disabled:

| `--ngram-draft-tokens` | Short · code | Short · algorithm | 17K | 17K prefill |
| ---: | ---: | ---: | ---: | ---: |
| **0 (adopted)** | **135.14** | **146.55** | **134.83** | 1,399.6 tok/s |
| 15 (engine default) | 133.99 | 144.33 | 125.36 | 1,377.0 tok/s |
| 31 | 132.72 | 145.39 | 120.86 | 1,365.6 tok/s |
| 63 | 131.08 | 140.35 | 111.98 | 1,363.1 tok/s |

Turning it off is worth +7.6% at 17K on this model, because DFlash2 already covers the copy-heavy
cases. The same change also reduced reported KV runtime from 2.73 GiB to 2.25 GiB in a
single-observation comparison; that side effect is not independently reproduced here.

## 6. Concurrency

Aggregate throughput is end-to-end: total emitted tokens divided by the wall clock of the whole
concurrent request set, so admission and time-to-first-token are included. Long-output arms force
68,000 tokens per lane with a repeat-suppression-free instruction, which keeps every lane generating
for the whole window.

| Workload per lane | Lanes | Aggregate | Per lane |
| --- | ---: | ---: | ---: |
| 68,000 tok | 1 | 189.79 tok/s | 189.8 |
| 68,000 tok | 2 | 261.49 tok/s | 130.7 |
| 68,000 tok | 4 | **360.55 tok/s** | 90.1 |
| 8,192 tok | 1 | 206.35 tok/s | 206.3 |
| 8,192 tok | 2 | 279.11 tok/s | 139.6 |
| 8,192 tok | 4 | 339.32 tok/s | 84.8 |
| 512 tok | 4 (7 drafts) | 232.73 tok/s | 58.2 |
| 512 tok | 4 (5 drafts) | 196.92 tok/s | 49.2 |
| 256 tok | 2 | 146.29 tok/s | 73.1 |

Two things follow. Long outputs scale better than short ones (1.90× at four lanes for 68K outputs
against 1.64× for 8K), because admission and first-token cost is amortised over more tokens. And the
aggregate figure depends heavily on output length, so "four-lane aggregate throughput" is only
meaningful with the per-lane output length attached: 360.55 and 232.73 tok/s are the same machine and
the same tier.

Per lane, the full-attention window shrinks as lanes rise, per §2 — at four lanes each lane keeps a
61K window and anything deeper is served through KVMem's paged history.

## 7. Why tensor parallelism does not add bandwidth here

The cards have no peer-to-peer path (`peer access: none` between devices 0 and 1), so every
cross-card transfer goes through host memory. The primary observation is a wall-clock one: the
no-speculation run emits one token per round at **29.8 ms** (`ms_per_round`, no drafting), so a token
cannot be produced faster than one pass over the weights allows.

Turning that into a bandwidth figure is a derived cross-check, and it is only as precise as the weight
figure it uses — 20.5 GiB versus the engine's reported 21.8 GiB spans roughly 738–785 GB/s:

```
22.01 GB / 0.0298 s ≈ 738 GB/s        (20.5 GiB basis)
23.41 GB / 0.0298 s ≈ 785 GB/s        (21.8 GiB reported)
                                        vs 760 GB/s single-card peak
```

Both estimates land within about ±5% of a single card's peak, so the defensible reading is that the
pair moves weights at roughly the rate of **one** card: the second card contributes capacity and a
smaller per-card weight footprint, not additional read bandwidth. This is consistent with why the
ladder in §2 matters and why layer-pipeline splitting, which is strictly slower (about 1.55× in the
same series), does not recover anything.

The uncertainty here is real and worth stating: there is no counter-based proof that the two cards
serialise their weight reads. The bandwidth numbers are arithmetic on measured per-token time, not a
hardware measurement. Treat the conclusion as "this pair is pinned near one card's bandwidth grade",
not as a decomposition of where the time goes.

## 8. Prefill

Prefill is not linear in context, and the knobs that help short prompts barely move long ones.

| Configuration | Prompt | Prefill | TTFT |
| --- | ---: | ---: | ---: |
| `--prefill-chunk 1024` (baseline) | 17,044 | 1,360.0 tok/s | 12.6 s |
| `--prefill-chunk 2048` | 17,044 | 1,380.0 tok/s | 12.4 s |
| **`--prefill-chunk 4096`** | 17,044 | **1,390.0 tok/s** | **12.3 s** |
| `NINFER_PROMPT_FAST=1` | 17,044 | 1,350.0 tok/s | 12.6 s |
| `NINFER_GDN_TWO_STAGE=1` | 17,044 | 1,360.0 tok/s | 12.5 s |
| `NINFER_PROMPT_SPLITS=4` | 17,044 | 1,350.0 tok/s | 12.7 s |

Chunk 1024 → 4096 is **+2.21%** at 17K. The same knob on a 130K prompt is worth only **+0.55%**:

| Configuration | Prefill at 130,094 tok | TTFT |
| --- | ---: | ---: |
| Baseline, chunk 1024 | 1,153.97 tok/s | 112.7 s |
| `--fast-prefill-kernel` | 1,135.55 tok/s | 114.6 s |
| `--fast-prefill-kernel --prefill-chunk 4096` | 1,160.32 tok/s | 112.1 s |
| `--prefill-cublas --prefill-chunk 4096` | 1,160.57 tok/s | 112.1 s |
| All three | 1,161.71 tok/s | 112.0 s |

Neither `--fast-prefill-kernel` nor `--prefill-cublas` is worth adopting on this machine: alone the
fast-prefill kernel loses 1.6%, and everything together stays within noise of chunking alone.

A 248K cold prefill runs at 911.5 tok/s with a 272.9 s TTFT. The same prefix on a second request hits
the prefix cache and returns in **1.3 s**, which is what makes iterative agent traffic usable at this
depth at all.

## 9. Long-context recall

Access-code recall, 3 codes per prompt, maximum 24 output tokens, substring match of the whole answer.

| Configuration | Prompt | Cached | Decode | Result |
| --- | ---: | ---: | ---: | --- |
| `int8`, full window | 130,094 | 0 | 57.17 tok/s | 3/3 |
| `int8`, KVMem 64K window | 248,183 | 3 | 65.14 tok/s | 3/3 |
| `int8`, full window | 248,186 | 0 | 39.94 tok/s | 3/3 |
| `rk8v4`, full window | 130,094 | 0 | 57.52 tok/s | 3/3 |
| `rk8v4`, full window | 231,802 | 16,384 | 50.35 tok/s | 3/3 |
| `rk8v4`, full window | 231,802 | 16,384 | 54.42 tok/s | 3/3 |

Recall held at 131K and at 248K in both KV types and in both window modes. Each row is a **single
query** whose answer contains three codes; "3/3" means all three codes appeared, not three independent
trials, and this is not an accuracy benchmark.

## 10. Vision

One PNG, 896 × 896 RGB, three shapes. Six runs across configurations all answered
"A red circle, a blue triangle, and a green square." End-to-end latency ranged from 0.99 s to 6.87 s
with a median of 1.36 s; the slowest run was the full-window configuration, and the fastest was a
`rk8v4` run with 5 drafts. Moving the vision tower to host memory (`--vision-residency cpu`) is what
frees the VRAM for the 262K `int8` pool and costs first-image encode time on the host CPU.

## 11. What these numbers do not show

- **Single samples.** Every row is one request unless the section says otherwise; the width sweep is
  the only series with repeats. Nothing here is a distribution, and run-to-run spread on this class of
  measurement is not characterised.
- **One machine, one binary, one model.** No second Ampere configuration, no `sm_80`/`sm_89`, no card
  with NVLink, and no comparison against the native `sm_120a` routes.
- **No quality suite.** Recall is three access codes per prompt; there is no RULER-class evaluation,
  no perplexity comparison, and no analysis of what `int8` KV costs in answer quality.
- **Mixed provenance.** §3–§5 and §9–§10 come from the 2026-11-08 series; §4's width sweep, §6 and
  §8's 17K table come from the 2026-11-09 series. Prompt text and KV settings differ between them, so
  absolute rates are comparable only within a series.
- **Not re-run at publication.** The machine was under other load when this was written; the numbers
  are the recorded ones, reproduced here with source anchors rather than re-measured.
- **Configuration-specific.** The KVMem defaults changed upstream after this build. Re-running the
  same argv on a current `master` will not reproduce these numbers without pinning the KVMem values
  explicitly; see §6 of the runbook.
