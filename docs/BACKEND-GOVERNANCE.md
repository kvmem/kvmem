# KVMem Backend Governance: Dual-Track Patches, Harvest Red Line & Eval Gates

This document defines the engineering guardrails for maintaining KVMem's inference backends without patch-debt explosion.

## 1. Backend Tiering (Hard Cap: ≤ 2 Tier-0 Primaries)

| Tier | Backends | Role & Maintenance Budget | CI Policy |
| :--- | :--- | :--- | :--- |
| **Tier-0 (Primary)** | `llamacpp`, `polystrata` | Orthogonal dual primaries: `llamacpp` for Dense / cross-platform / speculative decoding; `polystrata` for sparse MoE (`Qwen4-35B-A3B`, `Qwen3.5 MoE`). | Full PR + daily CI (`server-compat.yml`). |
| **Tier-1 (Frozen LTS)** | `ninfer`, `radiance` | Read-only LTS (~0% active maintenance). No new features; security/build fixes only if explicitly required. | Excluded from default/daily CI. Verified monthly (`tier1-lts-monthly.yml`), on manual `workflow_dispatch`, or on explicit edits to their paths. |
| **Tier-2 (Zero-Patch / Harvest)** | `basalt` & future engines | Zero-patch OpenAI-compatible HTTP proxy only. High-value ideas are selectively harvested into Tier-0 rather than adding a 5th patched backend. | No backend patch stack in this repo. |

## 2. Track A / Track B Dual-Track Patch Architecture

Declared in `backends/versions.json` (`schema_version: 2`) and enforced automatically by `scripts/prepare-backends.py` and `scripts/patch-stack.py --audit`:

- **Track A (`track: "A"` — KVMem Core Integration)**:
  - Strictly minimal hooks required for KVMem lifecycle, Q/K/V capture, checkpointing, logical positions, and reasoning/Skydive controls.
  - **Hard invariants**:
    1. All Track A patches **must strictly precede** all Track B patches.
    2. No Track A patch may declare a `requires` dependency on any Track B patch.
    3. `python3 scripts/prepare-backends.py --backend llamacpp --track A` must always prepare and verify `track_a_tree` cleanly without Track B.
    4. Track A CI cache (`cache_key.py --target llamacpp-track-a`) is isolated from Track B edits.
- **Track B (`track: "B"` — Engine Enhancements & Overlays)**:
  - Quantization formats (`pq2`, `ptq1`, `nariq`, `exl3`), hardware fast paths (`exl3-hip`, `rocm-dflash2-perf`), KV compression (`sealkv`), and model-compat shims (`qwen4-pretokenizer`, `glimmer-mmproj-alias`).
  - **Sunset rule**: The moment upstream merges an equivalent feature (e.g., `qwen4` pre-tokenizer), delete the Track B patch on the next rebase. If a Track B overlay conflicts severely on an upstream bump, mark it degraded/disabled rather than blocking Track A.
- **Zero-Orphan Policy**:
  - `python3 scripts/patch-stack.py --audit` runs in CI on every PR and fails if any unreferenced `.patch` file lingers in `backends/patches/`.

## 3. Harvest Red Line & Priority Backlog

Do **not** port arbitrary features from new community engines into `llamacpp` Track B. Only harvest capabilities that directly strengthen KVMem's long-context & consumer-VRAM moat:

1. **P0 — Eliminate PolyStrata Bus Factor**: Mirror PolyStrata's KVMem-unique core capabilities (`Layerwise` + `ToolRefresh` + `Skydive`) into `llamacpp` Track A so `llamacpp` can serve as a complete fallback if PolyStrata upstream breaks.
2. **P1 — Dynamic Vision Residency**: Harvest `Basalt`-style `--vision dynamic` (offload vision tower back to CPU RAM after image encoding) into `polystrata` / `llamacpp` to reclaim 1–2 GiB VRAM on 12G/16G GPUs.
3. **P2 — Watch & Wait**: Let upstream `llama.cpp` mature MoE expert scheduling and EXL3 `MUL_MAT_ID` organically unless a benchmark proves a decisive Pareto breakthrough.

## 4. Mandatory KVMem-Eval Gate 0 / Gate 2 Admission Criteria

Before writing **any** integration or Track B harvest code for a new engine or quantization scheme (e.g., `Basalt`, `Ora`, `EXL3-KFC`, `NVFP4`), evaluate it first in **[KVMem-Eval](https://github.com/kvmem/kvmem-eval)** ([Live Pareto Leaderboard](https://kvmem.github.io/kvmem-eval/)):

1. **Gate 0 (Distribution Fidelity vs Native BF16)**:
   - Measure 12-domain full-vocab **Macro KLD**, **10-domain Held-out KLD**, **Worst-domain Max KLD**, and **Top-1 Agreement** strictly against the **native BF16** model (never Q4/INT4).
   - Must either push the **VRAM vs KLD Pareto frontier** or fit a new consumer VRAM tier (8G / 12G / 16G) without catastrophic tail-domain collapse.
2. **Gate 2 (KVMem 32K/4K Runtime Economics)**:
   - Measure real **peak GPU VRAM** and **50K–64K Decode tok/s** under locked `KVMem 32K/4K` (`-c 131072`).
   - Only candidates that demonstrably beat the existing Pareto frontier enter the Track B harvest backlog; all others are declined with public data.
