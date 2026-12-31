# PolyStrata `v0.2.20-poly.13` · Windows HIP `gfx1102` (RX 7650 GRE, 8 GB) Runtime Validation (2026-12-30)

This record adds runtime evidence for the **released** KVMem `v0.20.poly2` Windows
RX 7000 package (`amd-rx7000`) on an RDNA 3 `gfx1102` GPU. The package was used
unmodified: `workers/polystrata/strata-poly.exe` (SHA-256 `0bd8c90a…eed2e19`)
matches the packaged `SHA256SUMS`, and no local compilation or source change was
applied. Until this record, official documentation described the AMD `v0.20.poly2`
HIP packages as compilation and clean-`PATH` checks only.

## Environment

| Item | Value |
| --- | --- |
| GPU | AMD Radeon RX 7650 GRE, RDNA 3 `gfx1102`, 7.98 GiB VRAM (8 GB) |
| Driver | AMD Adrenalin 26.11.2, `32.0.32029.2010` |
| OS | Windows 11 Pro, build 26300 (x64) |
| CPU / RAM | Ryzen 5 5600 (6C/12T) / 32 GB DDR4 |
| KVMem package | `v0.20.poly2`, Windows RX 7000 package (`amd-rx7000`), `hip_archs` = `gfx1100`, `gfx1101`, `gfx1102`, `gfx1151` |
| PolyStrata | `v0.2.20-poly.13` (base commit `7c055a76967ea96006c82a996472f66daf0cad96`) |
| ROCm runtime in package | `10.2.0a20260930` |
| Model | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, `UD-Q3_K_XL` (`qwen4exp`, text only, embedded MTP) |
| Model size | 28.76 GiB across 2 shards: 19,360,743,520 B + 11,520,258,240 B |
| Model SHA-256 | `4cdd846b…6baa11` (shard 1), `419b9385…c4b4` (shard 2) |

## Launch

Base configuration (context-length runs, no drafting):

```powershell
runtime\python\python.exe tools\polystrata\server.py ^
  --source backends\polystrata ^
  --worker workers\polystrata\strata-poly.exe ^
  --model E:\AI\models\qwen4-35b-a3b-abliterated\Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00001-of-00002.gguf ^
  --model-alias kvmem-polystrata-qwen4 --backend hip --gpu 0 ^
  --context 131072 --budget 16384 --reserve 2048 --host-mib 4096 --kv-type q8_0 ^
  --prefill 1024 --vram-reserve-mib 256 --retained-sessions 2 ^
  --thinking-mode on --thinking-budget 8192 --reasoning-effort high ^
  --draft-method none --port 18200 --host 127.0.0.1 ^
  -- --elastic-experts-headroom --elastic-headroom-mib auto --elastic-physical-reserve-mib 512
```

- 64K runs: `--context 65536`, everything else unchanged.
- 172K run: `--context 262144`, `--host-mib 4096`.
- Embedded MTP runs: replace `--draft-method none` with `--draft-method mtp --mtp-drafts 3`
  (window 4), or `--draft-method mtp --mtp-drafts 1` (window 2) with
  `STRATA_QWEN4_BELL=1` and `STRATA_POLY_BELL_MULTI=1` in the environment.
- Startup prints the expected `KVMEM_EXPERIMENTAL: HIP integration has not been
  qualified on AMD hardware…` notice, then reaches `ready: http://127.0.0.1:18200/v1`
  in 8.1–25.3 s (warm to cold page cache).

## Results — Qwen4-35B-A3B `UD-Q3_K_XL`, `Q8_0` KV, 2 runs per row

All requests used `temperature=0`, `reasoning_effort=none`, non-streaming.
"Prefill" is the cold near-full-context prompt (`cached_tokens = 0`);
"decode" is a follow-up turn on the completed history; "baseline" is a
1,387-token prompt after warm-up.

| Context | Cold prompt tokens | Prefill tok/s (run 1 / run 2) | Long-context decode tok/s | Baseline decode tok/s | Recall answer |
| ---: | ---: | ---: | ---: | ---: | --- |
| 65,536 | 62,814 | 470.6 / 469.1 | 36.5 / 36.3 | 36.0 / 35.7 | `928` (correct) |
| 131,072 | 125,901 | 448.9 / 434.7 | 37.4 / 36.8 | 33.3 / 35.1 | `1856` (correct) |

- Long-context decode reuses 62,817 / 125,905 cached tokens and generates 240–287
  tokens; the follow-up prefill phase reads ~0.9–1.2 s of KVMem restore.
- 172K single shot (`--context 262144`): a 172,722-token cold prompt prefilled in
  390 s (~443 tok/s) and returned the correct 5-token recall answer `2544`
  (expert cache 0.5% hit).
- Host KV payload reported by the monitor: 1.10 GiB at 64K, 1.82 GiB at 128K;
  worker working set ~16.98 GiB including mmap'd weights during the 172K run.

### Embedded MTP at 128K

| Decode setting | 126K-context decode tok/s | Drafts offered / accepted | Prefill tok/s |
| --- | ---: | ---: | ---: |
| No drafting | 37.0 | — | 439.7 |
| MTP, 3 drafts | 38.1 / 38.8 / 38.4 | 127 / 248 (51.2%) | 437.5 |
| MTP, 1 draft + BELL env | 48.1 / 48.8 / 49.8 | 92 / 155 (59.4%) | 441.3 |

MTP left 128K prefill unchanged within noise; the BELL switches raised
126K-context decode from ~37 to ~48–50 tok/s on this host.

## Notes and limitations

- Single host, single GPU, single model and quantization, Windows 11 WDDM.
  These are functional/indicative checks for `gfx1102`, not a blanket
  throughput or quality claim for all `gfx1102` boards or quantizations.
- Text only: no `mmproj` / vision run, no DMTP (the host has 8 GB VRAM),
  no multi-GPU, no SSD tier, no other model architecture.
- Raw logs and monitor JSON snapshots are retained on the validation host and
  are not committed to the repository.
