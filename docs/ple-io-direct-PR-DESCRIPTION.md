## Summary

Adds `--ple-io {direct,mmap}` to `strata-poly.exe` so the PLE n-gram table can be read from SSD with DirectFile (unbuffered 4 KiB reads + bounded 1M-row cache) instead of mmap. The table's pages never enter the process working set or OS file cache, saving significant RAM for large tables.

## Version

- KVMem v0.20.poly1
- PolyStrata v0.2.20-poly.10 (df2c3ff3)
- 5 KVMem patches + this `--ple-io direct` patch

## Source of PleReader

**PleReader is part of PolyStrata v0.2.20-poly.10 itself, not added by this patch.**

| Component | Location | Status |
|-----------|----------|--------|
| PleReader header | `engine/include/strata/ngram/ple_reader.hpp` | Already in PolyStrata |
| PleReader implementation | `engine/src/ngram/ple_reader.cpp` | Already in PolyStrata |
| `--ple-io` in `strata generate` | `engine/src/program/generate.cpp` | Already in PolyStrata |
| `--ple-io` in `strata-poly` | `engine/src/poly/main.cpp` | **Added by this patch** |

KVMem v0.20.poly1 is based on PolyStrata v0.2.20-poly.10 (commit `df2c3ff3`). This patch does not use a newer PolyStrata version — it ports an existing PolyStrata feature (`--ple-io direct`) from `strata generate` to `strata-poly`.

## How it works

When `--ple-io direct` is set:

1. `load_geometry()` — Opens a `PleReader` on the SSD file at the table's file offset. Falls back to mmap on failure.
2. `start_ple_warmer()` — Skipped entirely (DirectFile reads bypass the page cache).
3. `prepare_ple()` — Deduplicates row indices, issues DirectFile reads via `PleReader`, dequantizes from fetched buffer.

Default (`--ple-io mmap` or omitted): unchanged behavior — table stays mmap'd, warmer pre-loads to page cache.

## Files modified

| File | Change |
|------|--------|
| `engine/src/poly/engine.hpp` | Added `ple_io_direct` to `Options` struct |
| `engine/src/poly/main.cpp` | Added `--ple-io {direct,mmap}` CLI flag |
| `engine/src/poly/runtime.hpp` | Added `Shards::path_at(int)` method |
| `engine/src/poly/qwen4.hpp` | Added `PleReader` include + member vars |
| `engine/src/poly/qwen4.cpp` | Direct I/O in `load_geometry()`, `prepare_ple()`, `start_ple_warmer()` |
| `examples/Qwen4-35B-A3B-abliterated-UD-GGUF-kvmem-256K.bat` | Example startup BAT with `--ple-io direct` |

## Example startup (from `examples/`)

```bash
server.py --source backends/polystrata \
  --worker workers/polystrata/strata-poly.exe \
  --model Qwen4-35B-A3B-abliterated-UD-Q4_K_M.gguf \
  --gpu GPU-UUID \
  --backend cuda \
  --host 127.0.0.1 \
  --port 8000 \
  --context 262144 \
  --budget 73728 \
  --reserve 16384 \
  --kv-type q8_0 \
  --vram-reserve-mib 256 \
  --sampling-temperature 1.0 \
  --sampling-top-p 0.95 \
  --sampling-top-k 20 \
  --sampling-min-p 0.0 \
  --sampling-repetition-penalty 1.0 \
  --draft-method mtp \
  --mtp-drafts 3 \
  --thinking-mode on \
  --reasoning-effort xhigh \
  --sample-thinking \
  --vision-worker workers/polystrata/strata-vision.exe \
  --mmproj mmproj-BF16.gguf \
  --model-alias sc117-qwen4-35b-a3b \
  --disk-path H:\kvmem-disk \
  --disk-mib 8192 \
  --history-reuse \
  --retained-sessions 16 \
  -- \
  --elastic-experts-headroom \
  --elastic-headroom-mib 128 \
  --elastic-physical-reserve-mib 512 \
  --ple-io direct
```

## Testing

Tested successfully with a Q4_K_M model using a higher-quantization N-gram table.
