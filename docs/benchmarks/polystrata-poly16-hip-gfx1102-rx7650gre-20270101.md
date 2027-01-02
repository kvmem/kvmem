# PolyStrata v0.2.20-poly.16 — Windows HIP `gfx1102` source build and RX 7650 GRE validation (2027-01-01)

This is a follow-up to [the `v0.20.poly2` (`poly.13`) HIP runtime validation](polystrata-poly13-hip-gfx1102-rx7650gre-20261230.md). It records a **local HIP source build of `poly.16`** on an 8 GB RDNA 3 card, the exact Windows build recipe, a same-condition comparison against the released `poly.13` package, and the profiling that explains where the remaining time goes. No source files are changed: the upstream `kvmem/kvmem` `master` already carries the ordered `poly.16` patch series.

- 中文版：[polystrata-poly16-hip-gfx1102-rx7650gre-20270101.zh-CN.md](polystrata-poly16-hip-gfx1102-rx7650gre-20270101.zh-CN.md)
- Companion community prerelease with built runtime and raw data: https://github.com/satorill/kvmem/releases/tag/gfx1102-poly16-20270101

## 1. Machine and baseline

| Item | Value |
| --- | --- |
| GPU | AMD Radeon RX 7650 GRE, `gfx1102`, 7.98 GiB VRAM (7.94 GiB DXGI), PCI bus 11 |
| Driver | Adrenalin 26.11.2, `32.0.32029.2010` |
| Host | AMD Ryzen 5 5600, 31.93 GiB RAM, Windows 11 Pro 26H2 (build 26300) |
| Model | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` `UD-Q3_K_XL`, 2 shards, 3,060,938,880 bytes total in this checkout (`qwen4exp`, text only, embedded MTP) |
| Serving config (both builds) | `tools/polystrata/server.py --backend hip --gpu 0 --context 262144 --budget 16384 --reserve 2048 --host-mib 4096 --kv-type q8_0 --prefill 1024 --vram-reserve-mib 256 --retained-sessions 2 --thinking-mode on --thinking-budget 8192 --reasoning-effort high --draft-method mtp --mtp-drafts 1 -- --elastic-experts-headroom --elastic-headroom-mib auto --elastic-physical-reserve-mib 512`, plus `STRATA_QWEN4_BELL=1`, `STRATA_POLY_BELL_MULTI=1` |
| Old engine (comparison) | released `v0.20.poly2` Windows RX 7000 package, PolyStrata `v0.2.20-poly.13` (base `7c055a76`), packaged `strata-poly.exe` SHA-256 `0bd8c90a…eed2e19` |
| New engine | `kvmem/kvmem` `master` `f30e13f` + PolyStrata `v0.2.20-poly.16` base `bb3381bda362`, 54 ordered patches, final tree `41b3641b2372` |

Both engines were launched from separate directories on isolated test ports (18310 for `poly.16`, 18311 for `poly.13`) with the production watchdog untouched during measurement; the GPU was never shared by two engines at once.

## 2. Building `strata-poly.exe` on Windows / HIP / `gfx1102`

The upstream repository already pins and verifies the entire `poly.16` patch stack:

```sh
git worktree add ../kvmem-poly16 origin/master
cd ../kvmem-poly16
python scripts/prepare-backends.py --backend polystrata
# -> polystrata: bb3381bda362 + 54 patches ready (each patch tree hash verified)
```

Toolchain on the build host: **AMD HIP SDK 7.2** (`7.2.60201-38d754472`, includes `clang.exe`, `clang++.exe`, `amdgcn/bitcode/oclc_isa_version_1102.bc`, hipBLASLt `gfx1102` kernels), **MSVC 14.44.35207** (VS 2022 Build Tools 17.14), **Windows SDK 10.0.26100.0**, CMake 4.4.5 and Ninja 1.13.2. `CMAKE_HIP_ARCHITECTURES=gfx1102` matches the CI's `polystrata-hip7.2.4` matrix; `hip_backend.cmake` lists `gfx1102` as buildable but "not validated on a real card yet" (it cites ctest #192), which this record addresses.

Configure and build (paths on the build host are illustrative):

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
  -DCMAKE_RC_COMPILER=<path-without-spaces>\rc.exe ^
  -DCMAKE_PREFIX_PATH="%ROCM%" -DCMAKE_HIP_ARCHITECTURES=gfx1102 ^
  -DSTRATA_KVMEM_SOURCE_DIR="<worktree>\kvmem"
cmake --build build-polystrata-hip2 --parallel 6 --target strata-poly
```

Result: **214/214 targets, exit 0**, `strata-poly.exe` 45,792,256 bytes, SHA-256 `10724cd67b316b5137b9c7f2fc861cf26850606cf9bede598fcf789b1665ff25`.

Windows-specific pitfalls encountered (none are upstream bugs):

1. **CRLF**: PortableGit's system `core.autocrlf=true` is inherited by the submodule clone's child processes (`git -c` does not propagate to them), writing CRLF to disk and breaking `prepare-backends.py`'s tree hashes. Fix: `git config core.autocrlf false` in the submodule plus `git read-tree HEAD && git checkout-index -f -a`.
2. **No `reg.exe` in sandboxed shells**: `vcvars64.bat` cannot run; set `INCLUDE`/`LIB` explicitly.
3. **Spaces in `rc.exe` path**: CMake generates invalid `CMakeRCCompiler.cmake`; copy `rc.exe` to a space-free path.
4. **HIP architecture**: set `GPU_TARGETS`/`AMDGPU_TARGETS` alongside `-DCMAKE_HIP_ARCHITECTURES`; otherwise CMake reports empty `HIP_ARCHITECTURES` for HIP targets.
5. **Packaging the launcher**: `tools/polystrata/server.py` imports `launcher.*` from `parents[2]/scripts`, so a standalone runtime directory must include `scripts/launcher`, `tools/polystrata`, `backends/polystrata`, `runtime/python` and `workers/polystrata` (worker exe + HIP runtime DLLs).

## 3. Same-condition comparison: `poly.16` vs released `poly.13`

Protocol: `perf_test.py server --connect <port> --contexts 261000 --outputs 128|1024 --reps 2 --warmup 1 --concurrency 1`, `temperature=0`, non-streaming, server `timings` as the decode source. For the thinking-off rows, `chat_template_kwargs.enable_thinking=false`; for the high-reasoning rows, the server's `--reasoning-effort high` was left active with `--outputs 1024`. The warm-up round is discarded; subsequent rounds hit the identical cached prefix, so TTFT below is the **warm prefix-cache steady state**, not cold prefill.

| Case | `poly.16` (new HIP build) | `poly.13` (released package) | Delta |
| --- | --- | --- | --- |
| 256K Q8, thinking off, out 128 | **51.49 tok/s**, TTFT 4,304.7 ms | 44.25 tok/s, TTFT 4,436.8 ms | decode **+16.4%**, TTFT -3.0% |
| 256K Q8, thinking high, out 1024 | **48.74 tok/s**, TTFT 4,530.9 ms | 44.39 tok/s, TTFT 4,572.0 ms | decode **+9.8%**, TTFT -0.9% |
| Cold start total (first 261K prefill included) | 7m52s (off) / 10m54s (high) | 10m04s (off) / 11m15s (high) | cold prefill roughly -20% (off) |

Additional `poly.16` lengths (thinking off, conc 1 / conc 4): 8K 47.0 / 48.8 tok/s, 32K 46.8 / 50.8 tok/s, 64K 48.4 / 48.6 tok/s. Correctness on three short prompts (Paris, Chinese explanation, 9.11 vs 9.9 with reasoning) passed 3/3. `poly.16` new capabilities that apply here: `--max-vram-mib`, Windows allocation pressure checks, cold expert prefetch, layer-level cancellation, XGrammar, `--ram-experts-mib -1` (already passed by `server.py`), automatic `STRATA_POLY_AUTO_PLE_DIRECT=1`. Note that `--elastic-experts-headroom` is a no-op on HIP (see below).

## 4. Profiling and tuning attempts (all neutral or negative)

`KVMEM_POLY_STORAGE_METRICS=1 KVMEM_LEDGER=1` reveals the remaining bottleneck on this 8 GB card:

- `elastic experts inactive (requires CUDA VMM, ...)`: the elastic expert headroom flags passed by the watchdog are inert on HIP; VRAM expert residency is only the plain post-cache audit, **1,265 → 1,369 of 10,496 routed experts (~13%)**, 1.99 GiB.
- Cold 254,641-token prefill: 581.7 s (**438.6 tok/s**). Cached-prefix requests reuse 254,122 tokens, read ~1,031 tokens, and transfer ~440 MiB of KV views H2D per request plus a QSA `page-softmax` query over the 254K rows — that is the ~4 s TTFT.
- Decode: ~20 ms/token with MTP window 2 (draft acceptance ~75–78%). Effective active expert traffic is ~1.4 GiB/token (8 experts × 64 layers × ~2.9 MiB), i.e. ~70 GB/s — **at this host's RAM bandwidth ceiling**. Decode is memory-bandwidth-bound, not compute-bound.
- The Windows run-ahead cold-expert prefetch in `src/poly/engine.cpp` (both `WinRunAhead` and `WinLayerAhead`) is gated by `#if defined(_WIN32) && !defined(STRATA_USE_HIP) && ...`. Porting it to HIP was considered and **rejected**: `STRATA_READ_AHEAD=1` already measured -5.9%, showing that extra prefetch streams compete for the same saturated bus.

Every zero-cost knob was measured twice with the same 256K Q8 protocol (baseline `poly.16` 51.49 tok/s; run-to-run spread ~6%):

| Configuration | tok/s | vs baseline |
| --- | ---: | ---: |
| `KVMEM_POLY_QWEN4_HIP_SOLO=1` | 51.09 | -0.8% |
| `--mtp-drafts 2` | 50.36 | -2.2% |
| `--host-mib 8192` | 48.81 | -5.2% |
| `STRATA_READ_AHEAD=1` | 48.45 | -5.9% |
| `--lrfu` | 50.00 | -2.9% |

Earlier tuning history agrees: increasing `--budget`/`--reserve` also slowed TTFT by 11.8–13.3% on this host. The observed ~50 tok/s is therefore the practical single-turn 256K decode ceiling for `Qwen4-35B-A3B` `UD-Q3_K_XL` on RX 7650 GRE with `--host-mib 4096`. Production multi-turn conversations show higher expert-cache hit rates (78.8% in earlier logs) than single-turn cold benchmarks (22–33%).

## 5. Production cutover and limitations

The `poly.16` build was assembled into a standalone directory (`runtime/`, `tools/polystrata/`, `scripts/launcher/`, `backends/polystrata/`, `workers/polystrata/`), smoke-tested on an isolated port, and then pointed to by `E:/AI/watchdog/config.json` (previous config backed up). End-to-end checks through the watchdog proxy (`127.0.0.1:8080/v1`) passed for both thinking-off and high-reasoning requests; the console status reports `[KVMem PolyStrata (HIP)]` and the 256k profile.

Limitations: single 8 GB `gfx1102` card only; no `mmproj` weights were available, so vision was not exercised; no long soak or mixed-target multi-GPU test; `gfx1102` remains upstream-unvalidated on real hardware although this record and PR #605 provide runtime evidence; all numbers are from one Windows 11 / HIP SDK 7.2 host.

