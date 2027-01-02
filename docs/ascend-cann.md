# Ascend950 CANN KVMem path

This document describes the Ascend950 path for KVMem. It builds the pinned
llama.cpp backend with `ggml-cann`, then runs the KVMem adapter on an Ascend950
NPU. CUDA and HIP keep their existing fast paths. CANN uses the ggml backend
tensor callbacks for checked host-to-device and device-to-host movement, and
the existing KVMem native transaction for block eviction, host persistence, and
slot reuse.

## Requirements

- Linux aarch64 on an Ascend950 server
- CANN 9.3 or a compatible CANN installation with `set_env.sh`
- CMake, a C++17 compiler, Python 3, and Git
- The ModelScope CLI (`modelscope`)

Check the device before starting:

```sh
npu-smi info
```

## Build

Source CANN's environment if it is not in one of the standard locations, then
run the repository build entry point:

```sh
source /usr/local/Ascend/cann/set_env.sh
./scripts/build-cann.sh
```

The default output is `build-cann/bin/llama-kvmem-cli`. The build script runs
`scripts/prepare-backends.py --backend llamacpp`, so the pinned backend and its
ordered patch series are checked before CMake starts.

## Download the smoke-test model

Weights are intentionally kept small for the first hardware check. The helper
uses ModelScope rather than a direct URL:

```sh
./scripts/download-cann-model.sh
```

The default file is `Qwen/Qwen2.5-0.5B-Instruct-GGUF` at
`qwen2.5-0.5b-instruct-q4_k_m.gguf`. Override `MODEL_ID`, `MODEL_FILE`, or
`MODEL_DIR` when using another ModelScope repository.

## Run the native CANN smoke check

Select a free physical device. `ASCEND_RT_VISIBLE_DEVICES` remaps the selected
device to logical device 0 inside the process:

```sh
ASCEND_RT_VISIBLE_DEVICES=1 \
GGML_CANN_SCHED_MODE=0 \
./build-cann/bin/llama-kvmem-cli \
  -m models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device CANN0 -ngl 99 -c 1024 -n 32 \
  -p 'The first three prime numbers are'
```

The expected continuation begins with `2, 3, 5`. Keep the full stderr log so
the CANN device and backend initialization messages can be audited.

## Ascend950 compatibility patch

CANN 9.3 removes the runtime implementation of
`aclnnFusedInferAttentionScore` versions V1 through V4 on Ascend950. The
`llamacpp-cann-ascend950` patch switches the pinned backend to
`aclnnFusedInferAttentionScoreV5` and supplies the V5-only optional arguments.
Without this patch, model loading succeeds but the first attention graph fails
with `EZ9903`.

## Run long-context paging

Use a small working set so the prefill crosses several KVMem page boundaries.
`--kv-dtype f16` keeps the cache in the CANN FlashAttention-supported type set.

```sh
ASCEND_RT_VISIBLE_DEVICES=1 KVMEM_TRACE=1 KVMEM_PERF=1 \
./build-cann/bin/llama-kvmem-cli \
  -m models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --device CANN0 -ngl 99 --ctx-size 160 --batch-size 64 --ubatch-size 64 \
  --n-predict 4 --kvmem --kvmem-method recency \
  --kvmem-block-tokens 16 --kvmem-budget 32 --kvmem-gen-reserve 16 \
  --kv-dtype f16 \
  "$(python3 - <<'PY'
print(" ".join(["paging validation token"] * 40))
PY
)"
```

The validation log should contain repeated `KVMEM_TRACE prefill_pressure` lines,
`KVMEM_NATIVE_PUBLISH` commits, and a zero return code. With
`--kvmem-dump-kv`, sampled layers reported `packed_bytes mismatch=0`, which
checks that the host-resident packed blocks reconstruct the device KV exactly.

The CANN port currently uses the checked tensor transfer fallback. CUDA/HIP
stage-in kernels, CUDA GDN replay, multi-device CANN tensor splitting, and SSD
tiering remain separate follow-up work. The CUDA and HIP build paths are kept
unchanged.
