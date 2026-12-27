# Ascend950 CANN smoke path

This document describes the first Ascend path for KVMem. It builds the pinned
llama.cpp backend with `ggml-cann`, then runs a small GGUF model on an Ascend950
NPU. The path is deliberately isolated from the CUDA/HIP KVMem adapter. It
provides native llama.cpp execution while the device-backed KVMem transfer
contract is implemented in a follow-up change.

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

The default output is `build-cann/bin/llama-completion`. The build script runs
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

## Run on one NPU

Select a free physical device. `ASCEND_RT_VISIBLE_DEVICES` remaps the selected
device to logical device 0 inside the process:

```sh
ASCEND_RT_VISIBLE_DEVICES=1 \
GGML_CANN_SCHED_MODE=0 \
./build-cann/bin/llama-completion \
  -m models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -ngl 99 -c 1024 -n 32 -no-cnv \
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

## Current scope

This smoke path does not claim full Ascend support for the CUDA/HIP KVMem
adapter, long-context eviction, SSD tiering, speculative decoding, or the
project's server and UI. Those features still use backend-specific device
contracts and need separate correctness evidence. The patch keeps all existing
CUDA and HIP build paths unchanged.
