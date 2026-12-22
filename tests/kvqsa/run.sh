#!/usr/bin/env bash
# Run against prepared KVMem backend sources. No base model required.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
n=${NINFER_SRC:-$root/backends/ninfer}
weights=$(cd "${1:?pass the module_qsa_glimmer directory}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
ln -s "$weights" "$work/weights"
cd "$work"
# Only arguments following the module path are compiler flags.
compiler=("${NVCC:-nvcc}" -std=c++20 -O2 "-arch=${CUDA_ARCH:-native}" "${@:2}")
"${compiler[@]}" -I"$n/src" -I"$n/include" "$root/tests/kvqsa/ninfer.cu" \
    "$n/src/models/muse_glimmer/kvqsa.cu" "$n/src/models/muse_glimmer/kernels.cu" -lcublas -o ni-test
./ni-test all
