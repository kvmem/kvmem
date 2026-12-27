#!/usr/bin/env bash
# Download the small CANN smoke-test model through the ModelScope CLI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-0.5B-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-qwen2.5-0.5b-instruct-q4_k_m.gguf}"
MODEL_DIR="${MODEL_DIR:-${ROOT}/models/qwen2.5-0.5b}"

modelscope_bin="${MODELSCOPE:-$(command -v modelscope || true)}"
if [[ -z "${modelscope_bin}" ]]; then
    for candidate in \
        "${CONDA_PREFIX:-}/bin/modelscope" \
        /root/miniconda3/envs/modelscope/bin/modelscope \
        /opt/conda/envs/modelscope/bin/modelscope; do
        if [[ -x "${candidate}" ]]; then
            modelscope_bin="${candidate}"
            break
        fi
    done
fi
if [[ -z "${modelscope_bin}" ]]; then
    echo "[error] ModelScope CLI not found. Install/activate ModelScope first." >&2
    exit 1
fi

mkdir -p "${MODEL_DIR}"
"${modelscope_bin}" download \
    --model "${MODEL_ID}" \
    --include "${MODEL_FILE}" \
    --local_dir "${MODEL_DIR}"

echo "ModelScope model: ${MODEL_DIR}/${MODEL_FILE}"
