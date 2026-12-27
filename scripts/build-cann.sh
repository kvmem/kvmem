#!/usr/bin/env bash
# Configure and build the optional llama.cpp CANN backend.
#
# CANN is built directly from the pinned llama.cpp submodule.  The existing
# CUDA/HIP KVMem adapter is intentionally not enabled by this entry point.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-cann}"
TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS="${JOBS:-${NPROC:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}}"
TARGET="${CANN_TARGET:-llama-completion}"

if [[ -z "${ASCEND_TOOLKIT_HOME:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    for env_script in \
        /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
        /usr/local/Ascend/cann/set_env.sh \
        /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [[ -f "${env_script}" ]]; then
            # shellcheck disable=SC1090
            source "${env_script}"
            break
        fi
    done
fi

if [[ -z "${ASCEND_TOOLKIT_HOME:-}" && -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[error] CANN environment not found. Source CANN's set_env.sh first." >&2
    exit 1
fi

if [[ -n "${CMAKE:-}" ]]; then
    cmake_bin="${CMAKE}"
else
    cmake_bin="$(command -v cmake || true)"
fi
if [[ -z "${cmake_bin}" || ! -x "${cmake_bin}" ]]; then
    echo "[error] cmake is required to build the CANN backend." >&2
    exit 1
fi

"${PYTHON:-python3}" "${ROOT}/scripts/prepare-backends.py" --backend llamacpp

"${cmake_bin}" -S "${ROOT}/backends/llamacpp" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${TYPE}" \
    -DGGML_CANN=ON \
    -DGGML_CUDA=OFF \
    -DGGML_HIP=OFF \
    -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=OFF

"${cmake_bin}" --build "${BUILD_DIR}" --target "${TARGET}" --parallel "${JOBS}"
echo "CANN binary: ${BUILD_DIR}/bin/${TARGET}"
