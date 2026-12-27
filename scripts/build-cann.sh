#!/usr/bin/env bash
# Configure and build the Ascend CANN KVMem adapter.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/build-cann}"
TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS="${JOBS:-${NPROC:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}}"
TARGET="${CANN_TARGET:-llama-kvmem-cli}"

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

if [[ "${KVMEM_SKIP_PREPARE:-0}" != "1" ]]; then
    "${PYTHON:-python3}" "${ROOT}/scripts/prepare-backends.py" --backend llamacpp
fi

if [[ -n "${CANN_INSTALL_DIR:-}" ]]; then
    cann_dir="${CANN_INSTALL_DIR}"
elif [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    cann_dir="${ASCEND_TOOLKIT_HOME}"
else
    cann_dir="${ASCEND_HOME_PATH}"
fi

"${cmake_bin}" -S "${ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${TYPE}" \
    -DKVMEM_BUILD_LLAMA=ON \
    -DKVMEM_BUILD_SERVER_TESTS=OFF \
    -DKVMEM_CANN=ON \
    -DCANN_INSTALL_DIR="${cann_dir}" \
    -DSOC_TYPE="${CANN_SOC_TYPE:-Ascend950DT}" \
    -DGGML_CANN=ON \
    -DGGML_CUDA=OFF \
    -DGGML_HIP=OFF \
    -DGGML_NATIVE=OFF \
    -DKVMEM_BUILD_PERF_TOOLS=OFF

"${cmake_bin}" --build "${BUILD_DIR}" --target "${TARGET}" --parallel "${JOBS}"
echo "CANN binary: ${BUILD_DIR}/bin/${TARGET}"
