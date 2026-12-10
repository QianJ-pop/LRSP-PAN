#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_PATH="${1:-configs/default.yaml}"
LOG_PATH="${RUN_LOG:-run_all.log}"

exec > >(tee "${LOG_PATH}") 2>&1

echo "LRSP-PAN complete pipeline"
echo "Repository: ${ROOT_DIR}"
echo "Python: $(${PYTHON_BIN} --version 2>&1)"
echo "Config: ${CONFIG_PATH}"
echo "Log: ${LOG_PATH}"

if [[ ! -f "PaviaU.mat" ]]; then
    echo "Error: PaviaU.mat was not found in ${ROOT_DIR}." >&2
    exit 1
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Error: configuration file was not found: ${CONFIG_PATH}" >&2
    exit 1
fi

echo
echo "[1/4] Preparing PaviaU_X4.npz from PaviaU.mat"
"${PYTHON_BIN}" -u preprocessing.py

echo
echo "[2/4] Training the HSI-to-PAN degradation model"
"${PYTHON_BIN}" -u scripts/00_train_hs_to_pan.py --config "${CONFIG_PATH}"

echo
echo "[3/4] Training the spectral diffusion prior"
"${PYTHON_BIN}" -u scripts/01_train_diffusion.py --config "${CONFIG_PATH}"

echo
echo "[4/4] Optimizing the fused HR-HSI"
"${PYTHON_BIN}" -u scripts/02_optimize_fusion.py --config "${CONFIG_PATH}"

echo
echo "Pipeline completed successfully."
echo "Final result: outputs_PaviaU_X4/fusion/X_all.npy"
