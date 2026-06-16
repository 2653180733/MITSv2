#!/usr/bin/env bash
set -euo pipefail

# AutoDL entrypoint for zhData 7B LoRA evaluation.
# Expected run location:
#   cd /root/autodl-tmp/MITS
#   EVAL_LIMIT=20 bash MITSv2/zhData/scripts/eval/run_zhdata_eval.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
ZHDATA_ROOT="${PROJECT_ROOT}/MITSv2/zhData"
cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-/root/autodl-tmp/data/zhdata_train/zhdata15_qascore_train16_7b_qlora/v0-20260615-233838/checkpoint-1520}"
ZHDATA_OUTPUTS_ROOT="${ZHDATA_OUTPUTS_ROOT:-/root/autodl-tmp/data/zhdata_outputs}"
EVAL_JSONL="${EVAL_JSONL:-${ZHDATA_OUTPUTS_ROOT}/eval/eval-balanced-1750_autodl.jsonl}"
MODEL_LABEL="${MODEL_LABEL:-zhdata15_qascore_train16_7b}"

PRED_DIR="${PRED_DIR:-${ZHDATA_OUTPUTS_ROOT}/eval/predictions}"
SCORE_DIR="${SCORE_DIR:-${ZHDATA_OUTPUTS_ROOT}/eval/scores/${MODEL_LABEL}}"
LOG_DIR="${LOG_DIR:-${ZHDATA_OUTPUTS_ROOT}/eval/logs}"
PRED_OUTPUT="${PRED_OUTPUT:-${PRED_DIR}/${MODEL_LABEL}_eval-balanced-1750.jsonl}"

MAX_PIXELS="${MAX_PIXELS:-1048576}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
DEVICE_MAP="${DEVICE_MAP:-cuda:0}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
PROGRESS_EVERY="${PROGRESS_EVERY:-10}"
TASK_FORMAT_INSTRUCTION="${TASK_FORMAT_INSTRUCTION:-auto}"
RESUME="${RESUME:-1}"
EVAL_LIMIT="${EVAL_LIMIT:-}"
RUN_SCORE="${RUN_SCORE:-1}"

export PYTHONPATH="${ZHDATA_ROOT}/src:${PROJECT_ROOT}:${PYTHONPATH:-}"
mkdir -p "${PRED_DIR}" "${SCORE_DIR}" "${LOG_DIR}"

require_path() {
    local label="$1"
    local path="$2"
    if [ -z "${path}" ] || [ ! -e "${path}" ]; then
        echo "Missing ${label}: ${path}" >&2
        exit 1
    fi
}

require_path "MODEL_PATH" "${MODEL_PATH}"
require_path "ADAPTER_PATH" "${ADAPTER_PATH}"
require_path "EVAL_JSONL" "${EVAL_JSONL}"

limit_args=()
limit_label=""
if [ -n "${EVAL_LIMIT}" ]; then
    limit_args=(--limit "${EVAL_LIMIT}")
    limit_label="_limit${EVAL_LIMIT}"
    PRED_OUTPUT="${PRED_OUTPUT%.jsonl}${limit_label}.jsonl"
    SCORE_DIR="${SCORE_DIR}${limit_label}"
    mkdir -p "${SCORE_DIR}"
fi

resume_args=()
if [ "${RESUME}" = "1" ]; then
    resume_args=(--resume)
fi

STAMP="$(date '+%Y%m%d_%H%M%S')"
LOG_PATH="${LOG_DIR}/${STAMP}_eval_${MODEL_LABEL}${limit_label}.log"

command_args=(
    python MITSv2/zhData/scripts/eval/predict_qwen25vl_eval.py
    --eval-jsonl "${EVAL_JSONL}"
    --output "${PRED_OUTPUT}"
    --model "${MODEL_PATH}"
    --adapter "${ADAPTER_PATH}"
    --model-label "${MODEL_LABEL}"
    --device-map "${DEVICE_MAP}"
    --torch-dtype "${TORCH_DTYPE}"
    --max-pixels "${MAX_PIXELS}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --progress-every "${PROGRESS_EVERY}"
    --task-format-instruction "${TASK_FORMAT_INSTRUCTION}"
    "${limit_args[@]}"
    "${resume_args[@]}"
)

{
    echo "======================================================================"
    echo "zhData eval command"
    echo "======================================================================"
    echo "Start time: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Model: ${MODEL_PATH}"
    echo "Adapter: ${ADAPTER_PATH}"
    echo "Eval JSONL: ${EVAL_JSONL}"
    echo "Prediction output: ${PRED_OUTPUT}"
    echo "Score dir: ${SCORE_DIR}"
    echo "Log path: ${LOG_PATH}"
    echo "Command: ${command_args[*]}"
    echo "======================================================================"
} | tee "${LOG_PATH}"

set +e
"${command_args[@]}" 2>&1 | tee -a "${LOG_PATH}"
STATUS=${PIPESTATUS[0]}
set -e

if [ "${STATUS}" -ne 0 ]; then
    echo "Prediction failed with exit code ${STATUS}" | tee -a "${LOG_PATH}"
    exit "${STATUS}"
fi

if [ "${RUN_SCORE}" = "1" ]; then
    {
        echo "======================================================================"
        echo "Scoring predictions"
        echo "======================================================================"
    } | tee -a "${LOG_PATH}"
    python MITSv2/zhData/scripts/eval/score_zhdata_eval.py \
        --predictions "${PRED_OUTPUT}" \
        --output-dir "${SCORE_DIR}" 2>&1 | tee -a "${LOG_PATH}"
fi

{
    echo "======================================================================"
    echo "End time: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "Prediction output: ${PRED_OUTPUT}"
    echo "Score summary: ${SCORE_DIR}/summary.md"
    echo "Exit code: 0"
    echo "======================================================================"
} | tee -a "${LOG_PATH}"
