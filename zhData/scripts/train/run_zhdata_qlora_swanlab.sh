#!/usr/bin/env bash
set -euo pipefail

# AutoDL entrypoint for zhData QLoRA training with SwanLab.
# Expected run location:
#   cd /root/autodl-tmp/MITS
#   SMOKE=1 MODEL_PATH=/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct \
#     bash MITSv2/zhData/scripts/train/run_zhdata_qlora_swanlab.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_SIZE="${MODEL_SIZE:-3b}"
TRAIN_VARIANT="${TRAIN_VARIANT:-train16}"
case "${MODEL_SIZE}" in
    3b|3B)
        DEFAULT_MODEL_PATH="/root/autodl-tmp/Qwen/Qwen2.5-VL-3B-Instruct"
        DEFAULT_RUN_NAME="zhdata15_qascore_${TRAIN_VARIANT}_3b_qlora"
        ;;
    7b|7B)
        DEFAULT_MODEL_PATH="/root/autodl-tmp/Qwen/Qwen2.5-VL-7B-Instruct"
        DEFAULT_RUN_NAME="zhdata15_qascore_${TRAIN_VARIANT}_7b_qlora"
        ;;
    *)
        echo "Unsupported MODEL_SIZE: ${MODEL_SIZE}. Use 3b or 7b, or set MODEL_PATH and RUN_NAME explicitly." >&2
        exit 2
        ;;
esac

MODEL_PATH="${MODEL_PATH:-${DEFAULT_MODEL_PATH}}"
ZHDATA_OUTPUTS_ROOT="${ZHDATA_OUTPUTS_ROOT:-/root/autodl-tmp/data/zhdata_outputs}"
TRAIN_DATASET="${TRAIN_DATASET:-${ZHDATA_OUTPUTS_ROOT}/selection/qa/zhdata15-qascore-${TRAIN_VARIANT}_sharegpt_autodl.json}"
TRAIN_OUTPUT_ROOT="${TRAIN_OUTPUT_ROOT:-/root/autodl-tmp/data/zhdata_train}"
WORK_DIR="${WORK_DIR:-${ZHDATA_OUTPUTS_ROOT}/train}"
LOG_DIR="${LOG_DIR:-${WORK_DIR}/logs}"

RUN_NAME="${RUN_NAME:-${DEFAULT_RUN_NAME}}"
SWANLAB_PROJECT="${SWANLAB_PROJECT:-MITS-zhData}"
SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
SMOKE="${SMOKE:-0}"

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
MAX_PIXELS="${MAX_PIXELS:-1048576}"
SAVE_STEPS="${SAVE_STEPS:-300}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
LOGGING_STEPS="${LOGGING_STEPS:-5}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
MAX_STEPS="${MAX_STEPS:-}"
TEMPLATE="${TEMPLATE:-}"
INIT_ADAPTER_PATH="${INIT_ADAPTER_PATH:-}"
INIT_ADAPTER_MODE="${INIT_ADAPTER_MODE:-adapters}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
REQUIRE_RESUME="${REQUIRE_RESUME:-0}"

if [ "${SMOKE}" = "1" ]; then
    RUN_NAME="${RUN_NAME}_smoke"
    MAX_STEPS="${MAX_STEPS:-20}"
    SAVE_STEPS="${SMOKE_SAVE_STEPS:-10}"
    SAVE_TOTAL_LIMIT="${SMOKE_SAVE_TOTAL_LIMIT:-2}"
    TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${TRAIN_OUTPUT_ROOT}/smoke/${RUN_NAME}}"
else
    TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-${TRAIN_OUTPUT_ROOT}/${RUN_NAME}}"
fi

export WORK_DIR LOG_DIR
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/MITSv2/zhData/src:${PYTHONPATH:-}"

mkdir -p "${LOG_DIR}" "${TRAIN_OUTPUT_ROOT}" "${TRAIN_OUTPUT_DIR}"

require_path() {
    local label="$1"
    local path="$2"
    if [ -z "${path}" ] || [ ! -e "${path}" ]; then
        echo "Missing ${label}: ${path}" >&2
        exit 1
    fi
}

require_command() {
    local command_name="$1"
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "Missing command: ${command_name}" >&2
        exit 1
    fi
}

require_python_module() {
    local module_name="$1"
    python -c "import ${module_name}" >/dev/null 2>&1 || {
        echo "Missing Python module: ${module_name}" >&2
        exit 1
    }
}

check_dataset_image_paths() {
    local dataset="$1"
    python - "$dataset" <<'PY'
import json
import os
import re
import sys

path = sys.argv[1]
with open(path, "r", encoding="utf-8-sig") as handle:
    first = handle.read(1)
    handle.seek(0)
    if first == "[":
        decoder = json.JSONDecoder()
        text = ""
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                raise SystemExit("Dataset is empty.")
            text += chunk
            start = text.find("{")
            if start < 0:
                continue
            try:
                item, _ = decoder.raw_decode(text, start)
                break
            except json.JSONDecodeError:
                continue
    else:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                break
        else:
            raise SystemExit("Dataset is empty.")

image = str(item.get("image") or "")
images = item.get("images")
if not image and isinstance(images, list) and images:
    image = str(images[0])
if re.match(r"^[A-Za-z]:[\\/]", image):
    print(f"WINDOWS_IMAGE_PATH {image}")
    sys.exit(2)
if not image.startswith("/root/autodl-tmp/data/dataset/images/"):
    print(f"UNEXPECTED_IMAGE_ROOT {image}")
    sys.exit(3)
if not os.path.exists(image):
    print(f"IMAGE_NOT_FOUND {image}")
    sys.exit(4)
print(f"IMAGE_PATH_OK {image}")
PY
}

print_environment() {
    echo "======================================================================"
    echo "zhData QLoRA training"
    echo "======================================================================"
    echo "Project root: ${PROJECT_ROOT}"
    echo "Model size: ${MODEL_SIZE}"
    echo "Train variant: ${TRAIN_VARIANT}"
    echo "Model: ${MODEL_PATH}"
    echo "Dataset: ${TRAIN_DATASET}"
    echo "Output: ${TRAIN_OUTPUT_DIR}"
    echo "Template: ${TEMPLATE:-auto}"
    echo "Work dir: ${WORK_DIR}"
    echo "Log dir: ${LOG_DIR}"
    echo "SwanLab: ${SWANLAB_PROJECT}/${RUN_NAME} (${SWANLAB_MODE})"
    echo "Smoke: ${SMOKE}; Max steps: ${MAX_STEPS:-full epoch}"
    echo "Init adapter path: ${INIT_ADAPTER_PATH:-none}"
    echo "Init adapter mode: ${INIT_ADAPTER_MODE}"
    echo "Resume from checkpoint: ${RESUME_FROM_CHECKPOINT:-none}"
    echo "======================================================================"
}

require_path "MODEL_PATH" "${MODEL_PATH}"
require_path "TRAIN_DATASET" "${TRAIN_DATASET}"
if [ "${REQUIRE_RESUME}" = "1" ] && [ -z "${INIT_ADAPTER_PATH}" ] && [ -z "${RESUME_FROM_CHECKPOINT}" ]; then
    echo "REQUIRE_RESUME=1 but both INIT_ADAPTER_PATH and RESUME_FROM_CHECKPOINT are empty." >&2
    echo "Set INIT_ADAPTER_PATH to the previous zhData train16 adapter checkpoint before running refinement." >&2
    exit 2
fi
if [ -n "${INIT_ADAPTER_PATH}" ]; then
    require_path "INIT_ADAPTER_PATH" "${INIT_ADAPTER_PATH}"
fi
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    require_path "RESUME_FROM_CHECKPOINT" "${RESUME_FROM_CHECKPOINT}"
fi
require_command swift
require_python_module swanlab

image_check_output="$(check_dataset_image_paths "${TRAIN_DATASET}")" || {
    echo "${image_check_output}" >&2
    echo "Dataset image paths are invalid. Confirm the ShareGPT JSON uses /root/autodl-tmp/data/dataset/images/..." >&2
    exit 1
}
echo "${image_check_output}"

print_environment

max_steps_args=()
if [ -n "${MAX_STEPS}" ]; then
    max_steps_args=(--max_steps "${MAX_STEPS}")
fi

resume_args=()
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    resume_args=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

template_args=()
if [ -n "${TEMPLATE}" ]; then
    template_args=(--template "${TEMPLATE}")
fi

adapter_args=()
if [ -n "${INIT_ADAPTER_PATH}" ]; then
    case "${INIT_ADAPTER_MODE}" in
        adapters)
            adapter_args=(--adapters "${INIT_ADAPTER_PATH}")
            ;;
        resume_from_checkpoint)
            adapter_args=(--resume_from_checkpoint "${INIT_ADAPTER_PATH}")
            ;;
        none)
            adapter_args=()
            ;;
        *)
            echo "Unsupported INIT_ADAPTER_MODE: ${INIT_ADAPTER_MODE}. Use adapters, resume_from_checkpoint, or none." >&2
            exit 2
            ;;
    esac
fi

STAMP="$(date '+%Y%m%d_%H%M%S')"
SAFE_RUN_NAME="$(printf '%s' "${RUN_NAME}" | tr -c '[:alnum:]_.-' '_')"
LOG_PATH="${LOG_DIR}/${STAMP}_train_${SAFE_RUN_NAME}.log"

command_args=(
    swift sft
    --model "${MODEL_PATH}"
    --tuner_type lora
    --dataset "${TRAIN_DATASET}"
    "${template_args[@]}"
    --torch_dtype "${TORCH_DTYPE}"
    --quant_bits 4
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --lora_rank "${LORA_RANK}"
    --lora_alpha "${LORA_ALPHA}"
    --learning_rate "${LEARNING_RATE}"
    --max_length "${MAX_LENGTH}"
    --save_steps "${SAVE_STEPS}"
    --save_total_limit "${SAVE_TOTAL_LIMIT}"
    --logging_steps "${LOGGING_STEPS}"
    --gradient_checkpointing_kwargs '{"use_reentrant": false}'
    --output_dir "${TRAIN_OUTPUT_DIR}"
    --attn_impl "${ATTN_IMPL}"
    --max_pixels "${MAX_PIXELS}"
    "${max_steps_args[@]}"
    "${adapter_args[@]}"
    "${resume_args[@]}"
    --report_to tensorboard swanlab
    --swanlab_project "${SWANLAB_PROJECT}"
    --swanlab_exp_name "${RUN_NAME}"
    --swanlab_mode "${SWANLAB_MODE}"
)

{
    echo "======================================================================"
    echo "zhData logged command"
    echo "======================================================================"
    echo "Start time: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "Log path: ${LOG_PATH}"
    echo "Command: ${command_args[*]}"
    echo "======================================================================"
} | tee "${LOG_PATH}"

set +e
"${command_args[@]}" 2>&1 | tee -a "${LOG_PATH}"
STATUS=${PIPESTATUS[0]}
set -e

{
    echo "======================================================================"
    echo "End time: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "Exit code: ${STATUS}"
    echo "======================================================================"
} | tee -a "${LOG_PATH}"

if [ "${STATUS}" -ne 0 ]; then
    exit "${STATUS}"
fi

echo "Finished zhData QLoRA training: ${RUN_NAME}"
