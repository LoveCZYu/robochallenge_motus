#!/bin/bash
set -eo pipefail

source /usr/local/PPU_SDK/envsetup.sh

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/.."

TASK="${TASK:-robochallenge_stage2_finetune}"
CONFIG_FILE="${CONFIG_FILE:-configs/robochallenge.yaml}"
DATA_ROOT="${DATA_ROOT:-/mnt/oss_data/RoboChallenge/train_data_lerobot}"
PRETRAINED_ROOT="${PRETRAINED_ROOT:-/mnt/workspace/xcx/Motus/pretrained_models}"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/bin/python3}"
LEROBOT_SRC="${LEROBOT_SRC:-/mnt/workspace/tianwanxin/dev/lerobot_modified}"
PREPARE_T5="${PREPARE_T5:-0}"
T5_DEVICE="${T5_DEVICE:-cuda:0}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_NAME:-${TASK}_${TIMESTAMP}}"
LOG_INTERVAL="${LOG_INTERVAL:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_PORT="${MASTER_PORT:-29500}"

export OUTPUT_DIR="${OUTPUT_DIR:-outputs/motus-${RUN_NAME}}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HF_HOME="${HF_HOME:-/mnt/workspace/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export MOTUS_CACHE_DIR="${MOTUS_CACHE_DIR:-/mnt/workspace/.cache/motus}"
export MOTUS_LEROBOT_MANIFEST_CACHE="${MOTUS_LEROBOT_MANIFEST_CACHE:-${MOTUS_CACHE_DIR}/robochallenge_lerobot_manifest.json}"
export HF_DATASETS_DISABLE_PROGRESS_BARS="${HF_DATASETS_DISABLE_PROGRESS_BARS:-1}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TQDM_DISABLE="${TQDM_DISABLE:-1}"
export DISABLE_VAL_DATASET="${DISABLE_VAL_DATASET:-1}"
export WAN_PATH="${WAN_PATH:-${PRETRAINED_ROOT}}"
if [ -d "${LEROBOT_SRC}/src/lerobot" ]; then
    export PYTHONPATH="${LEROBOT_SRC}/src:${PYTHONPATH:-}"
elif [ -d "${LEROBOT_SRC}/lerobot" ]; then
    export PYTHONPATH="${LEROBOT_SRC}:${PYTHONPATH:-}"
fi

mkdir -p "$OUTPUT_DIR" "$HF_DATASETS_CACHE" "$MOTUS_CACHE_DIR"

echo "TASK=$TASK"
echo "CONFIG_FILE=$CONFIG_FILE"
echo "DATA_ROOT=$DATA_ROOT"
echo "PRETRAINED_ROOT=$PRETRAINED_ROOT"
echo "PYTHON_BIN=$PYTHON_BIN"
echo "LEROBOT_SRC=$LEROBOT_SRC"
echo "PREPARE_T5=$PREPARE_T5"
echo "T5_DEVICE=$T5_DEVICE"
echo "RUN_NAME=$RUN_NAME"
echo "LOG_INTERVAL=$LOG_INTERVAL"
echo "NPROC_PER_NODE=$NPROC_PER_NODE"
echo "MASTER_PORT=$MASTER_PORT"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "OUTPUT_DIR=$OUTPUT_DIR"
echo "HF_DATASETS_CACHE=$HF_DATASETS_CACHE"
echo "MOTUS_CACHE_DIR=$MOTUS_CACHE_DIR"
echo "MOTUS_LEROBOT_MANIFEST_CACHE=$MOTUS_LEROBOT_MANIFEST_CACHE"
echo "HF_DATASETS_OFFLINE=$HF_DATASETS_OFFLINE"
echo "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
echo "DISABLE_VAL_DATASET=$DISABLE_VAL_DATASET"

"$PYTHON_BIN" -c "import torch, omegaconf, accelerate; from lerobot.datasets.lerobot_dataset import LeRobotDataset; print('Python dependency check passed')"

if [ "$PREPARE_T5" = "1" ]; then
    "$PYTHON_BIN" data/lerobot/add_t5_cache_to_lerobot_tree.py \
        --root "$DATA_ROOT" \
        --wan_path "$PRETRAINED_ROOT" \
        --device "$T5_DEVICE" \
        --t5_folder_name t5_embedding
fi

"$PYTHON_BIN" -m torch.distributed.run \
    --nnodes=1 \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port="$MASTER_PORT" \
    train/train.py \
    --deepspeed configs/zero1.json \
    --config "$CONFIG_FILE" \
    --run_name "$RUN_NAME" \
    --log_interval "$LOG_INTERVAL" \
    --report_to tensorboard
