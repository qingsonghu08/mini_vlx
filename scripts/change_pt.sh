#!/bin/bash
set -euo pipefail

module load cuda/12.4
cd /home/uhq4sgh/code/mini_vlx

REPO_ROOT=/home/uhq4sgh/code/mini_vlx
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT/simlingo_training"

PYTHON_BIN=/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_env/bin/python
CHECKPOINT_DIR=/home/uhq4sgh/code/mini_vlx/outputs/simlingo_baseline_20260319_1835/checkpoints/last.ckpt

CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" "$CHECKPOINT_DIR/zero_to_fp32.py" \
    "$CHECKPOINT_DIR" \
    "$CHECKPOINT_DIR"

# 重命名生成的 pytorch_model.bin 为 pytorch_model.pt
if [[ -f "$CHECKPOINT_DIR/pytorch_model.bin" ]]; then
    mv "$CHECKPOINT_DIR/pytorch_model.bin" "$CHECKPOINT_DIR/pytorch_model.pt"
    echo "Successfully converted to pytorch_model.pt"
else
    echo "Error: $CHECKPOINT_DIR/pytorch_model.bin was not generated" >&2
    exit 1
fi