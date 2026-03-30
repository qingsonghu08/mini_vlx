#!/bin/bash
set -e

module load cuda/12.4
cd /home/uhq4sgh/code/mini_vlx
REPO_ROOT=/home/uhq4sgh/code/mini_vlx
export PYTHONPATH=$PYTHONPATH:$REPO_ROOT/simlingo_training
PYTHON_BIN=/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_env/bin/python
CHECKPOINT_PATH=${1:-/home/uhq4sgh/code/mini_vlx/outputs/2026_03_05_08_50_44_simlingo_seed3_class_20260305_0850/checkpoints/last.ckpt}

if [ -d "$CHECKPOINT_PATH" ]; then
    CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" \
        "$CHECKPOINT_PATH/zero_to_fp32.py" \
        "$CHECKPOINT_PATH" \
        "$CHECKPOINT_PATH"
    if [ -f "$CHECKPOINT_PATH/pytorch_model.bin" ]; then
        mv "$CHECKPOINT_PATH/pytorch_model.bin" "$CHECKPOINT_PATH/pytorch_model.pt"
    fi
    echo "Successfully converted DeepSpeed checkpoint to $CHECKPOINT_PATH/pytorch_model.pt"
elif [ -f "$CHECKPOINT_PATH" ]; then
    OUTPUT_PATH="${CHECKPOINT_PATH%.ckpt}.pt"
    CUDA_VISIBLE_DEVICES=0 "$PYTHON_BIN" - <<PY
import torch

checkpoint_path = r"$CHECKPOINT_PATH"
output_path = r"$OUTPUT_PATH"

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
state_dict = checkpoint.get("state_dict", checkpoint)
torch.save(state_dict, output_path)
print(f"Saved state_dict to {output_path}")
PY
    echo "Successfully converted Lightning checkpoint to $OUTPUT_PATH"
else
    echo "Checkpoint path does not exist: $CHECKPOINT_PATH"
    exit 1
fi