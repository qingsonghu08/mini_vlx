#!/bin/bash
module load cuda/12.4
cd /data/workspace/UHQ4SGH/mini_vlx/
REPO_ROOT=/data/workspace/UHQ4SGH/mini_vlx
export PYTHONPATH=$PYTHONPATH:$REPO_ROOT/simlingo_training
CHECKPOINT_DIR=/data/workspace/UHQ4SGH/mini_vlx/outputs/2026_01_12_12_13_48_simlingo_seed1/checkpoints/last.ckpt
CUDA_VISIBLE_DEVICES=0 ~/.conda/envs/simlingo/bin/python $CHECKPOINT_DIR/zero_to_fp32.py \
    $CHECKPOINT_DIR \
    $CHECKPOINT_DIR
# 重命名生成的pytorch_model.bin为pytorch_model.pt
mv $CHECKPOINT_DIR/pytorch_model.bin $CHECKPOINT_DIR/pytorch_model.pt
echo "Successfully converted to pytorch_model.pt"