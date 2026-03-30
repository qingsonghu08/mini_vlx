## --- 环境加载 ---
module purge  # 清理之前的模块，防止版本冲突
module load conda
module load cuda/12.9

# 定义环境路径变量
export ENV_PATH="/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_b200_env/simlingo_b200"

# 使用 source activate 激活环境
source activate $ENV_PATH

## --- 路径与变量设置 ---
cd /home/uhq4sgh/code/mini_vlx
export WORK_DIR="/home/uhq4sgh/code/mini_vlx"
export CARLA_PATH="/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/carla/PythonAPI/carla"

# 设置 PYTHONHOME 指向符号链接目录以解决标准库问题
export PYTHONHOME=$ENV_PATH
export PYTHONPATH="${CARLA_PATH}:${WORK_DIR}"

# 离线与并发设置
export WANDB_MODE=disabled  # 完全禁用 WANDB
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1

## --- 运行训练 ---
NUM_GPUS=2
BS=32
NUM_WORKERS=8
# EXP_NAME="simlingo_seed1_$(date +%Y%m%d_%H%M)"
EXP_NAME="simlingo_baseline_$(date +%Y%m%d_%H%M)"

echo "Starting training on host: $(hostname)"

# 使用环境中的 python 可执行文件（完整路径，禁用 DeepSpeed）
# 添加 -u 标志使 Python 输出无缓冲
# 如果要恢复训练，取消下面的注释并设置正确的 checkpoint 路径
# resume_checkpoint="outputs/2026_02_28_11_03_31_simlingo_seed1_20260228_1102/checkpoints/epoch=005.ckpt"
resume_checkpoint="/home/uhq4sgh/code/mini_vlx/outputs/simlingo_baseline_20260313_0841/checkpoints/last.ckpt"

if [ -z "$resume_checkpoint" ]; then
    # 新训练
    $ENV_PATH/bin/python -u simlingo_training/train.py \
        experiment=simlingo_seed3_class \
        data_module.batch_size=${BS} \
        data_module.num_workers=${NUM_WORKERS} \
        gpus=${NUM_GPUS} \
        name=${EXP_NAME} \
        2>&1 | tee -i logs/${EXP_NAME}.log
else
    # 恢复训练
    echo "Resuming training from checkpoint: $resume_checkpoint"
    $ENV_PATH/bin/python -u simlingo_training/train.py \
        experiment=simlingo_seed3_class \
        data_module.batch_size=${BS} \
        data_module.num_workers=${NUM_WORKERS} \
        gpus=${NUM_GPUS} \
        name=${EXP_NAME} \
        resume=true \
        resume_path="$resume_checkpoint" \
        2>&1 | tee -i logs/${EXP_NAME}.log
fi

        # strategy=ddp \

# 单卡debug
# $ENV_PATH/bin/python -u simlingo_training/train.py \
#     experiment=simlingo_seed3_class \
#     data_module.batch_size=${BS} \
#     data_module.num_workers=${NUM_WORKERS} \
#     gpus=${NUM_GPUS} \
#     name=${EXP_NAME} \
#     2>&1 | tee -i logs/${EXP_NAME}.log