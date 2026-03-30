
hostname -i
module load conda
module load cuda/12.9
conda activate /fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_b200_env

cd /home/uhq4sgh/code/mini_vlx
# export NCCL_NVLS_ENABLE=0 #应对NCCL 401 报错
export PYTHONPATH="/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/carla/PythonAPI/carla":${PYTHONPATH}
export WORK_DIR="/home/uhq4sgh/code/mini_vlx"
export PYTHONPATH=$PYTHONPATH:${WORK_DIR}
# export WANDB_MODE=offline
# export WANDB_MODE=disabled
export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO

# 离线模式：彻底屏蔽 Sentry, WandB 和 HuggingFace 联网尝试
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export SENTRY_MODE=offline
 
export OMP_NUM_THREADS=4 # Limits pytoerch to spawn at most num cpus cores thrads
export OPENBLAS_NUM_THREADS=1  # Shuts off numpy multithreading, to avoid threads spawning other threads.

NUM_GPUS=1
BS=16 # batch size
NUM_WORKERS=8
EXP_NAME="simlingo_seed1_$(date +%Y%m%d_%H%M)"
 
# Create logs directory if it doesn't exist
mkdir -p logs
echo "Starting training on host: $(hostname) [$(hostname -i)]"
export HYDRA_FULL_ERROR=1

/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_b200_env/bin/python simlingo_training/train.py \
    experiment=simlingo_seed1 \
    data_module.batch_size=${BS} \
    data_module.num_workers=${NUM_WORKERS} \
    gpus=${NUM_GPUS} \
    name=${EXP_NAME} \
    enable_wandb=false \
    2>&1 | tee logs/${EXP_NAME}.log
