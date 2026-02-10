hostname -i
module load conda
module load cuda/12.4
conda activate /fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_env

cd /home/uhq4sgh/code/mini_vlx

export PYTHONPATH="/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/carla/PythonAPI/carla":${PYTHONPATH}
export WORK_DIR="/home/uhq4sgh/code/mini_vlx"
export PYTHONPATH=$PYTHONPATH:${WORK_DIR}
export WANDB_MODE=offline
export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO

# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=0
# export NCCL_SHM_DISABLE=0


# Disable proxy to avoid connection timeouts
unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
unset no_proxy
unset NO_PROXY

# Hugging Face offline mode - use local cache only
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export OMP_NUM_THREADS=8 # Limits pytoerch to spawn at most num cpus cores thrads
export OPENBLAS_NUM_THREADS=1  # Shuts off numpy multithreading, to avoid threads spawning other threads.
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=0
python simlingo_training/train.py experiment=simlingo_seed1 data_module.batch_size=2 gpus=1 name=simlingo_seed1 enable_wandb=false 
    # resume=True resume_path=/data/workspace/UHQ4SGH/mini_vlx/outputs/2026_01_21_09_53_25_simlingo_seed1/checkpoints/last.ckpt

# export CUDA_VISIBLE_DEVICES=0
# python simlingo_training/train.py experiment=simlingo_seed1 data_module.batch_size=2 gpus=1 name=simlingo_seed1 enable_wandb=false

# nohup bash /data/workspace/UHQ4SGH/mini_vlx/hqs_train.sh > /data/workspace/UHQ4SGH/mini_vlx/logs/cls_training1.log 2>&1 &
