hostname -i
module load conda
module load cuda/12.4
conda activate simlingo

cd /data/workspace/UHQ4SGH/mini_vlx

export PYTHONPATH="/data/workspace/UHQ4SGH/carla/PythonAPI/carla":${PYTHONPATH}
export WORK_DIR="/data/workspace/UHQ4SGH/mini_vlx"
export PYTHONPATH=$PYTHONPATH:${WORK_DIR}
export WANDB_MODE=offline
export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO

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

export OMP_NUM_THREADS=4 # Limits pytoerch to spawn at most num cpus cores thrads
export OPENBLAS_NUM_THREADS=1  # Shuts off numpy multithreading, to avoid threads spawning other threads.
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python simlingo_training/train.py experiment=simlingo_seed1 data_module.batch_size=16 gpus=8 name=simlingo_seed1 enable_wandb=false
