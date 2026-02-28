module unload cuda
module load cuda/12.4

module load conda
conda activate simlingo
 
# Set environment variables
export CARLA_ROOT=/datashare/hin4sgh/carla
export WORK_DIR=/data/workspace/UHQ4SGH/mini_vlx
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla/":${PYTHONPATH}
export PYTHONPATH=$PYTHONPATH:${WORK_DIR}
 
export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO
export OMP_NUM_THREADS=64 # Limits pytorch to spawn at most num cpus cores threads
export OPENBLAS_NUM_THREADS=1  # Shuts off numpy multithreading, to avoid threads spawning other threads.
 
# Disable wandb to avoid connection issues
# export WANDB_MODE=disabled
export WANDB_MODE=offline
 
# Fix libmpfr.so.4 dependency issue for DeepSpeed compilation
# Add local lib directory with libmpfr.so.4 symlink
export LD_LIBRARY_PATH=${WORK_DIR}/lib:$LD_LIBRARY_PATH
 
# export TQDM_DISABLE=1
 
# Set training parameters
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# NUM_GPUS=8
# BS=12 # batch size
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export CUDA_VISIBLE_DEVICES=4,5,6,7
NUM_GPUS=8
BS=16 # batch size
NUM_WORKERS=16
 
# Create logs directory if it doesn't exist
mkdir -p logs
pwd
# Run training and save all output to log file
# python simlingo_base_training/train.py experiment=simlingo_base_1 data_module.batch_size=${BS} data_module.num_workers=${NUM_WORKERS} gpus=${NUM_GPUS} name=simlingo_no_language_seed1 2>&1 | tee logs/train_simlingo_no_language_seed1_$(date +%Y%m%d_%H%M%S).log
python simlingo_training/train.py experiment=simlingo_seed1 data_module.batch_size=${BS} data_module.num_workers=${NUM_WORKERS} gpus=${NUM_GPUS} name=simlingo_seed1 2>&1 | tee logs/train_simlingo_seed1_$(date +%Y%m%d_%H%M%S).log