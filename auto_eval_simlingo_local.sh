#!/bin/bash
# SimLingo Auto Evaluation Runner Script (Local Version without LSF)
# Usage: see auto_eval.md for details
# ## bsub -Is -q batch_a100 -n 8 -M 8000 -gpu "num=1:mode=exclusive_process" /bin/bash

set -e  # exit when error

# parameters you need to change!
REPO_PATH="/home/uhq4sgh/code/mini_vlx"
CARLA_ROOT="/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/carla"
USERNAME="uhq4sgh"
OUT_ROOT="uhq4sgh/eval_out/simlingo_eval_class_wo_cot"

# parameters you may want to change
# MODEL_CHECKPOINT="models/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
# MODEL_CHECKPOINT="outputs/2025_08_22_22_24_59_simlingo_seed1/checkpoints/epoch=013.ckpt/pytorch_model.pt"
MODEL_CHECKPOINT="/home/uhq4sgh/code/mini_vlx/outputs/2026_03_05_08_50_44_simlingo_seed3_class_20260305_0850/checkpoints/a.ckpt/last.pt"

SEEDS=(3)
# SEEDS=(1 2 3)
TRIES=3
AGENT_FILE="team_code/agent_simlingo.py"
MAX_PARALLEL_JOBS=1  # Reduced default for local execution
ONLY_TEST_FAILED=True
GPU_IDS="0"  # Comma-separated list of GPU IDs to use (e.g., "0,1,2"). Empty means auto-detect all available GPUs.

# default parameters
AGENT="simlingo"
BENCHMARK="bench2drive"
ROUTE_PATH="leaderboard/data/bench2drive_split"

show_help() {
    echo "SimLingo Local Evaluation Runner (without LSF)"
    echo ""
    echo "使用方法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  -h, --help                    显示此帮助信息"
    echo "  --repo-path PATH              仓库路径 (默认: $REPO_PATH)"
    echo "  --username USER               用户名 (默认: $USERNAME)"
    echo "  --agent AGENT                 代理名称 (默认: $AGENT)"
    echo "  --checkpoint PATH             模型检查点路径 (默认: $MODEL_CHECKPOINT)"
    echo "  --benchmark BENCHMARK         基准测试名称 (默认: $BENCHMARK)"
    echo "  --route-path PATH             路由文件路径 (默认: $ROUTE_PATH)"
    echo "  --seeds SEED1 SEED2 ...       种子列表 (默认: ${SEEDS[*]})"
    echo "  --tries NUM                   重试次数 (默认: $TRIES)"
    echo "  --out-root PATH               输出根目录 (默认: $OUT_ROOT)"
    echo "  --carla-root PATH             CARLA安装路径 (默认: $CARLA_ROOT)"
    echo "  --agent-file PATH             代理文件路径 (默认: $AGENT_FILE)"
    echo "  --max-parallel-jobs NUM       最大并行作业数 (默认: $MAX_PARALLEL_JOBS)"
    echo "  --only-test-failed BOOL       是否仅测试失败路由 (默认: $ONLY_TEST_FAILED)"
    echo "  --gpu-ids GPU_LIST            指定使用的GPU ID列表，逗号分隔 (例如: 0,1,2)。为空则自动检测所有可用GPU (默认: $GPU_IDS)"
    echo ""
    echo "注意:"
    echo "  - 此脚本不需要LSF，使用本地进程管理"
    echo "  - 建议根据系统性能调整最大并行作业数"
    echo "  - 确保CARLA服务器未在使用目标端口"
    echo ""
    echo "示例:"
    echo "  $0 --seeds 1 2 --max-parallel-jobs 2"
    echo "  $0 --checkpoint outputs/simlingo/checkpoints/epoch=020.ckpt/pytorch_model.pt"
    echo "  $0 --repo-path /path/to/simlingo_vlx --username myuser"
    echo "  $0 --only-test-failed True"
    echo "  $0 --gpu-ids 0,1 --max-parallel-jobs 2  # 仅使用GPU 0和1"
    echo "  $0 --gpu-ids 2    # 仅使用GPU 2"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            exit 0
            ;;
        --repo-path)
            REPO_PATH="$2"
            shift 2
            ;;
        --username)
            USERNAME="$2"
            shift 2
            ;;
        --agent)
            AGENT="$2"
            shift 2
            ;;
        --checkpoint)
            MODEL_CHECKPOINT="$2"
            shift 2
            ;;
        --benchmark)
            BENCHMARK="$2"
            shift 2
            ;;
        --route-path)
            ROUTE_PATH="$2"
            shift 2
            ;;
        --seeds)
            SEEDS=()
            shift
            while [[ $# -gt 0 && ! $1 =~ ^-- ]]; do
                SEEDS+=("$1")
                shift
            done
            ;;
        --tries)
            TRIES="$2"
            shift 2
            ;;
        --out-root)
            OUT_ROOT="$2"
            shift 2
            ;;
        --carla-root)
            CARLA_ROOT="$2"
            shift 2
            ;;
        --agent-file)
            AGENT_FILE="$2"
            shift 2
            ;;
        --max-parallel-jobs)
            MAX_PARALLEL_JOBS="$2"
            shift 2
            ;;
        --only-test-failed)
            ONLY_TEST_FAILED="$2"
            shift 2
            ;;
        --gpu-ids)
            GPU_IDS="$2"
            shift 2
            ;;
        *)
            echo "未知选项: $1"
            show_help
            exit 1
            ;;
    esac
done

# check parameters
echo "=== SimLingo Local Evaluation Configuration ==="
echo "Repository Path: $REPO_PATH"
echo "Username: $USERNAME"
echo "Agent: $AGENT"
echo "Model Checkpoint: $MODEL_CHECKPOINT"
echo "Benchmark: $BENCHMARK"
echo "Route Path: $ROUTE_PATH"
echo "Seeds: ${SEEDS[*]}"
echo "Tries: $TRIES"
echo "Output Root: $OUT_ROOT"
echo "CARLA Root: $CARLA_ROOT"
echo "Agent File: $AGENT_FILE"
echo "Max Parallel Jobs: $MAX_PARALLEL_JOBS"
echo "Only Test Failed: $ONLY_TEST_FAILED"
echo "GPU IDs: $GPU_IDS"
echo "================================================"

# check necessary files
if [[ ! -d "$REPO_PATH" ]]; then
    echo "Error: Repository path does not exist: $REPO_PATH"
    exit 1
fi

if [[ ! -f "$REPO_PATH/start_auto_eval_simlingo_local.py" ]]; then
    echo "Error: Local evaluation script not found: $REPO_PATH/start_auto_eval_simlingo_local.py"
    exit 1
fi

# check checkpoint file
if [[ ! -d "$REPO_PATH/$MODEL_CHECKPOINT" ]] && [[ ! -f "$REPO_PATH/$MODEL_CHECKPOINT" ]]; then
    echo "Warning: Checkpoint path does not exist: $REPO_PATH/$MODEL_CHECKPOINT"
    echo "Please confirm the path is correct"
    read -p "Continue? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# check route file directory
if [[ ! -d "$REPO_PATH/$ROUTE_PATH" ]]; then
    echo "Error: Route file directory does not exist: $REPO_PATH/$ROUTE_PATH"
    exit 1
fi

# check agent file
if [[ ! -f "$REPO_PATH/$AGENT_FILE" ]]; then
    echo "Error: Agent file does not exist: $REPO_PATH/$AGENT_FILE"
    exit 1
fi

# check CARLA installation
if [[ ! -d "$CARLA_ROOT" ]]; then
    echo "Warning: CARLA root directory does not exist: $CARLA_ROOT"
    echo "Please confirm the path is correct"
    read -p "Continue? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# System resource check
echo ""
echo "=== System Resource Check ==="
echo "CPU cores: $(nproc)"
echo "Available memory: $(free -h | grep '^Mem:' | awk '{print $7}')"

# GPU detection
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "=== GPU Information ==="
    GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits | head -1)
    echo "Total GPUs detected: $GPU_COUNT"
    
    # Show GPU details
    nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu --format=csv,noheader | while read line; do
        echo "  $line"
    done
    
    # Check available GPUs with sufficient memory
    AVAILABLE_GPUS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '$2 > 4000 {print $1}' | wc -l)
    echo "GPUs with >4GB free memory: $AVAILABLE_GPUS"
    
    if [[ $AVAILABLE_GPUS -eq 0 ]]; then
        echo "Error: No GPUs with sufficient memory available!"
        echo "Please free up GPU memory or wait for running jobs to complete."
        exit 1
    fi
    
    # Adjust max parallel jobs based on available GPUs
    if [[ $MAX_PARALLEL_JOBS -gt $AVAILABLE_GPUS ]]; then
        echo "Note: Reducing max parallel jobs from $MAX_PARALLEL_JOBS to $AVAILABLE_GPUS (available GPUs)"
        MAX_PARALLEL_JOBS=$AVAILABLE_GPUS
    fi
else
    echo "Warning: nvidia-smi not found. GPU detection will be handled by Python script."
fi

echo "Max parallel jobs: $MAX_PARALLEL_JOBS"

if [[ $MAX_PARALLEL_JOBS -gt $(nproc) ]]; then
    echo "Warning: Requested parallel jobs ($MAX_PARALLEL_JOBS) exceeds available CPU cores ($(nproc))"
    echo "This may cause performance issues."
    read -p "Continue? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check if CARLA processes are already running
CARLA_PROCESSES=$(pgrep -f "CarlaUE4" | wc -l)
if [[ $CARLA_PROCESSES -gt 0 ]]; then
    echo "Warning: Found $CARLA_PROCESSES existing CARLA processes running"
    echo "This may cause port conflicts during evaluation"
    read -p "Kill existing CARLA processes? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Killing existing CARLA processes..."
        pkill -f "CarlaUE4" || echo "No CARLA processes to kill"
        sleep 3
    fi
fi

# create output directory
mkdir -p "$REPO_PATH/$OUT_ROOT"

# switch to repo directory
cd "$REPO_PATH"

echo "Switch to working directory: $(pwd)"

# activate conda environment (if exists)
# if command -v conda &> /dev/null; then
#     echo "Activate conda environment..."
#     # Source conda initialization
#     if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
#         source "$HOME/miniconda3/etc/profile.d/conda.sh"
#     elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
#         source "$HOME/anaconda3/etc/profile.d/conda.sh"
#     fi
    
#     conda activate simlingo || echo "Warning: Failed to activate simlingo environment, using current environment"
# else
#     echo "Warning: conda not found, using current Python environment"
# fi

module load conda
conda activate /fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/special/tfx-901/rai-ap/share_code/simlingo_env

# Check Python and required packages
echo ""
echo "=== Python Environment Check ==="
echo "Python version: $(python --version)"
echo "Python path: $(which python)"

# Check if required packages are available
REQUIRED_PACKAGES=("ujson" "tqdm" "numpy")
for package in "${REQUIRED_PACKAGES[@]}"; do
    if python -c "import $package" 2>/dev/null; then
        echo "✓ $package is available"
    else
        echo "✗ $package is not available"
        echo "Please install missing packages: pip install $package"
        exit 1
    fi
done

# Final GPU check before starting
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "=== Final GPU Status Check ==="
    BUSY_GPUS=$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2 > 50 {print $1}' | wc -l)
    if [[ $BUSY_GPUS -gt 0 ]]; then
        echo "Warning: $BUSY_GPUS GPU(s) are currently busy (>50% utilization)"
        echo "Current GPU status:"
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader | while read line; do
            echo "  $line"
        done
        read -p "Continue anyway? (y/N): " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    else
        echo "✓ All GPUs are ready for evaluation"
    fi
fi

# build python command arguments
PYTHON_ARGS=(
    "start_auto_eval_simlingo_local.py"
    "--repo_path" "$REPO_PATH"
    "--username" "$USERNAME"
    "--agent" "$AGENT"
    "--model_checkpoint" "$MODEL_CHECKPOINT"
    "--benchmark" "$BENCHMARK"
    "--route_path" "$ROUTE_PATH"
    "--seeds" "${SEEDS[@]}"
    "--tries" "$TRIES"
    "--out_root" "$OUT_ROOT"
    "--carla_root" "$CARLA_ROOT"
    "--agent_file" "$AGENT_FILE"
    "--max_parallel_jobs" "$MAX_PARALLEL_JOBS"
    "--only_test_failed" "$ONLY_TEST_FAILED"
)

# Add GPU IDs parameter if specified
if [[ -n "$GPU_IDS" ]]; then
    PYTHON_ARGS+=("--gpu_ids" "$GPU_IDS")
fi

echo ""
echo "=== Starting Local Evaluation ==="
echo "Command: python ${PYTHON_ARGS[*]}"
echo "Press Ctrl+C to stop evaluation at any time"
echo "Logs will be saved in the working directory"
echo ""

# Function to handle cleanup on exit
cleanup() {
    echo ""
    echo "Received interrupt signal. Performing precise cleanup..."
    
    # Kill the Python evaluation script first - this will trigger its own cleanup
    echo "Stopping evaluation script..."
    local PYTHON_PID=$(pgrep -f "start_auto_eval_simlingo_local.py" | head -1)
    local tracking_file=""
    if [[ -n "$PYTHON_PID" ]]; then
        echo "Found Python evaluation script PID: $PYTHON_PID"
        tracking_file="/tmp/simlingo_eval_${PYTHON_PID}_processes.txt"
        kill -TERM "$PYTHON_PID" 2>/dev/null || true
        
        # Wait for graceful shutdown (Python script will clean up its own processes)
        echo "Waiting for graceful shutdown..."
        for i in {1..10}; do
            if ! kill -0 "$PYTHON_PID" 2>/dev/null; then
                echo "Python script gracefully shut down"
                break
            fi
            sleep 1
        done
        
        # Force kill if still running
        if kill -0 "$PYTHON_PID" 2>/dev/null; then
            echo "Force killing Python script..."
            kill -KILL "$PYTHON_PID" 2>/dev/null || true
        fi
    else
        echo "No Python evaluation script found running"
    fi
    
    # Give a moment for Python cleanup to complete
    sleep 2
    
    # Now only clean up processes that might be orphaned
    echo "Cleaning up any orphaned evaluation processes..."
    
    # Only kill leaderboard evaluator processes that are children of our session
    EVAL_PIDS=$(pgrep -f "python.*leaderboard_evaluator.py" | tr '\n' ' ')
    if [[ -n "$EVAL_PIDS" ]]; then
        echo "Found orphaned evaluator processes: $EVAL_PIDS"
        pkill -f "python.*leaderboard_evaluator.py" || true
        sleep 1
        pkill -9 -f "python.*leaderboard_evaluator.py" || true
    fi
    
    # Use tracking file for precise CARLA cleanup if available
    if [[ -f "$tracking_file" ]]; then
        echo "Using process tracking file for precise CARLA cleanup..."
        
        # Extract active ports from tracking file (only STARTED entries, not already CLEANED)
        active_ports=$(grep "^STARTED:" "$tracking_file" | cut -d: -f2,3 | sort -u)
        
        if [[ -n "$active_ports" ]]; then
            echo "Found tracked ports to clean up:"
            echo "$active_ports" | while read port_pair; do
                world_port=$(echo "$port_pair" | cut -d: -f1)
                tm_port=$(echo "$port_pair" | cut -d: -f2)
                echo "  World port: $world_port, TM port: $tm_port"
            done
            
            echo "Killing CARLA processes for tracked ports..."
            echo "$active_ports" | while read port_pair; do
                world_port=$(echo "$port_pair" | cut -d: -f1)
                tm_port=$(echo "$port_pair" | cut -d: -f2)
                
                # Kill processes using these specific ports
                pkill -TERM -f "CarlaUE4.*-world-port=${world_port}\b" 2>/dev/null || true
                pkill -TERM -f "CarlaUE4.*-carla-rpc-port=${world_port}\b" 2>/dev/null || true
            done
            
            sleep 2
            
            # Force kill any remaining processes for our tracked ports
            echo "Force killing any remaining processes for tracked ports..."
            echo "$active_ports" | while read port_pair; do
                world_port=$(echo "$port_pair" | cut -d: -f1)
                tm_port=$(echo "$port_pair" | cut -d: -f2)
                
                pkill -KILL -f "CarlaUE4.*-world-port=${world_port}\b" 2>/dev/null || true
                pkill -KILL -f "CarlaUE4.*-carla-rpc-port=${world_port}\b" 2>/dev/null || true
            done
        else
            echo "No active ports found in tracking file"
        fi
        
        # Clean up tracking file
        rm -f "$tracking_file" 2>/dev/null || true
        
    else
        echo "No tracking file found, using time-based cleanup as fallback..."
        
        # Find CARLA processes from our port ranges that are recent (started within last hour)
        RECENT_CARLA_PIDS=$(ps -eo pid,etime,cmd | grep -E "CarlaUE4.*-world-port=5[0-4][0-9]{3}" | awk '
            $2 !~ /-/ && $2 ~ /^[0-5]?[0-9]:[0-5][0-9]$/ { print $1 }
        ')
        
        if [[ -n "$RECENT_CARLA_PIDS" ]]; then
            echo "Found recent CARLA processes that might be from our session:"
            echo "$RECENT_CARLA_PIDS" | while read pid; do
                if [[ -n "$pid" ]]; then
                    echo "  PID $pid: $(ps -p $pid -o cmd --no-headers 2>/dev/null || echo 'Process already gone')"
                fi
            done
            
            echo "Killing recent CARLA processes..."
            echo "$RECENT_CARLA_PIDS" | while read pid; do
                if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
                    kill -TERM "$pid" 2>/dev/null || true
                fi
            done
            
            sleep 2
            
            # Force kill if still running
            echo "$RECENT_CARLA_PIDS" | while read pid; do
                if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
                    echo "Force killing CARLA process $pid"
                    kill -KILL "$pid" 2>/dev/null || true
                fi
            done
        else
            echo "No recent CARLA processes found that might be from our session"
        fi
    fi
    
    # Final status check
    REMAINING_EVAL=$(pgrep -f "leaderboard_evaluator.py" | wc -l)
    REMAINING_CARLA=$(pgrep -f "CarlaUE4.*-world-port=5[0-4][0-9][0-9][0-9]" | wc -l)
    
    if [[ $REMAINING_CARLA -gt 0 ]] || [[ $REMAINING_EVAL -gt 0 ]]; then
        echo "Status: $REMAINING_EVAL evaluator and $REMAINING_CARLA CARLA processes still running"
        if [[ $REMAINING_CARLA -gt 0 ]]; then
            echo "Note: Some CARLA processes may belong to other users/sessions and were left untouched"
        fi
    else
        echo "✓ All our evaluation processes cleaned up successfully"
    fi
    
    # Show final GPU status
    if command -v nvidia-smi &> /dev/null; then
        echo ""
        echo "Final GPU status:"
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
    fi
    
    echo "Cleanup completed"
}

# Set trap to run cleanup on script exit
trap cleanup EXIT

# run python script
python "${PYTHON_ARGS[@]}"

echo ""
echo "🎉 Local evaluation completed!"
echo "Check the generated log files for detailed results"
