#!/bin/bash
# SimLingo Auto Evaluation Runner Script
# Usage: see auto_eval.md for details

set -e  # exit when error

# parameters you need to change!
REPO_PATH="/home/uhq4sgh/code/mini_vlx"
CARLA_ROOT="/fs/scratch/rb-bd-dlp-rng-dl01-cr-tfx/archive/special/tfx-901/carla"
USERNAME="uhq4sgh"
OUT_ROOT="uhq4sgh/eval_out/simlingo_eval_retrain_baseline_wo_cot"

# parameters you may want to change
# MODEL_CHECKPOINT="models/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt"
# MODEL_CHECKPOINT="models/my_class/checkpoints/last.ckpt/pytorch_model.pt"
# MODEL_CHECKPOINT="/home/uhq4sgh/code/mini_vlx/outputs/2026_03_05_08_50_44_simlingo_seed3_class_20260305_0850/checkpoints/a.ckpt/last.pt"
MODEL_CHECKPOINT="/home/uhq4sgh/code/mini_vlx/outputs/simlingo_baseline_20260319_1835/checkpoints/last.ckpt/pytorch_model.pt"
SEEDS=(1)
# SEEDS=(1 2 3)
TRIES=3
AGENT_FILE="team_code/agent_simlingo.py"
MAX_PARALLEL_JOBS=20
#COMPUTE_NODE=w090  # 已经取消，变成无效参数了
COMPUTE_NODE=w24n07
ONLY_TEST_FAILED=False

# default parameters
AGENT="simlingo"
BENCHMARK="bench2drive"
ROUTE_PATH="leaderboard/data/bench2drive_split"

show_help() {
    echo "SimLingo Evaluation Runner"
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
    echo "  --compute-node NODE           计算节点名称 (默认: $COMPUTE_NODE)"
    echo ""
    echo "示例:"
    echo "  $0 --seeds 1 2 --max-parallel-jobs 2"
    echo "  $0 --checkpoint outputs/simlingo/checkpoints/epoch=020.ckpt/pytorch_model.pt"
    echo "  $0 --repo-path /path/to/simlingo_vlx --username myuser"
    echo "  $0 --compute-node w091"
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
            CHECKPOINT="$2"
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
        --compute-node)
            COMPUTE_NODE="$2"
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
echo "=== SimLingo Evaluation Configuration ==="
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
echo "Compute Node: $COMPUTE_NODE"
echo "=========================================="

# check necessary files
if [[ ! -d "$REPO_PATH" ]]; then
    echo "Error: Repository path does not exist: $REPO_PATH"
    exit 1
fi

if [[ ! -f "$REPO_PATH/start_auto_eval_simlingo_bsub.py" ]]; then
    echo "Error: Evaluation script not found: $REPO_PATH/start_auto_eval_simlingo_bsub.py"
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

# create output directory
mkdir -p "$REPO_PATH/$OUT_ROOT"

# switch to repo directory
cd "$REPO_PATH"

echo "Switch to working directory: $(pwd)"

# activate conda environment (if exists)
if command -v conda &> /dev/null; then
    echo "Activate conda environment..."
    conda init
    conda activate simlingo || echo "Warning: Failed to activate simlingo environment, using current environment"
else
    echo "Warning: conda not found, using current Python environment"
fi

# build python command arguments
PYTHON_ARGS=(
    "start_auto_eval_simlingo_bsub.py"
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
    "--compute_node" "$COMPUTE_NODE"
    "--only_test_failed" "$ONLY_TEST_FAILED"
)

echo "Start evaluation..."
echo "Command: python ${PYTHON_ARGS[*]}"

# run python script
python "${PYTHON_ARGS[@]}"

echo "Evaluation completed!" 