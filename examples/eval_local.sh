#!/bin/bash
# ============================================================================
# SLURM Job Script for Model Evaluation
# 
# This script:
# 1. Sets up the environment and installs dependencies
# 2. Merges model checkpoints (if needed)
# 3. Starts a vLLM server for local model inference
# 4. Runs evaluation benchmarks using the local API
# 5. Cleans up resources on exit
# ============================================================================

#SBATCH --job-name=evalN1
#SBATCH --account=a130
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --partition=normal
#SBATCH --output=/iopsstor/scratch/cscs/yinyahuang/kunxiang/EXPS/slurm_output/slurm-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/yinyahuang/kunxiang/EXPS/slurm_output/slurm-%j.err
#SBATCH --environment=/iopsstor/scratch/cscs/yinyahuang/kunxiang/ENVS/single_node.toml

set -eu  # Exit on error and undefined variable

# ============================================================================
# Configuration Section
# ============================================================================

# Paths
WORK_DIR="/iopsstor/scratch/cscs/yinyahuang/kunxiang"
LMMS_EVAL_DIR="${WORK_DIR}/lmms-eval"
MODEL_MERGER_SCRIPT="${LMMS_EVAL_DIR}/tools/model_merger.py"

# Model Configuration
EXP_DIR="/capstor/scratch/cscs/yinyahuang/kunxiang/EXPS/PhysThinker_7b/grpo__wohint_merged1031_simplified_o3_easy_polished_dhint__rb256_gb128_ro8/global_step_200"  # save results here (logs)
MODEL_PATH="${EXP_DIR}/actor"
OUTPUT_CKPT="${MODEL_PATH}/huggingface"

# vLLM Server Configuration
VLLM_PORT=8000
VLLM_HOST="0.0.0.0"
VLLM_TENSOR_PARALLEL_SIZE=4
VLLM_GPU_MEMORY_UTIL=0.9
VLLM_MAX_MODEL_LEN=20000
VLLM_MAX_NUM_SEQS=256
VLLM_IMAGE_LIMIT=10

# Evaluation Configuration
TASKS="olympiadbench_physics_no_proof_all,phyx_mini,seephys"
# Available tasks:
# - olympiadbench_physics_no_proof_all (rule-based evaluation)
# - phyx_mini (LLM-as-a-judge)
# - seephys (LLM-as-a-judge)
# - hipho_ipho_2025 (LLM-as-a-judge)

BATCH_SIZE=128
EVAL_VERBOSITY="INFO"

# API Configuration (for LLM-as-a-judge evaluation)
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
if [ -z "$OPENAI_API_KEY" ]; then
    echo "Error: OPENAI_API_KEY is not set. Please export your judge API key before running."
    exit 1
fi
export OPENAI_API_BASE='https://api.deepinfra.com/v1/openai'

# Environment Variables
export HF_HOME="${WORK_DIR}/huggingface"
export HF_TOKEN="${HF_TOKEN:-}"
if [ -z "$HF_TOKEN" ]; then
    echo "Error: HF_TOKEN is not set. Please export a Hugging Face token before running."
    exit 1
fi
export LMMS_EVAL_USE_CACHE=True
export LM_HARNESS_CACHE_PATH="${EXP_DIR}/cache"
export LOCAL_URL="http://localhost:${VLLM_PORT}/v1"

# Server Management
LOG_FILE="vllm_server.log"
PID_FILE="vllm_server.pid"
MAX_WAIT_TIME=600  # Maximum wait time for server startup (seconds)

# ============================================================================
# Helper Functions
# ============================================================================

print_header() {
    echo "================================================================================"
    echo "$1"
    echo "================================================================================"
}

print_job_info() {
    print_header "SLURM Job Information"
    echo "Job ID: $SLURM_JOB_ID"
    echo "Job Name: $SLURM_JOB_NAME"
    echo "Node List: $SLURM_JOB_NODELIST"
    echo "Partition: $SLURM_JOB_PARTITION"
    echo "GPUs allocated: $SLURM_GPUS_ON_NODE"
    echo "CPUs allocated on node: $SLURM_CPUS_ON_NODE"
    echo "CPUs per task: $SLURM_CPUS_PER_TASK"
}

install_dependencies() {
    print_header "Installing Dependencies"
    pip install sty validators dotenv google-genai gradio imageio ipdb json_repair \
        nltk openpyxl portalocker timeout-decorator timm xlsxwriter matplotlib \
        tabulate pytablewriter sqlitedict evaluate sacrebleu loguru math_verify \
        latex2sympy2_extended
    pip install transformers==4.52.4
    pip install antlr4-python3-runtime==4.11
}

merge_model_checkpoint() {
    print_header "Merging Model Checkpoint"
    ls $MODEL_MERGER_SCRIPT
    if [ ! -d "$MODEL_PATH" ]; then
        echo "Error: Model path does not exist: $MODEL_PATH"
        exit 1
    fi
    
    if [ -f "$MODEL_MERGER_SCRIPT" ]; then
        python "$MODEL_MERGER_SCRIPT" --local_dir "$MODEL_PATH"
        echo "✓ Model checkpoint merged successfully"
    else
        echo "Error: Model merger script not found: $MODEL_MERGER_SCRIPT"
        exit 1
    fi
}

start_vllm_server() {
    print_header "Starting vLLM Server"
    
    # Check if port is already in use
    if lsof -Pi :${VLLM_PORT} -sTCP:LISTEN -t >/dev/null 2>&1; then
        echo "Warning: Port ${VLLM_PORT} is already in use"
        echo "Attempting to use existing server..."
        return 0
    fi
    
    # Start vLLM server
    nohup vllm serve "$OUTPUT_CKPT" \
        --host "$VLLM_HOST" \
        --port "$VLLM_PORT" \
        --tensor-parallel-size "$VLLM_TENSOR_PARALLEL_SIZE" \
        --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTIL" \
        --max-model-len "$VLLM_MAX_MODEL_LEN" \
        --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
        --trust-remote-code \
        --dtype auto \
        --limit_mm_per_prompt image="$VLLM_IMAGE_LIMIT" \
        > "$LOG_FILE" 2>&1 &
    
    local server_pid=$!
    echo $server_pid > "$PID_FILE"
    echo "✓ vLLM server started (PID: $server_pid)"
    echo "  Log file: $LOG_FILE"
    echo "  View logs: tail -f $LOG_FILE"
}

wait_for_server() {
    print_header "Waiting for vLLM Server to be Ready"
    
    local counter=0
    local check_interval=1
    
    while [ $counter -lt $MAX_WAIT_TIME ]; do
        if curl -s "http://localhost:${VLLM_PORT}/v1/models" | grep -q "object"; then
            echo "✓ vLLM server is ready!"
            return 0
        fi
        
        if [ $((counter % 10)) -eq 0 ] && [ $counter -gt 0 ]; then
            echo "  Waiting... (${counter}s / ${MAX_WAIT_TIME}s)"
        fi
        
        sleep $check_interval
        counter=$((counter + check_interval))
    done
    
    echo "✗ Error: vLLM server failed to start within ${MAX_WAIT_TIME} seconds"
    echo "Last 50 lines of log:"
    tail -n 50 "$LOG_FILE"
    return 1
}

run_evaluation() {
    print_header "Running Evaluation"
    
    cd "$LMMS_EVAL_DIR" || {
        echo "Error: Cannot change to directory: $LMMS_EVAL_DIR"
        exit 1
    }
    
    echo "Tasks: $TASKS"
    echo "Model: $OUTPUT_CKPT"
    echo "Output: ${EXP_DIR}/logs"
    
    python3 -m lmms_eval \
        --model local_api_compatible \
        --model_args "model_version=${OUTPUT_CKPT},base_url=${LOCAL_URL}" \
        --tasks "$TASKS" \
        --batch_size "$BATCH_SIZE" \
        --log_samples \
        --log_samples_suffix vllm \
        --output_path "${EXP_DIR}/logs" \
        --cache_requests true \
        --use_cache "${EXP_DIR}/cache" \
        --verbosity "$EVAL_VERBOSITY"
    
    echo "✓ Evaluation completed"
}

cleanup() {
    print_header "Cleaning Up"
    
    if [ -f "$PID_FILE" ]; then
        local pid=$(cat "$PID_FILE")
        if ps -p "$pid" > /dev/null 2>&1; then
            echo "Stopping vLLM server (PID: $pid)..."
            kill "$pid" || true
            wait "$pid" 2>/dev/null || true
            echo "✓ vLLM server stopped"
        fi
        rm -f "$PID_FILE"
    fi
}

# ============================================================================
# Main Execution
# ============================================================================

main() {
    # Set up error handling
    trap cleanup EXIT INT TERM
    
    # Print job information
    print_job_info
    
    # Setup environment
    ulimit -c 0
    install_dependencies
    
    # Prepare model
    merge_model_checkpoint
    
    # Start and wait for server
    start_vllm_server
    if ! wait_for_server; then
        exit 1
    fi
    
    # Additional wait for stability
    sleep 5
    
    # Run evaluation
    run_evaluation
    
    echo ""
    print_header "Evaluation Complete"
    echo "Results saved to: ${EXP_DIR}/logs"
}

# Execute main function
main "$@"
