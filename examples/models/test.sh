#!/bin/bash
#=========================================================================================
#SBATCH --job-name=1node
#SBATCH --account=a130
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --partition=normal
#SBATCH --output=/iopsstor/scratch/cscs/yinyahuang/kunxiang/EXPS/slurm_output/slurm-%j.out
#SBATCH --error=/iopsstor/scratch/cscs/yinyahuang/kunxiang/EXPS/slurm_output/slurm-%j.err
#SBATCH --environment=/iopsstor/scratch/cscs/yinyahuang/kunxiang/ENVS/single_node.toml
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node List: $SLURM_JOB_NODELIST"
echo "Partition: $SLURM_JOB_PARTITION"
echo "GPUs allocated: $SLURM_GPUS_ON_NODE"
echo "CPUs allocated on node: $SLURM_CPUS_ON_NODE"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "================================================================================"


# ==================== 1. General Environment ====================
export EXTRA_ARGS="$@"
ulimit -c 0


pip install sty validators dotenv google-genai gradio imageio ipdb json_repair nltk openpyxl portalocker timeout-decorator timm xlsxwriter matplotlib tabulate pytablewriter sqlitedict evaluate sacrebleu loguru math_verify latex2sympy2_extended
pip install transformers==4.52.4
pip install antlr4-python3-runtime==4.11

#EXP_DIR=/capstor/scratch/cscs/yinyahuang/kunxiang/EXPS/evaluation
export WORK=/iopsstor/scratch/cscs/yinyahuang/kunxiang
export HF_HOME=$WORK/huggingface
export HF_TOKEN="${HF_TOKEN:-}"

if [ -z "$HF_TOKEN" ]; then
    echo "Error: HF_TOKEN is not set. Please export a Hugging Face token before running."
    exit 1
fi

export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
if [ -z "$OPENAI_API_KEY" ]; then
    echo "Error: OPENAI_API_KEY is not set. Please export your API key before running."
    exit 1
fi
export OPENAI_API_BASE='https://api.openai.com/v1'


NODE_IP=$(hostname -I | awk '{print $1}')
PORT=8000
LOG_FILE="vllm_server.log"
PID_FILE="vllm_server.pid"


EXP_DIR=/capstor/scratch/cscs/yinyahuang/kunxiang/EXPS/PhysThinker_7b/grpo__merged1031_simplified_o3_mid__rb256_gb128_ro8/global_step_400
MODEL_PATH=/capstor/scratch/cscs/yinyahuang/kunxiang/EXPS/PhysThinker_7b/grpo__merged1031_simplified_o3_mid__rb256_gb128_ro8/global_step_400/actor
#MODEL_PATH=/capstor/scratch/cscs/yinyahuang/kunxiang/EXPS/PhysThinker_7b/grpo__jingyu_mcq_12k__rb512_gb128_mask/global_step_100/actor
python /iopsstor/scratch/cscs/yinyahuang/kunxiang/PAPO/scripts/model_merger.py --local_dir ${MODEL_PATH}
export OUTPUT_CKPT=${MODEL_PATH}/huggingface
#export OUTPUT_CKPT=Qwen/Qwen2.5-VL-7B-Instruct

export LOCAL_URL="http://localhost:8000/v1"
export LMMS_EVAL_USE_CACHE=True
export LM_HARNESS_CACHE_PATH=$EXP_DIR/cache
tasks=olympiadbench_physics_no_proof_all
# rule: olympiadbench_physics_no_proof_all
# llm-as-judge: olympiadbench_OE_MM_physics_all, phyx_mini

nohup vllm serve $OUTPUT_CKPT \
    --host 0.0.0.0 \
    --port $PORT \
    --tensor-parallel-size 4 \
    --gpu-memory-utilization 0.9 \
    --max-model-len 20000 \
    --max-num-seqs 256 \
    --trust-remote-code \
    --dtype auto \
    --limit_mm_per_prompt image=10 \
    > $LOG_FILE 2>&1 &

echo $! > $PID_FILE
echo "✓ vllm 服务已启动"
echo "   进程ID: $(cat $PID_FILE)"
echo "   查看日志: tail -f $LOG_FILE"

MAX_WAIT=600
COUNTER=0
while [ $COUNTER -lt $MAX_WAIT ]; do
    # 检查 models 端点是否返回模型列表
    if curl -s http://localhost:$PORT/v1/models | grep -q "object"; then
        echo "✓ vllm 服务已就绪，模型已加载!"
        break
    fi
    if [ $((COUNTER % 10)) -eq 0 ]; then
        echo "等待中... 已等待 ${COUNTER} 秒"
    fi
    sleep 1
    COUNTER=$((COUNTER + 1))
done

if [ $COUNTER -ge $MAX_WAIT ]; then
    echo "错误: vllm 服务启动超时"
    tail -n 50 $LOG_FILE
    exit 1
fi
sleep 5



cd /iopsstor/scratch/cscs/yinyahuang/kunxiang/lmms-eval
python3 -m lmms_eval \
    --model local_api_compatible \
    --model_args model_version=$OUTPUT_CKPT,base_url=$LOCAL_URL \
    --tasks $tasks \
    --batch_size 128 \
    --log_samples \
    --log_samples_suffix vllm \
    --output_path $EXP_DIR/logs \
    --cache_requests true \
    --use_cache $EXP_DIR/cache \
    --verbosity INFO

# Cleanup: Kill vllm server if it was started by this script
if [ -f "$PID_FILE" ]; then
    PID=$(cat $PID_FILE)
    if ps -p $PID > /dev/null 2>&1; then
        echo "Stopping vllm server (PID: $PID)..."
        kill $PID
        rm -f $PID_FILE
    fi
fi


