# Model Evaluation Guide

本指南介绍如何使用本地模型或通过 API 调用其他模型来进行测评。

## 目录

- [快速开始](#快速开始)
- [使用本地模型进行测评](#使用本地模型进行测评)
- [使用 API 调用其他模型进行测评](#使用-api-调用其他模型进行测评)
- [配置说明](#配置说明)
- [支持的 Benchmark](#支持的-benchmark)
- [常见问题](#常见问题)

## 脚本说明

本目录包含两个主要脚本：

1. **`test.sh`**: 使用本地模型（通过 vLLM）进行测评
   - 适用于在集群上部署大模型
   - 需要 GPU 资源
   - 详见本文档

2. **`eval_api.sh`**: 使用外部 API 进行测评
   - 无需本地 GPU 资源
   - 支持不同的 API 用于测评和评判
   - 详见 [API 评估指南](README_API.md)

## 快速开始

### 1. 使用本地模型（推荐）

本地模型通过 vLLM 服务提供 API 接口，适合在集群上运行大模型。

```bash
# 修改 run/test.sh 中的配置
EXP_DIR="your/experiment/dir"
MODEL_PATH="${EXP_DIR}/actor"
TASKS="olympiadbench_physics_no_proof_all,phyx_mini,seephys"

# 提交 SLURM 任务
sbatch run/test.sh
```

### 2. 使用 API 调用其他模型

直接通过 API 调用外部模型（如 OpenAI、DeepInfra 等），无需本地部署。

**推荐方式**: 使用 `eval_api.sh` 脚本（详见 [API 评估指南](README_API.md)）

```bash
# 设置 API 配置
export EVAL_API_KEY="your-api-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"

# 运行评估
bash run/eval_api.sh
```

**手动方式**: 直接使用命令行

```bash
# 设置 API 配置
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"

# 运行评估
python3 -m lmms_eval \
    --model local_api_compatible \
    --model_args "model_version=gpt-4o,base_url=${OPENAI_API_BASE}" \
    --tasks olympiadbench_physics_no_proof_all,phyx_mini,seephys \
    --batch_size 128 \
    --output_path ./logs
```

## 使用本地模型进行测评

### 前置要求

1. **模型检查点**: 需要准备好模型检查点目录
2. **vLLM**: 确保已安装 vLLM
3. **GPU 资源**: 根据模型大小配置足够的 GPU

### 配置步骤

#### 1. 修改 `run/test.sh` 中的配置

```bash
# ============================================================================
# Configuration Section
# ============================================================================

# 实验目录和模型路径
EXP_DIR="/path/to/your/experiment"
MODEL_PATH="${EXP_DIR}/actor"  # 或直接指定检查点路径
OUTPUT_CKPT="${MODEL_PATH}/huggingface"

# vLLM 服务器配置
VLLM_PORT=8000
VLLM_TENSOR_PARALLEL_SIZE=4  # 根据 GPU 数量调整
VLLM_GPU_MEMORY_UTIL=0.9
VLLM_MAX_MODEL_LEN=20000

# 评估任务
TASKS="olympiadbench_physics_no_proof_all,phyx_mini,seephys"
BATCH_SIZE=128
```

#### 2. 配置 API 密钥（用于 LLM-as-a-judge）

某些 benchmark（如 `phyx_mini`, `seephys`）需要使用 LLM 作为评判器：

```bash
# 在 run/test.sh 中设置
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE='https://api.deepinfra.com/v1/openai'  # 或其他 API 端点
```

#### 3. 提交任务

```bash
sbatch run/test.sh
```

### 工作流程

脚本会自动执行以下步骤：

1. **环境设置**: 安装必要的依赖包
2. **模型合并**: 如果使用模型合并脚本，会自动合并检查点
3. **启动 vLLM 服务**: 在后台启动 vLLM 服务器
4. **等待服务就绪**: 检查服务是否成功启动（最多等待 10 分钟）
5. **运行评估**: 调用 `lmms_eval` 进行测评
6. **清理资源**: 评估完成后自动停止 vLLM 服务

### 查看日志

```bash
# 查看 SLURM 输出
tail -f slurm-<job-id>.out

# 查看 vLLM 服务器日志
tail -f vllm_server.log

# 查看评估结果
ls ${EXP_DIR}/logs/
```

## 使用 API 调用其他模型进行测评

### 支持的 API 提供商

- **OpenAI**: `https://api.openai.com/v1`
- **DeepInfra**: `https://api.deepinfra.com/v1/openai`
- **其他 OpenAI 兼容的 API**: 任何兼容 OpenAI API 格式的服务

### 配置步骤

#### 1. 设置环境变量

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"
```

#### 2. 直接运行评估（无需 vLLM）

创建一个简化的脚本 `run_eval_api.sh`:

```bash
#!/bin/bash

# 配置
export OPENAI_API_KEY="your-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"
export LMMS_EVAL_USE_CACHE=True

# 运行评估
python3 -m lmms_eval \
    --model local_api_compatible \
    --model_args "model_version=gpt-4o,base_url=${OPENAI_API_BASE}" \
    --tasks olympiadbench_physics_no_proof_all,phyx_mini,seephys \
    --batch_size 128 \
    --log_samples \
    --output_path ./logs \
    --cache_requests true \
    --use_cache ./cache \
    --verbosity INFO
```

#### 3. 执行

```bash
bash run_eval_api.sh
```

### 使用 HuggingFace 模型名称

如果 API 提供商支持直接使用 HuggingFace 模型名称：

```bash
python3 -m lmms_eval \
    --model local_api_compatible \
    --model_args "model_version=Qwen/Qwen2.5-VL-7B-Instruct,base_url=${OPENAI_API_BASE}" \
    --tasks phyx_mini,seephys \
    --batch_size 64
```

## 配置说明

### vLLM 服务器参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `VLLM_PORT` | 服务器端口 | 8000 |
| `VLLM_TENSOR_PARALLEL_SIZE` | 张量并行大小（GPU 数量） | 4 |
| `VLLM_GPU_MEMORY_UTIL` | GPU 内存利用率 | 0.9 |
| `VLLM_MAX_MODEL_LEN` | 最大模型长度 | 20000 |
| `VLLM_MAX_NUM_SEQS` | 最大并发序列数 | 256 |
| `VLLM_IMAGE_LIMIT` | 每个 prompt 的最大图片数 | 10 |

### 评估参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `BATCH_SIZE` | 批处理大小 | 128 |
| `TASKS` | 评估任务列表 | 见下方 |
| `EVAL_VERBOSITY` | 日志详细程度 | INFO |

### 环境变量

| 变量 | 说明 |
|------|------|
| `OPENAI_API_KEY` | API 密钥（用于 LLM-as-a-judge） |
| `OPENAI_API_BASE` | API 基础 URL |
| `HF_HOME` | HuggingFace 缓存目录 |
| `HF_TOKEN` | HuggingFace 访问令牌 |
| `LMMS_EVAL_USE_CACHE` | 是否使用缓存 |
| `LM_HARNESS_CACHE_PATH` | 缓存路径 |

## 支持的 Benchmark

### 1. OlympiadBench Physics

- **任务名称**: `olympiadbench_physics_no_proof_all`
- **评估方式**: 规则匹配（rule-based）
- **说明**: 物理竞赛题目，不需要 LLM-as-a-judge

```bash
TASKS="olympiadbench_physics_no_proof_all"
```

### 2. PhyX Mini

- **任务名称**: `phyx_mini`
- **评估方式**: LLM-as-a-judge
- **说明**: 物理问题数据集，需要配置 `OPENAI_API_KEY`

```bash
TASKS="phyx_mini"
# 需要设置 OPENAI_API_KEY 和 OPENAI_API_BASE
```

### 3. SeePhys

- **任务名称**: `seephys`
- **评估方式**: LLM-as-a-judge
- **说明**: 视觉物理问题，需要配置 `OPENAI_API_KEY`

```bash
TASKS="seephys"
# 需要设置 OPENAI_API_KEY 和 OPENAI_API_BASE
```

### 4. HiPhO

- **任务名称**: `hipho_ipho_2025` (或其他 HiPhO 子任务)
- **评估方式**: LLM-as-a-judge
- **说明**: 国际物理奥林匹克题目

```bash
TASKS="hipho_ipho_2025"
# 需要设置 OPENAI_API_KEY 和 OPENAI_API_BASE
```

### 组合多个任务

```bash
# 规则评估 + LLM-as-a-judge
TASKS="olympiadbench_physics_no_proof_all,phyx_mini,seephys"

# 仅 LLM-as-a-judge 任务
TASKS="phyx_mini,seephys,hipho_ipho_2025"
```

## 常见问题

### 1. vLLM 服务启动失败

**问题**: 服务在 10 分钟内无法启动

**解决方案**:
- 检查 GPU 内存是否足够
- 查看 `vllm_server.log` 获取详细错误信息
- 尝试降低 `VLLM_GPU_MEMORY_UTIL` 或 `VLLM_MAX_MODEL_LEN`
- 检查端口是否被占用: `lsof -i :8000`

### 2. API 调用失败

**问题**: LLM-as-a-judge 评估时 API 调用失败

**解决方案**:
- 检查 `OPENAI_API_KEY` 是否正确设置
- 检查 `OPENAI_API_BASE` 是否正确
- 查看 API 提供商的速率限制
- 检查网络连接

### 3. 模型路径不存在

**问题**: `MODEL_PATH` 指定的路径不存在

**解决方案**:
- 确认模型检查点路径正确
- 如果使用模型合并，确保合并脚本路径正确
- 检查文件系统权限

### 4. 内存不足

**问题**: GPU 内存不足导致 OOM

**解决方案**:
- 降低 `VLLM_GPU_MEMORY_UTIL` (例如: 0.8)
- 降低 `VLLM_MAX_MODEL_LEN` (例如: 16384)
- 降低 `VLLM_MAX_NUM_SEQS` (例如: 128)
- 增加 `VLLM_TENSOR_PARALLEL_SIZE` 以使用更多 GPU

### 5. 评估结果为空

**问题**: 评估完成后没有生成结果文件

**解决方案**:
- 检查 `--output_path` 路径是否正确
- 检查任务名称是否正确
- 查看评估日志中的错误信息
- 确认数据集已正确下载

### 6. 缓存问题

**问题**: 想要重新运行评估但使用了旧缓存

**解决方案**:
```bash
# 清除缓存
rm -rf ${EXP_DIR}/cache

# 或禁用缓存
export LMMS_EVAL_USE_CACHE=False
```

## 性能优化建议

1. **批处理大小**: 根据模型和 GPU 内存调整 `BATCH_SIZE`
2. **并发数**: 调整 `VLLM_MAX_NUM_SEQS` 以平衡吞吐量和延迟
3. **缓存**: 启用缓存可以显著加速重复评估
4. **API 调用**: 对于 LLM-as-a-judge，考虑使用更快的 API 提供商

## 输出文件说明

评估完成后，结果保存在 `${EXP_DIR}/logs/` 目录下：

- `results.json`: 评估结果汇总
- `samples_*.jsonl`: 每个样本的详细结果
- `config.yaml`: 评估配置

## 联系与支持

如有问题，请查看：
- 项目文档: `docs/`
- 任务指南: `docs/task_guide.md`
- 模型指南: `docs/model_guide.md`

