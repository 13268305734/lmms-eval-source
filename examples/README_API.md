# API-based Model Evaluation Guide

本指南介绍如何使用外部 API 调用模型进行测评，无需本地部署模型。

## 快速开始

### 基本用法

```bash
# 设置 API 配置
export EVAL_API_KEY="your-api-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"

# 运行评估
bash run/eval_api.sh
```

### 使用不同的 API 进行测评和评判

当需要测评模型和评判模型使用不同的 API 时：

```bash
# 测评模型 API（用于模型推理）
export EVAL_API_KEY="your-eval-api-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"

# 评判模型 API（用于 LLM-as-a-judge）
export JUDGE_API_KEY="your-judge-api-key"
export JUDGE_API_BASE="https://api.deepinfra.com/v1/openai"

# 运行评估
bash run/eval_api.sh
```

## 配置说明

### 环境变量

#### 测评模型配置（必需）

| 变量 | 说明 | 示例 |
|------|------|------|
| `EVAL_API_KEY` | 测评模型的 API 密钥 | `sk-...` |
| `EVAL_API_BASE` | 测评模型的 API 基础 URL | `https://api.openai.com/v1` |
| `EVAL_MODEL_NAME` | 模型名称/版本 | `gpt-4o`, `Qwen/Qwen2.5-VL-7B-Instruct` |

#### 评判模型配置（可选）

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `JUDGE_API_KEY` | 评判模型的 API 密钥 | 使用 `EVAL_API_KEY` |
| `JUDGE_API_BASE` | 评判模型的 API 基础 URL | 使用 `EVAL_API_BASE` |

**注意**: 如果未设置评判模型配置，将使用测评模型的配置。

#### 评估配置（可选）

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `TASKS` | 评估任务列表 | `olympiadbench_physics_no_proof_all,phyx_mini,seephys` |
| `BATCH_SIZE` | 批处理大小 | `128` |
| `OUTPUT_PATH` | 输出路径 | `./logs` |
| `CACHE_PATH` | 缓存路径 | `./cache` |
| `VERBOSITY` | 日志详细程度 | `INFO` |
| `ADDITIONAL_MODEL_ARGS` | 额外的模型参数 | 空 |

### model_args 参数说明

`--model_args` 接受逗号分隔的 `key=value` 格式参数。对于 `local_api_compatible` 模型，支持的参数包括：

| 参数 | 说明 | 默认值 | 示例 |
|------|------|--------|------|
| `model_version` | 模型名称/版本 | 必需 | `gpt-4o`, `Qwen/Qwen2.5-VL-7B-Instruct` |
| `base_url` | API 基础 URL | 必需 | `https://api.openai.com/v1` |
| `api_key` | API 密钥 | 可选（可用环境变量） | `sk-...` |
| `timeout` | 请求超时时间（秒） | `10` | `30` |
| `max_retries` | 最大重试次数 | `3` | `5` |
| `max_size_in_mb` | 最大图片大小（MB） | `1` | `5` |
| `batch_size` | 请求批处理大小 | `64` | `128` |

### 使用示例

#### 示例 1: 使用 OpenAI API

```bash
export EVAL_API_KEY="sk-proj-..."
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"
export TASKS="phyx_mini,seephys"

bash run/eval_api.sh
```

#### 示例 2: 使用 DeepInfra API

```bash
export EVAL_API_KEY="dD0KG9m51qpyyreMOzoZHG3z1BwvvtZv"
export EVAL_API_BASE="https://api.deepinfra.com/v1/openai"
export EVAL_MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"
export TASKS="olympiadbench_physics_no_proof_all"

bash run/eval_api.sh
```

#### 示例 3: 测评和评判使用不同 API

```bash
# 测评模型：使用 OpenAI
export EVAL_API_KEY="sk-openai-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"

# 评判模型：使用 DeepInfra（更便宜）
export JUDGE_API_KEY="deepinfra-key"
export JUDGE_API_BASE="https://api.deepinfra.com/v1/openai"

# 运行评估
export TASKS="phyx_mini,seephys"  # 这些任务需要 LLM-as-a-judge
bash run/eval_api.sh
```

#### 示例 4: 自定义模型参数

```bash
export EVAL_API_KEY="your-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"

# 添加额外的模型参数
export ADDITIONAL_MODEL_ARGS="timeout=30,max_retries=5,batch_size=64"

bash run/eval_api.sh
```

#### 示例 5: 在 SLURM 集群上运行

创建 `submit_api_eval.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=api_eval
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --output=api_eval_%j.out

# 设置 API 配置
export EVAL_API_KEY="your-api-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"
export JUDGE_API_KEY="your-judge-key"
export JUDGE_API_BASE="https://api.deepinfra.com/v1/openai"

# 设置评估任务
export TASKS="olympiadbench_physics_no_proof_all,phyx_mini,seephys"
export OUTPUT_PATH="./results_${SLURM_JOB_ID}"

# 运行评估
bash run/eval_api.sh
```

然后提交：

```bash
sbatch submit_api_eval.sh
```

## 支持的 API 提供商

### OpenAI

```bash
export EVAL_API_KEY="sk-..."
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"  # 或 gpt-4-turbo, gpt-3.5-turbo 等
```

### DeepInfra

```bash
export EVAL_API_KEY="your-deepinfra-key"
export EVAL_API_BASE="https://api.deepinfra.com/v1/openai"
export EVAL_MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"  # 或其他支持的模型
```

### Azure OpenAI

```bash
export EVAL_API_KEY="your-azure-key"
export EVAL_API_BASE="https://your-resource.openai.azure.com/v1"
export EVAL_MODEL_NAME="gpt-4"
```

### 其他 OpenAI 兼容的 API

任何兼容 OpenAI API 格式的服务都可以使用，只需设置相应的 `EVAL_API_BASE` 和 `EVAL_API_KEY`。

## 任务配置

### 需要 LLM-as-a-judge 的任务

以下任务需要使用 LLM 作为评判器，需要配置 `JUDGE_API_KEY` 和 `JUDGE_API_BASE`：

- `phyx_mini` - PhyX Mini 数据集
- `seephys` - SeePhys 数据集
- `hipho_*` - HiPhO 系列任务

### 仅规则匹配的任务

以下任务不需要 LLM-as-a-judge，只需要测评模型：

- `olympiadbench_physics_no_proof_all` - OlympiadBench Physics

### 组合任务

```bash
# 规则评估 + LLM-as-a-judge
export TASKS="olympiadbench_physics_no_proof_all,phyx_mini,seephys"

# 仅 LLM-as-a-judge 任务
export TASKS="phyx_mini,seephys,hipho_ipho_2025"
```

## 常见问题

### 1. API 密钥未设置

**错误**: `Error: EVAL_API_KEY is not set`

**解决**: 设置环境变量
```bash
export EVAL_API_KEY="your-api-key"
```

### 2. API 调用失败

**问题**: API 请求返回错误

**解决**:
- 检查 API 密钥是否正确
- 检查 API 基础 URL 是否正确
- 查看 API 提供商的速率限制
- 检查网络连接

### 3. 评判 API 未配置

**警告**: `Tasks require LLM-as-a-judge, but JUDGE_API_BASE or JUDGE_API_KEY is not set`

**解决**: 如果任务需要 LLM-as-a-judge，设置评判 API：
```bash
export JUDGE_API_KEY="your-judge-key"
export JUDGE_API_BASE="https://api.example.com/v1"
```

### 4. 模型名称错误

**问题**: API 返回模型不存在的错误

**解决**: 检查模型名称是否正确，不同 API 提供商支持的模型名称可能不同：
- OpenAI: `gpt-4o`, `gpt-4-turbo`, `gpt-3.5-turbo`
- DeepInfra: `Qwen/Qwen2.5-VL-7B-Instruct`, `meta-llama/Llama-3.1-70B-Instruct`

### 5. 超时错误

**问题**: 请求超时

**解决**: 增加超时时间
```bash
export ADDITIONAL_MODEL_ARGS="timeout=60"
```

### 6. 速率限制

**问题**: API 返回速率限制错误

**解决**:
- 降低批处理大小: `export BATCH_SIZE=64`
- 增加重试次数: `export ADDITIONAL_MODEL_ARGS="max_retries=10"`
- 使用不同的 API 密钥或升级 API 计划

## 性能优化

1. **批处理大小**: 根据 API 提供商的限制调整 `BATCH_SIZE`
2. **并发控制**: 某些 API 提供商对并发请求有限制
3. **缓存**: 启用缓存可以避免重复请求
4. **成本优化**: 
   - 使用更便宜的 API 进行评判（如 DeepInfra）
   - 使用更强大的 API 进行测评（如 OpenAI）

## 输出文件

评估完成后，结果保存在 `OUTPUT_PATH` 目录下：

- `results.json`: 评估结果汇总
- `samples_*.jsonl`: 每个样本的详细结果
- `config.yaml`: 评估配置

## 与本地模型评估的对比

| 特性 | API 评估 | 本地模型评估 |
|------|----------|--------------|
| 需要 GPU | ❌ | ✅ |
| 需要 vLLM | ❌ | ✅ |
| 设置复杂度 | 低 | 高 |
| 成本 | API 费用 | 计算资源 |
| 灵活性 | 高（可切换模型） | 低（需重新部署） |
| 延迟 | 网络延迟 | 本地延迟 |

## 最佳实践

1. **分离测评和评判 API**: 使用更便宜的 API 进行评判，节省成本
2. **使用缓存**: 启用缓存避免重复请求
3. **监控 API 使用**: 跟踪 API 调用次数和成本
4. **错误处理**: 脚本已包含基本的错误检查
5. **日志记录**: 使用 `VERBOSITY=DEBUG` 获取详细日志

