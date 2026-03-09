# SeePhys-Pro 完整运行命令与参数说明

## 1. 完整运行命令示例

```bash
# 基础运行（使用 OpenAI API）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --batch_size 1 \
  --log_samples

# 使用 vLLM 本地模型
python -m lmms_eval \
  --tasks seephys_pro_all \
  --model vllm \
  --model_args "model=llama3.2-vision,batch_size=8" \
  --batch_size 8 \
  --log_samples

# 自定义评估模型（Judge）
python -m lmms_eval \
  --tasks seephys_pro_level2 \
  --model openai \
  --model_args "model=gpt-4o" \
  --batch_size 4 \
  --log_samples \
  --task_args "eval_model_name=gpt-4o-mini"
```

## 2. SeePhys-Pro 任务选择

| 任务名 | 说明 |
|--------|------|
| seephys_pro_level1 | Level 1 难度题目 |
| seephys_pro_level2 | Level 2 难度题目 |
| seephys_pro_level3 | Level 3 难度题目 |
| seephys_pro_all | 全部级别 |

## 3. SeePhys-Pro 可配置参数（在 YAML 或 --task_args 中使用）

| 参数 | 说明 | 可选值 | 默认值 |
|------|------|--------|--------|
| metric_output_mode | 指标输出模式 | acc（仅准确率）<br>key_info_hit_rate（仅关键信息命中率）<br>both（同时输出） | both |
| process_results_workers | 后处理并行 worker 数量 | 正整数（建议 8-32） | 32 |
| process_results_max_in_flight | 最大并发任务数 | 正整数 | 128 |
| quick_extract | 是否使用快速正则提取（跳过 LLM Judge） | true / false | false |
| eval_model_name | Judge 使用的模型名称 | 任意 LLM 模型名 | gpt-5-mini-2025-08-07 |
| max_new_tokens | Judge 响应最大 token 数 | 正整数 | 4096 |
| key_info_max_retries | Key Info Judge 最大重试次数 | 正整数 | 3 |
| key_info_temperature | Key Info Judge 温度 | 0.0-2.0 | 0.2 |

## 4. 通用 CLI 参数

| 参数 | 说明 | 示例 |
|------|------|------|
| --tasks | 指定评测任务 | --tasks seephys_pro_level1 |
| --model | 指定模型类型 | --model openai / --model vllm / --model hf |
| --model_args | 模型参数 | --model_args "model=gpt-4o,temperature=0.2" |
| --batch_size | 批处理大小 | --batch_size 8 |
| --num_fewshot | Few-shot 数量 | --num_fewshot 0 |
| --limit | 限制评测样本数（用于测试） | --limit 10 |
| --log_samples | 保存样本级结果到 JSONL | --log_samples |
| --output_path | 结果输出目录 | --output_path ./results |
| --seed | 随机种子 | --seed 42 |

## 5. 断点续传与缓存相关参数

### 5.1 请求构建缓存（--cache_requests）

用于缓存请求构建过程，加速重复运行。

| 参数值 | 说明 |
|--------|------|
| true | 启用缓存，重复运行时跳过已处理的样本 |
| refresh | 强制重新构建所有请求，忽略缓存 |
| delete | 清除缓存后退出 |

```bash
# 启用请求缓存（断点续传）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --cache_requests true

# 中断后重新运行，自动跳过已完成的样本
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --cache_requests true
```

### 5.2 响应持久化（continual_mode）

用于 API 模型中断后续跑，将模型响应保存到 JSON 文件。每次请求都会更新，**中断后重新运行会自动跳过已完成的样本**。

**适用场景**：长时间评测可能中断，需要从中断处继续。

**参数（在 --model_args 中使用）：**

| 参数 | 说明 | 可选值 | 示例 |
|------|------|--------|------|
| continual_mode | 启用响应持久化 | true / false | continual_mode=true |
| response_persistent_folder | 响应缓存目录 | 目录路径 | response_persistent_folder=./logs/eval_cache |

```bash
# 启用响应持久化（支持断点续跑）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o,continual_mode=true,response_persistent_folder=./logs/my_eval"

# 中断后重新运行，自动使用缓存的响应
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o,continual_mode=true,response_persistent_folder=./logs/my_eval"
```

### 5.3 模型响应缓存（--use_cache）

使用 SQLite 数据库缓存模型响应。首次评测时缓存，**重复评测同一数据集时直接读取缓存，避免重复调用 API**。

**适用场景**：同一数据集多次评测，节省 API 成本。

```bash
# 启用响应缓存
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --use_cache ./cache.db

# 再次运行，自动使用缓存
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --use_cache ./cache.db
```

### 5.4 请求构建缓存 vs 响应持久化的区别与关系

| 特性 | 请求构建缓存（--cache_requests） | 响应持久化（continual_mode） |
|------|------|------|
| 缓存阶段 | 请求构建阶段（build_requests） | 模型推理阶段（generate_until） |
| 缓存内容 | Prompt/上下文（fewshot 采样、模板应用） | 模型的实际响应文本 |
| 层级 | 输入侧缓存 | 输出侧缓存 |
| 目的 | 避免重复构建请求 | 避免重复调用 API |

**不会冲突，可以同时使用**（互补关系）：

```bash
# 同时启用两种缓存（推荐用于长时间评测）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o,continual_mode=true,response_persistent_folder=./logs/my_eval" \
  --cache_requests true \
  --log_samples
```

### 5.5 响应持久化 vs 模型响应缓存

| 特性 | 响应持久化（continual_mode） | 模型响应缓存（--use_cache） |
|------|------|------|
| 用途 | 断点续传，防止长任务中断丢进度 | 重复使用缓存，避免重复调用 API |
| 存储格式 | JSON 文件 | SQLite 数据库 |
| 触发条件 | 每次请求都保存 | 首次调用时缓存 |
| 适用场景 | 长时间评测可能中断 | 同一数据集多次评测 |

## 6. 环境变量

| 变量 | 说明 |
|------|------|
| OPENAI_API_KEY | OpenAI API 密钥（必需） |
| OPENAI_API_BASE | API 端点（可选，默认官方） |
| JUDGE_MODEL_NAME | Judge 模型名称（优先级高于 YAML） |
| JUDGE_API_KEY | Judge 专用 API Key |
| JUDGE_BASE_URL | Judge 专用端点 |

## 7. 推荐配置组合

```bash
# 快速测试（仅 ACC，串行）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --limit 5 \
  --task_args "metric_output_mode=acc,quick_extract=false"

# 生产运行（ACC + Key Info，并行）
python -m lmms_eval \
  --tasks seephys_pro_all \
  --model vllm \
  --model_args "model=llama3.2-vision,batch_size=16" \
  --batch_size 16 \
  --log_samples \
  --task_args "metric_output_mode=both,process_results_workers=32"

# 断点续传（使用请求缓存）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o" \
  --cache_requests true \
  --log_samples

# 断点续传（使用响应持久化）
python -m lmms_eval \
  --tasks seephys_pro_level1 \
  --model openai \
  --model_args "model=gpt-4o,continual_mode=true,response_persistent_folder=./logs/seephys_eval" \
  --log_samples
```
