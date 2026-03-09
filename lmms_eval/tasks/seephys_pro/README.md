# SeePhysPro Benchmark 使用指南

SeePhysPro 是一个多层次的物理问题视觉理解基准测试，用于评估多模态大语言模型在物理问题求解方面的能力。

## 目录

- [简介](#简介)
- [前置要求](#前置要求)
- [数据集准备](#数据集准备)
- [配置说明](#配置说明)
- [运行评估](#运行评估)
- [评估模式](#评估模式)
- [结果解读](#结果解读)
- [常见问题](#常见问题)

## 简介

SeePhysPro 基准测试包含四个难度级别：
- **Level 0**: 原始问题
- **Level 1**: 基础物理问题
- **Level 2**: 中等难度物理问题
- **Level 3**: 高级物理问题

每个级别都包含不同学科的物理问题，支持中英文双语，并包含图像、图表等视觉信息。

## 前置要求

### 1. 环境设置

确保已安装项目依赖：

```bash
# 创建虚拟环境（如果使用 uv）
uv venv
source .venv/bin/activate

# 安装依赖
uv pip install -e ".[all]"
```

### 2. API 配置

SeePhysPro 使用 `openai_compatible` 模型适配器，支持 OpenAI 兼容的 API。需要设置以下环境变量：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # 或你的 API 端点
```

如果使用 Azure OpenAI，可以设置：

```bash
export AZURE_OPENAI_API_KEY="your-azure-key"
export AZURE_OPENAI_API_BASE="https://your-resource.openai.azure.com"
export AZURE_OPENAI_API_VERSION="2024-08-01-preview"
```

### 3. 评估模型配置（LLM-as-a-Judge）

当使用 LLM-as-a-Judge 模式时（`quick_extract: false`），需要配置评估模型：

```bash
export JUDGE_MODEL_NAME="gpt-5-mini-2025-08-07"  # 或使用配置文件中的默认值
export JUDGE_API_KEY="your-judge-api-key"  # 可选，默认使用 OPENAI_API_KEY
export JUDGE_BASE_URL="https://api.openai.com/v1"  # 可选，默认使用 OPENAI_BASE_URL
```

## 数据集准备

### 数据集路径配置

SeePhysPro 数据集需要以 HuggingFace `save_to_disk` 格式存储在本地。在 `_default_template_seephys_pro.yaml` 中配置数据集路径：

```yaml
dataset_path: /path/to/seephys_pro_data/merged_hf
dataset_kwargs:
  token: True
  load_from_disk: true
```

**重要**: 请根据你的实际数据集路径修改 `_default_template_seephys_pro.yaml` 中的 `dataset_path` 字段。

数据集应包含以下字段：
- `question`: 问题文本
- `answer`: 标准答案
- `images`: 图像列表（PIL.Image 对象）
- `level`: 难度级别（0, 1, 2, 或 3）
- `discipline`: 学科分类
- `domain`: 领域分类
- `field`: 子领域分类
- `answer_type`: 答案类型
- `unit`: 单位（如适用）
- `error_range`: 误差范围（如适用）
- `sig_figs`: 有效数字位数（如适用）
- `language`: 语言（Chinese/English）

## 配置说明

### 任务配置文件

SeePhysPro 使用以下配置文件：

- `seephys_pro.yaml`: 主配置文件，定义任务组
- `_default_template_seephys_pro.yaml`: 默认模板配置
- `seephys_pro_level0.yaml`: Level 0 配置
- `seephys_pro_level1.yaml`: Level 1 配置
- `seephys_pro_level2.yaml`: Level 2 配置
- `seephys_pro_level3.yaml`: Level 3 配置
- `seephys_pro_all.yaml`: 所有级别配置

### 关键配置参数

在 `_default_template_seephys_pro.yaml` 中：

```yaml
generation_kwargs:
  max_tokens: 32768  # 最大生成 token 数
  temperature: 0.2  # 温度参数
  until: []  # 停止序列（空表示不清空）
  do_sample: false  # 是否采样

metadata:
  version: 0.0
  eval_model_name: "gpt-5-mini-2025-08-07"  # LLM-as-a-Judge 模型
  quick_extract: false  # false=LLM-as-a-Judge, true=快速正则提取
  max_new_tokens: 4096  # 评估时的最大新 token 数
  process_results_workers: 32  # 结果处理工作线程数
```

### 评估模式选择

- **`quick_extract: true`**: 使用正则表达式快速提取答案并比较（速度快但准确度较低）
- **`quick_extract: false`**: 使用 LLM-as-a-Judge 进行准确评估（推荐，准确度高但需要额外 API 调用）

## 运行评估

### 使用提供的运行脚本

项目提供了示例运行脚本 `run/SeePhysPro/run.sh`：

```bash
# 设置 API 密钥
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"

# 运行评估
bash run/SeePhysPro/run.sh
```

### 手动运行

#### 1. 评估所有级别

```bash
uv run python -m lmms_eval \
  --model openai_compatible \
  --model_args model_version=gpt-5.2,azure_openai=False,continual_mode=True,response_persistent_folder=./cache \
  --tasks seephys_pro \
  --batch_size 500 \
  --output_path ./logs/ \
  --log_samples \
  --limit 0.01
```

#### 2. 评估单个级别

```bash
# Level 0
uv run python -m lmms_eval \
  --model openai_compatible \
  --model_args model_version=gpt-5.2,azure_openai=False,continual_mode=True,response_persistent_folder=./cache \
  --tasks seephys_pro_level0 \
  --batch_size 500 \
  --output_path ./logs/ \
  --log_samples

# Level 1
uv run python -m lmms_eval \
  --model openai_compatible \
  --model_args model_version=gpt-5.2,azure_openai=False,continual_mode=True,response_persistent_folder=./cache \
  --tasks seephys_pro_level1 \
  --batch_size 500 \
  --output_path ./logs/ \
  --log_samples

# Level 2
uv run python -m lmms_eval \
  --model openai_compatible \
  --model_args model_version=gpt-5.2,azure_openai=False,continual_mode=True,response_persistent_folder=./cache \
  --tasks seephys_pro_level2 \
  --batch_size 500 \
  --output_path ./logs/ \
  --log_samples

# Level 3
uv run python -m lmms_eval \
  --model openai_compatible \
  --model_args model_version=gpt-5.2,azure_openai=False,continual_mode=True,response_persistent_folder=./cache \
  --tasks seephys_pro_level3 \
  --batch_size 500 \
  --output_path ./logs/ \
  --log_samples
```

#### 3. 评估所有数据（不分级别）

```bash
uv run python -m lmms_eval \
  --model openai_compatible \
  --model_args model_version=gpt-5.2,azure_openai=False,continual_mode=True,response_persistent_folder=./cache \
  --tasks seephys_pro_all \
  --batch_size 500 \
  --output_path ./logs/ \
  --log_samples
```

### 参数说明

- `--model`: 模型适配器名称（`openai_compatible`）
- `--model_args`: 模型参数
  - `model_version`: 模型版本（如 `gpt-5.2`, `gpt-4o` 等）
  - `azure_openai`: 是否使用 Azure OpenAI（`True`/`False`）
  - `continual_mode`: 是否启用持续模式（缓存响应）
  - `response_persistent_folder`: 响应缓存文件夹路径
- `--tasks`: 任务名称（`seephys_pro`, `seephys_pro_level0`, `seephys_pro_level1`, `seephys_pro_level2`, `seephys_pro_level3`, `seephys_pro_all`）
- `--batch_size`: 批处理大小
- `--output_path`: 输出路径
- `--log_samples`: 记录样本（保存详细结果）
- `--limit`: 限制评估样本数量（用于测试，`0.01` 表示 1%，完整评估时移除此参数）

## 评估模式

### 快速提取模式（quick_extract: true）

使用正则表达式从模型输出中提取答案，然后与标准答案进行符号比较：

- **优点**: 速度快，无需额外 API 调用
- **缺点**: 准确度较低，可能无法识别语义等价的答案

### LLM-as-a-Judge 模式（quick_extract: false，推荐）

使用另一个 LLM 作为评判者，判断模型答案是否与标准答案等价：

- **优点**: 准确度高，能识别语义等价的答案，考虑有效数字要求
- **缺点**: 需要额外的 API 调用，速度较慢

评估流程：
1. 首先尝试符号匹配（使用 SymPy 进行数学表达式比较）
2. 如果符号匹配失败，提取模型答案
3. 使用 LLM 评判者判断答案是否等价
4. 最多重试 3 次

## 结果解读

### 输出指标

评估完成后，会生成以下指标：

1. **eval_results**: 总体准确率
   - 所有样本的平均准确率
   - 按学科分类的准确率

2. **eval_results_by_discipline**: 按学科分类的详细结果
   - 每个学科的样本数量和准确率
   - 总体准确率

### 结果文件

在 `--output_path` 指定的目录下会生成：

- `*.json`: 评估结果 JSON 文件
- `*.jsonl`: 每个样本的详细结果（如果使用 `--log_samples`）

### 结果示例

```json
{
  "eval_results": 0.75234,
  "eval_results_by_discipline": {
    "Mechanics": {"num": 150, "acc": 0.78000},
    "Thermodynamics": {"num": 120, "acc": 0.74167},
    "Electromagnetism": {"num": 130, "acc": 0.72308},
    "Optics": {"num": 100, "acc": 0.75000},
    "Overall": {"num": 500, "acc": 0.75234}
  }
}
```

## 常见问题

### 1. 数据集路径错误

**问题**: `FileNotFoundError` 或数据集加载失败

**解决**: 
- 检查 `_default_template_seephys_pro.yaml` 中的 `dataset_path` 是否正确
- 确保数据集目录存在且包含必要的文件
- 验证数据集格式是否符合要求

### 2. API 密钥未设置

**问题**: `ValueError: OPENAI_API_KEY is required`

**解决**: 
- 设置 `OPENAI_API_KEY` 环境变量
- 如果使用 Azure，设置 `AZURE_OPENAI_API_KEY` 和 `AZURE_OPENAI_API_BASE`

### 3. 评估模型配置错误（LLM-as-a-Judge）

**问题**: LLM 评判者初始化失败

**解决**:
- 检查 `seephys_pro.yaml` 或 `_default_template_seephys_pro.yaml` 中的 `eval_model_name`
- 设置 `JUDGE_MODEL_NAME` 环境变量（如需要）
- 确保评估模型的 API 密钥已正确配置

### 4. 内存不足

**问题**: 处理大量图像时内存不足

**解决**:
- 减小 `--batch_size`
- 减少 `process_results_workers`（在配置文件中）
- 使用 `--limit` 参数先测试小样本

### 5. 答案提取失败

**问题**: 模型输出格式不符合预期，无法提取答案

**解决**:
- 检查模型提示词模板（`TEMPLATE_PATH` 环境变量）
- 确保模型输出包含 `<answer>...</answer>` 标签
- 考虑使用 LLM-as-a-Judge 模式以获得更好的容错性

### 6. 评估速度慢

**问题**: 评估过程耗时过长

**解决**:
- 使用 `quick_extract: true` 进行快速评估（但准确度较低）
- 增加 `process_results_workers` 以并行处理
- 使用 `continual_mode=True` 缓存响应，避免重复调用
- 减小 `--batch_size` 以降低内存压力

### 7. 自定义提示词模板

如果需要使用自定义提示词模板：

```bash
export TEMPLATE_PATH="/path/to/your/template.jinja"
```

模板文件应使用 Jinja2 语法，包含 `content` 和 `has_chinese` 变量。

## 更多信息

- 项目主文档: `docs/`
- 示例脚本: `examples/`
- 其他基准测试: `lmms_eval/tasks/`

## 引用

如果使用 SeePhysPro 基准测试，请引用相关论文（如有）。
