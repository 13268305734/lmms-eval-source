# OlympiadBench LLM-as-a-Judge 使用说明

## 概述

为OlympiadBench添加了LLM-as-a-judge功能，参考了seephys的实现方式。该功能会对rule-based judge判断为错误的答案进行二次评估，使用LLM来判断答案是否正确。

## 工作原理

1. **第一步：Rule-based Judge**
   - 首先使用传统的rule-based judge（`OlympiadBenchEvaluator`）进行判断
   - 如果判断为正确（accuracy=1），直接返回结果

2. **第二步：LLM Judge（仅在rule-based判断为错误时）**
   - 如果rule-based judge判断为错误（accuracy=0）
   - 且启用了LLM judge功能
   - 则使用LLM进行二次评估
   - 如果LLM判断为正确，则更新accuracy=1

## 使用方法

### 1. 环境变量配置

启用LLM-as-a-judge功能需要设置以下环境变量：

```bash
# 启用LLM judge功能
export OLYMPIADBENCH_USE_LLM_JUDGE=true

# 设置LLM模型（可选，默认为 deepseek-ai/DeepSeek-V3.2）
export OLYMPIADBENCH_LLM_MODEL="deepseek-ai/DeepSeek-V3.2"

# 设置OpenAI API配置（用于调用LLM）
export OPENAI_API_KEY="your_api_key"
export OPENAI_API_BASE="https://api.deepinfra.com/v1/openai"  # 或其他兼容OpenAI的API
```

### 2. 安装依赖

```bash
pip install openai
```

### 3. 运行评估

正常运行评估命令即可，LLM judge会自动在后台工作：

```bash
python -m lmms_eval \
    --model local_api_compatible \
    --model_args "model_version=your_model,base_url=http://localhost:8000/v1" \
    --tasks olympiadbench_physics_en_no_proof \
    --batch_size 128 \
    --log_samples \
    --output_path ./logs
```

## 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 | 必需 |
|--------|------|--------|------|
| `OLYMPIADBENCH_USE_LLM_JUDGE` | 是否启用LLM judge | `false` | 是（启用时） |
| `OLYMPIADBENCH_LLM_MODEL` | LLM模型名称 | `deepseek-ai/DeepSeek-V3.2` | 否 |
| `OPENAI_API_KEY` | OpenAI API密钥 | - | 是（启用时） |
| `OPENAI_API_BASE` | API基础URL | `""` | 否 |

### LLM Judge特点

- **Few-shot Learning**: 包含11个示例（6个正确，5个错误）
- **重试机制**: 最多重试5次，使用不同的temperature
- **错误处理**: 包含完善的错误处理和日志记录
- **答案提取**: 自动从`\boxed{}`中提取答案

## 示例

### 示例1：Rule-based判断错误，LLM判断正确

```python
# Rule-based judge: accuracy = 0 (错误)
# LLM judge: res = 1 (正确)
# 最终结果: accuracy = 1 (LLM纠正了结果)
```

### 示例2：Rule-based判断正确

```python
# Rule-based judge: accuracy = 1 (正确)
# LLM judge: 不执行（因为rule-based已经判断为正确）
# 最终结果: accuracy = 1
```

## 日志

启用LLM judge后，会在日志中看到以下信息：

```
LLM-as-a-judge enabled with model: deepseek-ai/DeepSeek-V3.2
Rule-based judge marked as incorrect, trying LLM judge for doc 123
LLM judge corrected the answer for doc 123: Succeed (try 1)
```

## 注意事项

1. **性能影响**: LLM judge会增加评估时间，因为需要对每个rule-based判断为错误的答案调用API
2. **API成本**: 使用LLM judge会产生API调用费用
3. **网络要求**: 需要能够访问配置的API服务
4. **准确性**: LLM judge的准确性取决于使用的模型质量

## 与seephys的对比

| 特性 | seephys | olympiadbench |
|------|---------|---------------|
| 评估方式 | 全部使用LLM judge（如果启用） | 先rule-based，失败后LLM judge |
| 配置方式 | YAML metadata | 环境变量 |
| 适用场景 | 所有答案 | 仅rule-based判断为错误的答案 |

## 故障排查

### 问题1: LLM judge未启用

**症状**: 日志中没有看到"LLM-as-a-judge enabled"

**解决**: 检查环境变量 `OLYMPIADBENCH_USE_LLM_JUDGE` 是否设置为 `true`

### 问题2: API调用失败

**症状**: 日志中出现 "LLM judger API call failed"

**解决**: 
- 检查 `OPENAI_API_KEY` 是否正确
- 检查 `OPENAI_API_BASE` 是否正确
- 检查网络连接

### 问题3: OpenAI包未安装

**症状**: 日志中出现 "OpenAI package not installed"

**解决**: 运行 `pip install openai`

## 代码结构

- `olympiadbench_evals.py`: 包含 `OlympiadBenchLLMEvaluator` 类
- `en_utils.py`: 英文版本的process_results，支持LLM judge
- `zh_utils.py`: 中文版本的process_results，支持LLM judge

## 未来改进

- [ ] 支持配置文件（类似seephys.yaml）
- [ ] 添加更多few-shot示例
- [ ] 支持批量LLM judge以提高效率
- [ ] 添加LLM judge结果的统计信息

