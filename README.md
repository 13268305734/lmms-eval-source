# LMMS Eval 本地代码仓说明

本仓库是多模态模型评测框架，支持本地推理与 API 推理，内置多任务评测、LLM-as-a-judge、结果分级汇总与断点续跑能力。本文档基于当前代码实现编写，与 `examples/README.md`、`examples/README_API.md` 的旧说明存在差异时，以本文档与代码为准。

## 功能概览

- 本地 infer：支持 vLLM server + OpenAI 兼容 API 调用、以及 vLLM 直连推理。
- API infer：支持 OpenAI 兼容 API（OpenAI、DeepInfra、Azure 等）。
- judge：内置规则评判与 LLM-as-a-judge（SeePhys、PhyX、OlympiadBench 等）。
- 多级结果展示：任务级、分组级、子任务级聚合输出。
- 断点续跑：支持请求缓存与响应持久化（continual_mode）。

## 代码结构

- 入口与评测流程
  - `lmms_eval/__main__.py`：CLI 参数解析与评测入口
  - `lmms_eval/evaluator.py`：评测主流程与结果聚合
  - `lmms_eval/evaluator_utils.py`：分组/层级聚合与表格展示
- 模型后端
  - `lmms_eval/models/simple/local_api_compatible.py`：本地 OpenAI 兼容 API（如 vLLM server）
  - `lmms_eval/models/simple/openai_compatible.py`：外部 OpenAI 兼容 API
  - `lmms_eval/models/chat/openai_compatible.py`：对话式 OpenAI 兼容 API
  - `lmms_eval/models/chat/vllm.py`、`lmms_eval/models/chat/vllm_generate.py`：vLLM 直连
- 任务与评判
  - `lmms_eval/tasks/**.yaml`：任务配置
  - `lmms_eval/tasks/*/*_evals.py`：judge 逻辑
- 结果与日志
  - `lmms_eval/loggers/evaluation_tracker.py`：结果与样本保存
  - `lmms_eval/caching/cache.py`：请求构建缓存

## 安装与运行

### 安装

```bash
pip install -e .
```

### 查看可用任务

```bash
python3 -m lmms_eval --tasks list
```

## 本地推理（Local Infer）

推荐方式：启动 vLLM server，再用 `local_api_compatible` 评测。

示例脚本参考：`examples/eval_local.sh`

关键点：
- vLLM server 提供 OpenAI 兼容接口（`/v1/chat/completions`）
- `local_api_compatible` 使用 `base_url` 指向本地服务

最小命令示例：

```bash
python3 -m lmms_eval \
  --model local_api_compatible \
  --model_args "model_version=/path/to/ckpt,base_url=http://localhost:8000/v1" \
  --tasks olympiadbench_physics_no_proof_all \
  --batch_size 64 \
  --log_samples \
  --output_path ./logs
```

### vLLM 直连方式

示例脚本：`examples/models/vllm_qwen2vl.sh`

```bash
python3 -m lmms_eval \
  --model vllm \
  --model_args "model=Qwen/Qwen2.5-VL-7B-Instruct,tensor_parallel_size=4" \
  --tasks olympiadbench_OE_MM_physics_en_COMP \
  --batch_size 64 \
  --log_samples \
  --output_path ./logs
```

## API 推理（API Infer）

使用 OpenAI 兼容接口（OpenAI、DeepInfra、Azure 等）。

示例脚本参考：`examples/eval_api.sh`

```bash
export EVAL_API_KEY="your-api-key"
export EVAL_API_BASE="https://api.openai.com/v1"
export EVAL_MODEL_NAME="gpt-4o"

python3 -m lmms_eval \
  --model local_api_compatible \
  --model_args "model_version=${EVAL_MODEL_NAME},base_url=${EVAL_API_BASE},api_key=${EVAL_API_KEY}" \
  --tasks olympiadbench_physics_no_proof_all \
  --batch_size 64 \
  --log_samples \
  --output_path ./logs
```

也可以使用 `openai_compatible` / `openai_compatible_chat`：

```bash
python3 -m lmms_eval \
  --model openai_compatible \
  --model_args "model_version=gpt-4o,base_url=${EVAL_API_BASE},api_key=${EVAL_API_KEY}" \
  --tasks mme \
  --batch_size 1
```

## Judge（LLM-as-a-judge）

已实现并在多个任务中使用：

- SeePhys：`lmms_eval/tasks/seephys/seephys_evals.py`
- PhyX：`lmms_eval/tasks/phyx/phyx_evals.py`
- OlympiadBench MIMO：`lmms_eval/tasks/olympiadbench_mimo/olympiadbench_evals.py`

配置方式：通过环境变量指定 judge API 与模型名称，任务 YAML 里也包含默认评判模型。

常用环境变量：

```bash
export OPENAI_API_KEY="your-judge-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"
export JUDGE_MODEL_NAME="deepseek-ai/DeepSeek-V3.2"
```

SeePhys / PhyX 默认读取 `metadata.eval_model_name`，并使用 `OPENAI_API_KEY/BASE` 进行调用。

OlympiadBench 的 LLM judge 需要显式开启：

```bash
export OLYMPIADBENCH_USE_LLM_JUDGE=true
export OLYMPIADBENCH_LLM_MODEL="deepseek-ai/DeepSeek-V3.2"
```

## 结果输出与多级展示

评测结果会保存为：

- 聚合结果：`<output_path>/<model_name>/<datetime>_results.json`
- 样本结果：`<output_path>/<model_name>/<datetime>_samples_<task>.jsonl`

控制台会输出：

- 任务级表格（results）
- 分组级表格（groups），如果任务定义了分组聚合

相关逻辑：

- `lmms_eval/evaluator_utils.py:consolidate_group_results`
- `lmms_eval/utils.py:make_table`

## 缓存与断点续跑

### 请求构建缓存（非模型输出）

```bash
--cache_requests true|refresh|delete
```

用于加速请求构建，缓存存储在 `LM_HARNESS_CACHE_PATH` 或默认路径。

### 响应持久化（continual_mode）

OpenAI 兼容模型支持将模型响应持久化，达到断点续跑：

```bash
python3 -m lmms_eval \
  --model local_api_compatible \
  --model_args "model_version=...,base_url=...,continual_mode=True,response_persistent_folder=./cache" \
  --tasks seephys \
  --batch_size 64 \
  --output_path ./logs
```

该模式会在 `response_persistent_folder` 写入 `<model>_response.json`，再次运行可跳过已完成样本。

## 常用参数

- `--tasks`：任务列表，支持逗号分隔或 `--tasks list`
- `--model`：模型后端（`local_api_compatible`、`openai_compatible`、`vllm` 等）
- `--model_args`：模型参数字符串（逗号分隔 `key=value`）
- `--batch_size`：批大小
- `--log_samples`：输出样本级结果
- `--output_path`：结果输出路径
- `--use_cache`：模型响应缓存（依赖具体模型实现）
- `--cache_requests`：请求构建缓存

## 推荐脚本

- 本地评测（vLLM server）：`examples/eval_local.sh`
- API 评测：`examples/eval_api.sh`
- 模型示例：`examples/models/*.sh`

## 注意事项

- `examples/README.md` 与 `examples/README_API.md` 为旧版本说明，部分路径和变量与当前仓库不一致。
- judge 功能依赖 OpenAI 兼容 API 与相应 key。未配置时会报错或降级。
- `continual_mode` 仅对实现该参数的模型生效（如 `local_api_compatible`、`openai_compatible`）。

## 进一步扩展

- 任务新增：在 `lmms_eval/tasks/` 添加 YAML，并提供对应 `*_utils.py` 或 `*_evals.py`
- 模型新增：在 `lmms_eval/models/` 增加新模型类并注册
