# overall_change

本文汇总本次对 lmms-eval 框架的所有修改，来源于 `CHANGE_LOG.md`，并结合当前代码状态进行梳理。

## 1. SeePhys-Pro 任务体系与配置

- 新增 Level 0 子任务并扩展任务组层级（原 3 级扩展为 4 级），支持独立与全量评测。
- 默认数据集路径更新为本地 `seephys_pro_hf` 目录，README 同步示例与说明。
- SeePhys-Pro 评估配置加载优先 `_default_template_seephys_pro.yaml`，避免 metadata 缺失导致 hitrate 配置不生效。
- `seephys_pro.yaml` 中移除无效的 `doc_to_messages` 元数据配置，仅通过模板注册。

相关文件：
- `lmms_eval/tasks/seephys_pro/_default_template_seephys_pro.yaml`
- `lmms_eval/tasks/seephys_pro/seephys_pro.yaml`
- `lmms_eval/tasks/seephys_pro/README.md`

## 2. 任务输入与提示词构造 （卢）
  
- `doc_to_messages` 支持与模板注册，适配 chat 模式评测。
- 图像输入增强：支持 `dict(path/bytes)`、`memoryview`、`ndarray`、单对象等多种形态并统一转 RGB。
- 问题字段读取兼容 `problem`。
- 可选辅助提示开关 `SEEPHYS_PRO_USE_AUX_HINTS`，可注入 `visual_key_info/ablated_info`（默认关闭）。
- 提示词多次调整：最终稳定为“允许充分推理文本输出，最终答案仅放在 `<answer>` 中”。

相关文件：
- `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py`
- `lmms_eval/tasks/seephys_pro/_default_template_seephys_pro.yaml`

## 3. 正确性判定（规则优先 + judge 回退）（卢）

- 规则匹配增强：
  - `answer_type=option`：按字母集合去重排序匹配。
  - `answer_type=value`：单位归一化 + 数值提取 + `error_range` 容差判断。
  - LaTeX/标点/空格/中英文符号归一化。
  - 数值解析增强（科学计数、分数、LaTeX 数值、表达式）。
- 严格使用 `<answer>` 提取作为规则抽取入口；无 `<answer>` 直接判错。
- LLM judge 仅接收 `<answer>` 内容，避免 COT 干扰。
- 单位提取忽略 `<answer>` 标签，避免错误把标签内容当单位。

相关文件：
- `lmms_eval/tasks/seephys_pro/seephys_pro_evals.py`

## 4. Key Info 命中率评估

- 新增 visual key info 解析、key info judge、命中率聚合与并行化后处理。
- 支持输出模式切换（`acc`/`key_info_hit_rate`/`both`）。
- key info judge 改为基于模型完整输出（COT）评估，不再仅使用 `<answer>`。
- 增强调试输出：`key_info_judge_raw`、prompt/pred 长度、条目数等。
- 增加输入截断策略（列表项/回答长度/提示长度）以稳定评估。

相关文件：
- `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py`
- `lmms_eval/tasks/seephys_pro/seephys_pro_evals.py`

## 5. 生成与过滤输出

- samples 记录新增 `raw_resps`，保留完整输出以便调试。
- key info 评估输入切换为 raw COT。
- SeePhys-Pro 新增过滤器 `answer_box`，从 `<answer>` 中提取作为 `filtered_resps`。
- 评测时优先使用 raw 输出进行抽取匹配，`filtered_resps` 仅用于日志展示。

相关文件：
- `lmms_eval/evaluator.py`
- `lmms_eval/tasks/seephys_pro/_default_template_seephys_pro.yaml`
- `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py`

## 6. Judge 客户端与请求稳定性

- 判分模型支持 Azure/OpenAI/OpenRouter 多路径与线程内懒加载。
- OpenRouter 自动切换 `max_tokens`；推理模型启用 reasoning/降级策略。
- 空响应、限流等异常增强重试与日志记录；可配置备用模型。
- 默认 judge 模型调整以提升稳定性。

相关文件：
- `lmms_eval/tasks/seephys_pro/seephys_pro_evals.py`

## 7. 任务参数与运行时覆盖

- 新增 `--task_args`，可在 CLI 覆盖任务配置。
- 覆盖逻辑递归应用到任务组子任务。
- 支持读取 `METRIC_OUTPUT_MODE` 环境变量覆盖输出模式。

相关文件：
- `lmms_eval/evaluator.py`
- `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py`

## 8. 缓存与媒体处理

- 修复请求缓存序列化，保留 Instance 列表并仅清理不可序列化参数。
- `doc_to_messages` 直接传 PIL.Image，避免 base64 二次编码。

相关文件：
- `lmms_eval/evaluator.py`
- `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py`

## 9. 统计与日志输出

- 评测完成后输出回答 token 统计（总数/平均/样本数/来源）。
- 统计基于 `filtered_resps`，优先使用模型 tok_encode。

相关文件：
- `lmms_eval/evaluator.py`

## 10. 参数与提示词调整（纠错补全）

- 默认提示词模板位于 `lmms_eval/ prompts/math_adapt.jinja`，仅在设置 `TEMPLATE_PATH` 或默认模板被加载时生效；SeePhys-Pro 默认走 `seephys_pro_utils.py` 内部拼接提示。
- SeePhys-Pro 题目提示在 `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py` 中多次调整，当前要求“给出充分推理过程，最终答案仅放在 `<answer>` 中；数值题要求给出单位”。
- 生成参数实际来自 `_default_template_seephys_pro.yaml` 的 `generation_kwargs`（当前为 `max_tokens: 32768`、`temperature: 0.8`、`top_p: 1.0`、`until: []`、`do_sample: false`）。
- `max_new_tokens` 在 `_default_template_seephys_pro.yaml` 的 `metadata` 中为 `4096`，仅作为任务元数据用于框架映射；最终以 `generation_kwargs.max_tokens` 为准。
- 图像大小限制 `max_size_in_mb` 属于模型层参数，来自 `lmms_eval/models/simple/openai_compatible.py`，通过 `--model_args max_size_in_mb=...` 覆盖；默认值为 20。
- judge 侧默认参数在 `seephys_pro_evals.py` 的 `judger_generate` 中，当前 `max_tokens=4096`、`patience=3`，并根据 OpenRouter/推理模型自动切换 `max_tokens`/`max_completion_tokens` 与 reasoning/降级路径。
