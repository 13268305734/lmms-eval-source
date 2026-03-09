# TODOLIST：LMMS 评测链路能力分析与实施方案

## 1. 文档目标

本文件用于将当前代码仓的评测能力盘点与后续开发任务固化为可执行方案，覆盖以下四个问题：

1. API 调用 LLM 推理是否并行化。
2. 本地模型推理是否并行化。
3. Judge 是否并行化，以及当前多级结果展示能力。
4. 是否具备断点续传（中断后可续跑）能力。

并在此基础上提出新增功能：

- 基于样本字段 `visual key information list` 与模型 response 的命中率评估（0~1）。
- 与现有 Judge 使用同一评估模型。
- 在 judge 输出中可配置：仅 ACC、仅 Key Information Hit Rate、或同时输出。

---

## 2. 当前能力结论（可直接给研发和测试使用）

### 2.1 API LLM 推理并行化：已支持

- 同步线程并发：
  - `lmms_eval/models/chat/openai_compatible.py`
  - 使用 `ThreadPoolExecutor` 批量并发请求。
- 异步并发：
  - `lmms_eval/models/chat/async_openai.py`
  - 使用 `asyncio + Semaphore + as_completed`。

结论：API 推理已具备并发执行能力。

### 2.2 本地模型推理并行化：已支持

- vLLM 模型链路：
  - `lmms_eval/models/chat/vllm.py`
  - `lmms_eval/models/simple/vllm.py`
- 能力包含：批处理、线程化请求构造、vLLM 内部并行（含张量并行参数）。

结论：本地推理已具备并行能力。

### 2.3 Judge 并行化：框架支持，但 SeePhys 当前链路未充分利用

- 通用 judge 框架：
  - `lmms_eval/llm_judge/base.py`
  - 已支持 `asyncio.gather` 批并发评估。
- SeePhys 当前任务实现：
  - `lmms_eval/tasks/seephys/seephys_evals.py`
  - 通过任务内 `judger_generate` 同步请求评判。
- SeePhys 当前后处理并发度：
  - `lmms_eval/tasks/seephys/seephys.yaml` 中 `process_results_workers: 1`。

结论：

- 通用能力具备并发。
- 你当前 SeePhys 实际评估链路偏串行（仅后处理线程数可调，默认为 1）。

### 2.4 多级结果展示能力：已支持

当前结果展示分层完整：

1. 样本级：
   - 每样本可保存 `doc_id/doc/target/arguments/resps/filtered_resps/doc_hash + 指标`。
2. 任务级：
   - 任务聚合指标和 stderr。
3. 分组级：
   - 任务组聚合指标。
4. 全局级：
   - 模型配置、版本、样本数、higher_is_better、时间、git hash 等。

落盘形式：

- `*_results.json`（聚合）
- `*_samples_<task>.jsonl`（样本明细）

### 2.5 断点续传/续跑能力：已支持（但存在一项可优化点）

已具备三层续跑能力：

1. 请求构建缓存：
   - `--cache_requests true|refresh|delete`
   - 入口在 task build requests 链路。
2. 模型响应缓存（JSONL）：
   - 由 `LMMS_EVAL_USE_CACHE=True` 控制。
   - 已完成样本可跳过。
3. API 模型持续模式：
   - `continual_mode=True, response_persistent_folder=...`
   - 通过响应持久化文件续跑。

可优化点：

- CLI 参数 `--use_cache` 在当前主链路中主要用于记录配置信息，`CachingLMM` 封装类虽存在但未在 evaluator 主链路显式接入。

---

## 3. 新功能差距分析（Visual Key Information Hit Rate）

目标功能当前状态：未实现。

当前缺口：

1. 数据字段读取：
   - `seephys/seephys_pro` 任务中未读取并处理 `visual key information list`。
2. 评判逻辑：
   - 无 key information 命中率专用 prompt。
   - 无 0~1 命中率解析与输出。
3. 指标体系：
   - YAML `metric_list` 无 `key_info_hit_rate` 指标注册。
4. 输出控制：
   - 无 `acc | key_info_hit_rate | both` 的模式配置。

---

## 4. 实施原则（最小改动、可回滚、可验证）

1. 优先任务内增量改造，不改 evaluator 主循环。
2. 新增指标与已有 ACC 解耦，保证兼容旧结果。
3. 配置开关优先放 YAML metadata，避免硬编码。
4. 所有新增能力可通过 `--log_samples` 快速验收。

---

## 5. TODOLIST（执行清单）

## P0（必须完成）

- [ ] T1：在 `seephys` 任务支持读取 `visual key information list`。
- [ ] T2：新增 key info 命中率 judge prompt 与解析函数（0~1）。
- [ ] T3：在样本级 `process_results` 输出 `key_info_hit_rate`。
- [ ] T4：新增聚合函数 `mean(key_info_hit_rate)`。
- [ ] T5：在 `seephys.yaml` 增加 `metric_output_mode`：`acc | key_info_hit_rate | both`。
- [ ] T6：依据 `metric_output_mode` 控制最终输出指标。
- [ ] T7：补充最小验证命令与验收说明。

## P1（建议完成）

- [ ] T8：将同样能力同步到 `seephys_pro`。
- [ ] T9：将 `seephys` judge 并发能力提升（提高 `process_results_workers` 并补充限流策略）。
- [ ] T10：统一 README 中缓存说明，澄清 `--use_cache` 与实际生效路径。

## P2（优化项）

- [ ] T11：评估将 `seephys` judge 迁移到通用 `llm_judge` 异步批评估框架。
- [ ] T12：为 key info 命中率增加成本控制参数（重试、并发、超时、截断策略）。

---

## 6. 详细执行方案

### 阶段 A：SeePhys 主任务落地（优先）

目标：先在 `seephys` 跑通完整链路。

涉及文件：

- `lmms_eval/tasks/seephys/seephys_utils.py`
- `lmms_eval/tasks/seephys/seephys_evals.py`
- `lmms_eval/tasks/seephys/seephys.yaml`

实施要点：

1. 在 `process_results` 层新增 key info 评估调用。
2. key info 输出形态固定为 `[0,1]` 浮点，异常回退为 0。
3. 新增聚合函数并在 YAML 注册 metric。
4. 通过 metadata 控制输出模式，不破坏旧 ACC 流程。

交付物：

- 可在 results/samples 中看到可控输出模式。

### 阶段 B：SeePhys-Pro 对齐

目标：`seephys_pro` 与 `seephys` 行为一致。

涉及文件：

- `lmms_eval/tasks/seephys_pro/seephys_pro_utils.py`
- `lmms_eval/tasks/seephys_pro/seephys_pro_evals.py`
- `lmms_eval/tasks/seephys_pro/_default_template_seephys_pro.yaml`

实施要点：

1. 与阶段 A 方案同构，减少维护分叉。
2. 保留 discipline 分组统计，不与新指标冲突。

### 阶段 C：性能与稳定性优化

1. 评估 `process_results_workers` 与 API 限流平衡点。
2. 增加 prompt 长度保护和错误重试回退策略。
3. 判断是否将任务内 judge 迁移到通用异步 judge 框架。

---

## 7. 验收标准（Definition of Done）

满足以下条件视为完成：

1. 可在配置中切换：`acc`、`key_info_hit_rate`、`both`。
2. `key_info_hit_rate` 样本级输出存在于 `samples`，范围在 0~1。
3. 聚合结果中可正确计算并展示 key info 平均命中率。
4. 中断后重跑时，缓存与续跑机制不被新功能破坏。
5. 旧任务在默认配置下结果行为保持兼容。

---

## 8. 风险与规避

1. API 成本上升
   - 风险：每样本 judge 请求增加。
   - 规避：支持并发上限、重试上限、可选简化判定模式。

2. 判分波动
   - 风险：LLM judge 对边界语义稳定性不足。
   - 规避：增加固定格式输出约束与严格解析。

3. 吞吐下降
   - 风险：串行后处理拖慢评测。
   - 规避：提升 `process_results_workers` 并结合限流。

---

## 9. 建议默认配置（首版）

- `metric_output_mode: both`
- `process_results_workers: 8`（按 API 限流再调）
- key info judge 重试次数：2~3
- key info 异常回退策略：记录日志并返回 0

---

## 10. 里程碑建议

1. M1（0.5 天）：SeePhys 首版功能完成 + 小样本验证。
2. M2（0.5 天）：SeePhys-Pro 对齐 + 聚合展示联调。
3. M3（0.5 天）：并发与成本优化 + 文档修订。

---

## 11. 执行备注

本文件是实现前评审版。进入开发后，每次改动需同步更新 `CHANGE_LOG.md`，并在提交时附带：

- 变更文件清单
- 验证命令
- 结果样例（results/samples 关键字段截图或片段）
