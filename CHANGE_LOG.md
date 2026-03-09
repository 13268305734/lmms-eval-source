# CHANGE_LOG

## 2026-03-09

- 修改内容：移除 `examples/models/test.sh` 与 `examples/eval_local.sh` 中硬编码的 `OPENAI_API_KEY` 与 `HF_TOKEN`，改为从环境变量读取，并在缺失时直接报错退出。
- 修改理由：GitHub Push Protection 拦截到明文密钥，必须清理代码中的秘密信息并避免再次泄露。
- 修改前后功能变化：修改前脚本内含明文密钥且推送被拒；修改后需在运行前手动 `export OPENAI_API_KEY`/`export HF_TOKEN`，推送可通过安全检查。

## 2026-02-28

- 修改内容：新增 SeePhysPro Level 0 子任务配置，更新任务组与 README 的级别说明与运行示例；默认数据集路径指向本地 `seephys_pro_hf` 目录。
- 修改理由：按数据分级需求扩展评测层级并对齐本地数据集保存路径。
- 修改前后功能变化：由 3 个级别扩展为 4 个级别，支持 Level 0 单独与全量评测；数据集默认加载路径更新为新生成目录。

## 2026-02-25

- 修改内容：在 `AGENTS.md` 中补充变更记录要求，并新增 `CHANGE_LOG.md` 作为变更登记文件。
- 修改理由：落实项目规范，确保后续代码修改可追溯。
- 修改前后功能变化：功能未变更，仅新增流程约束与记录文件。

## 2026-02-26

- 修改内容：SeePhys/SeePhys-Pro 新增 visual key information list 读取、key info 命中率 judge、并行化后处理与指标输出模式；新增 key_info_hit_rate 聚合与配置项。
- 修改理由：满足 SeePhys 评测新增指标与并发性能需求，保持旧 ACC 逻辑兼容。
- 修改前后功能变化：新增可选 key_info_hit_rate 指标与并发后处理配置；默认输出 ACC+key info，并支持模式切换。

## 2026-03-01

- 修改内容：SeePhys-Pro 增加 doc_to_messages 支持，补充消息构造函数并在模板中注册。
- 修改理由：适配 openai_compatible chat 模式，避免 doc_to_messages 缺失导致运行失败。
- 修改前后功能变化：新增消息构造路径，chat 模型可直接评测 SeePhys-Pro。

- 修改内容：移除 seephys_pro 组配置中无效的 doc_to_messages 元数据。
- 修改理由：doc_to_messages 只应通过任务模板注册，元数据不会生效且可能误导。
- 修改前后功能变化：不影响功能，避免错误配置。

- 修改内容：修复请求构建缓存序列化逻辑，保留 Instance 列表并仅清空不可序列化的 callable 参数。
- 修改理由：避免缓存写入空对象导致 doc_to_messages 等参数丢失，进而触发 NoneType 错误。
- 修改前后功能变化：请求缓存可正确复用，chat 模式下 doc_to_messages 不再丢失。

- 修改内容：SeePhys-Pro 的 doc_to_messages 直接传递 PIL.Image，避免重复 base64 嵌套导致 OSError 文件名过长。
- 修改理由：ChatMessages 会自行编码图片为 base64，传入 data URL 会触发二次编码并报错。
- 修改前后功能变化：远程 chat 模式图像输入可正常处理。

- 修改内容：SeePhys/SeePhys-Pro 读取 key info 字段时兼容 visual_key_info。
- 修改理由：当前数据集使用 visual_key_info 字段，导致 key_info_hit_rate 无法触发。
- 修改前后功能变化：key info 命中率可正常计算与汇总。

- 修改内容：SeePhys-Pro 评估配置加载优先读取 _default_template_seephys_pro.yaml。
- 修改理由：原先只读取 seephys_pro.yaml，导致 metadata 缺失（如 metric_output_mode/key_info_*），hitrate 未触发。
- 修改前后功能变化：SeePhys-Pro hitrate 评估与输出配置生效。

- 修改内容：新增 CLI 参数 --task_args，支持运行时覆盖任务配置。
- 修改理由：便于无需改 YAML 即可切换 metric_output_mode 等任务参数。
- 修改前后功能变化：可通过 --task_args 动态覆盖任务配置。

- 修改内容：key info 命中率评估改为基于模型完整输出（pred），不再仅抽取 <answer>。
- 修改理由：key info 是对全文覆盖度评估，使用提取答案会导致命中率长期为 0。
- 修改前后功能变化：key_info_hit_rate 能反映回答内容的覆盖情况。

- 修改内容：SeePhys-Pro 增加 key_info_judge_raw 采样输出，记录 judge 原始返回。
- 修改理由：便于排查命中率为 0 的原因（模型输出/解析失败）。
- 修改前后功能变化：samples 中可查看 key info judge 原始输出。

- 修改内容：SeePhys-Pro 样本级输出补充 key_info_judge_raw 字段。
- 修改理由：方便定位 key info 评分为 0 的具体 judge 返回。
- 修改前后功能变化：samples 中可直接查看 judge 原始输出。

- 修改内容：judge 失败时返回错误信息到 key_info_judge_raw。
- 修改理由：便于定位 API 失败原因（模型名/权限/限流/输入过长等）。
- 修改前后功能变化：samples 可显示 judge 失败具体错误。

- 修改内容：judge 空响应时标记为 Empty response。
- 修改理由：区分异常失败与空内容返回，便于定位 OpenRouter/模型返回空结果。
- 修改前后功能变化：key_info_judge_raw 可显示 Empty response。

- 修改内容：judge 请求对 gpt-5.x 类模型启用 reasoning 模式参数。
- 修改理由：部分推理模型对 temperature/max_tokens 参数敏感，可能返回空响应。
- 修改前后功能变化：key info judge 可正常返回评分文本。

- 修改内容：key info judge 增加输入截断（列表项数/回答长度/总 prompt 长度）。
- 修改理由：key info prompt 过长可能导致 API 空响应或拒绝。
- 修改前后功能变化：key_info_hit_rate 在长样本下更稳定可得。

- 修改内容：key info judge prompt 移除问题文本，仅保留模型回答与 key info 列表。
- 修改理由：评估关注回答与关键要点重合度，减少无关上下文与输入长度。
- 修改前后功能变化：key_info_hit_rate 更稳定，judge 负担降低。

- 修改内容：key info judge 输出增加 prompt/pred 长度与条目数调试字段。
- 修改理由：定位 key info 请求过长导致空响应的问题。
- 修改前后功能变化：samples 中可查看 key_info_prompt_chars/key_info_pred_chars/key_info_items。

- 修改内容：judge 在 gpt-5-mini 空响应时启用降级参数重试。
- 修改理由：部分推理模型在 reasoning 参数下返回空，需回退到常规 max_tokens/temperature。
- 修改前后功能变化：key info judge 空响应概率降低。

- 修改内容：judge 空响应触发降级参数后追加一次重试；key info 评估默认更严格截断（条目数/回答/总提示）。
- 修改理由：空响应导致 hit_rate 无法返回，需要确保降级参数实际生效，并进一步压缩 prompt 长度。
- 修改前后功能变化：key_info_hit_rate 更稳定返回，长回答场景下仍可得到分数。

- 修改内容：OpenRouter 请求根据 base_url 自动切换为 max_tokens；gpt-5.x judge 的 reasoning/降级路径同步适配。
- 修改理由：OpenRouter 对 max_completion_tokens 支持不完整，导致 finish_reason=length 的空响应。
- 修改前后功能变化：OpenRouter 下 key_info judge 可稳定返回文本结果。

- 修改内容：judge 空响应时记录请求参数（model/base_url/max_tokens/max_completion_tokens/prompt_chars）。
- 修改理由：用于定位 OpenRouter/模型兼容问题与实际参数是否生效。
- 修改前后功能变化：日志中可直接看到空响应上下文信息，便于排查。

- 修改内容：优化 judge 空响应日志格式并移除 gpt-5-mini 的 reasoning 参数路径。
- 修改理由：loguru 不支持结构化字段显示；gpt-5-mini 在 OpenRouter 下易返回空响应。
- 修改前后功能变化：空响应日志可读性更好，gpt-5-mini 使用常规 chat 参数更稳定。

- 修改内容：judge 空响应时支持自动切换备用模型（JUDGE_FALLBACK_MODEL）。
- 修改理由：OpenRouter 下部分模型持续空响应，需要兜底模型保证 hit_rate 返回。
- 修改前后功能变化：设置备用模型后 key_info_hit_rate 可稳定产出。

- 修改内容：SeePhys-Pro 默认 judge 模型由 gpt-5-mini 调整为 gpt-4.1-mini。
- 修改理由：OpenRouter 下 gpt-5-mini 在短 prompt 仍频繁空响应，导致 key_info_hit_rate 失效。
- 修改前后功能变化：SeePhys-Pro 默认配置可稳定产出 key_info_hit_rate，无需依赖备用模型。

- 修改内容：task_args 覆盖时优先写入 metadata 同名字段（如 metric_output_mode）。
- 修改理由：原先 set_config 写在顶层，导致 metadata 内字段未被覆盖，CLI 设置无效。
- 修改前后功能变化：--task_args 可正确生效并控制输出指标。

- 修改内容：task_args 覆盖逻辑递归应用到任务组的所有子任务。
- 修改理由：组任务下直接遍历第一层会跳过子任务，导致 CLI 覆盖未生效。
- 修改前后功能变化：对 seephys_pro 这种 group 任务，--task_args 也能生效。

- 修改内容：process_results 读取 METRIC_OUTPUT_MODE 环境变量并覆盖 metric_output_mode。
- 修改理由：配置在模块加载时已固化，运行时 CLI 覆盖可能无法传递到已加载模块。
- 修改前后功能变化：CLI 设置的 metric_output_mode 可稳定生效，仅输出指定指标。

- 修改内容：重写 key info judge 的评分 prompt，使用严格可复现的命中规则。
- 修改理由：原 prompt 允许推理与主观判断，导致 hit_rate 波动较大。
- 修改前后功能变化：命中率计算更稳定、可重复。

## 2026-03-02

- 修改内容：评测结束后统计回答 tokens 总数与平均值，写入结果日志并输出到终端。
- 修改理由：需要在日志中保留每次评测的回答 token 统计用于分析与对比。
- 修改前后功能变化：新增 response_tokens 字段（total/avg/count/source），并在评测完成时打印统计信息。

- 修改内容：回答 tokens 统计改为基于 samples 的 filtered_resps，优先使用模型 tok_encode 计数。
- 修改理由：用户关心的是模型推理后的最终回答（过滤后输出），且需要更贴近模型 tokenizer 的统计。
- 修改前后功能变化：response_tokens 仅统计 filtered_resps；有 tok_encode 时更准确，无则退回空白分词。

- 修改内容：SeePhys-Pro judge 默认 max_tokens 从 128 调整为 1024。
- 修改理由：prompt 较长时 128/512 容易触发 finish_reason=length 且返回空响应。
- 修改前后功能变化：judge 输出更稳定，空响应概率降低。

- 修改内容：judge 返回 content 为 None 时不再抛异常，按空响应处理并继续重试/降级。
- 修改理由：OpenRouter 部分模型在 length 截断时会返回空 content，导致 strip 调用报错。
- 修改前后功能变化：评测不中断，空响应可进入后续重试或备用模型流程。

## 2026-03-03

- 修改内容：SeePhys-Pro 的图像解码逻辑、问题文本来源、辅助提示开关与 prompt 约束回对齐原先版本实现。
- 修改理由：按需求恢复更稳健的输入处理与更严格的回答格式约束，同时保留现有评测主流程与指标输出。
- 修改前后功能变化：图像输入支持 dict/bytes/ndarray 等更多形式，问题支持从 problem 字段读取；可通过环境变量注入视觉提示（默认关闭）；提示语改为强制非空 <answer>，其余评测与统计逻辑不变。

## 2026-03-04

- 修改内容：SeePhys-Pro 正确性判定规则增强（option/value/unit/error_range/LaTeX 归一化），并限定 judge 仅使用 <answer> 内容；无 <answer> 直接判错。
- 修改理由：提升规则匹配鲁棒性，减少 COT 干扰，同时保持规则优先、judge 回退策略。
- 修改前后功能变化：规则可覆盖更多格式与单位写法，匹配失败才调用 judge；缺失 <answer> 时直接判错。

- 修改内容：samples 输出新增 raw_resps 字段，并将 key_info_hit_rate 评估输入切换为 raw COT。
- 修改理由：便于保留原始模型输出与调试，避免 key info 评估仅基于短答案导致命中率为 0。
- 修改前后功能变化：samples.jsonl 中新增 raw_resps；key_info_hit_rate 使用完整输出作为评估输入。

- 修改内容：SeePhys-Pro 提示词调整为要求 <thinking> 中输出完整推理，同时保持 <answer> 必填。
- 修改理由：保留完整推理输出用于分析与 key info 评估。
- 修改前后功能变化：模型输出包含完整推理，最终答案仍只放在 <answer> 中。

- 修改内容：SeePhys-Pro 提示词调整为 <thinking> 中输出简要思路/关键步骤。
- 修改理由：避免模型拒绝输出完整推理导致 <thinking> 为空。
- 修改前后功能变化：模型倾向提供简要步骤，同时保持 <answer> 必填。

- 修改内容：SeePhys-Pro 提示词调整为输出充分推理过程，不再要求放在 <thinking> 中。
- 修改理由：按需求输出更完整推理，同时仅约束最终答案放在 <answer>。
- 修改前后功能变化：模型可输出更完整的推理文本，<answer> 仍保持仅最终答案。

- 修改内容：SeePhys-Pro 任务新增 answer_box 过滤器，从 <answer> 中提取用于 filtered_resps。
- 修改理由：保证 filtered_resps 只包含最终答案，避免推理文本干扰评测与日志。
- 修改前后功能变化：filtered_resps 变为 <answer> 内容，raw_resps 仍保留完整输出。

- 修改内容：SeePhys-Pro 在评测时优先使用 raw 输出作为抽取来源，保留 filtered_resps 仅用于日志。
- 修改理由：避免仅用过滤后的答案导致单位/上下文丢失而误判。
- 修改前后功能变化：规则匹配与 judge 仍基于含 <answer> 的原始输出，filtered_resps 保持纯答案输出。

- 修改内容：SeePhys-Pro 单位提取时忽略 <answer> 标签，避免误把标签内容当单位。
- 修改理由：修复数值题中带 <answer> 的原始输出导致单位匹配失败的问题。
- 修改前后功能变化：单位归一化更稳定，数值题规则匹配准确率提升。
