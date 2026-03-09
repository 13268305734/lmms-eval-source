import io
from pathlib import Path

import numpy as np
import yaml
import logging
from datasets import load_dataset
from lmms_eval.tasks.hipho.hipho_evals import HiphoEvaluator

eval_logger = logging.getLogger("lmms-eval")
evaluator = HiphoEvaluator()
_INFO_CACHE = {}

def _get_info_for_source(dataset_path, source_name):
    """
    获取特定来源(source)对应的 Information Sheet。
    HiPhO 数据集中，每个 split 的第一条数据通常包含 'information' 字段。
    我们在这里按需加载并缓存。
    """
    if source_name in _INFO_CACHE:
        return _INFO_CACHE[source_name]
    
    if not source_name:
        return ""

    try:
        # [修改] 动态构建文件路径 data/{source_name}.json，并指定 split="train"
        # 之前的 split=source_name 在加载本地 json 文件时不适用
        data_file = f"data/{source_name}.json"
        ds = load_dataset(dataset_path, data_files=data_file, split="train", streaming=True)
        first_item = next(iter(ds))
        
        info = first_item.get("information", "")
        if info:
            eval_logger.info(f"Loaded Information Sheet for {source_name}")
            _INFO_CACHE[source_name] = info
            return info
        else:
            # 如果第一行没有 info，可能是数据格式差异，缓存空串避免重复查询
            _INFO_CACHE[source_name] = ""
            return ""
    except Exception as e:
        # [修改] 增加更详细的错误日志
        eval_logger.warning(f"Could not fetch info for source '{source_name}': {e}")
        _INFO_CACHE[source_name] = ""
        return ""

def hipho_doc_to_visual(doc):
    """处理图像"""
    # [修改] 增加安全检查，如果是 Info 行则返回空
    if doc.get("question") is None:
        return []
        
    # [修改] 增加 None 检查，防止 image 字段为 None 时报错
    images = doc.get("image")
    if images is None:
        return []
    if not isinstance(images, list):
        images = [images]
    return [img.convert("RGB") for img in images if img is not None]

def hipho_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """
    构建 Prompt (Prompt Engineering)
    """
    # 过滤 Information 行
    question = doc.get("question")
    if not question:
        return "Info row"

    # 1. 准备上下文
    source = doc.get("source", "")
    context = doc.get("context", "")
    answer_types = doc.get("answer_type") or []
    
    # 加载物理常量表
    dataset_path = "SciYu/HiPhO"
    info_sheet = _get_info_for_source(dataset_path, source)
    
    # 2. 针对题型的特殊提示
    type_instruction = ""
    if "Multiple Choice" in answer_types:
        type_instruction = "For multiple-choice parts, output the option letter (e.g., A, B, C)."
    elif "Numerical Value" in answer_types:
        type_instruction = "For numerical parts, output the final value or range."
    elif any(t in ["Expression", "Equation", "Inequality"] for t in answer_types):
        type_instruction = "For derivations, output the final mathematical expression."

    # 3. 组合 Prompt 内容
    prompt_parts = []
    
    if info_sheet:
        prompt_parts.append(f"### General Data Sheet\n{info_sheet}\n")
    
    if context:
        prompt_parts.append(f"### Problem Context\n{context}\n")
        
    prompt_parts.append(f"### Question\n{question}\n")
    
    # 4. 核心指令：要求统一在 <answer> 中输出带序号的 boxed 答案
    instruction = (
        "### Instruction\n"
        "You are an expert in Physics Olympiad competitions. Please solve the problem step by step.\n\n"
        "1. **Reasoning**: Enclose your detailed reasoning and calculation process within <think>...</think> tags.\n"
        "2. **Answer**: At the end of your response, provide a SINGLE <answer>...</answer> tag that summarizes the final results for ALL parts of the question.\n"
        "3. **Format**: Inside the <answer> tag, list the results sequentially, numbered as (1), (2), etc. You MUST enclose each core result in \\boxed{}.\n\n"
        f"{type_instruction}\n\n"
        "**Example Output Format:**\n"
        "<think>\n"
        "... detailed reasoning ...\n"
        "</think>\n"
        "<answer>\n"
        "(1) \\boxed{v = \\sqrt{2gh}}\n"
        "(2) \\boxed{5.0}\n"
        "(3) \\boxed{A}\n"
        "</answer>"
    )

    prompt_parts.append(instruction)
    
    return "\n".join(prompt_parts)
def hipho_doc_to_target(doc):
    """展示用的 Target"""
    # [修改] 安全转换为字符串
    return str(doc.get("answer", ""))

def hipho_process_results(doc, results):
    """
    Result Processing
    """
    if not doc.get("question") or not doc.get("id"):
        return {
            "score": 0.0,
            "accuracy": 0.0,
            "submission": {
                "id": "info_row",
                "prediction": "skipped",
                "score": 0.0
            }
        }

    if not results or len(results) == 0:
        eval_logger.warning(f"Received empty results for doc {doc.get('id', 'N/A')}")
        return {
            "score": 0.0,
            "accuracy": 0.0,
            "submission": {
                "id": doc.get("id", ""),
                "prediction": "",
                "score": 0.0
            }
        }

    prediction = results[0].strip()
    
    # 1. 获取该题的实际得分 (例如 0.3 分)
    earned_points = evaluator.judge(doc, prediction)
    
    # 2. 获取该题的总分 (例如 0.5 分)
    points = doc.get("points", [])
    # 如果 points 为空或长度不匹配，judge 内部已经做了兼容，这里做个简单的求和
    max_points = sum(points) if points else len(doc.get("answer", [])) * 1.0
    
    # 3. 计算准确率 (用于辅助分析，非总分)
    accuracy = earned_points / max_points if max_points > 0 else 0.0

    return {
        # "score" 存储实际得分，后面 YAML 用 sum 聚合就是总分
        "score": earned_points,
        # "accuracy" 存储百分比，YAML 用 mean 聚合就是平均正确率
        "accuracy": accuracy,
        "submission": {
            "id": doc.get("id", ""),
            "source": doc.get("source", ""),
            "prediction": prediction,
            "ground_truth": doc.get("answer", []),
            "points_earned": earned_points,
            "points_max": max_points
        }
    }

def hipho_sum_score(items):
    """
    接收一个包含所有样本分数的列表，返回总分。
    """
    return sum(items)