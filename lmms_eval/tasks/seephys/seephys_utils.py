import ast
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Union, Optional

import numpy as np
import yaml
from loguru import logger as eval_logger
from PIL import Image
from lmms_eval.tasks.seephys.seephys_evals import SeephysEvaluator, load_seephys_config
from jinja2 import Environment, FileSystemLoader, Template


config = load_seephys_config()
seephys_evaluator = SeephysEvaluator()


def _parse_visual_key_info_list(doc: Dict[str, Any]) -> List[str]:
    raw_value = doc.get("visual key information list")
    if raw_value is None:
        raw_value = doc.get("visual_key_information_list")
    if raw_value is None:
        raw_value = doc.get("visual_key_info")

    if raw_value is None:
        return []

    if isinstance(raw_value, list):
        return [str(item).strip() for item in raw_value if str(item).strip()]

    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass
        parts = re.split(r"[\n;|]+", text)
        return [part.strip() for part in parts if part.strip()]

    text = str(raw_value).strip()
    return [text] if text else []


def seephys_doc_to_visual(doc: Dict[str, Any]) -> List[Image.Image]:
    if "images" not in doc or not doc["images"]:
        eval_logger.warning(
            f"Document index {doc.get('index', 'N/A')} has no 'images' field or it is empty."
        )
        return []

    image_list = doc["images"]

    if not isinstance(image_list, list):
        raise TypeError(
            f"Expected 'images' field to be a list, but got {type(image_list)} for index {doc.get('index', 'N/A')}"
        )

    processed_images = []
    for i, image in enumerate(image_list):
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"Expected item {i} in 'images' list to be PIL.Image, but got {type(image)} for index {doc.get('index', 'N/A')}"
            )

        if image.mode != "RGB":
            image = image.convert("RGB")
        processed_images.append(image)

    return processed_images


def seephys_doc_to_text(
    doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None
) -> str:
    _ = lmms_eval_specific_kwargs
    question = doc.get("question", "")
    if not isinstance(question, str) or question.lower() == "nan":
        question = ""

    lang = doc.get("language", "English")
    sig_figs = doc.get("sig_figs")

    # # openmmreasoner
    # question += "\nYou are a helpful assistant. When the user asks a question, your response must include two parts: first, the reasoning process enclosed in <think>...</think> tags, then the final answer enclosed in <answer>...</answer> tags. Please provide a clear, concise response within <answer> </answer> tags that directly addresses the question."

    try:
        if sig_figs and (
            isinstance(sig_figs, (str, int, float)) and not np.isnan(float(sig_figs))
        ):
            sf_str = str(int(float(sig_figs)))
            if lang == "English":
                question += (
                    f" The final answer should retain {sf_str} significant figures."
                )
            else:
                question += f" 最终答案应保留{sf_str}位有效数字。"
    except (ValueError, TypeError):
        pass

    has_chinese = True if lang == "Chinese" else False
    template_path = os.environ.get("TEMPLATE_PATH", "math_adapt.jinja")
    # Check if template file exists, fallback to default behavior if not
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            template_content = f.read()
        # Create Jinja2 template
        template = Template(template_content)
        prompt_str = template.render(content=question, has_chinese=has_chinese)
    else:
        # Default behavior if template not found or error occurred
        if has_chinese:
            post_prompt = r"首先，将你的思考过程以内心独白的形式表达出来，并用 <thinking> </thinking> 标签包裹起来。然后，将你的最终答案用 \boxed{} 标签括起来。"
        else:
            post_prompt = r"You first think through the reasoning process as an internal monologue, enclosed within <thinking> </thinking> tags. Then, provide your final answer enclosed within \boxed{}."
        prompt_str = question + "\n" + post_prompt

    return prompt_str


def seephys_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Any]:
    true_false = 0
    key_info_hit_rate = None
    key_info_prompt_chars = None
    key_info_pred_chars = None
    key_info_items = None
    if isinstance(config, dict):
        config.setdefault("metadata", {})
        env_metric_output_mode = os.getenv("METRIC_OUTPUT_MODE")
        if env_metric_output_mode:
            config["metadata"]["metric_output_mode"] = env_metric_output_mode

    metric_output_mode = config.get("metadata", {}).get("metric_output_mode", "acc")
    if metric_output_mode not in ["acc", "key_info_hit_rate", "both"]:
        eval_logger.warning(
            f"Invalid metric_output_mode={metric_output_mode}, fallback to both."
        )
        metric_output_mode = "both"

    if not results:
        eval_logger.error(
            f"Received empty results list for index {doc.get('index', 'N/A')}."
        )
    else:
        prediction = results[0].strip()
        doc["prediction"] = str(prediction)
        doc["answer"] = str(doc.get("answer", ""))

        if "metadata" not in config or "quick_extract" not in config["metadata"]:
            raise ValueError(
                "Config 'metadata.quick_extract' not found in seephys.yaml"
            )

        if config["metadata"]["quick_extract"]:
            tmp = seephys_evaluator.Seephys_process_line(doc)
            true_false = tmp["match"]
        else:
            llm_tmp = seephys_evaluator.Seephys_auxeval(doc)
            true_false = llm_tmp["res"]

        if metric_output_mode in ["key_info_hit_rate", "both"]:
            key_info_list = _parse_visual_key_info_list(doc)
            if not key_info_list:
                key_info_hit_rate = 0.0
            elif config.get("metadata", {}).get("quick_extract", False):
                eval_logger.warning(
                    "quick_extract 模式下不支持 key info judge，返回 0.0"
                )
                key_info_hit_rate = 0.0
            else:
                key_info_eval = seephys_evaluator.Seephys_key_info_eval(
                    doc, key_info_list, prediction
                )
                key_info_hit_rate = float(key_info_eval.get("res", 0.0))
                key_info_prompt_chars = key_info_eval.get("prompt_chars")
                key_info_pred_chars = key_info_eval.get("pred_chars")
                key_info_items = key_info_eval.get("key_info_items")

    eval_result = {
        "index": doc.get("index", -1),
        "true_false": true_false,
        "level": doc.get("level"),
        "subject": doc.get("subject"),
        "language": doc.get("language"),
        "img_category": doc.get("img_category"),
        "vision_relevance": doc.get("vision_relevance"),
        "answer": doc.get("answer", ""),
        "key_info_hit_rate": key_info_hit_rate,
        "key_info_prompt_chars": key_info_prompt_chars
        if metric_output_mode in ["key_info_hit_rate", "both"]
        else None,
        "key_info_pred_chars": key_info_pred_chars
        if metric_output_mode in ["key_info_hit_rate", "both"]
        else None,
        "key_info_items": key_info_items
        if metric_output_mode in ["key_info_hit_rate", "both"]
        else None,
    }

    metrics: Dict[str, Any] = {}
    if metric_output_mode in ["acc", "both"]:
        metrics["eval_results"] = eval_result
    if metric_output_mode in ["key_info_hit_rate", "both"]:
        metrics["key_info_hit_rate"] = (
            key_info_hit_rate if key_info_hit_rate is not None else 0.0
        )

    return metrics


def seephys_aggregate_results(results: List[Dict[str, Any]]) -> float:
    if not results:
        eval_logger.warning("Aggregating empty results list. Returning 0.0")
        return 0.0

    hit = [x["true_false"] for x in results]
    overallAcc = float(sum(hit) / len(hit))
    return overallAcc


def seephys_aggregate_key_info_hit_rate(results: List[float]) -> float:
    if not results:
        eval_logger.warning("Aggregating empty key info list. Returning 0.0")
        return 0.0
    normalized = [float(x) for x in results]
    return float(sum(normalized) / len(normalized))
