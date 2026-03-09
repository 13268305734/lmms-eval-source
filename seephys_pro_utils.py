import os
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from loguru import logger as eval_logger
from PIL import Image
from jinja2 import Template

from lmms_eval.tasks.seephys_pro.seephys_pro_evals import (
    SeephysProEvaluator,
    load_seephys_pro_config,
)

config = load_seephys_pro_config()
seephys_pro_evaluator = SeephysProEvaluator()


def _doc_index(doc: Dict[str, Any]) -> Any:
    return doc.get("index", doc.get("idx", "N/A"))


def _decode_image_from_item(item: Any) -> Image.Image:
    if isinstance(item, Image.Image):
        return item

    if isinstance(item, dict):
        image_path = item.get("path")
        image_bytes = item.get("bytes")

        if isinstance(image_path, str) and image_path:
            return Image.open(image_path)

        if image_bytes:
            if isinstance(image_bytes, memoryview):
                image_bytes = image_bytes.tobytes()
            if not isinstance(image_bytes, (bytes, bytearray)):
                raise TypeError(
                    "Expected image bytes to be bytes-like, "
                    f"but got {type(image_bytes)}"
                )
            return Image.open(BytesIO(image_bytes))

        raise ValueError("Image dict must contain non-empty 'path' or 'bytes'.")

    raise TypeError(f"Unsupported image item type: {type(item)}")


def seephys_pro_doc_to_visual(doc: Dict[str, Any]) -> List[Image.Image]:
    if "images" not in doc or not doc["images"]:
        eval_logger.warning(f"Document index {_doc_index(doc)} has no 'images' field or it is empty.")
        return []

    image_list = doc["images"]

    if isinstance(image_list, np.ndarray):
        image_list = image_list.tolist()

    if not isinstance(image_list, list):
        image_list = [image_list]

    processed_images = []
    for i, image in enumerate(image_list):
        try:
            decoded = _decode_image_from_item(image)
        except Exception as e:
            raise TypeError(
                f"Failed to decode image item {i} for index {_doc_index(doc)}: {e}"
            ) from e

        if decoded.mode != "RGB":
            decoded = decoded.convert("RGB")
        processed_images.append(decoded)

    return processed_images


def seephys_pro_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Dict = None) -> str:
    question = doc.get("question") or doc.get("problem", "")
    if not isinstance(question, str) or str(question).lower() == "nan":
        question = ""

    # 自动检测语言：检查问题中是否包含中文字符
    def contains_chinese(text: str) -> bool:
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                return True
        return False

    lang = doc.get("language")
    if lang is None:
        # 如果没有 language 字段，自动检测
        lang = "Chinese" if contains_chinese(question) else "English"
    
    sig_figs = doc.get("sig_figs")

    try:
        if sig_figs and (isinstance(sig_figs, (str, int, float)) and not np.isnan(float(sig_figs))):
            sf_str = str(int(float(sig_figs)))
            if lang == "English":
                question += f" The final answer should retain {sf_str} significant figures."
            else:
                question += f" 最终答案应保留{sf_str}位有效数字。"
    except (ValueError, TypeError):
        pass

    def _normalize_aux_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            text = value.strip()
            if text.lower() in {"", "nan", "none", "null"}:
                return ""
            return text
        if isinstance(value, (list, tuple)):
            parts = [_normalize_aux_text(v) for v in value]
            return "\n".join([p for p in parts if p])
        if isinstance(value, dict):
            parts = []
            for key, val in value.items():
                norm = _normalize_aux_text(val)
                if norm:
                    parts.append(f"{key}: {norm}")
            return "\n".join(parts)
        text = str(value).strip()
        if text.lower() in {"", "nan", "none", "null"}:
            return ""
        return text

    use_aux_hints = os.getenv("SEEPHYS_PRO_USE_AUX_HINTS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    if use_aux_hints:
        visual_key_info = _normalize_aux_text(doc.get("visual_key_info"))
        ablated_info = _normalize_aux_text(doc.get("ablated_info"))
        aux_blocks: List[str] = []
        if visual_key_info:
            aux_blocks.append(f"[Visual Key Info]\n{visual_key_info}")
        if ablated_info:
            aux_blocks.append(f"[Ablated Info]\n{ablated_info}")
        if aux_blocks:
            if lang == "English":
                question += "\n\nReference visual text hints:\n" + "\n\n".join(aux_blocks)
            else:
                question += "\n\n可参考的视觉文字线索：\n" + "\n\n".join(aux_blocks)

    has_chinese = True if lang == "Chinese" else False
    template_path = os.environ.get("TEMPLATE_PATH", "math_adapt.jinja")

    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            template_content = f.read()
        template = Template(template_content)
        prompt_str = template.render(content=question, has_chinese=has_chinese)
    else:
        if has_chinese:
            post_prompt = (
                r"请先在 <thinking> </thinking> 中给出简洁且必要的思考过程，" \
                r"最终答案只放在 <answer> </answer> 中，不要有其他多余文本。" \
                r"若为选择题，仅给字母（多选连写如 AB）；若为数值题，仅给出数值。" 
            )
        else:
            post_prompt = (
                r"Think briefly and necessarily inside <thinking> </thinking>. "
                r"Put ONLY the final answer inside <answer> </answer>, nothing else. "
                r"For multiple choice, output just the letter(s) (e.g., AB for multi-select). "
                r"For numeric answers, give only the value. "
                r"Always provide a non-empty <answer>...</answer>, even when uncertain."
            )
        prompt_str = question + "\n" + post_prompt

    return prompt_str


def seephys_pro_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Any]:
    true_false = 0
    if not results:
        eval_logger.error(f"Received empty results list for index {_doc_index(doc)}.")
    else:
        prediction = results[0].strip()
        doc["prediction"] = str(prediction)
        doc["answer"] = str(doc.get("answer", ""))

        quick_extract = config.get("metadata", {}).get("quick_extract")
        if quick_extract is None:
            raise ValueError("Config 'metadata.quick_extract' not found in seephys_pro.yaml")

        if quick_extract:
            tmp = seephys_pro_evaluator.SeephysPro_process_line(doc)
            true_false = tmp["match"]
        else:
            llm_tmp = seephys_pro_evaluator.SeephysPro_auxeval(doc)
            true_false = llm_tmp["res"]

    eval_result = {
        "index": doc.get("index", doc.get("idx", -1)),
        "true_false": true_false,
        "level": doc.get("level"),
        "subject": doc.get("subject"),
        "language": doc.get("language"),
        "img_category": doc.get("img_category"),
        "vision_relevance": doc.get("vision_relevance"),
        "answer": doc.get("answer", ""),
    }

    return {
        "eval_results": eval_result,
    }


def seephys_pro_aggregate_results(results: List[Dict[str, Any]]) -> float:
    if not results:
        eval_logger.warning("Aggregating empty results list. Returning 0.0")
        return 0.0

    subset_to_eval_samples: Dict[Any, List[Dict[str, Any]]] = {}
    for result in results:
        subset = result.get("level", "unknown")
        subset_to_eval_samples.setdefault(subset, []).append(result)

    evaluation_result = {}
    for subset, sub_eval_samples in subset_to_eval_samples.items():
        hit = [x["true_false"] for x in sub_eval_samples]
        acc = float(np.mean(hit)) if hit else 0.0
        evaluation_result[subset] = {"num": len(sub_eval_samples), "acc": round(acc, 5)}

    overall_acc = float(np.mean([x["true_false"] for x in results]))

    printable = {k: v for k, v in evaluation_result.items()}
    printable["Overall"] = {"num": len(results), "acc": round(overall_acc, 5)}
    print(printable)
    return overall_acc
