import ast
import os
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Union

import numpy as np
import yaml
from loguru import logger as eval_logger
from PIL import Image
from lmms_eval.tasks.human0112_test.human0112_test_evals import Human0112TestEvaluator, load_human0112_test_config
from jinja2 import Environment, FileSystemLoader, Template


config = load_human0112_test_config()
human0112_test_evaluator = Human0112TestEvaluator()


def human0112_test_doc_to_visual(doc: Dict[str, Any]) -> List[Image.Image]:
    if "images" not in doc or not doc["images"]:
        eval_logger.warning(f"Document index {doc.get('index', 'N/A')} has no 'images' field or it is empty.")
        return []

    image_list = doc["images"]

    if not isinstance(image_list, list):
        raise TypeError(f"Expected 'images' field to be a list, but got {type(image_list)} for index {doc.get('index', 'N/A')}")

    processed_images = []
    for i, image in enumerate(image_list):
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected item {i} in 'images' list to be PIL.Image, but got {type(image)} for index {doc.get('index', 'N/A')}")

        if image.mode != "RGB":
            image = image.convert("RGB")
        processed_images.append(image)

    return processed_images


def human0112_test_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Dict = None) -> str:
    # Use 'problem' field instead of 'question'
    question = doc.get("problem", "")
    if not isinstance(question, str) or question.lower() == 'nan':
        question = ""

    lang = doc.get("language", "English")
    sig_figs = doc.get("sig_figs")

    try:
        if sig_figs and (isinstance(sig_figs, (str, int, float)) and not np.isnan(float(sig_figs))):
            sf_str = str(int(float(sig_figs)))
            if lang == 'English':
                question += f" The final answer should retain {sf_str} significant figures."
            else:
                question += f" 最终答案应保留{sf_str}位有效数字。"
    except (ValueError, TypeError):
        pass

    has_chinese = True if lang == 'Chinese' else False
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


def human0112_test_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Any]:
    true_false = 0
    if not results:
        eval_logger.error(f"Received empty results list for index {doc.get('index', 'N/A')}.")
    else:
        prediction = results[0].strip()
        doc["prediction"] = str(prediction)
        doc["answer"] = str(doc.get("answer", ""))
        
        # Map 'problem' to 'question' for seephys evaluator compatibility
        if "problem" in doc:
            doc["question"] = doc["problem"]

        if "metadata" not in config or "quick_extract" not in config["metadata"]:
            raise ValueError("Config 'metadata.quick_extract' not found in human0112_test.yaml")

        if config["metadata"]["quick_extract"]:
            tmp = human0112_test_evaluator.Seephys_process_line(doc)
            true_false = tmp["match"]
        else:
            llm_tmp = human0112_test_evaluator.Seephys_auxeval(doc)
            true_false = llm_tmp["res"]

    eval_result = {
        "index": doc.get("index", -1),
        "true_false": true_false,
        "id": doc.get("id", ""),
        "answer": doc.get("answer", ""),
    }

    return {
        "eval_results": eval_result,
    }


def human0112_test_aggregate_results(results: List[Dict[str, Any]]) -> float:
    if not results:
        eval_logger.warning("Aggregating empty results list. Returning 0.0")
        return 0.0
        
    hit = [x["true_false"] for x in results]
    Overall_acc = np.mean(hit)
    return Overall_acc

