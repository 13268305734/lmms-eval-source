import base64
import io
import os
import re
from pathlib import Path

import numpy as np
import yaml
from jinja2 import Environment, FileSystemLoader, Template
from loguru import logger as eval_logger
from PIL import Image

from lmms_eval.tasks.phyx.phyx_evals import PhyXEvaluator


def is_chinese_text(text):
    """Check if text contains Chinese characters."""
    if not text:
        return False
    chinese_pattern = re.compile(r"[\u4e00-\u9fff]")
    return bool(chinese_pattern.search(text))


def load_phyx_config():
    with open(Path(__file__).parent / "phyx_mini.yaml", "r") as f:
        raw_data = f.readlines()
        safe_data = []
        for line in raw_data:
            if "!function" not in line:
                safe_data.append(line)
        return yaml.safe_load("".join(safe_data))


config = load_phyx_config()
phyx_evaluator = PhyXEvaluator()


def decode_base64_to_image(base64_string, target_size=-1):
    image_data = base64.b64decode(base64_string)
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    if target_size > 0:
        image.thumbnail((target_size, target_size))
    return image


def phyx_doc_to_visual(doc):
    image = decode_base64_to_image(doc["image"])
    return [image]


def phyx_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    query_prompt = doc["question"]
    query_prompt = query_prompt.replace("Please answer the question with step by step reasoning.", "").replace("Please directly answer the question and provide the correct OPTION LETTER ONLY, e.g., A, B, C, D. ", "")
    
    # Load template from prompts folder
    template_path = os.environ.get("TEMPLATE_PATH", "math_adapt.jinja")
    
    # Check if template file exists, fallback to default behavior if not
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            template_content = f.read()
        
        # Create Jinja2 template
        template = Template(template_content)
        
        # Detect Chinese characters in the prompt
        has_chinese = is_chinese_text(query_prompt)
        
        # Render template with content and has_chinese flag
        prompt_str = template.render(content=query_prompt, has_chinese=has_chinese)
        
    else:
        # Default behavior if template not found or error occurred
        if is_chinese_text(query_prompt):
            post_prompt = r"首先，将你的思考过程以内心独白的形式表达出来，并用 <thinking> </thinking> 标签包裹起来。然后，将你的最终答案用 \boxed{} 标签括起来。"
        else:
            post_prompt = r"You first think through the reasoning process as an internal monologue, enclosed within <thinking> </thinking> tags. Then, provide your final answer enclosed within \boxed{}."

        prompt_str = query_prompt + "\n" + post_prompt
    
    return prompt_str


def phyx_process_results_mc(doc, results):
    if not results or len(results) == 0:
        eval_logger.warning(f"Received empty results for doc {doc.get('index', 'N/A')}")
        return {
            "eval_results": {
                "index": doc.get("index", -1),
                "true_false": 0,
                "category": doc.get("category", ""),
                "answer": doc.get("answer", ""),
            }
        }
    
    prediction = results[0].strip()
    doc["prediction"] = str(prediction)
    doc["answer"] = str(doc["answer"])
    if config["metadata"]["quick_extract"]:
        tmp = phyx_evaluator.PhyX_process_line_MC(doc)
        true_false = tmp["match"]
    else:
        llm_tmp = phyx_evaluator.PhyX_auxeval_MC(doc)
        true_false = llm_tmp["res"]

    eval_result = {
        "index": doc["index"],
        "true_false": true_false,
        "category": doc["category"],
        "answer": doc["answer"],
    }

    return {
        "eval_results": eval_result,
    }


def phyx_process_results(doc, results):
    if not results or len(results) == 0:
        eval_logger.warning(f"Received empty results for doc {doc.get('index', 'N/A')}")
        return {
            "eval_results": {
                "index": doc.get("index", -1),
                "true_false": 0,
                "category": doc.get("category", ""),
                "answer": doc.get("answer", ""),
            }
        }
    
    prediction = results[0].strip()
    doc["prediction"] = str(prediction)
    doc["answer"] = str(doc["answer"])
    if config["metadata"]["quick_extract"]:
        tmp = phyx_evaluator.PhyX_process_line(doc)
        true_false = tmp["match"]
    else:
        llm_tmp = phyx_evaluator.PhyX_auxeval(doc)
        true_false = llm_tmp["res"]

    eval_result = {
        "index": doc["index"],
        "true_false": true_false,
        "category": doc["category"],
        "answer": doc["answer"],
    }

    return {
        "eval_results": eval_result,
    }


def phyx_aggregate_results(results):
    hit = [x["true_false"] for x in results]
    Overall_acc = np.mean(hit)
    return Overall_acc
