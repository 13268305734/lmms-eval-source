# Copyright 2025 Xiaomi Corporation.

import datetime
import json
import os
import re

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks.olympiadbench_mimo.olympiadbench_evals import (
    OlympiadBenchEvaluator,
    OlympiadBenchLLMEvaluator,
)
from jinja2 import Environment, FileSystemLoader, Template

dir_name = os.path.dirname(os.path.abspath(__file__))

olympiadbench_evaluator = OlympiadBenchEvaluator()

eval_model_name = os.getenv("JUDGE_MODEL_NAME", "deepseek-ai/DeepSeek-V3.2")
llm_evaluator = OlympiadBenchLLMEvaluator(eval_model_name=eval_model_name)
eval_logger.info(f"LLM-as-a-judge enabled with model: {eval_model_name}")

def olympiadbench_doc_to_visual(doc):
    res = []
    for i in range(1, 6):
        image_key = f"image_{i}"
        if doc[image_key] is not None:
            res.append(doc[image_key])
    return [image.convert("RGB") for image in res]


# def olympiadbench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
#     question = doc["question"]
#     subject = doc["subfield"]
#     mul_ans = doc["is_multiple_answer"]
#     if mul_ans is None:
#         mul_ans = False
#     ans_type = doc["answer_type"]
#     if ans_type == "Need_human_evaluate":
#         ans_type = "proof based"

#     pre_prompt = f"以下是中国{subject}竞赛中的解答题。\n"

#     post_prompt = ""
#     if not mul_ans:
#         post_prompt += f"答案类型为{ans_type}。\n"
#     else:
#         post_prompt += f"题目有多个答案，答案类型均为{ans_type}。\n"

#     # specific prompt
#     if not lmms_eval_specific_kwargs:
#         post_prompt += "请根据题目的要求和所提供的信息计算得出答案。解答过程和结果中使用的变量和公式请使用LaTeX格式表示。请在最后以"
#         if not mul_ans:
#             post_prompt += '"所以最终答案是\\boxed{答案}。"\n'
#         else:
#             post_prompt += '"所以最终答案是\\boxed{用英⽂逗号连接的多个答案}。"\n'
#         post_prompt += "显式给出结果。"
#     else:
#         if mul_ans:
#             post_prompt += '最终请用英⽂逗号连接这几个答案。'
#         if lmms_eval_specific_kwargs['prompt_type'] == 'cn':
#             post_prompt = lmms_eval_specific_kwargs['cn_prompt']
#         elif lmms_eval_specific_kwargs['prompt_type'] == 'en':
#             post_prompt = lmms_eval_specific_kwargs['en_prompt']

#     final_question = pre_prompt + question + "\n" + post_prompt
#     return final_question


# def olympiadbench_process_results(doc, results):
#     precision = doc["error"]
#     is_proving = doc["question_type"] == "Theorem proof" or doc["final_answer"] is None
#     if precision is None:
#         precision = 0
#     prediction = results[0].strip()

#     if is_proving:
#         return {"submission": prediction}
#     else:
#         if "所以最终答案是" in prediction:
#             prediction = prediction.split("所以最终答案是")[-1]
#         elif "将你的最终答案包含在" in prediction:
#             prediction = prediction.split("将你的最终答案包含在")[-1]
#         else:
#             prediction = prediction.split("provide your final answer enclosed within")[-1]
#         prediction = prediction.replace('"', "").replace("\n", "").replace(" ", "").strip(".").strip("。")
#         accuracy = olympiadbench_evaluator.judge(prediction, doc["final_answer"][0], precision)
#         accuracy = int(accuracy)
#         return {"exact_match": accuracy}


def olympiadbench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = doc["question"]
    subject = doc["subfield"]
    mul_ans = doc["is_multiple_answer"]
    if mul_ans is None:
        mul_ans = False
    ans_type = doc["answer_type"]
    if ans_type == "Need_human_evaluate":
        ans_type = "proof based"

    has_chinese = any(
        '\u4e00' <= char <= '\u9fa5'
        for char in question
    )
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


def olympiadbench_process_results(doc, results):
    if not results or len(results) == 0:
        eval_logger.error(f"Received empty results for doc {doc.get('id', 'N/A')}")
        return {"submission": "", "exact_match": 0}
    
    precision = doc["error"]
    is_proving = doc["question_type"] == "Theorem proof" or doc["final_answer"] is None
    if precision is None:
        precision = 0
    prediction = results[0].strip()

    if is_proving:
        return {"submission": prediction}
    else:
        # Extract the last \boxed{} content (after </thinking> tag if present)
        # This handles the new prompt template with <thinking> tags
        original_prediction = prediction
        if "</thinking>" in prediction:
            # Extract content after </thinking> tag to get the final answer
            prediction = prediction.split("</thinking>")[-1]
        
        # Use regex to extract \boxed{} content, similar to utils.py
        ext_prediction = re.findall(r"(\\boxed\{.*?\})", prediction)
        if len(ext_prediction) == 0:
            # Fallback: try to extract using string splitting (for backward compatibility)
            if "所以最终答案是" in prediction:
                prediction = prediction.split("所以最终答案是")[-1]
            elif "将你的最终答案包含在" in prediction:
                prediction = prediction.split("将你的最终答案包含在")[-1]
            elif "provide your final answer enclosed within" in prediction:
                prediction = prediction.split("provide your final answer enclosed within")[-1]
            prediction = prediction.replace('"', "").replace("\n", "").replace(" ", "").strip(".").strip("。")
        else:
            # Use the last \boxed{} content (should be the final answer)
            prediction = ext_prediction[-1]
        
        # First try rule-based judge
        accuracy = olympiadbench_evaluator.judge(prediction, doc["final_answer"][0], precision)
        accuracy = int(accuracy)
        
        # If rule-based judge says incorrect and LLM judge is enabled, try LLM judge
        if accuracy == 0 and llm_evaluator is not None:
            eval_logger.debug(f"Rule-based judge marked as incorrect, trying LLM judge for doc {doc.get('id', 'N/A')}")
            question = doc.get("question", "")
            standard_answer = doc["final_answer"][0]
            
            # Use the original prediction (with \boxed{}) for LLM judge
            llm_result = llm_evaluator.judge_with_llm(
                question=question,
                standard_answer=standard_answer,
                model_answer=original_prediction,
                precision=precision
            )
            
            if llm_result['res'] == 1:
                eval_logger.debug(f"LLM judge corrected the answer for doc {doc.get('id', 'N/A')}: {llm_result.get('log', '')}")
                accuracy = 1
        
        return {"exact_match": accuracy}



def olympiadbench_aggregate_results(results, args):
    now_date_time = datetime.datetime.now().strftime("%Y-%m-%d-%H%M-%S")
    submission_file_name = f"olympiadbench-test-cn-submission-{now_date_time}.json"
    path = generate_submission_file(submission_file_name, args)
    with open(path, "w") as f:
        json.dump(results, f, ensure_ascii=False)
    print(f"Submission file saved to {path}")
