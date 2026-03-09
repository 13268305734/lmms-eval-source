import os
import re
import ast
import json
import logging
import numpy as np
from openai import OpenAI
from pathlib import Path

eval_logger = logging.getLogger("lmms-eval")

API_URL = os.getenv("OPENAI_API_BASE", "")
API_KEY = os.getenv("OPENAI_API_KEY", "")
      
def load_hipho_config():
    with open(Path(__file__).parent / "hipho_ipho_2025.yaml", "r") as f:
        raw_data = f.readlines()
        safe_data = []
        for line in raw_data:
            if "!function" not in line:
                safe_data.append(line)
        return yaml.safe_load("".join(safe_data))

config = load_hipho_config()
      
class HiphoEvaluator:
    def __init__(self, ):
        self.model = config["metadata"]["eval_model_name"]
        self.client = OpenAI(
            api_key=API_KEY,
            base_url=API_URL
        )
        eval_logger.warning("OPENAI_API_KEY not found. LLM-based evaluation will fallback to exact match.")

    def parse_model_output(self, output):
        """
        [核心修改] 解析模型输出：
        1. 移除 <think>...</think> 及其内容（减少干扰）。
        2. 提取所有 <answer>...</answer> 标签内的内容。
        3. 将提取到的内容拼接成一个字符串返回。
        4. 不做任何 \boxed{} 提取。
        """
        # 1. 移除 <think> 块 (非贪婪匹配)
        clean_text = re.sub(r"<think>.*?</think>", "", output, flags=re.DOTALL)
        
        # 2. 提取 <answer> 标签内容
        answer_matches = re.findall(r"<answer>(.*?)</answer>", clean_text, re.DOTALL)
        
        if answer_matches:
            # 拼接所有 answer 内容 (以防模型输出了多个 answer 标签)
            return "\n".join([m.strip() for m in answer_matches])
            
        # 3. 如果没有 <answer> 标签，回退到清洗后的全文
        return clean_text.strip()

    def judge(self, doc, prediction):
        """
        端到端评测
        """
        # 1. 准备数据
        ground_truths = doc.get("answer") or []
        answer_types = doc.get("answer_type") or []
        points = doc.get("points") or []
        
        # 数据补齐
        if not points:
            points = [1.0] * len(ground_truths)
        if len(points) != len(ground_truths):
             if len(points) > len(ground_truths):
                points = points[:len(ground_truths)]
             else:
                points.extend([0.0] * (len(ground_truths) - len(points)))
        
        max_score = sum(points)
        
        # 2. 构造评分标准 (Rubric)
        rubric_str = ""
        for i, (gt, atype, pt) in enumerate(zip(ground_truths, answer_types, points)):
            rubric_str += f"Sub-question {i+1}:\n"
            rubric_str += f"  - Type: {atype}\n"
            rubric_str += f"  - Points: {pt}\n"
            rubric_str += f"  - Reference Answer: {gt}\n\n"

        # 3. 提取学生答案 (只取 <answer> 部分)
        student_response_cleaned = self.parse_model_output(prediction)

        # 4. 构造 Prompt
        prompt = f"""
You are an expert Physics Olympiad Grader. 
Your task is to grade a student's response based strictly on the provided Reference Answers (Rubric).

---
[Grading Rubric]
{rubric_str}

---
[Student Response]
{student_response_cleaned}

---
[Instructions]
1. **Analyze**: The Student Response contains the final answers (extracted from their answer sheet). It may contain multiple parts labeled as (1), (2), etc.
2. **Match**: Match each part of the Student Response to the corresponding Sub-question in the Rubric.
3. **Grade**:
   - Check for mathematical/physical equivalence.
   - Allow for notation differences (e.g. v_0 vs v0).
   - For Numerical values, allow ~5% error.
   - Award points ONLY if the answer is correct. No partial credit for "steps" (as reasoning is hidden).
4. **Calculate**: Sum the points earned. Total cannot exceed {max_score}.

Output JSON:
{{
  "reasoning": "Part 1: Correct (matches ref). Part 2: Incorrect (wrong value)...",
  "total_score": <float_value>
}}
"""
        if not self.client:
            return 0.0

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            score = float(result.get("total_score", 0.0))
            return min(score, max_score)
        except Exception as e:
            eval_logger.error(f"LLM Judge Failed: {e}")
            return 0.0