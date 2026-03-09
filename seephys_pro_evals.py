import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from loguru import logger as eval_logger
from openai import AzureOpenAI, OpenAI
from sympy import Eq, latex, simplify, sympify
from sympy.parsing.latex import parse_latex

FAIL_MSG = "Failed to obtain answer via API."


def load_seephys_pro_config() -> Dict[str, Any]:
    config_path = Path(__file__).parent / "seephys_pro.yaml"
    eval_logger.info(f"Loading SeePhys-Pro config from: {config_path}")

    with open(config_path, "r", encoding="utf-8") as file:
        raw_data = file.readlines()
        safe_data = []
        for line in raw_data:
            if "!function" not in line:
                safe_data.append(line)

    config_data = "".join(safe_data)
    if not config_data.strip():
        eval_logger.error(
            f"Config file {config_path} is empty or only contains !function tags."
        )
        return {"metadata": {}}

    try:
        config = yaml.safe_load(config_data)
        if "metadata" not in config:
            eval_logger.warning(
                f"'metadata' block not found in {config_path}. Using empty metadata."
            )
            config["metadata"] = {}
        return config
    except yaml.YAMLError as exc:
        eval_logger.error(f"Failed to parse config file {config_path}: {exc}")
        return {"metadata": {}}


config = load_seephys_pro_config()


class SeephysProEvaluator:
    def __init__(self):
        self.judger_model = None
        self.headers = None
        self.client = None

        if not config["metadata"].get("quick_extract", False):
            self.judger_model = os.getenv(
                "JUDGE_MODEL_NAME", config["metadata"].get("eval_model_name")
            )

            azure_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
            azure_endpoint = os.getenv("AZURE_OPENAI_API_BASE")
            azure_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")

            if azure_endpoint and "openai.azure.com" in azure_endpoint:
                eval_logger.info("Initializing AzureOpenAI client for SeePhys-Pro judge...")
                self.client = AzureOpenAI(
                    api_key=azure_key,
                    azure_endpoint=azure_endpoint,
                    api_version=azure_version,
                )
            else:
                api_url = os.getenv("OPENAI_API_BASE", "")
                api_key = os.getenv("OPENAI_API_KEY", "")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY is required for judge.")
                self.client = OpenAI(api_key=api_key, base_url=api_url)

    def judger_generate(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: int = 128,
        n: int = 1,
        patience: int = 5,
        sleep_time: int = 0,
    ) -> str:
        if not self.client:
            eval_logger.error(
                "LLM judger client not initialized. Ensure quick_extract=False and API key is set."
            )
            return FAIL_MSG

        messages = [{"role": "user", "content": prompt}]
        payload = {
            "model": self.judger_model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }

        while patience > 0:
            patience -= 1
            try:
                response = self.client.chat.completions.create(**payload)
                prediction = response.choices[0].message.content.strip()
                if prediction:
                    return prediction
            except Exception as exc:
                eval_logger.warning(f"LLM judger API call failed: {exc}")
                if "Rate limit" not in str(exc):
                    eval_logger.error(exc)
                if "Please reduce the length of the messages" in str(exc):
                    eval_logger.error("!!Reduce prompt size")
                    new_size = int(len(prompt) * 0.9)
                    prompt = prompt[len(prompt) - new_size :]
                    payload["messages"] = [{"role": "user", "content": prompt}]
                if sleep_time > 0:
                    time.sleep(sleep_time)

        return FAIL_MSG

    def get_ICE_scoring(self) -> str:
        return r"""
You are a strict physics answer equivalence judge.

Decide whether [Model Answer] is equivalent to [Standard Answer] for the given [Question].
Return ONLY one character: 1 (equivalent) or 0 (non-equivalent).

Judging rules:
1) Mathematical equivalence counts as equivalent (e.g., algebraic/trigonometric equivalent forms).
2) For numeric answers, enforce required significant figures if the question explicitly asks for them.
3) If unit is required and provided in context, wrong/incompatible unit => 0.
4) For multiple-choice answers, option letters must match exactly after normalization.
5) If [Model Answer] is empty, missing, or clearly irrelevant to the asked quantity => 0.
6) Be conservative: output 1 only when clearly equivalent.

Output format:
- Output ONLY: 0 or 1
- No words, no punctuation, no explanation.
"""

    def build_seephys_scoring_prompt(self, line: dict, pred: str) -> str:
        query = line.get("question") or line.get("problem", "")
        gt = line.get("answer", "")
        answer_type = line.get("answer_type", "")
        unit = line.get("unit", "")
        error_range = line.get("error_range", "")

        full_prompt = (
            self.get_ICE_scoring().strip()
            + f"\n[Question]: {query}"
            + f"\n[Answer Type]: {answer_type}"
            + f"\n[Required Unit]: {unit}"
            + f"\n[Allowed Error Range]: {error_range}"
            + f"\n[Standard Answer]: {gt}"
            + f"\n[Model Answer]: {pred}"
            + "\nJudgement: "
        )
        return full_prompt

    def _extract_last_boxed_content(self, text: str) -> str:
        boxed_positions = [m.start() for m in re.finditer(r"\\boxed\{", text)]
        if not boxed_positions:
            return ""

        for start in reversed(boxed_positions):
            index = start + len("\\boxed{")
            depth = 1
            while index < len(text) and depth > 0:
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                index += 1

            if depth == 0:
                return text[start + len("\\boxed{") : index - 1].strip()

        return ""

    def _tail_after_reasoning(self, text: str) -> str:
        for marker in ["</thinking>", "</think>"]:
            if marker in text:
                return text.split(marker)[-1].strip()
        return text.strip()

    def _normalize_answer(self, text: str) -> str:
        normalized = str(text).strip()
        normalized = normalized.replace("\n", " ").replace("\t", " ")
        normalized = normalized.replace("\u2212", "-")
        normalized = normalized.replace("，", ",")
        normalized = normalized.replace("：", ":")
        normalized = normalized.replace("\\left", "")
        normalized = normalized.replace("\\right", "")
        normalized = normalized.replace("$", "")
        normalized = re.sub(r"\\text\{(.*?)\}", r"\1", normalized)
        normalized = re.sub(r"\s+", "", normalized)

        if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})*(\.\d+)?", normalized):
            normalized = normalized.replace(",", "")

        normalized = normalized.strip("\"'`。.,;:!?()[]{}")
        return normalized.lower()

    def _normalize_unit(self, unit: str) -> str:
        normalized = str(unit or "")
        normalized = normalized.replace("$", "")
        normalized = re.sub(r"\\(?:mathrm|text)\{(.*?)\}", r"\1", normalized)
        normalized = normalized.replace("\\", "")
        normalized = normalized.replace("{", "").replace("}", "")
        normalized = normalized.replace("·", "*")
        normalized = normalized.replace("μ", "u")
        normalized = normalized.replace("Ω", "ohm")
        normalized = normalized.replace("Ω", "ohm")
        normalized = normalized.replace("ω", "ohm")
        normalized = normalized.lower()
        normalized = normalized.replace("ohms", "ohm")
        normalized = re.sub(r"\s+", "", normalized)
        normalized = re.sub(r"[^a-z0-9\u4e00-\u9fff/*^%_-]", "", normalized)
        return normalized

    def _canonical_option(self, text: str) -> str:
        normalized = self._normalize_answer(text)
        normalized = re.sub(r"[，,;；、/|\s]+", "", normalized)
        if re.fullmatch(r"[a-z]+", normalized):
            dedup_upper = []
            for char in normalized.upper():
                if char not in dedup_upper:
                    dedup_upper.append(char)
            return "".join(sorted(dedup_upper))
        return normalized

    def _extract_numeric_value(self, text: str) -> Optional[float]:
        raw = str(text or "").strip()
        candidates: list[str] = []

        if "=" in raw:
            rhs = raw.rsplit("=", 1)[-1].strip()
            if rhs:
                candidates.append(rhs)

        if "：" in raw or ":" in raw:
            tail = re.split(r"[:：]", raw)[-1].strip()
            if tail:
                candidates.append(tail)

        candidates.append(raw)

        math_blocks = re.findall(r"\$(.*?)\$", raw)
        for block in math_blocks:
            block = block.strip()
            if block:
                candidates.append(block)

        seen: set[str] = set()
        deduped_candidates: list[str] = []
        for item in candidates:
            key = item.strip()
            if key and key not in seen:
                seen.add(key)
                deduped_candidates.append(key)

        for candidate in deduped_candidates:
            normalized = self._normalize_answer(candidate)

            sci_text = candidate.replace(" ", "")
            sci_text = sci_text.replace("×", "*").replace("x", "*")
            sci_match = re.search(
                r"([-+]?\d*\.?\d+)\*?10\^\{?([-+]?\d+)\}?",
                sci_text,
                flags=re.IGNORECASE,
            )
            if sci_match:
                try:
                    base = float(sci_match.group(1))
                    exponent = int(sci_match.group(2))
                    return base * (10**exponent)
                except Exception:
                    pass

            frac_match = re.search(
                r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
                candidate,
            )
            if frac_match:
                try:
                    numerator = sympify(frac_match.group(1).replace("^", "**"))
                    denominator = sympify(frac_match.group(2).replace("^", "**"))
                    if denominator != 0:
                        return float((numerator / denominator).evalf())
                except Exception:
                    pass

            if "/" in candidate and re.fullmatch(
                r"\s*[-+]?\d+(?:\.\d+)?\s*/\s*[-+]?\d+(?:\.\d+)?\s*",
                candidate,
            ):
                try:
                    value = sympify(candidate.replace("^", "**"))
                    if getattr(value, "is_number", False):
                        return float(value.evalf())
                except Exception:
                    pass

            plain_match = re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", normalized)
            if plain_match:
                try:
                    return float(normalized)
                except Exception:
                    pass

            try:
                expr = parse_latex(candidate)
                if getattr(expr, "is_number", False):
                    return float(expr.evalf())
            except Exception:
                pass

            try:
                expr_text = candidate.replace("^", "**")
                expr_text = re.sub(r"\\cdot|\\times", "*", expr_text)
                expr_text = expr_text.replace("{", "(").replace("}", ")")
                expr_text = expr_text.replace("\\", "")
                expr = sympify(expr_text)
                if getattr(expr, "is_number", False):
                    return float(expr.evalf())
            except Exception:
                pass

            numbers = re.findall(
                r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?",
                normalized,
            )
            if numbers:
                try:
                    return float(numbers[-1])
                except Exception:
                    continue

        normalized = self._normalize_answer(raw)
        plain_match = re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", normalized)
        if plain_match:
            try:
                return float(normalized)
            except Exception:
                pass

        return None

    def _extract_unit_from_text(self, text: str) -> str:
        raw = str(text or "")
        numeric_iter = list(re.finditer(r"[-+]?(?:\d+\.\d+|\d+|\.\d+)(?:[eE][-+]?\d+)?", raw))
        if numeric_iter:
            tail = raw[numeric_iter[-1].end() :]
        else:
            tail = raw
        return self._normalize_unit(tail)

    def _parse_error_range(self, value: Any) -> Optional[float]:
        if value is None:
            return None
        text = self._normalize_answer(str(value))
        if text in {"", "none", "nan", "null"}:
            return None
        parsed = self._extract_numeric_value(text)
        if parsed is None:
            return None
        return abs(parsed)

    def _option_equal(self, pred: str, ans: str) -> bool:
        pred_canonical = self._canonical_option(pred)
        ans_canonical = self._canonical_option(ans)
        if bool(ans_canonical) and pred_canonical == ans_canonical:
            return True

        if re.fullmatch(r"[A-Z]+", ans_canonical):
            pred_letters = re.findall(r"[A-Za-z]", str(pred))
            if pred_letters:
                dedup_upper = []
                for char in "".join(pred_letters).upper():
                    if char not in dedup_upper:
                        dedup_upper.append(char)
                pred_letter_key = "".join(sorted(dedup_upper))
                return pred_letter_key == ans_canonical

        return False

    def _value_equal(self, pred: str, line: dict, raw_prediction_unit: str = "") -> bool:
        ans = str(line.get("answer", ""))
        gt_unit = self._normalize_unit(str(line.get("unit", "")))
        pred_unit = self._extract_unit_from_text(pred)
        effective_pred_unit = pred_unit or raw_prediction_unit

        if gt_unit and effective_pred_unit and not (
            effective_pred_unit == gt_unit
            or effective_pred_unit in gt_unit
            or gt_unit in effective_pred_unit
        ):
            return False

        pred_value = self._extract_numeric_value(pred)
        ans_value = self._extract_numeric_value(ans)

        if pred_value is not None and ans_value is not None:
            err = self._parse_error_range(line.get("error_range"))
            if err is not None:
                return abs(pred_value - ans_value) <= err + 1e-12
            return abs(pred_value - ans_value) <= 1e-6

        return self._answers_equal(pred, ans)

    def _extract_answer_candidates(self, response: str) -> list[str]:
        text = str(response or "")
        candidates: list[str] = []
        tag_matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL | re.IGNORECASE)
        for item in tag_matches:
            cleaned = item.strip()
            if cleaned:
                candidates.append(cleaned)

        deduped: list[str] = []
        seen: set[str] = set()
        for item in candidates:
            key = self._normalize_answer(item)
            if key and key not in seen:
                seen.add(key)
                deduped.append(item.strip())

        return deduped

    def _numeric_equal(self, pred: str, ans: str, tol: float = 1e-6) -> bool:
        pred_num = re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", pred)
        ans_num = re.fullmatch(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ans)
        if not pred_num or not ans_num:
            return False

        try:
            return abs(float(pred) - float(ans)) <= tol
        except Exception:
            return False

    def _answers_equal(self, pred: str, ans: str) -> bool:
        pred_norm = self._normalize_answer(pred)
        ans_norm = self._normalize_answer(ans)

        if pred_norm == ans_norm and pred_norm != "":
            return True

        if self._numeric_equal(pred_norm, ans_norm):
            return True

        try:
            parsed_res = parse_latex(pred_norm)
            parsed_ans = parse_latex(ans_norm)
            return self._quick_compare(parsed_res, parsed_ans)
        except Exception:
            return False

    def _answers_equal_by_type(self, pred: str, line: dict, raw_prediction_unit: str = "") -> bool:
        answer_type = self._normalize_answer(str(line.get("answer_type", "")))
        ans = str(line.get("answer", ""))

        if answer_type == "option":
            return self._option_equal(pred, ans)
        if answer_type == "value":
            return self._value_equal(pred, line, raw_prediction_unit=raw_prediction_unit)
        return self._answers_equal(pred, ans)

    def _extract_answer_by_rule(self, line: dict) -> str:
        response = str(line.get("prediction", ""))
        candidates = self._extract_answer_candidates(response)
        if candidates:
            return candidates[0]
        return ""

    def _quick_compare(self, response_expr, answer_expr, tol=1e-6):
        if response_expr is None or answer_expr is None:
            return False

        try:
            if response_expr.is_Number and answer_expr.is_Number:
                return abs(float(response_expr - answer_expr)) < tol
            if isinstance(response_expr, Eq) and isinstance(answer_expr, Eq):
                return simplify(response_expr.lhs - response_expr.rhs) == simplify(answer_expr.lhs - answer_expr.rhs)
            return simplify(response_expr - answer_expr) == 0
        except Exception:
            return False

    def _post_check(self, line: dict, prefetch: bool = False) -> Any:
        raw_prediction = str(line.get("prediction", ""))
        raw_prediction_unit = self._extract_unit_from_text(raw_prediction)
        candidates = self._extract_answer_candidates(raw_prediction)

        for candidate in candidates:
            if self._answers_equal_by_type(candidate, line, raw_prediction_unit=raw_prediction_unit):
                if prefetch:
                    try:
                        return latex(parse_latex(self._normalize_answer(candidate)))
                    except Exception:
                        return candidate
                return True
        return False

    def SeephysPro_auxeval(self, line: dict) -> Dict[str, Any]:
        log = ""
        gt_answer = str(line["answer"])

        extracted_answer = self._extract_answer_by_rule(line)
        if not extracted_answer:
            return dict(log="No non-empty <answer> box. Directly marked wrong.", res=0, extracted="")

        precheck_result = self._post_check(line, prefetch=True)
        if precheck_result is not False:
            return dict(log="Prefetch succeed (Symbolic Match)", res=1, extracted=precheck_result)

        prompt = self.build_seephys_scoring_prompt(line, extracted_answer)
        for i in range(5):
            res_str = self.judger_generate(prompt, temperature=i * 0.3)

            if FAIL_MSG in res_str:
                log += f"Try {i}: answer and prediction are {gt_answer} and {extracted_answer}, failed to compare.\n"
                continue

            if "Judgement: " in res_str:
                score_str = res_str.split("Judgement: ")[-1]
            elif "Judgement:" in res_str:
                score_str = res_str.split("Judgement:")[-1]
            elif "judgement: " in res_str:
                score_str = res_str.split("judgement: ")[-1]
            elif "judgement:" in res_str:
                score_str = res_str.split("judgement:")[-1]
            else:
                score_str = res_str

            try:
                score_match = re.search(r"\b(0|1)\b", score_str)
                if score_match:
                    score = int(score_match.group(1))
                    log += "Succeed"
                    return dict(log=log, res=score, extracted=extracted_answer)
            except Exception:
                log += f"Try {i}: Failed to parse score from judger output: {res_str}\n"
                continue

        log += "All 5 retries failed.\n"
        return dict(log=log, res=0, extracted=extracted_answer)

    def SeephysPro_process_line(self, line: dict) -> Dict[str, Any]:
        match = self._post_check(line, prefetch=False)
        extracted = self._extract_answer_by_rule(line)

        return {
            "index": line.get("index", line.get("idx", -1)),
            "match": 1 if match else 0,
            "extracted": extracted,
            "gt": line["answer"],
        }
