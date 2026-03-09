import ast
import os
import re
import time
from typing import Dict, Any, Optional
import yaml
from loguru import logger as eval_logger
from openai import OpenAI
from sympy.parsing.latex import parse_latex
from sympy import latex, Eq, simplify
from pathlib import Path

FAIL_MSG = "Failed to obtain answer via API."

def load_human0112_test_config() -> Dict[str, Any]:
    config_path = Path(__file__).parent / "human0112_test.yaml"
    eval_logger.info(f"Loading human0112_test config from: {config_path}")

    with open(config_path, "r") as f:
        raw_data = f.readlines()
        safe_data = []
        for line in raw_data:
            if "!function" not in line:
                safe_data.append(line)

    config_data = "".join(safe_data)
    if not config_data.strip():
        eval_logger.error(f"Config file {config_path} is empty or only contains !function tags.")
        return {"metadata": {}}

    try:
        config = yaml.safe_load(config_data)
        if "metadata" not in config:
            eval_logger.warning(f"'metadata' block not found in {config_path}. Using empty metadata.")
            config["metadata"] = {}
        return config
    except yaml.YAMLError as e:
        eval_logger.error(f"Error parsing YAML config {config_path}: {e}")
        return {"metadata": {}}

config = load_human0112_test_config()

if "metadata" not in config:
    raise ValueError("Could not load metadata from human0112_test.yaml. Check file content and permissions.")

# Import SeephysEvaluator to reuse its methods
from lmms_eval.tasks.seephys.seephys_evals import SeephysEvaluator

class Human0112TestEvaluator(SeephysEvaluator):
    """Evaluator for human0112_test task, reusing SeephysEvaluator logic but with custom config."""
    
    def __init__(self):
        # Initialize parent but override config loading
        self.judger_model = None
        self.headers = None
        self.client = None

        if not config["metadata"]["quick_extract"]:
            self.judger_model = os.getenv("JUDGE_MODEL_NAME", config["metadata"]["eval_model_name"]) 
            
            API_URL = os.getenv("OPENAI_API_BASE", "")
            API_KEY = os.getenv("OPENAI_API_KEY", "")
            
            if not API_KEY:
                eval_logger.error("OPENAI_API_KEY not found. Please set the environment variable: `export OPENAI_API_KEY=$Your_KEY`")
                raise ValueError("OPENAI_API_KEY is required for LLM-as-a-judge evaluation.")
                
            self.headers = {
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            }
            self.client = OpenAI(api_key=API_KEY, base_url=API_URL)

