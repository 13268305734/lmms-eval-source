#!/usr/bin/env python3
"""
使用vLLM部署本地Qwen3-VL模型进行推理的脚本。

功能：
1. 使用vLLM部署Qwen3-VL模型
2. 加载Quinn777/human1223数据集
3. 使用指定的prompt模版进行推理
4. 每个样本推理20次
5. 记录推理结果和token长度
6. 提取token长度>4096的样本并上传到HuggingFace

Usage:
    python infer_with_vllm.py \
        --model-path /path/to/qwen3vl \
        --dataset-path Quinn777/human1223 \
        --prompt-template /path/to/template.jinja \
        --output-repo username/dataset_name \
        --num-runs 20 \
        --max-tokens 4096
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict

import datasets
from datasets import Dataset
from loguru import logger
from huggingface_hub import login, HfApi
from tqdm import tqdm

try:
    from vllm import LLM, SamplingParams
    from vllm.multimodal import MultiModalData
except ImportError:
    logger.error("vllm not installed. Please install with: pip install vllm")
    raise

try:
    from jinja2 import Template
except ImportError:
    logger.error("jinja2 not installed. Please install with: pip install jinja2")
    raise

try:
    from transformers import AutoTokenizer
except ImportError:
    logger.warning("transformers not installed. Token counting will use estimates.")
    AutoTokenizer = None


def load_prompt_template(template_path: Path) -> Template:
    """加载prompt模版文件."""
    with open(template_path, "r", encoding="utf-8") as f:
        template_str = f.read()
    return Template(template_str)


def load_dataset(dataset_path: str, split: str = "train", hf_token: Optional[str] = None) -> Dataset:
    """加载HuggingFace数据集."""
    logger.info(f"Loading dataset: {dataset_path} (split: {split})")
    
    dataset_kwargs = {}
    if hf_token:
        dataset_kwargs["token"] = hf_token
    else:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if token:
            dataset_kwargs["token"] = token
    
    dataset = datasets.load_dataset(dataset_path, split=split, **dataset_kwargs)
    logger.info(f"Loaded {len(dataset)} samples")
    return dataset


def format_prompt(template: Template, sample: Dict[str, Any]) -> str:
    """使用模版格式化prompt."""
    try:
        return template.render(**sample)
    except Exception as e:
        logger.warning(f"Failed to render template for sample: {e}")
        # Fallback: try to render with common fields
        return template.render(
            question=sample.get("question", ""),
            prompt=sample.get("prompt", ""),
            instruction=sample.get("instruction", ""),
            **sample
        )


def infer_with_vllm(
    llm: LLM,
    prompt: str,
    images: Optional[List] = None,
    num_runs: int = 20,
    max_tokens: int = 4096,
    temperature: float = 0.7,
    top_p: float = 0.95,
    tokenizer: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    使用vLLM进行推理。
    
    Returns:
        List of inference results, each containing:
        - response: 生成的响应
        - token_count: token数量 (使用tokenizer准确计数)
        - finish_reason: 完成原因
    """
    results = []
    
    # Get tokenizer for accurate token counting
    tokenizer = llm.llm_engine.tokenizer.tokenizer if hasattr(llm.llm_engine, 'tokenizer') else None
    
    # Prepare sampling params
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    
    # Prepare input
    if images:
        # Multi-modal input
        multi_modal_data = MultiModalData(image=images)
        prompts = [prompt]
    else:
        # Text-only input
        prompts = [prompt]
        multi_modal_data = None
    
    # Run inference multiple times
    for run_idx in range(num_runs):
        try:
            if multi_modal_data:
                outputs = llm.generate(
                    prompts,
                    sampling_params=sampling_params,
                    multi_modal_data=multi_modal_data,
                )
            else:
                outputs = llm.generate(
                    prompts,
                    sampling_params=sampling_params,
                )
            
            output = outputs[0]
            response = output.outputs[0].text
            finish_reason = output.outputs[0].finish_reason
            
            # Count tokens accurately using tokenizer
            if tokenizer:
                try:
                    # Encode the response to get token count
                    tokens = tokenizer.encode(response, add_special_tokens=False)
                    token_count = len(tokens)
                except Exception as e:
                    logger.warning(f"Failed to tokenize response: {e}, using estimate")
                    # Fallback: rough estimate (1 token ≈ 4 chars for Chinese, ≈ 0.75 words for English)
                    token_count = len(response) // 4
            else:
                # Fallback: rough estimate (1 token ≈ 4 chars)
                token_count = len(response) // 4
            
            results.append({
                "run_idx": run_idx,
                "response": response,
                "token_count": token_count,
                "finish_reason": finish_reason,
            })
        except Exception as e:
            logger.error(f"Error in run {run_idx}: {e}")
            results.append({
                "run_idx": run_idx,
                "response": "",
                "token_count": 0,
                "finish_reason": "error",
                "error": str(e),
            })
    
    return results


def extract_images_from_sample(sample: Dict[str, Any]) -> Optional[List]:
    """从样本中提取图像."""
    images = []
    
    # Check for image field
    if "image" in sample:
        img = sample["image"]
        if isinstance(img, list):
            images.extend(img)
        else:
            images.append(img)
    
    # Check for images field (plural)
    if "images" in sample:
        imgs = sample["images"]
        if isinstance(imgs, list):
            images.extend(imgs)
        else:
            images.append(imgs)
    
    return images if images else None


def main():
    parser = argparse.ArgumentParser(
        description="使用vLLM部署Qwen3-VL模型进行推理"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="本地Qwen3-VL模型路径或HuggingFace模型ID"
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="Quinn777/human1223",
        help="数据集路径 (default: Quinn777/human1223)"
    )
    parser.add_argument(
        "--dataset-split",
        type=str,
        default="train",
        help="数据集split (default: train)"
    )
    parser.add_argument(
        "--prompt-template",
        type=Path,
        required=True,
        help="Prompt模版文件路径 (.jinja文件)"
    )
    parser.add_argument(
        "--output-repo",
        type=str,
        required=True,
        help="输出HuggingFace仓库ID (e.g., username/dataset_name)"
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=20,
        help="每个样本推理次数 (default: 20)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="最大token数阈值 (default: 4096)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="采样温度 (default: 0.7)"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p采样 (default: 0.95)"
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor并行大小 (default: 1)"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="GPU内存利用率 (default: 0.8)"
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        help="HuggingFace token (如果不提供，使用环境变量HF_TOKEN或HUGGING_FACE_HUB_TOKEN)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./inference_results"),
        help="推理结果保存目录 (default: ./inference_results)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="限制处理的样本数量 (用于测试)"
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="上传的数据集设为私有"
    )
    
    args = parser.parse_args()
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get HF token
    hf_token = args.hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not hf_token:
        logger.warning("No HuggingFace token provided. Some operations may fail.")
    
    # Load prompt template
    logger.info(f"Loading prompt template from {args.prompt_template}")
    template = load_prompt_template(args.prompt_template)
    
    # Load dataset
    dataset = load_dataset(args.dataset_path, split=args.dataset_split, hf_token=hf_token)
    
    # Limit samples if specified
    if args.limit:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
        logger.info(f"Limited to {len(dataset)} samples")
    
    # Initialize tokenizer for accurate token counting
    tokenizer = None
    if AutoTokenizer:
        try:
            logger.info(f"Loading tokenizer from {args.model_path}")
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
            logger.info("Tokenizer loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load tokenizer: {e}. Will use estimates for token counting.")
    
    # Initialize vLLM
    logger.info(f"Initializing vLLM with model: {args.model_path}")
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    logger.info("vLLM initialized successfully")
    
    # Run inference
    all_results = []
    samples_with_long_responses = []
    
    logger.info(f"Starting inference for {len(dataset)} samples, {args.num_runs} runs each")
    
    for idx, sample in enumerate(tqdm(dataset, desc="Inferencing")):
        # Extract images if present
        images = extract_images_from_sample(sample)
        
        # Format prompt
        prompt = format_prompt(template, sample)
        
        # Run inference
        inference_results = infer_with_vllm(
            llm=llm,
            prompt=prompt,
            images=images,
            num_runs=args.num_runs,
            max_tokens=args.max_tokens * 2,  # Allow generation up to 2x max_tokens
            temperature=args.temperature,
            top_p=args.top_p,
            tokenizer=tokenizer,
        )
        
        # Check if any run exceeded max_tokens
        exceeded_max_tokens = any(
            result["token_count"] > args.max_tokens 
            for result in inference_results
        )
        
        # Get sample ID
        sample_id = sample.get("id") or sample.get("doc_id") or sample.get("index") or idx
        
        # Store results
        sample_result = {
            "sample_id": sample_id,
            "sample_index": idx,
            "exceeded_max_tokens": exceeded_max_tokens,
            "inference_results": inference_results,
            "max_token_count": max(r["token_count"] for r in inference_results),
            "min_token_count": min(r["token_count"] for r in inference_results),
            "avg_token_count": sum(r["token_count"] for r in inference_results) / len(inference_results),
        }
        all_results.append(sample_result)
        
        # Track samples with long responses
        if exceeded_max_tokens:
            samples_with_long_responses.append(sample_id)
    
    # Save inference results
    results_file = args.output_dir / "inference_results.jsonl"
    logger.info(f"Saving inference results to {results_file}")
    with open(results_file, "w", encoding="utf-8") as f:
        for result in all_results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
    
    # Save summary
    summary = {
        "total_samples": len(dataset),
        "num_runs_per_sample": args.num_runs,
        "max_tokens_threshold": args.max_tokens,
        "samples_exceeding_max_tokens": len(samples_with_long_responses),
        "sample_ids_exceeding_max_tokens": samples_with_long_responses,
        "total_inference_runs": len(dataset) * args.num_runs,
    }
    
    summary_file = args.output_dir / "summary.json"
    logger.info(f"Saving summary to {summary_file}")
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    logger.info(f"\nSummary:")
    logger.info(f"  Total samples: {summary['total_samples']}")
    logger.info(f"  Samples exceeding {args.max_tokens} tokens: {summary['samples_exceeding_max_tokens']}")
    logger.info(f"  Sample IDs: {samples_with_long_responses[:10]}..." if len(samples_with_long_responses) > 10 else f"  Sample IDs: {samples_with_long_responses}")
    
    # Extract samples with long responses from original dataset
    if samples_with_long_responses:
        logger.info(f"\nExtracting {len(samples_with_long_responses)} samples with long responses...")
        
        # Create a set for faster lookup
        long_response_ids = set(samples_with_long_responses)
        
        # Filter dataset
        def filter_fn(example):
            sample_id = example.get("id") or example.get("doc_id") or example.get("index")
            return sample_id in long_response_ids
        
        filtered_dataset = dataset.filter(filter_fn)
        
        logger.info(f"Extracted {len(filtered_dataset)} samples")
        
        # Add inference results to filtered dataset
        # Create a mapping from sample_id to inference results
        results_map = {r["sample_id"]: r for r in all_results if r["exceeded_max_tokens"]}
        
        def add_inference_results(example):
            sample_id = example.get("id") or example.get("doc_id") or example.get("index")
            if sample_id in results_map:
                result = results_map[sample_id]
                example["inference_results"] = result["inference_results"]
                example["max_token_count"] = result["max_token_count"]
                example["exceeded_max_tokens"] = True
            return example
        
        filtered_dataset = filtered_dataset.map(add_inference_results)
        
        # Upload to HuggingFace
        logger.info(f"Uploading filtered dataset to {args.output_repo}")
        
        if hf_token:
            login(token=hf_token)
        
        api = HfApi()
        try:
            api.create_repo(
                repo_id=args.output_repo,
                repo_type="dataset",
                private=args.private,
                exist_ok=True
            )
            logger.info(f"Repository {args.output_repo} created or already exists")
        except Exception as e:
            logger.warning(f"Could not create repository (may already exist): {e}")
        
        try:
            filtered_dataset.push_to_hub(
                repo_id=args.output_repo,
                split="train",
                token=hf_token
            )
            logger.info(f"Successfully uploaded dataset to {args.output_repo}")
        except Exception as e:
            logger.error(f"Failed to upload dataset: {e}")
            raise
    else:
        logger.info("No samples exceeded max_tokens threshold. Nothing to upload.")
    
    logger.info("Done!")


if __name__ == "__main__":
    main()

