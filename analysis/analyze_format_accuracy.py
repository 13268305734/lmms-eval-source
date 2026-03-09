#!/usr/bin/env python3
"""
Analyze format accuracy of model responses from evaluation JSONL files.

This script:
1. Reads evaluation JSONL files (samples_*.jsonl)
2. Extracts responses for each sample
3. Checks format requirements (thinking tags, boxed tags, etc.)
4. Calculates overall format accuracy
5. Generates detailed analysis report

Usage Examples:
    # Analyze format accuracy
    python analyze_format_accuracy.py /iopsstor/scratch/cscs/zjin/terry/EXPS/Qwen/Qwen2.5-VL-7B-Instruct/logs/Qwen__Qwen2.5-VL-7B-Instruct/20251229_102036_samples_seephys.jsonl

    python analyze_format_accuracy.py /iopsstor/scratch/cscs/zjin/terry/EXPS/Qwen/Qwen2.5-VL-7B-Instruct/logs/Qwen__Qwen2.5-VL-7B-Instruct/20251229_102036_samples_phyx_mini_oe.jsonl

    python analyze_format_accuracy.py /iopsstor/scratch/cscs/zjin/terry/EXPS/Qwen/Qwen2.5-VL-7B-Instruct/logs/Qwen__Qwen2.5-VL-7B-Instruct/20251229_102036_samples_phyx_mini_mc.jsonl
    
    python analyze_format_accuracy.py /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4_n4/global_step_600/logs/actor__huggingface/20251231_083405_samples_seephys.jsonl
    
    python analyze_format_accuracy.py /iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4_n4/global_step_600/logs/actor__huggingface/20251231_083405_samples_olympiadbench_physics_zh_no_proof.jsonl
    
    python analyze_format_accuracy.py /iopsstor/scratch/cscs/yinyahuang/kunxiang/EXPS/PhysThinker_3b/gspo__human0112_ro4/global_step_600/logs/actor__huggingface/20260115_201236_samples_olympiadbench_physics_zh_no_proof.jsonl
    
    python analyze_format_accuracy.py /iopsstor/scratch/cscs/yinyahuang/kunxiang/EXPS/PhysThinker_3b/gspo__human1223_10k_ro4/global_step_600/logs/actor__huggingface/20260112_221740_samples_olympiadbench_physics_zh_no_proof.jsonl
    
    """

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
from collections import defaultdict
from dataclasses import dataclass, asdict

from loguru import logger
from transformers import AutoTokenizer


@dataclass
class FormatCheckResult:
    """Result of format checking for a single response."""
    doc_id: Any
    has_thinking_open: bool
    has_thinking_close: bool
    has_boxed: bool
    thinking_paired: bool
    boxed_count: int
    response_length: int  # Character count (kept for backward compatibility)
    token_count: int  # Token count
    format_valid: bool
    format_errors: List[str]
    response_preview: str  # First 200 chars


class FormatChecker:
    """Check format requirements for model responses."""
    
    def __init__(
        self,
        require_thinking: bool = True,
        require_boxed: bool = True,
        require_thinking_paired: bool = True,
        tokenizer_name: str = "Qwen/Qwen3-VL-4B-Instruct",
    ):
        self.require_thinking = require_thinking
        self.require_boxed = require_boxed
        self.require_thinking_paired = require_thinking_paired
        # Load tokenizer for token counting
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
            logger.info(f"Loaded tokenizer: {tokenizer_name}")
        except Exception as e:
            logger.warning(f"Failed to load tokenizer {tokenizer_name}: {e}. Token counting will be disabled.")
            self.tokenizer = None
    
    def check_format(self, response: str, doc_id: Any = None) -> FormatCheckResult:
        """
        Check format requirements for a response.
        
        Format requirement: <thinking> </thinking> tags followed by \boxed{}
        
        Args:
            response: Model response string
            doc_id: Document ID for tracking
        
        Returns:
            FormatCheckResult with format check details
        """
        if not isinstance(response, str):
            response = str(response) if response else ""
        
        response = response.strip()
        errors = []
        
        # Calculate token count
        token_count = 0
        if self.tokenizer is not None:
            try:
                tokens = self.tokenizer.encode(response, add_special_tokens=False)
                token_count = len(tokens)
            except Exception as e:
                logger.warning(f"Failed to tokenize response for doc_id={doc_id}: {e}")
                # Fallback: approximate token count (rough estimate: 1 token ≈ 4 chars)
                token_count = len(response) // 4
        
        # Check for empty response
        if len(response) == 0:
            errors.append("Empty response")
            return FormatCheckResult(
                doc_id=doc_id,
                has_thinking_open=False,
                has_thinking_close=False,
                has_boxed=False,
                thinking_paired=False,
                boxed_count=0,
                response_length=0,
                token_count=0,
                format_valid=False,
                format_errors=errors,
                response_preview=""
            )
        
        # Step 1: Check for <thinking> </thinking> tags
        has_thinking_open = "<thinking>" in response.lower()
        has_thinking_close = "</thinking>" in response.lower()
        thinking_paired = has_thinking_open and has_thinking_close
        
        if self.require_thinking:
            if not has_thinking_open:
                errors.append("Missing <thinking> tag")
            if not has_thinking_close:
                errors.append("Missing </thinking> tag")
            if self.require_thinking_paired and not thinking_paired:
                errors.append("Thinking tags not properly paired")
        
        # Step 2: If thinking tags are present, check for \boxed{} after </thinking>
        has_boxed = False
        boxed_count = 0
        
        if thinking_paired:
            # Find the position of </thinking>
            thinking_end_pos = response.lower().find("</thinking>")
            if thinking_end_pos != -1:
                # Check for \boxed{} after </thinking>
                text_after_thinking = response[thinking_end_pos + len("</thinking>"):]
                # Match \boxed{...} pattern
                boxed_pattern = re.compile(r"\\boxed\{[^}]*\}", re.DOTALL)
                boxed_matches = boxed_pattern.findall(text_after_thinking)
                has_boxed = len(boxed_matches) > 0
                boxed_count = len(boxed_matches)
                
                if self.require_boxed and not has_boxed:
                    errors.append("Missing \\boxed{} after </thinking> tag")
        else:
            # If thinking tags are not paired, still check for boxed anywhere
            if self.require_boxed:
                boxed_pattern = re.compile(r"\\boxed\{[^}]*\}", re.DOTALL)
                boxed_matches = boxed_pattern.findall(response)
                has_boxed = len(boxed_matches) > 0
                boxed_count = len(boxed_matches)
                if not has_boxed:
                    errors.append("Missing \\boxed{} tag")
        
        # Use the reference pattern to check overall format validity
        # Pattern: <thinking>.*</thinking>.*\boxed{.*}
        format_pattern = re.compile(r"<thinking>.*</thinking>.*\\boxed\{.*\}.*", re.DOTALL)
        format_match = re.search(format_pattern, response)
        format_valid = format_match is not None and len(errors) == 0
        
        # If format pattern matches but we have errors, it might be a false positive
        # So we trust the error list
        if format_match and len(errors) > 0:
            format_valid = False
        
        # Get response preview
        preview = response[:200] + "..." if len(response) > 200 else response
        
        return FormatCheckResult(
            doc_id=doc_id,
            has_thinking_open=has_thinking_open,
            has_thinking_close=has_thinking_close,
            has_boxed=has_boxed,
            thinking_paired=thinking_paired,
            boxed_count=boxed_count,
            response_length=len(response),
            token_count=token_count,
            format_valid=format_valid,
            format_errors=errors,
            response_preview=preview
        )


def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """Load JSONL file and return list of dictionaries."""
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse line {line_num}: {e}")
    return samples


def extract_response(sample: Dict[str, Any]) -> str:
    """
    Extract response from sample.
    
    Tries filtered_resps first, then resps, then other fields.
    """
    # Try filtered_resps first (preferred)
    if "filtered_resps" in sample:
        resp = sample["filtered_resps"]
        if isinstance(resp, str):
            return resp
        elif isinstance(resp, list) and len(resp) > 0:
            return str(resp[0])
    
    # Try resps
    if "resps" in sample:
        resps = sample["resps"]
        if isinstance(resps, list) and len(resps) > 0:
            resp = resps[0]
            if isinstance(resp, str):
                return resp
            elif isinstance(resp, list) and len(resp) > 0:
                return str(resp[0])
    
    # Try other common fields
    for field in ["response", "answer", "prediction", "output"]:
        if field in sample:
            return str(sample[field])
    
    return ""


def is_correct_sample(sample: Dict[str, Any]) -> Optional[bool]:
    """
    Check if a sample is correct based on evaluation results.
    
    Returns:
        True if correct, False if wrong, None if cannot determine
    """
    # Check for exact_match (olympiadbench style)
    if "exact_match" in sample:
        return sample["exact_match"] == 1
    
    # Check for eval_results.true_false (seephys, phyx style)
    if "eval_results" in sample:
        eval_results = sample["eval_results"]
        if isinstance(eval_results, dict) and "true_false" in eval_results:
            return eval_results["true_false"] == 1
    
    # Check for true_false at root level
    if "true_false" in sample:
        return sample["true_false"] == 1
    
    return None


def analyze_format_accuracy(
    jsonl_file: Path,
    require_thinking: bool = True,
    require_boxed: bool = True,
    require_thinking_paired: bool = True,
    split_by_correctness: bool = False,
    tokenizer_name: str = "Qwen/Qwen3-VL-4B-Instruct",
) -> Dict[str, Any]:
    """
    Analyze format accuracy of responses in JSONL file.
    
    Returns:
        Dictionary with analysis results
    """
    logger.info(f"Loading JSONL file: {jsonl_file}")
    samples = load_jsonl(jsonl_file)
    logger.info(f"Loaded {len(samples)} samples")
    
    if len(samples) == 0:
        logger.warning("No samples found in JSONL file")
        return {
            "total_samples": 0,
            "format_accuracy": 0.0,
            "results": []
        }
    
    # Initialize format checker
    checker = FormatChecker(
        require_thinking=require_thinking,
        require_boxed=require_boxed,
        require_thinking_paired=require_thinking_paired,
        tokenizer_name=tokenizer_name
    )
    
    # Check each sample
    results = []
    format_valid_count = 0
    error_counts = defaultdict(int)
    
    # For split analysis
    correct_results = []
    wrong_results = []
    unknown_results = []
    
    for sample in samples:
        # Extract doc_id
        doc_id = sample.get("doc_id") or sample.get("id") or sample.get("index", "unknown")
        
        # Extract response
        response = extract_response(sample)
        
        # Check format
        check_result = checker.check_format(response, doc_id=doc_id)
        results.append(check_result)
        
        # Determine correctness if needed
        if split_by_correctness:
            is_correct = is_correct_sample(sample)
            if is_correct is True:
                correct_results.append(check_result)
            elif is_correct is False:
                wrong_results.append(check_result)
            else:
                unknown_results.append(check_result)
        
        # Count statistics
        if check_result.format_valid:
            format_valid_count += 1
        
        # Count errors
        for error in check_result.format_errors:
            error_counts[error] += 1
    
    # Calculate accuracy
    format_accuracy = format_valid_count / len(samples) if len(samples) > 0 else 0.0
    
    # Calculate per-feature statistics
    thinking_open_count = sum(1 for r in results if r.has_thinking_open)
    thinking_close_count = sum(1 for r in results if r.has_thinking_close)
    thinking_paired_count = sum(1 for r in results if r.thinking_paired)
    boxed_count = sum(1 for r in results if r.has_boxed)
    total_boxed_tags = sum(r.boxed_count for r in results)
    
    # Calculate split statistics if requested
    split_stats = None
    if split_by_correctness:
        # Correct samples statistics
        correct_format_valid = sum(1 for r in correct_results if r.format_valid)
        correct_format_accuracy = correct_format_valid / len(correct_results) if len(correct_results) > 0 else 0.0
        
        # Wrong samples statistics
        wrong_format_valid = sum(1 for r in wrong_results if r.format_valid)
        wrong_format_accuracy = wrong_format_valid / len(wrong_results) if len(wrong_results) > 0 else 0.0
        
        # Feature statistics for correct samples
        correct_thinking_open = sum(1 for r in correct_results if r.has_thinking_open)
        correct_thinking_close = sum(1 for r in correct_results if r.has_thinking_close)
        correct_thinking_paired = sum(1 for r in correct_results if r.thinking_paired)
        correct_boxed = sum(1 for r in correct_results if r.has_boxed)
        correct_total_boxed = sum(r.boxed_count for r in correct_results)
        
        # Feature statistics for wrong samples
        wrong_thinking_open = sum(1 for r in wrong_results if r.has_thinking_open)
        wrong_thinking_close = sum(1 for r in wrong_results if r.has_thinking_close)
        wrong_thinking_paired = sum(1 for r in wrong_results if r.thinking_paired)
        wrong_boxed = sum(1 for r in wrong_results if r.has_boxed)
        wrong_total_boxed = sum(r.boxed_count for r in wrong_results)
        
        split_stats = {
            "correct_samples": {
                "count": len(correct_results),
                "format_accuracy": correct_format_accuracy,
                "format_valid_count": correct_format_valid,
                "format_invalid_count": len(correct_results) - correct_format_valid,
                "feature_statistics": {
                    "has_thinking_open": {
                        "count": correct_thinking_open,
                        "percentage": correct_thinking_open / len(correct_results) if len(correct_results) > 0 else 0.0
                    },
                    "has_thinking_close": {
                        "count": correct_thinking_close,
                        "percentage": correct_thinking_close / len(correct_results) if len(correct_results) > 0 else 0.0
                    },
                    "thinking_paired": {
                        "count": correct_thinking_paired,
                        "percentage": correct_thinking_paired / len(correct_results) if len(correct_results) > 0 else 0.0
                    },
                    "has_boxed": {
                        "count": correct_boxed,
                        "percentage": correct_boxed / len(correct_results) if len(correct_results) > 0 else 0.0
                    },
                    "total_boxed_tags": correct_total_boxed,
                    "avg_boxed_tags_per_response": correct_total_boxed / len(correct_results) if len(correct_results) > 0 else 0.0
                },
                "average_response_length": sum(r.response_length for r in correct_results) / len(correct_results) if correct_results else 0.0,
                "average_token_count": sum(r.token_count for r in correct_results) / len(correct_results) if correct_results else 0.0,
                "min_token_count": min((r.token_count for r in correct_results), default=0),
                "max_token_count": max((r.token_count for r in correct_results), default=0)
            },
            "wrong_samples": {
                "count": len(wrong_results),
                "format_accuracy": wrong_format_accuracy,
                "format_valid_count": wrong_format_valid,
                "format_invalid_count": len(wrong_results) - wrong_format_valid,
                "feature_statistics": {
                    "has_thinking_open": {
                        "count": wrong_thinking_open,
                        "percentage": wrong_thinking_open / len(wrong_results) if len(wrong_results) > 0 else 0.0
                    },
                    "has_thinking_close": {
                        "count": wrong_thinking_close,
                        "percentage": wrong_thinking_close / len(wrong_results) if len(wrong_results) > 0 else 0.0
                    },
                    "thinking_paired": {
                        "count": wrong_thinking_paired,
                        "percentage": wrong_thinking_paired / len(wrong_results) if len(wrong_results) > 0 else 0.0
                    },
                    "has_boxed": {
                        "count": wrong_boxed,
                        "percentage": wrong_boxed / len(wrong_results) if len(wrong_results) > 0 else 0.0
                    },
                    "total_boxed_tags": wrong_total_boxed,
                    "avg_boxed_tags_per_response": wrong_total_boxed / len(wrong_results) if len(wrong_results) > 0 else 0.0
                },
                "average_response_length": sum(r.response_length for r in wrong_results) / len(wrong_results) if wrong_results else 0.0,
                "average_token_count": sum(r.token_count for r in wrong_results) / len(wrong_results) if wrong_results else 0.0,
                "min_token_count": min((r.token_count for r in wrong_results), default=0),
                "max_token_count": max((r.token_count for r in wrong_results), default=0)
            },
            "unknown_samples": {
                "count": len(unknown_results)
            }
        }
    
    # Build summary
    summary = {
        "total_samples": len(samples),
        "format_accuracy": format_accuracy,
        "format_valid_count": format_valid_count,
        "format_invalid_count": len(samples) - format_valid_count,
        "feature_statistics": {
            "has_thinking_open": {
                "count": thinking_open_count,
                "percentage": thinking_open_count / len(samples) if len(samples) > 0 else 0.0
            },
            "has_thinking_close": {
                "count": thinking_close_count,
                "percentage": thinking_close_count / len(samples) if len(samples) > 0 else 0.0
            },
            "thinking_paired": {
                "count": thinking_paired_count,
                "percentage": thinking_paired_count / len(samples) if len(samples) > 0 else 0.0
            },
            "has_boxed": {
                "count": boxed_count,
                "percentage": boxed_count / len(samples) if len(samples) > 0 else 0.0
            },
            "total_boxed_tags": total_boxed_tags,
            "avg_boxed_tags_per_response": total_boxed_tags / len(samples) if len(samples) > 0 else 0.0
        },
        "error_distribution": dict(error_counts),
        "average_response_length": sum(r.response_length for r in results) / len(results) if results else 0.0,
        "average_token_count": sum(r.token_count for r in results) / len(results) if results else 0.0,
        "min_token_count": min((r.token_count for r in results), default=0),
        "max_token_count": max((r.token_count for r in results), default=0),
        "requirements": {
            "require_thinking": require_thinking,
            "require_boxed": require_boxed,
            "require_thinking_paired": require_thinking_paired
        }
    }
    
    # Add split statistics if requested
    if split_stats:
        summary["split_by_correctness"] = split_stats
    
    return {
        "summary": summary,
        "results": [asdict(r) for r in results]
    }


def print_report(analysis_result: Dict[str, Any], output_file: Optional[Path] = None):
    """Print analysis report to console and optionally save to file."""
    summary = analysis_result["summary"]
    results = analysis_result["results"]
    
    print("\n" + "=" * 80)
    print("FORMAT ACCURACY ANALYSIS REPORT")
    print("=" * 80)
    
    print(f"\nTotal Samples: {summary['total_samples']}")
    print(f"Format Accuracy: {summary['format_accuracy']:.2%}")
    print(f"  Valid: {summary['format_valid_count']}")
    print(f"  Invalid: {summary['format_invalid_count']}")
    
    # Print split statistics if available
    if "split_by_correctness" in summary:
        split_stats = summary["split_by_correctness"]
        print("\n" + "=" * 80)
        print("SPLIT BY CORRECTNESS")
        print("=" * 80)
        
        # Correct samples
        correct = split_stats["correct_samples"]
        print(f"\n✓ CORRECT SAMPLES: {correct['count']}")
        print(f"  Format Accuracy: {correct['format_accuracy']:.2%}")
        print(f"    Valid: {correct['format_valid_count']}")
        print(f"    Invalid: {correct['format_invalid_count']}")
        print(f"  Has <thinking> tag: {correct['feature_statistics']['has_thinking_open']['count']} ({correct['feature_statistics']['has_thinking_open']['percentage']:.2%})")
        print(f"  Has </thinking> tag: {correct['feature_statistics']['has_thinking_close']['count']} ({correct['feature_statistics']['has_thinking_close']['percentage']:.2%})")
        print(f"  Thinking tags paired: {correct['feature_statistics']['thinking_paired']['count']} ({correct['feature_statistics']['thinking_paired']['percentage']:.2%})")
        print(f"  Has \\boxed{{}} tag: {correct['feature_statistics']['has_boxed']['count']} ({correct['feature_statistics']['has_boxed']['percentage']:.2%})")
        print(f"  Total \\boxed{{}} tags: {correct['feature_statistics']['total_boxed_tags']}")
        print(f"  Avg \\boxed{{}} tags per response: {correct['feature_statistics']['avg_boxed_tags_per_response']:.2f}")
        print(f"  Average response length: {correct['average_response_length']:.0f} characters")
        print(f"  Average token count: {correct['average_token_count']:.0f} tokens")
        print(f"  Min token count: {correct['min_token_count']} tokens")
        print(f"  Max token count: {correct['max_token_count']} tokens")
        
        # Wrong samples
        wrong = split_stats["wrong_samples"]
        print(f"\n✗ WRONG SAMPLES: {wrong['count']}")
        print(f"  Format Accuracy: {wrong['format_accuracy']:.2%}")
        print(f"    Valid: {wrong['format_valid_count']}")
        print(f"    Invalid: {wrong['format_invalid_count']}")
        print(f"  Has <thinking> tag: {wrong['feature_statistics']['has_thinking_open']['count']} ({wrong['feature_statistics']['has_thinking_open']['percentage']:.2%})")
        print(f"  Has </thinking> tag: {wrong['feature_statistics']['has_thinking_close']['count']} ({wrong['feature_statistics']['has_thinking_close']['percentage']:.2%})")
        print(f"  Thinking tags paired: {wrong['feature_statistics']['thinking_paired']['count']} ({wrong['feature_statistics']['thinking_paired']['percentage']:.2%})")
        print(f"  Has \\boxed{{}} tag: {wrong['feature_statistics']['has_boxed']['count']} ({wrong['feature_statistics']['has_boxed']['percentage']:.2%})")
        print(f"  Total \\boxed{{}} tags: {wrong['feature_statistics']['total_boxed_tags']}")
        print(f"  Avg \\boxed{{}} tags per response: {wrong['feature_statistics']['avg_boxed_tags_per_response']:.2f}")
        print(f"  Average response length: {wrong['average_response_length']:.0f} characters")
        print(f"  Average token count: {wrong['average_token_count']:.0f} tokens")
        print(f"  Min token count: {wrong['min_token_count']} tokens")
        print(f"  Max token count: {wrong['max_token_count']} tokens")
        
        # Unknown samples
        if split_stats["unknown_samples"]["count"] > 0:
            print(f"\n? UNKNOWN SAMPLES (cannot determine correctness): {split_stats['unknown_samples']['count']}")
    
    print("\n" + "-" * 80)
    print("OVERALL FEATURE STATISTICS")
    print("-" * 80)
    stats = summary["feature_statistics"]
    print(f"Has <thinking> tag: {stats['has_thinking_open']['count']} ({stats['has_thinking_open']['percentage']:.2%})")
    print(f"Has </thinking> tag: {stats['has_thinking_close']['count']} ({stats['has_thinking_close']['percentage']:.2%})")
    print(f"Thinking tags paired: {stats['thinking_paired']['count']} ({stats['thinking_paired']['percentage']:.2%})")
    print(f"Has \\boxed{{}} tag: {stats['has_boxed']['count']} ({stats['has_boxed']['percentage']:.2%})")
    print(f"Total \\boxed{{}} tags: {stats['total_boxed_tags']}")
    print(f"Avg \\boxed{{}} tags per response: {stats['avg_boxed_tags_per_response']:.2f}")
    print(f"Average response length: {summary['average_response_length']:.0f} characters")
    print(f"Average token count: {summary['average_token_count']:.0f} tokens")
    print(f"Min token count: {summary['min_token_count']} tokens")
    print(f"Max token count: {summary['max_token_count']} tokens")
    
    print("\n" + "-" * 80)
    print("ERROR DISTRIBUTION")
    print("-" * 80)
    if summary["error_distribution"]:
        for error, count in sorted(summary["error_distribution"].items(), key=lambda x: -x[1]):
            percentage = count / summary["total_samples"] * 100
            print(f"  {error}: {count} ({percentage:.2f}%)")
    else:
        print("  No errors found!")
    
    print("\n" + "-" * 80)
    print("REQUIREMENTS")
    print("-" * 80)
    reqs = summary["requirements"]
    print(f"  Require thinking tags: {reqs['require_thinking']}")
    print(f"  Require boxed tags: {reqs['require_boxed']}")
    print(f"  Require thinking tags paired: {reqs['require_thinking_paired']}")
    

def main():
    parser = argparse.ArgumentParser(
        description="Analyze format accuracy of model responses from evaluation JSONL files"
    )
    parser.add_argument(
        "jsonl_file",
        type=Path,
        help="Path to the evaluation JSONL file (e.g., samples_seephys.jsonl)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output JSON file path for detailed report (optional)"
    )
    parser.add_argument(
        "--require-thinking",
        action="store_true",
        default=True,
        help="Require <thinking> tags (default: True)"
    )
    parser.add_argument(
        "--no-require-thinking",
        dest="require_thinking",
        action="store_false",
        help="Don't require <thinking> tags"
    )
    parser.add_argument(
        "--require-boxed",
        action="store_true",
        default=True,
        help="Require \\boxed{} tags (default: True)"
    )
    parser.add_argument(
        "--no-require-boxed",
        dest="require_boxed",
        action="store_false",
        help="Don't require \\boxed{} tags"
    )
    parser.add_argument(
        "--require-thinking-paired",
        action="store_true",
        default=True,
        help="Require thinking tags to be paired (default: True)"
    )
    parser.add_argument(
        "--no-require-thinking-paired",
        dest="require_thinking_paired",
        action="store_false",
        help="Don't require thinking tags to be paired"
    )
    parser.add_argument(
        "--split-by-correctness",
        default=True,
        help="Calculate format accuracy separately for correct and wrong samples"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="Qwen/Qwen3-VL-4B-Instruct",
        help="Tokenizer name for token counting (default: Qwen/Qwen3-VL-4B-Instruct)"
    )
    
    args = parser.parse_args()
    
    # Check if file exists
    if not args.jsonl_file.exists():
        logger.error(f"JSONL file not found: {args.jsonl_file}")
        return
    
    # Analyze format accuracy
    analysis_result = analyze_format_accuracy(
        args.jsonl_file,
        require_thinking=args.require_thinking,
        require_boxed=args.require_boxed,
        require_thinking_paired=args.require_thinking_paired,
        split_by_correctness=args.split_by_correctness,
        tokenizer_name=args.tokenizer
    )
    
    # Print and save report
    print_report(analysis_result, output_file=args.output)


if __name__ == "__main__":
    main()

