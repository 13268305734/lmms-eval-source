#!/usr/bin/env python3
"""
读取olympiadbench的推理结果jsonl，根据给定的序号返回该样本的response的后20个字符和judge结果。

Usage:
    # 使用默认jsonl文件，查询单个doc_id
    python get_olympiadbench_sample.py 0
    
    # 使用默认jsonl文件，查询多个doc_id
    python get_olympiadbench_sample.py 0 1 2
    
    # 指定jsonl文件，查询单个doc_id
    python get_olympiadbench_sample.py --jsonl_file <path> 0
    
    # 指定jsonl文件，查询多个doc_id
    python get_olympiadbench_sample.py --jsonl_file <path> 0 1 2
    
    # 显示完整response
    python get_olympiadbench_sample.py 0 --show-full-response
    
    # 比较两个jsonl文件（需要指定doc_ids）
    python get_olympiadbench_sample.py --jsonl_file <file1> --compare-with <file2> 0 1 2
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from tabulate import tabulate
except ImportError:
    tabulate = None


def load_jsonl(file_path: Path) -> List[Dict[str, Any]]:
    """Load JSONL file and return list of dictionaries."""
    samples = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def extract_response(sample: Dict[str, Any]) -> str:
    """
    从样本中提取response字符串。
    优先使用filtered_resps，如果没有则使用resps。
    """
    # 优先使用filtered_resps
    filtered_resps = sample.get("filtered_resps")
    if filtered_resps is not None:
        # filtered_resps可能是list或string
        if isinstance(filtered_resps, list):
            # 如果是list，取第一个元素
            if len(filtered_resps) > 0:
                model_response = filtered_resps[0]
            else:
                model_response = ""
        else:
            # 如果已经是string，直接使用
            model_response = filtered_resps
    else:
        # 如果filtered_resps不可用，尝试resps
        resps = sample.get("resps", [])
        if resps and len(resps) > 0:
            # resps通常是list，取第一个元素
            if isinstance(resps[0], list):
                model_response = resps[0][0] if resps[0] else ""
            else:
                model_response = resps[0]
        else:
            model_response = ""
    
    # 转换为字符串（如果不是字符串）
    if not isinstance(model_response, str):
        model_response = str(model_response)
    
    return model_response


def get_sample_info(samples: List[Dict[str, Any]], doc_id: Any) -> Optional[Dict[str, Any]]:
    """
    根据doc_id查找样本并返回信息。
    
    Returns:
        Dict with keys: doc_id, response_last_20, exact_match, full_response
        如果未找到，返回None
    """
    for sample in samples:
        # 尝试doc_id字段
        index = sample.get("doc_id")
        if index is None:
            # 如果没有doc_id，尝试id字段
            index = sample.get("id")
        
        # 检查是否匹配（支持字符串和整数比较）
        if index == doc_id or str(index) == str(doc_id):
            # 提取response
            response = extract_response(sample)
            
            # 获取judge结果（exact_match在根级别）
            exact_match = sample.get("exact_match", None)
            
            # 获取response的后20个字符
            response_last_20 = response[-50:] if len(response) >= 50 else response
            
            return {
                "doc_id": index,
                "response_last_20": response_last_20,
                "exact_match": exact_match,
                "full_response": response,
                "response_length": len(response)
            }
    
    return None


def compare_samples(
    sample1_info: Optional[Dict[str, Any]],
    sample2_info: Optional[Dict[str, Any]],
    doc_id: Any
) -> None:
    """
    比较两个样本的信息并打印对比结果（表格格式）。
    """
    if sample1_info is None and sample2_info is None:
        print(f"❌ doc_id={doc_id} 在两个文件中都未找到\n")
        return
    
    if sample1_info is None:
        data = [
            ["文件1", "❌ 未找到", "-", "-"],
            ["文件2", sample2_info['exact_match'], sample2_info['response_length'], sample2_info['response_last_20']]
        ]
        headers = ["文件", "得分", "长度", "后50字符"]
        print(f"\ndoc_id={doc_id}:")
        if tabulate:
            print(tabulate(data, headers=headers, tablefmt="grid"))
        else:
            for row in [headers] + data:
                print(" | ".join(str(x) for x in row))
        print()
        return
    
    if sample2_info is None:
        data = [
            ["文件1", sample1_info['exact_match'], sample1_info['response_length'], sample1_info['response_last_20']],
            ["文件2", "❌ 未找到", "-", "-"]
        ]
        headers = ["文件", "得分", "长度", "后50字符"]
        print(f"\ndoc_id={doc_id}:")
        if tabulate:
            print(tabulate(data, headers=headers, tablefmt="grid"))
        else:
            for row in [headers] + data:
                print(" | ".join(str(x) for x in row))
        print()
        return
    
    # 两个文件都找到了，进行对比
    score1 = sample1_info['exact_match']
    score2 = sample2_info['exact_match']
    len_diff = sample1_info['response_length'] - sample2_info['response_length']
    
    # 得分状态
    score_status = ""
    if score1 != score2:
        if score1 == 1:
            score_status = "↑ 文件1更好"
        else:
            score_status = "↑ 文件2更好"
    else:
        score_status = "✓ 相同"
    
    # 长度状态
    len_status = ""
    if len_diff > 0:
        len_status = f"+{len_diff}"
    elif len_diff < 0:
        len_status = f"{len_diff}"
    else:
        len_status = "0"
    
    # 后50字符状态
    text_same = "✓" if sample1_info['response_last_20'] == sample2_info['response_last_20'] else "✗"
    
    data = [
        ["文件1", score1, sample1_info['response_length'], sample1_info['response_last_20']],
        ["文件2", score2, sample2_info['response_length'], sample2_info['response_last_20']],
        ["差异", score_status, len_status, text_same]
    ]
    headers = ["", "得分", "长度", "后50字符"]
    
    print(f"\ndoc_id={doc_id}:")
    if tabulate:
        print(tabulate(data, headers=headers, tablefmt="grid"))
    else:
        for row in [headers] + data:
            print(" | ".join(str(x) for x in row))
    print()


def calculate_accuracy(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    统计整个文件的准确率和平均response长度。
    
    Returns:
        Dict with keys: total, correct, wrong, accuracy, accuracy_percent, avg_response_length
    """
    total = len(samples)
    correct = 0
    wrong = 0
    missing = 0
    total_response_length = 0
    valid_responses = 0
    
    for sample in samples:
        exact_match = sample.get("exact_match", None)
        if exact_match is None:
            missing += 1
        elif exact_match == 1:
            correct += 1
        elif exact_match == 0:
            wrong += 1
        
        # 计算response长度
        response = extract_response(sample)
        if response:
            total_response_length += len(response)
            valid_responses += 1
    
    accuracy = correct / total if total > 0 else 0.0
    accuracy_percent = accuracy * 100
    avg_response_length = total_response_length / valid_responses if valid_responses > 0 else 0.0
    
    return {
        "total": total,
        "correct": correct,
        "wrong": wrong,
        "missing": missing,
        "accuracy": accuracy,
        "accuracy_percent": accuracy_percent,
        "avg_response_length": avg_response_length
    }


def main():
    parser = argparse.ArgumentParser(
        description="读取olympiadbench的推理结果jsonl，根据给定的序号返回该样本的response的后20个字符和judge结果"
    )
    parser.add_argument(
        "--jsonl_file",
        default="/iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4__maxlen8192/global_step_400/logs/actor__huggingface/20260102_113000_samples_olympiadbench_physics_zh_no_proof.jsonl",
        type=Path,
        help="Path to the first olympiadbench JSONL file"
    )
    parser.add_argument(
        "--compare-with",
        default="/iopsstor/scratch/cscs/zjin/terry/EXPS/PhysThinker_3b/gspo__human1114_38k_ro4__maxlen8192/global_step_400/logs/actor__huggingface/20260102_210335_samples_olympiadbench_physics_zh_no_proof.jsonl",
        type=Path,
        help="Path to the second JSONL file for comparison"
    )
    parser.add_argument(
        "doc_ids",
        nargs="*",
        type=int,
        help="One or more doc_id values to look up (required if not using --compare-with)"
    )
    parser.add_argument(
        "--show-full-response",
        action="store_true",
        help="Also show the full response (not just last 50 characters)"
    )
    parser.add_argument(
        "--filter-correct-wrong",
        action="store_true",
        help="Filter samples that are correct in jsonl_file but wrong in compare-with file"
    )
    
    args = parser.parse_args()
    
    # 检查是否使用比较模式
    compare_mode = args.compare_with is not None
    
    # 如果使用筛选功能，必须使用比较模式
    if args.filter_correct_wrong and not compare_mode:
        parser.error("--filter-correct-wrong requires --compare-with")
    
    # 检查是否提供了doc_ids（筛选模式下不需要）
    if not args.filter_correct_wrong and not args.doc_ids:
        parser.error("At least one doc_id is required (or use --filter-correct-wrong)")
    
    # 加载第一个JSONL文件
    samples1 = load_jsonl(args.jsonl_file)
    stats1 = calculate_accuracy(samples1)
    
    # 如果使用比较模式，加载第二个文件
    samples2 = None
    stats2 = None
    if compare_mode:
        samples2 = load_jsonl(args.compare_with)
        stats2 = calculate_accuracy(samples2)
        
        # 显示对比统计表格
        acc_diff = stats2['accuracy'] - stats1['accuracy']
        acc_diff_str = f"{acc_diff:+.4f}" if acc_diff != 0 else "0.0000"
        len_diff = stats2['avg_response_length'] - stats1['avg_response_length']
        len_diff_str = f"{len_diff:+.1f}" if len_diff != 0 else "0.0"
        
        data = [
            ["文件1", stats1['total'], stats1['correct'], stats1['wrong'], f"{stats1['accuracy']:.4f}", f"{stats1['avg_response_length']:.1f}"],
            ["文件2", stats2['total'], stats2['correct'], stats2['wrong'], f"{stats2['accuracy']:.4f}", f"{stats2['avg_response_length']:.1f}"],
            ["差异", f"{stats2['total']-stats1['total']:+d}", f"{stats2['correct']-stats1['correct']:+d}", 
             f"{stats2['wrong']-stats1['wrong']:+d}", acc_diff_str, len_diff_str]
        ]
        headers = ["", "总数", "正确", "错误", "准确率", "平均长度"]
        
        print("整体统计:")
        if tabulate:
            print(tabulate(data, headers=headers, tablefmt="grid"))
        else:
            for row in [headers] + data:
                print(" | ".join(str(x) for x in row))
        print()
    else:
        # 单文件模式：显示统计表格
        data = [[stats1['total'], stats1['correct'], stats1['wrong'], f"{stats1['accuracy']:.4f} ({stats1['accuracy_percent']:.2f}%)", f"{stats1['avg_response_length']:.1f}"]]
        headers = ["总数", "正确", "错误", "准确率", "平均长度"]
        
        print("整体统计:")
        if tabulate:
            print(tabulate(data, headers=headers, tablefmt="grid"))
        else:
            for row in [headers] + data:
                print(" | ".join(str(x) for x in row))
        print()
    
    # 如果使用筛选功能
    if args.filter_correct_wrong:
        # 找出文件1中正确而文件2中错误的样本
        correct_wrong_samples = []
        
        # 创建文件2的doc_id到exact_match的映射
        file2_map = {}
        for sample in samples2:
            index = sample.get("doc_id")
            if index is None:
                index = sample.get("id")
            if index is not None:
                exact_match = sample.get("exact_match", None)
                file2_map[index] = exact_match
        
        # 遍历文件1，找出符合条件的样本
        for sample in samples1:
            index = sample.get("doc_id")
            if index is None:
                index = sample.get("id")
            if index is not None:
                exact_match1 = sample.get("exact_match", None)
                exact_match2 = file2_map.get(index, None)
                
                # 文件1中正确（exact_match=1）且文件2中错误（exact_match=0）
                if exact_match1 == 1 and exact_match2 == 0:
                    sample1_info = get_sample_info(samples1, index)
                    sample2_info = get_sample_info(samples2, index)
                    correct_wrong_samples.append((index, sample1_info, sample2_info))
        
        # 显示筛选结果
        print(f"筛选结果: 文件1正确但文件2错误的样本 (共 {len(correct_wrong_samples)} 个)\n")
        
        if correct_wrong_samples:
            # 显示统计表格
            data = []
            for idx, s1_info, s2_info in correct_wrong_samples:
                data.append([
                    idx,
                    s1_info['exact_match'],
                    s2_info['exact_match'],
                    s1_info['response_length'],
                    s2_info['response_length'],
                    s1_info['response_last_20'],
                    s2_info['response_last_20']
                ])
            
            headers = ["doc_id", "文件1得分", "文件2得分", "文件1长度", "文件2长度", "文件1后50字符", "文件2后50字符"]
            
            if tabulate:
                print(tabulate(data, headers=headers, tablefmt="grid"))
            else:
                for row in [headers] + data:
                    print(" | ".join(str(x) for x in row))
            print()
            
            # 如果用户指定了doc_ids，显示详细信息
            if args.doc_ids:
                print("\n详细信息:\n")
                for doc_id in args.doc_ids:
                    # 查找是否在筛选结果中
                    found = False
                    for idx, s1_info, s2_info in correct_wrong_samples:
                        if idx == doc_id:
                            compare_samples(s1_info, s2_info, doc_id)
                            found = True
                            break
                    if not found:
                        print(f"doc_id={doc_id} 不在筛选结果中\n")
        else:
            print("未找到符合条件的样本\n")
        return
    
    # 处理每个doc_id
    if not args.doc_ids:
        print("No doc_ids provided. Use --help for usage information.")
        return
    
    for doc_id in args.doc_ids:
        if compare_mode:
            # 比较模式：对比两个文件中的样本
            sample1_info = get_sample_info(samples1, doc_id)
            sample2_info = get_sample_info(samples2, doc_id)
            compare_samples(sample1_info, sample2_info, doc_id)
        else:
            # 单文件模式：只显示第一个文件的信息
            sample_info = get_sample_info(samples1, doc_id)
            
            if sample_info is None:
                print(f"❌ doc_id={doc_id} 未找到\n")
                continue
            
            # 显示结果表格
            data = [[
                sample_info['doc_id'],
                sample_info['exact_match'],
                sample_info['response_length'],
                sample_info['response_last_20']
            ]]
            headers = ["doc_id", "得分", "长度", "后50字符"]
            
            print(f"doc_id={doc_id}:")
            if tabulate:
                print(tabulate(data, headers=headers, tablefmt="grid"))
            else:
                for row in [headers] + data:
                    print(" | ".join(str(x) for x in row))
            
            if args.show_full_response:
                print(f"\n完整response:\n{sample_info['full_response']}")
            print()


if __name__ == "__main__":
    main()

