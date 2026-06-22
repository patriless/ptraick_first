#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import re
from typing import Dict, List

def load_json_data(file_path: str) -> List[Dict]:
    """Load JSON file data"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_answer_from_text(text: str) -> str:
    """Extract answer from text, supporting multi-agent formats"""
    if not text:
        return "FAIL"
    
    # Handle FAIL cases
    if "FAIL" in text:
        return "FAIL"
    
    # [MODIFIED] 1. 优先使用兼容多 Agent 的宽泛正则 (忽略空格、大小写、是否闭合标签)
    match = re.search(r'<Answer>\s*([A-F])', text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # 2. Extract <Answer>X<Answer> format answers
    pattern = r'<Answer>([A-F])<Answer>'
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # 3. Extract <Answer>X</Answer> format answers
    pattern = r'<Answer>([A-F])</Answer>'
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    
    # [MODIFIED] 4. 剔除多 Agent 特有的转移指令干扰后再做兜底匹配
    text_without_transfer = re.sub(r'\[TRANSFER:\s*[a-zA-Z]+\]', '', text, flags=re.IGNORECASE)
    
    # 5. Find single A, B, C, D
    pattern = r'\b([A-F])\b'
    matches = re.findall(pattern, text_without_transfer)
    if matches:
        return matches[-1].upper()  # Take the last match
    
    return "UNKNOWN"

def count_tool_calls(data: Dict) -> int:
    """Count tool calls"""
    tool_calls = data.get("tool_calls", [])
    return len(tool_calls)

def calculate_accuracy(ground_truth_data: List[Dict], predicted_data: List[Dict]) -> Dict:
    """Calculate accuracy"""
    # Create index mapping
    gt_dict = {item["question_index"]: item for item in ground_truth_data}
    pred_dict = {}
    for item in predicted_data:
        key = item.get("question_id", item.get("question_index"))
        # If prediction data key is pure number, convert to "questionX" format
        if str(key).isdigit():
            key = f"question{key}"
        pred_dict[key] = item
        
    results = {
        "total_questions": len(gt_dict),
        "evaluated_questions": 0,
        "correct_answers": 0,
        "fail_answers": 0,
        "unknown_answers": 0,
        "missing_predictions": [],
        "accuracy": 0.0,
        "detailed_results": []
    }

    for question_index, gt_item in list(gt_dict.items())[:]:
        gt_answer = gt_item.get("final_answer", "")
        if gt_answer is None:
            gt_answer = ""
        gt_answer = gt_answer.strip()
        
        if question_index not in pred_dict:
            results["missing_predictions"].append(question_index)
            results["detailed_results"].append({
                "question_index": question_index,
                "ground_truth": gt_answer,
                "predicted": "MISSING",
                "correct": False,
                "status": "missing"
            })
            continue
        
        results["evaluated_questions"] += 1
        pred_item = pred_dict[question_index]
        
        # [MODIFIED] 兼容 langchain_ds_test.py 输出的 "answer" 键
        pred_answer_text = str(
            pred_item.get("answer") or 
            pred_item.get("final_answer") or 
            pred_item.get("polished_answer") or 
            ""
        )
        pred_answer = extract_answer_from_text(pred_answer_text)
        
        # Judge correctness
        is_correct = False
        status = "incorrect"
        
        if pred_answer == "FAIL":
            results["fail_answers"] += 1
            status = "fail"
        elif pred_answer == "UNKNOWN":
            results["unknown_answers"] += 1
            status = "unknown"
        elif pred_answer == gt_answer:
            results["correct_answers"] += 1
            is_correct = True
            status = "correct"
        
        results["detailed_results"].append({
            "question_index": question_index,
            "ground_truth": gt_answer,
            "predicted": pred_answer,
            "correct": is_correct,
            "status": status
        })
    
    # Calculate accuracy
    if results["evaluated_questions"] > 0:
        results["accuracy"] = results["correct_answers"] / results["evaluated_questions"]
    
    return results

def load_model_tool_calls(extracted_tool_calls_path: str) -> Dict:
    """Load model tool calls data"""
    try:
        data = load_json_data(extracted_tool_calls_path)
        tool_calls_dict = {}
        for item in data:
            key = item["question_index"]
            if str(key).isdigit():
                key = f"question{key}"
            tool_calls_dict[key] = item
        return tool_calls_dict
    except FileNotFoundError:
        print(f"Warning: Tool calls file not found: {extracted_tool_calls_path}")
        return {}

def calculate_efficiency_with_tool_calls(ground_truth_data: List[Dict], 
                                       model_tool_calls_data: Dict) -> Dict:
    """Calculate efficiency: model tool calls count / ground truth tool calls count"""
    gt_dict = {item["question_index"]: item for item in ground_truth_data}
    
    results = {
        "total_questions": len(gt_dict),
        "evaluated_questions": 0,
        "efficiency_scores": [],
        "average_efficiency": 0.0,
        "detailed_results": []
    }

    for question_index, gt_item in list(gt_dict.items())[:]:
        gt_tool_count = count_tool_calls(gt_item)
        
        if question_index not in model_tool_calls_data:
            results["detailed_results"].append({
                "question_index": question_index,
                "gt_tool_count": gt_tool_count,
                "model_tool_count": 0,
                "efficiency": 0.0,
                "status": "missing"
            })
            continue
        
        results["evaluated_questions"] += 1
        model_item = model_tool_calls_data[question_index]
        model_tool_count = count_tool_calls(model_item)
        
        if gt_tool_count == 0:
            efficiency = 1.0 if model_tool_count == 0 else float('inf')
        else:
            efficiency = model_tool_count / gt_tool_count
        
        results["efficiency_scores"].append(efficiency)
        results["detailed_results"].append({
            "question_index": question_index,
            "gt_tool_count": gt_tool_count,
            "model_tool_count": model_tool_count,
            "efficiency": efficiency,
            "status": "evaluated"
        })
    
    if results["efficiency_scores"]:
        results["average_efficiency"] = sum(results["efficiency_scores"]) / len(results["efficiency_scores"])
    
    return results

def run_end_to_end_evaluation(ground_truth_file: str, 
                            predicted_answers_file: str,
                            model_tool_calls_file: str = None) -> Dict:
    """Run complete end-to-end evaluation"""
    print("Loading data")
    ground_truth_data = load_json_data(ground_truth_file)
    predicted_data = load_json_data(predicted_answers_file)
    
    print("Calculating accuracy")
    accuracy_results = calculate_accuracy(ground_truth_data, predicted_data)
    
    efficiency_results = {}
    if model_tool_calls_file:
        print("Loading tool calls data")
        model_tool_calls_data = load_model_tool_calls(model_tool_calls_file)
        print("Calculating efficiency")
        efficiency_results = calculate_efficiency_with_tool_calls(ground_truth_data, model_tool_calls_data)
    
    return {
        "accuracy": accuracy_results,
        "efficiency": efficiency_results,
        "summary": {
            "total_questions": accuracy_results["total_questions"],
            "accuracy_rate": accuracy_results["accuracy"],
            "average_efficiency": efficiency_results.get("average_efficiency", 0.0),
            "fail_rate": accuracy_results["fail_answers"] / accuracy_results["evaluated_questions"] if accuracy_results["evaluated_questions"] > 0 else 0.0
        }
    }

def print_evaluation_summary(results: Dict):
    """Print evaluation summary"""
    accuracy = results["accuracy"]
    efficiency = results["efficiency"]
    summary = results["summary"]
    
    print("=" * 60)
    print("End-to-End Evaluation Summary (Multi-Agent)")
    print("=" * 60)
    print(f"Total questions: {accuracy['total_questions']}")
    print(f"Evaluated questions: {accuracy['evaluated_questions']}")
    print(f"Missing predictions: {len(accuracy['missing_predictions'])}")
    
    print("\nAccuracy statistics:")
    print("-" * 40)
    print(f"Correct answers: {accuracy['correct_answers']}")
    print(f"Incorrect answers: {accuracy['evaluated_questions'] - accuracy['correct_answers'] - accuracy['fail_answers'] - accuracy['unknown_answers']}")
    print(f"FAIL answers: {accuracy['fail_answers']}")
    print(f"Unknown answers: {accuracy['unknown_answers']}")
    print(f"Accuracy rate: {accuracy['accuracy']:.4f} ({accuracy['accuracy']*100:.2f}%)")
    print(f"Fail rate: {summary['fail_rate']:.4f} ({summary['fail_rate']*100:.2f}%)")
    
    if efficiency:
        print("\nEfficiency statistics:")
        print("-" * 40)
        print(f"Average efficiency: {efficiency['average_efficiency']:.4f}")
        print(f"Efficiency evaluated questions: {efficiency['evaluated_questions']}")
    
    if accuracy['missing_predictions']:
        print(f"\nMissing questions: {accuracy['missing_predictions'][:10]}{'...' if len(accuracy['missing_predictions']) > 10 else ''}")

    print("=" * 60)

def print_detailed_results(results: Dict):
    """Print detailed results for each question"""
    accuracy = results["accuracy"]
    efficiency = results["efficiency"]

    print("\n" + "=" * 70)
    print("Detailed Results for Each Question")
    print("=" * 70)
    print(f"{'Question':<12} {'GT_Answer':<10} {'Pred_Answer':<10} {'Accuracy':<10} {'GT_Tools':<10} {'Model_Tools':<10} {'Efficiency':<12}")
    print("-" * 70)

    efficiency_dict = {}
    if efficiency and efficiency.get("detailed_results"):
        for eff_result in efficiency["detailed_results"]:
            efficiency_dict[eff_result["question_index"]] = eff_result

    for acc_result in accuracy["detailed_results"]:
        question_index = acc_result["question_index"]
        gt_answer = acc_result["ground_truth"]
        pred_answer = acc_result["predicted"]
        is_correct = "Correct" if acc_result["correct"] else "Incorrect"

        eff_result = efficiency_dict.get(question_index, {})
        gt_tools = eff_result.get("gt_tool_count", 0)
        model_tools = eff_result.get("model_tool_count", 0)
        efficiency_val = eff_result.get("efficiency", 0.0)

        if efficiency_val == float('inf'):
            efficiency_str = "inf"
        else:
            efficiency_str = f"{efficiency_val:.4f}"

        print(f"{question_index:<12} {gt_answer:<10} {pred_answer:<10} {is_correct:<10} {gt_tools:<10} {model_tools:<10} {efficiency_str:<12}")

    print("=" * 70)

def main():
    """Main function - run end-to-end evaluation"""
    # [MODIFIED] 修改为你运行多 Agent 后生成的具体目录名字
    model_dir = "/home/patrick/agent/Earth-Agent-main/evaluate_langchain/deepseek-chat_26-04-19_17-33_60/deepseek-chat_grpo_rag_26-04-20_06-22"

    # [MODIFIED] 修改文件路径以适配你的新代码的输出命名习惯
    ground_truth_file = "/home/patrick/agent/Earth-Agent-main/extracted_tool_calls_GT.json"
    
    # 默认读取未 polish 的 summary（如果跑了 polish 脚本，可将其改回 results_summary_polished.json）
    predicted_answers_file = f"{model_dir}/results_summary.json" 
    
    # 该文件是由 .chat 提取出的工具调用记录
    model_tool_calls_file = f"{model_dir}/extracted_tool_calls.json" 
    
    print("Starting Multi-Agent end-to-end evaluation")
    
    try:
        results = run_end_to_end_evaluation(
            ground_truth_file, 
            predicted_answers_file,
            model_tool_calls_file
        )
        
        print_evaluation_summary(results)
        print_detailed_results(results)
        
        output_file = "/home/patrick/agent/Earth-Agent-main/evaluate_langchain/deepseek-chat_26-04-19_17-33_60/deepseek-chat_grpo_rag_26-04-20_06-22/end_to_end_evaluation_results.json"
        
        # 确保输出目录存在
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\nDetailed evaluation results saved to: {output_file}")
        
        return results
        
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()