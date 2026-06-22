#!/usr/bin/env python3
"""
诊断版评估程序：逐题打印预测与真实答案，帮助调试统计差异。
用法：
    python diagnose.py extract_result_Instruction_Following.xlsx answers.json
"""

import json
import sys
import pandas as pd
from collections import defaultdict

def load_excel(excel_path, sheet_name=0):
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    print("▶ Excel 列名：", list(df.columns))

    # 自动识别列
    true_col = None
    for c in df.columns:
        if "正确答案" in str(c) or "answer" in str(c).lower():
            true_col = c
            break
    qid_col = None
    for c in df.columns:
        if "题目序号" in str(c) or "题号" in str(c):
            qid_col = c
            break
    if qid_col is None:
        qid_col = df.columns[0]
        print(f"→ 使用第一列 '{qid_col}' 作为题号列")
    task_col = None
    for c in df.columns:
        if "具体任务" in str(c) or "specific task" in str(c).lower():
            task_col = c
            break
    if true_col is None or task_col is None:
        raise KeyError("未找到必要列，请检查列名。")

    task_map = {}
    for _, row in df.iterrows():
        qid = str(row[qid_col]).strip()
        ans = row[true_col]
        ans = str(ans).strip() if pd.notna(ans) else None
        task = str(row[task_col]).strip()
        task_map[qid] = (ans, task)
    return task_map

def load_answers(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    answers = {}
    for item in data:
        qid = str(item["question_id"]).strip()
        ans = str(item["answer"]).strip()
        answers[qid] = ans
    return answers

def diagnose(task_map, pred_answers):
    stats = defaultdict(lambda: {"correct": 0, "incorrect": 0, "missing_true": 0, "missing_pred": 0})
    line = 0
    for qid, (true_ans, task) in task_map.items():
        line += 1
        pred = pred_answers.get(qid)
        if pred is None:
            print(f"⚠ 第{line}题 qid={qid}  JSON中缺失预测答案")
            stats[task]["missing_pred"] += 1
            continue
        if true_ans is None:
            print(f"⚠ 第{line}题 qid={qid}  Excel中缺失正确答案")
            stats[task]["missing_true"] += 1
            continue
        match = "✓" if pred.upper() == true_ans.upper() else "✗"
        if pred.upper() != true_ans.upper():
            print(f"第{line:3d}题 qid={qid:<4} 预测={pred:<2} 真实={true_ans:<2} 任务={task}  {match}")
        else:
            print(f"第{line:3d}题 qid={qid:<4} 预测={pred:<2} 真实={true_ans:<2} 任务={task}  {match}")
        
        if pred.upper() == true_ans.upper():
            stats[task]["correct"] += 1
        else:
            stats[task]["incorrect"] += 1

    # 检查 JSON 中多余题目
    extra = set(pred_answers.keys()) - set(task_map.keys())
    if extra:
        print(f"\n⚠ JSON 中有 {len(extra)} 道题不在 Excel 中: {sorted(extra)}")

    return stats

def print_summary(stats):
    print("\n" + "="*70)
    print(f"{'具体任务':<40} {'正确':>6} {'错误':>6} {'缺失':>6} {'准确率':>10}")
    print("-"*70)
    for task in sorted(stats.keys()):
        cor = stats[task]["correct"]
        inc = stats[task]["incorrect"]
        total = cor + inc
        acc = f"{cor/total*100:.1f}%" if total > 0 else "N/A"
        missing = stats[task].get("missing_pred", 0) + stats[task].get("missing_true", 0)
        print(f"{task:<40} {cor:>6} {inc:>6} {missing:>6} {acc:>10}")

if __name__ == "__main__":
    excel_path = sys.argv[1]
    json_path = sys.argv[2]
    # 默认读取第一个 sheet，您也可以修改为指定名称
    task_map = load_excel(excel_path, sheet_name=0)
    pred_answers = load_answers(json_path)
    stats = diagnose(task_map, pred_answers)
    print_summary(stats)