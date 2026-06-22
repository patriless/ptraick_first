#!/usr/bin/env python3
"""
Multi-Agent Training-Free GRPO 训练入口
========================================

运行方式：
  # 训练188道题（用于泛化性测试的60题评测）
  python run_training_free_grpo_mul.py \\
      --config training_free_grpo_mul/configs/deepseek_config_train.json

  # 训练全量248道题（用于与原论文对比的248题评测）
  python run_training_free_grpo_mul.py \\
      --config training_free_grpo_mul/configs/deepseek_config_train_full.json

  # 调试：只跑5道题
  python run_training_free_grpo_mul.py \\
      --config training_free_grpo_mul/configs/deepseek_config_train.json \\
      --truncate 5

输出目录结构（每次运行自动创建带时间戳的新目录）：
  ./mul_training_free/
  └── run_260316_143022_train188/      ← 时间戳_描述
      ├── results/                     ← enhanced_config.json, rollouts/, checkpoints/
      ├── logs/                        ← batch_log_epoch*.jsonl + run.log (实时)
      └── chroma_db/                   ← RAG 向量库（启用时）
"""

import os
import sys
import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from training_free_grpo_mul.config import TrainingFreeGRPOConfig
from training_free_grpo_mul.training_free_grpo import TrainingFreeGRPO


# =========================================================
# 归档目录自动创建
# =========================================================
def make_run_dir(base_dir: str, config: TrainingFreeGRPOConfig, args) -> Path:
    """
    在 base_dir/mul_training_free/ 下创建本次运行的专属目录。
    目录名格式：run_YYMMDD_HHMMSS_<描述>
    描述自动生成：
      - 有 --truncate N  → debugN
      - question_ids 是部分题 → train{N}
      - 全量 248 题    → trainFULL
    """
    ts = datetime.now().strftime("%y%m%d_%H%M%S")

    if args.truncate:
        desc = f"debug{args.truncate}"
    elif config.question_ids:
        desc = f"train{len(config.question_ids)}"
    else:
        desc = "trainFULL"

    run_name = f"run_{ts}_{desc}"
    run_dir  = Path(base_dir) / "mul_training_free" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


# =========================================================
# 实时日志设置
# =========================================================
def setup_realtime_logger(log_dir: Path) -> logging.Logger:
    """
    设置实时日志：同时输出到终端和 run.log 文件。
    run.log 每条日志立即 flush，方便 tail -f 查看。
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "run.log"

    logger = logging.getLogger("grpo_run")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    # ★ Fix：清空旧 handler，防止同进程多次调用时日志重复输出
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 终端 handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # 文件 handler（实时 flush）
    class FlushFileHandler(logging.FileHandler):
        def emit(self, record):
            super().emit(record)
            self.flush()

    fh = FlushFileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# =========================================================
# 参数解析
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Training-Free GRPO — EarthAgent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=str,
        default="training_free_grpo_mul/configs/deepseek_config.json",
        help="JSON 配置文件路径（默认使用全量248题配置）",
    )
    parser.add_argument(
        "--base_dir", type=str,
        default=".",
        help="归档根目录，所有运行结果放在 <base_dir>/mul_training_free/ 下 (default: .)",
    )
    parser.add_argument(
        "--truncate", type=int, default=None,
        help="调试：限制训练题目数，如 --truncate 5",
    )
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="覆盖 config 里的 epochs",
    )
    parser.add_argument(
        "--grpo_n", type=int, default=None,
        help="覆盖 config 里的 grpo_n（每题rollout次数）",
    )
    return parser.parse_args()


# =========================================================
# 主流程
# =========================================================
async def main():
    args   = parse_args()
    config = TrainingFreeGRPOConfig.from_json(args.config)

    # ── 命令行覆盖 ──────────────────────────────────────
    if args.truncate:
        config.practice.rollout_data_truncate = args.truncate
    if args.epochs:
        config.practice.epochs = args.epochs
    if args.grpo_n:
        config.practice.grpo_n = args.grpo_n

    # ── 创建本次运行的归档目录 ──────────────────────────
    run_dir    = make_run_dir(args.base_dir, config, args)
    results_dir = run_dir / "results"
    logs_dir    = run_dir / "logs"
    chroma_dir  = run_dir / "chroma_db"

    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ── 把路径写回 config ────────────────────────────────
    config.output_dir = str(results_dir)
    config.log_dir    = str(logs_dir)
    # ★ Fix：用 or None 标准化，防止 rag_dir="" 空字符串绕过判断
    config.rag_dir = config.rag_dir or None
    if config.rag_dir:               # 只有原来启用了RAG才改路径
        config.rag_dir = str(chroma_dir)
        chroma_dir.mkdir(parents=True, exist_ok=True)

    # ── 实时日志 ─────────────────────────────────────────
    logger = setup_realtime_logger(logs_dir)

    # snapshot 在打印摘要后、训练开始前保存（记录命令行覆盖后的值）
    snapshot_path = run_dir / "config_snapshot.json"

    # ── 打印启动摘要 ──────────────────────────────────────
    print("\n" + "=" * 62)
    print("🚀  EarthAgent Multi-Agent Training-Free GRPO")
    print("=" * 62)

    # ★ Fix：truncate 优先级最高，不能被 question_ids 覆盖
    #   原逻辑先判断 question_ids，--truncate 时 question_ids 也不为空，
    #   导致摘要显示 190 道但实际只跑 1 道，严重误导
    _truncate = config.practice.rollout_data_truncate
    if _truncate:
        actual_q   = f"{_truncate} 道（truncate 调试模式）"
        effective_q = _truncate
    elif config.question_ids:
        actual_q   = f"{len(config.question_ids)} 道（指定ID）"
        effective_q = len(config.question_ids)
    else:
        actual_q   = "全部 248 道"
        effective_q = 248
    num_batches  = -(-effective_q // config.practice.batch_size)
    eff_batch    = min(config.practice.batch_size, effective_q)

    print(f"  exp_id:         {config.exp_id}")
    print(f"  dataset:        {config.practice_dataset_path}")
    print(f"  questions:      {actual_q}")
    print(f"  mode:           {'AP' if config.use_autoplanning else 'IF'}")
    print(f"  epochs:         {config.practice.epochs}")
    print(f"  batch_size:     {config.practice.batch_size}  →  实际 {num_batches} 个 batch，每 batch 最多 {eff_batch} 道题")
    print(f"  grpo_n:         {config.practice.grpo_n}  →  每道题跑 {config.practice.grpo_n} 次 rollout")
    print(f"  总 rollouts:    {effective_q} × {config.practice.grpo_n} = {effective_q * config.practice.grpo_n} 次")
    print(f"  temperature:    {config.practice.rollout_temperature}")
    print(f"  concurrency:    {config.practice.rollout_concurrency}  ⚠️ MCP为stdio单进程，建议保持=1")
    print(f"  timeout:        {config.practice.task_timeout}s")
    print(f"  rag:            {config.rag_dir or 'disabled'}")
    print(f"  eval_questions: {config.eval_questions}")
    print(f"  enhanced →      {config.enhanced_config_path}  (训练成功后生成)")
    print()
    print(f"  📁 归档目录:      {run_dir}")
    print(f"     ├─ results/    → rollouts, checkpoints, enhanced_config")
    print(f"     ├─ logs/       → batch_log*.jsonl + run.log (实时)")
    if config.rag_dir:
        print(f"     └─ chroma_db/ → RAG 向量库")
    else:
        print(f"     └─ (chroma_db: disabled)")
    print("=" * 62 + "\n")

    logger.info(f"运行目录: {run_dir}")
    logger.info(f"训练题目: {actual_q}")
    logger.info(f"总 rollouts: {effective_q * config.practice.grpo_n}")

    # ── 保存配置快照（此时命令行覆盖已全部生效，是最终值）────
    with open(snapshot_path, "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=4, ensure_ascii=False)
    logger.info(f"配置快照: {snapshot_path}")

    # ── 开始训练 ──────────────────────────────────────────
    start_time = time.time()
    grpo = TrainingFreeGRPO(config)
    enhanced_config_path = await grpo.run()
    elapsed = time.time() - start_time

    # ── 完成汇报 ──────────────────────────────────────────
    hours, rem   = divmod(int(elapsed), 3600)
    minutes, sec = divmod(rem, 60)
    elapsed_str  = f"{hours:02d}:{minutes:02d}:{sec:02d}"

    print("\n" + "=" * 62)
    print("✅  训练完成！")
    print(f"  总耗时:     {elapsed_str}")
    print(f"  归档目录:   {run_dir}")
    print(f"  经验文件:   {enhanced_config_path}")
    print(f"  实时日志:   {logs_dir}/run.log")
    print()
    print("  下一步评测（将路径复制到对应 eval config 的 exp_id 字段）：")
    print()
    print(f"  # 全量248题对比评测")
    print(f"  python langchain_ds_test.py \\")
    print(f"      --config training_free_grpo_mul/configs/deepseek_config_eval_full.json \\")
    print(f"      --run_all_modes")
    print()
    print(f"  # 60题测试集泛化性评测")
    print(f"  python langchain_ds_test.py \\")
    print(f"      --config training_free_grpo_mul/configs/deepseek_config_eval_test.json \\")
    print(f"      --run_all_modes")
    print("=" * 62)

    logger.info(f"训练完成，耗时 {elapsed_str}")
    logger.info(f"经验文件: {enhanced_config_path}")


if __name__ == "__main__":
    os.environ.setdefault("GTIFF_SRS_SOURCE", "EPSG")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\nFatal Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)