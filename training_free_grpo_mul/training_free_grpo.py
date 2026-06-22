"""
Main Training-Free GRPO Orchestrator for Earth-Agent (Multi-Agent Version)
==========================================================================
变更记录：
  v2 - 初始化阶段支持 RAG（通过 config.rag_dir / config.rag_top_k）
     - _run_batch() 完成后调用 ExperienceUpdater.extract_successful_plans()
       将 reward=1.0 的计划写入 RAG 向量库
     - _generate_enhanced_config() 额外保存 rag_dir 路径，供推理阶段读取
"""
import asyncio
import math
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
from tqdm.asyncio import tqdm

from langchain_openai import ChatOpenAI

from .config import TrainingFreeGRPOConfig
from .data_manager import DataManager
from .rollout_manager import RolloutManager
from .experience_updater import ExperienceUpdater
from .verify.earth_science_enhanced import verify_earth_science_answer

# ★ RAG 检索器（可选依赖）
try:
    from rag_retriever import PlanRAGRetriever
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("[WARN] rag_retriever 未找到，RAG 功能将被禁用。")


class TrainingFreeGRPO:
    """
    Multi-Agent Training-Free GRPO 主编排器

    Pipeline（每个 batch）：
      1. Rollout × grpo_n   — 多次执行 Multi-Agent 图
      2. Verify             — 打分（选择题匹配 + LLM judge 兜底）
      3. Experience Update  — 差异化角色经验提取与合并
      4. RAG Write-back     — reward=1.0 的计划写入向量库
    """

    def __init__(self, config: TrainingFreeGRPOConfig):
        self.config       = config
        self.data_manager = DataManager(config)

        # ★ 初始化 RAG 检索器
        self.rag_retriever = self._init_rag_retriever()

        self.rollout_manager = RolloutManager(config, self.data_manager)

        # ★ 将 RAG 检索器注入 RolloutManager
        if self.rag_retriever is not None:
            self.rollout_manager.set_rag_retriever(self.rag_retriever)

        self.judge_llm          = self._create_judge_llm()
        self.experience_updater = ExperienceUpdater(config, self.judge_llm)

        # 经验池：{role: {exp_id: content}}
        # ★ v6: experiences 现在是 ScoredDict {role: {id: {content,wins,losses,...}}}
        self.experiences: Dict = {}

        # 目录
        self.output_dir = Path(config.output_dir)
        self.log_dir    = Path(config.log_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.temp_dir = self.output_dir / f"temp_{datetime.now().strftime('%y%m%d_%H%M%S')}"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────────────────────────────────────
    def _init_rag_retriever(self):
        """根据 config 中的 rag_dir 决定是否启用 RAG"""
        rag_dir = getattr(self.config, 'rag_dir', None)
        if not rag_dir:
            print("[TrainingFreeGRPO] RAG disabled (no rag_dir in config).")
            return None
        if not RAG_AVAILABLE:
            print("[TrainingFreeGRPO] RAG disabled (rag_retriever module not found).")
            return None

        top_k       = getattr(self.config, 'rag_top_k', 3)
        embed_model = getattr(self.config, 'embed_model', 'all-MiniLM-L6-v2')
        retriever = PlanRAGRetriever(
            persist_dir = rag_dir,
            embed_model = embed_model,
            top_k       = top_k,
            enabled     = True,
        )
        print(f"[TrainingFreeGRPO] RAG enabled. DB: {rag_dir}, top_k={top_k}, "
              f"existing entries: {retriever.count()}")
        return retriever

    def _create_judge_llm(self) -> ChatOpenAI:
        judge_config = self.config.judge_model or self.config.model
        return ChatOpenAI(
            model      = judge_config.model_name,
            api_key    = judge_config.api_key,
            base_url   = judge_config.base_url,
            temperature= judge_config.temperature,
            max_tokens = judge_config.max_tokens,
            timeout    = judge_config.timeout,
        )

    # ─────────────────────────────────────────────────────────────
    async def run(self) -> Path:
        print("=" * 80)
        print("Starting Multi-Agent Training-Free GRPO")
        print(f"  Epochs:     {self.config.practice.epochs}")
        print(f"  Batch size: {self.config.practice.batch_size}")
        print(f"  GRPO-N:     {self.config.practice.grpo_n}")
        print(f"  RAG:        {'enabled' if self.rag_retriever else 'disabled'}")
        print("=" * 80)

        try:
            for epoch in range(self.config.practice.epochs):
                print(f"\n{'='*80}")
                print(f"EPOCH {epoch + 1}/{self.config.practice.epochs}")
                print(f"{'='*80}")
                await self._run_epoch(epoch)
                self._save_checkpoint(epoch)

            enhanced_config_path = self._generate_enhanced_config()

            total_exp = sum(len(v) for v in self.experiences.values())
            rag_count = self.rag_retriever.count() if self.rag_retriever else 0
            print(f"\n✅ Training completed!")
            print(f"   Role experiences learned: {total_exp}")
            print(f"   RAG plans stored:         {rag_count}")

            return enhanced_config_path

        except Exception as e:
            print(f"Error during GRPO execution: {e}")
            raise
        finally:
            await self.rollout_manager.cleanup()

    async def _run_epoch(self, epoch: int):
        # ★ 实时更新设计：不在 epoch 开始注入经验，
        # 改为每个 batch 结束后立即注入（见 _run_batch 末尾）
        # 第一个 batch 用空经验开始，这是正常的冷启动行为
        self.data_manager.load_epoch_data(
            epoch,
            shuffle  = self.config.practice.shuffle_data,
            truncate = self.config.practice.rollout_data_truncate,
        )

        total_samples = len(self.data_manager.current_epoch_data)
        batch_size    = self.config.practice.batch_size * self.config.practice.grpo_n
        num_batches   = (total_samples + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            await self._run_batch(epoch, batch_idx)

    async def _run_batch(self, epoch: int, batch_idx: int):
        step      = epoch * 1000 + batch_idx
        use_cache = self._should_use_cache(step)

        # 1. Rollout
        rollouts = await self.rollout_manager.run_batch(
            batch_idx = batch_idx,
            temp_dir  = self.temp_dir,
            use_cache = use_cache,
        )
        if not rollouts:
            return

        stats = self.rollout_manager.compute_batch_statistics(rollouts)

        # 2. Verify
        verified_rollouts = await self._verify_rollouts(rollouts)

        # 3. Experience extraction
        new_experiences = await self.experience_updater.run(
            rollouts            = verified_rollouts,
            current_experiences = self.experiences,
            concurrency         = self.config.practice.rollout_concurrency,
        )
        self.experiences = new_experiences

        # ★ 4. RAG write-back（reward=1.0 的计划存入向量库）
        if self.rag_retriever is not None:
            successful_plans = self.experience_updater.extract_successful_plans(verified_rollouts)
            if successful_plans:
                stored = self.rag_retriever.add_batch(successful_plans)
                print(f"[RAG] Batch {batch_idx}: stored {stored} new plans "
                      f"(total: {self.rag_retriever.count()})")

        # 5. ★ 实时更新：把新经验立即注入到下个 batch 的 agent
        await self._flush_and_inject_experiences(batch_idx)

        # 6. Logging
        self._log_batch_results(epoch, batch_idx, stats, verified_rollouts)

    # ─────────────────────────────────────────────────────────────
    async def _flush_and_inject_experiences(self, batch_idx: int):
        """
        ★ 实时更新核心方法：每个 batch 结束后调用。
        1. 把当前经验立即写盘（enhanced_config.json），可随时观察进展
        2. 把新经验注入 rollout_manager，重建 agent 图，下个 batch 立即生效
        3. 打印经验增量摘要（哪些角色有新规则，分数分布）
        """
        # 1. flat dict 用于注入 agent 和写盘
        flat_exp = {}
        for role, rules in self.experiences.items():
            flat_exp[role] = {
                rid: (v["content"] if isinstance(v, dict) else v)
                for rid, v in rules.items()
            }

        n_total = sum(len(v) for v in flat_exp.values())

        # 2. 立即写盘（每个 batch 都更新 enhanced_config.json）
        if n_total > 0:
            self._generate_enhanced_config()   # 覆盖写入最新经验
            print(f"[Flush] Batch {batch_idx}: {n_total} rules → enhanced_config.json 已更新")

        # 3. 打印经验增量摘要
        self._print_experience_summary(batch_idx, flat_exp)

        # 4. 把新经验注入 rollout_manager，重建 LangGraph agent 图
        #    （只重建图，不重建 MCP client，几乎无开销）
        #    ★ Fix：使用 rollout_manager 自己存储的 self.llm（rollout 温度），
        #    不再传入 judge_llm（低温度），避免重建后多样性降低
        await self.rollout_manager.rebuild_agent_graph(
            role_experiences = flat_exp,
        )

    def _print_experience_summary(self, batch_idx: int, flat_exp: dict):
        """打印本 batch 后的经验池摘要，方便实时观察优化过程。"""
        n_total = sum(len(v) for v in flat_exp.values())
        if n_total == 0:
            print(f"[Experience] Batch {batch_idx}: 暂无规则（等待足够的失败对比样本）")
            return

        print(f"[Experience] Batch {batch_idx}: 共 {n_total} 条规则")
        for role in sorted(flat_exp.keys()):
            rules = flat_exp[role]
            if not rules:
                continue
            # 从 scored_experiences 里读分数信息（如果有）
            scored_role = (self.experiences or {}).get(role, {})
            scores = []
            for rid, entry in scored_role.items():
                if isinstance(entry, dict):
                    wins  = entry.get("wins", 0)
                    total = wins + entry.get("losses", 0)
                    score = wins/total if total > 0 else 0.5
                    scores.append(score)

            if scores:
                print(f"  {role}: {len(rules)} rules, "
                      f"avg_score={sum(scores)/len(scores):.3f} "
                      f"[{min(scores):.3f}~{max(scores):.3f}]")
            else:
                print(f"  {role}: {len(rules)} rules")

        # RAG 状态
        if self.rag_retriever:
            print(f"  RAG: {self.rag_retriever.count()} plans stored")

    # ─────────────────────────────────────────────────────────────
    async def _verify_rollouts(self, rollouts: list):
        semaphore = asyncio.Semaphore(self.config.practice.rollout_concurrency)

        async def verify_with_semaphore(sample):
            async with semaphore:
                try:
                    result = await verify_earth_science_answer(
                        sample     = sample,
                        judge_llm  = self.judge_llm,
                        timeout_score = 0.0,
                    )
                    sample.update(
                        stage     = "judged",
                        reward    = result["reward"],
                        reasoning = result["reasoning"],
                    )
                    return sample
                except Exception as e:
                    print(f"Error verifying {sample.question_id}: {e}")
                    sample.update(stage="judged", reward=0.0,
                                  reasoning=f"Verification Error: {e}")
                    return sample

        tasks    = [verify_with_semaphore(r) for r in rollouts]
        verified = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Verifying"):
            verified.append(await coro)

        correct = sum(1 for r in verified if r.reward >= 1.0)
        print(f"[Verify] Correct: {correct}/{len(verified)} "
              f"({100*correct/len(verified):.1f}%)")
        return verified

    def _should_use_cache(self, step: int) -> bool:
        if self.config.practice.restart_step is None:
            return True
        return step < self.config.practice.restart_step

    def _generate_enhanced_config(self) -> Path:
        """输出增强配置文件（包含 role_experiences 和 rag_dir）"""
        enhanced_config = {
            "exp_id":           f"{self.config.exp_id}_enhanced",
            "global_sys_prompt": self.rollout_manager.sys_prompt,
            "role_experiences": {
                role: {rid: (v["content"] if isinstance(v, dict) else v)
                       for rid, v in rules.items()}
                for role, rules in self.experiences.items()
            },
            "base_config":      str(self.config.langchain_config_path),
            # ★ 保存 RAG 目录路径，供推理阶段 langchain_ds_test.py 直接读取
            "rag_dir":          str(getattr(self.config, 'rag_dir', '') or ''),
        }

        config_path = self.output_dir / f"{self.config.exp_id}_enhanced_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(enhanced_config, f, indent=2, ensure_ascii=False)

        print(f"[GRPO] Enhanced config saved: {config_path}")
        return config_path

    def _save_checkpoint(self, epoch: int):
        checkpoint_dir = self.output_dir / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        checkpoint = {
            "epoch":       epoch,
            "experiences": {
                role: {rid: (v["content"] if isinstance(v, dict) else v)
                       for rid, v in rules.items()}
                for role, rules in self.experiences.items()
            },
            "scored_experiences": self.experiences,   # ★ v6: 带分数的完整版本
            "rag_count":   self.rag_retriever.count() if self.rag_retriever else 0,
            "timestamp":   datetime.now().isoformat(),
        }
        with open(checkpoint_dir / f"checkpoint_epoch_{epoch}.json", 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)

    def _log_batch_results(self, epoch, batch_idx, stats, rollouts):
        log_path  = self.log_dir / f"batch_log_epoch{epoch}.jsonl"
        total_exp = sum(len(v) for v in self.experiences.values())
        rag_count = self.rag_retriever.count() if self.rag_retriever else 0

        batch_log = {
            "epoch":            epoch,
            "batch_idx":        batch_idx,
            "stats":            stats,
            "total_experiences": total_exp,
            "rag_total_entries": rag_count,
            "samples_summary":  [
                {
                    "question_id": r.question_id,
                    "rollout_idx": r.rollout_idx,
                    "reward":      r.reward,
                    "response":    r.response[:200] if r.response else None,
                }
                for r in rollouts[:5]
            ],
            "timestamp": datetime.now().isoformat(),
        }
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(batch_log, ensure_ascii=False) + '\n')

        # 保存完整 rollout 记录
        rollouts_dir  = self.output_dir / "rollouts"
        rollouts_dir.mkdir(exist_ok=True)
        rollouts_path = rollouts_dir / f"rollouts_epoch{epoch}_batch{batch_idx}.json"
        rollouts_data = []
        for r in rollouts:
            rollouts_data.append({
                "question_id":    r.question_id,
                "rollout_idx":    r.rollout_idx,
                "question":       r.question,
                "response":       r.response,
                "reward":         r.reward,
                "correct_answer": r.correct_answer,
                "choices":        r.choices,
                # ★ 保存 global_plan，便于 RAG 冷启动导入
                "global_plan":    (r.metadata or {}).get("global_plan"),
                "trajectory":     r.trajectory if hasattr(r, 'trajectory') else None,
                "reasoning":      r.reasoning  if hasattr(r, 'reasoning')  else None,
                "timestamp":      datetime.now().isoformat(),
            })
        with open(rollouts_path, 'w', encoding='utf-8') as f:
            json.dump(rollouts_data, f, indent=2, ensure_ascii=False)