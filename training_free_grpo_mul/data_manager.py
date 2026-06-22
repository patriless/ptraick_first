"""
Data Manager for Training-Free GRPO
=====================================
变更记录：
  v2 - 修复 ap_index 判断逻辑：evaluation[0] 实为 Instruction Following，
       evaluation[1] 实为 Autonomous Planning，原代码判断方向有误
"""
import json
import random
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass, asdict


@dataclass
class EarthAgentSample:
    """Single evaluation sample for Earth-Agent"""
    question_id:   str
    question:      str
    data_path:     str
    choices:       Optional[List[str]]  = None
    correct_answer: Optional[str]       = None

    stage:      str              = "init"   # init → rollout → judged
    trajectory: Optional[List[Dict]] = None
    response:   Optional[str]    = None

    reward:    float          = 0.0
    reasoning: Optional[str] = None

    epoch:       int = 0
    batch_idx:   int = 0
    rollout_idx: int = 0

    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EarthAgentSample':
        return cls(**data)

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)


class DataManager:
    """Manages Earth-Agent dataset for Training-Free GRPO"""

    def __init__(self, config):
        self.config = config
        self.practice_dataset_path = Path(config.practice_dataset_path)
        self.eval_dataset_path = (
            Path(config.eval_dataset_path) if config.eval_dataset_path else None
        )

        self.practice_data = self._load_dataset(
            self.practice_dataset_path, config.question_ids
        )
        self.eval_data = (
            self._load_dataset(self.eval_dataset_path, None)
            if self.eval_dataset_path else []
        )

        self.current_epoch_data: List[EarthAgentSample] = []
        self.current_epoch: int = -1

    def _load_dataset(
        self,
        dataset_path: Path,
        question_ids: Optional[List[str]] = None
    ) -> List[Dict]:
        """
        加载 question.json。

        question.json 结构说明（实测）：
          evaluation[0].type = "Instruction Following"
          evaluation[1].type = "Autonomous Planning"

        ★ 修复：原代码用 evaluation[0].type == 'autonomous planning' 来找 AP，
          但实际 evaluation[0] 是 IF，所以 ap_index 永远算错。
          现在改为：直接按 type 字段遍历查找，不假设顺序。
        """
        if not dataset_path or not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        with open(dataset_path, 'r', encoding='utf-8') as f:
            full_data = json.load(f)

        dataset = []
        for qid, question_info in full_data.items():
            if question_ids and qid not in question_ids:
                continue

            evaluations = question_info.get('evaluation', [])
            if not evaluations:
                continue

            # ★ 按 type 字段精确查找，不依赖顺序
            if_eval  = next((e for e in evaluations
                             if e.get('type', '').lower() == 'instruction following'), None)
            ap_eval  = next((e for e in evaluations
                             if e.get('type', '').lower() == 'autonomous planning'), None)

            # 根据配置选择题目文本
            target_eval = ap_eval if self.config.use_autoplanning else if_eval
            fallback    = if_eval if self.config.use_autoplanning else ap_eval

            if target_eval is None:
                target_eval = fallback
            if target_eval is None:
                continue

            data_path = target_eval.get('data') or (fallback.get('data') if fallback else None)
            if data_path is None:
                continue

            question_text  = target_eval.get('question', '')
            gt_answer_obj  = target_eval.get('gt_answer', {})
            correct_answer = (
                gt_answer_obj.get('whitelist')
                if isinstance(gt_answer_obj, dict) else None
            )

            dataset.append({
                'question_id':   qid,
                'question':      question_text,
                'data_path':     data_path,
                'choices':       question_info.get('choices', None),
                'correct_answer': correct_answer,
            })

        print(f"[DataManager] Loaded {len(dataset)} questions from {dataset_path}")
        return dataset

    def load_epoch_data(
        self,
        epoch:    int,
        shuffle:  bool = True,
        truncate: Optional[int] = None
    ) -> List[EarthAgentSample]:
        if self.current_epoch == epoch and self.current_epoch_data:
            return self.current_epoch_data

        # ★ Fix：先打乱全集，再截断，保证 truncate 样本能代表全量数据分布
        # 原逻辑先截断再打乱，导致 --truncate 10 永远取前10道题（最简单的），
        # 调试时完全看不到经验提取效果
        if shuffle:
            dataset = random.sample(self.practice_data, len(self.practice_data))
        else:
            dataset = list(self.practice_data)
        if truncate:
            dataset = dataset[:truncate]

        grpo_n  = self.config.practice.grpo_n
        samples = []
        for data_item in dataset:
            for rollout_idx in range(grpo_n):
                samples.append(EarthAgentSample(
                    question_id    = data_item['question_id'],
                    question       = data_item['question'],
                    data_path      = data_item['data_path'],
                    choices        = data_item['choices'],
                    correct_answer = data_item['correct_answer'],
                    epoch          = epoch,
                    rollout_idx    = rollout_idx,
                    metadata       = {'original_data': data_item},
                ))

        self.current_epoch      = epoch
        self.current_epoch_data = samples
        print(f"[DataManager] Epoch {epoch}: {len(dataset)} questions × {grpo_n} rollouts "
              f"= {len(samples)} samples")
        return samples

    def get_batch_samples(
        self,
        epoch:      int,
        batch_idx:  Optional[int] = None,
        stage:      Optional[str] = None,
        batch_size: int = 10,
    ) -> List[EarthAgentSample]:
        if self.current_epoch != epoch:
            self.load_epoch_data(epoch)

        samples = self.current_epoch_data

        if batch_idx is not None:
            start = batch_idx * batch_size * self.config.practice.grpo_n
            end   = start    + batch_size  * self.config.practice.grpo_n
            samples = samples[start:end]

        if stage is not None:
            samples = [s for s in samples if s.stage == stage]

        return samples

    def update_sample(self, sample: EarthAgentSample):
        for i, s in enumerate(self.current_epoch_data):
            if (s.question_id == sample.question_id
                    and s.epoch       == sample.epoch
                    and s.rollout_idx == sample.rollout_idx):
                self.current_epoch_data[i] = sample
                return
        self.current_epoch_data.append(sample)

    def save_checkpoint(self, checkpoint_path: Path):
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        checkpoint_data = {
            'current_epoch': self.current_epoch,
            'samples':       [s.to_dict() for s in self.current_epoch_data],
        }
        with open(checkpoint_path / f"epoch_{self.current_epoch}.json",
                  'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2, ensure_ascii=False)

    def load_checkpoint(self, checkpoint_path: Path, epoch: int) -> bool:
        checkpoint_file = checkpoint_path / f"epoch_{epoch}.json"
        if not checkpoint_file.exists():
            return False
        with open(checkpoint_file, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        self.current_epoch      = checkpoint_data['current_epoch']
        self.current_epoch_data = [
            EarthAgentSample.from_dict(s) for s in checkpoint_data['samples']
        ]
        print(f"[DataManager] Loaded checkpoint for epoch {epoch}")
        return True