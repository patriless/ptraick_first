"""
Training-Free GRPO 配置类
==========================
所有训练和推理参数的唯一来源：training_free_grpo_mul/configs/deepseek_config.json
"""
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import json


@dataclass
class PracticeArguments:
    epochs:                    int   = 1
    batch_size:                int   = 10
    grpo_n:                    int   = 3
    rollout_concurrency:       int   = 1
    rollout_temperature:       float = 0.7
    task_timeout:              int   = 1200
    num_experiences_per_query: int   = 1
    given_ground_truth:        bool  = True
    do_eval:                   bool  = False
    eval_strategy:             str   = "epoch"
    eval_steps:                int   = 10
    eval_data_truncate:        Optional[int] = None
    shuffle_data:              bool  = True
    rollout_data_truncate:     Optional[int] = None
    restart_step:              Optional[int] = None
    agent_objective:           str   = (
        "Answer multiple-choice questions about Earth observation data analysis "
        "using geospatial tools. The final answer must be a single letter A/B/C/D."
    )
    learning_objective:        str   = ""


@dataclass
class ModelConfig:
    model_name:  str   = "deepseek-chat"
    api_key:     str   = ""
    base_url:    str   = "https://api.deepseek.com"
    temperature: float = 0.1
    max_tokens:  int   = 8192
    timeout:     int   = 120


@dataclass
class TrainingFreeGRPOConfig:
    exp_id: str = "earth_agent_practice_deepseek"

    practice:    PracticeArguments    = field(default_factory=PracticeArguments)
    model:       ModelConfig          = field(default_factory=ModelConfig)
    judge_model: Optional[ModelConfig] = None

    practice_dataset_path: str                 = "./benchmark/question.json"
    eval_dataset_path:     Optional[str]       = None
    question_ids:          Optional[List[str]] = None

    output_dir:    str = "./mul_training_free/training_free_results_deepseek"
    log_dir:       str = "./mul_training_free/training_free_logs_deepseek"
    verify_module: str = "earth_science"

    langchain_config_path: str  = "./agent/config_deepseek.json"
    use_autoplanning:      bool = False

    rag_dir:    Optional[str] = None
    rag_top_k:  int           = 3
    # embedding 模型：在线名称 或 本地路径（无网络时用本地路径）
    embed_model: str          = 'all-MiniLM-L6-v2'

    eval_questions:  int = 248
    eval_output_dir: str = "./evaluate_langchain"

    @property
    def enhanced_config_path(self) -> str:
        return f"{self.output_dir}/{self.exp_id}_enhanced_config.json"

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TrainingFreeGRPOConfig':
        d = dict(d)
        practice_dict    = d.pop('practice', {})
        model_dict       = d.pop('model', {})
        judge_model_dict = d.pop('judge_model', None)

        known_practice = {f for f in PracticeArguments.__dataclass_fields__}
        practice = PracticeArguments(**{k: v for k, v in practice_dict.items() if k in known_practice})

        known_model = {f for f in ModelConfig.__dataclass_fields__}
        model = ModelConfig(**{k: v for k, v in model_dict.items() if k in known_model})
        judge_model = (
            ModelConfig(**{k: v for k, v in judge_model_dict.items() if k in known_model})
            if judge_model_dict else None
        )

        known_cfg = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in d.items() if k in known_cfg}

        return cls(practice=practice, model=model, judge_model=judge_model, **filtered)

    @classmethod
    def from_json(cls, json_path: str) -> 'TrainingFreeGRPOConfig':
        with open(json_path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return cls.from_dict(d)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'exp_id':                 self.exp_id,
            'practice':               self.practice.__dict__,
            'model':                  self.model.__dict__,
            'judge_model':            self.judge_model.__dict__ if self.judge_model else None,
            'practice_dataset_path':  self.practice_dataset_path,
            'eval_dataset_path':      self.eval_dataset_path,
            'question_ids':           self.question_ids,
            'output_dir':             self.output_dir,
            'log_dir':                self.log_dir,
            'verify_module':          self.verify_module,
            'langchain_config_path':  self.langchain_config_path,
            'use_autoplanning':       self.use_autoplanning,
            'rag_dir':                self.rag_dir,
            'rag_top_k':              self.rag_top_k,
            'embed_model':            self.embed_model,
            'eval_questions':         self.eval_questions,
            'eval_output_dir':        self.eval_output_dir,
        }

    def save(self, json_path: str):
        from pathlib import Path
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=4, ensure_ascii=False)

    def print_summary(self):
        """打印配置摘要，显示实际会用的题目数（以 truncate/question_ids 为准）"""
        # 实际训练题目数：优先用 question_ids，其次用 truncate，最后用全量
        if self.question_ids:
            actual_q = f"{len(self.question_ids)} 道（指定 ID）"
        elif self.practice.rollout_data_truncate:
            actual_q = f"{self.practice.rollout_data_truncate} 道（truncate）"
        else:
            actual_q = "全部 248 道"

        # 实际 batch 数
        actual_count = (
            len(self.question_ids) if self.question_ids
            else (self.practice.rollout_data_truncate or 248)
        )
        # 每 batch 实际包含多少道题（不超过 batch_size）
        effective_batch = min(self.practice.batch_size, actual_count)
        num_batches = -(-actual_count // self.practice.batch_size)  # ceil division

        print(f"  exp_id:         {self.exp_id}")
        print(f"  dataset:        {self.practice_dataset_path}")
        print(f"  questions:      {actual_q}")
        print(f"  mode:           {'AP' if self.use_autoplanning else 'IF'}")
        print(f"  epochs:         {self.practice.epochs}")
        print(f"  batch_size:     {self.practice.batch_size}  →  实际 {num_batches} 个 batch，每 batch 最多 {effective_batch} 道题")
        print(f"  grpo_n:         {self.practice.grpo_n}  →  每道题跑 {self.practice.grpo_n} 次 rollout")
        print(f"  总 rollouts:    {actual_count} × {self.practice.grpo_n} = {actual_count * self.practice.grpo_n} 次")
        print(f"  temperature:    {self.practice.rollout_temperature}")
        print(f"  concurrency:    {self.practice.rollout_concurrency}  ⚠️ MCP为stdio单进程，建议保持=1")
        print(f"  timeout:        {self.practice.task_timeout}s")
        print(f"  output_dir:     {self.output_dir}")
        print(f"  rag:            {self.rag_dir or 'disabled'}")
        print(f"  eval_questions: {self.eval_questions}")
        print(f"  enhanced →      {self.enhanced_config_path}")