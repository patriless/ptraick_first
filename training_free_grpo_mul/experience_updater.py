"""
Experience Updater for Training-Free GRPO (Multi-Agent Version)
===============================================================
变更记录：
  v2 - GROUP_ADVANTAGE 差异化提取策略
  v3 - 规则膨胀控制（prompt 约束 + 预清洗 + 硬截断）
  v4 - 引入 RuleEntry/RulePool + credit assignment + score-based trim
  v5 - 修复 v4 的多个逻辑缺陷：

     缺陷 1【冷启动为 0】
       原：score = raw * stability，新规则 wins=losses=0 → score=0，
           与最差规则相同，第一次 trim 必死。
       修：改用 Wilson score lower bound（z=1.0）：
           无观测时返回先验 0.5，有观测后向真实质量收敛。

     缺陷 2【credit assignment 逻辑倒置】
       原：失败rollout + 命中率<0.3 → losses++（未遵循规则=惩罚）
           失败rollout + 命中率>=0.5 → 不计（遵循了但仍失败=未惩罚）
       修：成功rollout + 命中率>=0.5 → wins++   ✓（遵循且成功）
           失败rollout + 命中率>=0.5 → losses++（遵循但仍失败，规则无效）
           其余情况 → 不计（无法区分"没遵循"和"不相关"）

     缺陷 3【关键词噪声过高】
       原：提取所有 len>=4 的词，'asks','analysis','directly' 等通用词
           在几乎所有轨迹里都存在，导致 wins 虚增。
       修：只保留专有名词——工具名前缀（index_/raster_/analysis_/dataops_/
           perception_/common_）、专家名、动作关键词（compute/calculate/
           estimate/batch/threshold），过滤通用词。

     缺陷 4【support 计数不更新】
       原：support 只在 BATCH_MERGE UPDATE（merge_from）时累加，
           credit assignment 阶段不更新，跨 batch 验证次数丢失。
       修：每次 credit assignment 结束后，对所有参与评估的规则 support+1。

     缺陷 5【trim 误删新好规则】
       原：Step1 主动淘汰 score<0.2 且 support>=2 的规则，
           但 support 计数不准（缺陷4），导致好规则被误删。
       修：Step1 改为"score<0.2 且已经历足够观测（wins+losses>=3）"，
           确保有足够证据才主动淘汰。

  v6 - 修复跨 batch wins/losses/support 丢失问题：

     缺陷 6【统计量跨 batch 全部归零】
       原：run() 用 RulePool.from_flat_dict() 加载 current_experiences，
           该方法把 Dict[str,Dict[str,str]] 当纯字符串处理，
           所有规则的 wins/losses/support 重置为 0，
           导致 Wilson score 的历史积累在每个 batch 开始时完全丢失。
           同时 run() 返回 pool.to_flat_dict()（纯字符串），
           TrainingFreeGRPO.experiences 也只存纯字符串，信息在保存时就已丢弃。
       修：① run() 改为接收/返回 ScoredDict（Dict[str,Dict[str,dict]]）
           ② 加载时用 from_scored_dict()，保留全部统计量
           ③ 返回时用 to_scored_dict()，持久化全部统计量
           ④ TrainingFreeGRPO.experiences 同步改为存 ScoredDict
           ⑤ RolloutManager 注入经验前调用 pool.to_flat_dict() 转为纯文本

     缺陷 7【_trim_by_score 日志误导】
       原：Step2 打印的 len(rules) 是 Step1 执行后的值（非 Step1 前的原始数量），
           导致日志显示 "X -> Y" 的 X 与实际不符。
       修：在 Step1 前先记录原始规则数，日志改为打印正确的 before/after。
"""
import asyncio
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
from tqdm.asyncio import tqdm
from langchain_openai import ChatOpenAI


# =========================================================
# 全局常量
# =========================================================
VALID_EXPERTS: set = {
    "supervisor", "data_ops", "geophysics",
    "raster_stats", "time_spatial_analyst", "perception",
}

MAX_RULES_PER_ROLE: Dict[str, int] = {
    "supervisor":           20,
    "geophysics":           14,
    "raster_stats":         12,
    "time_spatial_analyst": 10,
    "data_ops":             8,
    "perception":           6,
}

MAX_RULE_WORDS = 120          # 单条规则最大词数
MIN_OBSERVATIONS = 3          # 主动淘汰前至少需要的观测次数（wins+losses）
WILSON_Z = 1.0                # Wilson score 置信度参数（z=1→84%置信度）
SCORE_PRUNE_THRESHOLD = 0.2   # 低于此分且观测充足 → 主动淘汰


# =========================================================
# Wilson score lower bound（替换原来的 raw*stability）
# =========================================================
def wilson_lower(wins: int, total: int, z: float = WILSON_Z) -> float:
    """
    Wilson score interval 下界，用作规则质量分。
    性质：
      - total=0（无观测）→ 返回 0.5（乐观先验，解决冷启动问题）
      - 观测越多，分数越向真实质量收敛
      - 全失败 → 趋近 0，全成功 → 趋近 1
    """
    if total == 0:
        return 0.5
    p_hat = wins / total
    denom  = 1 + z * z / total
    centre = (p_hat + z * z / (2 * total)) / denom
    margin = (z * math.sqrt(p_hat * (1 - p_hat) / total
                            + z * z / (4 * total * total))) / denom
    return max(0.0, centre - margin)


# =========================================================
# RuleEntry
# =========================================================
@dataclass
class RuleEntry:
    content:  str
    wins:     int = 0
    losses:   int = 0
    support:  int = 0    # 参与过 credit assignment 的 batch 数
    added_at: int = 0

    @property
    def total(self) -> int:
        return self.wins + self.losses

    @property
    def score(self) -> float:
        """Wilson score lower bound，无观测时返回 0.5。"""
        return wilson_lower(self.wins, self.total)

    def merge_from(self, other: "RuleEntry") -> None:
        """BATCH_MERGE UPDATE 时合并统计量，content 取新版本。"""
        self.content = other.content
        self.wins    += other.wins
        self.losses  += other.losses
        self.support += other.support

    def to_str(self) -> str:
        return self.content

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RuleEntry":
        return cls(
            content  = d.get("content", ""),
            wins     = d.get("wins",     0),
            losses   = d.get("losses",   0),
            support  = d.get("support",  0),
            added_at = d.get("added_at", 0),
        )

    @classmethod
    def from_str(cls, s: str, added_at: int = 0) -> "RuleEntry":
        return cls(content=s, added_at=added_at)


# =========================================================
# RulePool
# =========================================================
class RulePool:
    def __init__(self):
        self._data: Dict[str, Dict[str, RuleEntry]] = {}

    @classmethod
    def from_flat_dict(cls, flat: Dict[str, Dict[str, str]],
                       batch_idx: int = 0) -> "RulePool":
        pool = cls()
        for role, rules in flat.items():
            pool._data[role] = {
                rid: RuleEntry.from_str(content, added_at=batch_idx)
                for rid, content in rules.items()
            }
        return pool

    @classmethod
    def from_scored_dict(cls, scored: Dict[str, Dict[str, dict]]) -> "RulePool":
        pool = cls()
        for role, rules in scored.items():
            pool._data[role] = {
                rid: RuleEntry.from_dict(entry)
                for rid, entry in rules.items()
            }
        return pool

    def to_flat_dict(self) -> Dict[str, Dict[str, str]]:
        return {
            role: {rid: e.to_str() for rid, e in rules.items()}
            for role, rules in self._data.items()
        }

    def to_scored_dict(self) -> Dict[str, Dict[str, dict]]:
        return {
            role: {rid: e.to_dict() for rid, e in rules.items()}
            for role, rules in self._data.items()
        }

    def roles(self) -> List[str]:
        return list(self._data.keys())

    def get_rules(self, role: str) -> Dict[str, RuleEntry]:
        return self._data.get(role, {})

    def add(self, role: str, content: str, batch_idx: int) -> str:
        if role not in self._data:
            self._data[role] = {}
        max_id = max((int(k) for k in self._data[role]), default=-1) + 1
        rid = str(max_id)
        self._data[role][rid] = RuleEntry(content=content, added_at=batch_idx)
        return rid

    def update(self, role: str, rid: str, new_entry: RuleEntry) -> bool:
        if role in self._data and rid in self._data[role]:
            self._data[role][rid].merge_from(new_entry)
            return True
        return False

    def delete(self, role: str, rid: str) -> bool:
        if role in self._data and rid in self._data[role]:
            del self._data[role][rid]
            return True
        return False

    def update_credit(self, role: str, rid: str, win: bool) -> None:
        if role in self._data and rid in self._data[role]:
            if win:
                self._data[role][rid].wins   += 1
            else:
                self._data[role][rid].losses += 1

    def increment_support(self, role: str, rid: str) -> None:
        """每个 batch credit assignment 结束时调用，记录参与验证的次数。"""
        if role in self._data and rid in self._data[role]:
            self._data[role][rid].support += 1

    def count(self, role: str = None) -> int:
        if role:
            return len(self._data.get(role, {}))
        return sum(len(v) for v in self._data.values())

    def summary(self) -> str:
        lines = []
        for role in sorted(self._data):
            rules = self._data[role]
            if not rules:
                continue
            scores = [e.score for e in rules.values()]
            avg_s  = sum(scores) / len(scores)
            limit  = MAX_RULES_PER_ROLE.get(role, "?")
            lines.append(
                f"  {role}: {len(rules)} rules (limit={limit}, "
                f"avg_score={avg_s:.3f}, "
                f"range=[{min(scores):.3f}, {max(scores):.3f}])"
            )
        return "\n".join(lines)


# =========================================================
# 关键词提取（v5：只保留专有名词，过滤通用词）
# =========================================================
# 工具名前缀（这些是最可靠的"规则被遵循"信号）
_TOOL_PREFIXES = (
    "index_", "raster_", "analysis_", "dataops_",
    "perception_", "common_", "statistics_",
)

# 专家名（直接匹配）
_EXPERT_NAMES = VALID_EXPERTS

# 领域动作词（区分度高的动词/名词）
_DOMAIN_VERBS = {
    "compute", "calculate", "estimate", "retrieve", "batch",
    "threshold", "segment", "detect", "classify", "invert",
    "ndvi", "ndwi", "ndsi", "ndti", "tvdi", "lst", "pwv",
    "ati", "nbr", "evi", "fvc",  # 常用遥感指数缩写
    "transfer", "route", "dispatch",
}

def _extract_keywords(rule_text: str) -> List[str]:
    """
    从规则文本提取高区分度关键词：
      1. 工具名（含前缀的下划线词，如 index_compute_tvdi）
      2. 专家名（supervisor / geophysics / ...）
      3. 领域动作词（compute / threshold / ndvi / ...）
    排除所有通用词，避免 wins 虚增。
    """
    text_lower = rule_text.lower()
    keywords = set()

    # 1. 工具名：含下划线且以已知前缀开头
    tool_tokens = re.findall(r'[a-z][a-z0-9_]+', text_lower)
    for tok in tool_tokens:
        if any(tok.startswith(p) for p in _TOOL_PREFIXES) and len(tok) > 6:
            keywords.add(tok)

    # 2. 专家名
    for expert in _EXPERT_NAMES:
        if expert in text_lower:
            keywords.add(expert)

    # 3. 领域动作词
    words = re.findall(r'[a-z]+', text_lower)
    for w in words:
        if w in _DOMAIN_VERBS:
            keywords.add(w)

    return list(keywords)


def _trajectory_to_text(trajectory: List[Dict]) -> str:
    """把轨迹压平为小写字符串，供关键词匹配。"""
    parts = []
    for msg in trajectory:
        if msg.get("type") == "assistant":
            parts.append(msg.get("role", ""))
            for block in msg.get("content", []):
                parts.append(block.get("text", ""))
                if block.get("type") == "tool_use":
                    parts.append(block.get("name", ""))
        elif msg.get("type") == "tool_result":
            parts.append(msg.get("name", ""))
    return " ".join(parts).lower()


def _keyword_match_ratio(keywords: List[str], text: str) -> float:
    if not keywords:
        return 0.0
    return sum(1 for kw in keywords if kw in text) / len(keywords)


# =========================================================
# ExperienceUpdater
# =========================================================
class ExperienceUpdater:
    """
    Pipeline（v5）：
      Stage 1 — 单条 rollout 总结
      Stage 2 — 组间优势分析（提取原始规则）
      Pre-filter — 清洗非法/过具体规则
      Stage 3 — LLM BATCH_MERGE（去重、合并、矛盾解决）
      Stage 4 — Credit assignment（v5 修正逻辑）
      Stage 5 — Score-based trim（Wilson score）
    """

    def __init__(self, config, judge_llm: ChatOpenAI):
        self.config     = config
        self.llm        = judge_llm
        self.prompts    = self._load_prompts()
        self._batch_idx = 0

    # ── Prompts ───────────────────────────────────────────
    def _load_prompts(self) -> Dict[str, str]:
        ve = ", ".join(sorted(VALID_EXPERTS))
        return {

"SINGLE_ROLLOUT_SUMMARY": f"""You are analyzing a Multi-Agent Earth observation trajectory.
Team roles ONLY: {ve}.

Evaluate each role on:
1. supervisor: Did it route to the correct expert sequence for this question type?
2. geophysics: Did it use the right index_* tool chain? Did it process ALL required dates/files?
3. raster_stats: Did it pick the right raster_*/statistics_* tool? Did it avoid shape mismatch errors?
4. time_spatial_analyst: Did it use the right analysis_* tool for the question phrasing?
   (linear trend->analysis_compute_linear_trend, Mann-Kendall->analysis_mann_kendall_test,
    spike count->analysis_count_spikes)
5. data_ops: Did it discover and preprocess ALL files before transferring?
6. All experts: Did they avoid computation loops? Did they transfer correctly?

Input:
- Agent Objective: {{agent_objective}}
- Question: {{question}}
- Ground Truth Answer: {{answer}}
- Trajectory:
{{trajectory}}

Write a concise summary (<=200 words) covering:
- FAILURE TYPE (choose one): routing_error / wrong_tool / incomplete_processing / computation_overflow / shape_mismatch / answer_selection_error
- Which role caused the failure and why
- What the successful attempt did differently (if any)
Do NOT mention specific place names, dates, or numeric values.""",

"GROUP_ADVANTAGE": f"""Extract generalizable rules from Multi-Agent Earth observation attempts.

VALID EXPERT NAMES (use ONLY these):
{ve}

STRICT CONSTRAINTS:
1. GENERALIZABILITY: Rules must apply to many questions.
   FORBIDDEN: specific places, dates, years, specific filenames.
   GOOD: "data_ops must process ALL dates before transferring to geophysics."
   BAD:  "For Somerville Lake in 2018, process all dates."

2. QUANTITY PER COMPARISON (hard cap):
   supervisor: <=3 rules
   geophysics: <=2 rules
   time_spatial_analyst: <=2 rules
   raster_stats: <=2 rules
   data_ops: <=2 rules  (extract even from a single failed attempt)
   perception: <=1 rule

3. CONCISENESS: Each rule <=60 words.

4. EXPERT NAMES: Only from valid list. NEVER: index_calculator, raster_ops, gis_ops, etc.

5. SELF-CONSISTENCY: Drop contradicting rules, keep only the stronger one.

ROLE FOCUS (extract rules for ALL relevant failure types):
supervisor:
  - routing keyword → expert sequence
  - when to re-route after a TRANSFER back from expert

geophysics:
  - tool-chain ordering (which index_* tool before which)
  - MUST process ALL dates/files, not just a sample

time_spatial_analyst:
  - question phrasing → correct analysis_* tool
  - when to request missing time-series data before running analysis

raster_stats:
  - which raster_*/statistics_* tool for which statistic type
  - how to handle shape mismatch errors (use alignment tool first)
  - when computation loop is too long, what to do

data_ops:
  - MUST discover and preprocess ALL files before transferring
  - cloud masking must cover all dates, not just demonstrate on 2 dates
  - batch processing order when multiple dates are involved

perception:
  - model failure fallback strategy

OUTPUT FORMAT (strict JSON array only):
[
  {{"role": "supervisor", "content": "Rule <=60 words"}},
  {{"role": "data_ops", "content": "Rule <=60 words"}}
]

Attempts:
{{trajectories}}

Your JSON output:""",

"BATCH_MERGE": f"""Merge new experiences into the knowledge base.
Rules carry quality scores (Wilson score lower bound) — use scores when pruning.

VALID EXPERT NAMES: {ve}

HARD RULE COUNT LIMITS:
supervisor: {MAX_RULES_PER_ROLE['supervisor']}, geophysics: {MAX_RULES_PER_ROLE['geophysics']},
raster_stats: {MAX_RULES_PER_ROLE['raster_stats']}, time_spatial_analyst: {MAX_RULES_PER_ROLE['time_spatial_analyst']},
data_ops: {MAX_RULES_PER_ROLE['data_ops']}, perception: {MAX_RULES_PER_ROLE['perception']}

MERGE STRATEGY:
1. DEDUP: Same meaning as existing -> UPDATE (refine wording). Never ADD duplicate.
2. CONFLICT: Contradicts existing -> DELETE old, ADD new.
3. ADD: Genuinely new AND role below limit -> ADD.
4. PRUNE: Role at limit -> DELETE rule with LOWEST score. Ties -> DELETE lower support.

OUTPUT FORMAT:
[
  {{"operation": "ADD",    "role": "supervisor",  "id": null, "content": "New rule <=60 words"}},
  {{"operation": "UPDATE", "role": "geophysics",  "id": "2",  "content": "Refined rule"}},
  {{"operation": "DELETE", "role": "raster_stats","id": "0",  "content": null}}
]

Current pool (with score and support for pruning decisions):
{{existing_experiences}}

Proposed new rules:
{{proposed_updates}}

Your JSON output:""",
        }

    # ── 主流程 ────────────────────────────────────────────
    async def run(
        self,
        rollouts:            List,
        current_experiences: Dict[str, Dict[str, dict]],   # ★ v6: ScoredDict
        concurrency:         int,
    ) -> Dict[str, Dict[str, dict]]:                        # ★ v6: ScoredDict

        self._batch_idx += 1

        # ★ v6: from_scored_dict 保留 wins/losses/support 历史统计量
        if current_experiences:
            pool = RulePool.from_scored_dict(current_experiences)
        else:
            pool = RulePool()

        print("\n=== Stage 1: Single Rollout Summary ===")
        summarized = await self._summarize_rollouts(rollouts, concurrency)

        print("\n=== Stage 2: Group Advantage Analysis ===")
        raw_exp = await self._group_advantage(summarized, concurrency)

        print("\n=== Pre-filter: Validate & clean ===")
        new_exp = self._validate_and_filter_raw_experiences(raw_exp)

        print("\n=== Stage 3: LLM Batch Merge ===")
        pool = await self._llm_merge(pool, new_exp)

        print("\n=== Stage 4: Credit Assignment (v5) ===")
        pool = self._score_rules_against_rollouts(pool, rollouts)

        print("\n=== Stage 5: Score-based Trim (Wilson) ===")
        pool = self._trim_by_score(pool)

        print("\n[Pool summary]")
        print(pool.summary())

        # ★ v6: to_scored_dict 持久化全部统计量，供下个 batch 恢复
        return pool.to_scored_dict()

    # ── Stage 1 ───────────────────────────────────────────
    async def _summarize_rollouts(
        self, rollouts: List, concurrency: int
    ) -> Dict[str, List[Dict]]:

        q2r: Dict = defaultdict(list)
        for r in rollouts:
            if r.trajectory and len(r.trajectory) > 0:
                q2r[r.question_id].append(r)

        # ★ Fix(问题3): 原来过滤掉 sum(reward)==0 的 question，会丢弃"全部失败" batch
        # 的学习信号。纯失败的轨迹同样包含"做错了什么"的负向信号，GROUP_ADVANTAGE
        # prompt 本身支持处理全失败对比，因此不应过滤。
        filtered = []
        for qid, group in q2r.items():
            filtered.extend(group)

        if not filtered:
            print("No valid rollouts (all rewards=0).")
            return {}

        sem = asyncio.Semaphore(concurrency)

        async def summarize_one(rollout):
            async with sem:
                try:
                    # ★ Fix v2：用手动字符串替换代替 .format()
                    # .format() 会把 LLM 输出/题目/轨迹里的 {xxx} 当占位符 → KeyError
                    # 手动替换只替换已知占位符，对其他花括号完全无感
                    traj_str = json.dumps(rollout.trajectory, indent=2, ensure_ascii=False)
                    prompt = (
                        self.prompts["SINGLE_ROLLOUT_SUMMARY"]
                        .replace("{agent_objective}", self.config.practice.agent_objective)
                        .replace("{question}",        rollout.question)
                        .replace("{answer}",          rollout.correct_answer or "Unknown")
                        .replace("{trajectory}",      traj_str)
                    )
                    res = await self.llm.ainvoke(prompt)
                    return {"question_id": rollout.question_id,
                            "reward": rollout.reward, "summary": res.content}
                except Exception as e:
                    print(f"[Summarize] Warning Q{rollout.question_id}: {e}")
                    return None

        tasks = [summarize_one(r) for r in filtered]
        results = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks),
                         desc="Summarizing"):
            res = await coro
            if res:
                results.append(res)

        q2s: Dict = defaultdict(list)
        for res in results:
            q2s[res["question_id"]].append(res)
        return q2s

    # ── Stage 2 ───────────────────────────────────────────
    async def _group_advantage(
        self,
        q2s: Dict[str, List[Dict]],
        concurrency: int,
    ) -> List[Dict]:

        if not q2s:
            return []

        sem = asyncio.Semaphore(concurrency)

        async def extract_one(qid, summaries):
            async with sem:
                try:
                    # ★ Fix(问题5): 原来 pos/neg 各只取1条，浪费 grpo_n>2 的对比信息。
                    # 现在各取最多2条，给 LLM 更丰富的对比素材提取更多规则。
                    pos  = [s for s in summaries if s["reward"] >= 1.0][:2]
                    neg  = [s for s in summaries if s["reward"] <  1.0][:2]
                    sel  = pos + neg or summaries[:2]
                    # ★ Fix v2：用手动字符串替换，彻底避免花括号歧义
                    text = "\n\n".join([
                        f"Attempt {i+1} (Reward: {s['reward']:.2f}):\n{s['summary']}"
                        for i, s in enumerate(sel)
                    ])
                    prompt = self.prompts["GROUP_ADVANTAGE"].replace("{trajectories}", text)
                    res    = await self.llm.ainvoke(prompt)
                    m      = re.search(r"\[\s*\{.*?\}\s*\]", res.content, re.DOTALL)
                    return json.loads(m.group(0)) if m else []
                except Exception as e:
                    print(f"[GroupAdv] Error QID={qid}: {e}")
                    return []

        tasks   = [extract_one(qid, s) for qid, s in q2s.items()]
        all_exp = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks),
                         desc="Extracting"):
            exps = await coro
            if isinstance(exps, list):
                all_exp.extend(exps)

        rc: Dict = defaultdict(int)
        for exp in all_exp:
            rc[exp.get("role", "?")] += 1
        print(f"[GroupAdv] Raw by role: {dict(rc)}")
        return all_exp

    # ── Pre-filter ────────────────────────────────────────
    def _validate_and_filter_raw_experiences(
        self, raw: List[Dict]
    ) -> List[Dict]:

        specific_re = re.compile(
            r"\b(19|20)\d{2}\b"
            r"|January|February|March|April|May|June"
            r"|July|August|September|October|November|December"
            r"|\d+\.\d+[°]?[EWNS]",
            re.IGNORECASE,
        )

        valid, dropped = [], []
        for exp in raw:
            role    = (exp.get("role") or "").lower().strip()
            content = (exp.get("content") or "").strip()

            if role not in VALID_EXPERTS:
                dropped.append((role, content[:50], "invalid role"))
                continue
            wc = len(content.split())
            if wc > MAX_RULE_WORDS:
                dropped.append((role, content[:50], f"too long ({wc}w)"))
                continue
            if specific_re.search(content):
                dropped.append((role, content[:50], "too specific"))
                continue
            valid.append(exp)

        if dropped:
            print(f"[PreFilter] Dropped {len(dropped)}/{len(raw)}")
            for r, s, reason in dropped[:5]:
                print(f"  [{r}] ({reason}) {s}...")

        rc: Dict = defaultdict(int)
        for exp in valid:
            rc[exp.get("role", "?")] += 1
        print(f"[PreFilter] Valid by role: {dict(rc)}")
        return valid

    # ── Stage 3: LLM merge ───────────────────────────────
    async def _llm_merge(
        self, pool: RulePool, new_experiences: List[Dict]
    ) -> RulePool:

        if not new_experiences:
            print("No new experiences; pool unchanged.")
            return pool

        try:
            existing_with_score: Dict = {}
            for role in pool.roles():
                existing_with_score[role] = {
                    rid: {
                        "content": e.content,
                        "score":   round(e.score, 3),
                        "support": e.support,
                        "obs":     e.total,   # wins+losses，供 LLM 判断可信度
                    }
                    for rid, e in pool.get_rules(role).items()
                }

            # ★ Fix v2：手动替换，避免 JSON 内容里的花括号被 .format() 误解析
            prompt = (
                self.prompts["BATCH_MERGE"]
                .replace("{existing_experiences}",
                         json.dumps(existing_with_score, indent=2, ensure_ascii=False))
                .replace("{proposed_updates}",
                         json.dumps(new_experiences, indent=2, ensure_ascii=False))
            )
            response = await self.llm.ainvoke(prompt)

            m = re.search(r"\[\s*\{.*?\}\s*\]", response.content, re.DOTALL)
            if m:
                ops = json.loads(m.group(0))
            else:
                print("[BatchMerge] Parse error; fallback ADD-only.")
                ops = [{"operation": "ADD", "role": e.get("role", ""),
                        "id": None, "content": e.get("content", "")}
                       for e in new_experiences]

            added = updated = deleted = skipped = 0
            for op in ops:
                op_type = (op.get("operation") or "ADD").upper()
                role    = (op.get("role") or "").lower().strip()
                content = (op.get("content") or "").strip()
                eid     = str(op.get("id")) if op.get("id") is not None else None

                if role not in VALID_EXPERTS:
                    skipped += 1
                    continue

                if op_type == "ADD" and content:
                    pool.add(role, content, self._batch_idx)
                    added += 1
                elif op_type == "UPDATE" and eid and content:
                    new_entry = RuleEntry(content=content, added_at=self._batch_idx)
                    if pool.update(role, eid, new_entry):
                        updated += 1
                elif op_type == "DELETE" and eid:
                    if pool.delete(role, eid):
                        deleted += 1

            print(f"[BatchMerge] ADD={added}, UPDATE={updated}, "
                  f"DELETE={deleted}, skipped={skipped}")
            for role in sorted(pool.roles()):
                limit = MAX_RULES_PER_ROLE.get(role, "?")
                n     = pool.count(role)
                flag  = " ⚠️" if isinstance(limit, int) and n > limit else ""
                print(f"  {role}: {n} rules (limit={limit}){flag}")

        except Exception as e:
            print(f"[BatchMerge] Fatal: {e}; pool unchanged.")

        return pool

    # ── Stage 4: Credit Assignment (v5) ──────────────────
    def _score_rules_against_rollouts(
        self, pool: RulePool, rollouts: List
    ) -> RulePool:
        """
        v5 修正逻辑：
          成功rollout + 命中率>=0.5 → wins++   （遵循且成功）
          失败rollout + 命中率>=0.5 → losses++  （遵循但仍失败，规则无效）
          其余情况                  → 不计

        每条规则参与本次 batch 的 credit 评估后 support+1，
        用于追踪"被多少个 batch 验证过"。
        """
        if not rollouts:
            return pool

        total_wins = total_losses = 0

        for role in pool.roles():
            for rid, entry in pool.get_rules(role).items():
                keywords = _extract_keywords(entry.content)

                # ★ Fix(问题1): 无论规则是否命中关键词，每个 batch 都记录一次 support。
                # 原代码只在 participated=True 时 increment_support，导致没有命中关键词
                # 的规则 support 永远不增加，Wilson score 停在先验 0.5，无法被主动淘汰。
                pool.increment_support(role, rid)

                if not keywords:
                    # 无可提取关键词 → 无法评估 credit，跳过 wins/losses 更新
                    continue

                for r in rollouts:
                    traj_text   = _trajectory_to_text(getattr(r, "trajectory", []))
                    if not traj_text:
                        continue
                    match_ratio = _keyword_match_ratio(keywords, traj_text)
                    is_win      = getattr(r, "reward", 0) >= 1.0

                    if match_ratio >= 0.5:
                        # 关键词命中：规则被"遵循"
                        if is_win:
                            pool.update_credit(role, rid, win=True)
                            total_wins += 1
                        else:
                            # ★ v5 修正：遵循但仍失败 → losses++
                            pool.update_credit(role, rid, win=False)
                            total_losses += 1

        print(f"[CreditAssign] wins={total_wins}, losses={total_losses}")

        # 打印每个角色的分数分布
        for role in sorted(pool.roles()):
            rules = pool.get_rules(role)
            if rules:
                scores = [e.score for e in rules.values()]
                obs    = [e.total for e in rules.values()]
                print(f"  {role}: avg_score={sum(scores)/len(scores):.3f}, "
                      f"avg_obs={sum(obs)/len(obs):.1f}")
        return pool

    # ── Stage 5: Score-based Trim ─────────────────────────
    def _trim_by_score(self, pool: RulePool) -> RulePool:
        """
        两步截断：
          Step 1 — 主动淘汰 score<SCORE_PRUNE_THRESHOLD 且观测充足（total>=MIN_OBSERVATIONS）
                   v5 修正：用 total（wins+losses）判断观测充足性，而不是 support
          Step 2 — 若仍超限，按 (score DESC, support DESC, added_at DESC) 截断
          v6 修正：在 Step1 前记录原始规则数，保证日志中 before 数字准确
        """
        for role in list(pool.roles()):
            rules = pool.get_rules(role)
            max_n = MAX_RULES_PER_ROLE.get(role, 10)

            # ★ Fix(问题6): 解耦"是否超限"和"是否打印日志"。
            # 原来在 len(rules) <= max_n 时直接 continue，但 Step1 可能已删了坏规则，
            # 这种变化应当被记录。现在只要执行了删除就打印日志。
            count_before_trim = len(rules)

            # Step 1：主动淘汰有充足证据的低分规则（不限于超限情况）
            low_q = [
                rid for rid, e in rules.items()
                if e.score < SCORE_PRUNE_THRESHOLD and e.total >= MIN_OBSERVATIONS
            ]
            for rid in low_q:
                s   = rules[rid].score
                obs = rules[rid].total
                pool.delete(role, rid)
                print(f"[Trim] {role}[{rid}] pruned "
                      f"(score={s:.3f}, obs={obs})")

            # 打印 Step1 的变化（无论是否超限）
            if low_q:
                print(f"[Trim] {role}: {count_before_trim} -> {pool.count(role)} rules (Step1 pruning)")

            # Step 2：若仍超限则按分数排序截断
            rules = pool.get_rules(role)
            if len(rules) <= max_n:
                continue

            sorted_rids = sorted(
                rules.keys(),
                key=lambda k: (
                    rules[k].score,
                    rules[k].support,
                    rules[k].added_at,
                ),
                reverse=True,
            )
            keep = set(sorted_rids[:max_n])
            for rid in [r for r in list(rules.keys()) if r not in keep]:
                s = rules[rid].score
                pool.delete(role, rid)
                print(f"[Trim] {role}[{rid}] dropped (score={s:.3f})")

            print(f"[Trim] {role}: {count_before_trim} -> {pool.count(role)} rules (Step2 cap)")

        print("[Trim] Final counts:")
        for role in sorted(pool.roles()):
            rules = pool.get_rules(role)
            if rules:
                scores = [e.score for e in rules.values()]
                print(f"  {role}: {len(rules)}, "
                      f"score [{min(scores):.3f}, {max(scores):.3f}]")
        return pool

    # ── RAG helpers ───────────────────────────────────────
    def extract_successful_plans(self, rollouts: List) -> List[Dict]:
        results = []
        for r in rollouts:
            if getattr(r, "reward", 0) < 1.0:
                continue
            plan = None
            meta = getattr(r, "metadata", None) or {}
            if isinstance(meta, dict):
                plan = meta.get("global_plan")
            if not plan:
                plan = getattr(r, "global_plan", None)
            if not plan:
                plan = self._try_extract_plan_from_trajectory(
                    getattr(r, "trajectory", [])
                )
            if plan:
                results.append({
                    "question":    r.question,
                    "plan":        plan,
                    "reward":      r.reward,
                    "question_id": str(r.question_id),
                })
        print(f"[RAG] Extracted {len(results)} reward=1.0 plans.")
        return results

    def _try_extract_plan_from_trajectory(
        self, trajectory: List[Dict]
    ) -> Optional[List[Dict]]:
        if not trajectory:
            return None
        for msg in trajectory:
            if msg.get("type") != "assistant":
                continue
            if "supervisor" not in (msg.get("role") or "").lower():
                continue
            for block in msg.get("content", []):
                m = re.search(
                    r"```(?:json)?\s*(\[.*?\])\s*```",
                    block.get("text", ""), re.DOTALL
                )
                if m:
                    try:
                        plan = json.loads(m.group(1))
                        if isinstance(plan, list) and plan:
                            return plan
                    except Exception:
                        pass
        return None