"""
Experience Updater for Training-Free GRPO (Multi-Agent Version)
===============================================================
变更记录：
  v2 - GROUP_ADVANTAGE prompt 改为差异化提取策略（按角色价值分级指导 judge）
     - _update_experience_pool 中增加 perception 规则数量门控
     - 新增 extract_successful_plans() 供 RAG 存储使用
"""
import asyncio
import json
import re
from collections import defaultdict
from typing import List, Dict, Optional
from tqdm.asyncio import tqdm
from langchain_openai import ChatOpenAI


class ExperienceUpdater:
    """
    Extracts experiential knowledge from multi-agent rollouts using:
    1. Single rollout summary (analyzing routing and tool usage per role)
    2. Group relative advantage (comparing good vs bad rollouts, role-differentiated)
    3. Experience pool updating (role-based dictionary)
    """

    def __init__(self, config, judge_llm: ChatOpenAI):
        self.config = config
        self.llm = judge_llm
        self.prompts = self._load_prompts()

    def _load_prompts(self) -> Dict[str, str]:
        return {
            "SINGLE_ROLLOUT_SUMMARY": """Your goal is to analyze a Multi-Agent execution trajectory for Earth observation analysis and extract insights.

**Agent Objective:**
{agent_objective}

**Task:** Analyze the following trajectory and evaluate the team's performance based on these specific rules:
1. Did the 'supervisor' route tasks to the correct expert?
2. Did the experts use tools that match their domain (e.g., 'geophysics' using 'index_' tools)?
3. Did the experts correctly use the exact string `[TRANSFER: expert_name]` when they lacked a tool, instead of hallucinating?
4. Were there any infinite loops, and did they successfully break the loop by guessing?
5. For 'time_spatial_analyst': did the expert choose the right tool based on the question's phrasing (linear trend vs Mann-Kendall vs spike count)?

**Input:**
- Question: {question}
- Ground Truth Answer: {answer}
- Multi-Agent Trajectory:
{trajectory}

Summary of the team's performance, highlighting specific mistakes or successful strategies by specific roles:""",

            # ★ 差异化提取策略
            "GROUP_ADVANTAGE": """You are analyzing multiple attempts by a Multi-Agent team to solve the same Earth observation problem.
Compare the attempts (especially high-reward vs low-reward ones) and extract generalizable rules FOR SPECIFIC ROLES.

**EXTRACTION STRATEGY BY ROLE (follow these depth guidelines strictly):**

- 'supervisor':
    Focus: ROUTING RULES — which question type / keyword pattern → which expert sequence.
    Extract rules like: "If the question mentions TVDI, always route geophysics BEFORE raster_stats."
    Depth: DEEP. Always try to extract at least one supervisor rule per comparison.

- 'geophysics':
    Focus: TOOL-CHAIN ORDERING — which index/inversion tool must be called before another.
    Extract rules like: "Always compute NDVI before LST when calculating TVDI."
    Depth: DEEP. Extract whenever tool order caused success/failure difference.

- 'time_spatial_analyst':
    Focus: ANSWER-SELECTION — which tool output maps to which question phrasing.
    Extract rules like: "'calculate linear trend' → use analysis_compute_linear_trend, NOT Mann-Kendall."
    Depth: DEEP. Extract whenever the wrong analysis tool was chosen.

- 'raster_stats':
    Focus: TOOL-SELECTION — which specific raster_ tool to use for which statistic.
    Depth: MEDIUM. Only extract when a clear wrong-tool pattern is visible.

- 'data_ops':
    Focus: PROCESSING ORDER rules.
    Depth: SHALLOW. Only extract if the same processing error appears in 2+ failed attempts.

- 'perception':
    Focus: PERCEPTION-specific pitfalls.
    Depth: MINIMAL. Only extract if the same error appears in 3+ failed attempts.

**Output Format MUST be a strict JSON array of objects:**
[
  {{
    "role": "supervisor",
    "content": "Rule text here..."
  }},
  {{
    "role": "geophysics",
    "content": "Rule text here..."
  }}
]

**Attempts:**
{trajectories}

Your JSON output:""",

            "BATCH_MERGE": """Merge proposed new Multi-Agent experiences into the existing knowledge base.

**Current Role-based Experiences (JSON):**
{existing_experiences}

**Proposed New Updates (JSON):**
{proposed_updates}

**Task:** Merge them. Remove duplicates, consolidate similar rules for the same role, and keep them concise.
For 'perception' role: only keep rules that appear in the proposed updates at least twice (deduplicate first, then check frequency).

**Output Format MUST be a strict JSON array of objects:**
[
    {{
        "operation": "ADD",
        "role": "supervisor",
        "id": null,
        "content": "New rule text"
    }},
    {{
        "operation": "UPDATE",
        "role": "geophysics",
        "id": "0",
        "content": "Updated rule text"
    }}
]
(Valid operations: ADD, UPDATE, DELETE. For ADD, id should be null. For UPDATE/DELETE, id must exist in the current experiences for that role).

JSON Output:"""
        }

    async def run(
        self,
        rollouts: List,
        current_experiences: Dict[str, Dict[str, str]],
        concurrency: int
    ) -> Dict[str, Dict[str, str]]:
        """Main execution pipeline for experience extraction"""
        print("\n=== Stage 1: Single Rollout Summary ===")
        summarized_rollouts = await self._summarize_rollouts(rollouts, concurrency)

        print("\n=== Stage 2: Group Advantage Analysis (Role-Differentiated) ===")
        new_experiences = await self._group_advantage(summarized_rollouts, concurrency)

        print("\n=== Stage 3: Experience Pool Update ===")
        updated_experiences = await self._update_experience_pool(current_experiences, new_experiences)

        return updated_experiences

    async def _summarize_rollouts(self, rollouts: List, concurrency: int) -> Dict[str, List[Dict]]:
        question_to_rollouts = defaultdict(list)
        for rollout in rollouts:
            if rollout.trajectory and len(rollout.trajectory) > 0:
                question_to_rollouts[rollout.question_id].append(rollout)

        filtered_rollouts = []
        for qid, group_rollouts in question_to_rollouts.items():
            avg_reward = sum(r.reward for r in group_rollouts) / len(group_rollouts)
            if avg_reward > 0:
                filtered_rollouts.extend(group_rollouts)

        if not filtered_rollouts:
            print("No valid rollouts to summarize (all rewards are 0).")
            return {}

        semaphore = asyncio.Semaphore(concurrency)

        async def summarize_one(rollout):
            async with semaphore:
                try:
                    prompt = self.prompts["SINGLE_ROLLOUT_SUMMARY"].format(
                        agent_objective=self.config.practice.agent_objective,
                        question=rollout.question,
                        answer=rollout.correct_answer or "Unknown",
                        trajectory=json.dumps(rollout.trajectory, indent=2, ensure_ascii=False)
                    )
                    response = await self.llm.ainvoke(prompt)
                    return {
                        "question_id": rollout.question_id,
                        "reward": rollout.reward,
                        "summary": response.content
                    }
                except Exception as e:
                    print(f"[Warning] Failed to summarize rollout {rollout.question_id}: {str(e)}")
                    return None

        tasks = [summarize_one(r) for r in filtered_rollouts]
        results = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Summarizing"):
            res = await coro
            if res:
                results.append(res)

        question_to_summaries = defaultdict(list)
        for res in results:
            question_to_summaries[res['question_id']].append(res)

        return question_to_summaries

    async def _group_advantage(
        self,
        question_to_summaries: Dict[str, List[Dict]],
        concurrency: int
    ) -> List[Dict]:
        if not question_to_summaries:
            return []

        semaphore = asyncio.Semaphore(concurrency)

        async def extract_experiences(qid, summaries):
            async with semaphore:
                try:
                    # 排序：高 reward 在前，便于 judge 做对比
                    summaries_sorted = sorted(summaries, key=lambda x: x['reward'], reverse=True)
                    trajectory_text = "\n\n".join([
                        f"Attempt {i+1} (Reward: {s['reward']:.2f}):\n{s['summary']}"
                        for i, s in enumerate(summaries_sorted)
                    ])

                    prompt = self.prompts["GROUP_ADVANTAGE"].format(trajectories=trajectory_text)
                    response = await self.llm.ainvoke(prompt)

                    match = re.search(r'\[\s*\{.*\}\s*\]', response.content, re.DOTALL)
                    if match:
                        return json.loads(match.group(0))
                    else:
                        print(f"\n[Judge Parsing Error] Could not find JSON array for QID {qid}.")
                        print(f"Raw Output:\n{response.content}\n")
                        return []

                except Exception as e:
                    print(f"\n[Judge API/Logic Error] in _group_advantage for QID {qid}: {str(e)}")
                    return []

        tasks = [extract_experiences(qid, summaries)
                 for qid, summaries in question_to_summaries.items()]
        all_experiences = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Extracting experiences"):
            exps = await coro
            if isinstance(exps, list):
                all_experiences.extend(exps)

        # ★ 打印按角色统计，便于调试
        role_counts = defaultdict(int)
        for exp in all_experiences:
            role_counts[exp.get("role", "unknown")] += 1
        print(f"[DEBUG] Raw experiences extracted by role: {dict(role_counts)}")

        return all_experiences

    async def _update_experience_pool(
        self,
        current_experiences: Dict[str, Dict[str, str]],
        new_experiences: List[Dict]
    ) -> Dict[str, Dict[str, str]]:
        if not new_experiences:
            print("No new experiences extracted, keeping existing pool.")
            return current_experiences

        try:
            existing_text = json.dumps(current_experiences, indent=2, ensure_ascii=False)
            updates_text = json.dumps(new_experiences, indent=2, ensure_ascii=False)

            prompt = self.prompts["BATCH_MERGE"].format(
                existing_experiences=existing_text,
                proposed_updates=updates_text
            )

            response = await self.llm.ainvoke(prompt)

            json_match = re.search(r'\[\s*\{.*\}\s*\]', response.content, re.DOTALL)
            if json_match:
                final_operations = json.loads(json_match.group(0))
            else:
                print(f"\n[Judge Parsing Error] Could not parse batch merge JSON.")
                print(f"Raw Output:\n{response.content}\n")
                final_operations = [
                    {"operation": "ADD", "role": exp.get("role", "global"), "content": exp.get("content")}
                    for exp in new_experiences
                ]

            updated = {role: exps.copy() for role, exps in current_experiences.items()}

            for op in final_operations:
                op_type = op.get("operation", "ADD")
                role = op.get("role", "general").lower()
                content = op.get("content", "")
                eid = str(op.get("id")) if op.get("id") is not None else None

                if role not in updated:
                    updated[role] = {}

                max_id = max([int(k) for k in updated[role].keys()], default=-1) + 1

                if op_type == "ADD" and content:
                    updated[role][str(max_id)] = content
                elif op_type == "UPDATE" and eid in updated[role] and content:
                    updated[role][eid] = content
                elif op_type == "DELETE" and eid in updated[role]:
                    del updated[role][eid]

            # ★ 打印更新后的经验池统计
            print("[DEBUG] Updated experience pool:")
            for role, exps in updated.items():
                print(f"  {role}: {len(exps)} rules")

            return updated

        except Exception as e:
            print(f"\n[Judge Batch Merge Error]: {str(e)}")
            print("Fallback: Keeping original experiences.")
            return current_experiences

    # =========================================================
    # ★ 新增：提取 reward=1.0 的成功计划，供 RAG 存储使用
    # =========================================================
    def extract_successful_plans(self, rollouts: List) -> List[Dict]:
        """
        从 rollout 列表中提取 reward=1.0 的记录，
        返回可直接传给 PlanRAGRetriever.add_batch() 的格式。

        Returns:
            List of {"question": str, "plan": list, "reward": float, "question_id": str}
        """
        results = []
        for r in rollouts:
            if getattr(r, 'reward', 0) < 1.0:
                continue
            # 从轨迹中提取 global_plan
            # trajectory 里第一条 supervisor 的规划消息即是 plan 来源
            # 这里直接用 rollout 上挂载的 global_plan（需要 rollout_manager 在轨迹里记录）
            plan = getattr(r, 'global_plan', None)
            if not plan:
                # 降级：从轨迹文本中尝试解析
                plan = self._try_extract_plan_from_trajectory(
                    getattr(r, 'trajectory', [])
                )
            if plan:
                results.append({
                    "question": r.question,
                    "plan": plan,
                    "reward": r.reward,
                    "question_id": str(r.question_id),
                })
        print(f"[RAG] Extracted {len(results)} reward=1.0 plans for RAG storage.")
        return results

    def _try_extract_plan_from_trajectory(self, trajectory: List[Dict]) -> Optional[List[Dict]]:
        """
        从轨迹消息中尝试逆向提取 global_plan。
        查找 Supervisor 在第一次规划时输出的 ```json [...] ``` 块。
        """
        if not trajectory:
            return None
        for msg in trajectory:
            if msg.get("type") != "assistant":
                continue
            role = msg.get("role", "")
            if "supervisor" not in role.lower():
                continue
            for block in msg.get("content", []):
                text = block.get("text", "")
                match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', text, re.DOTALL)
                if match:
                    try:
                        plan = json.loads(match.group(1))
                        if isinstance(plan, list) and plan:
                            return plan
                    except Exception:
                        pass
        return None