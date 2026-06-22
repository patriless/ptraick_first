"""
Rollout Manager for Training-Free GRPO (Multi-Agent Version)
=============================================================
变更记录：
  v2 - 修复 import 名：multiagent_enhanced → multiagent
     - initialize_agent() 接受并传入 rag_retriever
     - rollout_one() 在 sample.metadata 中记录 global_plan 供 RAG 存储
     - 新增 self.rag_retriever 属性，由 TrainingFreeGRPO 外部注入
"""
import asyncio
import json
import re
from typing import List, Dict, Optional
from pathlib import Path
from tqdm.asyncio import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

from .data_manager import DataManager, EarthAgentSample

from multiagent import categorize_tools, build_agents, build_workflow


class RolloutManager:
    """
    Manages multi-agent rollouts for Training-Free GRPO.
    Executes LangGraph multi-agent workflow N times per question.
    """

    def __init__(self, config, data_manager: DataManager):
        self.config       = config
        self.data_manager = data_manager
        self.agent        = None
        self.client       = None

        # 角色经验（由 TrainingFreeGRPO 在每个 epoch 开始前注入）
        self.role_experiences: Dict = {}

        # ★ RAG 检索器（由 TrainingFreeGRPO 初始化后注入，可为 None）
        self.rag_retriever = None
        self.llm = None   # ★ rollout LLM，由 initialize_agent 设置，rebuild 时复用

        self.sys_prompt = (
            "You are a geoscientist, and you need to use tools to answer multiple-choice "
            "questions about Earth observation data analysis. Note that if a tool returns "
            "an error, you can only try again once. Ultimately, you only need to explicitly "
            "tell me the correct choice.\n"
            "ATTENTION:\n"
            "1. When a tool returns \"Result saved at /path/to/file\", you must use the full "
            "returned path \"/path/to/file\" in all subsequent tool calls.\n"
            "2. For each question, you must provide the choice you think is most appropriate. "
            "Your final answer format must be:\n"
            "<Answer>Your choice</Answer>"
        )

    def update_experiences(self, role_experiences: Dict):
        """注入最新经验，置空 agent 图等待下次 batch 时重建"""
        self.role_experiences = role_experiences
        self.agent = None   # 置空，下一个 batch 触发 initialize_agent 重建

    async def _build_agent_graph(self, llm, tools):
        """
        ★ Fix(问题10): 提取公共 agent 图构建逻辑，消除 initialize_agent 和
        rebuild_agent_graph 之间的代码重复。
        """
        cat_map = categorize_tools(tools)
        agents  = build_agents(llm, cat_map, self.sys_prompt, self.role_experiences)
        return build_workflow(
            llm, agents,
            role_experiences = self.role_experiences,
            rag_retriever    = self.rag_retriever,
        )

    async def rebuild_agent_graph(self, role_experiences: Dict):
        """
        ★ 只重建 LangGraph agent 图，不重建 MCP client。
        MCP client (self.client) 保持不变，避免 stdio 进程重启开销。
        """
        if self.client is None or not hasattr(self, 'llm'):
            self.role_experiences = role_experiences
            self.agent = None
            return

        self.role_experiences = role_experiences
        tools      = await self.client.get_tools()
        self.agent = await self._build_agent_graph(self.llm, tools)
        n_rules    = sum(len(v) for v in role_experiences.values())
        print(f"[RolloutManager] ★ Agent graph rebuilt: {n_rules} rules active"
              f"{', RAG enabled' if self.rag_retriever else ''}.")

    def set_rag_retriever(self, rag_retriever):
        """注入 RAG 检索器（由 TrainingFreeGRPO 在初始化阶段调用）"""
        self.rag_retriever = rag_retriever
        self.agent = None   # 同样触发重建，使 RAG 生效

    async def initialize_agent(self, temp_dir: Path):
        """初始化 LangGraph 多智能体，注入经验与 RAG"""
        config_path = Path(self.config.langchain_config_path)
        with open(config_path, 'r') as f:
            langchain_config = json.load(f)

        model_config = langchain_config['models'][0]
        llm_kwargs = {
            'model':           model_config['model_name'],
            'api_key':         model_config['api_key'],
            'base_url':        model_config['client_args']['base_url'],
            'temperature':     self.config.practice.rollout_temperature,
            'request_timeout': self.config.practice.task_timeout,
        }
        if 'generate_args' in model_config:
            llm_kwargs['extra_body'] = model_config['generate_args']

        llm = ChatOpenAI(**llm_kwargs)
        self.llm = llm   # ★ 存储供 rebuild_agent_graph 复用（保证配置一致）

        mcp_servers = {}
        for server_name, server_config in langchain_config['mcpServers'].items():
            updated_args = []
            for arg in server_config['args']:
                if 'tmp/tmp/out' in arg:
                    updated_args.append(str(temp_dir / 'out'))
                elif arg.startswith('tools/'):
                    updated_args.append('agent/' + arg)
                else:
                    updated_args.append(arg)
            mcp_servers[server_name] = {
                "command":   server_config['command'],
                "args":      updated_args,
                "transport": "stdio",
            }

        if self.client is None:
            self.client = MultiServerMCPClient(mcp_servers)

        tools = await self.client.get_tools()
        print(f"[RolloutManager] Loaded {len(tools)} tools.")

        # ★ 使用公共方法构建 agent 图（Fix 问题10：消除重复逻辑）
        self.agent = await self._build_agent_graph(llm, tools)
        print("[RolloutManager] Agent graph built"
              f"{' (RAG enabled)' if self.rag_retriever else ' (RAG disabled)'}.")

    async def rollout_one(self, sample: EarthAgentSample) -> EarthAgentSample:
        try:
            query = sample.question + "\n" + sample.data_path
            if sample.choices:
                query += '\n' + '\n'.join([
                    f'{chr(ord("A") + i)}.{choice}'
                    for i, choice in enumerate(sample.choices)
                ])

            full_query = f"{self.sys_prompt}\n\nQuestion: {query}"

            response = await asyncio.wait_for(
                self.agent.ainvoke(
                    {"messages": [HumanMessage(content=full_query)]},
                    config={
                        "recursion_limit":     50,
                        "max_execution_time":  self.config.practice.task_timeout,
                    }
                ),
                timeout=self.config.practice.task_timeout
            )

            trajectory   = self._extract_trajectory(response)
            final_answer = self._extract_answer(response)

            # ★ 直接从 AgentState 读取 global_plan（最可靠的来源）
            global_plan = (
                response.get("global_plan")
                or self._extract_global_plan_from_response(response)
            )

            sample.update(
                stage      = "rollout",
                trajectory = trajectory,
                response   = final_answer,
                metadata   = {
                    **(sample.metadata or {}),
                    "global_plan": global_plan,
                }
            )
            return sample

        except asyncio.TimeoutError:
            print(f"[RolloutManager] Timeout: Q{sample.question_id} rollout {sample.rollout_idx}")
            sample.update(
                stage    = "rollout",
                trajectory = [],
                response = "TIMEOUT_ERROR",
                metadata = {**(sample.metadata or {}), 'error': 'timeout'},
            )
            return sample
        except Exception as e:
            print(f"[RolloutManager] Error Q{sample.question_id}: {e}")
            sample.update(
                stage    = "rollout",
                trajectory = [],
                response = f"ERROR: {str(e)}",
                metadata = {**(sample.metadata or {}), 'error': str(e)},
            )
            return sample

    def _extract_global_plan_from_response(self, response: Dict) -> Optional[List[Dict]]:
        """
        从 Agent 响应消息中逆向提取 Supervisor 生成的 global_plan。
        查找 Supervisor 第一次输出的 ```json [...] ``` 块。
        """
        for message in response.get("messages", []):
            if not hasattr(message, 'type') or message.type != 'ai':
                continue
            role = getattr(message, 'name', '') or ''
            if 'supervisor' not in role.lower():
                continue
            content = message.content or ''
            match = re.search(
                r'```(?:json)?\s*(\[.*?\])\s*```', content, re.DOTALL
            )
            if match:
                try:
                    plan = json.loads(match.group(1))
                    if isinstance(plan, list) and plan:
                        return plan
                except Exception:
                    pass
        return None

    def _extract_trajectory(self, response: Dict) -> List[Dict]:
        """提取结构化轨迹，AI 消息标注专家身份"""
        trajectory = []
        for message in response.get("messages", []):
            if not hasattr(message, 'type'):
                continue
            if message.type == 'human':
                trajectory.append({"type": "user", "content": message.content})
            elif message.type == 'ai':
                expert_role = getattr(message, 'name', 'assistant') or 'assistant'
                step_data   = {"type": "assistant", "role": expert_role, "content": []}

                if message.content and message.content.strip():
                    step_data["content"].append({"type": "text", "text": message.content})

                if hasattr(message, 'additional_kwargs') and \
                   'tool_calls' in message.additional_kwargs:
                    for tc in message.additional_kwargs['tool_calls']:
                        try:
                            args = json.loads(tc['function']['arguments']) \
                                if isinstance(tc['function']['arguments'], str) \
                                else tc['function']['arguments']
                        except Exception:
                            args = tc['function']['arguments']
                        step_data["content"].append({
                            "type":  "tool_use",
                            "name":  tc['function']['name'],
                            "input": args,
                        })

                if step_data["content"]:
                    trajectory.append(step_data)

            elif message.type == 'tool':
                trajectory.append({
                    "type":   "tool_result",
                    "name":   message.name,
                    "output": str(message.content)[:1000],
                })

        return trajectory

    def _extract_answer(self, response: Dict) -> str:
        for message in reversed(response.get("messages", [])):
            if hasattr(message, 'type') and message.type == 'ai':
                content = message.content or ""
                match   = re.search(r'<Answer>\s*([A-D])', content, re.IGNORECASE)
                if match:
                    return match.group(1).upper()
                if content.strip():
                    return content.strip()
        return "No answer found"

    async def run_batch(
        self,
        batch_idx: int,
        temp_dir:  Path,
        use_cache: bool = True,
    ) -> List[EarthAgentSample]:

        if self.agent is None:
            await self.initialize_agent(temp_dir)

        epoch             = self.data_manager.current_epoch
        samples_to_process = self.data_manager.get_batch_samples(
            epoch      = epoch,
            batch_idx  = batch_idx,
            stage      = "init" if use_cache else None,
            batch_size = self.config.practice.batch_size,
        )

        if not samples_to_process:
            return []

        semaphore = asyncio.Semaphore(self.config.practice.rollout_concurrency)

        async def rollout_with_semaphore(sample: EarthAgentSample):
            async with semaphore:
                return await self.rollout_one(sample)

        tasks   = [rollout_with_semaphore(s) for s in samples_to_process]
        results = []
        for coro in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc=f"Batch {batch_idx} rollouts"
        ):
            result = await coro
            results.append(result)
            self.data_manager.update_sample(result)

        print(f"[RolloutManager] Batch {batch_idx}: {len(results)} rollouts completed.")
        return results

    async def cleanup(self):
        if self.client and hasattr(self.client, 'close'):
            await self.client.close()

    def compute_batch_statistics(self, samples: List[EarthAgentSample]) -> Dict:
        total    = len(samples)
        if total == 0:
            return {}
        errors   = sum(1 for s in samples if s.response and 'ERROR' in s.response)
        timeouts = sum(1 for s in samples if s.response == 'TIMEOUT_ERROR')
        return {
            "total_rollouts": total,
            "successful":     total - errors - timeouts,
            "errors":         errors,
            "timeouts":       timeouts,
            "success_rate":   (total - errors - timeouts) / total,
        }