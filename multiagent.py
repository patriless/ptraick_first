"""
Multi-Agent EarthAgent Core
============================
变更记录：
  v2 - 新增 ROLE_EXP_CONFIG 差异化经验注入（按角色价值分级）
     - _format_role_experiences() 统一格式化入口
     - build_workflow() 新增 rag_retriever 参数，在 Supervisor 规划阶段注入 RAG 检索结果
     - Supervisor 经验（routing rules）正式注入到规划 prompt
"""

import json
import re
from typing import Annotated, Sequence, TypedDict, List, Optional

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langchain_mcp_adapters.client import MultiServerMCPClient


# =========================================================
# MCP Client
# =========================================================
def get_mcp_client(mcp_servers):
    if not hasattr(get_mcp_client, "client"):
        print("[DEBUG] Creating MCP client...")
        get_mcp_client.client = MultiServerMCPClient(mcp_servers)
    return get_mcp_client.client


# =========================================================
# Tool 分类
# =========================================================
def categorize_tools(tools):
    """
    两层工具架构：
      第 0 层：公共工具池 (common_* / 旧 statistics_ 公共子集)
      第 1 层：五大专职专家 (data_ops / geophysics / raster_stats /
                             time_spatial_analyst / perception)
    """
    LEGACY_COMMON_TOOLS = {
        "statistics_get_filelist",
        "statistics_difference", "statistics_division", "statistics_multiply",
        "statistics_percentage_change", "statistics_ceil_number",
        "statistics_max_value_and_index", "statistics_min_value_and_index",
        "statistics_mean", "statistics_kelvin_to_celsius", "statistics_celsius_to_kelvin",
        "statistics_get_list_object_via_indexes",
    }
    LEGACY_DATAOPS_KEYWORDS = [
        "radiometric", "cloud_mask", "grayscale", "subtract",
        "tif_difference", "image_division_mean",
    ]
    LEGACY_DATAOPS_EXACT = {"grayscale_to_colormap"}

    cat_map = {
        "data_ops":             [],
        "geophysics":           [],
        "raster_stats":         [],
        "time_spatial_analyst": [],
        "perception":           [],
    }
    common_tools = []
    legacy_routed = []

    for tool in tools:
        name = tool.name.lower()

        if name.startswith("common_"):
            common_tools.append(tool); continue
        if name in LEGACY_COMMON_TOOLS:
            common_tools.append(tool)
            legacy_routed.append((tool.name, "common_pool")); continue

        if   name.startswith("dataops_"):    cat_map["data_ops"].append(tool)
        elif name.startswith("index_"):      cat_map["geophysics"].append(tool)
        elif name.startswith("raster_"):     cat_map["raster_stats"].append(tool)
        elif name.startswith("analysis_"):   cat_map["time_spatial_analyst"].append(tool)
        elif name.startswith("perception_"): cat_map["perception"].append(tool)
        elif name.startswith("inversion_"):
            cat_map["geophysics"].append(tool)
            legacy_routed.append((tool.name, "geophysics"))
        elif name.startswith("statistics_"):
            if any(k in name for k in LEGACY_DATAOPS_KEYWORDS):
                cat_map["data_ops"].append(tool)
                legacy_routed.append((tool.name, "data_ops"))
            else:
                cat_map["raster_stats"].append(tool)
                legacy_routed.append((tool.name, "raster_stats"))
        elif name in LEGACY_DATAOPS_EXACT:
            cat_map["data_ops"].append(tool)
            legacy_routed.append((tool.name, "data_ops"))
        else:
            print(f"[WARN] Unrecognized tool: '{tool.name}', falling back to raster_stats.")
            cat_map["raster_stats"].append(tool)

    for expert_name in cat_map:
        cat_map[expert_name].extend(common_tools)

    print("[DEBUG] Tool categorization complete.")
    print(f"  [Common Pool] {len(common_tools)} shared tools distributed to all experts.")
    for k, v in cat_map.items():
        print(f"  {k}: {len(v)} tools ({len(v)-len(common_tools)} exclusive + {len(common_tools)} common)")
    if legacy_routed:
        print(f"  [LEGACY COMPAT] {len(legacy_routed)} old-prefix tools re-routed.")

    return cat_map


# =========================================================
# State 定义
# =========================================================
def merge_workspace(existing: dict, new_data: dict) -> dict:
    merged = existing.copy()
    if new_data:
        merged.update(new_data)
    return merged

class AgentState(TypedDict):
    messages:         Annotated[Sequence[BaseMessage], add_messages]
    global_plan:      list
    current_step:     int
    shared_workspace: Annotated[dict, merge_workspace]
    next:             str
    retry_count:      int


# =========================================================
# ★ 差异化经验注入配置
# =========================================================
# 每个角色的注入策略：
#   header    — 注入标题（优先级语气递减）
#   max_rules — 最多注入条数（防止 prompt 膨胀）
#   min_rules — 低于此数量则不注入（避免噪声，仅 perception 使用）
ROLE_EXP_CONFIG = {
    "supervisor": {
        "header": "LEARNED ROUTING RULES (CRITICAL — MUST FOLLOW, highest priority)",
        "max_rules": 10,
        "min_rules": 1,
    },
    "geophysics": {
        "header": "LEARNED TOOL-CHAIN ORDERING RULES (MUST FOLLOW)",
        "max_rules": 8,
        "min_rules": 1,
    },
    "time_spatial_analyst": {
        "header": "LEARNED ANSWER-SELECTION RULES (MUST FOLLOW)",
        "max_rules": 8,
        "min_rules": 1,
    },
    "raster_stats": {
        "header": "LEARNED TOOL-SELECTION RULES (follow when applicable)",
        "max_rules": 6,
        "min_rules": 1,
    },
    "data_ops": {
        "header": "LEARNED PROCESSING RULES (follow when applicable)",
        "max_rules": 4,
        "min_rules": 1,
    },
    "perception": {
        "header": "LEARNED PERCEPTION RULES (apply only for repeated errors)",
        "max_rules": 3,
        "min_rules": 3,   # 低于 3 条不注入，防止噪声
    },
}


def _format_role_experiences(role: str, experiences: dict) -> str:
    """
    按差异化策略格式化某个角色的经验文本。

    Args:
        role:        角色名（与 ROLE_EXP_CONFIG key 对应）
        experiences: {exp_id: rule_text} 字典

    Returns:
        格式化后的文本块，无经验或低于 min_rules 时返回空字符串
    """
    if not experiences:
        return ""

    cfg = ROLE_EXP_CONFIG.get(role, {
        "header": "LEARNED RULES",
        "max_rules": 5,
        "min_rules": 1,
    })

    rules = list(experiences.values())

    # min_rules 门控（主要用于 perception 防噪声）
    if len(rules) < cfg["min_rules"]:
        return ""

    # 保留最新的 max_rules 条（越新越重要）
    if len(rules) > cfg["max_rules"]:
        rules = rules[-cfg["max_rules"]:]

    lines = [f"\n--- {cfg['header']} ---"]
    for rule in rules:
        lines.append(f"- {rule}")
    lines.append("---")

    return "\n".join(lines)


# =========================================================
# Agent 构建（含差异化经验注入）
# =========================================================
def build_agents(llm, cat_map, global_sys_prompt, role_experiences=None):
    """
    构建五大专家 ReAct Agent，每个专家的 system prompt 包含：
      1. 全局系统提示
      2. 专家身份与工具范围描述
      3. 通用协议规则（黑板、握手、断路器）
      4. ★ 差异化经验（仅注入该角色相关、且数量达标的规则）
    """
    role_experiences = role_experiences or {}
    agents = {}

    expert_descriptions = {
        "data_ops": (
            "DataOps Expert (数据预处理专家). "
            "Your tools start with 'dataops_'. "
            "You are responsible for early-stage satellite image processing: "
            "radiometric correction, cloud masking, image subtraction/division, "
            "and grayscale-to-colormap conversion. "
            "You do NOT compute indices or statistics — you only clean and prepare images."
        ),
        "geophysics": (
            "Geophysics Expert (地学物理与指数专家). "
            "Your tools start with 'index_'. "
            "You cover ALL spectral indices (NDVI, EVI, TVDI, …) AND all geophysical "
            "inversions (split-window LST, single-channel LST, soil moisture, sea-ice "
            "concentration, water turbidity, etc.). "
            "NDVI and LST are physically coupled inside TVDI — handle them together."
        ),
        "raster_stats": (
            "RasterStats Expert (栅格统计专家). "
            "Your tools start with 'raster_'. "
            "You handle heavy pixel-level statistics: batch mean/max/min/skewness/kurtosis, "
            "threshold filtering, fire/hotspot pixel extraction, coefficient of variation, "
            "area calculation, intersection ratios, and 30+ other raster operations."
        ),
        "time_spatial_analyst": (
            "Trend Analyst (时空趋势分析师). "
            "Your tools start with 'analysis_'. "
            "You work on pre-computed value/mean time-series. "
            "You do NOT touch raw images. "
            "Your toolkit: Mann-Kendall test, Sen's slope, linear trend, STL decomposition, "
            "change-point detection, Getis-Ord Gi* hotspot direction, and spike counting.\n\n"
            "KEY PRINCIPLE — match your answer to what the question asks:\n"
            "  - 'perform linear analysis / calculate linear trend' → use analysis_compute_linear_trend; "
            "report the slope value and direction. Statistical significance tests (Mann-Kendall) are "
            "supplementary: their 'no trend' label refers to p-value threshold, not a zero slope.\n"
            "  - 'count spikes / anomalies' → use analysis_count_spikes_from_values; report the count.\n"
            "  - 'test significance / detect monotonic trend' → use analysis_mann_kendall_test; "
            "its result is authoritative for that specific question type.\n"
            "Always let the question's explicit task determine which tool's output is the final answer."
        ),
        "perception": (
            "Vision Expert (视觉与感知专家). "
            "Your tools start with 'perception_'. "
            "You specialise in high-resolution RGB deep learning and morphology: "
            "SAM2 segmentation, RemoteCLIP, object detection, threshold segmentation, "
            "and bounding-box operations."
        ),
    }

    for category, tools in cat_map.items():
        if not tools:
            continue

        # ★ 差异化经验格式化
        expert_exps  = role_experiences.get(category, {})
        exp_text     = _format_role_experiences(category, expert_exps)

        role_desc    = expert_descriptions.get(category, f"Expert '{category}'.")

        collaborative_prompt = global_sys_prompt + f"""

        --- EXPERT PROTOCOL ---
        You are the {role_desc}

        COMMON TOOLS (prefix: common_) are also available to you — use them freely for
        file discovery, arithmetic, unit conversion, and array utilities WITHOUT transferring
        to another expert.

        CRITICAL RULES:
        1. NO HALLUCINATION: NEVER attempt to use a tool that does not belong to you.
        2. DO NOT GUESS FILE NAMES: If you only have a directory path on the Blackboard,
           you MUST use `common_get_filelist` to get exact file names first.

        3. BLACKBOARD MECHANISM: When you successfully extract data or paths, save it using EXACTLY:
           <Blackboard>
           {{"variable_name": "value_or_path"}}
           </Blackboard>

        4. HANDSHAKE PROTOCOL (CRITICAL):
           - If you have COMPLETELY fulfilled the instruction, end your final message with
             the exact tag: [STEP_COMPLETE]
           - If you lack tools or encountered an unfixable error, output EXACTLY:
             [TRANSFER: correct_expert_name] or [TRANSFER: supervisor]

        5. BREAK LOOPS: If you are stuck, output [TRANSFER: supervisor] immediately.
        {exp_text}
        """

        agent = create_react_agent(
            model=llm,
            tools=tools,
            state_modifier=collaborative_prompt
        )
        agents[category] = agent

    return agents


# =========================================================
# Workflow 构建（含 Supervisor 经验注入 + RAG 检索注入）
# =========================================================
def build_workflow(llm, agents: dict, role_experiences=None, rag_retriever=None):
    """
    构建 LangGraph 多智能体工作流。

    Args:
        llm:             ChatOpenAI 实例
        agents:          {role_name: compiled_react_agent}
        role_experiences: GRPO 经验池 {role: {id: rule_text}}
                          supervisor 角色的经验将注入到规划 prompt
        rag_retriever:   PlanRAGRetriever 实例（可选）
                         有内容时在 Supervisor 规划阶段检索相似历史计划并注入
    """
    agents_keys = list(agents.keys())

    # ── 预提取 supervisor 经验文本（闭包内复用，避免每次调用重复计算）──
    _sup_exp_text = _format_role_experiences(
        "supervisor",
        (role_experiences or {}).get("supervisor", {})
    )

    # ── supervisor 经验提示头（有内容时插入，无内容时空字符串）──────────
    _sup_exp_block = (
        f"\n{_sup_exp_text}\n" if _sup_exp_text else ""
    )

    # =========================================================
    async def supervisor_node(state: AgentState):
        messages      = state.get("messages", [])
        last_message  = messages[-1] if messages else None
        last_msg_content = str(last_message.content) if last_message else ""

        plan          = state.get("global_plan", [])
        current_step  = state.get("current_step", 0)
        workspace     = state.get("shared_workspace", {})
        retry_count   = state.get("retry_count", 0)

        # ── 1. 终结条件检测 ─────────────────────────────────────
        if isinstance(last_message, AIMessage):
            if re.search(r'<Answer>.*?</Answer>', last_msg_content, re.IGNORECASE | re.DOTALL) or \
               re.search(r'<Answer>\s*[A-Za-z]', last_msg_content, re.IGNORECASE):
                print("[DEBUG] Supervisor detected final answer. Terminating graph.")
                return {"next": "FINISH", "retry_count": 0}

        # ── 2. 提取黑板更新 ─────────────────────────────────────
        bb_updates = {}
        bb_matches = re.findall(
            r'<Blackboard>(.*?)</Blackboard>', last_msg_content, re.DOTALL | re.IGNORECASE
        )
        if bb_matches:
            try:
                bb_updates = json.loads(bb_matches[-1].strip())
                print(f"[DEBUG] Blackboard updated: {bb_updates}")
            except Exception as e:
                print(f"[DEBUG] Failed to parse Blackboard JSON: {e}")

        current_workspace = workspace.copy()
        if bb_updates:
            current_workspace.update(bb_updates)

        # ── 3. 动态覆盖与熔断 ───────────────────────────────────
        shortcut_match = re.search(
            r"\[TRANSFER:\s*([a-zA-Z_]+)\]", last_msg_content, re.IGNORECASE
        )
        if shortcut_match:
            requested = shortcut_match.group(1).lower()
            if requested in agents_keys:
                print(f"[DEBUG] Plan overridden! Dynamic transfer to: {requested}")
                return {"shared_workspace": bb_updates, "next": requested, "retry_count": 0}
            elif requested == "supervisor":
                if "fatal error" in last_msg_content.lower() or \
                   "recursion" in last_msg_content.lower():
                    print(f"[DEBUG] 🚨 ABORTION: Expert crashed. Fast-forward to synthesis.")
                    current_step = len(plan) + 1
                else:
                    print(f"[DEBUG] Normal handover. Supervisor advances plan.")
                    current_step += 1
                retry_count = 0

        # ── 4. ★ 生成全局计划（含 RAG + Supervisor 经验注入）────────
        if not plan:
            print("[DEBUG] Phase 1: Supervisor creating Global Plan...")

            # ★ RAG 检索相似历史计划
            query_text  = messages[0].content if messages else ""
            rag_section = ""
            if rag_retriever is not None:
                try:
                    rag_section = rag_retriever.format_for_prompt(query_text)
                    if rag_section:
                        print(f"[RAG] Injected {rag_retriever.top_k} similar plans into Supervisor prompt.")
                except Exception as e:
                    print(f"[RAG] Warning: retrieval failed: {e}")

            prompt = f"""
Analyze the user's Earth observation query and create a step-by-step execution plan.

Available Experts:
- 'data_ops'             : Early image processing — radiometric correction, cloud masking,
                           image subtract/divide, grayscale-to-colormap. Tools: dataops_*
- 'geophysics'           : All spectral indices (NDVI, EVI, TVDI) AND geophysical inversions
                           (LST, soil moisture, sea-ice, turbidity). Tools: index_*
- 'raster_stats'         : Heavy pixel-level statistics, fire/hotspot detection,
                           area & intersection calculation. Tools: raster_*
- 'time_spatial_analyst' : Mann-Kendall, Sen's slope, STL, change-point, Getis-Ord Gi*.
                           Works on pre-computed value series ONLY. Tools: analysis_*
- 'perception'           : Deep-learning RGB analysis — SAM2, RemoteCLIP,
                           object detection, threshold segmentation. Tools: perception_*

Note: ALL experts share common_ tools (file discovery, arithmetic, unit conversion).
Do NOT plan a separate step just for file listing or basic math.

{rag_section}
{_sup_exp_block}

Query: {query_text}

OUTPUT FORMAT:
You MUST output ONLY a valid JSON array of objects, wrapped in ```json ... ``` tags.
Example:
```json
[
  {{"expert": "data_ops",    "instruction": "Apply radiometric correction and cloud mask."}},
  {{"expert": "geophysics",  "instruction": "Calculate NDVI and LST, then derive TVDI."}},
  {{"expert": "raster_stats","instruction": "Compute spatial mean of TVDI across the AOI."}}
]
```
"""
            try:
                plan_msg      = await llm.ainvoke(prompt)
                plan_text     = plan_msg.content
                json_match    = re.search(
                    r'```(?:json)?\s*(.*?)\s*```', plan_text, re.DOTALL | re.IGNORECASE
                )
                plan_json_str = json_match.group(1) if json_match else plan_text.strip()
                plan_raw      = json.loads(plan_json_str)

                plan = []
                for i, s in enumerate(plan_raw):
                    expert      = s.get("expert", s.get("Expert", "raster_stats")).lower()
                    instruction = s.get("instruction", s.get("Instruction", str(s)))
                    plan.append({"step": i + 1, "expert": expert, "instruction": instruction})

                print(f"[DEBUG] Global Plan: {[s['expert'] for s in plan]}")
                first_expert = plan[0]["expert"] if plan[0]["expert"] in agents_keys else "raster_stats"
                return {
                    "global_plan":      plan,
                    "current_step":     1,
                    "shared_workspace": bb_updates,
                    "next":             first_expert,
                    "retry_count":      0,
                }
            except Exception as e:
                print(f"[DEBUG] Planning failed: {e}. Falling back to raster_stats.")
                return {
                    "global_plan":  [{"step": 1, "expert": "raster_stats",
                                      "instruction": "Find files and analyse data."}],
                    "current_step": 1,
                    "next":         "raster_stats",
                    "retry_count":  0,
                }

        # ── 5. 严格状态机推进（防死锁）─────────────────────────────
        if current_step <= len(plan):
            if not shortcut_match:
                if "[STEP_COMPLETE]" in last_msg_content:
                    print(f"[DEBUG] Handshake received. Step {current_step} completed.")
                    current_step += 1
                    retry_count   = 0
                else:
                    retry_count += 1
                    if retry_count >= 2:
                        print(f"[DEBUG] ⚠️ Expert ignored tags {retry_count}x! Force advancing.")
                        current_step += 1
                        retry_count   = 0
                    else:
                        print(f"[DEBUG] Missing [STEP_COMPLETE]. Re-prompting (Attempt {retry_count}).")

        if current_step <= len(plan):
            next_expert = plan[current_step - 1]["expert"]
            if next_expert not in agents_keys:
                next_expert = "raster_stats"
            print(f"[DEBUG] Step {current_step}: → {next_expert}")
            return {
                "current_step":     current_step,
                "shared_workspace": bb_updates,
                "next":             next_expert,
                "retry_count":      retry_count,
            }

        # ── 6. 计划耗尽 → 综合作答阶段 ──────────────────────────────
        print("[DEBUG] Plan exhausted. Synthesizing final answer from Blackboard...")
        synthesis_prompt = f"""
The global execution plan is complete or was aborted.

Original Query: {messages[0].content}

CURRENT BLACKBOARD DATA:
{json.dumps(current_workspace, indent=2, ensure_ascii=False)}

Based on the original query and the data gathered in the blackboard, provide the final multiple-choice answer.
You MUST output your final choice exactly as: <Answer>Choice</Answer> (e.g. <Answer>A</Answer>)
If the data is incomplete due to errors, make your best educated guess.
"""
        response = await llm.ainvoke(synthesis_prompt)
        return {
            "messages":         [AIMessage(content=response.content)],
            "shared_workspace": bb_updates,
            "next":             "supervisor",
            "retry_count":      0,
        }

    # =========================================================
    async def expert_node(state: AgentState):
        expert_name  = state["next"]
        agent        = agents[expert_name]

        plan         = state.get("global_plan", [])
        current_step = state.get("current_step", 0)
        workspace    = state.get("shared_workspace", {})
        retry_count  = state.get("retry_count", 0)

        instruction_idx = current_step - 1 if current_step > 0 else 0
        instruction = (
            plan[instruction_idx]["instruction"]
            if 0 <= instruction_idx < len(plan)
            else "Analyze data based on previous steps."
        )

        print(f"[DEBUG] Expert '{expert_name}' executing Step {current_step}...")

        is_retry = retry_count > 0

        if is_retry:
            context_prompt = f"""[SYSTEM WARNING to {expert_name}]
You just responded but forgot to include the necessary protocol tag.
- If you have fully completed the instruction '{instruction}', output EXACTLY: [STEP_COMPLETE]
- If you need another expert's help, output EXACTLY: [TRANSFER: expert_name]
- If you are completely stuck, output EXACTLY: [TRANSFER: supervisor]
"""
        else:
            context_prompt = f"""[SYSTEM DISPATCH: STEP {current_step}]
You are the '{expert_name}' expert.
Your specific instruction for this step: {instruction}

--- CURRENT BLACKBOARD DATA ---
{json.dumps(workspace, indent=2, ensure_ascii=False)}
-------------------------------

1. Check the Blackboard. Do you have what you need?
   Use `common_get_filelist` to discover files without transferring.
2. If yes, execute your tools.
3. When FULLY COMPLETED, write new findings with <Blackboard>...</Blackboard>
   and end your response with EXACTLY: [STEP_COMPLETE]
4. If you truly lack the right tools, output EXACTLY: [TRANSFER: correct_expert_name]
"""

        try:
            result = await agent.ainvoke(
                {"messages": state["messages"] + [HumanMessage(content=context_prompt)]},
                config={"recursion_limit": 40}
            )

            original_msg_count = len(state["messages"])
            new_messages       = list(result["messages"][original_msg_count:])

            if new_messages:
                final_output = new_messages[-1]
                content      = str(final_output.content)

                if isinstance(final_output, AIMessage):
                    if ("[" in content or "<Blackboard>" in content) and \
                       hasattr(final_output, 'tool_calls'):
                        final_output.tool_calls = []

                has_tag = "[STEP_COMPLETE]" in content or "[TRANSFER:" in content

                if not has_tag and len(new_messages) >= 15:
                    error_count = sum(
                        1 for msg in new_messages
                        if "Error" in str(msg.content) or "Exception" in str(msg.content)
                    )
                    if error_count >= 3:
                        print(f"[DEBUG] ⚠️ '{expert_name}' error loop ({error_count}x). Aborting.")
                        new_messages.append(AIMessage(
                            content=f"Fatal error: Expert '{expert_name}' hit error loop. "
                                    f"[TRANSFER: supervisor]"
                        ))
                    elif len(new_messages) >= 35:
                        print(f"[DEBUG] ⚠️ '{expert_name}' exceeded message limit. Aborting.")
                        new_messages.append(AIMessage(
                            content=f"Fatal error: Expert '{expert_name}' computation too long. "
                                    f"[TRANSFER: supervisor]"
                        ))

            # ★ 显式写入专家身份，供轨迹分析使用
            for msg in new_messages:
                if isinstance(msg, AIMessage) and not getattr(msg, 'name', None):
                    msg.name = expert_name

            print(f"[DEBUG] '{expert_name}' finished. {len(new_messages)} new messages.")
            return {"messages": new_messages}

        except Exception as e:
            print(f"[DEBUG] ⚠️ Exception in '{expert_name}': {e}. Triggering abort.")
            return {"messages": [AIMessage(
                content=f"Fatal error (exception): Expert {expert_name} error: {e}. "
                        f"[TRANSFER: supervisor]"
            )]}

    # ── 图构建 ──────────────────────────────────────────────────────
    workflow = StateGraph(AgentState)
    workflow.add_node("supervisor", supervisor_node)

    for name in agents_keys:
        workflow.add_node(name, expert_node)
        workflow.add_edge(name, "supervisor")

    workflow.set_entry_point("supervisor")

    route_map = {k: k for k in agents_keys}
    route_map["FINISH"]     = END
    route_map["supervisor"] = "supervisor"

    workflow.add_conditional_edges("supervisor", lambda x: x["next"], route_map)

    return workflow.compile()