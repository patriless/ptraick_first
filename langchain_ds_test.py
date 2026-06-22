"""
Multi-Agent EarthAgent 推理评测入口
=====================================

四种评测模式：
  baseline      — 无经验、无 RAG（纯多智能体基线）
  grpo          — 注入 GRPO 角色经验，无 RAG
  rag           — 无 GRPO 经验，仅启用 RAG 计划检索
  grpo_rag      — GRPO 经验 + RAG 计划检索（完整增强）

★ 参数读取优先级（高 → 低）：
  命令行显式参数 > --config JSON 字段 > 代码内置默认值

  因此推荐的用法是：始终带上 --config（提供 langchain_config_path、
  rag_dir、embed_model、eval_output_dir 等基础配置），再用
  --mode / --run_all_modes 控制运行哪种模式。
  --config 里的 output_dir + exp_id 会被用来自动定位经验文件
  （output_dir/exp_id_enhanced_config.json），无需手动传 --experience_file。

用法（推荐：始终带 --config）：
  # 一次跑完四种模式
 python langchain_ds_test.py \\
      --config deepseek_config_eval.json \\
      --run_all_modes

  # 单独跑某一种模式
  python langchain_ds_test.py --config deepseek_config_eval.json --mode baseline
  python langchain_ds_test.py --config deepseek_config_eval.json --mode grpo
  python langchain_ds_test.py --config deepseek_config_eval.json --mode rag
  python langchain_ds_test.py --config deepseek_config_eval.json --mode grpo_rag

用法（不带 --config，手动传入所有参数）：
  # 四种模式全跑
  python langchain_ds_test.py \\
      --langchain_config ./agent/config_deepseek.json \\
      --experience_file  ./path/enhanced_config.json \\
      --rag_dir          ./path/chroma_db \\
      --embed_model      ./models/all-MiniLM-L6-v2 \\
      --run_all_modes

  # 单独跑 rag 模式
  python langchain_ds_test.py \\
      --langchain_config ./agent/config_deepseek.json \\
      --rag_dir ./path/chroma_db \\
      --mode rag

  # 单独跑 grpo 模式
  python langchain_ds_test.py \\
      --langchain_config ./agent/config_deepseek.json \\
      --experience_file ./path/enhanced_config.json \\
      --mode grpo

用法（不带 --mode / --run_all_modes，根据传入参数自动推断，兼容旧用法）：
  python langchain_ds_test.py --config ...                          # → baseline
  python langchain_ds_test.py --config ... --experience_file ...    # → grpo
  python langchain_ds_test.py --config ... （config内有rag_dir）   # → rag
  python langchain_ds_test.py --config ... --rag_dir ...            # → grpo_rag（若也有经验）

输出目录结构（每个模式独立子目录）：
  evaluate_langchain/
  ├── deepseek-chat_baseline_26-03-21_10-00/
  │   ├── out/                ← 工具输出的 TIFF 等文件（每模式独立）
  │   ├── results_summary.json
  │   ├── *_langchain.log
  │   └── *_langchain.chat
  ├── deepseek-chat_grpo_26-03-21_10-30/
  ├── deepseek-chat_rag_26-03-21_11-00/
  └── deepseek-chat_grpo_rag_26-03-21_11-30/
"""

import os
os.environ["GTIFF_SRS_SOURCE"] = "EPSG"

import sys
import json
import re
import logging
import asyncio
import argparse
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from logging.handlers import RotatingFileHandler

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
 
from multiagent import get_mcp_client, categorize_tools, build_agents, build_workflow

try:
    from rag_retriever import PlanRAGRetriever
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("[WARN] rag_retriever 未找到，RAG 功能将被禁用。")

# ── GDAL / PROJ 修复 ──────────────────────────────────────────────────
conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix:
    os.environ["PROJ_LIB"]  = os.path.join(conda_prefix, "share/proj")
    os.environ["GDAL_DATA"] = os.path.join(conda_prefix, "share/gdal")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# =========================================================
# 全局常量
# =========================================================
# 四种合法模式名（顺序即 run_all_modes 的执行顺序）
ALL_MODES = ["baseline", "grpo", "rag", "grpo_rag"]

DEFAULTS = {
    "model_name":       "deepseek-chat",
    "langchain_config": "./agent/config_deepseek.json",
    "questions":        248,
    "use_autoplanning": False,
    "experience_file":  None,
    "rag_dir":          None,
    "rag_top_k":        3,
    "embed_model":      "all-MiniLM-L6-v2",
    "output_base":      "./evaluate_langchain",
}

sys_prompt = (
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


# =========================================================
# 命令行参数
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent EarthAgent 推理评测（四模式）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Eval config JSON 路径（deepseek_config_eval_*.json）。"
             "若提供，自动推断经验文件、RAG 路径、测试题目范围。",
    )
    parser.add_argument(
        "--langchain_config", type=str, default=DEFAULTS["langchain_config"],
        help=f"Agent LLM 配置 JSON (default: {DEFAULTS['langchain_config']})",
    )
    parser.add_argument(
        "--questions", type=int, default=DEFAULTS["questions"],
        help=f"评测题目数 (default: {DEFAULTS['questions']})",
    )
    parser.add_argument(
        "--use_autoplanning", action="store_true", default=DEFAULTS["use_autoplanning"],
        help="使用 AP 模式（默认 IF 模式）",
    )
    parser.add_argument(
        "--experience_file", type=str, default=DEFAULTS["experience_file"],
        help="GRPO 经验文件路径（enhanced_config.json）。grpo / grpo_rag 模式必须提供。",
    )
    parser.add_argument(
        "--rag_dir", type=str, default=DEFAULTS["rag_dir"],
        help="ChromaDB 向量库目录。rag / grpo_rag 模式必须提供。",
    )
    parser.add_argument(
        "--rag_top_k", type=int, default=DEFAULTS["rag_top_k"],
        help=f"RAG 检索数量 (default: {DEFAULTS['rag_top_k']})",
    )
    parser.add_argument(
        "--embed_model", type=str, default=None,
        help=(
            "句向量模型路径或名称，用于 RAG 向量检索。"
            "不传时从 --config 的 embed_model 字段读取，"
            f"最终兜底值为 {DEFAULTS['embed_model']}。"
            "本地模型示例：./models/all-MiniLM-L6-v2"
        ),
    )
    parser.add_argument(
        "--output_base", type=str, default=DEFAULTS["output_base"],
        help=f"结果输出根目录 (default: {DEFAULTS['output_base']})",
    )
    # ★ 新增：指定单个模式
    parser.add_argument(
        "--mode", type=str, default=None,
        choices=ALL_MODES,
        help=(
            "单独运行某一评测模式。可选：baseline / grpo / rag / grpo_rag。"
            "与 --run_all_modes 互斥，两者同时给出时 --run_all_modes 优先。"
        ),
    )
    # ★ 升级：run_all_modes 现在跑四种模式
    parser.add_argument(
        "--run_all_modes", action="store_true", default=False,
        help="依次运行全部四种模式：baseline → grpo → rag → grpo_rag",
    )
    return parser.parse_args()


# =========================================================
# 日志初始化
# =========================================================
def init_logging(output_dir: Path, model_name: str, mode_tag: str):
    output_dir.mkdir(parents=True, exist_ok=True)

    class JsonFormatter(logging.Formatter):
        def format(self, record):
            # ★ Fix(问题9): 原来假设 record.args 总是 (question_id, conversations, answer)
            # 三元组，但超时异常路径调用格式不同，会导致 IndexError。
            # 现在安全地按位置取值，不足时用默认值兜底。
            args = record.args if record.args else ()
            if isinstance(args, tuple):
                question_index = args[0] if len(args) > 0 else "unknown"
                conversations  = args[1] if len(args) > 1 else []
                final_answer   = args[2] if len(args) > 2 else None
            else:
                question_index = str(args)
                conversations  = []
                final_answer   = None
            return json.dumps({
                "question_index": question_index,
                "timestamp":      self.formatTime(record, self.datefmt),
                "conversations":  conversations,
                "final_answer":   final_answer,
            }, ensure_ascii=False, indent=4)

    log_name = f"{model_name}_{mode_tag}"
    logger   = logging.getLogger(f"text_logger_{mode_tag}_{id(output_dir)}")
    logger.setLevel(logging.INFO)
    handler  = RotatingFileHandler(output_dir / f"{log_name}_langchain.log")
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)

    chat_log_path = output_dir / f"{log_name}_langchain.chat"
    return logger, chat_log_path


def save_chat_message(chat_log_path: Path, message_data: dict):
    import uuid
    record = {
        "__module__": "langchain.schema.messages",
        "__name__":   "ChatMessage",
        "id":         str(uuid.uuid4()).replace('-', ''),
        "name":       message_data.get('name', 'langchain_agent'),
        "role":       message_data.get('role', 'assistant'),
        "content":    message_data.get('content', []),
        "metadata":   message_data.get('metadata', None),
        "timestamp":  datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(chat_log_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


# =========================================================
# LLM / MCP 加载
# =========================================================
def load_llm_only(config_path: str):
    """
    加载 LLM 和 MCP 服务器模板。
    MCP 的 out 路径保留原始占位符（tmp/tmp/out），
    由 remap_mcp_out() 在每个模式启动时替换为该模式的专属目录。
    """
    with open(config_path, 'r') as f:
        config = json.load(f)

    mc = config['models'][0]
    llm_kwargs = {
        'model':           mc['model_name'],
        'api_key':         mc['api_key'],
        'base_url':        mc['client_args']['base_url'],
        'temperature':     0.1,
        'request_timeout': 120,
    }
    if 'generate_args' in mc:
        llm_kwargs['extra_body'] = mc['generate_args']
    llm = ChatOpenAI(**llm_kwargs)

    mcp_template = {}
    for sname, scfg in config['mcpServers'].items():
        normalized = []
        for arg in scfg['args']:
            if arg.startswith('tools/'):
                normalized.append('agent/' + arg)
            else:
                normalized.append(arg)
        mcp_template[sname] = {
            "command": scfg['command'], "args": normalized, "transport": "stdio"
        }

    return llm, mcp_template


def remap_mcp_out(mcp_template: dict, out_dir: Path) -> dict:
    """把 MCP 模板里的 tmp/tmp/out 替换为本模式专属的 out 目录。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for sname, scfg in mcp_template.items():
        new_args = [
            str(out_dir) if 'tmp/tmp/out' in arg else arg
            for arg in scfg['args']
        ]
        result[sname] = {
            "command": scfg['command'], "args": new_args, "transport": "stdio"
        }
    return result


# =========================================================
# Agent 创建
# =========================================================
async def create_agent(llm, mcp_servers, role_experiences, rag_retriever):
    # ★ 修复：每种模式使用独立的 MCP client，而不是走 get_mcp_client 单例。
    # 单例会导致 run_all_modes 时后三种模式复用第一种模式（baseline）的 out 路径，
    # 工具输出全写到 baseline/out/ 下，后三种模式的 out 目录始终为空。
    client = MultiServerMCPClient(mcp_servers)
    tools   = await client.get_tools()
    print(f"[Agent] Loaded {len(tools)} tools.")
    cat_map = categorize_tools(tools)
    agents  = build_agents(llm, cat_map, sys_prompt, role_experiences or {})
    app     = build_workflow(llm, agents, role_experiences or {}, rag_retriever=rag_retriever)
    return app, client


# =========================================================
# 题目加载
# =========================================================
def load_questions(
    json_path: str = './benchmark/question.json',
    use_autoplanning: bool = False,
    limit: int = 248,
    question_ids: list = None,
) -> list:
    """
    加载评测题目。
    question_ids 不为 None 时只加载白名单中的题（忽略 limit）。
    """
    with open(json_path, 'r') as f:
        raw = json.load(f)

    qid_set = set(str(q) for q in question_ids) if question_ids else None
    out = []
    for qid, qinfo in raw.items():
        if qid_set is not None and qid not in qid_set:
            continue
        evals    = qinfo.get('evaluation', [])
        if_eval  = next((e for e in evals
                         if e.get('type', '').lower() == 'instruction following'), None)
        ap_eval  = next((e for e in evals
                         if e.get('type', '').lower() == 'autonomous planning'), None)
        target   = ap_eval if use_autoplanning else if_eval
        fallback = if_eval if use_autoplanning else ap_eval
        if target is None:
            target = fallback
        if target is None:
            continue
        data = target.get('data') or (fallback.get('data') if fallback else None)
        if data is None:
            continue
        out.append({
            "question_id": qid,
            "question":    target.get('question', ''),
            "data":        data,
            "choices":     qinfo.get('choices', None),
        })

    return out if qid_set is not None else out[:limit]


# =========================================================
# 答案提取
# =========================================================
def extract_answer(response: dict) -> str:
    for msg in reversed(response.get("messages", [])):
        if hasattr(msg, 'type') and msg.type == 'ai':
            content = msg.content or ""
            m = re.search(r'<Answer>\s*([A-G])', content, re.IGNORECASE)
            if m:
                return m.group(1).upper()
            if content.strip():
                return content.strip()
    return "No answer found"


# =========================================================
# 单题处理
# =========================================================
async def handle_question(agent, question: dict, chat_log_path: Path, logger) -> str:
    try:
        query = question['question'] + "\n" + question['data']
        if question.get('choices'):
            query += '\n' + '\n'.join([
                f"{chr(ord('A') + i)}.{c}"
                for i, c in enumerate(question['choices'])
            ])

        full_query = f"{sys_prompt}\n\nQuestion: {query}"
        response   = await asyncio.wait_for(
            agent.ainvoke(
                {"messages": [HumanMessage(content=full_query)]},
                config={"recursion_limit": 50, "max_execution_time": 300},
            ),
            timeout=2000,  # ★ Fix：加超时保护，防止 MCP 工具卡死导致评测永久阻塞
        )
        final_answer = extract_answer(response)
        conversation = []

        for msg in response.get("messages", []):
            if not hasattr(msg, 'type'):
                continue
            if msg.type == 'human':
                conversation.append({"role": "user", "content": msg.content})
                save_chat_message(chat_log_path, {
                    "name": "user", "role": "user", "content": msg.content,
                    "metadata": {"question_id": question['question_id']},
                })
            elif msg.type == 'ai':
                ac = []
                if msg.content and msg.content.strip():
                    ac.append({"type": "text", "content": msg.content})
                if hasattr(msg, 'additional_kwargs') and 'tool_calls' in msg.additional_kwargs:
                    for tc in msg.additional_kwargs['tool_calls']:
                        try:
                            args = json.loads(tc['function']['arguments']) \
                                if isinstance(tc['function']['arguments'], str) \
                                else tc['function']['arguments']
                        except Exception:
                            args = tc['function']['arguments']
                        ac.append({"name": tc['function']['name'], "input": args})
                if ac:
                    conversation.append({"role": "assistant", "content": ac})
                    save_chat_message(chat_log_path, {
                        "name": question['question_id'], "role": "assistant",
                        "content": ac, "metadata": None,
                    })
            elif msg.type == 'tool':
                save_chat_message(chat_log_path, {
                    "name": "system", "role": "system",
                    "content": [{
                        "type":   "tool_result",
                        "id":     getattr(msg, 'tool_call_id', 'unknown'),
                        "output": [{"type": "text", "text": str(msg.content),
                                    "annotations": None, "meta": None}],
                        "name":   msg.name,
                    }],
                    "metadata": None,
                })

        logger.info("Chat Content", question['question_id'], conversation, final_answer)
        print(f"  [{question['question_id']}] → {final_answer}")
        return final_answer

    except asyncio.TimeoutError:
        # ★ Fix：超时单独处理，返回固定值而不是崩溃
        qid = question.get('question_id', '?')
        err = f"Timeout Q{qid}: agent exceeded 360s"
        print(err)
        logger.info(qid, [], err)
        return "Timeout"
    except Exception as e:
        err = f"Error Q{question['question_id']}: {e}"
        print(err)
        logger.info(question['question_id'], [], err)
        return f"Error: {e}"


# =========================================================
# 单模式评测
# =========================================================
async def run_single_mode(
    mode_tag:         str,
    role_experiences: dict,
    rag_retriever,
    questions:        list,
    llm,
    mcp_template:     dict,
    output_base:      str,
    model_name:       str,
):
    """
    跑一次完整评测，保存结果到独立子目录。
    工具输出（TIFF 等）放在该模式子目录的 out/ 下，四种模式互不干扰。

    mode_tag 取值：baseline / grpo / rag / grpo_rag
    """
    timestamp  = datetime.now().strftime('%y-%m-%d_%H-%M')
    output_dir = Path(output_base) / f"{model_name}_{mode_tag}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 把 MCP out 路径重映射到本模式专属目录
    out_dir  = output_dir / 'out'
    mode_mcp = remap_mcp_out(mcp_template, out_dir)

    logger, chat_log_path = init_logging(output_dir, model_name, mode_tag)

    # 打印本次模式摘要
    exp_count = sum(len(v) for v in role_experiences.values())
    rag_info  = (
        f"enabled ({rag_retriever.count()} entries)"
        if rag_retriever else "disabled"
    )
    print(f"\n{'='*60}")
    print(f"模式:         {mode_tag}")
    print(f"GRPO 经验:    {exp_count} 条规则" if exp_count else "GRPO 经验:    无（baseline / rag 模式）")
    print(f"RAG:          {rag_info}")
    print(f"输出目录:     {output_dir}")
    print(f"工具out目录:  {out_dir}")
    print(f"{'='*60}")

    agent, client = await create_agent(llm, mode_mcp, role_experiences, rag_retriever)

    results = []
    try:
        for question in tqdm(questions, desc=f"[{mode_tag}]"):
            answer = await handle_question(agent, question, chat_log_path, logger)
            results.append({"question_id": question['question_id'], "answer": answer})
            await asyncio.sleep(1)
    finally:
        if hasattr(client, 'close'):
            await client.close()

    results_path = output_dir / "results_summary.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"[{mode_tag}] 完成！结果: {results_path}")
    return results


# =========================================================
# RAG 初始化辅助（避免重复代码）
# =========================================================
def _build_rag(rag_dir: str, embed_model: str, top_k: int, mode_tag: str):
    """
    尝试初始化 PlanRAGRetriever。
    rag_dir 为空或 RAG_AVAILABLE=False 时返回 None。
    """
    if not rag_dir:
        return None
    if not RAG_AVAILABLE:
        print(f"[WARN] RAG 依赖未安装，{mode_tag} 模式将跳过 RAG。")
        return None
    retriever = PlanRAGRetriever(
        persist_dir = rag_dir,
        embed_model = embed_model,
        top_k       = top_k,
        enabled     = True,
    )
    print(f"[RAG] ({mode_tag}) 初始化完成，DB entries: {retriever.count()}")
    return retriever


# =========================================================
# Main
# =========================================================
async def main():
    args = parse_args()

    # ══════════════════════════════════════════════════════
    # Step 1: 读取 --config eval 配置文件（若提供）
    # 优先级：命令行显式参数 > eval_cfg 字段 > DEFAULTS
    # ══════════════════════════════════════════════════════
    eval_cfg          = {}
    experience_file   = args.experience_file
    rag_dir_override  = args.rag_dir
    eval_question_ids = None
    eval_q_count      = args.questions
    use_autoplanning  = args.use_autoplanning
    embed_model       = args.embed_model or DEFAULTS["embed_model"]  # 命令行 > config > 默认
    output_base       = args.output_base
    langchain_config  = args.langchain_config
    model_name        = DEFAULTS["model_name"]

    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.exists():
            print(f"[ERROR] --config 文件不存在: {cfg_path}")
            sys.exit(1)
        with open(cfg_path, 'r', encoding='utf-8') as f:
            eval_cfg = json.load(f)

        exp_id            = eval_cfg.get("exp_id", "")
        results_dir       = eval_cfg.get("output_dir", "")
        eval_question_ids = eval_cfg.get("eval_question_ids", None)
        eval_q_count      = eval_cfg.get("eval_questions", args.questions)
        use_autoplanning  = eval_cfg.get("use_autoplanning", args.use_autoplanning)
        # embed_model：命令行 > eval_cfg > DEFAULTS
        if args.embed_model is None:
            embed_model = eval_cfg.get("embed_model", DEFAULTS["embed_model"])

        # langchain_config：命令行显式传入时保持，否则读 eval_cfg
        if args.langchain_config == DEFAULTS["langchain_config"]:
            lc = eval_cfg.get("langchain_config_path", None)
            if lc:
                langchain_config = lc

        # rag_dir：命令行 > eval_cfg > None
        if rag_dir_override is None:
            rag_dir_override = eval_cfg.get("rag_dir", None) or None

        # output_base 从 eval_cfg 读
        if eval_cfg.get("eval_output_dir"):
            output_base = eval_cfg["eval_output_dir"]

        # 自动推断经验文件路径：尝试多种命名格式
        if experience_file is None and results_dir and exp_id:
            results_path = Path(results_dir)
            
            # 原有精确候选路径（优先尝试）
            _base_exp_id = exp_id.replace("_enhanced", "")
            _candidates = [
                results_path / f"{_base_exp_id}_enhanced_config.json",
                results_path / f"{exp_id}_enhanced_config.json",
            ]
            _found = next((p for p in _candidates if p.exists()), None)
            
            if _found:
                experience_file = str(_found)
                print(f"[Config] 自动找到经验文件: {experience_file}")
            else:
                # 模糊匹配：查找 results_dir 下任意以 _enhanced_config.json 结尾的文件
                fuzzy_matches = list(results_path.glob("*_enhanced_config.json"))
                if fuzzy_matches:
                    experience_file = str(fuzzy_matches[0])
                    print(f"[Config] 模糊匹配到经验文件: {experience_file}")
                else:
                    print(f"[Config] 未找到经验文件, 尝试路径: {[str(p) for p in _candidates]}")
                    print(f"         且在目录 {results_dir} 下未找到任何 *_enhanced_config.json 文件")
                    print(f"         → grpo / grpo_rag 模式将无法使用经验")
                    print(f"         → 如需使用经验, 请用 --experience_file 显式指定路径")

        # 打印摘要
        q_desc = (
            f"{len(eval_question_ids)} 道（测试集白名单 "
            f"ID {eval_question_ids[0]}~{eval_question_ids[-1]}）"
            if eval_question_ids
            else f"{eval_q_count} 道（全量）"
        )
        print(f"\n{'='*55}")
        print(f"🔍  EarthAgent 推理评测（四模式）")
        print(f"{'='*55}")
        print(f"  eval config:  {args.config}")
        print(f"  exp_id:       {exp_id}")
        print(f"  题目范围:     {q_desc}")
        print(f"  mode:         {'AP' if use_autoplanning else 'IF'}")
        print(f"  经验文件:     {experience_file or '无'}")
        print(f"  RAG 目录:     {rag_dir_override or 'disabled'}")
        print(f"  embed_model:  {embed_model}")
        print(f"  输出根目录:   {output_base}")
        print(f"{'='*55}\n")

    # ══════════════════════════════════════════════════════
    # Step 2: 加载 GRPO 经验文件
    # ══════════════════════════════════════════════════════
    role_experiences = {}
    rag_dir_from_exp = None

    if experience_file:
        exp_path = Path(experience_file)
        if exp_path.exists():
            with open(exp_path, 'r', encoding='utf-8') as f:
                exp_data = json.load(f)
            role_experiences = exp_data.get("role_experiences", {})
            rag_dir_from_exp = exp_data.get("rag_dir", None) or None
            total = sum(len(v) for v in role_experiences.values())
            print(f"[GRPO] 加载经验文件: {exp_path}")
            print(f"       共 {total} 条规则：" +
                  ", ".join(f"{r}:{len(e)}" for r, e in role_experiences.items()))
            if rag_dir_from_exp:
                print(f"       经验文件内嵌 rag_dir = {rag_dir_from_exp}")
        else:
            print(f"[WARN] 经验文件不存在: {exp_path}，grpo / grpo_rag 模式将使用空经验")
    elif not args.config:
        print("[INFO] 未提供经验文件")

    # rag_dir 优先级：命令行/eval_cfg > 经验文件内嵌
    rag_dir = rag_dir_override or rag_dir_from_exp

    # ══════════════════════════════════════════════════════
    # Step 3: 加载 LLM 和 MCP 模板
    # ══════════════════════════════════════════════════════
    llm, mcp_template = load_llm_only(langchain_config)

    # ══════════════════════════════════════════════════════
    # Step 4: 加载题目
    # ══════════════════════════════════════════════════════
    if eval_question_ids:
        questions = load_questions(
            use_autoplanning = use_autoplanning,
            question_ids     = eval_question_ids,
        )
        print(f"[Data] 测试集模式：{len(questions)} 道题（{'AP' if use_autoplanning else 'IF'} 模式）")
    else:
        questions = load_questions(
            limit            = eval_q_count,
            use_autoplanning = use_autoplanning,
        )
        print(f"[Data] 加载 {len(questions)} 道题目（{'AP' if use_autoplanning else 'IF'} 模式）")

    # ══════════════════════════════════════════════════════
    # Step 5: 运行评测
    # ══════════════════════════════════════════════════════

    # ── 公共参数包，传给 run_single_mode ───────────────────
    common = dict(
        questions    = questions,
        llm          = llm,
        mcp_template = mcp_template,
        output_base  = output_base,
        model_name   = model_name,
    )

    # ── 情形 A：run_all_modes — 依次跑全部四种模式 ──────────
    if args.run_all_modes:
        print("\n🔁  批量对比: baseline → grpo → rag → grpo_rag\n")

        # 模式 1：baseline（无经验、无 RAG）
        await run_single_mode(
            mode_tag="baseline", role_experiences={}, rag_retriever=None,
            **common,
        )

        # 模式 2：grpo（有经验、无 RAG）
        await run_single_mode(
            mode_tag="grpo", role_experiences=role_experiences, rag_retriever=None,
            **common,
        )

        # ★ Fix(问题2): rag 和 grpo_rag 模式共享同一个 RAG 实例，避免重复加载
        # embedding 模型（几百 MB），原代码调用 _build_rag 两次会加载两次。
        rag_shared = _build_rag(rag_dir, embed_model, args.rag_top_k, "shared")

        # 模式 3：rag（无经验、有 RAG）
        if rag_shared:
            await run_single_mode(
                mode_tag="rag", role_experiences={}, rag_retriever=rag_shared,
                **common,
            )
        else:
            print("[SKIP] rag 模式：rag_dir 未提供或 RAG 依赖缺失，跳过。")

        # 模式 4：grpo_rag（有经验 + 有 RAG）
        if rag_shared:
            await run_single_mode(
                mode_tag="grpo_rag", role_experiences=role_experiences,
                rag_retriever=rag_shared, **common,
            )
        else:
            print("[SKIP] grpo_rag 模式：rag_dir 未提供或 RAG 依赖缺失，跳过。")

        print(f"\n✅ 全部评测完成！结果目录: {output_base}/")
        return

    # ── 情形 B：--mode 显式指定单一模式 ────────────────────
    if args.mode:
        mode_tag = args.mode

        if mode_tag == "baseline":
            await run_single_mode(
                mode_tag="baseline", role_experiences={}, rag_retriever=None,
                **common,
            )

        elif mode_tag == "grpo":
            if not role_experiences:
                print("[WARN] grpo 模式：未加载到经验规则，将以空经验运行（等同 baseline）。")
            await run_single_mode(
                mode_tag="grpo", role_experiences=role_experiences, rag_retriever=None,
                **common,
            )

        elif mode_tag == "rag":
            rag_retriever = _build_rag(rag_dir, embed_model, args.rag_top_k, "rag")
            if not rag_retriever:
                print("[ERROR] rag 模式需要提供 --rag_dir 且安装 rag_retriever 依赖，退出。")
                sys.exit(1)
            await run_single_mode(
                mode_tag="rag", role_experiences={}, rag_retriever=rag_retriever,
                **common,
            )

        elif mode_tag == "grpo_rag":
            if not role_experiences:
                print("[WARN] grpo_rag 模式：未加载到经验规则，GRPO 部分将以空经验运行。")
            rag_retriever = _build_rag(rag_dir, embed_model, args.rag_top_k, "grpo_rag")
            if not rag_retriever:
                print("[ERROR] grpo_rag 模式需要提供 --rag_dir 且安装 rag_retriever 依赖，退出。")
                sys.exit(1)
            await run_single_mode(
                mode_tag="grpo_rag", role_experiences=role_experiences,
                rag_retriever=rag_retriever, **common,
            )

        print(f"\n✅ 评测完成！结果目录: {output_base}/")
        return

    # ── 情形 C：旧兼容模式 — 根据传入参数自动推断模式 ───────
    # 不带 --mode / --run_all_modes 时的兜底逻辑，保持向后兼容。
    rag_retriever = _build_rag(rag_dir, embed_model, args.rag_top_k, "auto")

    if not role_experiences and rag_retriever is None:
        mode_tag = "baseline"
    elif role_experiences and rag_retriever is None:
        mode_tag = "grpo"
    elif not role_experiences and rag_retriever is not None:
        mode_tag = "rag"
    else:
        mode_tag = "grpo_rag"

    print(f"[Auto] 根据输入参数自动推断模式: {mode_tag}")
    await run_single_mode(
        mode_tag=mode_tag, role_experiences=role_experiences,
        rag_retriever=rag_retriever, **common,
    )
    print(f"\n✅ 评测完成！结果目录: {output_base}/")


if __name__ == "__main__":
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