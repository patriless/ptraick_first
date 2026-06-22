"""
RAG Retriever for Multi-Agent EarthAgent
=========================================
功能：
  1. 将 reward=1.0 的成功轨迹的 global_plan 存入 ChromaDB 向量库
  2. 推理时根据当前问题检索最相似的历史成功计划，注入 Supervisor 规划 prompt
  3. 支持持久化 (persist_dir) 和纯内存模式
  4. 支持本地模型路径（离线环境）

依赖安装：
  pip install chromadb sentence-transformers

离线使用（无法访问 HuggingFace 时）：
  # 1. 在有网络的环境先下载模型（用镜像）
  HF_ENDPOINT=https://hf-mirror.com python -c "
  from sentence_transformers import SentenceTransformer
  SentenceTransformer('all-MiniLM-L6-v2').save('./models/all-MiniLM-L6-v2')
  "
  # 2. 在 deepseek_config.json 里设置：
  #    "embed_model": "./models/all-MiniLM-L6-v2"
"""

import json
import hashlib
from pathlib import Path
from typing import List, Dict, Optional


def _import_chroma():
    try:
        import chromadb
        from chromadb.config import Settings
        return chromadb, Settings
    except ImportError:
        raise ImportError("chromadb 未安装。请运行: pip install chromadb sentence-transformers")

def _import_embedder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer
    except ImportError:
        raise ImportError("sentence-transformers 未安装。请运行: pip install sentence-transformers")


class PlanRAGRetriever:
    """
    存储和检索成功规划轨迹的向量数据库封装。
    支持在线模型名（需联网）和本地模型路径（离线）。
    """

    COLLECTION_NAME = "earth_agent_plans"
    DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embed_model: str = DEFAULT_EMBED_MODEL,
        top_k: int = 3,
        enabled: bool = True,
    ):
        """
        Args:
            persist_dir: ChromaDB 持久化目录。None 表示纯内存模式。
            embed_model:  SentenceTransformer 模型名称 或 本地路径。
                         在线：'all-MiniLM-L6-v2'
                         离线：'./models/all-MiniLM-L6-v2'
            top_k:        每次检索返回的最相似计划数量。
            enabled:      False 时所有操作变为 no-op。
        """
        self.enabled = enabled
        self.top_k = top_k
        self._client = None
        self._collection = None
        self._embedder = None

        if not self.enabled:
            print("[RAG] RAG Retriever is DISABLED (ablation mode).")
            return

        chromadb, Settings = _import_chroma()
        SentenceTransformer = _import_embedder()

        # ── 加载 embedding 模型（支持本地路径）──────────────────
        local_path = Path(embed_model)
        if local_path.exists() and local_path.is_dir():
            print(f"[RAG] Loading embedding model from local path: {embed_model}")
            # 离线加载：禁止网络请求
            self._embedder = SentenceTransformer(
                str(local_path),
                local_files_only=True,
            )
        else:
            print(f"[RAG] Loading embedding model from HuggingFace: {embed_model}")
            print(f"[RAG] 提示：如网络不通，请先下载模型到本地，再将路径填入 deepseek_config.json 的 embed_model 字段")
            self._embedder = SentenceTransformer(embed_model)

        # ── 初始化 ChromaDB ──────────────────────────────────
        if persist_dir:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=persist_dir)
            print(f"[RAG] ChromaDB initialized (persistent) at: {persist_dir}")
        else:
            self._client = chromadb.EphemeralClient()
            print("[RAG] ChromaDB initialized (in-memory, ephemeral).")

        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[RAG] Collection '{self.COLLECTION_NAME}' ready. "
              f"Current entries: {self._collection.count()}")

    # ─────────────────────────────────────────────────────
    # 写入接口
    # ─────────────────────────────────────────────────────
    def add_successful_plan(
        self,
        question: str,
        plan: List[Dict],
        reward: float,
        question_id: Optional[str] = None,
    ) -> bool:
        if not self.enabled:
            return False
        if reward < 1.0:
            return False
        if not plan:
            return False

        doc_id = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
        if question_id:
            doc_id = f"{question_id}_{doc_id}"

        existing = self._collection.get(ids=[doc_id])
        if existing["ids"]:
            return False

        embedding = self._embedder.encode(question).tolist()
        self._collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[question],
            metadatas=[{
                "plan_json": json.dumps(plan, ensure_ascii=False),
                "reward": reward,
                "question_id": question_id or "",
            }],
        )
        print(f"[RAG] Stored plan for QID={question_id or doc_id} "
              f"(total: {self._collection.count()})")
        return True

    def add_batch(self, records: List[Dict]) -> int:
        if not self.enabled:
            return 0
        count = 0
        for rec in records:
            ok = self.add_successful_plan(
                question=rec["question"],
                plan=rec["plan"],
                reward=rec.get("reward", 1.0),
                question_id=rec.get("question_id"),
            )
            if ok:
                count += 1
        return count

    # ─────────────────────────────────────────────────────
    # 检索接口
    # ─────────────────────────────────────────────────────
    def retrieve(self, query: str) -> List[Dict]:
        if not self.enabled or self._collection.count() == 0:
            return []

        embedding = self._embedder.encode(query).tolist()
        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(self.top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            try:
                plan = json.loads(meta["plan_json"])
            except Exception:
                plan = []
            retrieved.append({
                "question": doc,
                "plan": plan,
                "distance": dist,
            })
        return retrieved

    def format_for_prompt(self, query: str) -> str:
        hits = self.retrieve(query)
        if not hits:
            return ""

        lines = ["--- SIMILAR SUCCESSFUL PLANS (for reference, do NOT copy blindly) ---"]
        for i, hit in enumerate(hits, 1):
            plan_str = " → ".join(
                f"{s['expert']}({s['instruction'][:60]}{'...' if len(s['instruction']) > 60 else ''})"
                for s in hit["plan"]
            )
            lines.append(f"Example {i} [similarity={1 - hit['distance']:.2f}]: {plan_str}")
        lines.append("---")
        return "\n".join(lines)

    # ─────────────────────────────────────────────────────
    # 工具方法
    # ─────────────────────────────────────────────────────
    def count(self) -> int:
        if not self.enabled or self._collection is None:
            return 0
        return self._collection.count()

    def load_from_rollout_logs(self, rollouts_dir: str) -> int:
        if not self.enabled:
            return 0
        rollouts_path = Path(rollouts_dir)
        total = 0
        for log_file in sorted(rollouts_path.glob("rollouts_epoch*.json")):
            try:
                with open(log_file, "r", encoding="utf-8") as f:
                    records = json.load(f)
                for rec in records:
                    if rec.get("reward", 0) >= 1.0 and rec.get("trajectory"):
                        plan = rec.get("successful_plan") or rec.get("global_plan")
                        if plan:
                            ok = self.add_successful_plan(
                                question=rec.get("question", ""),
                                plan=plan,
                                reward=rec["reward"],
                                question_id=str(rec.get("question_id", "")),
                            )
                            if ok:
                                total += 1
            except Exception as e:
                print(f"[RAG] Warning: Failed to load {log_file}: {e}")
        print(f"[RAG] Loaded {total} historical plans from {rollouts_dir}")
        return total