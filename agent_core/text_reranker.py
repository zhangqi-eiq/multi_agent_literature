# -*- coding: utf-8 -*-
"""
文本检索重排序模块（统一入口）
=========================================================
为所有检索脚本（interactive_search / pdf_text_index / pdf_text_image_index /
pdf_batch_index）提供统一的重排序接口：

    from text_reranker import get_reranker, rerank_with

    rr = get_reranker("cross")   # 或 "llm" / None
    final = rerank_with(rr, query, candidate_hits, top_k=3)

实现两种重排序策略（用 langchain 内置库）：
  1. CrossEncoderRerank  —— 本地 HuggingFace cross-encoder
       模型默认 BAAI/bge-reranker-base
       走 langchain_classic.retrievers.document_compressors.CrossEncoderReranker
       + langchain_community.cross_encoders.HuggingFaceCrossEncoder
  2. LLMRerank           —— DeepSeek（OpenAI 兼容协议）逐条打分
       走 langchain_openai.ChatOpenAI + PromptTemplate + StrOutputParser

输入约定：
  hits = [{"text": "...", "chunk_id": N, ...payload字段}, ...]
  返回的每个 hit 会多出 "rerank_score" 字段（不修改原对象）。
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import re
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 让 text_reranker.py 能 import agent_graph.llm_factory
# （text_reranker.py 在工程根目录，agent_graph 是子目录）
_AGENT_DIR = Path(__file__).resolve().parent / "agent_graph"
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))


def _should_use_factory(use_factory: Optional[bool] = None) -> bool:
    """自动检测是否走 llm_factory（与 query_rewriter.py 行为一致）。

    自动检测逻辑：
      - 如果 llm_factory 可用且 backend='ollama'，返回 True（省钱）
      - 否则返回 False（走旧 DeepSeek key_file 逻辑）
    """
    if use_factory is not None:
        return use_factory
    try:
        from llm_factory import get_backend
        return get_backend() == "ollama"
    except ImportError:
        return False


# ============================================================
# 1. Cross-encoder 重排序
# ============================================================
class CrossEncoderRerank:
    """基于 HuggingFace cross-encoder 的本地重排序器（langchain 实现）。"""

    DEFAULT_MODEL = "./models/bge-reranker-base"   # 已下载到本地，避开镜像 308 问题

    def __init__(self, model_name: Optional[str] = None):
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder

        model_name = model_name or self.DEFAULT_MODEL
        print(f"[CrossEncoder] 加载 {model_name}")
        t0 = time.time()
        # HuggingFaceCrossEncoder 暴露 .score([(q, doc), ...]) -> List[float]
        self.model = HuggingFaceCrossEncoder(model_name=model_name)
        print(f"[CrossEncoder] 完成，耗时 {time.time() - t0:.1f}s")

    def rerank(self, query: str, hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        # 直接调用 model.score 取分数，再按分数排序
        pairs = [(query, h["text"]) for h in hits]
        scores = self.model.score(pairs)
        # scores 可能是 list[float] 或 list[list[float]]（视实现），统一展平
        flat = []
        for s in scores:
            if isinstance(s, (list, tuple)):
                flat.append(float(s[0]) if s else 0.0)
            else:
                flat.append(float(s))
        # 写回 rerank_score 并排序
        for h, s in zip(hits, flat):
            h["rerank_score"] = s
        ranked = sorted(hits, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]


# ============================================================
# 2. LLM 重排序
# ============================================================
class LLMRerank:
    """基于大模型的零样本相关性打分重排序器。

    把每条候选段落带序号塞给 LLM，让它逐行输出 0-10 分，按分数排序。
    使用 langchain ChatOpenAI（OpenAI 兼容协议），适配 DeepSeek。
    """

    DEFAULT_BASE_URL = "https://api.deepseek.com"
    DEFAULT_MODEL = "deepseek-v4-flash"

    PROMPT_TEMPLATE = """你是一个文档相关性评分助手。对每个文档片段，判断它对回答用户问题的相关程度。
输出一个 0-10 的整数分数（0=完全无关，10=直接回答问题）。
每个分数单独一行，按文档顺序排列；只输出数字，不要任何解释或前缀。

问题: {query}

文档列表:
{docs}

分数（每行一个，对应上面文档顺序）:"""

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 key_file: str = "deepseek.txt",
                 use_factory: Optional[bool] = None,
                 role: str = "controller"):
        """初始化 LLM 重排序器。

        Args:
            api_key/base_url/model: 仅 use_factory=False 时生效
            key_file: 仅 use_factory=False 时生效（旧 key 文件）
            use_factory: None=自动检测 / True=强制 llm_factory / False=强制旧逻辑
            role: llm_factory 角色（仅 use_factory=True 时生效，默认 'controller'）
        """
        from langchain_core.prompts import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        if _should_use_factory(use_factory):
            from llm_factory import get_role_llm
            self.llm = get_role_llm(role, streaming=False)
            print(f"[LLMRerank] llm_factory: {role} ({self.llm.model_name if hasattr(self.llm, 'model_name') else self.llm.model})")
        else:
            from langchain_openai import ChatOpenAI
            api_key = api_key or self._load_api_key(key_file)
            base_url = base_url or self.DEFAULT_BASE_URL
            model = model or self.DEFAULT_MODEL
            self.llm = ChatOpenAI(
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=0,
            )
            print(f"[LLMRerank] 模型 {model} @ {base_url}")

        self.prompt = PromptTemplate.from_template(self.PROMPT_TEMPLATE)
        self.chain = self.prompt | self.llm | StrOutputParser()

    @staticmethod
    def _load_api_key(key_file: str) -> str:
        p = Path(key_file)
        if not p.exists():
            raise FileNotFoundError(f"找不到 DeepSeek key 文件: {key_file}")
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("deepseek_api:"):
                return line.split(":", 1)[1].strip()
        raise ValueError(f"{key_file} 中未找到 deepseek_api 字段")

    def rerank(self, query: str, hits: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        # 把每条候选拼到 prompt，每条 400 字截断省 token
        docs_lines = []
        for i, h in enumerate(hits):
            text = h["text"]
            if len(text) > 400:
                text = text[:400] + "..."
            docs_lines.append(f"[{i}] {text}")
        docs_str = "\n\n".join(docs_lines)

        scores_text = self.chain.invoke({"query": query, "docs": docs_str})

        # 解析每行一个分数
        scores = []
        for line in scores_text.strip().splitlines():
            line = line.strip().lstrip("[]").strip()
            m = re.search(r"\d+", line)
            if m:
                scores.append(int(m.group()))
        # 对齐：LLM 漏输出则补 0，多输出则截断
        if len(scores) < len(hits):
            scores += [0] * (len(hits) - len(scores))
        scores = scores[:len(hits)]

        for h, s in zip(hits, scores):
            h["rerank_score"] = s
        ranked = sorted(hits, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:top_k]


# ============================================================
# 3. 统一工厂 & 入口
# ============================================================
def get_reranker(method: Optional[str], **kwargs):
    """method ∈ {'none', None, '', 'no', 'cross', 'llm', 'cross_encoder', 'llm_rerank'}

    kwargs:
      use_factory: None=自动检测（backend='ollama' 时走工厂）/ True=强制 llm_factory / False=强制旧 key_file
      role: llm_factory 角色（默认 'controller'，仅 use_factory=True 时生效）
      其余参数透传给具体类（api_key/base_url/model/key_file）
    """
    if method in (None, "", "none", "no", "off", "false"):
        return None
    if method in ("cross", "cross_encoder", "ce"):
        return CrossEncoderRerank(model_name=kwargs.get("model"))
    if method in ("llm", "llm_rerank", "deepseek"):
        return LLMRerank(
            api_key=kwargs.get("api_key"),
            base_url=kwargs.get("base_url"),
            model=kwargs.get("model"),
            key_file=kwargs.get("key_file", "deepseek.txt"),
            use_factory=kwargs.get("use_factory"),
            role=kwargs.get("role", "controller"),
        )
    raise ValueError(f"未知的 rerank method: {method!r}（应为 cross / llm / none）")


def rerank_with(reranker, query: str, hits: List[Dict[str, Any]],
                top_k: int) -> List[Dict[str, Any]]:
    """统一调度：reranker=None 时直接截断到 top_k。"""
    if reranker is None:
        return hits[:top_k]
    return reranker.rerank(query, hits, top_k)


# ============================================================
# 4. 给检索脚本用的"召回+重排"一体化辅助函数
# ============================================================
def recall_and_rerank(
    client,                  # QdrantClient
    collection: str,
    embedder,                # Embedder（带 .encode 方法）
    query: str,
    reranker,                # CrossEncoderRerank | LLMRerank | None
    top_k: int = 3,
    recall_pool: int = 30,   # 召回多少候选再交给 reranker
    query_filter=None,       # Qdrant Filter，可选
    with_vectors: bool = False,
):
    """召回 -> 重排 一体化。

    流程：
      1) embedder.encode([query]) 得到 qvec
      2) client.query_points 召回 recall_pool 条候选
      3) reranker.rerank(query, hits, top_k) 返回 top_k

    返回值：list[dict]，每项含 'score' (qdrant) 与 'rerank_score' (reranker)。
    """
    qvec = embedder.encode([query], is_query=True)
    res = client.query_points(
        collection_name=collection,
        query=qvec[0],
        query_filter=query_filter,
        limit=recall_pool,
        with_payload=True,
        with_vectors=with_vectors,
    ).points

    # 把 qdrant 点转成统一 dict 格式（含 'text' 给 reranker 用）
    hits = []
    for r in res:
        h = dict(r.payload)
        h["_id"] = r.id
        h["score"] = r.score
        hits.append(h)

    if reranker is None:
        return hits[:top_k]
    return reranker.rerank(query, hits, top_k)