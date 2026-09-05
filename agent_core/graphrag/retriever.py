# -*- coding: utf-8 -*-
"""
GraphRAG 多文档检索器
=========================================================
- 输入：用户 query
- 步骤：
  1. 在 ENTITY_COLLECTION 中检索相似实体
  2. 找出实体所属社区 IDs
  3. 在 COMMUNITY_COLLECTION 中检索社区摘要（top-k）
  4. 综合输出（实体 + 社区摘要 + 跨论文关系）

设计：当前实现是"实体匹配 → 社区摘要"两阶段。
不做复杂的实体级推理或多跳（按需扩展）。
"""

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class GraphRAGRetriever:
    """GraphRAG 多文档检索器（基于 Qdrant 中的 KG + 社区摘要）。"""

    def __init__(self, kg_store):
        """
        Args:
            kg_store: KGStore 实例（含 Qdrant client + embedder）
        """
        self.kg_store = kg_store

    def search(self, query: str, top_k_communities: int = 3, top_k_entities: int = 10) -> Dict[str, Any]:
        """GraphRAG 多文档检索。

        Returns:
            dict with keys:
              - communities: list of {id, summary, size, entity_ids}
              - entities: list of matched entities
              - cross_paper_entities: list of entities appearing in multiple papers
        """
        log.info(f"[graphrag_retriever] query={query!r}")

        # 1. 实体匹配
        entities = self.kg_store.search_entities(query, top_k=top_k_entities)

        # 2. 找出实体所属社区（按 community_ids 聚）
        community_ids = set()
        for e in entities:
            cid = e.get("community_id")
            if cid:
                community_ids.add(cid)

        # 3. 社区摘要检索
        communities = self.kg_store.search_communities(query, top_k=top_k_communities)

        # 4. 跨论文实体（用于突出多文档关联）
        cross_paper = [
            e for e in entities
            if len(e.get("paper_ids", [])) > 1
        ]

        return {
            "entities": entities,
            "communities": communities,
            "cross_paper_entities": cross_paper,
        }


# ============================================================
# 便捷函数（用于 tools.py 直接调用）
# ============================================================
_default_retriever: Optional[GraphRAGRetriever] = None


def _get_default_retriever():
    """懒加载默认 retriever（单例）。"""
    global _default_retriever
    if _default_retriever is None:
        from config_loader import load_config
        from llm_factory import get_interactive_llm  # GraphRAG 检索是实时交互 → 默认 deepseek
        from qdrant_client import QdrantClient
        from pdf_text_index import Embedder
        from .kg_store import KGStore

        cfg = load_config()
        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
        embedder = Embedder(model_key="m3")
        kg_store = KGStore(client, embedder)
        _default_retriever = GraphRAGRetriever(kg_store)
    return _default_retriever


def search_graphrag(query: str, top_k: int = 3) -> str:
    """GraphRAG 检索便捷函数（单例 retriever）。

    Returns:
        命中社区摘要 + 实体 + 跨论文关联
    """
    try:
        retriever = _get_default_retriever()
        result = retriever.search(query, top_k_communities=top_k)

        lines = [f"[GraphRAG 命中] query={query!r}"]
        lines.append(f"  matched_entities={len(result['entities'])}  matched_communities={len(result['communities'])}")
        if result["cross_paper_entities"]:
            lines.append(f"  cross_paper_entities={len(result['cross_paper_entities'])}（跨论文关联）")

        # 实体列表
        if result["entities"]:
            lines.append("\n[matched entities]")
            for e in result["entities"][:5]:
                papers = e.get("paper_ids", [])
                desc = e.get("description", "")[:80]
                lines.append(f"  - [{e.get('type', '?')}] {e.get('name', '?')}: {desc}  (papers={papers})")

        # 社区摘要
        if result["communities"]:
            lines.append("\n[community summaries]")
            for c in result["communities"]:
                lines.append(f"\n  --- {c.get('id', '?')} (size={c.get('size', '?')}) ---")
                summary = c.get("summary", "(无摘要)")
                lines.append(f"  {summary}")

        return "\n".join(lines)
    except Exception as e:
        log.error(f"[search_graphrag] 失败: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return f"[search_graphrag ERROR] {type(e).__name__}: {str(e)[:300]}"