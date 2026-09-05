# -*- coding: utf-8 -*-
"""
GraphRAG 模块（KG + 社区检测 + 推理）
=========================================================
- entity_extractor: LLM 抽实体/关系
- kg_builder: 合并 + 去重 + 跨论文聚合
- kg_store: KG 存到 Qdrant（3 个 collection）
- community: Leiden 社区检测
- community_summary: 社区摘要生成
- retriever: 多文档跨篇检索
"""
from .prompts import ENTITY_TYPES, RELATION_TYPES, ENTITY_EXTRACT_PROMPT
from .entity_extractor import extract_entities_from_chunk, batch_extract_entities
from .kg_builder import KGBuilder, Entity, Relation, Community, detect_communities
from .kg_store import KGStore, ENTITY_COLLECTION, RELATION_COLLECTION, COMMUNITY_COLLECTION
from .community_summary import summarize_community, summarize_all_communities, summarize_communities_via_factory
from .retriever import GraphRAGRetriever, search_graphrag

__all__ = [
    "ENTITY_TYPES",
    "RELATION_TYPES",
    "ENTITY_EXTRACT_PROMPT",
    "extract_entities_from_chunk",
    "batch_extract_entities",
    "KGBuilder",
    "Entity",
    "Relation",
    "Community",
    "detect_communities",
    "summarize_community",
    "summarize_all_communities",
    "summarize_communities_via_factory",
    "KGStore",
    "ENTITY_COLLECTION",
    "RELATION_COLLECTION",
    "COMMUNITY_COLLECTION",
    "GraphRAGRetriever",
    "search_graphrag",
]