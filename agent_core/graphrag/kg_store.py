# -*- coding: utf-8 -*-
"""
KG 存储到 Qdrant（3 个 collection）
=========================================================
- ENTITY_COLLECTION: 实体（点 = 实体，vector = entity name embedding）
- RELATION_COLLECTION: 关系（点 = 关系，vector = description embedding）
- COMMUNITY_COLLECTION: 社区（点 = 社区，vector = summary embedding）
"""

import logging
from typing import Any, Dict, List, Optional

from .kg_builder import Entity, Relation, Community

log = logging.getLogger(__name__)

ENTITY_COLLECTION = "agent_graph_kg_entity"
RELATION_COLLECTION = "agent_graph_kg_relation"
COMMUNITY_COLLECTION = "agent_graph_community"


class KGStore:
    """KG 持久化到 Qdrant。"""

    def __init__(self, qdrant_client, embedder):
        """
        Args:
            qdrant_client: QdrantClient 实例
            embedder: bge-m3 Embedder 实例（用于 entity name / community summary embedding）
        """
        self.client = qdrant_client
        self.embedder = embedder

    # ============================================================
    # 实体存储
    # ============================================================
    def store_entities(self, entities: List[Entity], *, force: bool = False):
        """批量写入实体到 ENTITY_COLLECTION（force=True 先删旧 collection）。"""
        if force:
            self._reset_collection(ENTITY_COLLECTION, dim=self.embedder.dim)
        self._ensure_collection(ENTITY_COLLECTION, dim=self.embedder.dim)

        from qdrant_client.models import PointStruct
        if not entities:
            return
        names = [e.name for e in entities]
        vectors = self.embedder.encode(names, is_query=False)
        points = [
            PointStruct(
                id=hash(e.name) & 0x7FFFFFFF,   # 用 name 哈希做 ID（稳定）
                vector=vec,
                payload=e.to_dict(),
            )
            for e, vec in zip(entities, vectors)
        ]
        self.client.upsert(collection_name=ENTITY_COLLECTION, points=points, wait=True)
        log.info(f"[kg_store] 实体写入：{len(points)} 条 → {ENTITY_COLLECTION}")

    # ============================================================
    # 关系存储
    # ============================================================
    def store_relations(self, relations: List[Relation], *, force: bool = False):
        """批量写入关系到 RELATION_COLLECTION。"""
        if force:
            self._reset_collection(RELATION_COLLECTION, dim=self.embedder.dim)
        self._ensure_collection(RELATION_COLLECTION, dim=self.embedder.dim)

        from qdrant_client.models import PointStruct
        if not relations:
            return
        texts = [f"{r.source} {r.type} {r.target} {r.description}" for r in relations]
        vectors = self.embedder.encode(texts, is_query=False)
        points = [
            PointStruct(
                id=hash((r.source, r.target, r.type)) & 0x7FFFFFFF,
                vector=vec,
                payload=r.to_dict(),
            )
            for r, vec in zip(relations, vectors)
        ]
        self.client.upsert(collection_name=RELATION_COLLECTION, points=points, wait=True)
        log.info(f"[kg_store] 关系写入：{len(points)} 条 → {RELATION_COLLECTION}")

    # ============================================================
    # 社区摘要存储
    # ============================================================
    def store_communities(self, communities: List[Community], *, force: bool = False):
        """批量写入社区到 COMMUNITY_COLLECTION。"""
        if force:
            self._reset_collection(COMMUNITY_COLLECTION, dim=self.embedder.dim)
        self._ensure_collection(COMMUNITY_COLLECTION, dim=self.embedder.dim)

        from qdrant_client.models import PointStruct
        if not communities:
            return
        # 用 summary 做 embedding（用于后续 search_graphrag 检索）
        texts = [c.summary or " ".join(c.entity_ids) for c in communities]
        vectors = self.embedder.encode(texts, is_query=False)
        points = [
            PointStruct(
                id=hash(c.id) & 0x7FFFFFFF,
                vector=vec,
                payload=c.to_dict(),
            )
            for c, vec in zip(communities, vectors)
        ]
        # 同时更新本地 community 的 summary_embedding
        for c, vec in zip(communities, vectors):
            c.summary_embedding = vec
        self.client.upsert(collection_name=COMMUNITY_COLLECTION, points=points, wait=True)
        log.info(f"[kg_store] 社区摘要写入：{len(points)} 条 → {COMMUNITY_COLLECTION}")

    # ============================================================
    # 检索辅助
    # ============================================================
    def search_entities(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """在 ENTITY_COLLECTION 中检索相似实体。"""
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        if not self._collection_exists(ENTITY_COLLECTION):
            return []
        qvec = self.embedder.encode([query], is_query=True)
        res = self.client.query_points(
            collection_name=ENTITY_COLLECTION,
            query=qvec[0],
            limit=top_k,
            with_payload=True,
        ).points
        return [r.payload for r in res]

    def search_communities(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """在 COMMUNITY_COLLECTION 中检索相关社区摘要。"""
        if not self._collection_exists(COMMUNITY_COLLECTION):
            return []
        qvec = self.embedder.encode([query], is_query=True)
        res = self.client.query_points(
            collection_name=COMMUNITY_COLLECTION,
            query=qvec[0],
            limit=top_k,
            with_payload=True,
        ).points
        return [r.payload for r in res]

    # ============================================================
    # 工具
    # ============================================================
    def _ensure_collection(self, name: str, dim: int):
        from qdrant_client.models import VectorParams, Distance
        if not self._collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            log.info(f"[kg_store] 创建 collection: {name}")

    def _reset_collection(self, name: str, dim: int):
        if self._collection_exists(name):
            self.client.delete_collection(name)
            log.info(f"[kg_store] 删除旧 collection: {name}")

    def _collection_exists(self, name: str) -> bool:
        try:
            return self.client.collection_exists(name)
        except Exception:
            return False