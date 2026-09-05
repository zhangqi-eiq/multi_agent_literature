# -*- coding: utf-8 -*-
"""
retrieval.vector_store
======================
Qdrant 客户端封装。

每个 PDF 一个 collection（命名 ``pdf_unified_<stem>_<model>``），
与 qdrant 工程一致。payload 至少包含：

    {
        "text":     str,          # chunk 原文
        "chunk_id": int,          # 段内序号
        "paper":    str,          # paper stem (filename without .pdf)
        "section":  str,          # 简单 section 标签（可选）
    }
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .embedder import Embedder

logger = logging.getLogger(__name__)


def sanitize(s: str) -> str:
    """Qdrant 集合名只允许 [a-zA-Z0-9_-]，做转义。"""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")
    return s or "unnamed"


@dataclass
class Hit:
    """检索命中。"""

    paper: str            # paper stem
    chunk_id: int
    text: str
    score: float          # 余弦相似度
    section: str = ""


class QdrantStore:
    """
    轻量 Qdrant 封装。

    本工程只关心文本通道（type="text"），图像通道由 qdrant 工程另行维护。
    若 Qdrant 服务不可达（502/连接拒绝），所有方法**不抛异常**，返回空结果，
    上层可降级到「实时切 + 实时编码」路径。
    """

    def __init__(self, qdrant_url: str = "http://localhost:6333", api_key: str = ""):
        self.qdrant_url = qdrant_url
        self._available: Optional[bool] = None
        try:
            self.client = QdrantClient(url=qdrant_url, api_key=api_key or None)
            # 触发一次真实请求探测
            self.client.get_collections()
            self._available = True
        except Exception as e:  # noqa: BLE001
            logger.warning(
                f"[qdrant] {qdrant_url} 不可达（{e}）。检索将降级为实时编码。"
            )
            self._available = False
            self.client = None  # type: ignore

    @property
    def available(self) -> bool:
        return bool(self._available)

    # ------------------------------------------------------------------
    # 集合管理
    # ------------------------------------------------------------------
    def collection_name(self, paper_stem: str, model_key: str) -> str:
        return f"pdf_unified_{sanitize(paper_stem)}_{model_key}"

    def ensure_collection(self, name: str, dim: int) -> None:
        """若集合不存在则创建。Qdrant 不可达时静默跳过。"""
        if not self.available:
            return
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
            logger.info(f"[qdrant] 创建集合 {name} (dim={dim}, COSINE)")

    def delete_collection(self, name: str) -> None:
        if not self.available:
            return
        try:
            self.client.delete_collection(name)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 入库
    # ------------------------------------------------------------------
    def upsert_chunks(
        self,
        paper_stem: str,
        chunks: List[str],
        vectors: List[List[float]],
        section_labels: Optional[List[str]] = None,
        model_key: str = "multi",
        recreate: bool = True,
    ) -> int:
        """把单篇论文的 chunks 写入专属集合。Qdrant 不可达时返回 0。"""
        if not chunks:
            return 0
        if not self.available:
            logger.warning(f"[qdrant] 不可达，跳过入库 {paper_stem}")
            return 0
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks({len(chunks)}) != vectors({len(vectors)})")

        coll = self.collection_name(paper_stem, model_key)
        dim = len(vectors[0])

        if recreate:
            self.delete_collection(coll)
        self.ensure_collection(coll, dim)

        points = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors), start=1):
            payload = {
                "text": chunk,
                "chunk_id": i,
                "paper": paper_stem,
            }
            if section_labels and i - 1 < len(section_labels):
                payload["section"] = section_labels[i - 1]
            points.append(PointStruct(id=i, vector=vec, payload=payload))

        self.client.upsert(collection_name=coll, points=points, wait=True)
        total = self.client.count(coll, exact=True).count
        logger.info(f"[qdrant] upsert {coll}: {len(points)} 条 (集合内 {total})")
        return len(points)

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(
        self,
        paper_stem: str,
        query_vector: List[float],
        top_k: int = 5,
        model_key: str = "multi",
        score_threshold: Optional[float] = None,
    ) -> List[Hit]:
        """单集合内检索。Qdrant 不可达或集合不存在时返回 []。"""
        if not self.available:
            return []
        coll = self.collection_name(paper_stem, model_key)
        if not self.client.collection_exists(coll):
            return []
        res = self.client.query_points(
            collection_name=coll,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
        ).points
        out: List[Hit] = []
        for r in res:
            p = r.payload or {}
            out.append(
                Hit(
                    paper=p.get("paper", paper_stem),
                    chunk_id=int(p.get("chunk_id", 0)),
                    text=p.get("text", ""),
                    score=float(r.score or 0.0),
                    section=p.get("section", ""),
                )
            )
        return out

    def list_collections(self) -> List[str]:
        """列出当前 Qdrant 中所有 pdf_unified_* 集合。"""
        if not self.available:
            return []
        info = self.client.get_collections()
        return [c.name for c in info.collections if c.name.startswith("pdf_unified_")]

    def unique_papers(self) -> List[str]:
        """从集合名还原 paper stem 列表。"""
        papers = []
        seen = set()
        for name in self.list_collections():
            # pdf_unified_<stem>_<model_key>
            parts = name.split("_")
            if len(parts) >= 4:
                stem = "_".join(parts[2:-1])
            else:
                stem = name
            if stem not in seen:
                seen.add(stem)
                papers.append(stem)
        return papers


# ---------------------------------------------------------------------------
# 简易自检
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    store = QdrantStore()
    print("现存 pdf_unified 集合:", store.list_collections())
    print("涉及 papers:", store.unique_papers())
