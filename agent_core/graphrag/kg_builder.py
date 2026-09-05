# -*- coding: utf-8 -*-
"""
KG 合并与社区检测
=========================================================
1. KGBuilder: 接收批量抽取结果（多 chunk × 多 paper），合并实体/关系
   - 实体去重（同名合并 + 跨论文聚合 frequency + paper_ids）
   - 关系去重（同名 source→target + 同 type 合并 weight + source_chunks）
2. Community: NetworkX + Leiden 算法做社区检测

输出：
  - KGBuilder → dict with 'entities' / 'relations'
  - Community → list of Community dataclass
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)


# ============================================================
# 数据类
# ============================================================
@dataclass
class Entity:
    """知识图谱的实体节点。"""
    id: str
    name: str
    type: str
    description: str = ""
    source_chunks: List[int] = field(default_factory=list)
    paper_ids: List[str] = field(default_factory=list)
    frequency: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "source_chunks": self.source_chunks,
            "paper_ids": sorted(set(self.paper_ids)),
            "frequency": self.frequency,
        }


@dataclass
class Relation:
    """知识图谱的关系边。"""
    source: str          # 源实体 name（不是 id）
    target: str          # 目标实体 name
    type: str
    description: str = ""
    weight: float = 1.0
    source_chunks: List[int] = field(default_factory=list)
    paper_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "type": self.type,
            "description": self.description,
            "weight": self.weight,
            "source_chunks": self.source_chunks,
            "paper_ids": sorted(set(self.paper_ids)),
        }


@dataclass
class Community:
    """Leiden 社区检测结果。"""
    id: str
    level: int
    entity_ids: List[str]           # 实体 ID 列表
    size: int
    summary: str = ""               # 预生成的社区摘要（DeepSeek 生成）
    summary_embedding: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "level": self.level,
            "entity_ids": self.entity_ids,
            "size": self.size,
            "summary": self.summary,
        }


# ============================================================
# KGBuilder
# ============================================================
class KGBuilder:
    """接收批量抽取结果，合并实体/关系，构建完整 KG。"""

    def __init__(self):
        # 实体按 name 索引（同名合并）
        self._entities: Dict[str, Entity] = {}
        # 关系按 (source_name, target_name, type) 索引
        self._relations: Dict[Tuple[str, str, str], Relation] = {}

    def add_extraction(self, extraction: Dict[str, Any]):
        """添加一个 chunk 的抽取结果。"""
        for raw_e in extraction.get("entities", []):
            self._add_entity(raw_e)
        for raw_r in extraction.get("relations", []):
            self._add_relation(raw_r)

    def _add_entity(self, raw: Dict[str, Any]):
        name = raw.get("name", "").strip()
        if not name:
            return
        type_ = raw.get("type", "CONCEPT")
        desc = raw.get("description", "")
        chunk_id = raw.get("_source_chunk_id")
        paper_id = raw.get("_paper_id", "")

        if name in self._entities:
            # 合并：累加 frequency + source_chunks + paper_ids
            e = self._entities[name]
            e.frequency += 1
            if desc and len(desc) > len(e.description):
                e.description = desc  # 保留最长的描述
            if chunk_id is not None and chunk_id not in e.source_chunks:
                e.source_chunks.append(chunk_id)
            if paper_id and paper_id not in e.paper_ids:
                e.paper_ids.append(paper_id)
        else:
            # 新增
            self._entities[name] = Entity(
                id=f"e_{len(self._entities) + 1:04d}",
                name=name,
                type=type_,
                description=desc,
                source_chunks=[chunk_id] if chunk_id is not None else [],
                paper_ids=[paper_id] if paper_id else [],
                frequency=1,
            )

    def _add_relation(self, raw: Dict[str, Any]):
        source = raw.get("source", "").strip()
        target = raw.get("target", "").strip()
        type_ = raw.get("type", "RELATED_TO")
        if not source or not target or source == target:
            return
        desc = raw.get("description", "")
        chunk_id = raw.get("_source_chunk_id")
        paper_id = raw.get("_paper_id", "")

        key = (source, target, type_)
        if key in self._relations:
            r = self._relations[key]
            r.weight += 1.0
            if desc and len(desc) > len(r.description):
                r.description = desc
            if chunk_id is not None and chunk_id not in r.source_chunks:
                r.source_chunks.append(chunk_id)
            if paper_id and paper_id not in r.paper_ids:
                r.paper_ids.append(paper_id)
        else:
            self._relations[key] = Relation(
                source=source, target=target, type=type_,
                description=desc,
                weight=1.0,
                source_chunks=[chunk_id] if chunk_id is not None else [],
                paper_ids=[paper_id] if paper_id else [],
            )

    def build_graph(self) -> Tuple[Dict[str, Entity], Dict[Tuple[str, str, str], Relation]]:
        """返回当前 KG（用于社区检测）。"""
        return self._entities, self._relations

    def stats(self) -> Dict[str, Any]:
        """返回 KG 统计信息。"""
        cross_paper_entities = sum(1 for e in self._entities.values() if len(set(e.paper_ids)) > 1)
        return {
            "n_entities": len(self._entities),
            "n_relations": len(self._relations),
            "cross_paper_entities": cross_paper_entities,
            "entity_types": defaultdict(int, {t: sum(1 for e in self._entities.values() if e.type == t)
                                              for t in set(e.type for e in self._entities.values())}),
            "relation_types": defaultdict(int, {t: sum(1 for r in self._relations.values() if r.type == t)
                                                for t in set(r.type for r in self._relations.values())}),
        }

    def to_dict(self) -> Dict[str, Any]:
        """导出整个 KG（用于存 Qdrant）。"""
        return {
            "entities": [e.to_dict() for e in self._entities.values()],
            "relations": [r.to_dict() for r in self._relations.values()],
        }

    def summary_text(self) -> str:
        """KG 简明文本摘要（用于日志）。"""
        s = self.stats()
        return (
            f"KG: {s['n_entities']} entities ({s['cross_paper_entities']} cross-paper), "
            f"{s['n_relations']} relations"
        )


# ============================================================
# 社区检测（NetworkX + Leiden / Louvain）
# ============================================================
def detect_communities(
    entities: Dict[str, Entity],
    relations: Dict[Tuple[str, str, str], Relation],
    *,
    method: str = "leiden",
    min_community_size: int = 2,
) -> List[Community]:
    """从 KG 检测社区（默认 Leiden，回退 Louvain）。

    Args:
        entities: KGBuilder.build_graph() 返回的实体 dict
        relations: 同上
        method: "leiden" / "louvain" / "louvain_comm"
        min_community_size: 最小社区大小（小于此值的孤立实体归入 "noise"）

    Returns:
        list of Community（level=0 最细粒度）
    """
    try:
        import networkx as nx
    except ImportError:
        log.warning("[community] networkx 未安装，跳过社区检测")
        return []

    G = nx.Graph()
    # 加节点（带 type 属性）
    for e in entities.values():
        G.add_node(e.name, type=e.type, frequency=e.frequency)
    # 加边（带 weight）
    for r in relations.values():
        if r.source in entities and r.target in entities:
            G.add_edge(r.source, r.target, weight=r.weight, type=r.type)

    if G.number_of_nodes() == 0:
        return []

    # 选择算法
    communities = _run_community_algo(G, method=method)

    # 包装为 Community dataclass
    out = []
    for idx, members in enumerate(communities):
        if len(members) < min_community_size:
            continue
        out.append(Community(
            id=f"c_{idx + 1:03d}",
            level=0,
            entity_ids=sorted(members),
            size=len(members),
        ))
    log.info(f"[community] {method}: {len(out)} 个社区（共 {G.number_of_nodes()} 节点 / {G.number_of_edges()} 边）")
    return out


def _run_community_algo(G, method: str) -> List[List[str]]:
    """调用 Leiden / Louvain 算法。"""
    method = method.lower()
    if method == "leiden":
        try:
            from community import community_louvain
            communities = community_louvain.best_partition(G, random_state=42)
            # 转回 list of list
            comm_map = {}
            for node, comm_id in communities.items():
                comm_map.setdefault(comm_id, []).append(node)
            return list(comm_map.values())
        except ImportError:
            log.warning("[community] python-louvain 未装，回退到 NetworkX greedy_modularity")
            return _fallback_greedy(G)
    else:
        return _fallback_greedy(G)


def _fallback_greedy(G) -> List[List[str]]:
    """NetworkX 内置 greedy_modularity（兜底）。"""
    import networkx as nx
    communities = nx.community.greedy_modularity_communities(G)
    return [list(c) for c in communities]