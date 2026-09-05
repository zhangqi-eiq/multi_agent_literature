# -*- coding: utf-8 -*-
"""
agent_core.dashboard_service —— 首页指标聚合
=========================================================
Phase 6：dashboard 切到 agent_core 数据源。

输出结构（统一给前端 dashboard.html）：
    {
      "papers": {"total": 5, "with_md": 5, "open_source": 2, "with_code": 1, ...},
      "layers": {"L1_pdfs": 5, "L1_mds": 5, "L2_detail": 0, "L3_kb": 5},
      "qdrant": {"collections": 5, "agent_graph_collections": 5, "total_points": ...},
      "kg": {"entities": 0, "relations": 0, "communities": 0},
      "services": {"qdrant": "ok"|"down"|"auth_fail", "ollama": "ok"|"down"|"unknown", "llm": "ok"|"down"},
      "config_summary": {...}  # config_service.get_display_dict 的精简版
    }
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

log = logging.getLogger("dashboard_service")


# ============================================================
# 1. 文献总数 / 各层覆盖
# ============================================================
def papers_summary() -> Dict[str, Any]:
    """文献总数 / 详解覆盖 / 开源覆盖等。"""
    from papers_service import list_papers, get_cfg
    cfg = get_cfg()
    papers = list_papers()
    pdf_count = len(list(cfg.pdf_dir.glob("*.pdf"))) if cfg.pdf_dir.exists() else 0

    with_md = sum(1 for p in papers if p.get("has_md"))
    open_source = sum(1 for p in papers if p.get("is_open_source"))
    with_code = sum(1 for p in papers if p.get("code_path"))
    with_qdrant = sum(1 for p in papers if p.get("qdrant_collection"))
    has_abstract = sum(1 for p in papers if (p.get("abstract") or "").strip())

    return {
        "total": len(papers),
        "pdf_files_on_disk": pdf_count,
        "with_md": with_md,
        "open_source": open_source,
        "with_code": with_code,
        "with_qdrant": with_qdrant,
        "has_abstract": has_abstract,
        "no_md": len(papers) - with_md,
        "closed_source": len(papers) - open_source,
        "samples": [
            {
                "filename": p.get("filename"),
                "title": (p.get("title") or "")[:60],
                "subfields": p.get("subfields") or [],
            }
            for p in papers[:5]
        ],
    }


# ============================================================
# 2. 三层覆盖统计
# ============================================================
def layer_summary() -> Dict[str, Any]:
    """L1 (PDF→md) / L2 (详解) / L3 (KB JSON) 覆盖数。"""
    from papers_service import layer_status
    s = layer_status()
    # 顺手统计：KB 中独立 stem 数（去重大小写）
    return {
        "L1_pdfs": s.get("layer1_pdfs", 0),
        "L1_parsed_dirs": s.get("layer1_parsed_dirs", 0),
        "L1_full_mds": s.get("layer1_full_mds", 0),
        "L2_detail_mds": s.get("layer2_detail_mds", 0),
        "L3_kb_entries": s.get("layer3_kb_entries", 0),
        "parsed_dir": s.get("parsed_dir", ""),
        "l2_dir": s.get("l2_dir", ""),
        "l3_dir": s.get("l3_dir", ""),
    }


# ============================================================
# 3. Qdrant collections 统计
# ============================================================
def qdrant_summary() -> Dict[str, Any]:
    """Qdrant 连接状态 + collections 数量 + 总 points。"""
    from papers_service import get_cfg
    cfg = get_cfg()
    out: Dict[str, Any] = {
        "url": cfg.qdrant.url,
        "status": "down",
        "collections": [],
        "agent_graph_collections": 0,
        "total_points": 0,
        "error": None,
    }
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key, timeout=5)
        cols = client.get_collections().collections
        agent_cols = [c.name for c in cols if c.name.startswith(cfg.qdrant.collection_prefix or "agent_graph_")]
        out["status"] = "ok"
        out["agent_graph_collections"] = len(agent_cols)
        out["collections"] = [c.name for c in cols]
        # 总 points（懒加载每个 collection 的 count）
        total = 0
        for c in cols:
            try:
                info = client.get_collection(c.name)
                total += int(info.points_count or 0)
            except Exception:
                pass
        out["total_points"] = total
    except Exception as e:
        msg = str(e)
        if "401" in msg or "Unauthorized" in msg:
            out["status"] = "auth_fail"
        out["error"] = msg[:200]
    return out


# ============================================================
# 4. KG 实体 / 关系 / 社区统计
# ============================================================
def kg_summary() -> Dict[str, Any]:
    """GraphRAG KG 统计：entity / relation / community 数量。

    ⚠ 当前 GraphRAG 仅「占位」（features.graphrag=false），
    entity collection 大概率不存在，返回 0 不报错。
    """
    out = {
        "enabled": False,
        "entities": 0,
        "relations": 0,
        "communities": 0,
        "entity_collection": "",
        "relation_collection": "",
        "community_collection": "",
    }
    try:
        from papers_service import get_cfg
        cfg = get_cfg()
        out["enabled"] = bool(getattr(cfg.features, "graphrag", False))
        from qdrant_client import QdrantClient
        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key, timeout=5)
        # 命名约定：参考 graphrag/kg_store.py:17-19
        # 注意：community collection 没有 `kg_` 中缀（早期命名遗留）
        names = (
            "agent_graph_kg_entity",
            "agent_graph_kg_relation",
            "agent_graph_community",
        )
        for i, name in enumerate(names):
            out[["entity_collection", "relation_collection", "community_collection"][i]] = name
            try:
                if client.collection_exists(name):
                    info = client.get_collection(name)
                    out[["entities", "relations", "communities"][i]] = int(info.points_count or 0)
            except Exception:
                pass
    except Exception as e:
        out["error"] = str(e)[:200]
    return out


# ============================================================
# 5. 服务健康检查（Qdrant / Ollama / LLM）
# ============================================================
def service_health() -> Dict[str, Any]:
    """探测关键外部服务的可达性。"""
    from papers_service import get_cfg
    cfg = get_cfg()

    health = {
        "qdrant": {"status": "unknown", "url": cfg.qdrant.url},
        "ollama": {"status": "unknown", "url": ""},
        "llm": {"status": "unknown", "model": ""},
    }

    # Qdrant
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key, timeout=3)
        client.get_collections()
        health["qdrant"]["status"] = "ok"
    except Exception as e:
        msg = str(e)
        health["qdrant"]["status"] = "auth_fail" if "401" in msg or "Unauthorized" in msg else "down"
        health["qdrant"]["error"] = msg[:150]

    # Ollama（如果 backend=ollama 或用户配了）
    if cfg.llm and getattr(cfg.llm, "backend", "") == "ollama":
        health["ollama"]["url"] = cfg.llm.ollama_base_url
        try:
            import requests
            r = requests.get(cfg.llm.ollama_base_url.rstrip("/v1") + "/api/tags", timeout=2)
            if r.ok:
                health["ollama"]["status"] = "ok"
                health["ollama"]["models"] = [m.get("name") for m in (r.json().get("models") or [])][:5]
            else:
                health["ollama"]["status"] = "down"
        except Exception as e:
            health["ollama"]["status"] = "down"
            health["ollama"]["error"] = str(e)[:120]

    # LLM（如果 backend=deepseek 测一下 ping）
    if cfg.llm and getattr(cfg.llm, "backend", "") == "deepseek":
        health["llm"]["model"] = cfg.controller_model.model
        try:
            import requests
            r = requests.get(
                cfg.controller_model.base_url.rstrip("/") + "/models",
                headers={"Authorization": f"Bearer {cfg.controller_model.api_key}"},
                timeout=3,
            )
            health["llm"]["status"] = "ok" if r.ok else "auth_fail"
        except Exception as e:
            health["llm"]["status"] = "down"
            health["llm"]["error"] = str(e)[:120]
    elif cfg.llm and cfg.llm.backend == "ollama" and health["ollama"]["status"] == "ok":
        health["llm"]["status"] = "ok"
        health["llm"]["model"] = cfg.llm.ollama_model

    return health


# ============================================================
# 6. 顶层聚合
# ============================================================
def get_dashboard_stats() -> Dict[str, Any]:
    """返回 dashboard 页面所需的全部指标。"""
    return {
        "papers": papers_summary(),
        "layers": layer_summary(),
        "qdrant": qdrant_summary(),
        "kg": kg_summary(),
        "services": service_health(),
        "version": "0.2.0",
    }


__all__ = ["get_dashboard_stats"]