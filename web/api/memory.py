# -*- coding: utf-8 -*-
"""
web.api.memory
==============
M4 长期记忆：实体级抽取 + 注入主控 prompt。

入口：
    - ``maybe_extract_memory(conv_id, user_id, recent_n=12)``  异步触发（线程）
    - ``extract_memory_sync(conv_id, user_id, recent_n=12)``     同步入口（测试用）
    - ``get_user_memory(user_id, limit=20)``                  读（前端展示 + prompt 注入）
    - ``prune_user_memory(user_id, days=90)``                 清理过期

抽取逻辑：
    1. 拉最近 N 条 messages
    2. 调主控模型，要求 JSON 输出：
       {"items": [{"kind":"paper|topic|param|preference", "content": "..."}, ...]}
    3. upsert 到 ``memory_entries``：同 (user_id, kind, content) → weight += 1 + 更新 last_used_at
"""
from __future__ import annotations

import json
import logging
import re
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.db import get_session_factory
from core.models import MemoryEntry, MemoryKind

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# LLM 抽取 prompt
# ---------------------------------------------------------------------------
EXTRACT_SYSTEM_PROMPT = (
    "你是「文献智能体 v0.2」的长期记忆抽取器。\n"
    "从一段对话中抽取**实体级**信息，分类 4 类：\n"
    "  paper       — 论文名 / 简称 / 缩写\n"
    "  topic       — 研究方向 / 子领域 / 关键词\n"
    "  param       — 实验参数 / 关键超参 / 数值设定\n"
    "  preference  — 回答风格 / 工具偏好 / 语言\n\n"
    "严格输出 JSON，不要解释：\n"
    '{"items": [{"kind":"<类别>", "content":"<短描述 ≤60 字>"}, ...]}\n'
    "如果没有值得记的内容，返回 {\"items\":[]}。"
)


# ---------------------------------------------------------------------------
# 同步抽取
# ---------------------------------------------------------------------------
def extract_memory_sync(conv_id: int, user_id: int, recent_n: int = 12) -> Dict[str, Any]:
    """同步跑一次抽取；返回 {"ok": True, "extracted": int}。

    - 没有 LLM 工厂（测试环境）→ 返回 ok=False, reason='no_llm_factory'
    - LLM 失败 → ok=False, reason=...
    - 成功 → upsert → 返回 extracted=N
    """
    from core.db import get_session_factory
    from core.models import Conversation, Message

    S = get_session_factory()
    with S() as db:
        conv = db.query(Conversation).filter_by(id=conv_id, user_id=user_id).first()
        if conv is None:
            return {"ok": False, "reason": "conv_not_found"}
        msgs = (
            db.query(Message)
            .filter_by(conversation_id=conv_id)
            .order_by(Message.id.desc())
            .limit(recent_n)
            .all()
        )
    if not msgs:
        return {"ok": False, "reason": "no_messages"}
    msgs = list(reversed(msgs))  # 正序
    snippet = "\n".join(f"[{m.role}] {m.content[:400]}" for m in msgs)

    # 取 controller LLM
    try:
        from web.backend import Backend
        backend = Backend.instance()
        ub = backend.make_user_backend_for_user(user_id)  # type: ignore[attr-defined]
        llm = ub.llm_factory.controller()
    except Exception as e:  # noqa: BLE001
        logger.debug("[memory] 无 controller LLM 工厂（%s）", e)
        return {"ok": False, "reason": "no_llm_factory"}

    try:
        resp = llm.invoke([
            SystemMessage(content=EXTRACT_SYSTEM_PROMPT),
            HumanMessage(content=snippet),
        ])
        raw = resp.content if hasattr(resp, "content") else str(resp)
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return {"ok": False, "reason": "no_json"}
        data = json.loads(m.group(0))
        items = data.get("items") or []
    except Exception as e:  # noqa: BLE001
        logger.warning("[memory] LLM 抽取失败：%s", e)
        return {"ok": False, "reason": f"llm_failed: {e}"}

    # upsert
    S = get_session_factory()
    inserted = 0
    now = datetime.utcnow()
    valid_kinds = {k.value for k in MemoryKind}
    with S() as db:
        for it in items:
            kind = str(it.get("kind") or "").strip().lower()
            content = str(it.get("content") or "").strip()
            if kind not in valid_kinds or not content:
                continue
            if len(content) > 512:
                content = content[:512]
            existing = (
                db.query(MemoryEntry)
                .filter_by(user_id=user_id, kind=kind, content=content)
                .first()
            )
            if existing:
                existing.weight = min(existing.weight + 1, 100)
                existing.last_used_at = now
                if existing.conversation_id is None:
                    existing.conversation_id = conv_id
            else:
                # M4.x：先尝试同 kind 相似 content 自动合并（token 集合 Jaccard ≥ 0.6）
                merged = _try_merge_similar(db, user_id, kind, content)
                if merged is None:
                    db.add(MemoryEntry(
                        user_id=user_id,
                        conversation_id=conv_id,
                        kind=kind,
                        content=content,
                        weight=5,
                        last_used_at=now,
                        created_at=now,
                    ))
                    inserted += 1
        db.commit()
    logger.info("[memory] user=%s conv=%s extracted=%s", user_id, conv_id, inserted)
    return {"ok": True, "extracted": inserted, "total_items": len(items)}


# ---------------------------------------------------------------------------
# 异步触发
# ---------------------------------------------------------------------------
def maybe_extract_memory(conv_id: int, user_id: int, recent_n: int = 12) -> Optional[str]:
    """后台线程异步抽取。返回 thread 标识（调试用）；不影响响应。"""
    t = threading.Thread(
        target=_run_extract_safe,
        args=(conv_id, user_id, recent_n),
        daemon=True,
        name=f"memory-extract-{conv_id}",
    )
    t.start()
    return t.name


def _run_extract_safe(conv_id: int, user_id: int, recent_n: int) -> None:
    try:
        extract_memory_sync(conv_id, user_id, recent_n)
    except Exception:  # noqa: BLE001
        logger.exception("[memory] async extract 崩溃：conv=%s user=%s", conv_id, user_id)


# ---------------------------------------------------------------------------
# 读取 + 衰减清理
# ---------------------------------------------------------------------------
def get_user_memory(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
    """按 (weight DESC, last_used_at DESC) 拉前 N 条。"""
    S = get_session_factory()
    with S() as db:
        rows = (
            db.query(MemoryEntry)
            .filter_by(user_id=user_id)
            .order_by(MemoryEntry.weight.desc(), MemoryEntry.last_used_at.desc())
            .limit(limit)
            .all()
        )
        return [r.to_dict() for r in rows]


def prune_user_memory(user_id: int, days: int = 90) -> int:
    """删除 last_used_at 超过 days 天的记忆（默认 90 天）。

    days=0 表示**全删**（调试 / 一键重置用）。
    """
    S = get_session_factory()
    with S() as db:
        q = db.query(MemoryEntry).filter(MemoryEntry.user_id == user_id)
        if days > 0:
            cutoff = datetime.utcnow() - timedelta(days=days)
            q = q.filter(MemoryEntry.last_used_at < cutoff)
        n = q.delete()
        db.commit()
    return n


# ---------------------------------------------------------------------------
# Prompt 注入（给主控用）
# ---------------------------------------------------------------------------
def memory_to_prompt_chunk(user_id: int, top_k: int = 10) -> str:
    """把 top-k 记忆实体渲染成主控 prompt 的一段。"""
    items = get_user_memory(user_id, limit=top_k)
    if not items:
        return ""
    lines = ["## 长期记忆（用户最近常关注）"]
    by_kind: Dict[str, List[str]] = {k.value: [] for k in MemoryKind}
    for it in items:
        by_kind.setdefault(it["kind"], []).append(f"- {it['content']}")
    for k in MemoryKind:
        if by_kind.get(k.value):
            kind_label = {
                "paper": "📄 论文",
                "topic": "🔍 主题",
                "param": "⚙ 参数",
                "preference": "💡 偏好",
            }.get(k.value, k.value)
            lines.append(f"\n**{kind_label}**：")
            lines.extend(by_kind[k.value])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# M4.x：相似合并 + 衰减曲线
# ---------------------------------------------------------------------------
def _tokenize_for_merge(s: str) -> set:
    """简化分词：英文按空格 + 小写；中文按字。返回 token 集合。"""
    s = s.lower().strip()
    out = set()
    # 英文 token
    for tok in re.findall(r"[a-z0-9_-]+", s):
        if len(tok) > 1:
            out.add(tok)
    # 中文字（每个单字作 token）
    for ch in s:
        if "一" <= ch <= "鿿":
            out.add(ch)
    return out


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _try_merge_similar(db, user_id: int, kind: str, content: str, threshold: float = 0.6):
    """同 kind 内若已有 Jaccard ≥ threshold 的实体，则把新 content 并到现有（weight +1）。"""
    new_tokens = _tokenize_for_merge(content)
    if not new_tokens:
        return None
    candidates = (
        db.query(MemoryEntry)
        .filter(MemoryEntry.user_id == user_id, MemoryEntry.kind == kind)
        .all()
    )
    best = None
    best_sim = 0.0
    for cand in candidates:
        sim = _jaccard(new_tokens, _tokenize_for_merge(cand.content))
        if sim > best_sim:
            best_sim = sim
            best = cand
    if best is None or best_sim < threshold:
        return None
    # 合并：保留较长那条 content；weight +1；更新 last_used_at
    if len(content) > len(best.content):
        best.content = content
    best.weight = min(best.weight + 1, 100)
    best.last_used_at = datetime.utcnow()
    logger.info("[memory] 合并相似实体：user=%s kind=%s sim=%.2f", user_id, kind, best_sim)
    return best


def decay_old_memory(user_id: int, *, halflife_days: float = 90.0) -> int:
    """M4.x：衰减曲线 — last_used_at 越久，weight 越低（半衰期 = halflife_days）。

    返回**调整过**的实体数（含 weight → 0 后被删的）。
    """
    import math
    S = get_session_factory()
    now = datetime.utcnow()
    updated = 0
    deleted = 0
    with S() as db:
        rows = db.query(MemoryEntry).filter(MemoryEntry.user_id == user_id).all()
        for row in rows:
            age_days = (now - row.last_used_at).total_seconds() / 86400.0
            if age_days <= 0:
                continue
            # 指数衰减：weight *= 0.5 ** (age_days / halflife_days)
            factor = math.pow(0.5, age_days / halflife_days)
            new_weight = max(1, int(row.weight * factor))
            if new_weight < row.weight:
                row.weight = new_weight
                updated += 1
            # 太轻（衰减后 weight ≤ 1 且 30 天未用）→ 删除
            if new_weight <= 1 and age_days > 30:
                db.delete(row)
                deleted += 1
        db.commit()
    return updated + deleted


__all__ = [
    "extract_memory_sync",
    "maybe_extract_memory",
    "get_user_memory",
    "prune_user_memory",
    "memory_to_prompt_chunk",
    "decay_old_memory",
    "EXTRACT_SYSTEM_PROMPT",
]