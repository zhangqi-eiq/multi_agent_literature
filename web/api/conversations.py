# -*- coding: utf-8 -*-
"""
web.api.conversations
=====================
会话 + 消息持久化的 REST API（M1.a）。

端点（全部 @login_required，全部按 user_id 过滤 → IDOR 安全）：

    GET    /qa/api/conversations                   当前用户的会话列表（未归档优先）
    POST   /qa/api/conversations                   新建会话；body {title?, first_query?}
    GET    /qa/api/conversations/<id>/messages     加载该会话全部 messages（按时间正序）
    PATCH  /qa/api/conversations/<id>              改名 / 取消归档
    DELETE /qa/api/conversations/<id>              软删（设 is_archived=True）

设计要点：
    - 所有 SQL 都用 ``filter_by(user_id=current_user.id)`` 做行级隔离
    - 不存在 / 属于其它用户 → 统一返回 404（不暴露"是否存在"信息）
    - 列表默认按 last_message_at DESC，未归档在前
    - 标题生成策略（Q15）：首轮 query 前 30 字
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from flask import Blueprint, jsonify, request
from sqlalchemy import select

from core.db import get_session_factory
from core.models import Conversation, Message

from web.auth import current_user, login_required

logger = logging.getLogger(__name__)
bp = Blueprint("conversations_api", __name__, url_prefix="/qa/api/conversations")


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _serialize_conv(c: Conversation) -> dict:
    """会话 → 前端 JSON。"""
    return {
        "id": c.id,
        "title": c.title,
        "message_count": c.message_count,
        "last_message_at": c.last_message_at.isoformat() if c.last_message_at else None,
        "is_archived": c.is_archived,
        "has_summary": bool(c.summary),
        "created_at": c.created_at.isoformat() if c.created_at else None,
    }


def _serialize_msg(m: Message) -> dict:
    return {
        "id": m.id,
        "conversation_id": m.conversation_id,
        "role": m.role,
        "content": m.content,
        "meta": m.meta,
        "tokens_used": m.tokens_used,
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


def _auto_title(first_query: Optional[str]) -> str:
    """Q15：首轮 query 前 30 字。空时给个默认标题。"""
    if not first_query:
        return "新对话"
    txt = first_query.strip().replace("\n", " ")
    if len(txt) > 30:
        txt = txt[:30] + "…"
    return txt


def _load_owned_conv(db, conv_id: int, user_id: int) -> Optional[Conversation]:
    """按 user_id 加载会话；不存在 / 跨用户 → None。"""
    stmt = select(Conversation).where(
        Conversation.id == conv_id,
        Conversation.user_id == user_id,
    )
    return db.execute(stmt).scalar_one_or_none()


# ---------------------------------------------------------------------------
# GET /qa/api/conversations
# POST /qa/api/conversations
# ---------------------------------------------------------------------------
@bp.route("", methods=["GET"])
@login_required
def list_conversations():
    """当前用户的会话列表。query 参数：
        - include_archived=true  返回全部（含已归档）
        - limit=N               默认 50
    """
    user = current_user()
    if not user:
        return jsonify({"ok": False, "message": "未登录"}), 401
    user_id = user["id"]

    include_archived = request.args.get("include_archived", "false").lower() == "true"
    try:
        limit = min(int(request.args.get("limit", "50")), 200)
    except ValueError:
        limit = 50

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        stmt = select(Conversation).where(Conversation.user_id == user_id)
        if not include_archived:
            stmt = stmt.where(Conversation.is_archived.is_(False))
        # MySQL 不支持 NULLS LAST → 用 ``col IS NULL`` 把 NULL 排到最后
        stmt = stmt.order_by(Conversation.last_message_at.is_(True).desc(), Conversation.last_message_at.desc(), Conversation.id.desc()).limit(limit)
        rows = db.execute(stmt).scalars().all()
        data = [_serialize_conv(c) for c in rows]
    return jsonify({"ok": True, "conversations": data, "count": len(data)})


@bp.route("", methods=["POST"])
@login_required
def create_conversation():
    """新建会话。

    body:
        {
          "title": "可选，覆盖自动标题",
          "first_query": "可选，用于自动生成标题（前 30 字）"
        }

    返回 {ok, conversation: {...}}。
    """
    user = current_user()
    if not user:
        return jsonify({"ok": False, "message": "未登录"}), 401
    user_id = user["id"]

    payload: dict = request.get_json(silent=True) or {}
    explicit_title = (payload.get("title") or "").strip()
    first_query = (payload.get("first_query") or "").strip()
    title = explicit_title or _auto_title(first_query)

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = Conversation(
            user_id=user_id,
            title=title[:255],  # 字段长度上限
            message_count=0,
            is_archived=False,
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)
        data = _serialize_conv(conv)
    logger.info("[conversations] created #%d for user=%s title=%r", data["id"], user["username"], title)
    return jsonify({"ok": True, "conversation": data})


# ---------------------------------------------------------------------------
# GET /qa/api/conversations/<id>/messages
# ---------------------------------------------------------------------------
@bp.route("/<int:conv_id>/messages", methods=["GET"])
@login_required
def list_messages(conv_id: int):
    """加载会话全部 messages（按 created_at 正序）。跨用户 → 404。"""
    user = current_user()
    if not user:
        return jsonify({"ok": False, "message": "未登录"}), 401
    user_id = user["id"]

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = _load_owned_conv(db, conv_id, user_id)
        if conv is None:
            return jsonify({"ok": False, "message": "会话不存在"}), 404
        msgs = [_serialize_msg(m) for m in conv.messages]
    return jsonify({
        "ok": True,
        "conversation": _serialize_conv(conv),
        "messages": msgs,
        "count": len(msgs),
    })


# ---------------------------------------------------------------------------
# PATCH /qa/api/conversations/<id>
# ---------------------------------------------------------------------------
@bp.route("/<int:conv_id>", methods=["PATCH"])
@login_required
def patch_conversation(conv_id: int):
    """改名 / 取消归档 / 重新归档。body:
        {
          "title"?: str,
          "is_archived"?: bool
        }
    """
    user = current_user()
    if not user:
        return jsonify({"ok": False, "message": "未登录"}), 401
    user_id = user["id"]

    payload: dict = request.get_json(silent=True) or {}
    new_title = payload.get("title")
    is_archived = payload.get("is_archived")

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = _load_owned_conv(db, conv_id, user_id)
        if conv is None:
            return jsonify({"ok": False, "message": "会话不存在"}), 404
        changed = False
        if isinstance(new_title, str) and new_title.strip():
            conv.title = new_title.strip()[:255]
            changed = True
        if isinstance(is_archived, bool):
            conv.is_archived = is_archived
            changed = True
        if changed:
            db.commit()
            db.refresh(conv)
        data = _serialize_conv(conv)
    return jsonify({"ok": True, "conversation": data})


# ---------------------------------------------------------------------------
# DELETE /qa/api/conversations/<id>  → 软删
# ---------------------------------------------------------------------------
@bp.route("/<int:conv_id>", methods=["DELETE"])
@login_required
def archive_conversation(conv_id: int):
    """软删：is_archived=True。再次 DELETE 已归档会话 = no-op。"""
    user = current_user()
    if not user:
        return jsonify({"ok": False, "message": "未登录"}), 401
    user_id = user["id"]

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = _load_owned_conv(db, conv_id, user_id)
        if conv is None:
            return jsonify({"ok": False, "message": "会话不存在"}), 404
        conv.is_archived = True
        db.commit()
        data = _serialize_conv(conv)
    logger.info("[conversations] archived #%d by user=%s", conv_id, user["username"])
    return jsonify({"ok": True, "conversation": data})


# ---------------------------------------------------------------------------
# 内部辅助：被 web.routes.qa 用
# ---------------------------------------------------------------------------
def ensure_conversation(payload: dict, user_id: int) -> int:
    """根据 payload 决定是用已有 conversation_id 还是新建一个。

    调用方应在 ``with SessionLocal() as db:`` 外拿到 id 后再开新会话写 message。
    """
    cid = payload.get("conversation_id")
    if cid:
        try:
            cid = int(cid)
        except (TypeError, ValueError):
            cid = None
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        if cid:
            conv = _load_owned_conv(db, cid, user_id)
            if conv is not None and not conv.is_archived:
                return cid
        # 新建
        first_query = (payload.get("user_input") or "").strip()
        conv = Conversation(
            user_id=user_id,
            title=_auto_title(first_query),
            message_count=0,
            is_archived=False,
        )
        db.add(conv)
        db.commit()
        db.refresh(conv)
        return conv.id


def append_message(
    conversation_id: int,
    user_id: int,
    *,
    role: str,
    content: str,
    meta: Optional[dict] = None,
    tokens_used: Optional[int] = None,
) -> Optional[int]:
    """追加一条 message；同时更新 Conversation.message_count + last_message_at。

    - 写失败仅日志，不抛（调用方通常是 SSE 流，不能阻塞响应）
    - 返回写入的 message.id；失败返回 None
    """
    if not content:
        return None
    try:
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            conv = _load_owned_conv(db, conversation_id, user_id)
            if conv is None:
                logger.warning("[conversations] append: conv %s 不属于 user %s", conversation_id, user_id)
                return None
            msg = Message(
                conversation_id=conversation_id,
                role=role,
                content=content,
                meta=meta,
                tokens_used=tokens_used,
            )
            db.add(msg)
            db.flush()
            # 更新会话统计
            conv.message_count = (conv.message_count or 0) + 1
            conv.last_message_at = datetime.utcnow()
            # 首条 user message 自动填 title（Q15）
            if role == "user" and not conv.title:
                conv.title = _auto_title(content)
            db.commit()
            return msg.id
    except Exception as e:  # noqa: BLE001
        logger.exception("[conversations] append_message 失败：%s", e)
        return None


def conversation_token_sum(conversation_id: int, user_id: int) -> int:
    """返回该会话累计 tokens_used 之和（缺 token 的消息按 content 长度 / 4 粗估）。"""
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = _load_owned_conv(db, conversation_id, user_id)
        if conv is None:
            return 0
        total = 0
        for m in conv.messages:
            total += m.tokens_used or max(1, len(m.content) // 4)
        return total


__all__ = ["bp", "ensure_conversation", "append_message", "conversation_token_sum"]
