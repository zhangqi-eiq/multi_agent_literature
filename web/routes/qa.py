"""
routes.qa —— 问答蓝图。

端点：
    GET  /qa/                            → 渲染页面
    GET  /qa/api/papers                  → 当前用户可选的文献列表
    POST /qa/api/ask                     → 主控问答主入口（SSE 流式 / 或单次 JSON）
    POST /qa/api/clear                   → 清空历史（前端本地）
    GET  /qa/api/profile-context         → 返回用户画像 + 当前会话摘要（用于前端调试 + M2 prompt 透传）

M1 升级：
    - /api/ask 接受 ``conversation_id``；缺失自动新建（Q15 自动用首轮 query 前 30 字作标题）
    - 在 done 事件后把 user + assistant 两条 message 写入 messages 表
    - 调 LLM 前从 DB 加载最近 ``SHORT_TERM_WINDOW`` 条 messages 作为短期上下文
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Iterator, List, Optional

from flask import (
    Blueprint, Response, jsonify, render_template, request, stream_with_context,
)

from core.db import get_session_factory
from core.models import Conversation, Message

from web.auth import current_paths, login_required
from web.backend import Backend
from web.routes.dashboard import _template_config
from web.api.conversations import (
    ensure_conversation,
    append_message,
    conversation_token_sum,
)


logger = logging.getLogger(__name__)
bp = Blueprint("qa", __name__)

# M1.b 短期窗口：最近 N 条 messages（不是 N 轮；一轮 = user + assistant = 2 条）
SHORT_TERM_WINDOW = 12


# ---------------------------------------------------------------------------
# 短期窗口加载（DB → list[dict] 给 controller）
# ---------------------------------------------------------------------------
def _load_short_term_messages(conversation_id: int, user_id: int, limit: int = SHORT_TERM_WINDOW) -> list[dict]:
    """取最近 N 条 messages，转成 controller 期待的 {role, content} 列表。"""
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = db.query(Conversation).filter_by(id=conversation_id, user_id=user_id).first()
        if conv is None:
            return []
        msgs = (
            db.query(Message)
            .filter_by(conversation_id=conversation_id)
            .order_by(Message.id.desc())
            .limit(limit)
            .all()
        )
        # 反转成正序（最早在前），并仅保留 role + content
        out = [{"role": m.role, "content": m.content} for m in reversed(msgs)]
    return out


def _estimate_tokens(text: str) -> int:
    """估算 token 数。

    - 优先 tiktoken（cl100k_base，跟 GPT-4/Claude/Doubao 同口径）
    - tiktoken 缺失 → 兜底 ``len/4``（旧 M1.c 实现）
    """
    if not text:
        return 0
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:  # noqa: BLE001
        # 兜底：英文 ~ 4 chars / token；中文 ~ 1.5 chars / token；这里都用 4 字符
        return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@bp.route("/")
@login_required
def index():
    backend = Backend.instance()
    paths = current_paths()
    config = _template_config(backend.config, paths)
    # Phase 4 (2026-09-04): 去掉 paper_titles 传参（不再做文献框选）
    return render_template(
        "qa.html",
        config=config,
        knowledge_context="",
        active_page="qa",
    )


# ---------------------------------------------------------------------------
# APIs
# ---------------------------------------------------------------------------
@bp.route("/api/papers")
@login_required
def api_papers():
    backend = Backend.instance()
    paths = current_paths()
    user_backend = backend.make_user_backend(paths)
    papers = user_backend.list_papers()
    return jsonify({
        "ok": True,
        "papers": [
            {"filename": p["filename"], "title": p.get("title") or p["filename"]}
            for p in papers
        ],
    })


@bp.route("/api/clear", methods=["POST"])
@login_required
def api_clear():
    return jsonify({"ok": True})


@bp.route("/api/profile-context")
@login_required
def api_profile_context():
    """返回当前用户画像 + 当前会话（query 参数 ?conversation_id=N）的 summary。"""
    from web.auth import current_user
    from core.models import Conversation, UserProfile
    user = current_user()
    if not user:
        return jsonify({"ok": False, "message": "未登录"}), 401

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        prof = db.query(UserProfile).filter_by(user_id=user["id"]).first()
        out_profile = prof.to_dict() if prof else None

        cid_raw = request.args.get("conversation_id", "")
        try:
            cid = int(cid_raw) if cid_raw else None
        except ValueError:
            cid = None
        out_conv = None
        if cid:
            conv = db.query(Conversation).filter_by(id=cid, user_id=user["id"]).first()
            if conv:
                out_conv = {
                    "id": conv.id,
                    "title": conv.title,
                    "summary": conv.summary,
                    "message_count": conv.message_count,
                    "summary_up_to_message_id": conv.summary_up_to_message_id,
                }
    return jsonify({"ok": True, "profile": out_profile, "conversation": out_conv})


@bp.route("/api/ask", methods=["POST"])
@login_required
def api_ask():
    payload = request.json or {}
    user_input = (payload.get("user_input") or "").strip()
    history: List[dict] = payload.get("history") or []
    target_filenames: List[str] = payload.get("target_filenames") or []
    clarifications: dict = payload.get("clarifications") or {}

    if not user_input:
        return jsonify({"ok": False, "message": "user_input 不能为空"}), 400

    from web.auth import current_user
    user = current_user()
    user_id = user["id"]

    # M1.a/b：解析 conversation_id；缺失自动建一个
    conv_id = ensure_conversation(payload, user_id)
    # 立即把 user 消息落库（避免 LLM 失败也丢）
    user_msg_id = append_message(
        conv_id,
        user_id,
        role="user",
        content=user_input,
        meta={"client_history_len": len(history)},
        tokens_used=_estimate_tokens(user_input),
    )

    # M1.b：从 DB 加载短期窗口（包含刚插的 user message）
    selected_messages = _load_short_term_messages(conv_id, user_id, SHORT_TERM_WINDOW)

    # M1.c：加载用户画像 + 当前会话摘要
    user_profile = None
    conversation_summary = None
    try:
        from core.models import UserProfile as _UserProfile
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            prof = db.query(_UserProfile).filter_by(user_id=user_id).first()
            if prof:
                user_profile = prof.to_dict()
            conv_obj = db.query(Conversation).filter_by(id=conv_id, user_id=user_id).first()
            if conv_obj and conv_obj.summary:
                conversation_summary = conv_obj.summary
    except Exception as e:  # noqa: BLE001
        logger.debug("[qa] 加载 user_profile / summary 失败：%s", e)

    backend = Backend.instance()
    paths = current_paths()
    user_backend = backend.make_user_backend(paths)

    accept = request.headers.get("Accept", "")
    if "text/event-stream" in accept:
        return Response(
            stream_with_context(_stream_response(
                user_backend, user_input, target_filenames, history, clarifications,
                conv_id=conv_id, user_id=user_id,
                user_msg_id=user_msg_id,
                selected_messages=selected_messages,
                user_profile=user_profile,
                conversation_summary=conversation_summary,
            )),
            mimetype="text/event-stream",
        )

    # 单次 JSON 模式（非流式，保留兼容；走旧 run()）
    try:
        state = user_backend.ask(
            user_input,
            target_filenames=target_filenames,
            clarifications=clarifications,
            selected_messages=selected_messages,
            user_profile=user_profile,
            conversation_summary=conversation_summary,
        )
    except Exception as e:  # noqa: BLE001
        logger.exception("[qa.api_ask] 失败")
        return jsonify({"ok": False, "message": str(e), "conversation_id": conv_id}), 500

    # 落库 assistant
    reply = state.get("final_response") or ""
    meta = {
        "intent": state.get("intent"),
        "confidence": state.get("intent_confidence"),
        "reason": state.get("intent_reason"),
        "decision": state.get("intent") or "stay",
        "target_papers": state.get("target_papers"),
        "retrieval_results_count": len(state.get("retrieval_results") or []),
        "latency_ms": (state.get("_latency_ms") or 0),
    }
    asst_msg_id = append_message(
        conv_id, user_id,
        role="assistant",
        content=reply,
        meta=meta,
        tokens_used=_estimate_tokens(reply),
    )

    # M4：JSON 模式也触发长期记忆抽取（与流式路径一致）
    try:
        from web.api.memory import maybe_extract_memory
        maybe_extract_memory(conv_id, user_id, recent_n=12)
    except Exception as e:  # noqa: BLE001
        logger.debug("[qa.api_ask] memory extract trigger 跳过：%s", e)

    decision = {
        "intent": state.get("intent"),
        "confidence": state.get("intent_confidence"),
        "decision": state.get("intent") or "stay",
        "reason": state.get("intent_reason") or "",
    }
    return jsonify({
        "ok": True,
        "conversation_id": conv_id,
        "user_message_id": user_msg_id,
        "assistant_message_id": asst_msg_id,
        "decision": decision,
        "reply": reply,
        "target_papers": [],
        "retrieval_results": state.get("retrieval_results") or [],
        "plan": state.get("plan") or [],
        "awaiting_clarification": state.get("awaiting_clarification"),
    })


# ---------------------------------------------------------------------------
# Phase 2：SSE 流式响应（基于 agent_core/bridge.stream_turn）
# ---------------------------------------------------------------------------
def _stream_response(
    user_backend,
    user_input: str,
    target_filenames: List[str],  # Phase 4 已弃用，保留兼容
    history: List[dict],
    clarifications: Optional[dict] = None,
    *,
    conv_id: Optional[int] = None,
    user_id: Optional[int] = None,
    user_msg_id: Optional[int] = None,
    selected_messages: Optional[list[dict]] = None,
    user_profile: Optional[dict] = None,
    conversation_summary: Optional[str] = None,
) -> Iterator[str]:
    """基于 agent_graph LangGraph 的真流式 SSE（2026-09-03 重写）。

    委托 agent_core/bridge.stream_turn() 产生事件；
    事件协议保持不变，前端 qa.js 零改动即可复用。

    协议事件（顺序）：
        start → decision → tool* → delta* → error? → done

    done 永远最后；error 出现不阻断 done（partial 保留）。
    """
    t0 = datetime.utcnow()

    # 1) 解析 thread_id：每个会话对应一个 LangGraph checkpoint
    thread_id = f"conv_{conv_id}" if conv_id is not None else f"user_{user_id}"

    # 2) Phase 3a (2026-09-04): 撤销 ACL，所有用户全可见
    #    保留 user 取是为日后 audit / 限流等用
    from web.auth import current_user as _cu
    _user = _cu() or {}
    allowed_papers = None  # None = 所有人全可见（admin / user 都同权）

    # 3) 委托桥接层
    from agent_core.bridge import stream_turn as _bridge_stream
    gen = _bridge_stream(user_input, thread_id, allowed_papers=allowed_papers)

    collected_text: List[str] = []
    final_intent: Optional[str] = None
    final_confidence: Optional[float] = None
    tool_results: List[dict] = []  # 给 retrieval_results 用

    try:
        for evt_type, data in gen:
            # 同步副作用收集
            if evt_type == "delta" and isinstance(data, str):
                collected_text.append(data)
            elif evt_type == "decision" and isinstance(data, dict):
                final_intent = data.get("intent")
                final_confidence = data.get("confidence")
            elif evt_type == "tool" and isinstance(data, dict):
                if data.get("status") == "done":
                    tool_results.append(data)

            # 转 SSE 协议
            if evt_type == "done" and isinstance(data, dict):
                # 注入前端需要的字段
                data.setdefault("conversation_id", conv_id)
                data.setdefault("user_message_id", user_msg_id)
            yield _sse({"type": evt_type, "data": data})
    except Exception as e:  # noqa: BLE001
        logger.exception("[qa.stream] bridge 失败")
        yield _sse({"type": "error", "data": {"message": str(e), "code": "stream_failed"}})

    # 4) 落库 assistant message（即便 error 也要保留已收到的 partial）
    text = "".join(collected_text)
    asst_msg_id = None
    if conv_id is not None and user_id is not None and text:
        latency_ms = int((datetime.utcnow() - t0).total_seconds() * 1000)
        meta = {
            "intent": final_intent,
            "confidence": final_confidence,
            "decision": final_intent or "stay",
            "target_papers": None,
            "retrieval_results_count": len(tool_results),
            "latency_ms": latency_ms,
            "streamed": True,
        }
        asst_msg_id = append_message(
            conv_id, user_id,
            role="assistant",
            content=text,
            meta=meta,
            tokens_used=_estimate_tokens(text),
        )
        # M1.c：异步触发摘要压缩检查
        try:
            from web.api.summary import maybe_trigger_summary
            maybe_trigger_summary(conv_id, user_id)
        except Exception as e:  # noqa: BLE001
            logger.debug("[qa.stream] summary trigger 跳过：%s", e)

        # M4：异步触发长期记忆实体抽取（不阻塞 SSE）
        try:
            from web.api.memory import maybe_extract_memory
            maybe_extract_memory(conv_id, user_id, recent_n=12)
        except Exception as e:  # noqa: BLE001
            logger.debug("[qa.stream] memory extract trigger 跳过：%s", e)

    # 5) 确保 done 是最后一个（bridge 已发，这里补全缺失字段）
    # 注：bridge.stream_turn 已 yield done；若上面异常，这里不再补发
    # （前端即使没收到 done 也会从最后一条 SSE 识别为流结束）


def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


__all__ = ["bp", "SHORT_TERM_WINDOW"]