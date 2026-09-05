# -*- coding: utf-8 -*-
"""
web.api.summary
===============
M1.c 长记忆 — 摘要压缩。

触发条件（Q13，用户答复）：
    - message_count >= 50   **或**
    - 累计 tokens_used >= 0.7 × controller_model.context_window

实现要点：
    - 同步检查 + 异步执行（不阻塞主对话流）
    - 摘要 LLM：同 controller_model（Q11 用户答复）
    - 失败 fallback：保留原文，不抛
    - 增量压缩：summary_up_to_message_id 记录「已覆盖到的最大 message.id」
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import func, select

from core.config import AppConfig, get_controller_context_window, load_config
from core.db import get_session_factory
from core.langsmith_setup import APIKeyMissingError
from core.llm_client import LLMClientFactory, safe_invoke
from core.models import Conversation, Message

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 触发阈值（Q13）
# ---------------------------------------------------------------------------
TURNS_THRESHOLD = 50
TOKEN_RATIO_THRESHOLD = 0.7
# 摘要时保留最近多少条 message 不压缩
KEEP_RECENT = 12


# ---------------------------------------------------------------------------
# 触发判定
# ---------------------------------------------------------------------------
def should_compress(conv: Conversation, total_tokens: int, controller_window: int) -> bool:
    """Q13：≥50 轮 **或** tokens ≥ 0.7 × context_window。"""
    if conv.message_count >= TURNS_THRESHOLD:
        return True
    if total_tokens >= TOKEN_RATIO_THRESHOLD * controller_window:
        return True
    return False


# ---------------------------------------------------------------------------
# 同步摘要生成（直接调用 controller LLM）
# ---------------------------------------------------------------------------
SUMMARY_SYSTEM_PROMPT = """你是「文献智能体 v0.2」的摘要助手。

任务：把以下多轮对话压缩成一段**简明摘要**，要求：
1. 保留每轮的**核心意图**（检索 / 阅读 / 对比 / 闲聊）
2. 保留**关键结论**：用户问到的论文名 / 关键发现 / 决策点
3. 删除寒暄、重复表达、失败的尝试
4. 摘要长度 ≤ 400 字
5. 用**第三人称**叙述：「用户询问…」「助手回答…」
6. 输出纯文本，**不要**包裹 JSON 或 Markdown 标题
"""


def _generate_summary_text(messages: list[Message], config: AppConfig) -> Optional[str]:
    """调 controller LLM 摘要一段对话。失败返回 None。"""
    if not messages:
        return None
    # 把对话转成文本
    lines = []
    for m in messages:
        snippet = (m.content or "").strip()
        if len(snippet) > 1500:
            snippet = snippet[:1500] + "…"
        lines.append(f"[{m.role}] {snippet}")
    user_prompt = "请摘要以下对话：\n\n" + "\n".join(lines)

    try:
        factory = LLMClientFactory(config)
        llm = factory.controller()
        resp = safe_invoke(
            llm,
            [
                SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
        )
        text = (resp.content if hasattr(resp, "content") else str(resp)).strip()
        if text:
            return text
    except APIKeyMissingError as e:
        logger.warning("[summary] controller LLM 不可用：%s", e)
    except Exception as e:  # noqa: BLE001
        logger.warning("[summary] LLM 调用失败：%s", e)
    return None


# ---------------------------------------------------------------------------
# 主入口：在 done 事件后被调用
# ---------------------------------------------------------------------------
def maybe_trigger_summary(conversation_id: int, user_id: int) -> None:
    """检查是否需要压缩；需要则在后台线程跑压缩，不阻塞调用方。"""
    try:
        _check_and_maybe_compress(conversation_id, user_id, run_async=True)
    except Exception as e:  # noqa: BLE001
        logger.debug("[summary] maybe_trigger_summary 异常：%s", e)


def compress_now(conversation_id: int, user_id: int) -> dict:
    """同步压缩入口（给 manual trigger / 测试用）。"""
    return _check_and_maybe_compress(conversation_id, user_id, run_async=False)


def _check_and_maybe_compress(conversation_id: int, user_id: int, *, run_async: bool) -> dict:
    """检查 + 触发压缩的核心逻辑。"""
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = db.query(Conversation).filter_by(id=conversation_id, user_id=user_id).first()
        if conv is None:
            return {"ok": False, "reason": "会话不存在"}
        # 累计 tokens
        token_sum = db.query(func.coalesce(func.sum(Message.tokens_used), 0)).filter(
            Message.conversation_id == conversation_id,
        ).scalar() or 0
        # tokens_used 为 NULL 的消息按 len/4 粗估补全
        if token_sum == 0:
            for m in conv.messages:
                token_sum += max(1, len(m.content) // 4)

    try:
        config = load_config()
        controller_window = get_controller_context_window(config)
    except Exception:
        controller_window = 8192  # 兜底

    if not should_compress(conv, int(token_sum), controller_window):
        return {"ok": False, "reason": "未达触发阈值", "message_count": conv.message_count, "tokens": int(token_sum)}

    # 阈值已达。同步 / 异步执行
    def _runner():
        try:
            _do_compress(conversation_id, user_id, config)
        except Exception as e:  # noqa: BLE001
            logger.exception("[summary] _do_compress 失败：%s", e)

    if run_async:
        threading.Thread(target=_runner, daemon=True, name=f"summary-{conversation_id}").start()
        return {"ok": True, "triggered": True, "async": True, "message_count": conv.message_count, "tokens": int(token_sum)}
    else:
        result = _do_compress(conversation_id, user_id, config)
        return {"ok": True, "triggered": True, "async": False, **result}


def _do_compress(conversation_id: int, user_id: int, config: AppConfig) -> dict:
    """实际压缩：取 summary_up_to_message_id 之前的消息 + LLM 摘要。"""
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = db.query(Conversation).filter_by(id=conversation_id, user_id=user_id).first()
        if conv is None:
            return {"reason": "会话不存在"}
        # 取「上次摘要位置」之前 + 「保留最近 N 条」之前的消息
        anchor_id = conv.summary_up_to_message_id or 0
        msgs = (
            db.query(Message)
            .filter(
                Message.conversation_id == conversation_id,
                Message.id > anchor_id,
            )
            .order_by(Message.id)
            .all()
        )
        if len(msgs) <= KEEP_RECENT:
            return {"reason": f"待压缩消息仅 {len(msgs)} 条 ≤ 保留阈值 {KEEP_RECENT}"}

        # 把最后 KEEP_RECENT 条剥离，只压缩前面的
        to_compress = msgs[:-KEEP_RECENT]
        if not to_compress:
            return {"reason": "无待压缩消息"}
        keep_recent = msgs[-KEEP_RECENT:]

    # 调 LLM 摘要（在新 session 外）
    new_summary_text = _generate_summary_text(to_compress, config)
    if not new_summary_text:
        return {"reason": "LLM 摘要失败"}

    # 合并旧摘要 + 新摘要（如果有旧摘要的话）
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        conv = db.query(Conversation).filter_by(id=conversation_id, user_id=user_id).first()
        if conv is None:
            return {"reason": "会话不存在"}
        old_summary = conv.summary or ""
        if old_summary:
            combined = f"{old_summary}\n\n---\n\n{new_summary_text}"
            # 合并后再用 LLM 压缩一次？→ 先简单拼接，超过 1200 字就再压
            if len(combined) > 1200:
                from core.models import Message as Msg
                msgs2 = (
                    db.query(Msg)
                    .filter(Msg.conversation_id == conversation_id)
                    .order_by(Msg.id)
                    .limit(50)
                    .all()
                )
                # 用 LLM 二次压缩
                second = _generate_summary_text(msgs2, config)
                if second:
                    combined = f"[历史摘要]\n{old_summary}\n\n[更新摘要]\n{second}"
            conv.summary = combined
        else:
            conv.summary = new_summary_text
        # 标记覆盖到的最大 message.id
        last_id = to_compress[-1].id
        conv.summary_up_to_message_id = last_id
        conv.summary_at_tokens = sum((m.tokens_used or len(m.content) // 4) for m in to_compress)
        db.commit()

    logger.info(
        "[summary] conv=%d compressed %d messages (id ≤ %d) → %d 字摘要",
        conversation_id, len(to_compress), last_id, len(conv.summary or ""),
    )
    return {
        "compressed_count": len(to_compress),
        "kept_recent": len(keep_recent),
        "summary_chars": len(conv.summary or ""),
    }


__all__ = [
    "maybe_trigger_summary",
    "compress_now",
    "should_compress",
    "TURNS_THRESHOLD",
    "TOKEN_RATIO_THRESHOLD",
    "KEEP_RECENT",
]
