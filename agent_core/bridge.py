# -*- coding: utf-8 -*-
"""
agent_core/bridge.py —— GRAPH → SSE 事件适配层
=========================================================
- 模块加载时把 agent_core/ 加到 sys.path，再 import graph
- warmup() 预热 _get_layer3 / _get_embedder / _get_rewriter
  （消掉首请求 17.3s + 14.3s 冷启动）
- stream_turn() 跑 GRAPH.stream 双模式，yield 与现有 SSE 协议一致的事件：
    start → decision → tool* → delta* → done（+ error）
- ROUTE 行过滤器（修 D1）：行首匹配的整行吞掉，转 decision 事件
- _safe() surrogate 清洗（Windows 下 LLM 输出含 \\udcXX 会炸 json.dumps）

SSE 协议保持不变，前端 qa.js 零改动即可复用。
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, List, Optional

# ============================================================
# 1. sys.path 注入 + .env 加载
# ============================================================
_AGENT_CORE_DIR = Path(__file__).resolve().parent
if str(_AGENT_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_CORE_DIR))

# 加载工程根 .env（Phase 0 起密钥全部走 env）
# 路径：agent_core/bridge.py → ../.env（即工程根）
_PROJECT_ROOT = _AGENT_CORE_DIR.parent
_ENV_FILE = _PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(str(_ENV_FILE), override=False)
    except Exception:
        pass

# ============================================================
# 2. 延迟 import（避免模块级触发 bge-m3 加载）
# ============================================================
_GRAPH = None
_TOOLS = None
_LOCK = threading.Lock()

log = logging.getLogger(__name__)


def _get_graph():
    """单例 GRAPH。线程安全。"""
    global _GRAPH
    if _GRAPH is None:
        with _LOCK:
            if _GRAPH is None:
                from graph import GRAPH as _G
                _GRAPH = _G
    return _GRAPH


def _get_tools():
    """单例 TOOLS 列表。"""
    global _TOOLS
    if _TOOLS is None:
        from tools import TOOLS
        _TOOLS = TOOLS
    return _TOOLS


# ============================================================
# 3. surrogate 清洗（参考 agent_graph/runner.py:_safe）
# ============================================================
def _safe(s) -> str:
    """强制把任意字符串转为合法 UTF-8，surrogate 替换为 U+FFFD。"""
    if not isinstance(s, str):
        s = str(s)
    try:
        return s.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    except Exception:
        return repr(s)


# ============================================================
# 4. ROUTE 行过滤器（修 D1）
# ============================================================
# 匹配行首：ROUTE: A | 理由 | paper_id  /  ROUTE: B | ...  /  ROUTE:layer3 | ...
# 允许：英/中冒号、可选空格、大小写 A-D 或全名
_ROUTE_RE = re.compile(
    r"^\s*ROUTE\s*[:：]\s*"
    r"(?P<route>[A-D]|layer3|local_rag|graph_rag|code_review)"
    r"(?:\s*[|｜\|].*)?$",
    re.IGNORECASE,
)


def _extract_route_line(content: str) -> Optional[tuple[str, str]]:
    """从累积文本里尝试提取 ROUTE 行。返回 (route, reason) 或 None。

    reason 提取：用最后一个 "|" 切分；并截断到第一个 markdown 标记（**、#）避免污染。
    支持：全行只有 ROUTE / ROUTE 在首行 / 整段只有 ROUTE 行
    """
    if not content:
        return None
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _ROUTE_RE.match(line)
        if m:
            # reason = 最后一个 "|" 之后的内容
            parts = re.split(r"[|｜\|]", line)
            reason = parts[-1].strip() if len(parts) >= 2 else ""
            # 截断到第一个 markdown 标记，避免 LLM 后续内容混入 reason
            for marker in ("**", "##", "# "):
                idx = reason.find(marker)
                if idx > 0:
                    reason = reason[:idx].strip()
                    break
            return m.group("route").upper(), reason
        # 首行不是 ROUTE → 跳出
        return None
    return None


def _strip_route_lines(content: str) -> str:
    """把所有 ROUTE 行从文本里去掉。用于 delta 事件的内容清洗。

    2026-09-03 修：实际增量到达时，ROUTE 行可能被分片（'ROU' 下一 chunk 才到 'TE: A'）。
    这里用累积缓冲 + 按行匹配；单 token 含半行也算「行首」，等换行/EOF 再判断。
    """
    if not content:
        return content
    out_lines = []
    for line in content.splitlines(keepends=True):
        stripped = line.strip()
        # 完全匹配 OR 行首是 ROUTE 前缀（残缺也算）
        if _ROUTE_RE.match(stripped):
            continue
        if stripped.startswith("ROUTE") or stripped.startswith("ROUTE "):
            # 可能是分片未完，先原样保留，下一 chunk 再判断
            # 但若行末已有 "|" 或 "｜" 或已见换行，仍按完整行处理
            if any(t in stripped for t in ("|", "｜")) or "\n" in line:
                continue
            # 否则当作"未完整"，保留
            out_lines.append(line)
            continue
        out_lines.append(line)
    return "".join(out_lines)


# ============================================================
# 5. warmup
# ============================================================
def warmup() -> None:
    """预热 layer3 索引 + bge-m3 embedder + HyDE rewriter。

    Flask app.py 在 with app.app_context() 启动块调一次。
    """
    t0 = time.time()
    log.info("[bridge] warmup 开始")
    # 触发图构建（17.3s）
    _get_graph()
    # 触发 layer3 索引加载
    try:
        from tools import _get_layer3
        _get_layer3()
    except Exception as e:  # noqa: BLE001
        log.warning("[bridge] layer3 预热失败：%s", e)
    # 触发 embedder 加载（~14s，~2.3GB 显存）
    try:
        from tools import _get_embedder
        _get_embedder()
    except Exception as e:  # noqa: BLE001
        log.warning("[bridge] embedder 预热失败：%s", e)
    # 触发 HyDE rewriter 初始化
    try:
        from tools import _get_rewriter
        _get_rewriter()
    except Exception as e:  # noqa: BLE001
        log.warning("[bridge] rewriter 预热失败：%s", e)
    log.info("[bridge] warmup 完成 %.1fs", time.time() - t0)


# ============================================================
# 6. stream_turn —— 主入口
# ============================================================
def stream_turn(
    user_input: str,
    thread_id: str,
    allowed_papers: Optional[List[str]] = None,
) -> Iterator[tuple[str, Any]]:
    """跑一轮 GRAPH.stream，yield (evt_type, data) 事件。

    事件协议（与现有 /qa/api/ask SSE 兼容）：
        ("start", {"conversation_id":..., "ts":...})
        ("decision", {"intent":..., "confidence":..., "reason":...})  # 来自 ROUTE 行
        ("tool", {"tool":..., "status":"start"|"done", "description"?:...})  # 多次
        ("retrieval_results", [...])  # 工具返回内容（当是 search_* 时）
        ("delta", "text chunk")  # 多次
        ("done", {"final_response":..., ...})

    异常时额外 yield ("error", {"message":..., "code":...})
    """
    from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
    # Phase 3a (2026-09-04): 撤销 ACL ContextVar，所有论文全可见。

    graph = _get_graph()
    cfg = {"configurable": {"thread_id": thread_id}}
    t0 = time.time()

    # 1) start 事件
    yield ("start", {
        "ts": datetime.utcnow().isoformat(),
        "thread_id": thread_id,
    })

    # 2) 累积状态
    decision_emitted = False
    tool_started = set()  # 防止重复 start
    final_text_chunks: List[str] = []  # 收集所有 delta
    last_error: Optional[str] = None
    text_buffer: str = ""  # 累积 token 缓冲，按行 commit

    def _flush_text_buffer(force: bool = False) -> str:
        """把缓冲里完整行刷出，残留半行保留等下一 chunk。force=True 时全刷。"""
        nonlocal text_buffer
        if not text_buffer:
            return ""
        if force:
            out, text_buffer = text_buffer, ""
            return out
        # 含 \n 才分割
        if "\n" not in text_buffer:
            return ""
        idx = text_buffer.rfind("\n")
        out = text_buffer[: idx + 1]
        text_buffer = text_buffer[idx + 1 :]
        return out

    # 3) 双模式 stream
    try:
        for mode, chunk in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            config=cfg,
            stream_mode=["values", "messages"],
        ):
            # ---- values 模式：完整状态 ----
            if mode == "values":
                msgs = chunk.get("messages") or []
                if not msgs:
                    continue
                last = msgs[-1]
                if isinstance(last, AIMessage):
                    # 工具调用开始
                    if getattr(last, "tool_calls", None):
                        for tc in last.tool_calls:
                            tn = tc.get("name", "")
                            if tn in tool_started:
                                continue
                            tool_started.add(tn)
                            args = tc.get("args") or {}
                            desc = args.get("paper_id") or args.get("query") or args.get("keyword") or ""
                            yield ("tool", {
                                "tool": tn,
                                "status": "start",
                                "description": _safe(str(desc))[:200],
                            })
                continue

            # ---- messages 模式：token 增量 ----
            msg, meta = chunk
            node = (meta or {}).get("langgraph_node", "")
            if node == "tools":
                continue
            if not isinstance(msg, AIMessage):
                continue

            # 取文本 content
            content = msg.content or ""
            if isinstance(content, list):
                content = "".join(
                    c.get("text", "") if isinstance(c, dict) else str(c)
                    for c in content
                )
            content = _safe(content)
            if not content.strip():
                continue

            # ---- 累积到缓冲 ----
            text_buffer += content

            # ---- 按行 flush ----
            flushed = _flush_text_buffer(force=False)
            if not flushed:
                continue

            # ---- ROUTE 行检测（修 D1）----
            # 整段可能有多个完整行 + 一个半行（保留在 text_buffer）
            route_info = _extract_route_line(flushed)
            if route_info and not decision_emitted:
                route, reason = route_info
                intent_map = {
                    "A": "retrieval",
                    "B": "reading",
                    "C": "comparison",
                    "D": "code_review",
                    "LAYER3": "retrieval",
                    "LOCAL_RAG": "reading",
                    "GRAPH_RAG": "comparison",
                    "CODE_REVIEW": "code_review",
                }
                intent = intent_map.get(route, "unknown")
                yield ("decision", {
                    "intent": intent,
                    "confidence": 0.95,
                    "reason": _safe(reason)[:200],
                    "raw_route": route,
                })
                decision_emitted = True

            # ---- 正常 delta：清洗 ROUTE 行 + Phase 3 ACL 兜底过滤 ----
            cleaned = _strip_route_lines(flushed)
            if cleaned.strip():
                final_text_chunks.append(cleaned)
                yield ("delta", cleaned)

        # ---- 流结束：flush 残留 ----
        flushed = _flush_text_buffer(force=True)
        if flushed:
            cleaned = _strip_route_lines(flushed)
            if cleaned.strip():
                final_text_chunks.append(cleaned)
                yield ("delta", cleaned)

        # ---- 流结束 ----
        final_text = "".join(final_text_chunks)
        # 二次清洗整段（防 ROUTE 在最后）
        final_text = _strip_route_lines(final_text).strip()

        # 解析 tool done（最后看一次 ToolMessage）
        # 这里不重放，stream 期间已发；只统计
        yield ("done", {
            "final_response": final_text,
            "thread_id": thread_id,
            "elapsed_ms": int((time.time() - t0) * 1000),
        })

    except Exception as e:  # noqa: BLE001
        # 修 D4：工具异常不再静默硬答，上报 error 事件
        last_error = _safe(f"{type(e).__name__}: {e}")
        log.exception("[bridge.stream_turn] 失败")
        yield ("error", {
            "message": last_error,
            "code": "stream_failed",
            "thread_id": thread_id,
        })
        # 仍补发 done（前端不会卡住）
        yield ("done", {
            "final_response": "".join(final_text_chunks),
            "thread_id": thread_id,
            "elapsed_ms": int((time.time() - t0) * 1000),
            "error": last_error,
        })


# ============================================================
# 7. 入口测试
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print("[bridge] warmup...")
    warmup()
    print("[bridge] stream_turn test:")
    for evt, data in stream_turn("3D-HGS 论文的标题和作者是谁？", "manual_test_1"):
        if evt == "delta":
            print(f"  [delta] {_safe(data)[:80]!r}")
        else:
            print(f"  [{evt}] {data}")
