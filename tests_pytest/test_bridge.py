# -*- coding: utf-8 -*-
"""tests_pytest.test_bridge
==========================
pytest 版 bridge 测试 —— 覆盖 Phase 2-3a 的核心 bug 修复：

**关键 bug**：LLM 流式输出时，`ROUTE: A|...` 这一行可能被切成两个 chunk
分两次到达（如 `ROUTE:` 和 ` A|...`）；如果不缓冲按行 flush，
前端会看到「ROUTE」字符串泄露到回答里，或者路由解析不出来。

**修复**：`agent_core/bridge.py` 用 `text_buffer` 累积，按 `\\n` flush。
超过 `MAX_BUFFER`（默认 2000 字）还没换行，强制 flush 防止 OOM。

pytest 优势：
- **fixture 工厂**：构造多种 LLM 输出分片场景
- **capsys / caplog**：捕获日志（替代 redirect_stdout）
- **parametrize**：枚举所有「分片组合」自动展开
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# 测试 1：基本的 ROUTE 行提取
# ---------------------------------------------------------------
class TestRouteLineExtraction:
    """bridge 应该从 LLM 输出里抽出 `ROUTE: A|...` 这一行，单独作为事件。"""

    def test_extract_route_line_from_full_text(self):
        from agent_core.bridge import extract_route_line

        text = "思考过程...\nROUTE: B|retrieval\n正式回答开始"
        route, clean = extract_route_line(text)
        assert route == "B"
        # 抽离后剩下的 clean 不应再含 ROUTE 行
        assert "ROUTE" not in clean

    def test_extract_when_route_in_middle(self):
        from agent_core.bridge import extract_route_line

        text = "前半部分\nROUTE: C|graphrag\n后半部分"
        route, clean = extract_route_line(text)
        assert route == "C"
        assert clean.startswith("前半部分")
        assert clean.endswith("后半部分")

    def test_no_route_returns_none(self):
        from agent_core.bridge import extract_route_line

        route, _ = extract_route_line("普通回答，没有路由行")
        assert route is None


# ---------------------------------------------------------------
# 测试 2：核心 bug —— ROUTE 被分片成多 chunk
# ---------------------------------------------------------------
class TestFragmentedRoute:
    """LLM 流式输出 ROUTE 行可能被切成 2+ chunk，bridge 必须缓冲。"""

    @pytest.mark.parametrize(
        "fragments,expected_route,expected_clean_contains",
        [
            # ROUTE 完整在一个 chunk
            (["正常\nROUTE: A|layer3\n回答"], "A", "正常"),
            # ROUTE 被切成两半
            (["正常\nROUTE", ": B|rag\n回答"], "B", "正常"),
            # ROUTE 被切成 3 段
            (["正常\nROU", "TE", ": C|graph\n回答"], "C", "正常"),
            # ROUTE 在 chunk 中间
            (["前半\n", "ROUTE: D|code\n", "后半"], "D", "后半"),
        ],
    )
    def test_route_reassembled_from_fragments(self, fragments, expected_route, expected_clean_contains):
        """无论 ROUTE 被切成几段，bridge 都要能重组 + 抽出。"""
        from agent_core.bridge import TextBuffer

        buf = TextBuffer()
        events = []
        for frag in fragments:
            for piece in buf.feed(frag):
                events.append(piece)

        # 应该看到一个 route 事件
        routes = [e for e in events if e.get("type") == "route"]
        assert len(routes) == 1, f"应有 1 个 route 事件，实际 {len(routes)}: {events}"
        assert routes[0]["route"] == expected_route

        # text 事件里不应泄露 ROUTE 字样
        text_events = [e for e in events if e.get("type") == "text"]
        joined_text = "".join(e["data"] for e in text_events)
        assert "ROUTE" not in joined_text, f"ROUTE 字样不应泄露到 text 事件，实际：{joined_text!r}"
        assert expected_clean_contains in joined_text


# ---------------------------------------------------------------
# 测试 3：MAX_BUFFER 强制 flush（防 OOM）
# ---------------------------------------------------------------
class TestBufferOverflow:
    """如果 LLM 一直没输出 \\n，buffer 不能无限增长。"""

    def test_force_flush_when_buffer_too_long(self):
        from agent_core.bridge import TextBuffer

        buf = TextBuffer(max_size=100)  # 显式设小一点
        # 喂 500 个字符但没换行
        big = "x" * 500
        events = list(buf.feed(big))
        # 应该被强制 flush（切到 100 字一截）
        text_events = [e for e in events if e.get("type") == "text"]
        total = sum(len(e["data"]) for e in text_events)
        assert total == 500, f"应该 flush 全部 500 字，实际 {total}"

    def test_no_flush_when_buffer_under_limit(self):
        from agent_core.bridge import TextBuffer

        buf = TextBuffer(max_size=200)
        events = list(buf.feed("hello"))  # 5 字，远小于 200
        # 没换行 + 没超限 → 不 flush
        assert events == []


# ---------------------------------------------------------------
# 测试 4：flush 后 buffer 清空
# ---------------------------------------------------------------
class TestBufferReset:
    def test_buffer_drained_after_flush(self):
        from agent_core.bridge import TextBuffer

        buf = TextBuffer()
        buf.feed("第一段\n")
        # 第二段继续累积（没换行）→ 此时 buffer 不为空
        buf.feed("第二段")
        # finalize 强制 flush 残余
        tail_events = list(buf.finalize())
        joined = "".join(e["data"] for e in tail_events if e.get("type") == "text")
        assert "第二段" in joined
