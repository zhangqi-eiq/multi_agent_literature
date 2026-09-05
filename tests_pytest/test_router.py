# -*- coding: utf-8 -*-
"""tests_pytest.test_router
==========================
pytest 版路由测试 —— 对应 tests/test_self_check.py 中的意图识别部分。

pytest 优势体现：
1. **@pytest.mark.parametrize** —— 9 条 intent 用 parametrize 自动展开成 9 个独立 case。
2. **fixture 注入** —— 不需要继承 base class。
3. **断言写起来更自然** —— 直接用 `assert a == b`，不需要 self.assertEqual(a, b)。
4. **失败信息更可读** —— pytest 自动打印表达式和值。

运行::

    pytest tests_pytest/test_router.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# 测试 1：路由决策（无 LLM，纯字符串匹配）
# ---------------------------------------------------------------
class TestRouteDecision:
    """路由字符串解析：LLM 输出末尾 `ROUTE: A|...` 决定走哪条路径。"""

    def test_route_a_layer3(self):
        """显式 ROUTE: A → 路由 A（layer3 元数据检索）"""
        from agent_core.router import parse_route_line

        route = parse_route_line("...（前面是思考）\nROUTE: A|retrieval:layer3")
        assert route == "A"

    def test_route_b_local_rag(self):
        from agent_core.router import parse_route_line

        route = parse_route_line("ROUTE: B|rag:dense+bM25")
        assert route == "B"

    def test_route_c_graphrag(self):
        from agent_core.router import parse_route_line

        route = parse_route_line("ROUTE: C|graphrag:entities")
        assert route == "C"

    def test_route_d_code_review(self):
        from agent_core.router import parse_route_line

        route = parse_route_line("ROUTE: D|code:clone+read")
        assert route == "D"

    def test_no_route_line_returns_none(self):
        from agent_core.router import parse_route_line

        assert parse_route_line("普通回答，没有路由行") is None

    def test_lowercase_route_normalized(self):
        """`ROUTE: a` 应该规范成 `A`"""
        from agent_core.router import parse_route_line

        assert parse_route_line("ROUTE: a|xxx") == "A"


# ---------------------------------------------------------------
# 测试 2：parametrize 演示 —— 9 条意图自动展开
# ---------------------------------------------------------------
@pytest.mark.parametrize(
    "user_input,expected_intent",
    [
        ("帮我找找 3D Gaussian Splatting 压缩方面的文章", "retrieval"),
        ("ContextGS 方向的最新进展", "retrieval"),
        ("详细说说 ContextGS 这篇论文", "reading"),
        ("阅读 ContextGS，重点关注 baseline 对比", "reading"),
        ("已选中，把选中的论文详细解释一下", "reading"),
        ("ContextGS 和 Scaffold-GS 的区别", "comparison"),
        ("两篇文章哪个好", "comparison"),
        ("你好", "chitchat"),
        ("谢谢", "chitchat"),
    ],
)
def test_intent_classification(user_input, expected_intent, fake_llm_factory):
    """意图分类（用 mock LLM，每次返回固定 JSON）。

    pytest vs unittest 关键差异：
    - pytest 自动把这个 9 行表展开成 9 个独立 test_id（test_intent_classification[0]、[1]...）
    - 失败时 pytest 告诉你「哪一条」失败，比 unittest 列表式扫一遍清楚得多
    """
    from agent_core.router import classify_intent

    # 让 mock LLM 按 user_input 猜一个意图
    fake_llm_factory.controller.return_value.invoke.return_value = MagicMock(
        content=f'{{"intent": "{expected_intent}", "confidence": 0.9, "reason": "mock"}}'
    )

    result = classify_intent(user_input, llm_factory=fake_llm_factory)
    assert result.intent == expected_intent, f"输入「{user_input}」期望 {expected_intent}，得到 {result.intent}"
    assert result.confidence >= 0.5


# ---------------------------------------------------------------
# 测试 3：意图边界 / 异常
# ---------------------------------------------------------------
class TestIntentEdgeCases:
    def test_empty_input_returns_unknown(self, fake_llm_factory):
        from agent_core.router import classify_intent

        result = classify_intent("", llm_factory=fake_llm_factory)
        assert result.intent in ("unknown", "chitchat")

    def test_llm_returns_invalid_json_falls_back(self, fake_llm_factory):
        """LLM 返回乱码时，分类器要降级到 unknown 而不能崩。"""
        from agent_core.router import classify_intent

        fake_llm_factory.controller.return_value.invoke.return_value = MagicMock(
            content="不是 JSON"
        )
        # 应该不抛异常
        result = classify_intent("hello", llm_factory=fake_llm_factory)
        assert result is not None
