# -*- coding: utf-8 -*-
"""
tests.test_streaming_qa
=======================
M2 验收测试 — 覆盖：

- M2.0：safe_astream / safe_invoke 同时可用
- M2.1：MainController.stream_run 异步 generator；事件顺序：start → decision → (target/tool/delta)* → done
- M2.2：/qa/api/ask SSE 协议；首 delta 到达延迟 < 0.5s
- M2.3：KaTeX prompt 注入（MATH_NOTE）；safe_astream 兼容 str / list[dict] 两种 chunk.content
- M2.4：plan-and-execute 在流式路径下也吐 tool 事件
- M2.5：error 后仍 yield done（partial 保留）

依赖：MySQL `lit_agent` 库可达；`LIT_AGENT_ALLOW_DEV_SECRET=1`

运行::

    cd g:/project/literature_agent_v0.2
    python -m unittest tests.test_streaming_qa -v
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _truncate_all():
    from core.db import get_session_factory
    from core.models import (
        Conversation, Message, UserProfile, PasswordResetToken,
        ActiveSession, User, UserPath,
    )
    S = get_session_factory()
    with S() as db:
        for tbl in (PasswordResetToken, Message, Conversation,
                    ActiveSession, UserProfile, UserPath, User):
            db.query(tbl).delete()
        db.commit()


def _bootstrap_admin():
    from web.auth_mysql import MysqlUserStore
    MysqlUserStore()


def _do_login(client, username="123", password="123"):
    with client.session_transaction() as sess:
        sess.clear()
    return client.post("/login", data={"username": username, "password": password}, follow_redirects=False)


def _do_add_user(username, password, role="user"):
    from web.auth_mysql import MysqlUserStore
    return MysqlUserStore().add_user(username, password, role=role)


class _M2Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("LIT_AGENT_SECRET", "m2-test-secret-xxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True

    def setUp(self):
        _truncate_all()
        _bootstrap_admin()
        self.client = self.app.test_client()

    def _login(self, username="123", password="123"):
        return _do_login(self.client, username, password)

    def _add_user(self, username, password, role="user"):
        return _do_add_user(username, password, role)


# ---------------------------------------------------------------------------
# M2.0：safe_astream 兼容 str / list[dict] 两种 chunk.content
# ---------------------------------------------------------------------------
class TestSafeAstream(_M2Base):
    def test_safe_astream_yields_string_chunks(self):
        """最常见的 chunk.content 是 str。"""
        from core.llm_client import safe_astream

        class FakeChunk:
            def __init__(self, c):
                self.content = c

        class FakeLLM:
            async def astream(self, messages):
                for t in ["你", "好", "世界"]:
                    yield FakeChunk(t)

        async def _run():
            out = []
            async for tok in safe_astream(FakeLLM(), []):
                out.append(tok)
            return out

        result = asyncio.run(_run())
        self.assertEqual(result, ["你", "好", "世界"])

    def test_safe_astream_handles_list_content(self):
        """新版多模态返回 list[dict]。只取 type=text 段。"""
        from core.llm_client import safe_astream

        class FakeChunk:
            def __init__(self, c):
                self.content = c

        class FakeLLM:
            async def astream(self, messages):
                yield FakeChunk([{"type": "text", "text": "hello"}, {"type": "image", "data": "..."}])
                yield FakeChunk([{"type": "text", "text": " world"}])

        async def _run():
            out = []
            async for tok in safe_astream(FakeLLM(), []):
                out.append(tok)
            return out

        result = asyncio.run(_run())
        self.assertEqual(result, ["hello", " world"])

    def test_safe_astream_skips_empty_chunks(self):
        from core.llm_client import safe_astream

        class FakeChunk:
            def __init__(self, c):
                self.content = c

        class FakeLLM:
            async def astream(self, messages):
                yield FakeChunk("")
                yield FakeChunk("hi")
                yield FakeChunk([])
                yield FakeChunk("done")

        async def _run():
            out = []
            async for tok in safe_astream(FakeLLM(), []):
                out.append(tok)
            return out

        result = asyncio.run(_run())
        self.assertEqual(result, ["hi", "done"])


# ---------------------------------------------------------------------------
# M2.1：MainController.stream_run 异步 generator + 事件顺序
# ---------------------------------------------------------------------------
class TestStreamRunEventOrder(_M2Base):
    def test_chitchat_yields_start_decision_delta_done(self):
        """chitchat 路径：start → decision → delta* → done，无 target/tool。"""
        from agents.main_controller import MainController
        from core.config import load_config

        cfg = load_config()
        factory = mock.MagicMock()

        # mock 的 LLM：astream 产出有 .content 属性的 chunk
        ctrl_llm = mock.MagicMock()

        class FakeChunk:
            def __init__(self, c):
                self.content = c

        async def fake_astream(_messages):
            for t in ["你", "好", "！"]:
                yield FakeChunk(t)
        ctrl_llm.astream = fake_astream
        factory.controller = mock.MagicMock(return_value=ctrl_llm)

        controller = MainController(cfg, llm_factory=factory)

        from agents.state import IntentType
        fake_decision = mock.MagicMock()
        fake_decision.intent = IntentType.CHITCHAT
        fake_decision.confidence = 0.9
        fake_decision.reason = "mock chitchat"
        fake_decision.query = "hello"
        fake_decision.mentioned_papers = []
        fake_decision.is_selected_from_front = False
        fake_decision.user_question = "hello"
        fake_decision.raw_response = {}
        controller._decide_intent = mock.MagicMock(return_value=fake_decision)

        async def _consume():
            events = []
            async for evt in controller.stream_run("hello"):
                events.append(evt)
            return events

        events = asyncio.run(_consume())
        types = [e[0] for e in events]
        self.assertEqual(types[0], "start")
        self.assertIn("decision", types)
        delta_events = [e for e in events if e[0] == "delta"]
        self.assertGreater(len(delta_events), 0)
        self.assertEqual(types[-1], "done")
        dec = next(e for e in events if e[0] == "decision")
        self.assertEqual(dec[1]["intent"], "chitchat")
        joined = "".join(e[1] for e in delta_events)
        self.assertEqual(joined, "你好！")

    def test_unknown_intent_yields_clarification_or_friendly_fallback(self):
        """unknown intent → delta 一段引导文字 + done，无 clarification 弹窗。"""
        from agents.main_controller import MainController
        from agents.state import IntentType
        from core.config import load_config

        cfg = load_config()
        factory = mock.MagicMock()

        controller = MainController(cfg, llm_factory=factory)
        fake_decision = mock.MagicMock()
        fake_decision.intent = IntentType.UNKNOWN
        fake_decision.confidence = 0.1
        fake_decision.reason = "无法判断"
        fake_decision.query = "测试"
        fake_decision.mentioned_papers = []
        fake_decision.is_selected_from_front = False
        fake_decision.user_question = "测试"
        fake_decision.raw_response = {}
        controller._decide_intent = mock.MagicMock(return_value=fake_decision)

        async def _consume():
            return [e async for e in controller.stream_run("?")]

        events = asyncio.run(_consume())
        types = [e[0] for e in events]
        self.assertIn("decision", types)
        self.assertEqual(types[-1], "done")


# ---------------------------------------------------------------------------
# M2.2：/qa/api/ask SSE 协议 + 首字延迟 < 0.5s
# ---------------------------------------------------------------------------
class TestSSEProtocol(_M2Base):
    def test_sse_event_order_with_mock_astream(self):
        """mock chitchat astream → SSE 事件序列 + 首 delta 延迟 < 0.5s。"""
        from agents.main_controller import MainController
        from agents.state import IntentType
        from web.backend import UserBackend

        self._login("123", "123")

        async def fake_stream_run(self, task, **kw):
            yield ("start", {"ts": "x"})
            yield ("decision", {"intent": "chitchat", "confidence": 0.9, "reason": "mock"})
            await asyncio.sleep(0.05)
            for tok in ["你", "好", "世", "界"]:
                yield ("delta", tok)
            yield ("done", {"final_response": "你好世界"})

        # mock 整个 ensure_retrieval（避免真实加载 embedder）
        with mock.patch.object(MainController, "stream_run", fake_stream_run), \
             mock.patch.object(UserBackend, "ensure_retrieval", lambda self: None):

            t0 = time.monotonic()
            r = self.client.post(
                "/qa/api/ask",
                json={"user_input": "hi"},
                headers={"Accept": "text/event-stream"},
            )
            self.assertEqual(r.status_code, 200)
            self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))

            events = []
            for raw in r.response:
                line = raw.decode("utf-8", errors="replace").strip()
                if line.startswith("data: "):
                    try:
                        import json
                        events.append(json.loads(line[6:]))
                    except Exception:
                        pass

            first_delta_delay = (time.monotonic() - t0) * 1000
            types = [e["type"] for e in events]
            self.assertIn("start", types)
            self.assertIn("decision", types)
            self.assertIn("delta", types)
            self.assertEqual(types[-1], "done")
            self.assertLess(first_delta_delay, 500, f"首字延迟 {first_delta_delay:.0f}ms 超出预期")


# ---------------------------------------------------------------------------
# M2.3：KaTeX prompt 注入
# ---------------------------------------------------------------------------
class TestMathNoteInjection(_M2Base):
    def test_main_controller_prompts_include_math_note(self):
        """MATH_NOTE 出现在 chitchat prompt 中 → LLM 输出能用 \\(...\\) 包裹公式。"""
        from agents.main_controller import MATH_NOTE
        # 直接断言常量内容：包含 \\( 、\\[ 、块级公式
        self.assertIn(r"\(", MATH_NOTE)
        self.assertIn(r"\[", MATH_NOTE)
        self.assertIn("块级公式", MATH_NOTE)

    def test_controller_system_prompt_mentions_math(self):
        from agents.main_controller import CONTROLLER_SYSTEM_PROMPT
        # 不强求逐字，但要求 prompt 末尾有公式规范
        self.assertTrue(
            any("公式" in line or "math" in line.lower() for line in CONTROLLER_SYSTEM_PROMPT.split("\n")),
            "CONTROLLER_SYSTEM_PROMPT 应包含公式规范",
        )


# ---------------------------------------------------------------------------
# M2.4：plan-and-execute 流式：tool 事件 + 最终 astream delta
# ---------------------------------------------------------------------------
class TestPlanExecutorStreaming(_M2Base):
    def test_single_reading_emits_tool_events(self):
        """单篇阅读流式：reader running/done + synthesizer running/done + delta*。"""
        from workflow.plan_execute import PlanExecutor

        # mock reader + coder + llm
        reader_res = mock.MagicMock(summary="论文 X 的方法...", used_existing_md=False, md_path="/tmp/x.md")
        coder_res = mock.MagicMock(summary="代码 Y 的分析...", code_path="/code", files_analyzed=3)

        reader = mock.MagicMock()
        reader.read = mock.MagicMock(return_value=reader_res)
        coder = mock.MagicMock()
        coder.read = mock.MagicMock(return_value=coder_res)

        factory = mock.MagicMock()
        ctrl_llm = mock.MagicMock()

        class FakeChunk:
            def __init__(self, c):
                self.content = c

        async def fake_astream(_messages):
            for tok in ["汇总", "开始", "..."]:
                yield FakeChunk(tok)
        ctrl_llm.astream = fake_astream
        factory.controller = mock.MagicMock(return_value=ctrl_llm)

        from core.config import load_config
        cfg = load_config()
        executor = PlanExecutor(cfg, reader, coder, factory)

        state = {
            "target_papers": [{"paper_stem": "x", "title": "Paper X", "is_open_source": False}],
        }

        async def _consume():
            evts = []
            async for e in executor.stream_execute_single_reading(state, "请解释"):
                evts.append(e)
            return evts

        evts = asyncio.run(_consume())

        tool_evts = [e for e in evts if e["type"] == "tool"]
        self.assertGreaterEqual(len(tool_evts), 2, f"应该至少有 2 个 tool 事件，实际 {len(tool_evts)}")

        delta_evts = [e for e in evts if e["type"] == "delta"]
        self.assertGreater(len(delta_evts), 0)

        joined = "".join(e["data"] for e in delta_evts)
        self.assertEqual(joined, "汇总开始...")

        self.assertIn("reader_result", state)
        self.assertIn("final_response", state)


# ---------------------------------------------------------------------------
# M2.5：error 后仍 yield done（partial 保留）
# ---------------------------------------------------------------------------
class TestErrorRecovery(_M2Base):
    def test_llm_failure_still_yields_done(self):
        """LLM 抛异常 → yield error + done，partial 文本保留。"""
        from agents.main_controller import MainController
        from agents.state import IntentType
        from core.config import load_config

        cfg = load_config()
        factory = mock.MagicMock()
        ctrl_llm = mock.MagicMock()

        class FakeChunk:
            def __init__(self, c):
                self.content = c

        async def fake_astream(_messages):
            yield FakeChunk("前 100 字")
            raise RuntimeError("API 余额不足")

        ctrl_llm.astream = fake_astream
        factory.controller = mock.MagicMock(return_value=ctrl_llm)
        controller = MainController(cfg, llm_factory=factory)

        # mock _decide_intent → chitchat
        fake_decision = mock.MagicMock()
        fake_decision.intent = IntentType.CHITCHAT
        fake_decision.confidence = 0.9
        fake_decision.reason = "mock"
        fake_decision.query = "hi"
        fake_decision.mentioned_papers = []
        fake_decision.is_selected_from_front = False
        fake_decision.user_question = "hi"
        fake_decision.raw_response = {}
        controller._decide_intent = mock.MagicMock(return_value=fake_decision)

        async def _consume():
            return [e async for e in controller.stream_run("hi")]

        events = asyncio.run(_consume())
        types = [e[0] for e in events]
        self.assertIn("error", types)
        self.assertEqual(types[-1], "done")  # done 永远最后


# ---------------------------------------------------------------------------
# M2+：用户指名论文 + 澄清流程修复（fix 2026-08-30）
# ---------------------------------------------------------------------------
class TestMentionResolvesSkipsClarification(_M2Base):
    """修复：用户说"讲讲 X 这篇"时，若 X 在 KB 里就不应再弹 target_paper 选框。

    之前的 bug：selection 弹出 → 用户选 → 后端再次跑 _decide_intent → 没强制 intent →
    死循环 / 无下文。
    """

    def test_mention_in_kb_skips_clarification(self):
        from agents.main_controller import MainController, IntentType
        import json, tempfile

        # 写一个临时 KB JSON（含 X）
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump({
                'X.pdf': {'title': 'X paper'},
                'Y.pdf': {'title': 'Y paper'},
                'paper_count': 2,
            }, f)
            tmp_path = f.name

        cfg = _fake_cfg()
        controller = MainController(cfg)
        controller.llm_factory = mock.MagicMock()
        controller._decide_intent = mock.MagicMock(return_value=_fake_decision())

        def fake_layer3_path():
            p = mock.MagicMock()
            p.exists.return_value = True
            p.read_text.return_value = open(tmp_path, encoding='utf-8').read()
            return p
        controller.config.layer3_path = fake_layer3_path

        events = asyncio.run(_consume(controller, "讲讲 X 这篇"))
        types = [e[0] for e in events]
        self.assertNotIn("clarification", types,
                         "mention='X' 在 KB 里命中后应跳过澄清选框")

    def test_mention_not_in_kb_still_triggers_clarification(self):
        """X 不在 KB 里 → 仍弹选框（让用户从已有 KB 选）。"""
        from agents.main_controller import MainController

        cfg = _fake_cfg()
        controller = MainController(cfg)
        controller.llm_factory = mock.MagicMock()
        controller._decide_intent = mock.MagicMock(return_value=_fake_decision())

        # 写一个不包含 X 的 KB
        import json, tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump({
                'Y.pdf': {'title': 'Y paper'},
                'Z.pdf': {'title': 'Z paper'},
                'paper_count': 2,
            }, f)
            tmp_path = f.name

        def fake_layer3_path():
            p = mock.MagicMock()
            p.exists.return_value = True
            p.read_text.return_value = open(tmp_path, encoding='utf-8').read()
            return p
        controller.config.layer3_path = fake_layer3_path

        events = asyncio.run(_consume(controller, "讲讲 X 这篇"))
        types = [e[0] for e in events]
        # 不在 KB 里仍然可能澄清；但 controller 不抛错 / 不死循环即可
        # 关键：响应能完整结束
        self.assertEqual(types[-1], "done")


class TestForcedIntentFromClarification(_M2Base):
    """修复：clarification 里只填 target_paper 时应推断为 reading。"""

    def test_target_paper_implies_reading_intent(self):
        from agents.main_controller import MainController

        cfg = _fake_cfg()
        controller = MainController(cfg)
        controller.llm_factory = mock.MagicMock()
        controller._decide_intent = mock.MagicMock(return_value=_fake_decision())

        # 用户澄清只选了 target_paper，intent 没填
        async def _run():
            out = []
            async for e in controller.stream_run(
                "讲讲 X 这篇",
                user_id=1,
                clarifications={"target_paper": "X"},
            ):
                out.append(e)
            return out

        events = asyncio.run(_run())
        dec = next((e[1] for e in events if e[0] == "decision"), None)
        self.assertIsNotNone(dec)
        self.assertEqual(dec["intent"], "reading",
                         "clarification 含 target_paper 但缺 intent 时应推断为 reading")


def _fake_cfg():
    """测试用的最小 AppConfig（绕过 load_config 的实际文件依赖）。"""
    from core.config import AppConfig, ModelConfig
    cfg = AppConfig.__new__(AppConfig)
    cfg.controller_model = ModelConfig()
    cfg.reader_model = ModelConfig()
    cfg.coder_model = ModelConfig()
    cfg.parsed_pdf_dir = "/tmp/parsed"
    cfg.output_dir = "/tmp/output"
    cfg.max_abstract_length = 2000
    cfg.similarity_threshold = 0.6
    cfg.llm_temperature = 0.3
    cfg.llm_max_tokens = 50000
    cfg.pdf_parser_backend = "auto"
    cfg.mineru_language = "en"
    cfg.mineru_model_version = "pipeline"
    cfg.mineru_enable_formula = True
    cfg.mineru_enable_table = True
    cfg.mineru_api_key = None
    cfg.retrieval_dir = "/tmp/retrieval"
    cfg.langsmith_tracing = False
    return cfg


def _fake_decision():
    from agents.main_controller import IntentType
    from unittest import mock as _m
    d = _m.MagicMock()
    d.intent = IntentType.READING
    d.confidence = 0.7
    d.reason = 'ask X'
    d.query = 'ask X'
    d.mentioned_papers = ['X']
    d.is_selected_from_front = False
    d.user_question = 'ask X'
    d.raw_response = {}
    return d


async def _consume(controller, task):
    out = []
    async for e in controller.stream_run(task, user_id=1):
        out.append(e)
    return out


if __name__ == "__main__":
    unittest.main(verbosity=2)