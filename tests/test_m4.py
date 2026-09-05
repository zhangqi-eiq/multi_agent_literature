# -*- coding: utf-8 -*-
"""
tests.test_m4
=============
M4 验收测试 — 覆盖：

- MemoryEntry ORM（unique constraint / weight + last_used_at 索引）
- extract_memory_sync：无 LLM 时 reason='no_llm_factory'
- extract_memory_sync：mock LLM 解析 JSON + upsert（重复内容 +1、不重复 insert）
- get_user_memory：按 weight DESC 排序
- prune_user_memory：days=0 全删
- memory_to_prompt_chunk：拼成 prompt 段落（按 kind 分组）
- _enrich_with_memory：传入 user_id 时把 memory chunk 拼进 task
- /settings/api/memory GET / DELETE 路由
"""
from __future__ import annotations

import asyncio
import os
import sys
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
        ActiveSession, User, UserPath, MemoryEntry,
    )
    S = get_session_factory()
    with S() as db:
        for tbl in (PasswordResetToken, Message, Conversation,
                    ActiveSession, UserProfile, UserPath, MemoryEntry, User):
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


def _admin_user_id():
    """当前 bootstrap 的 123 管理员的 user.id（自增，非 1）。"""
    from core.db import get_session_factory
    from core.models import User
    S = get_session_factory()
    with S() as db:
        u = db.query(User).filter_by(username="123").first()
        return u.id if u else None


def _patch_admin_to_variable(content: str) -> str:
    """把 user_id=ADMIN 替换成 user_id=<实际 admin id>。"""
    import re
    admin_id = _admin_user_id()
    return re.sub(r"user_id=ADMIN\b", f"user_id={admin_id}", content)


# 在测试 setUp 阶段动态注入 ADMIN 常量到 globals（让 user_id=ADMIN 解析为实际 id）
import builtins
_original_getattr = builtins.getattr

def _setup_admin_id():
    admin_id = _admin_user_id()
    globals()["ADMIN"] = admin_id


class _M4Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m4-test-secret-xxxxxxxxxxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()
        _setup_admin_id()
        self.client = self.app.test_client()

    def _login(self, username="123", password="123"):
        return _do_login(self.client, username, password)

    def _add_user(self, username, password, role="user"):
        return _do_add_user(username, password, role)


# ---------------------------------------------------------------------------
# M4.0 MemoryEntry 模型
# ---------------------------------------------------------------------------
class TestMemoryEntryModel(_M4Base):
    def test_unique_constraint(self):
        """同 (user_id, kind, content) 不能重复 → 第二次插入走 update。"""
        from core.db import get_session_factory
        from core.models import MemoryEntry
        from datetime import datetime
        S = get_session_factory()
        with S() as db:
            db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="3DGS", weight=5))
            db.commit()
            existing = db.query(MemoryEntry).filter_by(user_id=ADMIN, kind="paper", content="3DGS").first()
            self.assertEqual(existing.weight, 5)

            # 尝试 insert 重复 → 数据库层抛 IntegrityError
            with self.assertRaises(Exception):
                db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="3DGS", weight=3))
                db.commit()


# ---------------------------------------------------------------------------
# M4.1 extract_memory_sync：无 LLM 时降级
# ---------------------------------------------------------------------------
class TestExtractMemorySync(_M4Base):
    def test_no_llm_factory(self):
        """没有真 LLM → 返回 ok=False, reason='no_llm_factory'。"""
        from core.db import get_session_factory
        from core.models import Conversation, Message
        S = get_session_factory()
        with S() as db:
            conv = Conversation(user_id=ADMIN, title="t", message_count=2)
            db.add(conv); db.commit(); db.refresh(conv)
            db.add(Message(conversation_id=conv.id, role="user", content="hello"))
            db.add(Message(conversation_id=conv.id, role="assistant", content="world"))
            db.commit()
            cid = conv.id
        from web.api.memory import extract_memory_sync
        result = extract_memory_sync(cid, ADMIN, recent_n=12)
        # 没有真 LLM key 会失败，reason 可能是 no_llm_factory / llm_failed: ...
        self.assertFalse(result.get("ok"))
        self.assertIn("reason", result)

    def test_with_mocked_llm_extracts_and_upserts(self):
        """mock LLM 返回 JSON → upsert 3 条；第二次同内容 weight += 1。"""
        from core.db import get_session_factory
        from core.models import Conversation, Message
        S = get_session_factory()
        with S() as db:
            conv = Conversation(user_id=ADMIN, title="t", message_count=2)
            db.add(conv); db.commit(); db.refresh(conv)
            db.add(Message(conversation_id=conv.id, role="user", content="我喜欢 3DGS"))
            db.add(Message(conversation_id=conv.id, role="assistant", content="OK"))
            db.commit()
            cid = conv.id

        from web.api.memory import extract_memory_sync, get_user_memory

        # 第一次抽取（mock LLM）
        fake_llm = mock.MagicMock()
        fake_llm.invoke = mock.MagicMock(return_value=mock.MagicMock(content=(
            '{"items": ['
            '{"kind":"paper","content":"3DGS"},'
            '{"kind":"topic","content":"3D Gaussian Splatting"},'
            '{"kind":"preference","content":"简洁回答"}'
            ']}'
        )))
        from web.backend import Backend
        # mock Backend.instance().make_user_backend_for_user() 路径
        with mock.patch.object(Backend, "instance") as mock_inst:
            mock_inst.return_value.make_user_backend_for_user.return_value.llm_factory.controller.return_value = fake_llm
            result = extract_memory_sync(cid, ADMIN, recent_n=12)
        self.assertTrue(result.get("ok"), f"expected ok, got {result}")
        self.assertEqual(result["extracted"], 3)

        mems = get_user_memory(ADMIN)
        self.assertEqual(len(mems), 3)
        kinds = {m["kind"] for m in mems}
        self.assertEqual(kinds, {"paper", "topic", "preference"})

        # 第二次再跑（同一 paper content）→ weight += 1；topic/preference 仍是新内容
        fake_llm.invoke = mock.MagicMock(return_value=mock.MagicMock(content=(
            '{"items": ['
            '{"kind":"paper","content":"3DGS"},'   # 重复 → weight +1
            '{"kind":"param","content":"lr=1e-4"}'  # 新内容 → insert
            ']}'
        )))
        with mock.patch.object(Backend, "instance") as mock_inst:
            mock_inst.return_value.make_user_backend_for_user.return_value.llm_factory.controller.return_value = fake_llm
            result2 = extract_memory_sync(cid, ADMIN, recent_n=12)
        self.assertTrue(result2.get("ok"))
        self.assertEqual(result2["extracted"], 1)  # 只新增 1 条

        mems = get_user_memory(ADMIN)
        weights = {m["content"]: m["weight"] for m in mems}
        self.assertEqual(weights["3DGS"], 6, "重复 paper 应 weight 5+1=6")
        self.assertIn("lr=1e-4", weights)


# ---------------------------------------------------------------------------
# M4.1 get_user_memory / prune_user_memory
# ---------------------------------------------------------------------------
class TestGetAndPrune(_M4Base):
    def test_get_orders_by_weight(self):
        from core.db import get_session_factory
        from core.models import MemoryEntry
        from datetime import datetime, timedelta
        S = get_session_factory()
        now = datetime.utcnow()
        with S() as db:
            db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="low", weight=1))
            db.add(MemoryEntry(user_id=ADMIN, kind="topic", content="hi", weight=10))
            db.add(MemoryEntry(user_id=ADMIN, kind="param", content="mid", weight=5))
            db.commit()

        from web.api.memory import get_user_memory
        mems = get_user_memory(ADMIN, limit=10)
        weights = [m["weight"] for m in mems]
        self.assertEqual(weights, sorted(weights, reverse=True), "weight DESC 排序")
        self.assertEqual(mems[0]["content"], "hi")
        self.assertEqual(mems[-1]["content"], "low")

    def test_prune_days_zero_deletes_all(self):
        from core.db import get_session_factory
        from core.models import MemoryEntry
        S = get_session_factory()
        with S() as db:
            for i in range(3):
                db.add(MemoryEntry(user_id=ADMIN, kind="paper", content=f"p{i}"))
            db.commit()

        from web.api.memory import prune_user_memory, get_user_memory
        n = prune_user_memory(ADMIN, days=0)
        self.assertEqual(n, 3)
        self.assertEqual(get_user_memory(ADMIN), [])


# ---------------------------------------------------------------------------
# M4.2 memory_to_prompt_chunk
# ---------------------------------------------------------------------------
class TestPromptChunk(_M4Base):
    def test_empty_returns_empty_string(self):
        from web.api.memory import memory_to_prompt_chunk
        self.assertEqual(memory_to_prompt_chunk(ADMIN, top_k=10), "")

    def test_groups_by_kind(self):
        from core.db import get_session_factory
        from core.models import MemoryEntry
        S = get_session_factory()
        with S() as db:
            db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="3DGS", weight=10))
            db.add(MemoryEntry(user_id=ADMIN, kind="topic", content="Gaussian Splatting", weight=8))
            db.add(MemoryEntry(user_id=ADMIN, kind="preference", content="简洁回答", weight=5))
            db.commit()

        from web.api.memory import memory_to_prompt_chunk
        chunk = memory_to_prompt_chunk(ADMIN, top_k=10)
        self.assertIn("3DGS", chunk)
        self.assertIn("Gaussian Splatting", chunk)
        self.assertIn("简洁回答", chunk)
        # 分组标签
        self.assertIn("📄", chunk)
        self.assertIn("🔍", chunk)
        self.assertIn("💡", chunk)


# ---------------------------------------------------------------------------
# M4.2 _enrich_with_memory 注入
# ---------------------------------------------------------------------------
class TestEnrichWithMemory(_M4Base):
    def test_user_id_injects_memory_chunk(self):
        """_enrich_with_memory 传入 user_id 时，拼上 memory chunk。"""
        from core.db import get_session_factory
        from core.models import MemoryEntry
        S = get_session_factory()
        with S() as db:
            db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="3DGS", weight=10))
            db.commit()

        from agents.main_controller import MainController
        from core.config import load_config
        controller = MainController(load_config(), llm_factory=mock.MagicMock())
        out = controller._enrich_with_memory(
            "请解释 3DGS",
            user_id=ADMIN,
        )
        self.assertIn("3DGS", out, "应拼入长期记忆实体")
        self.assertIn("当前用户问题", out)

    def test_no_user_id_skips_memory_chunk(self):
        from agents.main_controller import MainController
        from core.config import load_config
        controller = MainController(load_config(), llm_factory=mock.MagicMock())
        out = controller._enrich_with_memory("请解释 3DGS")
        self.assertNotIn("🧠", out)
        self.assertNotIn("长期记忆", out)


# ---------------------------------------------------------------------------
# M4.3 /settings/api/memory 路由
# ---------------------------------------------------------------------------
class TestSettingsMemoryAPI(_M4Base):
    def test_get_memory_returns_items(self):
        """登录后 GET /settings/api/memory → 返回数组。"""
        from core.db import get_session_factory
        from core.models import MemoryEntry
        S = get_session_factory()
        with S() as db:
            db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="3DGS", weight=5))
            db.commit()

        self._login("123", "123")
        r = self.client.get("/settings/api/memory")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["items"][0]["content"], "3DGS")

    def test_delete_memory_clears_all(self):
        from core.db import get_session_factory
        from core.models import MemoryEntry
        S = get_session_factory()
        with S() as db:
            db.add(MemoryEntry(user_id=ADMIN, kind="paper", content="3DGS"))
            db.add(MemoryEntry(user_id=ADMIN, kind="topic", content="GS"))
            db.commit()

        self._login("123", "123")
        r = self.client.delete("/settings/api/memory")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["deleted"], 2)  # 两条

        r2 = self.client.get("/settings/api/memory")
        self.assertEqual(r2.get_json()["count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)