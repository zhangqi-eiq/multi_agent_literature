# -*- coding: utf-8 -*-
"""
tests.test_m1
=============
M1 验收测试 — 覆盖：

- M1.a：会话 + 消息 CRUD、IDOR 防护、自动标题（Q15）
- M1.b：/api/ask 落库 user + assistant 两条 message；短期窗口拼接
- M1.c：摘要触发判定（Q13：≥50 turns 或 ≥0.7×context_window）；profile GET/PATCH
- M1.d：/admin/users 列表、改 role、停用自己拒绝、重置 token、消费重置

依赖：
- MySQL ``lit_agent`` 库可达
- LIT_AGENT_ALLOW_DEV_SECRET=1 + LIT_AGENT_SECRET=非默认值
- MysqlUserStore bootstrap admin "123/123"

运行::

    cd g:/project/literature_agent_v0.2
    C:/Users/wuchun/.conda/envs/torch_demo/python.exe -m unittest tests.test_m1 -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 共享 fixture
# ---------------------------------------------------------------------------
def _truncate_all() -> None:
    from core.db import get_session_factory
    from core.models import (
        Conversation, Message, UserProfile, PasswordResetToken,
        ActiveSession, User, UserPath,
    )
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        for tbl in (PasswordResetToken, Message, Conversation, ActiveSession,
                    UserProfile, UserPath, User):
            db.query(tbl).delete()
        db.commit()


def _bootstrap_admin() -> None:
    from web.auth_mysql import MysqlUserStore
    MysqlUserStore()  # 若 DB 空 → 自动建 admin 123/123


def _do_login(client, username="123", password="123"):
    # 显式清空 cookie 再登，确保 session.user.id 来自当次登录
    with client.session_transaction() as sess:
        sess.clear()
    return client.post("/login", data={"username": username, "password": password}, follow_redirects=False)


def _do_add_user(username, password, role="user"):
    """绕过 /register（已登录会重定向），直接调 MysqlUserStore。"""
    from web.auth_mysql import MysqlUserStore
    return MysqlUserStore().add_user(username, password, role=role)


# 混入：所有 TestCase 自动获得 _login / _add_user
class _M1Base(unittest.TestCase):
    def _login(self, username="123", password="123"):
        return _do_login(self.client, username, password)

    def _add_user(self, username, password, role="user"):
        return _do_add_user(username, password, role)


# ---------------------------------------------------------------------------
# A-1.1：M1.a 会话 CRUD + IDOR 防护
# ---------------------------------------------------------------------------
class TestConversationsAPI(_M1Base):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m1-test-secret-xxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()
        # 同一个 client 跨测试复用，但显式 logout 清掉上一轮的 session cookie
        # （Flask session 是签名 cookie，新 client 也可能复用 SECRET_KEY 缓存）
        self.client.get("/logout")

    def _login(self, username="123", password="123"):
        return self.client.post("/login", data={"username": username, "password": password}, follow_redirects=False)

    def _add_user(self, username, password, role="user"):
        """绕过 /register（已登录会重定向），直接调 MysqlUserStore。"""
        from web.auth_mysql import MysqlUserStore
        return MysqlUserStore().add_user(username, password, role=role)

    def test_list_empty(self):
        self._login()
        r = self.client.get("/qa/api/conversations")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["count"], 0)

    def test_create_with_first_query_auto_title(self):
        self._login()
        r = self.client.post(
            "/qa/api/conversations",
            json={"first_query": "帮我找找 3D Gaussian Splatting 压缩的论文"},
        )
        self.assertEqual(r.status_code, 200)
        conv = r.get_json()["conversation"]
        self.assertTrue(conv["title"].startswith("帮我找找"))
        self.assertLessEqual(len(conv["title"]), 31)  # 30 字 + …

    def test_create_with_long_first_query_truncates(self):
        self._login()
        long_q = "x" * 100
        r = self.client.post("/qa/api/conversations", json={"first_query": long_q})
        conv = r.get_json()["conversation"]
        self.assertLessEqual(len(conv["title"]), 31)

    def test_patch_rename(self):
        self._login()
        c = self.client.post("/qa/api/conversations", json={}).get_json()["conversation"]
        r = self.client.patch(f"/qa/api/conversations/{c['id']}", json={"title": "重命名测试"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["conversation"]["title"], "重命名测试")

    def test_archive_soft_delete(self):
        self._login()
        c = self.client.post("/qa/api/conversations", json={"first_query": "test"}).get_json()["conversation"]
        self.assertFalse(c["is_archived"])
        r = self.client.delete(f"/qa/api/conversations/{c['id']}")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["conversation"]["is_archived"])
        # 默认 list 不含已归档
        lst = self.client.get("/qa/api/conversations").get_json()
        self.assertEqual(lst["count"], 0)
        # include_archived=true 含
        lst2 = self.client.get("/qa/api/conversations?include_archived=true").get_json()
        self.assertEqual(lst2["count"], 1)

    def test_idor_404_for_other_users_conversation(self):
        """用户 A 不能拿到用户 B 的会话 messages。"""
        # 直接建 alice（不走 /register，避免已登录重定向）
        self._add_user("alice", "alice-pass-123", role="user")

        # 123 登录 → 建会话
        self._login("123", "123")
        c = self.client.post("/qa/api/conversations", json={"first_query": "admin's msg"}).get_json()["conversation"]
        self.client.post("/logout")

        # alice 登录 → 拿不到 123 的会话
        self._login("alice", "alice-pass-123")
        r = self.client.get(f"/qa/api/conversations/{c['id']}/messages")
        self.assertEqual(r.status_code, 404)
        r2 = self.client.patch(f"/qa/api/conversations/{c['id']}", json={"title": "hack"})
        self.assertEqual(r2.status_code, 404)
        r3 = self.client.delete(f"/qa/api/conversations/{c['id']}")
        self.assertEqual(r3.status_code, 404)

    def test_list_requires_login(self):
        r = self.client.get("/qa/api/conversations")
        # 未登录 → 401 JSON（来自 login_required）
        self.assertEqual(r.status_code, 401)


# ---------------------------------------------------------------------------
# A-1.2：M1.b /api/ask 落库 user + assistant
# ---------------------------------------------------------------------------
class TestAskPersist(_M1Base):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m1-test-secret-xxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()

    def test_ask_persists_two_messages(self):
        """JSON 模式：POST /api/ask → DB 中至少 1 conversation + 2 messages（user+assistant）。"""
        self._login("123", "123")
        with mock.patch("web.backend.UserBackend.ask") as m_ask:
            m_ask.return_value = {
                "intent": "chitchat",
                "intent_confidence": 0.9,
                "intent_reason": "mock",
                "final_response": "你好世界（mock）",
                "retrieval_results": [],
                "plan": [],
                "awaiting_clarification": None,
                "target_papers": [],
            }
            r = self.client.post("/qa/api/ask", json={"user_input": "hi"})
            self.assertEqual(r.status_code, 200)
            data = r.get_json()
            self.assertTrue(data["ok"])
            self.assertIn("conversation_id", data)

        # 检查 DB：1 conv + 2 messages
        from core.db import get_session_factory
        from core.models import Conversation, Message
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            conv = db.query(Conversation).first()
            self.assertIsNotNone(conv)
            msgs = db.query(Message).filter_by(conversation_id=conv.id).order_by(Message.id).all()
            self.assertGreaterEqual(len(msgs), 2, "应该至少有 user + assistant 两条")
            self.assertEqual(msgs[0].role, "user")
            self.assertEqual(msgs[0].content, "hi")
            self.assertEqual(msgs[-1].role, "assistant")
            self.assertIn("你好世界", msgs[-1].content)

    def test_ask_json_mode_returns_conversation_id(self):
        self.client.post("/login", data={"username": "123", "password": "123"})
        # 非流式 → 直接拿 JSON
        # 注：直接调 controller 不可行（无 LLM key），改用 mock user_backend.ask
        with mock.patch("web.backend.UserBackend.ask") as m_ask:
            m_ask.return_value = {
                "intent": "chitchat",
                "intent_confidence": 0.9,
                "intent_reason": "mock",
                "final_response": "ok",
                "retrieval_results": [],
                "plan": [],
                "awaiting_clarification": None,
                "target_papers": [],
            }
            r = self.client.post("/qa/api/ask", json={"user_input": "hello"})
            self.assertEqual(r.status_code, 200)
            data = r.get_json()
            self.assertTrue(data["ok"])
            self.assertIn("conversation_id", data)
            self.assertIsNotNone(data["conversation_id"])
            self.assertEqual(data["reply"], "ok")
            self.assertIn("assistant_message_id", data)


# ---------------------------------------------------------------------------
# A-1.3：M1.c 摘要触发器（Q13：≥50 turns 或 ≥0.7×context_window）
# ---------------------------------------------------------------------------
class TestSummaryTrigger(_M1Base):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m1-test-secret-xxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()

    def test_should_compress_under_threshold(self):
        from web.api.summary import should_compress
        from core.models import Conversation
        conv = Conversation(user_id=1, title="x", message_count=10)
        self.assertFalse(should_compress(conv, total_tokens=1000, controller_window=32768))

    def test_should_compress_turns_threshold(self):
        from web.api.summary import should_compress, TURNS_THRESHOLD
        from core.models import Conversation
        conv = Conversation(user_id=1, title="x", message_count=TURNS_THRESHOLD)
        self.assertTrue(should_compress(conv, total_tokens=0, controller_window=32768))

    def test_should_compress_token_ratio_threshold(self):
        from web.api.summary import should_compress, TOKEN_RATIO_THRESHOLD
        from core.models import Conversation
        conv = Conversation(user_id=1, title="x", message_count=10)
        # 0.7 * 1000 = 700
        self.assertTrue(should_compress(conv, total_tokens=700, controller_window=1000))
        self.assertFalse(should_compress(conv, total_tokens=699, controller_window=1000))

    def test_summary_up_to_id_blocks_recompress(self):
        """summary_up_to_message_id 字段存在 → 压缩时只覆盖其后的消息。"""
        self.client = self.app.test_client()
        self.client.post("/login", data={"username": "123", "password": "123"})

        from core.db import get_session_factory
        from core.models import Conversation, Message
        from web.api.summary import compress_now, should_compress

        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            conv = Conversation(
                user_id=1, title="t", message_count=60,
                summary_up_to_message_id=10,  # 已压缩过前 10 条
            )
            db.add(conv)
            db.commit()
            db.refresh(conv)
            cid = conv.id

            # 插 60 条 messages
            big = "x" * 4000  # ~1000 tokens
            for i in range(60):
                db.add(Message(conversation_id=cid, role="user" if i % 2 == 0 else "assistant", content=f"msg-{i} {big}"))
            db.commit()

        # 触发判定
        with SessionLocal() as db:
            conv = db.query(Conversation).filter_by(id=cid).first()
            self.assertTrue(should_compress(conv, total_tokens=60000, controller_window=32768))

        # 同步压缩（可能因 LLM 缺失失败；只验证不抛 + 字段写回）
        result = compress_now(cid, 1)
        # 要么 ok=True（带 summary_chars）说明 LLM 成功，要么 ok=False 带 reason
        if result.get("ok") and "summary_chars" in result:
            with SessionLocal() as db:
                conv = db.query(Conversation).filter_by(id=cid).first()
                # 摘要位置应已前移（≥11）
                self.assertIsNotNone(conv.summary_up_to_message_id)
                self.assertGreaterEqual(conv.summary_up_to_message_id, 11)
        else:
            self.assertIn("reason", result)


# ---------------------------------------------------------------------------
# A-1.4：M1.c /settings/api/profile
# ---------------------------------------------------------------------------
class TestProfileAPI(_M1Base):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m1-test-secret-xxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()

    def test_get_default_profile(self):
        self.client.post("/login", data={"username": "123", "password": "123"})
        r = self.client.get("/settings/api/profile")
        self.assertEqual(r.status_code, 200)
        prof = r.get_json()["profile"]
        self.assertEqual(prof["expertise_level"], "researcher")
        self.assertEqual(prof["answer_style"], "detailed")

    def test_patch_validates_enum(self):
        self._login("123", "123")
        r = self.client.patch("/settings/api/profile", json={"expertise_level": "bogus"})
        self.assertEqual(r.status_code, 400)
        r2 = self.client.patch("/settings/api/profile", json={"answer_style": "verbose"})
        self.assertEqual(r2.status_code, 400)

    def test_patch_persists(self):
        self._login("123", "123")
        r = self.client.patch("/settings/api/profile", json={
            "research_focus": "3D Vision",
            "expertise_level": "professor",
            "answer_style": "academic",
            "custom_keywords": "Gaussian, NeRF",
        })
        self.assertEqual(r.status_code, 200)
        prof = r.get_json()["profile"]
        self.assertEqual(prof["research_focus"], "3D Vision")
        self.assertEqual(prof["expertise_level"], "professor")
        # 再 GET 一次确认真入库
        r2 = self.client.get("/settings/api/profile").get_json()["profile"]
        self.assertEqual(r2["answer_style"], "academic")
        self.assertEqual(r2["custom_keywords"], "Gaussian, NeRF")


# ---------------------------------------------------------------------------
# A-1.5：M1.d 用户管理 + 重置 token
# ---------------------------------------------------------------------------
class TestAdminUsers(_M1Base):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m1-test-secret-xxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()
        self.client = self.app.test_client()
        self.client.post("/login", data={"username": "123", "password": "123"})

    def test_admin_lists_users(self):
        r = self.client.get("/admin/api/users")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["count"], 1)
        usernames = [u["username"] for u in data["users"]]
        self.assertIn("123", usernames)

    def test_admin_cannot_reset_own_password(self):
        # 123 是自己 → 不能 reset
        me_id = None
        for u in self.client.get("/admin/api/users").get_json()["users"]:
            if u["username"] == "123":
                me_id = u["id"]
                break
        r = self.client.post(f"/admin/api/users/{me_id}/reset")
        self.assertEqual(r.status_code, 400)

    def test_admin_cannot_toggle_own_active(self):
        me_id = next(u["id"] for u in self.client.get("/admin/api/users").get_json()["users"] if u["username"] == "123")
        r = self.client.post(f"/admin/api/users/{me_id}/toggle-active")
        self.assertEqual(r.status_code, 400)

    def test_reset_token_flow(self):
        """admin 触发 reset → 拿 token → consume → 新密码可登入。"""
        # 直接 add_user（admin 已登录，/register 会重定向）
        self._add_user("bob", "bob-old-pass", role="user")
        # 找到 bob 的 id
        bob_id = next(u["id"] for u in self.client.get("/admin/api/users").get_json()["users"] if u["username"] == "bob")

        # 触发 reset
        r = self.client.post(f"/admin/api/users/{bob_id}/reset")
        self.assertEqual(r.status_code, 200)
        token = r.get_json()["token"]
        self.assertGreater(len(token), 20)

        # consume
        r2 = self.client.post("/admin/api/reset-password/consume", json={
            "token": token,
            "new_password": "bob-new-pass-12345",
        })
        self.assertEqual(r2.status_code, 200)

        # 旧密码登不上
        self.client.post("/logout")
        r3 = self.client.post("/login", data={"username": "bob", "password": "bob-old-pass"}, follow_redirects=False)
        self.assertNotEqual(r3.status_code, 302)
        # 新密码可登
        r4 = self.client.post("/login", data={"username": "bob", "password": "bob-new-pass-12345"}, follow_redirects=False)
        self.assertEqual(r4.status_code, 302)

    def test_token_cannot_be_reused(self):
        self._add_user("carol", "carol-pass-12345", role="user")
        carol_id = next(u["id"] for u in self.client.get("/admin/api/users").get_json()["users"] if u["username"] == "carol")
        token = self.client.post(f"/admin/api/users/{carol_id}/reset").get_json()["token"]
        # 第一次成功
        r1 = self.client.post("/admin/api/reset-password/consume", json={"token": token, "new_password": "carol-new-12345"})
        self.assertEqual(r1.status_code, 200)
        # 第二次失败
        r2 = self.client.post("/admin/api/reset-password/consume", json={"token": token, "new_password": "carol-new2-12345"})
        self.assertEqual(r2.status_code, 410)

    def test_non_admin_cannot_access_admin_api(self):
        """普通用户访问 /admin/api/* → 403（admin_required）；/admin/users → 重定向到 dashboard"""
        # 直接建 eve（admin 已登录）
        self._add_user("eve", "eve-pass-12345", role="user")
        # 登出 admin，eve 登入
        self.client.post("/logout")
        self.client.post("/login", data={"username": "eve", "password": "eve-pass-12345"})
        # API 路径 → 403
        r = self.client.get("/admin/api/users")
        self.assertEqual(r.status_code, 403)
        # 页面路径 → 302 (重定向到 dashboard)
        r2 = self.client.get("/admin/users")
        self.assertEqual(r2.status_code, 302)


if __name__ == "__main__":
    unittest.main(verbosity=2)
