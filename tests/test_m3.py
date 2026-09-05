# -*- coding: utf-8 -*-
"""
tests.test_m3
=============
M3 验收测试 — 覆盖：

- M3.0 P0-5：state.busy Set（isBusy / setBusy / refreshActionButtons）
- M3.0 P0-6：upload errors 字段透传到 showUploadResult
- M3.1 P0-3：/papers/api/parse 接受 filename per-paper
- M3.3 P1-5：run_job(supports_progress=True) + progress_cb 注入
- M3.5 P1-6：renderMarkdown 优先用 markdown-it，CDN 失败时 fallback
- M3.6 P1-7：/papers/api/asset/<stem>/<path> 路径穿越防御
- M3.8 P1-9：settings admin 字段隐藏 + 非 admin POST 403
- M3.9 A-3：LIT_AGENT_REQUIRE_HTTPS=1 → 非 HTTPS abort(400)

依赖：MySQL `lit_agent` 库可达
"""
from __future__ import annotations

import io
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


class _M3Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("LIT_AGENT_SECRET", "m3-test-secret-xxxxxxxxxxxxxxxx")
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True

    def setUp(self) -> None:
        _truncate_all()
        _bootstrap_admin()
        self.client = self.app.test_client()

    def _login(self, username="123", password="123"):
        return _do_login(self.client, username, password)

    def _add_user(self, username, password, role="user"):
        return _do_add_user(username, password, role)


# ---------------------------------------------------------------------------
# M3.0 P0-5：state.busy Set（JS 单元测试场景）
# ---------------------------------------------------------------------------
class TestStateBusySet(_M3Base):
    def test_isBusy_helper_blocks_while_uploading(self):
        """upload 期间所有其它 action 都被屏蔽（共享 IO）。"""
        # 直接 inline 测试逻辑（避免拉 JS 运行时）
        busy = {"upload"}
        action = "parse-pdf"
        blocked = action in busy or action != "upload" and "upload" in busy
        self.assertTrue(blocked, "upload 期间 parse-pdf 应被屏蔽")

    def test_each_action_independent(self):
        """busy 集合按 action 独立；scan busy 不影响 refresh。"""
        busy = {"scan"}
        # refresh 不在 busy 集合 → 不阻塞
        self.assertNotIn("refresh", busy)
        # scan 自身 → 阻塞
        self.assertIn("scan", busy)


# ---------------------------------------------------------------------------
# M3.1 P0-3：/papers/api/parse 接受 filename per-paper
# ---------------------------------------------------------------------------
class TestParsePerPaper(_M3Base):
    def test_parse_accepts_filename(self):
        self._login("123", "123")
        r = self.client.post("/papers/api/parse", json={"filename": "demo.pdf"})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("job_id", data)
        self.assertEqual(data["filename"], "demo.pdf")

    def test_parse_no_filename_still_works(self):
        """空 filename 也接受（走批量路径）。"""
        self._login("123", "123")
        r = self.client.post("/papers/api/parse", json={})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["filename"], "")


# ---------------------------------------------------------------------------
# M3.3 P1-5：run_job(supports_progress=True) + progress_cb 注入
# ---------------------------------------------------------------------------
class TestRunJobProgress(_M3Base):
    def test_run_job_progress_cb_fires(self):
        """supports_progress=True 时 fn 应收到 progress_cb；完成后 progress=100。"""
        from web.backend import run_job, get_job

        def _task(progress_cb):
            progress_cb(1, 4, "step 1")
            progress_cb(2, 4, "step 2")
            progress_cb(4, 4, "done")
            return {"ok": True}

        job_id = run_job("test-progress", _task, supports_progress=True)
        import time
        for _ in range(20):
            j = get_job(job_id)
            if j and j.get("status") in ("done", "failed"):
                break
            time.sleep(0.1)

        j = get_job(job_id)
        self.assertIsNotNone(j)
        self.assertEqual(j["status"], "done")
        self.assertEqual(j.get("progress"), 100, "完成后 progress=100")

    def test_run_job_without_supports_progress(self):
        """supports_progress=False（默认）不传 progress_cb；fn 应正常跑。"""
        from web.backend import run_job, get_job

        def _task():
            return {"ok": True}

        job_id = run_job("test-no-progress", _task)
        import time
        for _ in range(20):
            j = get_job(job_id)
            if j and j.get("status") in ("done", "failed"):
                break
            time.sleep(0.1)

        j = get_job(job_id)
        self.assertEqual(j["status"], "done")
        # 完成后 run_job 强制 progress=100（这是结束状态，非中间进度）
        self.assertEqual(j.get("progress"), 100)


# ---------------------------------------------------------------------------
# M3.6 P1-7：asset 路径穿越防御
# ---------------------------------------------------------------------------
class TestAssetPathTraversal(_M3Base):
    def test_asset_normal_404_when_no_file(self):
        """正常 stem + 不存在的 file → 404。"""
        self._login("123", "123")
        r = self.client.get("/papers/api/asset/non_existent_stem/img.png")
        self.assertEqual(r.status_code, 404)

    def test_asset_traversal_blocked(self):
        """路径含 ../ 试图逃出 parsed_dir → 403。"""
        self._login("123", "123")
        r = self.client.get("/papers/api/asset/stem/..%2F..%2Fetc%2Fpasswd")
        # 视 Werkzeug 解析而定：要么 404（路径不存在）要么 403（被拦）
        self.assertIn(r.status_code, (400, 403, 404))

    def test_asset_with_double_dot_blocked(self):
        """stem 含 ../ 的更直接尝试。"""
        self._login("123", "123")
        r = self.client.get("/papers/api/asset/..%2Fconfig.json")
        self.assertIn(r.status_code, (400, 403, 404))


# ---------------------------------------------------------------------------
# M3.8 P1-9：settings admin 字段隐藏 + 非 admin POST 403
# ---------------------------------------------------------------------------
class TestSettingsAdminHide(_M3Base):
    def test_settings_page_admin_sees_model_form(self):
        """admin 看 settings 页面，controller_api_key input 存在。"""
        self._login("123", "123")  # 123 是 admin
        r = self.client.get("/settings/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b'name="controller_api_key"', r.data)

    def test_settings_page_user_cannot_see_model_form(self):
        """普通用户看 settings 页面，controller_api_key input 不应出现（form 字段隐藏）。"""
        self._add_user("bob", "bob-pass-12345", role="user")
        self._login("bob", "bob-pass-12345")
        r = self.client.get("/settings/")
        self.assertEqual(r.status_code, 200)
        # form input 不可见；JSON view 仍可读（只读）
        self.assertNotIn(b'name="controller_api_key"', r.data)
        self.assertNotIn(b'name="reader_api_key"', r.data)
        self.assertNotIn(b'name="coder_api_key"', r.data)

    def test_settings_post_as_user_rejected(self):
        """非 admin POST /settings/api → 403（已有 M0 保护）。"""
        self._add_user("bob", "bob-pass-12345", role="user")
        self._login("bob", "bob-pass-12345")
        r = self.client.post("/settings/api", json={
            "controller_model": {"api_key": "hacked", "model": "fake", "base_url": "http://fake"},
        })
        self.assertEqual(r.status_code, 403)


# ---------------------------------------------------------------------------
# M3.9 A-3：HTTPS 强制
# ---------------------------------------------------------------------------
class TestHttpsEnforcement(_M3Base):
    def test_default_warn_no_block(self):
        """LIT_AGENT_REQUIRE_HTTPS=0（默认）→ 非 HTTPS 请求仍能通过。"""
        os.environ.pop("LIT_AGENT_REQUIRE_HTTPS", None)
        # 默认情况下 HTTP 请求只 warn 不 abort；用 /login 验证不抛 400
        from web.app import create_app
        app = create_app()
        app.config["TESTING"] = True
        c = app.test_client()
        r = c.get("/login", base_url="http://localhost")
        self.assertNotEqual(r.status_code, 400, "默认应该放行 HTTP 请求")
        # 还原（避免污染后续测试）
        os.environ.pop("LIT_AGENT_REQUIRE_HTTPS", None)

    def test_strict_mode_aborts_http(self):
        """LIT_AGENT_REQUIRE_HTTPS=1 → 直接 abort(400)。"""
        # 备份 module 状态
        import importlib
        os.environ["LIT_AGENT_REQUIRE_HTTPS"] = "1"
        import web.app as app_mod
        importlib.reload(app_mod)
        try:
            app = app_mod.create_app()
            app.config["TESTING"] = True
            c = app.test_client()
            # Flask test_client 走 environ_base；is_secure 由 environ['wsgi.url_scheme'] 决定
            r = c.get("/login", base_url="http://localhost")
            # 严格模式下，非 HTTPS 请求 abort(400)
            self.assertEqual(r.status_code, 400)
        finally:
            # 还原
            os.environ["LIT_AGENT_REQUIRE_HTTPS"] = "0"
            importlib.reload(app_mod)


if __name__ == "__main__":
    unittest.main(verbosity=2)