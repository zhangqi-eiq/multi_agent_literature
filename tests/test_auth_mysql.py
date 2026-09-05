# -*- coding: utf-8 -*-
"""
tests.test_auth_mysql
=====================
M0 验收测试 — 覆盖 A-1 / A-2 / A-6 / A-7 / A-15。

依赖：MySQL ``lit_agent`` 库必须可达（[docs/mysql_相关信息.md](../docs/mysql_相关信息.md)）。
运行::

    C:/Users/wuchun/.conda/envs/torch_demo/python.exe -m pytest tests/test_auth_mysql.py -v

或手工::

    cd g:/project/literature_agent_v0.2
    C:/Users/wuchun/.conda/envs/torch_demo/python.exe -m unittest tests.test_auth_mysql -v
"""
from __future__ import annotations

import importlib
import os
import sys
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

# 让 ``python tests/test_auth_mysql.py`` 也能 import 到项目内模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 共享 fixture
# ---------------------------------------------------------------------------
def _truncate_all() -> None:
    """清空测试数据，保留 schema。"""
    from core.db import get_session_factory
    from core.models import ActiveSession, User, UserPath

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        db.query(ActiveSession).delete()
        db.query(UserPath).delete()
        db.query(User).delete()
        db.commit()


# ---------------------------------------------------------------------------
# A-2：密码 bcrypt + 兼容旧 sha256
# ---------------------------------------------------------------------------
class TestPasswordModule(unittest.TestCase):
    def test_bcrypt_roundtrip(self):
        from web.auth_password import hash_password, verify_password
        h = hash_password("hello123")
        self.assertTrue(h.startswith("$2b$"))
        self.assertTrue(verify_password("hello123", h))
        self.assertFalse(verify_password("wrong", h))

    def test_legacy_sha256_compat(self):
        import hashlib
        from web.auth_password import verify_password, hash_password, needs_upgrade
        legacy = "sha256$" + hashlib.sha256(b"litagent::v0.2::" + b"oldpass").hexdigest()
        self.assertTrue(verify_password("oldpass", legacy))
        self.assertFalse(verify_password("wrong", legacy))
        self.assertTrue(needs_upgrade(legacy))
        # 升级后变 bcrypt
        new_h = hash_password("oldpass")
        self.assertFalse(needs_upgrade(new_h))


# ---------------------------------------------------------------------------
# A-7：DB 可达 + 表自动建好
# ---------------------------------------------------------------------------
class TestDBBootstrap(unittest.TestCase):
    def test_ping_and_init(self):
        from core.db import init_db, ping, get_session_factory
        from core.models import User, UserPath, ActiveSession
        self.assertTrue(ping())
        init_db()  # 幂等
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            # 表都存在（autoflush 关，但 SQLAlchemy 会在第一次 query 时建缓存）
            self.assertGreater(db.query(User).count(), 0)
            self.assertIsNotNone(db.query(UserPath).first())
            self.assertEqual(db.query(ActiveSession).count(), 0)


# ---------------------------------------------------------------------------
# A-1：注册 + admin bootstrap + 改密
# ---------------------------------------------------------------------------
class TestMysqlUserStore(unittest.TestCase):
    def setUp(self) -> None:
        _truncate_all()

    def test_bootstrap_creates_default_admin(self):
        from web.auth_mysql import MysqlUserStore
        store = MysqlUserStore()  # 此时 DB 为空 → bootstrap admin
        u = store.get_user("123")
        self.assertIsNotNone(u)
        self.assertEqual(u["role"], "admin")
        self.assertFalse(u["legacy_sha256"])

        # 校验密码
        self.assertIsNotNone(store.verify("123", "123"))
        self.assertIsNone(store.verify("123", "wrong"))

    def test_register_login_flow(self):
        from web.auth_mysql import MysqlUserStore
        store = MysqlUserStore()
        # 注册 alice
        store.add_user("alice", "alice-pwd-123", role="user")
        # 登录成功
        v = store.verify("alice", "alice-pwd-123")
        self.assertIsNotNone(v)
        self.assertEqual(v["role"], "user")
        # 失败次数计数
        for _ in range(2):
            self.assertIsNone(store.verify("alice", "wrong"))
        # 校验通过会清零
        self.assertIsNotNone(store.verify("alice", "alice-pwd-123"))
        u = store.get_user("alice")
        self.assertEqual(u["failed_login_count"], 0)

    def test_lockout_after_threshold(self):
        from web.auth_mysql import MysqlUserStore, LOCKOUT_THRESHOLD
        store = MysqlUserStore()
        store.add_user("bob", "bob-pwd-12345")
        # 连续失败 LOCKOUT_THRESHOLD 次
        for _ in range(LOCKOUT_THRESHOLD):
            self.assertIsNone(store.verify("bob", "wrong"))
        # 第 LOCKOUT_THRESHOLD + 1 次，即便正确密码也被锁
        self.assertIsNone(store.verify("bob", "bob-pwd-12345"))

    def test_change_password(self):
        from web.auth_mysql import MysqlUserStore
        store = MysqlUserStore()
        store.add_user("carol", "carol-old-pwd")
        self.assertTrue(store.change_password("carol", "carol-new-pwd"))
        self.assertIsNone(store.verify("carol", "carol-old-pwd"))
        self.assertIsNotNone(store.verify("carol", "carol-new-pwd"))

    def test_duplicate_user_raises(self):
        from web.auth_mysql import MysqlUserStore
        store = MysqlUserStore()
        store.add_user("dave", "dave-pwd-123")
        with self.assertRaises(ValueError):
            store.add_user("dave", "dave-pwd-123")


# ---------------------------------------------------------------------------
# A-15：SECRET_KEY 校验
# ---------------------------------------------------------------------------
class TestSecretEnforcement(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # .env 含 LIT_AGENT_SECRET=... 会污染 _resolve_secret_key 兜底分支
        # 临时改名绕开；tearDownClass 还原
        cls._env_bak_path = PROJECT_ROOT / ".env.testbak_sec"
        env_path = PROJECT_ROOT / ".env"
        if env_path.exists():
            import shutil
            shutil.move(str(env_path), str(cls._env_bak_path))

    @classmethod
    def tearDownClass(cls) -> None:
        env_path = PROJECT_ROOT / ".env"
        bak_path = PROJECT_ROOT / ".env.testbak_sec"
        if bak_path.exists():
            import shutil
            shutil.move(str(bak_path), str(env_path))

    def test_default_secret_rejects(self):
        """默认 secret 必须抛 RuntimeError。"""
        import web.app as app_mod
        importlib.reload(app_mod)
        with mock.patch.dict(
            os.environ,
            {"LIT_AGENT_SECRET": "dev-secret-change-me", "LIT_AGENT_ALLOW_DEV_SECRET": "0"},
            clear=False,
        ):
            with self.assertRaises(RuntimeError) as cm:
                app_mod._resolve_secret_key()
            self.assertIn("LIT_AGENT_SECRET", str(cm.exception))

    def test_dev_override_works(self):
        import web.app as app_mod
        importlib.reload(app_mod)
        with mock.patch.dict(os.environ, {"LIT_AGENT_SECRET": "dev-secret-change-me",
                                           "LIT_AGENT_ALLOW_DEV_SECRET": "1"}, clear=False):
            self.assertEqual(app_mod._resolve_secret_key(), "dev-secret-change-me")

    def test_random_secret_works(self):
        import web.app as app_mod
        importlib.reload(app_mod)
        random = "x" * 64
        with mock.patch.dict(os.environ, {"LIT_AGENT_SECRET": random}, clear=False):
            self.assertEqual(app_mod._resolve_secret_key(), random)


# ---------------------------------------------------------------------------
# A-1：注册路由 + 改密路由（HTTP 层）
# ---------------------------------------------------------------------------
class TestAuthRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 跑测试时启动 Flask：要求 LIT_AGENT_ALLOW_DEV_SECRET=1（避免 _resolve_secret_key 抛异常）
        os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
        os.environ.setdefault("LIT_AGENT_SECRET", "dev-secret-change-me")

        # .env 文件可能含 LIT_AGENT_SECRET=...（本地运行配置），会污染 _resolve_secret_key
        # 的 .env fallback 分支。临时改名绕开。
        cls._env_bak_path = PROJECT_ROOT / ".env.testbak"
        env_path = PROJECT_ROOT / ".env"
        if env_path.exists():
            import shutil
            shutil.move(str(env_path), str(cls._env_bak_path))

        from web.app import create_app
        cls.app = create_app()
        cls.app.config["TESTING"] = True
        cls.client = cls.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        # 还原 .env
        env_path = PROJECT_ROOT / ".env"
        bak_path = PROJECT_ROOT / ".env.testbak"
        if bak_path.exists():
            import shutil
            shutil.move(str(bak_path), str(env_path))

    def setUp(self) -> None:
        _truncate_all()
        # 让 admin 存在
        from web.auth_mysql import MysqlUserStore
        MysqlUserStore()

    def _login(self, username: str, password: str):
        return self.client.post(
            "/login",
            data={"username": username, "password": password},
            follow_redirects=False,
        )

    def test_register_disabled_by_default(self):
        """默认 LIT_AGENT_ALLOW_REGISTER=0 → /register 返回 403"""
        resp = self.client.get("/register")
        self.assertEqual(resp.status_code, 403)

    def test_register_enabled_when_flag_set(self):
        with mock.patch.dict(os.environ, {"LIT_AGENT_ALLOW_REGISTER": "1"}):
            resp = self.client.get("/register")
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"\xe6\xb3\xa8\xe5\x86\x8c", resp.data)  # "注册"

    def test_register_flow_creates_user(self):
        with mock.patch.dict(os.environ, {"LIT_AGENT_ALLOW_REGISTER": "1"}):
            resp = self.client.post(
                "/register",
                data={
                    "username": "newcomer",
                    "password": "newcomer-pwd-123",
                    "confirm": "newcomer-pwd-123",
                    "invite": "",
                },
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 302)
            self.assertIn("/login", resp.headers["Location"])

            # 登录成功
            resp = self._login("newcomer", "newcomer-pwd-123")
            self.assertEqual(resp.status_code, 302)
            # 登录后访问 dashboard
            resp = self.client.get("/")
            self.assertEqual(resp.status_code, 200)

    def test_change_password_requires_login(self):
        resp = self.client.post(
            "/change-password",
            data={"old_password": "x", "new_password": "y12345678", "confirm": "y12345678"},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/login", resp.headers["Location"])


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    unittest.main(verbosity=2)