# -*- coding: utf-8 -*-
"""tests_pytest.test_auth_admin
==============================
pytest 版鉴权 + admin 分权测试 —— 对应 tests/test_auth_mysql.py 的核心部分。

覆盖：
- bcrypt 密码 round-trip
- legacy sha256 兼容 + 升级路径
- admin bootstrap（首次启动自动建 123/123）
- 注册 + 登录 + 锁定（连续失败）
- /settings/api 写端点 admin-only（普通用户 403）

pytest 优势：
- **function-scope fixture**：每个用例独立 DB 状态
- **app/client fixture**：Flask test_client 复用，但 DB 用 truncate_all 重置
- **parametrize**：登录场景批量验证
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# 共享 helper：每个用例前 truncate 数据库
# ---------------------------------------------------------------
@pytest.fixture
def truncate_all_tables():
    """每个用例开始前清空 DB。

    pytest 优势：fixture 默认 function scope，自动在每个用例前调一次。
    """
    from core.db import get_session_factory
    from core.models import (
        ActiveSession, Conversation, Message, PasswordResetToken,
        User, UserPath, UserProfile,
    )

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        for tbl in (PasswordResetToken, Message, Conversation, ActiveSession,
                    UserProfile, UserPath, User):
            db.query(tbl).delete()
        db.commit()
    yield


@pytest.fixture
def bootstrap_admin(truncate_all_tables):
    """依赖 truncate + 自动 bootstrap admin 123/123。"""
    from web.auth_mysql import MysqlUserStore
    MysqlUserStore()
    yield


@pytest.fixture
def flask_client():
    """构造 Flask test_client。"""
    os.environ.setdefault("LIT_AGENT_SECRET", "pytest-auth-secret-xxxx")
    os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")

    from web.app import create_app
    app = create_app()
    app.config["TESTING"] = True
    yield app.test_client()


# ---------------------------------------------------------------
# 测试 1：密码模块（纯单元，无 DB 依赖）
# ---------------------------------------------------------------
class TestPasswordModule:
    def test_bcrypt_roundtrip(self):
        from web.auth_password import hash_password, verify_password

        h = hash_password("hello123")
        assert h.startswith("$2b$")
        assert verify_password("hello123", h) is True
        assert verify_password("wrong", h) is False

    def test_legacy_sha256_compat(self):
        """老用户用 sha256 哈希，要能被 verify_password 验证。"""
        import hashlib

        from web.auth_password import hash_password, needs_upgrade, verify_password

        legacy = "sha256$" + hashlib.sha256(b"litagent::v0.2::" + b"oldpass").hexdigest()
        assert verify_password("oldpass", legacy) is True
        assert verify_password("wrong", legacy) is False
        assert needs_upgrade(legacy) is True

        # 升级后不再是 legacy
        new_h = hash_password("oldpass")
        assert needs_upgrade(new_h) is False


# ---------------------------------------------------------------
# 测试 2：admin bootstrap + 注册 + 登录
# ---------------------------------------------------------------
class TestUserStore:
    def test_bootstrap_creates_admin(self, bootstrap_admin):
        from web.auth_mysql import MysqlUserStore

        store = MysqlUserStore()
        u = store.get_user("123")
        assert u is not None
        assert u["role"] == "admin"
        assert store.verify("123", "123") is not None
        assert store.verify("123", "wrong") is None

    def test_register_then_login(self, bootstrap_admin):
        from web.auth_mysql import MysqlUserStore

        store = MysqlUserStore()
        store.add_user("alice", "alice-pwd-123", role="user")

        v = store.verify("alice", "alice-pwd-123")
        assert v is not None
        assert v["role"] == "user"

    def test_duplicate_user_raises(self, bootstrap_admin):
        from web.auth_mysql import MysqlUserStore

        store = MysqlUserStore()
        store.add_user("dave", "dave-pwd-123")
        with pytest.raises(ValueError):
            store.add_user("dave", "dave-pwd-123")

    def test_lockout_after_threshold(self, bootstrap_admin):
        """连续失败 N 次后被锁。"""
        from web.auth_mysql import LOCKOUT_THRESHOLD, MysqlUserStore

        store = MysqlUserStore()
        store.add_user("bob", "bob-pwd-12345")

        for _ in range(LOCKOUT_THRESHOLD):
            assert store.verify("bob", "wrong") is None
        # 第 LOCKOUT_THRESHOLD+1 次即便正确密码也被锁
        assert store.verify("bob", "bob-pwd-12345") is None


# ---------------------------------------------------------------
# 测试 3：admin 分权（HTTP 层）
# ---------------------------------------------------------------
class TestAdminPermission:
    """admin vs 普通用户的接口权限差异。"""

    def _login(self, client, username, password):
        # 清掉旧 session
        with client.session_transaction() as sess:
            sess.clear()
        return client.post(
            "/login",
            data={"username": username, "password": password},
            follow_redirects=False,
        )

    def test_admin_can_access_settings(self, flask_client, bootstrap_admin):
        r = self._login(flask_client, "123", "123")
        assert r.status_code == 302

        r = flask_client.get("/settings/api")
        assert r.status_code == 200

    def test_user_blocked_from_admin_endpoints(self, flask_client, bootstrap_admin):
        """普通用户调 admin 接口 → 403。"""
        from web.auth_mysql import MysqlUserStore
        MysqlUserStore().add_user("alice", "alice-pwd-123", role="user")

        self._login(flask_client, "alice", "alice-pwd-123")

        r = flask_client.post("/settings/api", json={
            "controller_model": {"api_key": "hacked", "model": "fake", "base_url": "http://fake"},
        })
        assert r.status_code == 403, f"普通用户 POST /settings/api 应该被拒，实际 {r.status_code}"

        r = flask_client.post("/papers/api/ingest", json={})
        assert r.status_code == 403

        r = flask_client.post("/admin/api/users", json={})
        assert r.status_code == 403


# ---------------------------------------------------------------
# 测试 4：parametrize 演示 —— 多种登录组合
# ---------------------------------------------------------------
@pytest.mark.parametrize(
    "username,password,expected_status",
    [
        ("123", "123", 302),  # ✓ admin 成功
        ("123", "wrong", 200),  # ✗ 密码错 → 留在 /login 页（200）
        ("nobody", "any", 200),  # ✗ 用户不存在
    ],
)
def test_login_outcomes(username, password, expected_status, flask_client, bootstrap_admin):
    """登录多种情况的批量验证。

    pytest vs unittest.subTest 差异：
    - subTest：失败只 warn + 继续，但堆栈不全
    - pytest parametrize：每个组合是完全独立的 test_id，失败时清晰指出哪一条崩
    """
    r = flask_client.post(
        "/login",
        data={"username": username, "password": password},
        follow_redirects=False,
    )
    assert r.status_code == expected_status
