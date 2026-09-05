# -*- coding: utf-8 -*-
"""
web.auth_mysql
==============
基于 MySQL 的 UserStore 实现，对接 [web/auth.py](../web/auth.py) 中的
``UserStore`` 抽象类。

行为：
    - 启动时若 DB 内无 admin 账号，自动用 bcrypt 建一个 ``123/123`` 的默认
      管理员（同时打 WARNING 日志提醒修改密码）；
    - 校验失败会递增 ``users.failed_login_count``（>5 时锁定账号）；
    - 校验成功后清零计数 + 更新 ``last_login_at``；
    - 校验成功后若 ``legacy_sha256=True`` 自动升级为 bcrypt。

环境变量：
    - ``LIT_AGENT_BOOTSTRAP_ADMIN`` = ``user:pass``，缺省 ``123:123``，
      可在首次部署后立即覆盖。
    - ``LIT_AGENT_LOCKOUT_THRESHOLD`` = 失败次数上限，默认 ``5``。
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from core.db import get_session_factory
from core.models import ActiveSession, User, UserPath
from web.auth_password import hash_password, needs_upgrade, verify_password

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 启动参数
# ---------------------------------------------------------------------------
DEFAULT_BOOTSTRAP_ADMIN = os.environ.get("LIT_AGENT_BOOTSTRAP_ADMIN", "123:123")
LOCKOUT_THRESHOLD = int(os.environ.get("LIT_AGENT_LOCKOUT_THRESHOLD", "5"))


# ---------------------------------------------------------------------------
# 默认路径模板
# ---------------------------------------------------------------------------
def _default_paths(username: str) -> dict:
    """默认的 4 个路径（与 web/auth.py UserPathStore 一致）。"""
    from web.auth import (
        DEFAULT_USER_CODE_ROOT,
        DEFAULT_USER_PARSED_ROOT,
        DEFAULT_USER_PDF_ROOT,
        USER_DATA_DIR,
    )
    return {
        "pdf_dir": str(DEFAULT_USER_PDF_ROOT / username),
        "parsed_dir": str(DEFAULT_USER_PARSED_ROOT / username),
        "code_dir": str(DEFAULT_USER_CODE_ROOT / username),
        "detail_md_dir": str(USER_DATA_DIR / username / "md"),
    }


# ---------------------------------------------------------------------------
# MysqlUserStore
# ---------------------------------------------------------------------------
class MysqlUserStore:
    """实现 [web/auth.py](../web/auth.py) 的 UserStore ABC。"""

    backend = "mysql"

    def __init__(self):
        self.SessionLocal = get_session_factory()
        self.bootstrap_admin_if_missing()

    # ------------------------------------------------------------------
    # 启动 bootstrap
    # ------------------------------------------------------------------
    def bootstrap_admin_if_missing(self) -> None:
        """DB 为空时插入默认 admin。"""
        with self.SessionLocal() as db:
            if db.query(User).count() > 0:
                return
            username, password = self._parse_bootstrap()
            user = User(
                username=username,
                password_hash=hash_password(password),
                role="admin",
                is_active=True,
                legacy_sha256=False,
            )
            db.add(user)
            db.flush()
            db.add(UserPath(user_id=user.id, **_default_paths(username)))
            db.commit()
            logger.warning(
                "[auth] bootstrap admin '%s' 已创建（密码来源：%s）。**生产请立刻修改密码。**",
                username,
                "ENV=LIT_AGENT_BOOTSTRAP_ADMIN" if os.environ.get("LIT_AGENT_BOOTSTRAP_ADMIN") else "默认 123:123",
            )

    @staticmethod
    def _parse_bootstrap() -> tuple[str, str]:
        spec = DEFAULT_BOOTSTRAP_ADMIN
        if ":" not in spec:
            return "123", "123"
        u, _, p = spec.partition(":")
        return u.strip(), p

    # ------------------------------------------------------------------
    # UserStore ABC 实现
    # ------------------------------------------------------------------
    def get_user(self, username: str) -> Optional[dict]:
        with self.SessionLocal() as db:
            u = db.query(User).filter_by(username=username).first()
            if not u:
                return None
            return self._user_to_dict(u)

    def verify(self, username: str, password: str) -> Optional[dict]:
        """校验账号密码；返回精简字典（供 session 存）或 None。"""
        with self.SessionLocal() as db:
            u = db.query(User).filter_by(username=username).first()
            if not u:
                return None
            if not u.is_active:
                logger.info("[auth] user '%s' is inactive, reject", username)
                return None
            if u.failed_login_count >= LOCKOUT_THRESHOLD:
                logger.warning(
                    "[auth] user '%s' locked out (failed=%d >= %d)",
                    username,
                    u.failed_login_count,
                    LOCKOUT_THRESHOLD,
                )
                return None

            if not verify_password(password, u.password_hash):
                u.failed_login_count = (u.failed_login_count or 0) + 1
                db.commit()
                return None

            # 成功 → 清零计数 + 更新时间
            u.failed_login_count = 0
            u.last_login_at = datetime.utcnow()

            # 自动升级：legacy sha256 → bcrypt
            if needs_upgrade(u.password_hash):
                logger.info("[auth] upgrade legacy sha256 hash for user '%s'", username)
                u.password_hash = hash_password(password)
                u.legacy_sha256 = False

            db.commit()
            return {
                "id": u.id,
                "username": u.username,
                "role": u.role,
                "is_active": u.is_active,
            }

    def add_user(self, username: str, password: str, role: str = "user") -> dict:
        """新增用户；已存在抛 ValueError。"""
        if role not in ("admin", "user"):
            raise ValueError(f"role 必须是 'admin' 或 'user'，收到 {role!r}")
        with self.SessionLocal() as db:
            if db.query(User).filter_by(username=username).first():
                raise ValueError(f"用户 {username} 已存在")
            user = User(
                username=username,
                password_hash=hash_password(password),
                role=role,
                is_active=True,
                legacy_sha256=False,
            )
            db.add(user)
            db.flush()
            db.add(UserPath(user_id=user.id, **_default_paths(username)))
            db.commit()
            return {"id": user.id, "username": username, "role": role}

    def list_users(self) -> list:
        with self.SessionLocal() as db:
            return [
                {"id": u.id, "username": u.username, "role": u.role, "is_active": u.is_active}
                for u in db.query(User).order_by(User.id).all()
            ]

    # ------------------------------------------------------------------
    # 扩展能力（M0 顺带做掉，后续 M1/M5 会用到）
    # ------------------------------------------------------------------
    def change_password(self, username: str, new_password: str) -> bool:
        """admin 重置任意用户密码（或本人改密）。"""
        with self.SessionLocal() as db:
            u = db.query(User).filter_by(username=username).first()
            if not u:
                return False
            u.password_hash = hash_password(new_password)
            u.legacy_sha256 = False
            db.commit()
            return True

    def set_active(self, username: str, is_active: bool) -> bool:
        with self.SessionLocal() as db:
            u = db.query(User).filter_by(username=username).first()
            if not u:
                return False
            u.is_active = is_active
            db.commit()
            return True

    # ------------------------------------------------------------------
    # 会话管理（为后续远程登出做准备，本 M0 暂不接入 before_request）
    # ------------------------------------------------------------------
    def create_session(self, user_id: int, ip: Optional[str], user_agent: Optional[str], ttl_days: int = 7) -> str:
        import secrets
        token = secrets.token_hex(32)  # 64 chars
        expires_at = datetime.utcnow() + timedelta(days=ttl_days)
        with self.SessionLocal() as db:
            db.add(ActiveSession(
                id=token,
                user_id=user_id,
                ip=ip,
                user_agent=user_agent,
                expires_at=expires_at,
            ))
            db.commit()
        return token

    def revoke_session(self, token: str) -> bool:
        with self.SessionLocal() as db:
            n = db.query(ActiveSession).filter_by(id=token).delete()
            db.commit()
            return n > 0

    def is_session_valid(self, token: str) -> bool:
        with self.SessionLocal() as db:
            s = db.query(ActiveSession).filter_by(id=token).first()
            if not s:
                return False
            return s.expires_at > datetime.utcnow()

    # ------------------------------------------------------------------
    # 内部 helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _user_to_dict(u: User) -> dict:
        return {
            "id": u.id,
            "username": u.username,
            "password_hash": u.password_hash,
            "role": u.role,
            "is_active": u.is_active,
            "legacy_sha256": u.legacy_sha256,
            "failed_login_count": u.failed_login_count,
        }


__all__ = ["MysqlUserStore"]