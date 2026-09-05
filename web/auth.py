# -*- coding: utf-8 -*-
"""
web.auth —— 用户存储 + 权限。

v0.2 → M0 升级：
    - 默认 UserStore 切到 MySQL（``MysqlUserStore``）；保留 ``JsonUserStore``
      作为兜底，缺 MySQL 时自动降级。
    - 密码哈希从 SHA256+salt 迁移到 bcrypt（自动兼容旧 hash）。

单文件实现，复用 flask_page 的思路：
    - 角色：admin / user
    - 管理员可以修改存储路径；普通用户只读

每用户独立的存储路径写到：
    - DB（首选）：``user_paths`` 表
    - JSON 备份（兜底）：``data/users/<username>/paths.json``，
      默认布局 ``<project_root>/user_pdf/<username>/`` / ``user_code/<username>/``。
"""
from __future__ import annotations

import functools
import json
import logging
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from flask import current_app, redirect, request, session, url_for

# M0：密码哈希统一走 bcrypt，保留旧 hash 只读兼容
from web.auth_password import hash_password, verify_password  # noqa: F401

logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
USERS_FILE = PROJECT_ROOT / "data" / "users.json"
USER_DATA_DIR = PROJECT_ROOT / "data" / "users"
DEFAULT_USER_PDF_ROOT = PROJECT_ROOT / "user_pdf"
DEFAULT_USER_CODE_ROOT = PROJECT_ROOT / "user_code"
DEFAULT_USER_PARSED_ROOT = PROJECT_ROOT / "user_parsed"


# ---------------------------------------------------------------------------
# 兼容旧 API：web.auth 里仍被引用的 ``hash_password`` / ``verify_password``
# 现在指向 web.auth_password。新代码请直接 from web.auth_password import ...
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 用户级路径存储
# ---------------------------------------------------------------------------
class UserPathStore:
    """单用户的存储路径设置。

    默认值：
        pdf_dir       = <PROJECT_ROOT>/user_pdf/<username>
        parsed_dir    = <PROJECT_ROOT>/user_parsed/<username>
        code_dir      = <PROJECT_ROOT>/user_code/<username>
        detail_md_dir = <PROJECT_ROOT>/data/users/<username>/md
    """

    def __init__(self, username: str):
        self.username = username
        self.path_file = USER_DATA_DIR / username / "paths.json"
        self.path_file.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        defaults = {
            "pdf_dir": str(DEFAULT_USER_PDF_ROOT / self.username),
            "parsed_dir": str(DEFAULT_USER_PARSED_ROOT / self.username),
            "code_dir": str(DEFAULT_USER_CODE_ROOT / self.username),
            "detail_md_dir": str(USER_DATA_DIR / self.username / "md"),
        }
        if self.path_file.exists():
            try:
                with open(self.path_file, "r", encoding="utf-8") as f:
                    stored = json.load(f)
                defaults.update({k: v for k, v in stored.items() if v})
            except Exception:
                pass
        self.pdf_dir = defaults["pdf_dir"]
        self.parsed_dir = defaults["parsed_dir"]
        self.code_dir = defaults["code_dir"]
        self.detail_md_dir = defaults["detail_md_dir"]

    def save(self, *, pdf_dir=None, parsed_dir=None, code_dir=None, detail_md_dir=None) -> None:
        if pdf_dir is not None:
            self.pdf_dir = pdf_dir
        if parsed_dir is not None:
            self.parsed_dir = parsed_dir
        if code_dir is not None:
            self.code_dir = code_dir
        if detail_md_dir is not None:
            self.detail_md_dir = detail_md_dir
        with open(self.path_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "pdf_dir": self.pdf_dir,
                    "parsed_dir": self.parsed_dir,
                    "code_dir": self.code_dir,
                    "detail_md_dir": self.detail_md_dir,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def ensure_dirs(self) -> None:
        for d in (self.pdf_dir, self.parsed_dir, self.code_dir, self.detail_md_dir):
            try:
                Path(d).mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

    def as_dict(self) -> dict:
        return {
            "pdf_dir": self.pdf_dir,
            "parsed_dir": self.parsed_dir,
            "code_dir": self.code_dir,
            "detail_md_dir": self.detail_md_dir,
        }


# ---------------------------------------------------------------------------
# UserStore
# ---------------------------------------------------------------------------
class UserStore(ABC):
    backend: str = "abstract"

    @abstractmethod
    def get_user(self, username: str) -> Optional[dict]: ...

    @abstractmethod
    def verify(self, username: str, password: str) -> Optional[dict]: ...

    @abstractmethod
    def add_user(self, username: str, password: str, role: str = "user") -> dict: ...

    @abstractmethod
    def list_users(self) -> list: ...


class JsonUserStore(UserStore):
    backend = "json"

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or USERS_FILE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._save(
                {
                    "123": {
                        "username": "123",
                        "password_hash": "sha256$" + hash_password("123"),
                        "role": "admin",
                        "legacy_sha256": True,
                    }
                }
            )

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}

    def _save(self, data: dict) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def get_user(self, username: str) -> Optional[dict]:
        return self._load().get(username)

    def verify(self, username: str, password: str) -> Optional[dict]:
        user = self.get_user(username)
        if user and verify_password(password, user.get("password_hash", "")):
            # 2026-09-03 Phase 2：补 id 字段（MySQL 路径有，JSON 兜底原本没有，
            # 导致 /qa/api/ask 等需要 user_id 的端点 KeyError: 'id'）
            return {
                "id": self._pseudo_id(username),
                "username": user["username"],
                "role": user.get("role", "user"),
            }
        return None

    def add_user(self, username: str, password: str, role: str = "user") -> dict:
        users = self._load()
        if username in users:
            raise ValueError(f"用户 {username} 已存在")
        users[username] = {
            "username": username,
            "password_hash": hash_password(password),
            "role": role,
            "legacy_sha256": False,
        }
        self._save(users)
        return {
            "id": self._pseudo_id(username),
            "username": username,
            "role": role,
        }

    def _pseudo_id(self, username: str) -> int:
        """JSON 兜底时给 user 一个稳定的伪 int id（基于 username 哈希）。"""
        import hashlib
        h = hashlib.md5(username.encode("utf-8")).hexdigest()
        # 取前 7 位 hex 解析成 int，保证 ≤ 2^31
        return int(h[:7], 16) % 2000000000

    def list_users(self) -> list:
        return [
            {"username": u["username"], "role": u.get("role", "user")}
            for u in self._load().values()
        ]


def make_user_store() -> UserStore:
    """
    工厂：默认返回 MySQL 实现；若 MySQL 不可用，降级到 JSON 文件。

    环境变量：
        - ``LIT_AGENT_USE_MYSQL`` = ``0`` → 强制 JSON
        - ``LIT_AGENT_USE_MYSQL`` = ``1`` → 强制 MySQL（默认）
    """
    from core.db import ping  # 延迟导入避免循环

    force = os.environ.get("LIT_AGENT_USE_MYSQL", "1").strip()
    if force == "0":
        logger.info("[auth] USE_MYSQL=0 → JsonUserStore")
        return JsonUserStore()

    # 默认尝试 MySQL
    try:
        if not ping():
            raise RuntimeError("MySQL ping 失败")
        from web.auth_mysql import MysqlUserStore  # 延迟导入
        store = MysqlUserStore()
        logger.info("[auth] backend=mysql (M0)")
        return store
    except Exception as e:  # noqa: BLE001
        logger.warning("[auth] MySQL 不可用 (%s) → 降级 JsonUserStore", e)
        return JsonUserStore()


def current_user() -> Optional[dict]:
    return session.get("user")


def is_admin() -> bool:
    user = current_user()
    return bool(user and user.get("role") == "admin")


def login_required(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            is_api = (
                request.path.startswith("/api/")
                or request.path.startswith("/admin/api/")
                or request.path.startswith("/qa/api/")
                or request.path.startswith("/settings/api/")
                or request.path.startswith("/papers/api/")
                or request.is_json
            )
            if is_api:
                return {"ok": False, "message": "请先登录"}, 401
            return redirect(url_for("auth.login", next=request.path))
        return fn(*args, **kwargs)

    return wrapper


def admin_required(fn):
    """要求当前用户为管理员。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        is_api = (
            request.path.startswith("/api/")
            or request.path.startswith("/admin/api/")
            or request.path.startswith("/qa/api/")
            or request.path.startswith("/settings/api/")
            or request.path.startswith("/papers/api/")
            or request.is_json
        )
        if "user" not in session:
            if is_api:
                return {"ok": False, "message": "请先登录"}, 401
            return redirect(url_for("auth.login", next=request.path))
        if not is_admin():
            if is_api:
                return {"ok": False, "message": "需要管理员权限"}, 403
            return redirect(url_for("dashboard.index"))
        return fn(*args, **kwargs)

    return wrapper


def current_paths() -> UserPathStore:
    """当前登录用户的路径配置（保证存在）。"""
    user = current_user() or {"username": "guest"}
    paths = UserPathStore(user["username"])
    paths.ensure_dirs()
    return paths


__all__ = [
    "JsonUserStore",
    "UserStore",
    "make_user_store",
    "login_required",
    "admin_required",
    "current_user",
    "is_admin",
    "current_paths",
    "UserPathStore",
    "PROJECT_ROOT",
    "USERS_FILE",
]
