# -*- coding: utf-8 -*-
"""
web.auth_password
=================
密码哈希 / 校验。封装 bcrypt，并保留对老 SHA256+salt 的**只读**兼容。

存储格式：
    新格式：  ``$2b$12$...``（bcrypt 标准前缀）
    老格式：  ``sha256$<hex64>``（v0.2 升级前历史遗留，源自有 ``_SALT = b"litagent::v0.2::"``）

``verify_password`` 自动识别格式；``hash_password`` 始终输出 bcrypt。
登录成功后若发现 ``legacy_sha256=True``，业务层应触发**升级**——
即用同一明文密码重新调 ``hash_password`` 覆盖原 hash。
"""
from __future__ import annotations

import hashlib
import secrets
from typing import Final

import bcrypt


# ---------------------------------------------------------------------------
# 旧 hash 兼容（M0 升级窗口期使用；后续版本可删）
# ---------------------------------------------------------------------------
_LEGACY_SALT: Final[bytes] = b"litagent::v0.2::"
_LEGACY_PREFIX: Final[str] = "sha256$"


def _legacy_hash(plain: str) -> str:
    """旧 SHA256 实现：固定源码 salt + SHA256。仅做兼容用。"""
    return hashlib.sha256(_LEGACY_SALT + plain.encode("utf-8")).hexdigest()


def _legacy_verify(plain: str, stored_hex: str) -> bool:
    return secrets.compare_digest(_legacy_hash(plain), stored_hex)


# ---------------------------------------------------------------------------
# 新 hash（bcrypt）
# ---------------------------------------------------------------------------
_BCRYPT_ROUNDS: Final[int] = 12  # 见 fix_programes_260830 §1.2.3


def hash_password(plain: str) -> str:
    """生成 bcrypt hash（含版本、rounds、盐），结果形如 ``$2b$12$...``。"""
    if not plain:
        raise ValueError("password 不能为空")
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt(rounds=_BCRYPT_ROUNDS)).decode("utf-8")


def verify_password(plain: str, stored_hash: str) -> bool:
    """
    校验密码。

    自动识别格式：
      - ``sha256$...`` → 走旧 SHA256+salt
      - ``$2b$...`` / ``$2a$...`` → bcrypt
    """
    if not stored_hash or not plain:
        return False
    if stored_hash.startswith(_LEGACY_PREFIX):
        return _legacy_verify(plain, stored_hash[len(_LEGACY_PREFIX):])
    # 默认按 bcrypt 处理
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), stored_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def needs_upgrade(stored_hash: str) -> bool:
    """检测老 hash，下次登录需自动升级为 bcrypt。"""
    return bool(stored_hash) and stored_hash.startswith(_LEGACY_PREFIX)


__all__ = [
    "hash_password",
    "verify_password",
    "needs_upgrade",
]