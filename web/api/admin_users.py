# -*- coding: utf-8 -*-
"""
web.api.admin_users
===================
M1.d — 管理员专属：用户管理 + 密码重置令牌。

端点（全部 @admin_required）：

    GET   /admin/users                  → 用户列表（JSON，给前端表格用）
    POST  /admin/users/<id>/reset       → 触发密码重置（生成 token，返回 reset link）
    POST  /admin/users/<id>/toggle-active → 启用 / 停用用户
    PATCH /admin/users/<id>/role        → 改 role
    GET   /admin/users                  → 渲染用户管理页面（HTML）

设计：
    - admin 不能停用自己 / 改自己 role（防锁出）
    - reset token 24h 过期，使用一次后置 used_at
    - token 明文只返回一次；后续无法再查
"""
from __future__ import annotations

import logging
import secrets
from datetime import datetime, timedelta

from flask import Blueprint, jsonify, render_template, request
from sqlalchemy import select

from core.db import get_session_factory
from core.models import PasswordResetToken, User

from web.auth import admin_required, current_user, login_required

logger = logging.getLogger(__name__)
bp = Blueprint("admin_users", __name__, url_prefix="/admin")


# ---------------------------------------------------------------------------
# HTML 页面
# ---------------------------------------------------------------------------
@bp.route("/users", methods=["GET"])
@login_required
@admin_required
def users_page():
    """渲染用户管理页（仅 admin）。"""
    from web.backend import Backend
    from web.auth import current_paths
    from web.routes.dashboard import _template_config
    backend = Backend.instance()
    paths = current_paths()
    config = _template_config(backend.config, paths)
    return render_template("admin_users.html", config=config, active_page="admin_users")


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------
@bp.route("/api/users", methods=["GET"])
@login_required
@admin_required
def list_users():
    """返回所有用户的列表（不含密码 hash）。"""
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        rows = db.execute(select(User).order_by(User.id)).scalars().all()
        data = [u.to_public_dict() for u in rows]
    return jsonify({"ok": True, "users": data, "count": len(data)})


@bp.route("/api/users/<int:user_id>/reset", methods=["POST"])
@login_required
@admin_required
def reset_password(user_id: int):
    """触发密码重置。

    返回：{
      ok, token, link, expires_at, user: {username}
    }
    """
    me = current_user()
    if user_id == me["id"]:
        return jsonify({"ok": False, "message": "不能重置自己的密码（请到 /change-password）"}), 400

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        target = db.get(User, user_id)
        if target is None:
            return jsonify({"ok": False, "message": "用户不存在"}), 404
        # 生成 32-byte url-safe token
        token = secrets.token_urlsafe(32)
        record = PasswordResetToken(
            id=token,
            user_id=target.id,
            created_by=me["id"],
            expires_at=datetime.utcnow() + timedelta(hours=24),
        )
        db.add(record)
        db.commit()
        link = f"/auth/reset-password?token={token}"
        logger.warning(
            "[admin] admin=%s reset pwd for user=%s (token issued)",
            me["username"], target.username,
        )
    return jsonify({
        "ok": True,
        "token": token,
        "link": link,
        "expires_at": record.expires_at.isoformat(),
        "user": {"id": target.id, "username": target.username},
    })


@bp.route("/api/users/<int:user_id>/toggle-active", methods=["POST"])
@login_required
@admin_required
def toggle_active(user_id: int):
    """启用 / 停用用户。admin 不能停用自己。"""
    me = current_user()
    if user_id == me["id"]:
        return jsonify({"ok": False, "message": "不能停用自己的账号"}), 400
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        target = db.get(User, user_id)
        if target is None:
            return jsonify({"ok": False, "message": "用户不存在"}), 404
        target.is_active = not target.is_active
        db.commit()
        out = target.to_public_dict()
    logger.warning(
        "[admin] admin=%s toggle user=%s → is_active=%s",
        me["username"], out["username"], out["is_active"],
    )
    return jsonify({"ok": True, "user": out})


@bp.route("/api/users/<int:user_id>/role", methods=["PATCH"])
@login_required
@admin_required
def change_role(user_id: int):
    """改 role。admin 不能改自己的 role（防锁出）。"""
    me = current_user()
    if user_id == me["id"]:
        return jsonify({"ok": False, "message": "不能修改自己的 role"}), 400
    payload = request.get_json(silent=True) or {}
    new_role = (payload.get("role") or "").strip()
    if new_role not in ("admin", "user"):
        return jsonify({"ok": False, "message": "role 必须是 admin 或 user"}), 400

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        target = db.get(User, user_id)
        if target is None:
            return jsonify({"ok": False, "message": "用户不存在"}), 404
        target.role = new_role
        db.commit()
        out = target.to_public_dict()
    logger.warning(
        "[admin] admin=%s change role user=%s → %s",
        me["username"], out["username"], new_role,
    )
    return jsonify({"ok": True, "user": out})


# ---------------------------------------------------------------------------
# Reset token 消费端（被前端 /auth/reset-password 页面调用）
# ---------------------------------------------------------------------------
@bp.route("/api/reset-password/consume", methods=["POST"])
def consume_reset_token():
    """用 token + 新密码完成重置。无须登录。"""
    payload = request.get_json(silent=True) or {}
    token = (payload.get("token") or "").strip()
    new_pwd = (payload.get("new_password") or "").strip()
    if not token or not new_pwd:
        return jsonify({"ok": False, "message": "token / new_password 必填"}), 400
    if len(new_pwd) < 8:
        return jsonify({"ok": False, "message": "密码至少 8 位"}), 400

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        record = db.get(PasswordResetToken, token)
        if record is None:
            return jsonify({"ok": False, "message": "无效的 token"}), 404
        if not record.is_valid():
            return jsonify({"ok": False, "message": "token 已过期或已被使用"}), 410
        user = db.get(User, record.user_id)
        if user is None:
            return jsonify({"ok": False, "message": "用户不存在"}), 404
        from web.auth_password import hash_password
        user.password_hash = hash_password(new_pwd)
        user.legacy_sha256 = False
        user.failed_login_count = 0
        record.used_at = datetime.utcnow()
        db.commit()
        logger.warning("[auth] password reset consumed for user=%s", user.username)
    return jsonify({"ok": True, "message": "密码已重置，请登录"})


__all__ = ["bp"]
