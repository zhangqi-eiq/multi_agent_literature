"""
routes.auth —— 登录 / 登出 / 注册 / 修改密码 / whoami。

M0 新增：
    GET  /register            → 注册表单
    POST /register            → 注册（公网默认关闭，仅 admin 邀请可通过 flag 开启）
    POST /change-password     → 已登录改密
"""
from __future__ import annotations

import logging
import os
import re

from flask import Blueprint, flash, redirect, render_template, request, session, url_for

from web.auth import current_user, login_required, make_user_store


logger = logging.getLogger(__name__)
bp = Blueprint("auth", __name__)


# 用户名合法字符：字母 / 数字 / 下划线 / 中划线 / 中文，长度 3~32
_USERNAME_RE = re.compile(r"^[\w\-一-龥]{3,32}$")


def _validate_username(u: str) -> str | None:
    if not u:
        return "账号不能为空"
    if len(u) < 3 or len(u) > 32:
        return "账号长度需在 3~32 之间"
    if not _USERNAME_RE.match(u):
        return "账号仅允许字母、数字、下划线、中划线、中文"
    return None


def _validate_password(p: str) -> str | None:
    if not p:
        return "密码不能为空"
    if len(p) < 8:
        return "密码至少 8 位"
    if len(p) > 128:
        return "密码不能超过 128 位"
    return None


# ---------------------------------------------------------------------------
# 登录 / 登出
# ---------------------------------------------------------------------------
@bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        return redirect(url_for("dashboard.index"))

    error = None
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        remember = bool(request.form.get("remember"))

        if not username or not password:
            error = "请输入账号与密码"
        else:
            user = make_user_store().verify(username, password)
            if user:
                session.clear()
                session["user"] = user
                session.permanent = remember
                next_url = request.args.get("next") or url_for("dashboard.index")
                if not next_url.startswith("/"):
                    next_url = url_for("dashboard.index")
                return redirect(next_url)
            error = "账号或密码错误"

    return render_template(
        "login.html",
        error=error,
        username=(request.form.get("username") or "") if request.method == "POST" else "",
        allow_register=os.environ.get("LIT_AGENT_ALLOW_REGISTER", "0") == "1",
    )


@bp.route("/logout", methods=["GET", "POST"])
def logout():
    session.pop("user", None)
    flash("已退出登录", "info")
    return redirect(url_for("auth.login"))


# ---------------------------------------------------------------------------
# 注册（M0：默认关闭，可通过 ``LIT_AGENT_ALLOW_REGISTER=1`` 开启；admin 邀请走 admin 接口）
# ---------------------------------------------------------------------------
@bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user():
        return redirect(url_for("dashboard.index"))

    allow_register = os.environ.get("LIT_AGENT_ALLOW_REGISTER", "0") == "1"
    if not allow_register:
        return render_template(
            "register.html",
            disabled=True,
            error="当前未开放公开注册。请联系管理员开通账号。",
        ), 403

    error = None
    username = ""
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm = request.form.get("confirm") or ""
        invite = (request.form.get("invite") or "").strip()

        # invite 仅作为可选审计信息（不强制验证）
        u_err = _validate_username(username)
        p_err = _validate_password(password)
        if u_err:
            error = u_err
        elif p_err:
            error = p_err
        elif password != confirm:
            error = "两次输入的密码不一致"
        else:
            try:
                # 默认 role=user（公网注册不可能给 admin）
                make_user_store().add_user(username, password, role="user")
                flash(f"账号 {username} 注册成功，请登录", "success")
                logger.info("[auth] registered public user '%s' (invite=%s)", username, bool(invite))
                return redirect(url_for("auth.login"))
            except ValueError as e:
                error = str(e)
            except Exception as e:  # noqa: BLE001
                logger.exception("[auth] register failed")
                error = f"注册失败：{e}"

    return render_template(
        "register.html",
        disabled=False,
        error=error,
        username=username,
    )


# ---------------------------------------------------------------------------
# 修改密码（已登录）
# ---------------------------------------------------------------------------
@bp.route("/change-password", methods=["POST"])
@login_required
def change_password():
    user = current_user()
    old = request.form.get("old_password") or request.json.get("old_password") if request.is_json else (request.form.get("old_password") or "")
    new = (request.json.get("new_password") if request.is_json else request.form.get("new_password")) or ""
    confirm = (request.json.get("confirm") if request.is_json else request.form.get("confirm")) or ""

    p_err = _validate_password(new)
    if p_err:
        msg = p_err
    elif new != confirm:
        msg = "两次输入的新密码不一致"
    else:
        store = make_user_store()
        # 校验旧密码
        verified = store.verify(user["username"], old)
        if not verified:
            msg = "旧密码错误"
        else:
            ok = False
            if hasattr(store, "change_password"):
                ok = store.change_password(user["username"], new)
            elif store.backend == "json":
                # JsonUserStore 没有 change_password 方法 → 走 add_user（不行，会冲突）
                # 改用直接修改存储
                try:
                    users = store._load()  # noqa: SLF001
                    if user["username"] in users:
                        from web.auth_password import hash_password
                        users[user["username"]]["password_hash"] = hash_password(new)
                        users[user["username"]]["legacy_sha256"] = False
                        store._save(users)  # noqa: SLF001
                        ok = True
                except Exception:  # noqa: BLE001
                    ok = False
            if ok:
                logger.info("[auth] user '%s' changed password", user["username"])
                if request.is_json:
                    return {"ok": True, "message": "密码已更新"}
                flash("密码已更新，请重新登录", "success")
                session.pop("user", None)
                return redirect(url_for("auth.login"))
            msg = "更新失败"

    if request.is_json:
        return {"ok": False, "message": msg}, 400
    flash(msg, "error")
    return redirect(url_for("settings.index"))


@bp.route("/api/whoami")
def whoami():
    return {"ok": True, "user": current_user()}


# ---------------------------------------------------------------------------
# 重置密码页面（M1.d：admin 触发 token → 用户访问此页 → POST /admin/api/reset-password/consume）
# ---------------------------------------------------------------------------
@bp.route("/reset-password", methods=["GET"])
def reset_password_page():
    """渲染重置密码页。"""
    token = (request.args.get("token") or "").strip()
    return render_template("reset_password.html", token=token)


__all__ = ["bp"]