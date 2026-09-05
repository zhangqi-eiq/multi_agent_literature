"""
web.app —— Flask 应用工厂。

启动方式：
    python -m web.app
    # 或
    flask --app web.app run

M0 升级：
    - 强制从环境变量 ``LIT_AGENT_SECRET`` 读取 SECRET_KEY；默认值会拒绝启动。
    - 启动时调 ``core.db.init_db()`` 幂等建表（含 users/user_paths/active_sessions）。
    - Auth backend 默认 MySQL（缺 DB 时降级 JSON）。
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import timedelta
from pathlib import Path

# 确保项目根在 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, redirect, request, url_for  # noqa: E402

from web.auth import current_user, make_user_store  # noqa: E402
from web.backend import Backend  # noqa: E402
from web.routes.auth import bp as auth_bp  # noqa: E402
from web.routes.dashboard import bp as dashboard_bp  # noqa: E402
from web.routes.papers import bp as papers_bp  # noqa: E402
from web.routes.qa import bp as qa_bp  # noqa: E402
from web.routes.settings import bp as settings_bp  # noqa: E402
from web.api.conversations import bp as conversations_bp  # noqa: E402
from web.api.admin_users import bp as admin_users_bp  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SECRET_KEY 校验（M0：修复 A-15）
# ---------------------------------------------------------------------------
_DEFAULT_DEV_SECRET = "dev-secret-change-me"


def _resolve_secret_key() -> str:
    """
    解析 SECRET_KEY：
      - ``LIT_AGENT_SECRET`` 环境变量
      - ``.env`` 里同一 key
      - 缺省拒绝启动（除非 ``LIT_AGENT_ALLOW_DEV_SECRET=1``）
    """
    env_val = os.environ.get("LIT_AGENT_SECRET", "").strip()
    if env_val and env_val != _DEFAULT_DEV_SECRET:
        return env_val
    # 兼容：从 .env 兜底读
    try:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("LIT_AGENT_SECRET="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val and val != _DEFAULT_DEV_SECRET:
                        return val
    except Exception:  # noqa: BLE001
        pass
    if os.environ.get("LIT_AGENT_ALLOW_DEV_SECRET", "0") == "1":
        logger.warning(
            "[secret] LIT_AGENT_SECRET 未设置且允许 dev secret (LIT_AGENT_ALLOW_DEV_SECRET=1)。"
            "**生产环境严禁打开此开关。**"
        )
        return _DEFAULT_DEV_SECRET
    raise RuntimeError(
        "LIT_AGENT_SECRET 未设置或仍是默认值。\n"
        "→ 在 .env 或环境变量里写入随机 64 字节十六进制字符串。\n"
        "→ 仅测试可临时设置 LIT_AGENT_ALLOW_DEV_SECRET=1。\n"
        "  生成方法: python -c 'import secrets; print(secrets.token_hex(32))'"
    )


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "web" / "templates"),
        static_folder=str(PROJECT_ROOT / "web" / "static"),
        static_url_path="/static",
    )
    app.config["SECRET_KEY"] = _resolve_secret_key()
    app.config["JSON_AS_ASCII"] = False
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64MB upload
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)

    # 加载工程根 .env（Phase 0 起密钥走 env，Phase 2 起 DATABASE_URL 走 env）
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent
    _env_file = _PROJECT_ROOT / ".env"
    if _env_file.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(str(_env_file), override=False)
        except Exception as e:  # noqa: BLE001
            app.logger.warning("load_dotenv failed: %s", e)

    # Blueprints ------------------------------------------------------------
    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(papers_bp, url_prefix="/papers")
    app.register_blueprint(qa_bp, url_prefix="/qa")
    app.register_blueprint(settings_bp, url_prefix="/settings")
    app.register_blueprint(conversations_bp)  # 自身带 url_prefix="/qa/api/conversations"
    app.register_blueprint(admin_users_bp)   # 自身带 url_prefix="/admin"

    # ----------------------------------------------------------------------
    # Auth gate
    # ----------------------------------------------------------------------
    @app.before_request
    def _enforce_login():
        if request.endpoint == "static":
            return None
        # Phase 5 修 (2026-09-04)：兜底用 path 同时判（部分 Flask 3.x 版本
        # 在 before_request 阶段 request.endpoint 偶发为 None，导致登录态
        # POST /auth/login 被全局 gate 重定向回 /login，引发死循环）
        if (request.endpoint and request.endpoint.startswith("auth.")) \
                or request.path.startswith("/auth/"):
            return None
        # M1：API 路径不走全局重定向（让各自的 login_required / admin_required 返回 401/403）
        if request.path.startswith("/qa/api/") or request.path.startswith("/admin/api/") \
                or request.path.startswith("/settings/api/") or request.path.startswith("/papers/api/"):
            return None
        if not current_user():
            return redirect(url_for("auth.login", next=request.path))
        return None

    # ----------------------------------------------------------------------
    # M3 A-3：HTTPS 强制（env 控制 + 默认 warn）
    # ----------------------------------------------------------------------
    # LIT_AGENT_REQUIRE_HTTPS=1 → 非 HTTPS 请求 abort(400)
    # 默认行为 → 仅日志 WARN（开发本地不干扰）
    _REQUIRE_HTTPS = os.environ.get("LIT_AGENT_REQUIRE_HTTPS", "0").strip() == "1"

    @app.before_request
    def _enforce_https():
        # 健康检查 / 静态资源不受限
        if request.endpoint in ("static",):
            return None
        # 仅在 production mode 强制（通过 env 控制）
        if not _REQUIRE_HTTPS:
            # 默认仅打 warn（不阻断）；避免日志洪水，每 N 次只记录一次
            if not request.is_secure and not request.path.startswith("/static/"):
                if not hasattr(app, "_https_warn_count"):
                    app._https_warn_count = 0
                app._https_warn_count += 1
                if app._https_warn_count <= 5 or app._https_warn_count % 100 == 0:
                    logger.warning("[HTTPS] %s %s over HTTP (count=%d). Set LIT_AGENT_REQUIRE_HTTPS=1 to enforce.",
                                   request.method, request.path, app._https_warn_count)
            return None
        # 严格模式：abort(400)
        if not request.is_secure:
            logger.warning("[HTTPS] BLOCKED %s %s — not HTTPS", request.method, request.path)
            from flask import abort
            abort(400, description="HTTPS required (LIT_AGENT_REQUIRE_HTTPS=1).")

    @app.context_processor
    def _inject_user():
        return {"current_user": current_user()}

    # ----------------------------------------------------------------------
    # 启动期：初始化 DB（M0）+ 预热 auth + 预热 backend 单例
    # ----------------------------------------------------------------------
    with app.app_context():
        # M0：幂等建表（users / user_paths / active_sessions）
        try:
            from core.db import init_db
            init_db()
            app.logger.info("db tables ensured (init_db)")
        except Exception as e:  # noqa: BLE001
            app.logger.warning("init_db failed (will continue, auth may degrade to JSON): %s", e)

        store = make_user_store()
        app.logger.info("auth backend: %s (admin '123' ensured)", store.backend)
        try:
            Backend.instance()
            app.logger.info("backend instance initialised")
        except Exception as e:  # noqa: BLE001
            app.logger.warning("backend init failed: %s", e)

        # Phase 2 (2026-09-03): 预热 LangGraph agent（首次问答不再等 30+ 秒）
        # 注意：bge-m3 加载到 ~2.3GB 显存；debug=True 会被 reloader 加载两次，必须关
        try:
            from agent_core.bridge import warmup as _bridge_warmup
            _bridge_warmup()
            app.logger.info("agent_core bridge warmup complete")
        except Exception as e:  # noqa: BLE001
            app.logger.warning("bridge warmup failed (will lazy-load on first request): %s", e)

    return app


app = create_app()


if __name__ == "__main__":
    # 默认 5100 端口（避免与其他服务冲突）
    port = int(os.environ.get("LIT_AGENT_PORT", "5100"))
    # Phase 2 (2026-09-03): threaded=True —— 单轮 12~50s 必须多线程，否则全站阻塞
    # 生产建议改 waitress/gunicorn（后续 Phase 7 收尾）
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)