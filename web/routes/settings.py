"""
routes.settings —— 设置蓝图（v2：管理员可改路径，普通用户只读）。

端点：
    GET  /settings/                       → 渲染设置页
    GET  /settings/api                   → 读当前用户的配置
    POST /settings/api                   → 保存配置（管理员可改全局，普通用户只能改自己 paths）
    GET  /settings/api/paths             → 读当前用户的存储路径
    POST /settings/api/paths             → 保存当前用户的存储路径（普通用户可改自己）
    GET  /settings/api/profile           → 读当前用户的偏好画像（M1.c）
    PATCH /settings/api/profile          → 更新当前用户的偏好画像（M1.c）
    POST /settings/api/profile/compress  → 手动触发当前会话摘要压缩（M1.c）
"""
from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, jsonify, render_template, request

from web.auth import (
    admin_required, current_paths, current_user, is_admin, login_required,
)
from web.backend import Backend
from core.config import ModelConfig, save_config
from core.db import get_session_factory
from core.models import UserProfile
from web.routes.dashboard import _template_config


logger = logging.getLogger(__name__)
bp = Blueprint("settings", __name__)


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@bp.route("/")
@login_required
def index():
    backend = Backend.instance()
    paths = current_paths()
    config = _template_config(backend.config, paths)
    import json
    config_json = json.dumps(_config_to_dict(backend.config, paths, is_admin=is_admin()), ensure_ascii=False, indent=2)
    # Phase 6：从 agent_core 读新 schema 配置（非 admin 时 api_key 脱敏）
    try:
        from agent_core.config_service import get_display_dict
        agent_config = get_display_dict(is_admin=is_admin())
    except Exception as e:  # noqa: BLE001
        logger.exception("[settings.index] agent_config 加载失败")
        agent_config = {}
    return render_template(
        "settings.html",
        config=config,
        config_json=config_json,
        agent_config=agent_config,
        active_page="settings",
        is_admin=is_admin(),
        paths=paths.as_dict(),
    )


# ---------------------------------------------------------------------------
# API: 读 / 写全局配置（管理员）
# ---------------------------------------------------------------------------
@bp.route("/api", methods=["GET", "POST"])
@login_required
def api():
    backend = Backend.instance()
    paths = current_paths()
    if request.method == "GET":
        return jsonify({
            "ok": True,
            "config": _config_to_dict(backend.config, paths, is_admin=is_admin()),
            "mask_keys": True,
            "is_admin": is_admin(),
            "paths": paths.as_dict(),
        })

    # ---- POST：保存全局配置 ----
    # Phase 3 (D8)：整个 POST 端点 admin 门
    # - 模型配置（api_key/model/base_url）：仅 admin
    # - 路径字段（papers_dir/output_dir/code_dir）：仅 admin（会影响整个共享库结构）
    # - 高级数值（max_abstract_length/similarity_threshold/temperature/llm_max_tokens）：仅 admin
    # 普通用户只能改 profile（独立端点 PATCH /settings/api/profile）
    if not is_admin():
        return jsonify({
            "ok": False,
            "errors": ["需要管理员权限才能修改配置（含路径/模型/高级参数）"],
        }), 403

    payload = request.json or {}
    errors = _validate(payload)
    if errors:
        return jsonify({"ok": False, "errors": errors}), 400

    cfg = backend.config
    cfg.papers_dir = (payload.get("papers_dir") or cfg.papers_dir).strip()
    cfg.output_dir = (payload.get("output_dir") or cfg.output_dir).strip()
    cfg.code_dir = (payload.get("code_dir") or cfg.code_dir).strip()
    cfg.controller_model = _parse_model(payload.get("controller_model", {}))
    cfg.reader_model = _parse_model(payload.get("reader_model", {}))
    cfg.coder_model = _parse_model(payload.get("coder_model", {}))
    try:
        cfg.max_abstract_length = int(payload.get("max_abstract_length", cfg.max_abstract_length))
        cfg.similarity_threshold = float(payload.get("similarity_threshold", cfg.similarity_threshold))
        cfg.llm_temperature = float(payload.get("llm_temperature", cfg.llm_temperature))
        cfg.llm_max_tokens = int(payload.get("llm_max_tokens", cfg.llm_max_tokens))
    except (TypeError, ValueError) as e:
        return jsonify({"ok": False, "errors": [f"数值参数错误：{e}"]}), 400

    try:
        save_config(cfg)
    except Exception as e:  # noqa: BLE001
        logger.exception("[settings.api] save_config 失败")
        return jsonify({"ok": False, "errors": [f"保存失败：{e}"]}), 500

    # 重载 backend 实例
    backend.reload_config()

    return jsonify({
        "ok": True,
        "message": "配置已保存",
        "config": _config_to_dict(backend.config, paths, is_admin=is_admin()),
        "configured": cfg.controller_model.is_valid(),
    })


# ---------------------------------------------------------------------------
# API: agent_core 配置（Phase 6：读/写新 RootConfig schema）
# ---------------------------------------------------------------------------
@bp.route("/api/agent", methods=["GET"])
@login_required
def api_agent_get():
    """读 agent_core 配置（非 admin 时 api_key 脱敏）。"""
    from agent_core.config_service import get_display_dict
    return jsonify({
        "ok": True,
        "agent_config": get_display_dict(is_admin=is_admin()),
        "is_admin": is_admin(),
    })


@bp.route("/api/agent", methods=["POST"])
@login_required
def api_agent_post():
    """更新 agent_core 配置（admin only）。

    payload 字段参见 agent_core.config_service.apply_updates 文档。
    """
    if not is_admin():
        return jsonify({
            "ok": False,
            "errors": ["需要管理员权限才能修改 agent_core 配置"],
        }), 403
    payload = request.json or {}
    from agent_core.config_service import apply_updates
    try:
        updated = apply_updates(payload, is_admin=True)
    except PermissionError as e:
        return jsonify({"ok": False, "errors": [str(e)]}), 403
    except ValueError as e:
        return jsonify({"ok": False, "errors": [str(e)]}), 400
    except Exception as e:  # noqa: BLE001
        logger.exception("[settings.api_agent_post] 失败")
        return jsonify({"ok": False, "errors": [f"{type(e).__name__}: {e}"]}), 500
    return jsonify({
        "ok": True,
        "message": "agent_core 配置已保存",
        "agent_config": updated,
    })


# ---------------------------------------------------------------------------
# API: 当前用户的存储路径（普通用户可改自己）
# ---------------------------------------------------------------------------
@bp.route("/api/paths", methods=["GET", "POST"])
@login_required
def api_paths():
    paths = current_paths()
    if request.method == "GET":
        return jsonify({"ok": True, "paths": paths.as_dict()})

    payload = request.json or {}
    paths.save(
        pdf_dir=(payload.get("pdf_dir") or paths.pdf_dir).strip(),
        parsed_dir=(payload.get("parsed_dir") or paths.parsed_dir).strip(),
        code_dir=(payload.get("code_dir") or paths.code_dir).strip(),
        detail_md_dir=(payload.get("detail_md_dir") or paths.detail_md_dir).strip(),
    )
    paths.ensure_dirs()
    return jsonify({
        "ok": True,
        "message": "路径已保存",
        "paths": paths.as_dict(),
    })


# ---------------------------------------------------------------------------
# API: 用户偏好画像（M1.c 长记忆）
# ---------------------------------------------------------------------------
_ALLOWED_EXPERTISE = {"student", "researcher", "professor"}
_ALLOWED_STYLE = {"concise", "detailed", "academic"}


@bp.route("/api/profile", methods=["GET"])
@login_required
def get_profile():
    """读当前用户的偏好画像；不存在则返回默认值。"""
    user = current_user()
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        prof = db.query(UserProfile).filter_by(user_id=user["id"]).first()
        if prof is None:
            data = {
                "research_focus": None,
                "expertise_level": "researcher",
                "answer_style": "detailed",
                "custom_keywords": None,
                "updated_at": None,
            }
        else:
            data = prof.to_dict()
    return jsonify({"ok": True, "profile": data})


@bp.route("/api/profile", methods=["PATCH"])
@login_required
def patch_profile():
    """更新偏好画像。"""
    user = current_user()
    payload = request.get_json(silent=True) or {}

    # 校验 enum
    expertise = (payload.get("expertise_level") or "").strip() or "researcher"
    style = (payload.get("answer_style") or "").strip() or "detailed"
    if expertise not in _ALLOWED_EXPERTISE:
        return jsonify({"ok": False, "message": f"expertise_level 必须是 {sorted(_ALLOWED_EXPERTISE)}"}), 400
    if style not in _ALLOWED_STYLE:
        return jsonify({"ok": False, "message": f"answer_style 必须是 {sorted(_ALLOWED_STYLE)}"}), 400

    research_focus = (payload.get("research_focus") or "").strip()[:512] or None
    custom_keywords = (payload.get("custom_keywords") or "").strip()[:512] or None

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        prof = db.query(UserProfile).filter_by(user_id=user["id"]).first()
        if prof is None:
            prof = UserProfile(user_id=user["id"])
            db.add(prof)
        prof.research_focus = research_focus
        prof.expertise_level = expertise
        prof.answer_style = style
        prof.custom_keywords = custom_keywords
        db.commit()
        db.refresh(prof)
        out = prof.to_dict()
    logger.info("[profile] user=%s updated: expertise=%s style=%s", user["username"], expertise, style)
    return jsonify({"ok": True, "profile": out})


@bp.route("/api/profile/compress", methods=["POST"])
@login_required
def compress_now_route():
    """手动触发当前会话摘要压缩。body: {conversation_id: int}"""
    from web.api.summary import compress_now
    user = current_user()
    payload = request.get_json(silent=True) or {}
    cid = payload.get("conversation_id")
    try:
        cid = int(cid)
    except (TypeError, ValueError):
        return jsonify({"ok": False, "message": "conversation_id 缺失或非整数"}), 400
    result = compress_now(cid, user["id"])
    return jsonify({"ok": True, **result})


# ---------------------------------------------------------------------------
# M4：长期记忆实体 API
# ---------------------------------------------------------------------------
@bp.route("/api/memory", methods=["GET"])
@login_required
def get_memory():
    """读当前用户的长期记忆实体（按 weight DESC, last_used_at DESC 排序）。"""
    from web.api.memory import get_user_memory
    user = current_user()
    items = get_user_memory(user["id"], limit=20)
    return jsonify({"ok": True, "items": items, "count": len(items)})


@bp.route("/api/memory", methods=["DELETE"])
@login_required
def clear_memory():
    """清空当前用户的长期记忆（M4 调试 / 一键重置）。"""
    from web.api.memory import prune_user_memory
    user = current_user()
    n = prune_user_memory(user["id"], days=0)  # days=0 → 全删
    return jsonify({"ok": True, "deleted": n})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _parse_model(data: dict) -> ModelConfig:
    return ModelConfig(
        api_key=(data.get("api_key") or "").strip() or None,
        model=(data.get("model") or "").strip() or None,
        base_url=(data.get("base_url") or "").strip() or None,
    )


def _validate(payload: dict) -> list[str]:
    errors: list[str] = []
    for k in ("max_abstract_length",):
        v = payload.get(k)
        if v is not None:
            try:
                if not (500 <= int(v) <= 10000):
                    errors.append("最大摘要长度需在 500-10000 之间")
            except (TypeError, ValueError):
                errors.append("最大摘要长度必须为整数")
    v = payload.get("similarity_threshold")
    if v is not None:
        try:
            if not (0.0 <= float(v) <= 1.0):
                errors.append("相似度阈值需在 0-1 之间")
        except (TypeError, ValueError):
            errors.append("相似度阈值必须为数字")
    v = payload.get("llm_temperature")
    if v is not None:
        try:
            if not (0.0 <= float(v) <= 1.0):
                errors.append("Temperature 需在 0-1 之间")
        except (TypeError, ValueError):
            errors.append("Temperature 必须为数字")
    v = payload.get("llm_max_tokens")
    if v is not None:
        try:
            if not (1000 <= int(v) <= 100000):
                errors.append("Max Tokens 需在 1000-100000 之间")
        except (TypeError, ValueError):
            errors.append("Max Tokens 必须为整数")
    return errors


def _config_to_dict(cfg, paths, is_admin: bool = True) -> dict:
    """返回 config 字典。Phase 3 (S2)：is_admin=False 时 api_key 脱敏。

    脱敏规则：保留前 4 后 4，中间用 '***' 替代（例 'sk-c5f9***86c9'）。
    """
    def _mask_key(key: str) -> str:
        if not key:
            return ""
        if len(key) <= 8:
            return "***"
        return f"{key[:4]}***{key[-4:]}"

    api_key_controller = cfg.controller_model.api_key or ""
    api_key_reader = cfg.reader_model.api_key or ""
    api_key_coder = cfg.coder_model.api_key or ""

    if not is_admin:
        api_key_controller = _mask_key(api_key_controller)
        api_key_reader = _mask_key(api_key_reader)
        api_key_coder = _mask_key(api_key_coder)

    return {
        "controller_model": {
            "api_key": api_key_controller,
            "model": cfg.controller_model.model or "",
            "base_url": cfg.controller_model.base_url or "",
        },
        "reader_model": {
            "api_key": api_key_reader,
            "model": cfg.reader_model.model or "",
            "base_url": cfg.reader_model.base_url or "",
        },
        "coder_model": {
            "api_key": api_key_coder,
            "model": cfg.coder_model.model or "",
            "base_url": cfg.coder_model.base_url or "",
        },
        "papers_dir": paths.pdf_dir,
        "output_dir": paths.detail_md_dir,
        "code_dir": paths.code_dir,
        "max_abstract_length": cfg.max_abstract_length,
        "similarity_threshold": cfg.similarity_threshold,
        "llm_temperature": cfg.llm_temperature,
        "llm_max_tokens": cfg.llm_max_tokens,
        "configured": cfg.controller_model.is_valid(),
    }


__all__ = ["bp"]