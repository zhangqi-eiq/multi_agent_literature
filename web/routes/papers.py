# -*- coding: utf-8 -*-
"""
routes.papers —— 文献管理蓝图（Phase 5 重写）

端点：
    GET  /papers/                       → 渲染页面
    GET  /papers/api/list               → 文献列表（共享 layer3）
    GET  /papers/api/detail/<fn>        → 单篇详情
    GET  /papers/api/layer-status       → 三层状态
    GET  /papers/api/key-data           → MinerU content_list 关键数据
    GET  /papers/api/job/<id>           → 任务状态
    GET  /papers/api/kg-queue            → KG 重建队列状态（admin only）

写端点（全部 @admin_required）：
    POST /papers/api/upload             → 上传 PDF
    POST /papers/api/scan               → 扫描 layer3（快速）
    POST /papers/api/parse              → 生成 L2 详情 MD（占位：未来 reader agent）
    POST /papers/api/parse-pdf          → 第一层 PDF→md 解析
    POST /papers/api/pull               → git clone
    POST /papers/api/rescan             → 重扫单篇
    POST /papers/api/ingest             → 全量入库一篇 PDF（含 Qdrant+KG）
    POST /papers/api/rebuild-kg         → 全量 KG 重建入队（admin only）

设计：
  - 数据源：``agent_core/papers_service``（读）+ ``agent_core/ingest_service``（写）
  - 不再使用 ``web/backend.py`` 的 OLD UserBackend（per-user 路径隔离）
  - 写端点全部 @admin_required（普通用户 403）
"""
from __future__ import annotations

import logging
from pathlib import Path

from flask import (
    Blueprint, abort, jsonify, render_template, request,
)
from werkzeug.utils import secure_filename

from web.auth import admin_required, current_paths, current_user, is_admin, login_required
from web.backend import get_job, run_job  # 复用 job 调度
from web.routes.dashboard import _template_config


logger = logging.getLogger(__name__)
bp = Blueprint("papers", __name__)


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
@bp.route("/")
@login_required
def index():
    """渲染文献页（admin 看到全部按钮；普通用户只看到「查看」+ 列表）。"""
    config = None
    try:
        from web.backend import Backend
        backend = Backend.instance()
        paths = current_paths()
        config = _template_config(backend.config, paths)
    except Exception as e:  # noqa: BLE001
        logger.warning("[papers.index] backend.config 获取失败: %s", e)

    # 让前端按 IS_ADMIN 条件注入按钮（模板里再判一次）
    return render_template(
        "papers.html",
        config=config,
        papers=[],  # 列表由前端 /papers/api/list 异步拉
        active_page="papers",
        is_admin=is_admin(),
    )


# ---------------------------------------------------------------------------
# 读 API（任何登录用户）
# ---------------------------------------------------------------------------
@bp.route("/api/list")
@login_required
def api_list():
    from agent_core.papers_service import list_papers
    q = (request.args.get("q") or "").strip().lower()
    papers = list_papers(q=q)
    return jsonify({"ok": True, "count": len(papers), "papers": papers})


@bp.route("/api/detail/<path:filename>")
@login_required
def api_detail(filename: str):
    from agent_core.papers_service import paper_detail
    detail = paper_detail(filename)
    if not detail:
        abort(404)
    return jsonify({"ok": True, "paper": detail})


@bp.route("/api/layer-status")
@login_required
def api_layer_status():
    from agent_core.papers_service import layer_status
    try:
        status = layer_status()
        return jsonify({"ok": True, "status": status})
    except Exception as e:  # noqa: BLE001
        logger.exception("[papers.api_layer_status] 失败")
        return jsonify({"ok": False, "message": str(e)}), 500


@bp.route("/api/key-data")
@login_required
def api_key_data():
    """从已解析的 ``<stem>/content_list.json`` 抽关键数据。"""
    from agent_core.papers_service import key_data
    stem = (request.args.get("stem") or "").strip()
    if not stem:
        return jsonify({"ok": False, "message": "stem 不能为空"}), 400
    data = key_data(stem)
    if data is None:
        return jsonify({
            "ok": False,
            "message": f"该论文尚未用 MinerU 解析（无 content_list.json）：{stem}",
            "stem": stem,
        }), 404
    return jsonify({"ok": True, "key_data": data})


# ---------------------------------------------------------------------------
# Job 轮询（任何登录用户都能看自己的任务）
# ---------------------------------------------------------------------------
@bp.route("/api/job/<job_id>")
@login_required
def api_job(job_id: str):
    job = get_job(job_id)
    if not job:
        return jsonify({"ok": False, "message": "任务不存在"}), 404
    return jsonify({"ok": True, "job": job})


# ---------------------------------------------------------------------------
# KG 重建队列状态（admin only）
# ---------------------------------------------------------------------------
@bp.route("/api/kg-queue")
@admin_required
def api_kg_queue():
    from agent_core.ingest_service import get_kg_queue_status
    return jsonify(get_kg_queue_status())


# ---------------------------------------------------------------------------
# 写端点（全部 @admin_required）
# ---------------------------------------------------------------------------
@bp.route("/api/upload", methods=["POST"])
@admin_required
def api_upload():
    """上传 PDF 到 ``cfg.pdf_dir``（共享库）。

    Phase 8 去重（与 papers_service.save_uploaded_pdf 对齐）：
      - file_exists：同名 PDF 已存在 → 409
      - kb_collision：stem 已存在 KB + cfg.pdf_dir/<stem>.pdf 也在 → 409
      - 上传成功后立即调 upsert_layer3_for_upload 写最简 KB 条目
        （标题/摘要等 metadata 仍需「扫描新文献」或 repair_layer3 异步补全）
    """
    from agent_core.papers_service import save_uploaded_pdf, upsert_layer3_for_upload
    from pathlib import Path

    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return jsonify({"ok": False, "message": "未选择文件"}), 400

    saved = []
    errors = []
    for f in files:
        if not f or not f.filename:
            continue
        r = save_uploaded_pdf(f)
        if r.get("ok"):
            saved.append({
                "filename": r["filename"],
                "path": r["path"],
                "size": r["size"],
            })
            # 写最简 KB 条目（标题/摘要后续异步补全）
            try:
                upsert_layer3_for_upload(Path(r["path"]))
            except Exception as e:
                logger.warning("[papers.upload] upsert_layer3 失败: %s", e)
        else:
            errors.append({
                "filename": f.filename,
                "message": r.get("message", "未知错误"),
                "error_code": r.get("error_code", "unknown"),
                "existing_path": r.get("existing_path"),
                "existing_stem": r.get("existing_stem"),
            })

    if not saved and errors:
        # 全部失败：返回 409 + 错误详情（前端 toast）
        return jsonify({
            "ok": False,
            "saved": saved,
            "errors": errors,
            "message": f"所有 {len(errors)} 个文件上传失败",
        }), 409

    msg = (
        f"已上传 {len(saved)} 个文件"
        + (f"，{len(errors)} 个失败" if errors else "")
    )
    return jsonify({
        "ok": True,
        "saved": saved,
        "errors": errors,
        "message": msg,
    })


@bp.route("/api/scan", methods=["POST"])
@admin_required
def api_scan():
    """快速扫描 layer3（LLM 抽 metadata，写 layer3_index.json）。"""
    from agent_core.ingest_service import scan_layer3_quick
    payload = request.json or {}
    rescan_all = bool(payload.get("rescan_all"))

    def _do(progress_cb=None):
        return scan_layer3_quick(rescan_all=rescan_all, progress_cb=progress_cb)

    job_id = run_job("scan", _do, supports_progress=True)
    return jsonify({"ok": True, "job_id": job_id, "rescan_all": rescan_all})


@bp.route("/api/rescan", methods=["POST"])
@admin_required
def api_rescan():
    """重扫单篇 layer3（先删旧条目 → 全 rescan）。"""
    from agent_core.ingest_service import rescan_paper_layer3
    payload = request.json or {}
    filename = (payload.get("filename") or "").strip()
    if not filename:
        return jsonify({"ok": False, "message": "filename 不能为空"}), 400
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename

    def _do(progress_cb=None):
        return rescan_paper_layer3(stem, progress_cb=progress_cb)

    job_id = run_job(f"rescan:{stem}", _do, supports_progress=True)
    return jsonify({"ok": True, "job_id": job_id, "filename": filename})


@bp.route("/api/parse-pdf", methods=["POST"])
@admin_required
def api_parse_pdf():
    """第一层 PDF → markdown + images（无 Qdrant/KG）。"""
    from agent_core.ingest_service import parse_layer1
    from agent_core.papers_service import get_cfg

    payload = request.json or {}
    filename = (payload.get("filename") or "").strip()
    force = bool(payload.get("force"))
    backend = (payload.get("backend") or "auto").strip() or "auto"

    cfg = get_cfg()
    pdf_dir = cfg.pdf_dir

    # 单篇或全部
    if filename:
        pdfs = [pdf_dir / filename]
        if not pdfs[0].exists():
            return jsonify({"ok": False, "message": f"PDF 不存在：{pdfs[0]}"}), 404
    else:
        pdfs = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
        if not pdfs:
            return jsonify({"ok": False, "message": "PDF 目录为空"}), 400

    def _do(progress_cb=None):
        results = []
        for i, pdf in enumerate(pdfs, 1):
            progress_cb(i - 1, len(pdfs), f"({i}/{len(pdfs)}) 解析 {pdf.name}")
            r = parse_layer1(str(pdf), force=force, backend=backend, progress_cb=progress_cb)
            results.append({"pdf": pdf.name, **r})
        progress_cb(len(pdfs), len(pdfs), f"✅ 解析 {len(pdfs)} 篇完成")
        return {"ok": True, "results": results, "backend": backend}

    job_id = run_job(f"parse-pdf:{filename or 'all'}", _do, supports_progress=True)
    return jsonify({"ok": True, "job_id": job_id, "filename": filename, "backend": backend})


@bp.route("/api/parse", methods=["POST"])
@admin_required
def api_parse():
    """生成 L2 详情 MD（暂用空壳：仅做解析报告占位；未来接入 reader agent）。

    Phase 5：保留 endpoint，但实际功能简化为「触发全量入库」（包含 L1）。
    """
    from agent_core.ingest_service import ingest_pdf_full
    from agent_core.papers_service import get_cfg

    payload = request.json or {}
    filename = (payload.get("filename") or "").strip()
    if not filename:
        return jsonify({"ok": False, "message": "filename 不能为空"}), 400

    cfg = get_cfg()
    pdf_path = cfg.pdf_dir / filename
    if not pdf_path.exists():
        return jsonify({"ok": False, "message": f"PDF 不存在：{pdf_path}"}), 404

    def _do(progress_cb=None):
        # 「生成详情」= 触发全量入库（已含 L1 markdown）
        r = ingest_pdf_full(
            str(pdf_path),
            force=False,
            update_kg=True,
            update_layer3=True,
            progress_cb=progress_cb,
        )
        return {"ok": r.get("status") == "ok", "ingest_result": r}

    job_id = run_job(f"parse:{filename}", _do, supports_progress=True)
    return jsonify({"ok": True, "job_id": job_id, "filename": filename})


@bp.route("/api/ingest", methods=["POST"])
@admin_required
def api_ingest():
    """全量入库一篇 PDF（L1 + Qdrant + layer3 + KG）。"""
    from agent_core.ingest_service import ingest_pdf_full
    from agent_core.papers_service import get_cfg

    payload = request.json or {}
    filename = (payload.get("filename") or "").strip()
    force = bool(payload.get("force"))
    if not filename:
        return jsonify({"ok": False, "message": "filename 不能为空"}), 400

    cfg = get_cfg()
    pdf_path = cfg.pdf_dir / filename
    if not pdf_path.exists():
        return jsonify({"ok": False, "message": f"PDF 不存在：{pdf_path}"}), 404

    def _do(progress_cb=None):
        r = ingest_pdf_full(
            str(pdf_path),
            force=force,
            update_kg=True,
            update_layer3=True,
            progress_cb=progress_cb,
        )
        return {"ok": r.get("status") == "ok", "ingest_result": r}

    job_id = run_job(f"ingest:{filename}", _do, supports_progress=True)
    return jsonify({"ok": True, "job_id": job_id, "filename": filename, "force": force})


@bp.route("/api/pull", methods=["POST"])
@admin_required
def api_pull():
    """git clone 开源代码到 ``cfg.l2_dir / code /``。"""
    from agent_core.papers_service import pull_code
    payload = request.json or {}
    filename = (payload.get("filename") or "").strip()
    if not filename:
        return jsonify({"ok": False, "message": "filename 不能为空"}), 400

    def _do():
        return pull_code(filename)

    job_id = run_job(f"pull:{filename}", _do)
    return jsonify({"ok": True, "job_id": job_id, "filename": filename})


@bp.route("/api/rebuild-kg", methods=["POST"])
@admin_required
def api_rebuild_kg():
    """全量 KG 重建（admin only）。

    仅入队（落 ``agent_data/pending_kg.json``），不直接执行；
    真跑由后台 worker 触发（避免阻塞 HTTP 请求线程 20-40 分钟）。
    """
    from agent_core.ingest_service import enqueue_full_kg_rebuild
    user = current_user() or {"username": "admin"}
    r = enqueue_full_kg_rebuild(triggered_by=user.get("username", "admin"))
    return jsonify(r)


# ---------------------------------------------------------------------------
# PDF / Asset 流式（任何登录用户）
# ---------------------------------------------------------------------------
@bp.route("/api/pdf/<path:filename>")
@login_required
def api_pdf(filename: str):
    from flask import send_from_directory
    from agent_core.papers_service import get_cfg
    cfg = get_cfg()
    pdf_dir = cfg.pdf_dir
    target = pdf_dir / filename
    if not target.exists():
        abort(404)
    return send_from_directory(str(pdf_dir), filename)


@bp.route("/api/asset/<stem>/<path:filepath>")
@login_required
def api_asset(stem: str, filepath: str):
    """暴露解析目录下任意文件（图片等）。

    防御路径穿越：``resolved`` 必须落在 ``parsed_dir`` 内。
    """
    from flask import send_from_directory
    from agent_core.papers_service import get_cfg
    cfg = get_cfg()
    parsed_root = cfg.extracted_dir.resolve()
    asset_full = (parsed_root / stem / filepath).resolve()
    try:
        asset_full.relative_to(parsed_root)
    except ValueError:
        abort(403)
    if not asset_full.exists() or not asset_full.is_file():
        abort(404)
    parent = asset_full.parent
    rel = asset_full.name
    return send_from_directory(str(parent), rel)


__all__ = ["bp"]