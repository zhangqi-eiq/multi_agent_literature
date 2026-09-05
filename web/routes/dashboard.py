"""
routes.dashboard —— 首页（Phase 6 改造：指标源切换到 agent_core）。

渲染首页 + 实时统计：
  - 📚 文献总数 / 详解覆盖 / 开源论文 / 代码拉取 / Qdrant 入库
  - 📊 三层覆盖（L1 PDFs → md / L2 详解 / L3 KB）
  - 🗄 Qdrant collections / 总 points
  - 🕸 KG（实体 / 关系 / 社区）
  - 💚 服务健康（Qdrant / Ollama / LLM）

设计：所有指标来自 ``agent_core.dashboard_service``；web 层仅做渲染。
"""
from __future__ import annotations

import logging

from flask import Blueprint, render_template

from web.backend import Backend
from web.auth import current_paths, login_required


logger = logging.getLogger(__name__)
bp = Blueprint("dashboard", __name__)


@bp.route("/")
@login_required
def index():
    backend = Backend.instance()
    paths = current_paths()
    config = _template_config(backend.config, paths)

    # Phase 6：换源到 agent_core dashboard_service
    try:
        from agent_core.dashboard_service import get_dashboard_stats
        stats = get_dashboard_stats()
    except Exception as e:  # noqa: BLE001
        logger.exception("[dashboard] dashboard_service 失败")
        stats = {"papers": {}, "layers": {}, "qdrant": {}, "kg": {}, "services": {}}

    return render_template(
        "dashboard.html",
        config=config,
        stats=stats,
        active_page="dashboard",
    )


def _template_config(cfg, paths):
    """A thin wrapper so ``config.is_configured()`` works in templates."""
    class _Cfg:
        pass

    c = _Cfg()
    c.controller_model = cfg.controller_model
    c.reader_model = cfg.reader_model
    c.coder_model = cfg.coder_model
    c.papers_dir = paths.pdf_dir
    c.output_dir = paths.detail_md_dir
    c.code_dir = paths.code_dir
    c.is_configured = lambda: bool(cfg.controller_model.is_valid())
    return c


__all__ = ["bp", "_template_config"]