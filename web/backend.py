# -*- coding: utf-8 -*-
"""
web.backend —— 把 literature_agent_v0.2 的真实后端包装成 Web 可调用的接口。

⚠️ Phase 7 (2026-09-04) 标注：[LEGACY] —— 仅用于 per-user 路径兼容 + LLM 客户端工厂。

用途现状：
    - `Backend.instance()` 仍被 web/routes/dashboard.py / settings.py /
      qa.py (non-stream 路径) / web/api/admin_users.py / web/api/memory.py 引用
      主要用来拿 OLD core.config.AppConfig（paths / controller_model 等）
    - papers.py (Phase 5 重写) 已经切到 agent_core 服务层，不再用本文件

后续清理（Phase 8+ 提议）：
    - 把 Backend 拆为：BackendConfig（settings.py 用）+ BackendLLM（qa.py 用）
    - dashboard.py 的 metrics 已迁到 agent_core.dashboard_service，可去掉 backend.config
    - admin_users / memory 仍依赖，保留即可

特性：
    - 进程级单例 Backend（持有 embedder / QdrantStore / LLM Client）
    - 每个请求带 ``UserPathStore``，临时构造一个 ``AppConfig`` 覆盖路径
    - 提供：
        - list_papers()              [Phase 5 不用了，走 agent_core.papers_service]
        - paper_detail()             [同上]
        - upload_pdf()               [同上]
        - ask()            — 主控单点入口（已支持流式）
        - scan_layer3()    — 扫上传目录，更新 knowledge_base.json
        - parse_paper()    — 调阅读模型生成详细解释
        - pull_code()      — git clone 开源代码
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from core.config import AppConfig, load_config
from core.langsmith_setup import setup_langsmith
from core.llm_client import LLMClientFactory
from agents.main_controller import MainController
from agents.reader_agent import ReaderAgent
from agents.code_reader_agent import CodeReaderAgent
from agents.state import AgentState
from retrieval.embedder import Embedder, get_embedder
from retrieval.vector_store import QdrantStore
from retrieval.retrieval_pipeline import PaperRegistry, RetrievalPipeline
from workflow.plan_execute import PlanExecutor

from web.auth import UserPathStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 进度跟踪（前端轮询）
# ---------------------------------------------------------------------------
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _new_job(name: str) -> str:
    job_id = f"{int(time.time() * 1000)}-{name}"
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "id": job_id,
            "name": name,
            "status": "running",
            "progress": 0,
            "message": "started",
            "result": None,
            "error": None,
            "started_at": time.time(),
            "updated_at": time.time(),
        }
    return job_id


def _update_job(job_id: str, **kwargs) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(kwargs)
            _JOBS[job_id]["updated_at"] = time.time()


def _get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job:
            return dict(job)
        return None


# ---------------------------------------------------------------------------
# Backend 单例
# ---------------------------------------------------------------------------
class Backend:
    """Web 后端单例。"""

    _instance: Optional["Backend"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        # 全局配置（管理员在 settings 修改的）
        self.config: AppConfig = load_config()
        setup_langsmith(project_name=self.config.langsmith_project)
        self.llm_factory = LLMClientFactory(self.config)

        # 检索模块（懒加载）
        self.embedder: Optional[Embedder] = None
        # Phase 8 fix：从环境变量读 QDRANT_API_KEY 注入 QdrantStore（消除启动期 401 warning）
        import os as _os
        _qdrant_key = _os.environ.get("QDRANT_API_KEY", "") or _os.environ.get("QDRANT__API_KEY", "")
        self.store = QdrantStore(self.config.qdrant_url, api_key=_qdrant_key)

        # 主控 / 阅读 / 代码阅读（不带 retrieval_pipeline，懒注入）
        self.reader_agent = ReaderAgent(self.config, self.llm_factory)
        self.coder_agent = CodeReaderAgent(self.config, self.llm_factory)
        self.plan_executor = PlanExecutor(self.config, self.reader_agent, self.coder_agent, self.llm_factory)
        self.controller = MainController(
            self.config,
            self.llm_factory,
            retrieval_pipeline=None,
            plan_executor=self.plan_executor,
        )

    # ------------------------------------------------------------------
    # 单例
    # ------------------------------------------------------------------
    @classmethod
    def instance(cls) -> "Backend":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def reload_config(self) -> None:
        self.config = load_config()
        setup_langsmith(project_name=self.config.langsmith_project)
        self.llm_factory = LLMClientFactory(self.config)
        self.store = QdrantStore(self.config.qdrant_url)
        self.reader_agent = ReaderAgent(self.config, self.llm_factory)
        self.coder_agent = CodeReaderAgent(self.config, self.llm_factory)
        self.plan_executor = PlanExecutor(self.config, self.reader_agent, self.coder_agent, self.llm_factory)
        self.controller = MainController(
            self.config,
            self.llm_factory,
            retrieval_pipeline=None,
            plan_executor=self.plan_executor,
        )
        self.embedder = None

    # ------------------------------------------------------------------
    # per-user AppConfig：临时覆盖路径，构造独立的 backend
    # ------------------------------------------------------------------
    def make_user_backend(self, paths: UserPathStore) -> "UserBackend":
        cfg = AppConfig(
            controller_model=self.config.controller_model,
            reader_model=self.config.reader_model,
            coder_model=self.config.coder_model,
            papers_dir=paths.pdf_dir,
            code_dir=paths.code_dir,
            parsed_pdf_dir=paths.parsed_dir,
            output_dir=str(Path(paths.detail_md_dir).parent),
            retrieval_dir=self.config.retrieval_dir,
            max_abstract_length=self.config.max_abstract_length,
            similarity_threshold=self.config.similarity_threshold,
            llm_temperature=self.config.llm_temperature,
            llm_max_tokens=self.config.llm_max_tokens,
            qdrant_url=self.config.qdrant_url,
            embedding_model=self.config.embedding_model,
            langsmith_project=self.config.langsmith_project,
        )
        return UserBackend(cfg, self, paths)

    # ------------------------------------------------------------------
    # embedder / qdrant 懒加载
    # ------------------------------------------------------------------
    def ensure_embedder(self) -> Embedder:
        if self.embedder is None:
            self.embedder = get_embedder(self.config.embedding_model)
        return self.embedder


class UserBackend:
    """绑定到当前用户的 backend（隔离路径）。"""

    def __init__(self, cfg: AppConfig, parent: Backend, paths: UserPathStore) -> None:
        self.cfg = cfg
        self.parent = parent
        self.paths = paths
        # 用户级 LLM 工厂
        from core.llm_client import LLMClientFactory
        self.llm_factory = LLMClientFactory(cfg)

        # 用户级 reader / coder
        self.reader = ReaderAgent(cfg, self.llm_factory)
        self.coder = CodeReaderAgent(cfg, self.llm_factory)
        self.plan_executor = PlanExecutor(cfg, self.reader, self.coder, self.llm_factory)
        self.controller = MainController(
            cfg, self.llm_factory,
            retrieval_pipeline=None,
            plan_executor=self.plan_executor,
        )

        # 用户级 registry + retrieval
        self.registry = PaperRegistry(
            parsed_pdf_dir=Path(cfg.parsed_pdf_dir),
            knowledge_base_path=cfg.layer3_path(),
        )
        self._retrieval_pipeline: Optional[RetrievalPipeline] = None

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def ensure_retrieval(self) -> RetrievalPipeline:
        if self._retrieval_pipeline is None:
            self._retrieval_pipeline = RetrievalPipeline(
                embedder=self.parent.ensure_embedder(),
                store=self.parent.store,
                registry=self.registry,
                model_key="multi",
            )
            self.controller.retrieval_pipeline = self._retrieval_pipeline
        return self._retrieval_pipeline

    # ------------------------------------------------------------------
    # 文献列表 / 详情
    # ------------------------------------------------------------------
    def list_papers(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        # 优先 knowledge_base.json
        kb_path = self.cfg.layer3_path()
        if kb_path and kb_path.exists():
            try:
                kb = json.loads(kb_path.read_text(encoding="utf-8"))
            except Exception:
                kb = {}
        else:
            kb = {}
        # 兜底：扫 pdf 目录
        pdf_dir = Path(self.cfg.papers_dir)
        seen = set()
        for p in sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []:
            stem = p.stem
            seen.add(stem)
            meta = kb.get(f"{stem}.pdf", {})
            items.append({
                "filename": f"{stem}.pdf",
                "title": meta.get("title") or stem,
                "authors": meta.get("authors") or [],
                "subfields": meta.get("subfields") or [],
                "has_md": bool(meta.get("md_path") and Path(meta["md_path"]).exists()),
                "is_open_source": bool(meta.get("is_open_source")),
                "github_url": meta.get("github_url") or "",
            })
        # 还存在的 KB 条目但 PDF 已被删的也列出
        for fname, meta in kb.items():
            if fname == "paper_count":
                continue
            stem = fname[:-4] if fname.endswith(".pdf") else fname
            if stem in seen:
                continue
            items.append({
                "filename": fname,
                "title": meta.get("title") or stem,
                "authors": meta.get("authors") or [],
                "subfields": meta.get("subfields") or [],
                "has_md": bool(meta.get("md_path") and Path(meta["md_path"]).exists()),
                "is_open_source": bool(meta.get("is_open_source")),
                "github_url": meta.get("github_url") or "",
            })
        return items

    def paper_detail(self, filename: str) -> Optional[Dict[str, Any]]:
        kb_path = self.cfg.layer3_path()
        if not kb_path or not kb_path.exists():
            return None
        try:
            kb = json.loads(kb_path.read_text(encoding="utf-8"))
            entry = kb.get(filename)
        except Exception:
            return None
        if not entry:
            return None
        out = dict(entry)
        out["filename"] = filename
        return out

    # ------------------------------------------------------------------
    # 上传 PDF
    # ------------------------------------------------------------------
    def upload_pdf(self, file_storage, filename: Optional[str] = None) -> Dict[str, Any]:
        """保存上传的 PDF 到用户 pdf_dir。

        file_storage: werkzeug FileStorage。
        """
        from werkzeug.utils import secure_filename

        if not file_storage or not file_storage.filename:
            return {"ok": False, "message": "未选择文件"}

        original = file_storage.filename
        safe = secure_filename(original)
        if not safe.lower().endswith(".pdf"):
            return {"ok": False, "message": "仅支持 .pdf 文件"}

        # 防止重名覆盖
        pdf_dir = Path(self.cfg.papers_dir)
        pdf_dir.mkdir(parents=True, exist_ok=True)
        target = pdf_dir / safe
        if target.exists():
            stem = target.stem
            suffix = target.suffix
            i = 1
            while True:
                candidate = pdf_dir / f"{stem}_{i}{suffix}"
                if not candidate.exists():
                    target = candidate
                    break
                i += 1

        file_storage.save(str(target))
        size = target.stat().st_size
        return {
            "ok": True,
            "filename": target.name,
            "path": str(target),
            "size": size,
            "message": f"已保存到 {target}",
        }

    # ------------------------------------------------------------------
    # 扫描 / 解析 / 拉代码
    # ------------------------------------------------------------------
    def scan_layer3(self, rescan_all: bool = False, progress_cb=None) -> Dict[str, Any]:
        """复用 my_literature/file_system.build_layer3 的思想。

        为简单起见，这里用 reader LLM 直接抽取元数据；progress_cb
        用于前端进度条。
        """
        from agents.reader_agent import ReaderAgent

        pdf_dir = Path(self.cfg.papers_dir)
        if not pdf_dir.exists():
            return {"ok": False, "message": f"PDF 目录不存在：{pdf_dir}", "new_count": 0}

        pdfs = sorted(pdf_dir.glob("*.pdf"))
        kb_path = self.cfg.layer3_path()
        kb_path.parent.mkdir(parents=True, exist_ok=True)
        if kb_path.exists():
            try:
                kb = json.loads(kb_path.read_text(encoding="utf-8"))
            except Exception:
                kb = {}
        else:
            kb = {}

        new_count = 0
        errors: List[str] = []
        total = len(pdfs)
        llm = self.llm_factory.controller()
        from langchain_core.messages import HumanMessage, SystemMessage

        prompt = """从以下论文 PDF 提取信息，输出严格 JSON：
{
    "title": "...",
    "abstract": "...",
    "authors": ["..."],
    "keywords": ["..."],
    "subfields": ["..."],
    "method_summary": "300 字中文方法概述",
    "performance_summary": "100 字性能指标",
    "is_open_source": true|false,
    "github_url": "https://github.com/..."
}
"""
        for i, pdf in enumerate(pdfs, 1):
            fname = pdf.name
            if fname in kb and not rescan_all:
                continue
            if progress_cb:
                progress_cb(i, total, f"扫描 {fname[:30]}")
            try:
                import fitz
                doc = fitz.open(str(pdf))
                text = "\n".join(p.get_text() for p in doc)
                doc.close()
                if len(text) > 12000:
                    text = text[:12000]
            except Exception as e:
                errors.append(f"读 {fname} 失败: {e}")
                continue

            try:
                resp = llm.invoke([
                    SystemMessage(content=prompt),
                    HumanMessage(content=text),
                ])
                txt = resp.content
                m = re.search(r"\{[\s\S]*\}", txt)
                if m:
                    meta = json.loads(m.group(0))
                else:
                    meta = {}
                github_url = (meta.get("github_url") or "").strip()
                github_url = re.sub(r"[.,;)\]]+$", "", github_url)
                kb[fname] = {
                    "title": meta.get("title") or fname[:-4],
                    "abstract": meta.get("abstract") or "",
                    "authors": meta.get("authors") or [],
                    "keywords": meta.get("keywords") or [],
                    "subfields": meta.get("subfields") or [],
                    "method_summary": meta.get("method_summary") or "",
                    "performance_summary": meta.get("performance_summary") or "",
                    "paper_path": str(pdf),
                    "md_path": "",
                    "has_md": False,
                    "is_open_source": bool(meta.get("is_open_source")),
                    "github_url": github_url,
                    "code_path": "",
                }
                new_count += 1
            except Exception as e:
                errors.append(f"LLM 处理 {fname} 失败: {e}")

        kb["paper_count"] = sum(1 for k in kb if k != "paper_count")
        kb_path.write_text(json.dumps(kb, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "new_count": new_count, "total": total, "errors": errors}

    def parse_paper(self, filename: str) -> Dict[str, Any]:
        """调 Reader Agent 生成 _detail.md（异步任务风格）。"""
        kb = self.paper_detail(filename)
        if not kb:
            # 兜底：从 pdf 路径直接构造
            pdf_path = Path(self.cfg.papers_dir) / filename
            if not pdf_path.exists():
                return {"ok": False, "message": f"找不到 {filename}"}
            kb = {
                "filename": filename,
                "paper_stem": filename[:-4] if filename.endswith(".pdf") else filename,
                "title": filename[:-4],
                "paper_path": str(pdf_path),
                "md_path": str(Path(self.cfg.parsed_pdf_dir) / (filename[:-4] if filename.endswith(".pdf") else filename) / "extracted.md"),
                "is_open_source": False,
            }

        try:
            res = self.reader.read(kb, "请详细分析这篇论文的主要方法以及与 baseline 的对比")
            # 更新第三层
            kb_path = self.cfg.layer3_path()
            if kb_path and kb_path.exists():
                try:
                    data = json.loads(kb_path.read_text(encoding="utf-8"))
                    data.setdefault(filename, {})
                    data[filename]["md_path"] = res.md_path
                    data[filename]["has_md"] = True
                    data[filename]["method_summary"] = res.method_section[:1000] if res.method_section else ""
                    kb_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                except Exception:
                    pass
            return {"ok": True, "md_path": res.md_path, "used_existing": res.used_existing_md}
        except Exception as e:
            logger.exception("[backend.parse_paper] 失败")
            return {"ok": False, "message": str(e)}

    # ------------------------------------------------------------------
    # 第一层：PDF → extracted.md + images/
    # ------------------------------------------------------------------
    def parse_layer1(
        self,
        filename: str = "",
        force: bool = False,
        backend: Optional[str] = None,
        progress_cb=None,
    ) -> Dict[str, Any]:
        """第一层解析：把 PDF 拆成 extracted.md + images/。

        Args:
            filename: 指定单篇；空字符串 = 解析 pdf_dir 下所有 PDF
            force: True 时覆盖已有 extracted.md
            backend: "auto" | "local" | "mineru"（默认从 cfg.pdf_parser_backend 取）
            progress_cb: (cur, total, msg) → 回调
        """
        from retrieval.pdf_parser import (
            Backend,
            parse_directory,
            parse_pdf,
        )

        pdf_dir = Path(self.cfg.papers_dir)
        parsed_root = Path(self.cfg.parsed_pdf_dir)
        if backend is None:
            backend = getattr(self.cfg, "pdf_parser_backend", Backend.AUTO)

        mineru_key = self.cfg.resolve_mineru_api_key()

        if filename:
            pdf = pdf_dir / filename
            if not pdf.exists():
                return {"ok": False, "message": f"PDF 不存在：{pdf}"}
            r = parse_pdf(
                pdf, parsed_root,
                backend=backend,
                mineru_api_key=mineru_key,
                mineru_language=getattr(self.cfg, "mineru_language", "en"),
                mineru_model_version=getattr(self.cfg, "mineru_model_version", "pipeline"),
                mineru_enable_formula=getattr(self.cfg, "mineru_enable_formula", True),
                mineru_enable_table=getattr(self.cfg, "mineru_enable_table", True),
                force=force,
                progress_cb=lambda cur, tot, msg: progress_cb and progress_cb(cur, tot, msg),
            )
            if r.error:
                return {
                    "ok": False,
                    "message": r.error,
                    "stem": r.stem,
                    "backend": r.backend,
                }
            return {
                "ok": True,
                "stem": r.stem,
                "backend": r.backend,
                "md_path": r.md_path,
                "full_md_path": r.full_md_path,
                "images_dir": r.images_dir,
                "image_count": r.image_count,
                "page_count": r.page_count,
                "char_count": r.char_count,
                "content_list_path": r.content_list_path,
                "layout_path": r.layout_path,
                "elapsed_seconds": r.elapsed_seconds,
                "skipped": r.skipped,
                "message": (
                    f"已跳过 {r.stem}（已解析过）" if r.skipped
                    else f"[{r.backend}] {r.stem}: {r.page_count} 页, {r.image_count} 张图, {r.char_count} 字符, 用时 {r.elapsed_seconds:.1f}s"
                ),
            }

        # 批量
        batch = parse_directory(
            pdf_dir, parsed_root,
            backend=backend,
            mineru_api_key=mineru_key,
            mineru_language=getattr(self.cfg, "mineru_language", "en"),
            force=force,
            progress_cb=lambda cur, tot, msg: progress_cb and progress_cb(cur, tot, msg),
        )
        return {
            "ok": True,
            "backend": batch.backend,
            "total": batch.total,
            "new_count": batch.new_count,
            "skipped_count": batch.skipped_count,
            "error_count": batch.error_count,
            "errors": batch.errors,
            "message": (
                f"[{batch.backend}] 共 {batch.total} 篇：新增 {batch.new_count}，"
                f"跳过 {batch.skipped_count}，失败 {batch.error_count}"
            ),
            "results": [r.to_dict() for r in batch.results],
        }

    def layer1_status(self) -> Dict[str, Any]:
        """统计第一层 / 第二层 / 第三层的覆盖情况，供前端展示。"""
        pdf_dir = Path(self.cfg.papers_dir)
        parsed_root = Path(self.cfg.parsed_pdf_dir)
        md_dir = Path(self.paths.detail_md_dir)

        pdfs = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
        parsed = [p.name for p in parsed_root.iterdir() if p.is_dir()] if parsed_root.exists() else []
        details = sorted(md_dir.glob("*_detail.md")) if md_dir.exists() else []

        # KB 第三层
        kb: Dict[str, Any] = {}
        kb_path = self.cfg.layer3_path()
        if kb_path and kb_path.exists():
            try:
                kb = json.loads(kb_path.read_text(encoding="utf-8"))
            except Exception:
                kb = {}

        mineru_key = self.cfg.resolve_mineru_api_key()
        cfg_backend = getattr(self.cfg, "pdf_parser_backend", "auto")

        return {
            "layer1_pdfs": len(pdfs),
            "layer1_parsed_dirs": len(parsed),
            "layer2_detail_mds": len(details),
            "layer3_kb_entries": sum(1 for k in kb if k != "paper_count"),
            "pdf_dir": str(pdf_dir),
            "parsed_dir": str(parsed_root),
            "md_dir": str(md_dir),
            "parser_backend": cfg_backend,
            "parser_backend_effective": "mineru" if (cfg_backend in ("auto", "mineru") and mineru_key) else "local",
            "mineru_key_present": bool(mineru_key),
            "mineru_language": getattr(self.cfg, "mineru_language", "en"),
        }

    def pull_code(self, filename: str) -> Dict[str, Any]:
        """git clone 开源代码到用户的 code_dir。"""
        kb = self.paper_detail(filename)
        if not kb:
            return {"ok": False, "message": f"找不到 {filename}"}
        if not kb.get("is_open_source") or not kb.get("github_url"):
            return {"ok": False, "message": "该文献没有开源链接"}
        url = kb["github_url"].strip()
        repo_name = url.rstrip("/").split("/")[-1]
        if repo_name.endswith(".git"):
            repo_name = repo_name[:-4]
        code_dir = Path(self.cfg.code_dir)
        code_dir.mkdir(parents=True, exist_ok=True)
        project_dir = code_dir / repo_name
        if project_dir.exists() and any(project_dir.iterdir()):
            return {"ok": True, "code_path": str(project_dir), "message": "已存在，跳过"}
        project_dir.mkdir(parents=True, exist_ok=True)
        try:
            r = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(project_dir)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if r.returncode != 0:
                shutil.rmtree(project_dir, ignore_errors=True)
                return {"ok": False, "message": f"git clone 失败：{r.stderr.strip()[:200]}"}
        except subprocess.TimeoutExpired:
            shutil.rmtree(project_dir, ignore_errors=True)
            return {"ok": False, "message": "git clone 超时（180s）"}
        # 更新 KB
        kb_path = self.cfg.layer3_path()
        if kb_path and kb_path.exists():
            try:
                data = json.loads(kb_path.read_text(encoding="utf-8"))
                data.setdefault(filename, {})
                data[filename]["code_path"] = str(project_dir)
                data[filename]["is_open_source"] = True
                kb_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass
        return {"ok": True, "code_path": str(project_dir), "message": "已克隆"}

    # ------------------------------------------------------------------
    # 问答主入口
    # ------------------------------------------------------------------
    def ask(
        self,
        user_input: str,
        target_filenames: Optional[List[str]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        clarifications: Optional[Dict[str, Any]] = None,
        selected_messages: Optional[List[Dict[str, str]]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_summary: Optional[str] = None,
    ) -> AgentState:
        """跑主控 Agent。target_filenames = 前端"已选中"的论文。

        M1.b/c 新增参数：
            - selected_messages：DB 加载的最近 N 条历史消息（短期窗口）
            - user_profile：用户画像（M1.c 长记忆）
            - conversation_summary：本会话历史摘要（M1.c）
        """
        selected = []
        if target_filenames:
            for fn in target_filenames:
                d = self.paper_detail(fn)
                if d:
                    d.setdefault("paper_stem", fn[:-4] if fn.endswith(".pdf") else fn)
                    if not d.get("md_path"):
                        stem = d.get("paper_stem")
                        d["md_path"] = str(Path(self.cfg.parsed_pdf_dir) / stem / "extracted.md")
                    selected.append(d)
        # 注入检索流水线（懒加载）
        self.ensure_retrieval()
        return self.controller.run(
            user_input,
            selected_papers=selected,
            clarifications=clarifications,
            selected_messages=selected_messages,
            user_profile=user_profile,
            conversation_summary=conversation_summary,
        )

    # ------------------------------------------------------------------
    # 流式（yield 文本片段）
    # ------------------------------------------------------------------
    def stream_ask(
        self,
        user_input: str,
        target_filenames: Optional[List[str]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """yield {type, data} dict。"""
        state = self.ask(user_input, target_filenames=target_filenames)
        yield {"type": "decision", "data": {
            "intent": state.get("intent"),
            "confidence": state.get("intent_confidence"),
            "reason": state.get("intent_reason"),
        }}
        text = state.get("final_response") or ""
        step = 24
        for i in range(0, len(text), step):
            yield {"type": "delta", "data": text[i:i+step]}
            time.sleep(0.02)
        yield {"type": "retrieval_results", "data": state.get("retrieval_results") or []}
        yield {"type": "plan", "data": state.get("plan") or []}
        yield {"type": "done", "data": None}


# ---------------------------------------------------------------------------
# Job helpers（scan/parse/pull 用，简单同步任务返回结果）
# ---------------------------------------------------------------------------
def run_job(name: str, fn, *, supports_progress: bool = False) -> str:
    """同步跑一个任务，前端用轮询拿结果。

    Args:
        supports_progress: True 时若 fn 接受 ``progress_cb`` 关键字参数，则把
            ``progress_cb=lambda cur, total, msg: _update_job(...)`` 注入；
            前端通过 ``GET /papers/api/job/<id>`` 拿到 ``progress`` 字段。
    """
    job_id = _new_job(name)

    def _cb(cur, total, msg):
        # 进度百分比（0~100），保留 message 字段
        try:
            pct = int((cur / total) * 100) if total else 0
        except Exception:
            pct = 0
        _update_job(job_id, progress=pct, message=msg or "", status="running")

    def _run():
        try:
            if supports_progress:
                try:
                    result = fn(progress_cb=_cb)
                except TypeError:
                    # fn 不接受 progress_cb，退回到无参
                    result = fn()
            else:
                result = fn()
            _update_job(job_id, status="done", progress=100, message="完成", result=result)
        except Exception as e:
            logger.exception(f"[job:{job_id}] {name} 失败")
            _update_job(job_id, status="failed", message=str(e), error=str(e))

    threading.Thread(target=_run, daemon=True).start()
    return job_id


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    return _get_job(job_id)


def list_jobs() -> List[Dict[str, Any]]:
    with _JOBS_LOCK:
        return [dict(j) for j in _JOBS.values()]
