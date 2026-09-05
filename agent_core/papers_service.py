# -*- coding: utf-8 -*-
"""
agent_core.papers_service —— 文献页数据服务
=========================================================
提供 list / detail / layer_status 等只读查询；所有写操作都走
``ingest_service``。这里只做「读 + 标准化」层。

设计：
  - 不再使用 ``web/backend.py`` 的 OLD UserBackend（per-user 路径隔离）
  - 全部走共享库：``cfg.pdf_dir`` + ``cfg.l3_dir``
  - layer3 JSON 是中文键（标题/作者/...），这里统一翻译成英文键返回
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from config_loader import load_config

log = logging.getLogger("papers_service")


# ============================================================
# 1. cfg + 数据路径
# ============================================================
_CFG = None


def get_cfg():
    global _CFG
    if _CFG is None:
        _CFG = load_config()
    return _CFG


def _load_layer3_json(l3_path: Path) -> dict:
    if not l3_path.exists():
        return {}
    try:
        data = json.loads(l3_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _normalize_author(a: str) -> str:
    """作者名清洗（去首尾空白）。"""
    if not a:
        return ""
    return str(a).strip()


def _stem_to_filename(stem: str) -> str:
    return f"{stem}.pdf"


def _is_safe_filename(name: str) -> bool:
    """防路径穿越：仅允许字母/数字/中文/_/-/. ( )"""
    return bool(name) and bool(re.match(r"^[\w\-\. ()一-鿿]+\.pdf$", name, re.UNICODE))


def _extract_pdf_text(pdf_path: Path, max_chars: int = 4000) -> str:
    """兜底抽 PDF 文本（PyMuPDF），给前端预览。"""
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        text = "\n".join(p.get_text() for p in doc)
        doc.close()
        if len(text) > max_chars:
            text = text[:max_chars]
        return text
    except Exception:
        return ""


# ============================================================
# 2. 标准化 layer3 条目 → 前端期待的结构
# ============================================================
def normalize_layer3_entry(
    stem: str,
    entry: dict,
    *,
    pdf_dir: Path,
    extracted_dir: Path,
    code_dir: Path,
) -> Dict[str, Any]:
    """把 layer3 JSON 单条目标准化，给前端 /qa 路由用。

    输入（中文键）:
        标题 / 作者 / 摘要 / 关键词 / 细分领域 /
        论文主要方法 / 性能指标总结 / 章节数 /
        Qdrant_collection / 原始文献路径 / RAG_chunks /
        是否开源 / 开源链接 / scanned_at / extracted_at

    输出（英文键，给前端）:
        filename / paper_id / title / authors / abstract / keywords /
        subfields / method_summary / performance_summary / section_count /
        qdrant_collection / paper_path / has_md / md_path /
        is_open_source / github_url / code_path /
        extracted_at / scanned_at / rag_chunks
    """
    pdf_path = pdf_dir / _stem_to_filename(stem)
    md_path = extracted_dir / stem / "full.md"
    full_md_exists = md_path.exists()

    # 作者：list 化
    raw_authors = entry.get("作者") or []
    if isinstance(raw_authors, str):
        # 兼容旧格式（逗号分隔）
        authors = [a.strip() for a in re.split(r"[,，;；]", raw_authors) if a.strip()]
    elif isinstance(raw_authors, list):
        authors = [_normalize_author(a) for a in raw_authors if a]
    else:
        authors = []

    # 关键词
    raw_kw = entry.get("关键词") or []
    if isinstance(raw_kw, str):
        keywords = [k.strip() for k in re.split(r"[,，;；]", raw_kw) if k.strip()]
    elif isinstance(raw_kw, list):
        keywords = [k.strip() for k in raw_kw if k]
    else:
        keywords = []

    # 细分领域
    raw_sub = entry.get("细分领域") or []
    if isinstance(raw_sub, str):
        subfields = [s.strip() for s in re.split(r"[,，;；]", raw_sub) if s.strip()]
    elif isinstance(raw_sub, list):
        subfields = [s.strip() for s in raw_sub if s]
    else:
        subfields = []

    is_open = bool(entry.get("是否开源"))
    github_url = entry.get("开源链接") or ""

    # code_dir 探测：扫一下 code_dir 下匹配的子目录
    code_path = ""
    if github_url:
        # 兜底：直接用 URL 最后一段作 repo name
        repo = github_url.rstrip("/").split("/")[-1]
        if repo.endswith(".git"):
            repo = repo[:-4]
        candidate = code_dir / repo
        if candidate.exists() and any(candidate.iterdir()):
            code_path = str(candidate)

    # paper_path 兜底：
    # 1. 优先用 KB 中存的 原始文献路径
    # 2. 若旧路径失效（不存在）→ fallback 到 cfg.pdf_dir/<stem>.pdf
    # 3. 若 cfg.pdf_dir/<stem>.pdf 也找不到 → 留空字符串
    raw_paper_path = entry.get("原始文献路径") or ""
    if raw_paper_path and Path(raw_paper_path).exists():
        paper_path = raw_paper_path
    else:
        fallback_path = pdf_dir / _stem_to_filename(stem)
        paper_path = str(fallback_path.resolve()) if fallback_path.exists() else (raw_paper_path or "")

    return {
        "filename": _stem_to_filename(stem),
        "paper_id": stem,
        "title": entry.get("标题") or stem,
        "authors": authors,
        "abstract": entry.get("摘要") or "",
        "keywords": keywords,
        "subfields": subfields,
        "method_summary": entry.get("论文主要方法") or "",
        "performance_summary": entry.get("性能指标总结") or "",
        "section_count": entry.get("章节数") or 0,
        "qdrant_collection": entry.get("Qdrant_collection") or f"agent_graph_{stem.lower()}",
        "paper_path": paper_path,
        "pdf_exists": pdf_path.exists(),
        "has_md": full_md_exists,
        "md_path": str(md_path) if full_md_exists else "",
        "is_open_source": is_open,
        "github_url": github_url,
        "code_path": code_path,
        "extracted_at": entry.get("extracted_at") or "",
        "scanned_at": entry.get("scanned_at") or "",
        "rag_chunks": entry.get("RAG_chunks") or 0,
        "method_detail_md_path": entry.get("详细方法解释路径") or "",
        "has_method_detail": bool(entry.get("是否已有详细解释md")) or bool(
            entry.get("详细方法解释路径")
        ),
    }


# ============================================================
# 3. 文献列表 / 详情 / 状态
# ============================================================
def list_papers(*, q: str = "") -> List[Dict[str, Any]]:
    """返回标准化后的文献列表（按 ``q`` 模糊过滤标题/作者/细分领域）。

    来自 ``shared_pdf/`` 扫描 ∪ layer3 JSON 索引。
    """
    cfg = get_cfg()
    pdf_dir = cfg.pdf_dir
    l3_path = cfg.l3_dir
    kb = _load_layer3_json(l3_path)

    # 收集所有 stem（pdf 文件 ∪ kb 条目），按 lower 去重（兼容 KB 中
    # 历史遗留的大小写并存条目如 'ContextGS' / 'contextgs'）
    stems: List[str] = []
    seen: set[str] = set()
    if pdf_dir.exists():
        for p in sorted(pdf_dir.glob("*.pdf")):
            key = p.stem.lower()
            if key not in seen:
                stems.append(p.stem)
                seen.add(key)
    for k in kb:
        if k == "文献数量":
            continue
        stem = k[:-4] if k.endswith(".pdf") else k
        key = stem.lower()
        if key not in seen:
            stems.append(stem)
            seen.add(key)

    items: List[Dict[str, Any]] = []
    for stem in stems:
        # 取 KB 条目时优先小写（Qdrant_collection 也用小写），保留原大小写显示
        entry = (
            kb.get(stem.lower())
            or kb.get(stem)
            or kb.get(_stem_to_filename(stem))
            or kb.get(_stem_to_filename(stem.lower()))
            or {}
        )
        normalized = normalize_layer3_entry(
            stem,
            entry,
            pdf_dir=pdf_dir,
            extracted_dir=cfg.extracted_dir,
            code_dir=cfg.l2_dir,
        )
        items.append(normalized)

    # 按 title 排序
    items.sort(key=lambda x: (x.get("title") or "").lower())

    if q:
        ql = q.strip().lower()
        items = [
            p
            for p in items
            if ql in (p.get("title") or "").lower()
            or ql in " ".join(p.get("authors") or []).lower()
            or ql in " ".join(p.get("subfields") or []).lower()
        ]

    return items


def paper_detail(filename: str) -> Optional[Dict[str, Any]]:
    """单篇详情（标准化 + 额外加 ``md_content`` 预览）。"""
    if not _is_safe_filename(filename):
        return None
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename
    cfg = get_cfg()
    l3_path = cfg.l3_dir
    kb = _load_layer3_json(l3_path)
    entry = kb.get(stem) or kb.get(filename) or {}
    normalized = normalize_layer3_entry(
        stem,
        entry,
        pdf_dir=cfg.pdf_dir,
        extracted_dir=cfg.extracted_dir,
        code_dir=cfg.l2_dir,
    )
    if not normalized.get("pdf_exists") and not entry:
        return None

    # 附带 md_content 给前端预览
    md_path = normalized.get("md_path")
    if md_path and Path(md_path).exists():
        try:
            content = Path(md_path).read_text(encoding="utf-8")
            normalized["md_content"] = content[:6000]
            normalized["md_content_truncated"] = len(content) > 6000
        except Exception:
            pass

    # 兜底：从 PDF 抽摘要（前 4k 字）
    if not normalized.get("abstract"):
        pdf_path = Path(normalized.get("paper_path") or "")
        if pdf_path.exists():
            normalized["abstract"] = _extract_pdf_text(pdf_path, max_chars=4000)

    return normalized


def layer_status() -> Dict[str, Any]:
    """L1 / L2 / L3 覆盖统计。"""
    cfg = get_cfg()
    pdf_dir = cfg.pdf_dir
    extracted_dir = cfg.extracted_dir
    l2_dir = cfg.l2_dir
    l3_path = cfg.l3_dir

    pdfs = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    parsed_dirs = (
        [d for d in extracted_dir.iterdir() if d.is_dir()] if extracted_dir.exists() else []
    )
    md_files = sorted(extracted_dir.glob("*/full.md")) if extracted_dir.exists() else []
    detail_mds = sorted(l2_dir.glob("**/*_detail.md")) if l2_dir.exists() else []
    kb = _load_layer3_json(l3_path)
    layer3_count = sum(1 for k in kb if k not in ("文献数量", "paper_count"))

    return {
        "layer1_pdfs": len(pdfs),
        "layer1_parsed_dirs": len(parsed_dirs),
        "layer1_full_mds": len(md_files),
        "layer2_detail_mds": len(detail_mds),
        "layer3_kb_entries": layer3_count,
        "pdf_dir": str(pdf_dir),
        "parsed_dir": str(extracted_dir),
        "l2_dir": str(l2_dir),
        "l3_dir": str(l3_path),
        "parser_backend": "auto",
        "parser_backend_effective": "mineru" if __import__("os").environ.get("MINERU_API_KEY") else "local",
        "mineru_key_present": bool(__import__("os").environ.get("MINERU_API_KEY")),
        "mineru_language": __import__("os").environ.get("MINERU_LANGUAGE", "en"),
    }


# ============================================================
# 4. pull_code：git clone 到 cfg.l2_dir/code/
# ============================================================
def pull_code(filename: str) -> Dict[str, Any]:
    """git clone 开源代码到 ``cfg.l2_dir / code / <repo>``。"""
    detail = paper_detail(filename)
    if not detail:
        return {"ok": False, "message": f"找不到文献：{filename}"}
    if not detail.get("is_open_source") or not detail.get("github_url"):
        return {"ok": False, "message": "该文献没有开源链接"}

    cfg = get_cfg()
    url = detail["github_url"].strip()
    repo = url.rstrip("/").split("/")[-1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    code_root = cfg.l2_dir / "code"
    code_root.mkdir(parents=True, exist_ok=True)
    target = code_root / repo
    if target.exists() and any(target.iterdir()):
        return {
            "ok": True,
            "code_path": str(target),
            "message": f"已存在：{repo}（跳过）",
            "skipped": True,
        }
    target.mkdir(parents=True, exist_ok=True)

    try:
        r = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(target)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r.returncode != 0:
            shutil.rmtree(target, ignore_errors=True)
            return {"ok": False, "message": f"git clone 失败：{r.stderr.strip()[:200]}"}
    except subprocess.TimeoutExpired:
        shutil.rmtree(target, ignore_errors=True)
        return {"ok": False, "message": "git clone 超时（180s）"}
    except Exception as e:
        shutil.rmtree(target, ignore_errors=True)
        return {"ok": False, "message": f"git clone 异常：{type(e).__name__}: {e}"}

    return {"ok": True, "code_path": str(target), "message": f"已克隆：{repo}"}


# ============================================================
# 5. 上传 PDF（admin only —— 在 web 层用 @admin_required 守）
# ============================================================
def save_uploaded_pdf(file_storage) -> Dict[str, Any]:
    """保存上传的 PDF 到 ``cfg.pdf_dir``。

    去重规则（Phase 8）：
      1. 若目标文件名 == 已存在 PDF 的文件名 → 返回 error "file_exists"，提示用户改名
      2. 若目标 stem 已存在于 layer3 KB 且 cfg.pdf_dir/<stem>.pdf 也存在 → 拒绝
         （保护已有 metadata）
      3. 否则 → 保存

    Args:
        file_storage: werkzeug FileStorage

    Returns:
        {"ok": True/False, "filename"?, "path"?, "size"?,
         "message": "...", "error_code"?: "file_exists"|"kb_collision"|"invalid_type"}
    """
    from werkzeug.utils import secure_filename

    if not file_storage or not file_storage.filename:
        return {"ok": False, "message": "未选择文件", "error_code": "invalid_type"}

    original = file_storage.filename
    safe = secure_filename(original)
    if not safe.lower().endswith(".pdf"):
        return {"ok": False, "message": "仅支持 .pdf 文件", "error_code": "invalid_type"}

    cfg = get_cfg()
    pdf_dir = cfg.pdf_dir
    pdf_dir.mkdir(parents=True, exist_ok=True)
    target = pdf_dir / safe
    stem = target.stem.lower()

    # 1) 同名 PDF 已存在 → 拒绝（强制用户改名）
    if target.exists():
        return {
            "ok": False,
            "message": (
                f"已存在同名文件 {target.name}，请重命名后再上传。"
                f"（如需替换，请先在「文献」列表删除，或用 admin 手动覆盖）"
            ),
            "error_code": "file_exists",
            "existing_path": str(target),
        }

    # 2) 同 stem 已存在于 layer3 KB 且 cfg.pdf_dir/<stem>.pdf 也在 → 拒绝
    l3_path = cfg.l3_dir
    if l3_path.exists():
        try:
            kb = json.loads(l3_path.read_text(encoding="utf-8"))
            if stem in kb or f"{stem}.pdf" in kb:
                pdf_in_new = (pdf_dir / f"{stem}.pdf").exists()
                if pdf_in_new:
                    return {
                        "ok": False,
                        "message": (
                            f"stem '{stem}' 已存在于 layer3 KB 且 {pdf_dir}/{stem}.pdf 也在。"
                            f"请重命名 PDF（如 {stem}_v2.pdf）或先在「文献」列表删除旧条目。"
                        ),
                        "error_code": "kb_collision",
                        "existing_stem": stem,
                    }
                # 否则：layer3 有孤儿条目（继承自旧工程，PDF 不在新目录）
                # → 允许上传；upload_pdf_with_kb 会重写 原始文献路径
        except Exception:
            pass

    file_storage.save(str(target))
    size = target.stat().st_size
    return {
        "ok": True,
        "filename": target.name,
        "path": str(target),
        "size": size,
        "message": f"已保存到 {target.name}",
        "new_stem": target.stem.lower(),
    }


def upsert_layer3_for_upload(pdf_path: Path) -> Dict[str, Any]:
    """上传 PDF 成功后立即 upsert 一条最简 layer3 条目（仅原始文献路径 + scanned_at）。

    完整的 metadata（标题/作者/摘要/method/perf）由后续「扫描新文献」或
    `repair_layer3.py --stem <stem>` 异步补全。

    Args:
        pdf_path: cfg.pdf_dir/<stem>.pdf 的绝对路径

    Returns:
        {"ok": True, "stem": ..., "action": "created"|"updated"}
    """
    cfg = get_cfg()
    l3_path = cfg.l3_dir
    stem = pdf_path.stem.lower()

    if l3_path.exists():
        try:
            kb = json.loads(l3_path.read_text(encoding="utf-8"))
        except Exception:
            kb = {}
    else:
        kb = {}

    now = time.strftime("%Y-%m-%d %H:%M:%S")
    old = kb.get(stem) or {}
    is_new = stem not in kb

    # 保留旧字段（特别是 Qdrant_collection / RAG_chunks / 已抽取的 method_summary 等）
    new_entry = {
        **old,
        "标题": old.get("标题") or stem,
        "原始文献路径": str(pdf_path.resolve()),
        "Qdrant_collection": old.get("Qdrant_collection") or f"agent_graph_{stem}",
        "scanned_at": now,
    }
    new_entry.setdefault("RAG_chunks", old.get("RAG_chunks") or 0)
    new_entry.setdefault("章节数", old.get("章节数") or 0)
    new_entry.setdefault("是否开源", old.get("是否开源") or False)
    new_entry.setdefault("开源链接", old.get("开源链接") or "")
    new_entry.setdefault("详细方法解释路径", old.get("详细方法解释路径") or None)
    new_entry.setdefault("是否已有详细解释md", old.get("是否已有详细解释md") or False)
    new_entry.setdefault("代码详细路径", old.get("代码详细路径") or None)
    new_entry.setdefault("extracted_at", old.get("extracted_at") or now)

    kb[stem] = new_entry
    kb["文献数量"] = sum(1 for k in kb if k != "文献数量")
    l3_path.parent.mkdir(parents=True, exist_ok=True)
    l3_path.write_text(
        json.dumps(kb, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "stem": stem, "action": "created" if is_new else "updated"}


__all__ = [
    "get_cfg",
    "normalize_layer3_entry",
    "list_papers",
    "paper_detail",
    "layer_status",
    "pull_code",
    "save_uploaded_pdf",
    "upsert_layer3_for_upload",
    "key_data",
]


# ============================================================
# 6. key-data（MinerU content_list.json 抽取）
# ============================================================
def key_data(stem: str) -> Optional[Dict[str, Any]]:
    """从已解析的 ``<stem>/content_list.json`` 抽关键数据。

    Returns None 表示该论文尚未用 MinerU 解析。
    """
    from retrieval.pdf_parser import extract_key_data  # 复用旧实现

    cfg = get_cfg()
    parsed_dir = cfg.extracted_dir
    cl_path = parsed_dir / stem / "content_list.json"
    if not cl_path.exists():
        return None
    data = extract_key_data(cl_path)
    data["stem"] = stem
    data["content_list_path"] = str(cl_path)
    return data


__all__ = [
    "get_cfg",
    "normalize_layer3_entry",
    "list_papers",
    "paper_detail",
    "layer_status",
    "pull_code",
    "save_uploaded_pdf",
    "key_data",
]