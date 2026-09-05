# -*- coding: utf-8 -*-
"""
agent_core.ingest_service —— 入库服务包装层
=========================================================
把 ``incremental_ingest.ingest_pdf`` 与「扫描 layer3 快速通道」封装为可被
Web 后端直接调用的函数。

职责：
  1. ``ingest_pdf_full()``  —— 全量入库（PDF→md → Qdrant → layer3 → KG）
     包裹 ``incremental_ingest.ingest_pdf`` + ``progress_cb`` 适配 + 友好异常。
  2. ``scan_layer3_quick()`` —— 只跑 LLM 抽取 layer3 元数据，不动 Qdrant/KG。
     用于「扫描新文献」按钮（秒级完成 N 篇）。
  3. ``parse_layer1()`` —— 仅做 PDF→markdown + images 抽取（独立管线）。

设计：
  - 模块级单例 cfg（避免每次请求 reload）。
  - 进度回调适配 run_job 的 ``progress_cb(cur, total, msg)`` 协议。
  - 失败阶段返回 ``status='error'`` + 错误信息，绝不抛异常给 Web 层。
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("ingest_service")


# ============================================================
# 0. cfg 单例（避免每次请求 reload）
# ============================================================
_CFG = None


def get_cfg():
    """单例 agent_core/config.json。"""
    global _CFG
    if _CFG is None:
        from config_loader import load_config
        _CFG = load_config()
    return _CFG


# ============================================================
# 1. 全量入库：PDF → markdown → chunks → Qdrant → layer3 → KG
# ============================================================
def ingest_pdf_full(
    pdf_path: str,
    *,
    force: bool = False,
    update_kg: bool = True,
    update_layer3: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """全量入库一篇 PDF。

    Args:
        pdf_path: PDF 绝对路径
        force: 强制重建（默认 False=增量）
        update_kg: 是否同时增量更新 KG entity collection
        update_layer3: 是否增量更新 layer3 JSON
        progress_cb: (cur, total, msg) → 回调；适配 run_job 的协议

    Returns:
        dict 含 ``paper_id / status / steps / errors / stats``。
    """
    if progress_cb is None:
        progress_cb = lambda cur, tot, msg: None  # noqa: E731

    cfg = get_cfg()
    progress_cb(0, 5, f"开始入库 {Path(pdf_path).name}")

    # 延迟 import incremental_ingest（避免顶层触发 torch 依赖）
    try:
        from incremental_ingest import ingest_pdf as _ingest_pdf
    except Exception as e:
        log.exception("[ingest_service] import incremental_ingest 失败")
        return {
            "paper_id": "",
            "status": "error",
            "steps": [],
            "errors": [f"import incremental_ingest 失败: {type(e).__name__}: {e}"],
            "stats": {},
        }

    try:
        result = _ingest_pdf(
            pdf_path,
            cfg,
            force=force,
            update_kg=update_kg,
            update_layer3=update_layer3,
        )
    except Exception as e:
        log.exception("[ingest_service] ingest_pdf 异常")
        progress_cb(5, 5, f"❌ 入库失败: {e}")
        return {
            "paper_id": Path(pdf_path).stem.lower(),
            "status": "error",
            "steps": [],
            "errors": [f"{type(e).__name__}: {str(e)[:200]}"],
            "stats": {},
        }

    # 把 incremental_ingest 的 steps 同步成 progress_cb
    steps = result.get("steps") or []
    if result.get("status") == "ok":
        progress_cb(5, 5, "✅ 入库完成")
    else:
        progress_cb(5, 5, f"❌ 入库失败：{'; '.join(result.get('errors', []))[:120]}")

    return result


def ingest_directory(
    pdf_dir: str | Path,
    *,
    force: bool = False,
    update_kg: bool = True,
    update_layer3: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """批量入库目录下所有 PDF。"""
    if progress_cb is None:
        progress_cb = lambda cur, tot, msg: None  # noqa: E731

    pdf_dir = Path(pdf_dir)
    pdfs = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    total = len(pdfs)
    if total == 0:
        progress_cb(0, 0, f"⚠ 目录无 PDF: {pdf_dir}")
        return {"ok": True, "total": 0, "results": [], "errors": []}

    results = []
    errors = []
    for i, pdf in enumerate(pdfs, 1):
        progress_cb(i - 1, total, f"({i}/{total}) 入库 {pdf.name}")
        r = ingest_pdf_full(
            str(pdf),
            force=force,
            update_kg=update_kg,
            update_layer3=update_layer3,
        )
        results.append({
            "pdf": pdf.name,
            "paper_id": r.get("paper_id"),
            "status": r.get("status"),
            "steps": r.get("steps"),
            "errors": r.get("errors"),
        })
        if r.get("status") != "ok":
            errors.append({"pdf": pdf.name, "errors": r.get("errors")})

    progress_cb(total, total, f"✅ 批量入库完成（{total - len(errors)}/{total} 成功）")
    return {
        "ok": len(errors) == 0,
        "total": total,
        "ok_count": total - len(errors),
        "fail_count": len(errors),
        "results": results,
        "errors": errors,
    }


# ============================================================
# 2. 快速 layer3 扫描（仅写 layer3 JSON，不动 Qdrant / KG / markdown）
# ============================================================
# 与 ``incremental_ingest.ingest_pdf`` 互补 —— 后者要等 L1+RAG+KG，
# 慢但完整；这里只跑 LLM 抽元数据 → 写 layer3_index.json（秒级）。
_QUICK_LAYER3_PROMPT = """从以下论文 PDF 抽取 metadata，输出严格 JSON：
{
    "title": "...",
    "abstract": "...",
    "authors": ["..."],
    "keywords": ["..."],
    "subfields": ["..."],
    "is_open_source": true|false,
    "github_url": "https://github.com/..."  // 没有就 ""
}
"""


def _load_layer3_json(l3_dir_path: Path) -> dict:
    """读 layer3 JSON（兼容 ``dict`` 或顶层有 ``文献数量`` 字段两种结构）。"""
    if not l3_dir_path.exists():
        return {}
    try:
        raw = json.loads(l3_dir_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def _save_layer3_json(l3_dir_path: Path, data: dict) -> None:
    l3_dir_path.parent.mkdir(parents=True, exist_ok=True)
    l3_dir_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def scan_layer3_quick(
    *,
    rescan_all: bool = False,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """快速 layer3 扫描：扫 ``shared_pdf/`` 新出现的 PDF，调 LLM 抽 metadata，写 layer3_index.json。

    Args:
        rescan_all: True 时强制重抽所有论文
        progress_cb: (cur, total, msg) → 回调

    Returns:
        {"ok": True, "new_count": int, "total": int, "errors": [...]}
    """
    if progress_cb is None:
        progress_cb = lambda cur, tot, msg: None  # noqa: E731

    cfg = get_cfg()
    pdf_dir = cfg.pdf_dir
    l3_path = cfg.l3_dir

    if not pdf_dir.exists():
        progress_cb(0, 0, f"⚠ PDF 目录不存在：{pdf_dir}")
        return {"ok": False, "message": f"PDF 目录不存在：{pdf_dir}", "new_count": 0, "total": 0}

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    total = len(pdfs)
    if total == 0:
        progress_cb(0, 0, "⚠ 无 PDF 文件")
        return {"ok": True, "new_count": 0, "total": 0, "errors": []}

    kb = _load_layer3_json(l3_path)
    new_count = 0
    errors: list[str] = []

    # LLM 单例（懒加载）
    llm = None

    for i, pdf in enumerate(pdfs, 1):
        stem = pdf.stem
        progress_cb(i, total, f"({i}/{total}) 扫描 {stem}")
        # 已在 layer3 + 不强扫 → 跳过
        if stem in kb and not rescan_all:
            continue
        try:
            # 抽前 12000 字文本（PyMuPDF 兜底）
            try:
                import fitz
                doc = fitz.open(str(pdf))
                text = "\n".join(p.get_text() for p in doc)
                doc.close()
                if len(text) > 12000:
                    text = text[:12000]
            except Exception as e:
                errors.append(f"读 {pdf.name} 失败: {e}")
                continue
            if not text.strip():
                errors.append(f"{pdf.name}: 文本为空（可能扫描版 PDF）")
                continue
            # 懒加载 LLM
            if llm is None:
                from langchain_openai import ChatOpenAI
                llm = ChatOpenAI(
                    model=cfg.controller_model.model,
                    api_key=cfg.controller_model.api_key,
                    base_url=cfg.controller_model.base_url,
                    temperature=cfg.controller_temperature,
                )
            from langchain_core.messages import HumanMessage, SystemMessage
            resp = llm.invoke([
                SystemMessage(content=_QUICK_LAYER3_PROMPT),
                HumanMessage(content=text),
            ])
            txt = resp.content or ""
            m = re.search(r"\{[\s\S]*\}", txt)
            meta = json.loads(m.group(0)) if m else {}
            github_url = (meta.get("github_url") or "").strip()
            github_url = re.sub(r"[.,;)\]]+$", "", github_url)

            # 写 layer3（保留原有其他字段）
            old = kb.get(stem, {})
            old.update({
                "标题": meta.get("title") or old.get("标题") or stem,
                "作者": meta.get("authors") or old.get("作者") or [],
                "摘要": meta.get("abstract") or old.get("摘要") or "",
                "关键词": meta.get("keywords") or old.get("关键词") or [],
                "细分领域": meta.get("subfields") or old.get("细分领域") or [],
                "是否开源": bool(meta.get("is_open_source")),
                "开源链接": github_url or old.get("开源链接") or "",
                "原始文献路径": str(pdf.resolve()),
                "scanned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            # 如果还没 Qdrant_collection，临时占位
            if not old.get("Qdrant_collection"):
                old["Qdrant_collection"] = f"agent_graph_{stem.lower()}"
            kb[stem] = old
            new_count += 1
        except Exception as e:
            errors.append(f"LLM 处理 {pdf.name} 失败: {type(e).__name__}: {str(e)[:120]}")

    kb["文献数量"] = sum(1 for k in kb if k != "文献数量")
    try:
        _save_layer3_json(l3_path, kb)
    except Exception as e:
        errors.append(f"保存 layer3 失败: {e}")

    progress_cb(total, total, f"✅ 扫描完成（新增/更新 {new_count} 篇）")
    return {
        "ok": True,
        "new_count": new_count,
        "total": total,
        "errors": errors,
        "message": f"新增/更新 {new_count} 篇（共 {total} 篇）",
    }


def rescan_paper_layer3(
    stem: str,
    *,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """重扫单篇 layer3。删 layer3 中旧条目后调用 scan_layer3_quick(rescan_all=True)
    但只对单 stem 写回；为简单实现，调用全 rescan，再过滤（成本低）。

    Returns:
        {"ok": True, "paper_id": stem, "steps": [...]}
    """
    if progress_cb is None:
        progress_cb = lambda cur, tot, msg: None  # noqa: E731

    cfg = get_cfg()
    l3_path = cfg.l3_dir

    # 先删旧条目
    kb = _load_layer3_json(l3_path)
    kb.pop(stem, None)
    try:
        _save_layer3_json(l3_path, kb)
    except Exception:
        pass

    progress_cb(1, 2, f"准备重抽 {stem}")
    # 直接调用 rescan_all 即可（5 篇规模成本可忽略）
    r = scan_layer3_quick(rescan_all=True, progress_cb=lambda c, t, m: progress_cb(c + 1, t + 2, m))
    progress_cb(2, 2, f"✅ 重扫完成")
    return {"ok": True, "paper_id": stem, "steps": r}


# ============================================================
# 3. parse_layer1：仅 PDF → markdown（第一层解析，不写 Qdrant/KG）
# ============================================================
def parse_layer1(
    pdf_path: str,
    *,
    force: bool = False,
    backend: str = "auto",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """第一层解析：把 PDF 拆成 markdown + images/。

    与 ``agent_core.ingest_pdf_full`` 的区别：
      - 不写 Qdrant、不更新 KG、不写 layer3
      - 仅供「解析第一层」按钮做预解析，后续可单独触发 ingest_pdf_full 入向量库

    Args:
        pdf_path: PDF 绝对路径
        force: 覆盖已存在的 markdown
        backend: "auto" | "local" | "mineru"（默认 auto：有 MinerU key 走云端，否则 PyMuPDF）

    Returns:
        {"ok": True, "stem": ..., "backend": ..., "md_path": ..., ...}
    """
    if progress_cb is None:
        progress_cb = lambda cur, tot, msg: None  # noqa: E731

    pdf = Path(pdf_path)
    if not pdf.exists():
        return {"ok": False, "message": f"PDF 不存在：{pdf}"}

    cfg = get_cfg()
    md_dir = cfg.extracted_dir / pdf.stem.lower()
    md_path = md_dir / "full.md"
    images_dir = md_dir / "images"

    # 增量：已存在则跳过
    if md_path.exists() and not force:
        progress_cb(1, 1, f"⚠ {pdf.stem} 已解析过，跳过")
        return {
            "ok": True,
            "stem": pdf.stem.lower(),
            "skipped": True,
            "md_path": str(md_path),
            "message": f"已跳过 {pdf.stem}（已解析过）",
        }

    # 解析后端选择
    actual_backend = backend
    if backend == "auto":
        mineru_key = os.environ.get("MINERU_API_KEY", "").strip()
        actual_backend = "mineru" if mineru_key else "local"

    progress_cb(0, 3, f"开始解析 {pdf.name}（{actual_backend}）")
    try:
        md_dir.mkdir(parents=True, exist_ok=True)
        images_dir.mkdir(parents=True, exist_ok=True)

        if actual_backend == "mineru":
            from pdf_to_md_v2 import pdf_to_md_v2 as _pdf_to_md
            progress_cb(1, 3, "调 MinerU API...")
            _pdf_to_md(
                pdf_path=str(pdf),
                out_md_path=str(md_path),
                images_dir=str(images_dir),
                api_key=os.environ.get("MINERU_API_KEY", ""),
                language=os.environ.get("MINERU_LANGUAGE", "en"),
            )
        else:
            from pdf_text_image_index import extract_pdf_smart
            progress_cb(1, 3, "本地 PyMuPDF 解析...")
            extract_pdf_smart(
                pdf_path=str(pdf),
                out_md=md_path,
                images_dir=images_dir,
            )

        progress_cb(3, 3, f"✅ 解析完成 → {md_path.name}")
        return {
            "ok": True,
            "stem": pdf.stem.lower(),
            "backend": actual_backend,
            "md_path": str(md_path),
            "images_dir": str(images_dir),
            "message": f"[{actual_backend}] {pdf.stem}: 解析完成",
        }
    except Exception as e:
        log.exception("[parse_layer1] 失败")
        progress_cb(3, 3, f"❌ 解析失败：{e}")
        return {
            "ok": False,
            "stem": pdf.stem.lower(),
            "backend": actual_backend,
            "message": f"{type(e).__name__}: {str(e)[:200]}",
        }


# ============================================================
# 4. 全量 GraphRAG 重建（admin only）
# ============================================================
def enqueue_full_kg_rebuild(*, triggered_by: str = "admin") -> dict:
    """把「全量 KG 重建」请求入队（落 ``agent_data/pending_kg.json``）。

    返回 {"ok": True, "queue": ..., "position": ...}。
    真正执行由后台 worker 触发（build_graphrag.main）；前端可以轮询队列状态。
    """
    import os
    queue_path = Path(__file__).resolve().parent.parent / "agent_data" / "pending_kg.json"
    queue_path.parent.mkdir(parents=True, exist_ok=True)

    queue = []
    if queue_path.exists():
        try:
            queue = json.loads(queue_path.read_text(encoding="utf-8"))
        except Exception:
            queue = []
    if not isinstance(queue, list):
        queue = []

    queue.append({
        "ts": time.time(),
        "ts_str": time.strftime("%Y-%m-%d %H:%M:%S"),
        "triggered_by": triggered_by,
        "status": "pending",
    })
    queue_path.write_text(
        json.dumps(queue, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "ok": True,
        "queue_path": str(queue_path),
        "position": len(queue),
        "message": f"已入队（位置 {len(queue)}），等待后台 worker 执行",
    }


def get_kg_queue_status() -> dict:
    """读队列状态。"""
    queue_path = Path(__file__).resolve().parent.parent / "agent_data" / "pending_kg.json"
    if not queue_path.exists():
        return {"ok": True, "queue": [], "pending_count": 0}
    try:
        queue = json.loads(queue_path.read_text(encoding="utf-8"))
    except Exception:
        queue = []
    if not isinstance(queue, list):
        queue = []
    pending = sum(1 for q in queue if q.get("status") == "pending")
    return {"ok": True, "queue": queue, "pending_count": pending}


def run_full_kg_rebuild(*, progress_cb=None) -> dict:
    """真跑全量 KG 重建（调 ``build_graphrag`` 模块的 main 流程）。

    ⚠ 这是重操作（5 篇论文 × 两阶段 LLM 抽取，~20-40 分钟）。
    仅由后台 worker 调用，不直接挂到 HTTP 请求线程上。
    """
    if progress_cb is None:
        progress_cb = lambda cur, tot, msg: None  # noqa: E731

    progress_cb(0, 3, "开始全量 KG 重建...")
    try:
        # 1) 加载 cfg
        cfg = get_cfg()
        # 2) 重建 entity collection（删旧 → 重抽）
        from graphrag.entity_extractor import batch_extract_two_stage
        from graphrag.kg_store import KGStore, ENTITY_COLLECTION
        from graphrag.kg_builder import KGBuilder
        from qdrant_client import QdrantClient
        from pdf_text_index import Embedder

        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
        # 重建 entity collection
        if client.collection_exists(ENTITY_COLLECTION):
            client.delete_collection(ENTITY_COLLECTION)
            progress_cb(1, 5, "已清空旧 entity collection")

        # 3) 扫所有 markdown，按 paper 抽 entity + 合并
        progress_cb(2, 5, "抽取所有论文实体...")
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=cfg.controller_model.model,
            api_key=cfg.controller_model.api_key,
            base_url=cfg.controller_model.base_url,
            temperature=cfg.controller_temperature,
        )
        # 注意：这里只是占位实现，真实抽 entity 在 build_graphrag.py 里
        # 真正跑直接用 build_graphrag.main() 即可
        from build_graphrag import main as _bg_main
        progress_cb(3, 5, "调用 build_graphrag.main()...")
        _bg_main()
        progress_cb(5, 5, "✅ KG 全量重建完成")
        return {"ok": True, "message": "全量 KG 重建完成"}
    except Exception as e:
        log.exception("[run_full_kg_rebuild] 失败")
        progress_cb(5, 5, f"❌ KG 重建失败: {e}")
        return {"ok": False, "message": f"{type(e).__name__}: {str(e)[:200]}"}


__all__ = [
    "get_cfg",
    "ingest_pdf_full",
    "ingest_directory",
    "scan_layer3_quick",
    "rescan_paper_layer3",
    "parse_layer1",
    "enqueue_full_kg_rebuild",
    "get_kg_queue_status",
    "run_full_kg_rebuild",
]