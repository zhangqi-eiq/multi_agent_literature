# -*- coding: utf-8 -*-
"""
Layer 3 编排：从 PDF 文件夹构建第三层 JSON
=========================================================
单 PDF 流程：
  1. PyMuPDF 抽 metadata（title/author 兜底）
  2. PyMuPDF 抽前 2 页正文
  3. LLM 抽结构化字段（标题/作者/摘要/方法/性能指标）
  4. 合并 + 写入 JSON

增量更新：已存在的 paper 不重复抽取（除非 force=True）
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .index import Layer3Index, paper_key_from_filename
from .pdf_extractor import extract_pdf_metadata, extract_first_n_pages
from .llm_extractor import extract_metadata_from_text_sync

log = logging.getLogger(__name__)


def build_layer3_for_pdf(
    pdf_path: Path,
    llm,
    index: Layer3Index,
    *,
    force: bool = False,
    use_pymupdf_meta_only: bool = False,
    qdrant_collection: Optional[str] = None,
) -> Dict[str, Any]:
    """为单篇 PDF 构建第三层 JSON entry，并 upsert 到 index。

    Args:
        pdf_path: PDF 文件路径
        llm: ChatOpenAI 实例（用于抽取 metadata）
        index: Layer3Index 实例
        force: 强制重新抽取（覆盖已有）
        use_pymupdf_meta_only: 仅用 PyMuPDF metadata，不调 LLM
        qdrant_collection: 对应的 Qdrant collection 名（可选，用于建立映射）

    Returns:
        dict - 写入的 paper entry
    """
    pdf_path = Path(pdf_path)
    paper_key = paper_key_from_filename(pdf_path)

    # 已存在且不强制 → 跳过
    existing = index.get_paper(paper_key)
    if existing and not force:
        log.info(f"[build] {paper_key} 已存在，跳过（用 --force 覆盖）")
        # 但仍然更新 Qdrant_collection 字段（如果有）
        if qdrant_collection and existing.get("Qdrant_collection") != qdrant_collection:
            existing["Qdrant_collection"] = qdrant_collection
            index.upsert_paper(paper_key, existing)
            log.info(f"[build] 更新 {paper_key} 的 Qdrant_collection = {qdrant_collection}")
        return existing

    log.info(f"[build] 开始抽取 {paper_key} ({pdf_path.name})")
    t0 = time.time()

    # Step 1: PyMuPDF metadata（兜底）
    pymupdf_meta = extract_pdf_metadata(pdf_path)
    log.debug(f"[build] PyMuPDF metadata: {pymupdf_meta}")

    # Step 2: 前 N 页正文（给 LLM 用）
    pdf_text = extract_first_n_pages(pdf_path, n_pages=2, max_chars=6000)

    # Step 3: LLM 抽取
    if use_pymupdf_meta_only:
        llm_meta = {
            "标题": pymupdf_meta["title"] or None,
            "作者": [],
            "摘要": None,
            "关键词": pymupdf_meta["keywords"] or None,
            "细分领域": [],
            "论文主要方法": None,
            "性能指标总结": None,
        }
    else:
        llm_meta = extract_metadata_from_text_sync(pdf_text, llm)

    # Step 4: 合并字段（LLM 优先，PyMuPDF 兜底）
    final = _merge_metadata(llm_meta, pymupdf_meta, pdf_path, qdrant_collection)

    # Step 5: 写入 index
    index.upsert_paper(paper_key, final)
    log.info(f"[build] {paper_key} 完成（耗时 {time.time() - t0:.1f}s）")
    return final


def build_layer3_for_dir(
    pdf_dir: Path,
    l3_json_path: Path,
    llm,
    *,
    force: bool = False,
    use_pymupdf_meta_only: bool = False,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """扫描 PDF_DIR，为所有 PDF 构建第三层 JSON。

    Returns:
        dict - 完整的第三层 JSON
    """
    pdf_dir = Path(pdf_dir)
    l3_json_path = Path(l3_json_path)

    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF_DIR 不存在: {pdf_dir}")

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        log.warning(f"[build] {pdf_dir} 下没有 PDF")
        return Layer3Index._empty_index()

    log.info(f"[build] 发现 {len(pdfs)} 篇 PDF: {[p.name for p in pdfs]}")

    # 加载已有 index
    index = Layer3Index(l3_json_path)
    index.load()

    for pdf in pdfs:
        try:
            build_layer3_for_pdf(
                pdf, llm, index,
                force=force or not skip_existing and False,
                use_pymupdf_meta_only=use_pymupdf_meta_only,
            )
        except Exception as e:
            log.error(f"[build] {pdf.name} 失败: {type(e).__name__}: {e}")
            continue

    # 保存
    index.save()

    stats = index.stats()
    log.info(f"[build] 完成，共 {stats['文献数量']} 篇 ({stats['size_kb']} KB)")
    return index._data


def _merge_metadata(llm_meta: Dict[str, Any], pymupdf_meta: Dict[str, Any], pdf_path: Path, qdrant_collection: Optional[str] = None) -> Dict[str, Any]:
    """合并 LLM 输出与 PyMuPDF metadata（LLM 优先，PyMuPDF 兜底）。"""
    final = dict(llm_meta)  # copy

    # 标题兜底：LLM 没拿到，用 PyMuPDF title
    if not final.get("标题"):
        if pymupdf_meta.get("title"):
            final["标题"] = pymupdf_meta["title"]

    # 作者兜底：LLM 没拿到，PyMuPDF author 可能有"Smith, John"格式，需要拆分
    if not final.get("作者") or len(final["作者"]) == 0:
        if pymupdf_meta.get("author"):
            final["作者"] = _parse_pymupdf_author(pymupdf_meta["author"])

    # 关键词兜底
    if not final.get("关键词"):
        if pymupdf_meta.get("keywords"):
            final["关键词"] = pymupdf_meta["keywords"]

    # 添加工程元数据字段（不被 LLM 控制）
    final["原始文献路径"] = str(pdf_path.resolve())
    final["详细方法解释路径"] = None      # 用户决策：不做详细解读 md
    final["是否开源"] = None              # 后续可手动填或自动检测
    final["开源链接"] = None
    final["是否已有详细解释md"] = False
    final["代码详细路径"] = None
    final["章节数"] = pymupdf_meta.get("page_count", 0)
    # Qdrant collection 名（建立 layer3 → Qdrant 映射）
    final["Qdrant_collection"] = qdrant_collection

    return final


def _parse_pymupdf_author(author_str: str) -> List[str]:
    """PyMuPDF author 字段可能是 "Smith, John; Doe, Jane"，拆成列表。"""
    if not author_str:
        return []
    # 分号分隔多作者
    parts = re.split(r"[;；]\s*", author_str)
    result = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # "Smith, John" → "John Smith"（姓名倒置格式）
        if "," in p:
            sub = p.split(",", 1)
            p = f"{sub[1].strip()} {sub[0].strip()}"
        result.append(p)
    return result


import re  # 放最后避免循环
