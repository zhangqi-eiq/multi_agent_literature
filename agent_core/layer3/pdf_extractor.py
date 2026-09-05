# -*- coding: utf-8 -*-
"""
PDF 文本抽取（PyMuPDF）
=========================================================
- extract_pdf_metadata: 从 PyMuPDF 拿文档级 metadata（标题/作者/关键字等）
- extract_first_n_pages: 抽前 N 页原文（用于 LLM 抽取结构化字段）
- detect_abstract: 简单找 Abstract 段
"""

import logging
import re
from pathlib import Path
from typing import Optional

import pymupdf

log = logging.getLogger(__name__)


def extract_pdf_metadata(pdf_path: Path) -> dict:
    """从 PyMuPDF 抽 PDF metadata。

    Returns:
        dict 含 title / author / subject / keywords / creator / producer / page_count
    """
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(pdf_path)
    try:
        meta = doc.metadata or {}
        return {
            "title": (meta.get("title") or "").strip(),
            "author": (meta.get("author") or "").strip(),
            "subject": (meta.get("subject") or "").strip(),
            "keywords": (meta.get("keywords") or "").strip(),
            "creator": (meta.get("creator") or "").strip(),
            "producer": (meta.get("producer") or "").strip(),
            "page_count": doc.page_count,
        }
    finally:
        doc.close()


def extract_first_n_pages(pdf_path: Path, n_pages: int = 2, max_chars: int = 6000) -> str:
    """抽前 N 页原文，截断到 max_chars 字符。

    用于 LLM 抽取结构化字段（标题、作者、摘要等）—— 输入控制在 6KB 内省 token。
    """
    pdf_path = Path(pdf_path)
    doc = pymupdf.open(pdf_path)
    try:
        text_parts = []
        n = min(n_pages, doc.page_count)
        for i in range(n):
            page_text = doc[i].get_text()
            text_parts.append(page_text)
            if sum(len(p) for p in text_parts) >= max_chars:
                break
        full = "\n".join(text_parts)
        return full[:max_chars]
    finally:
        doc.close()


_ABSTRACT_PATTERNS = [
    re.compile(r"\bAbstract\b[:\s]*([^\n]{200,3000})", re.IGNORECASE),
    re.compile(r"摘要[：:\s]*([^\n]{100,2000})"),  # 中文
    re.compile(r"^Abstract[.\s]*$([\s\S]{200,3000})", re.IGNORECASE | re.MULTILINE),
]


def detect_abstract(pdf_path: Path, max_chars: int = 2000) -> Optional[str]:
    """简单从 PDF 抽 Abstract 段（不一定准，fallback 走 LLM）。"""
    text = extract_first_n_pages(pdf_path, n_pages=2, max_chars=8000)
    for pat in _ABSTRACT_PATTERNS:
        m = pat.search(text)
        if m:
            abstract = m.group(1).strip()
            # 截止到下一个段标题
            abstract = re.split(r"\n\s*\d?\.?\s*(Introduction|1\.?\s*Introduction|引言)\b", abstract, maxsplit=1)[0]
            return abstract[:max_chars]
    return None
