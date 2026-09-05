# -*- coding: utf-8 -*-
"""
retrieval.text_chunker
======================
把 ``test_pdf_parsed/<stem>/extracted.md`` 切成 chunk，附带简单 section
标签。沿用 qdrant 工程的 langchain splitter 配置。

为了减少依赖冲突，这里重新实现一个**不依赖 langchain** 的轻量切分器：
    - 中文：按句号 / 问号 / 感叹号 / 换行切分
    - 英文：按 ``. `` / 换行切分
    - 通用：fallback 按字符长度切分

保持接口与 qdrant 工程的 ``text_chunker.py`` 类似，方便后续替换。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

logger = logging.getLogger(__name__)


# 中文断句正则（含全/半角标点）
_CN_SENT_RE = re.compile(r"(?<=[。！？!?；;])\s*|(?:\n\s*\n)+")
_EN_SENT_RE = re.compile(r"(?<=[.!?])\s+|(?:\n\s*\n)+")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class Chunk:
    """切分结果。"""

    text: str
    section: str = ""          # 所属章节标题
    chunk_id: int = 0          # 由调用方填充


def _detect_lang(text: str) -> str:
    """简单判断中英文：统计 CJK 字符占比。"""
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    return "zh" if cjk / max(len(text), 1) > 0.1 else "en"


def _split_sentences(text: str, lang: str) -> List[str]:
    pat = _CN_SENT_RE if lang == "zh" else _EN_SENT_RE
    parts = pat.split(text)
    return [p.strip() for p in parts if p.strip()]


def chunk_markdown(
    md_text: str,
    chunk_size: int = 300,
    overlap: int = 50,
    chunk_size_chars: int = 600,
) -> List[Chunk]:
    """
    把 markdown 文本切成 Chunk。

    Args:
        md_text:           整篇 markdown
        chunk_size:        langchain 风格的"句子数/词数"目标（仅参考）
        overlap:           句间重叠
        chunk_size_chars:  字符数硬上限，避免超长块

    实现：
        1. 先用正则抽 heading，记录每个句子的 section
        2. 按句子切分
        3. 累加到不超过 chunk_size_chars
    """
    if not md_text.strip():
        return []

    lang = _detect_lang(md_text)

    # ---- 找出每个 heading 及其字符区间 ----
    headings: List[Tuple[int, str]] = []
    for m in _HEADING_RE.finditer(md_text):
        headings.append((m.start(), m.group(2).strip()))

    def _section_at(pos: int) -> str:
        cur = ""
        for h_pos, h_text in headings:
            if h_pos <= pos:
                cur = h_text
            else:
                break
        return cur

    # ---- 切句子 ----
    sentences = _split_sentences(md_text, lang)
    chunks: List[Chunk] = []

    buf: List[str] = []
    buf_chars = 0
    buf_section = ""
    cursor = 0

    for sent in sentences:
        if not sent:
            continue
        # 找到句子在原文中的位置以推断 section
        idx = md_text.find(sent, cursor)
        if idx < 0:
            idx = cursor
        cursor = idx + len(sent)
        sec = _section_at(idx)

        # 累加
        if buf_chars + len(sent) > chunk_size_chars and buf:
            chunks.append(Chunk(text="\n".join(buf), section=buf_section))
            # overlap
            if overlap and chunks[-1].text:
                tail = chunks[-1].text[-overlap:]
                buf = [tail, sent]
                buf_chars = len(tail) + len(sent)
            else:
                buf = [sent]
                buf_chars = len(sent)
            buf_section = sec
        else:
            buf.append(sent)
            buf_chars += len(sent)
            if not buf_section:
                buf_section = sec

    if buf:
        chunks.append(Chunk(text="\n".join(buf), section=buf_section))

    # 序号填充
    for i, c in enumerate(chunks, start=1):
        c.chunk_id = i

    logger.info(f"[chunker] {lang}: {len(sentences)} 句 -> {len(chunks)} 块")
    return chunks


def chunk_markdown_file(md_path: Path, **kwargs) -> List[Chunk]:
    """读文件再 chunk。"""
    md_text = Path(md_path).read_text(encoding="utf-8", errors="replace")
    return chunk_markdown(md_text, **kwargs)
