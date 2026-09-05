# -*- coding: utf-8 -*-
"""
agents.reader_agent
===================
文献阅读智能体（**简单实现**）。

负责：
    1. 拿到目标文献（论文 stem / md 路径 / 论文路径）
    2. 读 extracted.md（或直接读 PDF）
    3. 调用文献阅读模型生成「主要方法 + 与 baseline 的对比」详细解释
    4. 把结果写回第二层 md/ 目录，并更新第三层知识库 JSON（has_md）

设计：
    - 不强依赖 PDF 解析（优先用已解析的 extracted.md，节省 token）
    - 上下文超过 max_chars 时取首尾各一段（避免截掉关键章节）
    - 所有 LLM 调用经 ``LLMClientFactory.reader()``，自动注入 LangSmith tag
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from core.config import AppConfig
from core.llm_client import LLMClientFactory, safe_invoke

logger = logging.getLogger(__name__)

# 保存失败时的兜底目录：项目根/data/md
PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parent.parent


READER_SYSTEM_PROMPT = """你是一个专业的学术论文阅读助手，专门从论文 markdown / PDF 文本中提取：

1. **论文核心思想与主要贡献**（中文，~300 字）
2. **采用的主要方法和技术路线**（中文，~500 字；如有数学公式，用 $...$ 或 $$...$$）
3. **与 baseline 方法的对比**（中文，~300 字）：
   - baseline 是哪几篇/哪几种方法
   - 本文相对 baseline 的优势 / 不足
   - 主要实验指标上的差异
4. **代码实现要点**（如果论文描述了实现细节；~200 字）

输出 Markdown 格式，结构清晰，可直接作为「论文详解」保存。
"""


@dataclass
class ReaderResult:
    """阅读 Agent 输出。"""

    paper_stem: str
    paper_title: str
    summary: str             # LLM 生成的完整解释（Markdown）
    method_section: str      # 仅"主要方法"小节（便于对比 Agent 抽取）
    baseline_section: str    # 仅"与 baseline 对比"小节
    md_path: str             # 落盘的 md 路径
    used_existing_md: bool   # 是否复用了解析后的 extracted.md


class ReaderAgent:
    """单篇文献阅读 Agent。"""

    def __init__(
        self,
        config: AppConfig,
        llm_factory: Optional[LLMClientFactory] = None,
        max_chars: int = 14000,
    ):
        self.config = config
        self.llm_factory = llm_factory or LLMClientFactory(config)
        self.max_chars = max_chars

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def read(
        self,
        paper_entry: Dict[str, Any],
        user_question: str = "请详细分析这篇论文",
        force_regen: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> ReaderResult:
        """
        读取并解释一篇论文。

        Args:
            paper_entry: 第三层知识库条目，或包含 md_path/paper_path 的字典。
            user_question: 用户附带问题，会被拼到 prompt 里。
            force_regen: True 时忽略已有详细解释 md，重新生成。
            progress_cb: M3.x 进度回调 ``(cur, total, msg)``；调用点：
                (1, 2, "读取/复用文献")
                (2, 2, "LLM 生成详解")
        """
        stem = paper_entry.get("paper_stem") or Path(paper_entry.get("paper_path", "")).stem
        title = paper_entry.get("title") or stem
        md_path = paper_entry.get("md_path") or ""
        paper_path = paper_entry.get("paper_path") or ""

        # 1) 决定输入文本
        md_text, used_existing_md = self._load_text(md_path, paper_path, force_regen)
        if progress_cb:
            progress_cb(1, 2, f"读取 {'已有' if used_existing_md else '原文'} ({len(md_text)} 字)")

        # 2) 是否已有详细解释 md 且不强制重生成
        #    注意：必须区分"已生成的 detail md"（<stem>_detail.md）和"原始 extracted.md"
        existing = paper_entry.get("md_path") or ""
        has_detail = (
            existing
            and Path(existing).exists()
            and Path(existing).name.endswith("_detail.md")
        )
        if not force_regen and has_detail:
            logger.info(f"[reader] {stem} 复用已有详解 {existing}")
            summary = Path(existing).read_text(encoding="utf-8", errors="replace")
            method_section, baseline_section = self._split_sections(summary)
            return ReaderResult(
                paper_stem=stem,
                paper_title=title,
                summary=summary,
                method_section=method_section,
                baseline_section=baseline_section,
                md_path=existing,
                used_existing_md=True,
            )

        if not md_text:
            raise RuntimeError(
                f"[reader] {stem} 没有任何可读文本（md_path={md_path}, paper_path={paper_path}）"
            )

        # 3) 调用 LLM
        truncated = self._truncate(md_text)
        prompt = (
            f"## 用户问题\n{user_question or '请详细分析这篇论文'}\n\n"
            f"## 论文内容（已截断）\n{truncated}"
        )
        if progress_cb:
            progress_cb(2, 2, f"LLM 生成详解中（{len(truncated)} 字）")
        llm = self.llm_factory.reader()
        resp = safe_invoke(
            llm,
            [
                SystemMessage(content=READER_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ],
        )
        summary = resp.content if hasattr(resp, "content") else str(resp)

        # 4) 落盘
        saved_path = self._save_md(stem, summary)
        method_section, baseline_section = self._split_sections(summary)

        return ReaderResult(
            paper_stem=stem,
            paper_title=title,
            summary=summary,
            method_section=method_section,
            baseline_section=baseline_section,
            md_path=saved_path,
            used_existing_md=False,
        )

    # ------------------------------------------------------------------
    # 文本加载与截断
    # ------------------------------------------------------------------
    def _load_text(self, md_path: str, paper_path: str, force_regen: bool) -> tuple[str, bool]:
        """优先读 extracted.md；缺失时退化到 PDF 文本。"""
        # 优先 md
        if md_path and Path(md_path).exists():
            return Path(md_path).read_text(encoding="utf-8", errors="replace"), True

        # 退化到 PDF
        if paper_path and Path(paper_path).exists() and paper_path.lower().endswith(".pdf"):
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(paper_path)
                parts = [page.get_text() for page in doc]
                doc.close()
                return "\n".join(parts), False
            except Exception as e:
                logger.warning(f"[reader] 读 PDF {paper_path} 失败: {e}")
                return "", False
        return "", False

    def _truncate(self, text: str) -> str:
        """截断到 max_chars：取首尾各一半，保留上下文连贯性。"""
        if len(text) <= self.max_chars:
            return text
        half = self.max_chars // 2
        return (
            text[:half]
            + "\n\n...（内容过长，中间已省略）...\n\n"
            + text[-half:]
        )

    def _split_sections(self, summary: str) -> tuple[str, str]:
        """简单按 Markdown 标题切出'主要方法'与'baseline 对比'两节。"""
        method_kw = ["主要方法", "技术路线", "## 方法", "## Method"]
        baseline_kw = ["baseline", "对比", "基线", "## 实验", "## Experiment", "## Comparison"]

        # 抽取主要方法
        method_section = self._extract_section(summary, method_kw)
        baseline_section = self._extract_section(summary, baseline_kw)
        return method_section, baseline_section

    @staticmethod
    def _extract_section(text: str, keywords: list[str]) -> str:
        """找首个包含关键词的二级标题到下一个二级标题之间的内容。"""
        lines = text.splitlines()
        start = -1
        for i, ln in enumerate(lines):
            low = ln.lower()
            if any(kw.lower() in low for kw in keywords) and ln.lstrip().startswith("#"):
                start = i
                break
        if start < 0:
            return ""
        # 找下一个同级或更高级标题
        start_level = len(lines[start]) - len(lines[start].lstrip("#"))
        end = len(lines)
        for j in range(start + 1, len(lines)):
            ln = lines[j].lstrip()
            if ln.startswith("#"):
                lvl = len(lines[j]) - len(lines[j].lstrip("#"))
                if lvl <= start_level:
                    end = j
                    break
        return "\n".join(lines[start:end]).strip()

    # ------------------------------------------------------------------
    # 保存与第三层 JSON 更新
    # ------------------------------------------------------------------
    def _save_md(self, stem: str, summary: str) -> str:
        """保存详细解释 md 到 output_dir/md/，并尝试更新 knowledge_base.json。

        若配置的 output_dir 不存在或不可写，自动落到 ``PROJECT_ROOT/data/md``。
        """
        candidates = []
        primary = self.config.md_dir()
        if primary:
            candidates.append(primary)
        candidates.append(PROJECT_ROOT_FALLBACK / "data" / "md")
        candidates.append(Path.cwd() / "md")

        out = None
        for d in candidates:
            try:
                d.mkdir(parents=True, exist_ok=True)
                test = d / ".__write_test"
                test.write_text("ok", encoding="utf-8")
                test.unlink()
                out = d / f"{stem}_detail.md"
                break
            except Exception as e:
                logger.warning(f"[reader] 无法写入 {d}：{e}")
                continue

        if out is None:
            raise RuntimeError(
                f"[reader] 所有候选目录都不可写：{[str(d) for d in candidates]}"
            )

        out.write_text(summary, encoding="utf-8")
        logger.info(f"[reader] {stem} 详情已保存 -> {out}")
        self._update_layer3(stem, str(out))
        return str(out)

    def _update_layer3(self, stem: str, md_path: str) -> None:
        """尽力更新 knowledge_base.json（若存在）。"""
        kb_path = self.config.layer3_path()
        if not kb_path or not kb_path.exists():
            return
        try:
            data = json.loads(kb_path.read_text(encoding="utf-8"))
            key = f"{stem}.pdf"
            if key in data:
                data[key]["md_path"] = md_path
                data[key]["has_md"] = True
                data[key]["md_updated_at"] = datetime.now().isoformat(timespec="seconds")
                kb_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception as e:
            logger.warning(f"[reader] 更新 knowledge_base.json 失败: {e}")


# ---------------------------------------------------------------------------
# CLI 自检
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from core.config import load_config

    cfg = load_config()
    agent = ReaderAgent(cfg)
    paper = {
        "paper_stem": "ContextGS",
        "title": "ContextGS: Compact 3D Gaussian Splatting with Anchor Level Context Model",
        "md_path": r"G:\project\qdrant\test_pdf_parsed\ContextGS\extracted.md",
        "paper_path": r"G:\project\qdrant\test_pdf\ContextGS.pdf",
    }
    res = agent.read(paper)
    print("=== method section ===")
    print(res.method_section[:500])
    print("=== baseline section ===")
    print(res.baseline_section[:500])
