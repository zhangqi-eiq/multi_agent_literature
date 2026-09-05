# -*- coding: utf-8 -*-
"""
tests.test_reading
==================
阅读智能体冒烟测试。

会调文献阅读 LLM，请确保 reader_model key 有效。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    from main import App
    app = App()
    if not app.registry.papers:
        print("无候选论文，先确认 parsed_pdf_dir 有内容")
        return

    paper_entry = {
        "paper_stem": app.registry.papers[0].paper_stem,
        "title": app.registry.papers[0].paper_title,
        "md_path": app.registry.papers[0].md_path,
        "paper_path": app.registry.papers[0].paper_path,
        "is_open_source": app.registry.papers[0].paper_keywords != [],
    }
    print(f"阅读 {paper_entry['paper_stem']}...")
    res = app.reader.read(paper_entry, "请详细分析这篇论文的主要方法和与 baseline 的对比")
    print(f"\n=== md_path: {res.md_path}")
    print(f"\n=== method_section（前 800 字）:\n{res.method_section[:800]}")
    print(f"\n=== baseline_section（前 800 字）:\n{res.baseline_section[:800]}")


if __name__ == "__main__":
    main()
