# -*- coding: utf-8 -*-
"""
build_layer3.py —— 扫描 PDF_DIR 构建第三层 JSON 索引
=========================================================
用法：
    # 用真实 LLM 抽取（默认）
    python build_layer3.py

    # 强制覆盖已有条目
    python build_layer3.py --force

    # 仅用 PyMuPDF metadata（不调 LLM，节省成本/测试用）
    python build_layer3.py --pymupdf-only

    # 指定 PDF 目录与输出 JSON
    python build_layer3.py --pdf-dir /path/to/pdfs --output /path/to/layer3.json

输出：
    layer3_index.json（路径来自 config.json 的 L3_DIR）
"""

import argparse
import logging
import sys
from pathlib import Path

# 把 agent_graph 目录加到 sys.path
_AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_AGENT_DIR))
_PROJECT_ROOT = _AGENT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from config_loader import load_config
from llm_factory import get_batch_llm
from layer3 import build_layer3_for_dir, Layer3Index


def main():
    parser = argparse.ArgumentParser(description="构建第三层 JSON 索引")
    parser.add_argument("--pdf-dir", type=str, default=None, help="PDF 目录（默认用 config.json 的 PDF_DIR）")
    parser.add_argument("--output", type=str, default=None, help="JSON 输出路径（默认用 config.json 的 L3_DIR）")
    parser.add_argument("--force", action="store_true", help="强制覆盖已有条目")
    parser.add_argument("--pymupdf-only", action="store_true", help="仅用 PyMuPDF metadata（不调 LLM）")
    parser.add_argument("--no-skip", action="store_true", help="不跳过已有条目（与 --force 配合用）")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("build_layer3")

    # 加载配置
    cfg = load_config()
    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else cfg.pdf_dir
    output_path = Path(args.output) if args.output else cfg.l3_dir

    log.info(f"PDF_DIR  = {pdf_dir}")
    log.info(f"OUTPUT   = {output_path}")
    log.info(f"force    = {args.force}")
    log.info(f"pymupdf-only = {args.pymupdf_only}")

    if not pdf_dir.exists():
        log.error(f"PDF_DIR 不存在: {pdf_dir}")
        sys.exit(1)

    # 加载 LLM
    llm = None
    if not args.pymupdf_only:
        # 2026-09-02：Layer 3 元数据抽取是批处理 → 默认 ollama（省钱）
        log.info("[Layer 3] 使用 batch_llm（默认 ollama）")
        llm = get_batch_llm("controller")
    else:
        log.info("[--pymupdf-only] 跳过 LLM 加载")

    # 构建
    data = build_layer3_for_dir(
        pdf_dir=pdf_dir,
        l3_json_path=output_path,
        llm=llm,
        force=args.force,
        use_pymupdf_meta_only=args.pymupdf_only,
        skip_existing=not args.no_skip,
    )

    # 打印摘要
    print()
    print("=" * 64)
    print(f"  ✅ 第三层 JSON 构建完成")
    print("=" * 64)
    index = Layer3Index(output_path)
    index.load()
    stats = index.stats()
    print(f"  输出: {stats['json_path']}")
    print(f"  文献数量: {stats['文献数量']}")
    print(f"  文件大小: {stats['size_kb']} KB")
    print(f"  Papers:")
    for k in stats['papers']:
        p = index.get_paper(k)
        title = p.get("标题") or "(无标题)"
        authors = p.get("作者") or []
        author_str = ", ".join(authors[:3]) + ("..." if len(authors) > 3 else "")
        print(f"    - {k}: {title[:50]}")
        if author_str:
            print(f"        作者: {author_str}")
        fields = p.get("细分领域") or []
        if fields:
            print(f"        领域: {' / '.join(fields)}")


if __name__ == "__main__":
    main()
