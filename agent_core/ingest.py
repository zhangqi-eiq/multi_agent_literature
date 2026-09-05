# -*- coding: utf-8 -*-
"""
ingest.py —— 一次性入库脚本（PDF → 第三层 JSON + Qdrant 向量库）
=========================================================
对 PDF_DIR 里每篇 PDF：
  1. 抽取 markdown（如果 EXTRACTED_DIR/{paper_key}/full.md 不存在）
  2. 建 Qdrant collection（命名 agent_graph_{paper_key}，bge-m3 + BM25 hybrid）
  3. 抽 layer3 metadata（标题/作者/摘要/方法/性能）
  4. 写 layer3_index.json + Qdrant_collection 映射

支持的开关：
  --clean      清空所有 agent_graph_* Qdrant collection + layer3 JSON
  --force      强制重新抽取（覆盖已有）
  --no-llm     不用 LLM 抽 metadata（仅 PyMuPDF）
  --pdf=xxx.pdf  只处理单篇 PDF

设计参考：docs/graphrag_implementation.md § C.3
"""

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional

# 把 agent_graph 目录加到 sys.path
_AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_AGENT_DIR))
sys.path.insert(0, str(_AGENT_DIR.parent))

from config_loader import load_config
from llm_factory import get_batch_llm
from layer3 import Layer3Index, build_layer3_for_pdf
from layer3.index import paper_key_from_filename
from layer3.pdf_extractor import extract_pdf_metadata

log = logging.getLogger("ingest")


def collection_name_for(paper_key: str) -> str:
    """paper_key → Qdrant collection 名。"""
    return f"agent_graph_{paper_key}"[:64]


def extract_one_pdf(pdf_path: Path, cfg, *, force: bool = False) -> Path:
    """抽取单篇 PDF 到 EXTRACTED_DIR/{paper_key}/。

    Returns:
        抽取后的 markdown 文件路径
    """
    paper_key = paper_key_from_filename(pdf_path)
    md_dir = cfg.extracted_dir / paper_key
    md_path = md_dir / "full.md"

    if md_path.exists() and not force:
        log.info(f"[extract] {paper_key} markdown 已存在，跳过")
        return md_path

    md_dir.mkdir(parents=True, exist_ok=True)
    images_dir = md_dir / "images"

    # 复用 pdf_text_image_index 的 extract_pdf_smart
    from pdf_text_image_index import extract_pdf_smart
    log.info(f"[extract] 抽取 {pdf_path.name} → {md_path}")
    extract_pdf_smart(
        pdf_path=str(pdf_path),
        out_md=md_path,
        images_dir=images_dir,
        use_mineru=True,
    )
    return md_path


def build_rag_index(pdf_path: Path, cfg, embedder, *, force: bool = False) -> str:
    """为单篇 PDF 建 RAG 索引（Qdrant + bge-m3 + BM25）。

    Returns:
        collection name
    """
    paper_key = paper_key_from_filename(pdf_path)
    collection = collection_name_for(paper_key)
    md_path = cfg.extracted_dir / paper_key / "full.md"

    if not md_path.exists():
        raise FileNotFoundError(f"markdown 不存在，请先抽取: {md_path}")

    from qdrant_client import QdrantClient
    from pdf_text_image_index import build_unified_kb

    client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)

    if client.collection_exists(collection):
        if force:
            log.info(f"[rag] 删除旧 collection {collection}")
            client.delete_collection(collection)
        else:
            log.info(f"[rag] collection {collection} 已存在，跳过建索引（用 --force 重建）")
            return collection

    log.info(f"[rag] 建 collection {collection} ...")
    t0 = time.time()
    n_text, n_img, headings, bm25_index = build_unified_kb(
        md_path=md_path,
        collection=collection,
        embedder=embedder,
        chunk_size=cfg.chunking.size,
        overlap=cfg.chunking.overlap,
        qdrant_url=cfg.qdrant.url,
        images_dir=cfg.extracted_dir / paper_key / "images",
        qdrant_api_key=cfg.qdrant.api_key,
        build_bm25=cfg.features.bm25,
    )
    log.info(f"[rag] {collection} 完成：{n_text} 文本 + {n_img} 图片，耗时 {time.time() - t0:.1f}s")
    return collection


def ingest_one_pdf(
    pdf_path: Path,
    cfg,
    embedder,
    llm,
    layer3: Layer3Index,
    *,
    force: bool = False,
    use_pymupdf_meta_only: bool = False,
) -> str:
    """入库一篇 PDF：抽取 + 建 RAG + 抽 layer3 + 写 JSON。

    Returns:
        paper_key
    """
    paper_key = paper_key_from_filename(pdf_path)
    collection = collection_name_for(paper_key)
    log.info(f"=== 入库 {paper_key} ({pdf_path.name}) ===")

    # 1. 抽取 markdown
    extract_one_pdf(pdf_path, cfg, force=force)

    # 2. 建 RAG 索引
    build_rag_index(pdf_path, cfg, embedder, force=force)

    # 3. 抽 layer3 metadata（会写 Qdrant_collection 字段）
    build_layer3_for_pdf(
        pdf_path=pdf_path,
        llm=llm,
        index=layer3,
        force=force,
        use_pymupdf_meta_only=use_pymupdf_meta_only,
        qdrant_collection=collection,
    )

    log.info(f"=== {paper_key} 完成 ===\n")
    return paper_key


def clean_all(cfg, layer3: Layer3Index) -> None:
    """清空所有 agent_graph_* Qdrant collection + layer3 JSON。"""
    from qdrant_client import QdrantClient
    client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
    collections = client.get_collections().collections
    agent_collections = [c.name for c in collections if c.name.startswith("agent_graph_")]
    if agent_collections:
        log.info(f"[clean] 删除 Qdrant collections: {agent_collections}")
        for c in agent_collections:
            client.delete_collection(c)
    else:
        log.info("[clean] 没有 agent_graph_* collection 要删")

    # 清空 layer3 JSON
    papers = layer3.list_papers()
    if papers:
        log.info(f"[clean] 清空 layer3 JSON 的 {len(papers)} 篇")
        for k in papers:
            layer3.remove_paper(k)
    else:
        log.info("[clean] layer3 JSON 已经是空的")

    # 清理 EXTRACTED_DIR 下的子目录
    extracted_root = cfg.extracted_dir
    if extracted_root.exists():
        for sub in extracted_root.iterdir():
            if sub.is_dir():
                log.info(f"[clean] 删除 extracted 目录: {sub}")
                shutil.rmtree(sub, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="一次性入库：PDF → 第三层 JSON + Qdrant")
    parser.add_argument("--clean", action="store_true", help="清空所有 agent_graph_* collection + layer3 JSON 后重建")
    parser.add_argument("--force", action="store_true", help="强制重新抽取（覆盖已有）")
    parser.add_argument("--no-llm", action="store_true", help="不用 LLM 抽 metadata（仅 PyMuPDF）")
    parser.add_argument("--pdf", type=str, default=None, help="只处理单篇 PDF（文件名）")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config()
    pdf_dir = Path(cfg.pdf_dir)
    log.info(f"PDF_DIR = {pdf_dir}")
    log.info(f"EXTRACTED_DIR = {cfg.extracted_dir}")
    log.info(f"L3_DIR = {cfg.l3_dir}")
    log.info(f"force={args.force}, clean={args.clean}, no_llm={args.no_llm}")

    # 加载第三层 JSON
    layer3 = Layer3Index(cfg.l3_dir)
    layer3.load()

    # --clean 模式
    if args.clean:
        clean_all(cfg, layer3)

    # 选择要处理的 PDF
    if args.pdf:
        pdfs = [pdf_dir / args.pdf]
        if not pdfs[0].exists():
            log.error(f"PDF 不存在: {pdfs[0]}")
            sys.exit(1)
    else:
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        if not pdfs:
            log.error(f"PDF_DIR 下没有 PDF: {pdf_dir}")
            sys.exit(1)

    log.info(f"待处理 PDF 数: {len(pdfs)}")

    # 加载 LLM（除非 --no-llm）
    embedder = None
    llm = None
    from pdf_text_index import Embedder
    embedder = Embedder(model_key="m3")
    if not args.no_llm:
        # 2026-09-02：RAG 入库是批处理 → 默认 ollama（省钱）
        llm = get_batch_llm("controller")
    else:
        log.info("[--no-llm] 跳过 LLM 加载")

    # 逐篇入库
    t0 = time.time()
    for pdf in pdfs:
        try:
            ingest_one_pdf(
                pdf, cfg, embedder, llm, layer3,
                force=args.force,
                use_pymupdf_meta_only=args.no_llm,
            )
        except Exception as e:
            log.error(f"[FAIL] {pdf.name}: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 保存 layer3
    layer3.save()

    # 打印摘要
    print()
    print("=" * 64)
    print("  ✅ 入库完成")
    print("=" * 64)
    stats = layer3.stats()
    print(f"  layer3 JSON: {stats['json_path']}（{stats['文献数量']} 篇，{stats['size_kb']} KB）")
    print()
    print("  paper_key → Qdrant collection 映射：")
    for k in stats['papers']:
        paper = layer3.get_paper(k)
        collection = paper.get("Qdrant_collection", "(未映射)")
        title = (paper.get("标题") or "?")[:50]
        print(f"    {k:20s} → {collection:30s}  {title}")
    print()
    print(f"  总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
