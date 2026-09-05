# -*- coding: utf-8 -*-
"""
incremental_ingest.py —— PDF 增量入库到 agent_graph
=========================================================
完整流程（每步独立 try/except，友好失败）：
  1. paper_id 推断（PDF 文件名 → 小写）
  2. PDF → Markdown（extract_pdf_smart：MinerU → PyMuPDF 回退）
  3. chunk + embed（chunk_text_with_image_refs，含图片 markdown 过滤）
  4. 写 Qdrant collection（agent_graph_{paper_id}，增量模式不删旧）
  5. 增量更新 Layer 3 JSON（upsert_paper）
  6. （可选）增量更新 KG entity collection

设计：
  - 模块级函数 ingest_pdf() 给 tools.load_document 调用
  - CLI 入口：python incremental_ingest.py path/to/pdf [--force] [--no-kg]
  - 全程增量：已存在的 PDF / markdown / collection / layer3 entry 都会复用
"""
import argparse
import logging
import sys
import time
from pathlib import Path

# 把 agent_graph 目录加到 sys.path（支持独立运行 + tools 调用）
_AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_AGENT_DIR))
sys.path.insert(0, str(_AGENT_DIR.parent))

log = logging.getLogger("incremental_ingest")


# ============================================================
# 辅助：从 markdown 抽标题/摘要（Layer 3 元数据）
# ============================================================
def _extract_title_from_md(md_path: Path) -> str:
    """从 markdown 第一个 # 标题提取 paper 标题。

    例:
      "# Depth Anything V2" → "Depth Anything V2"
      "# ContextGS: Compact 3D Gaussian Splatting with Anchor Level Context Model"
    """
    import re
    text = md_path.read_text(encoding="utf-8")
    m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return m.group(1).strip() if m else ""


def _extract_abstract_from_md(md_path: Path, max_chars: int = 800) -> str:
    """从 markdown 抽 Abstract 章节内容（最多 max_chars 字）。

    找不到 "## Abstract" 章节时返回空字符串。
    """
    import re
    text = md_path.read_text(encoding="utf-8")
    # 找 "## Abstract" 或 "# Abstract" 章节
    m = re.search(r"^#{1,2}\s+Abstract\s*$(.+?)(?=^#{1,2}\s|\Z)",
                  text, re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if not m:
        return ""
    abstract = m.group(1).strip()
    # 去多余空白
    abstract = re.sub(r"\n{3,}", "\n\n", abstract)
    if len(abstract) > max_chars:
        abstract = abstract[:max_chars] + "..."
    return abstract


def _extract_authors_from_md(md_path: str) -> str:
    """从 markdown 标题下方第一段提取作者（简单启发式）。

    例:
      # Title
      Yufei Wang, Zhihao Li, ...   ← 抓这一段
      <sup>1</sup>...
    """
    import re
    text = Path(md_path).read_text(encoding="utf-8")
    lines = text.split("\n")
    author_line = ""
    for i, line in enumerate(lines):
        if line.startswith("# "):  # 标题行
            # 找下面第一段非空、含 "," 的行
            for next_line in lines[i+1:i+5]:
                next_line = next_line.strip()
                if next_line and "," in next_line and len(next_line) < 500:
                    author_line = next_line
                    break
            break
    return author_line


# ============================================================
# 主函数：ingest_pdf 增量入库
# ============================================================
def ingest_pdf(
    pdf_path: str,
    cfg,
    *,
    force: bool = False,
    update_kg: bool = True,
    update_layer3: bool = True,
) -> dict:
    """PDF 增量入库到 agent_graph（真实实现）。

    Args:
        pdf_path: PDF 绝对路径
        cfg: RootConfig（从 load_config() 来）
        force: 强制重建所有内容（默认 False=增量）
        update_kg: 是否同时增量更新 KG entity collection（默认 True）
        update_layer3: 是否增量更新 Layer 3 JSON（默认 True）

    Returns:
        {
            "paper_id": str,
            "status": "ok" | "error",
            "steps": [str, ...],   # 每步状态描述
            "errors": [str, ...],   # 失败步骤的错误信息
            "stats": {"n_chunks": int, "collection": str, ...},
        }
    """
    from pdf_text_index import extract_pdf_smart
    from pdf_text_image_index import chunk_text_with_image_refs
    from pdf_text_index import Embedder
    from qdrant_client import QdrantClient
    from qdrant_client.models import VectorParams, Distance, PointStruct

    result = {
        "paper_id": "",
        "status": "ok",
        "steps": [],
        "errors": [],
        "stats": {},
    }

    # === 0. 校验 ===
    pdf = Path(pdf_path)
    if not pdf.exists():
        result["status"] = "error"
        result["errors"].append(f"文件不存在: {pdf_path}")
        return result
    if pdf.suffix.lower() != ".pdf":
        result["status"] = "error"
        result["errors"].append(f"不是 PDF 文件: {pdf_path}")
        return result

    paper_id = pdf.stem.lower().replace(" ", "_")
    result["paper_id"] = paper_id

    md_dir = cfg.extracted_dir / paper_id
    md_path = md_dir / "full.md"
    images_dir = md_dir / "images"

    t_start = time.time()

    # === 1. PDF → Markdown（增量：full.md 存在则复用）===
    if md_path.exists() and not force:
        result["steps"].append(f"[1/5] PDF→Markdown: 复用已存在 {md_path.name}（增量）")
    else:
        try:
            extractor, n_pages, n_imgs = extract_pdf_smart(
                str(pdf), md_path, images_dir,
            )
            result["steps"].append(
                f"[1/5] PDF→Markdown: {extractor} 抽取成功（{n_pages} 页, {n_imgs} 图）"
            )
            result["stats"]["n_pages"] = n_pages
            result["stats"]["n_images"] = n_imgs
        except Exception as e:
            result["status"] = "error"
            result["errors"].append(f"PDF 抽取失败: {type(e).__name__}: {str(e)[:200]}")
            return result

    # === 2. Chunk + Embed（增量：collection 存在则 upsert）===
    try:
        chunks, chunk_images = chunk_text_with_image_refs(
            md_path, cfg.chunking.size, cfg.chunking.overlap,
        )
        if not chunks:
            result["status"] = "error"
            result["errors"].append(f"chunking 结果为空: {md_path}")
            return result
        result["steps"].append(
            f"[2/5] chunking: {len(chunks)} 个 chunks（含图片 markdown 过滤）"
        )
        result["stats"]["n_chunks"] = len(chunks)
    except Exception as e:
        result["status"] = "error"
        result["errors"].append(f"chunking 失败: {type(e).__name__}: {str(e)[:200]}")
        return result

    # === 3. Embed + 写 Qdrant collection ===
    collection = f"agent_graph_{paper_id}"
    try:
        embedder = Embedder(model_key="m3")
        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)

        # collection 不存在 → 创建
        # collection 存在 + force=True → 重建
        # collection 存在 + force=False → 复用，upsert 会按 id 去重
        if not client.collection_exists(collection):
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
            )
            result["steps"].append(f"[3/5] Qdrant: 创建 {collection}")
        elif force:
            client.delete_collection(collection)
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
            )
            result["steps"].append(f"[3/5] Qdrant: 重建 {collection}（force=True）")
        else:
            result["steps"].append(f"[3/5] Qdrant: 复用 {collection}（增量 upsert）")

        # encode + upsert
        vectors = embedder.encode(
            [c["text_for_embedding"] for c in chunks],
            is_query=False,
        )
        points = [
            PointStruct(
                id=c["chunk_id"],
                vector=vec,
                payload={
                    "type": "text",
                    "text": c["text"],
                    "chunk_id": c["chunk_id"],
                    "heading": c["heading"],
                    "image_refs": chunk_images.get(c["chunk_id"], []),
                    "paper_id": paper_id,  # 加 paper_id 便于跨 paper 过滤
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
        result["steps"].append(
            f"[3/5] Qdrant: upsert {len(points)} chunks → {collection}"
        )
        result["stats"]["collection"] = collection
    except Exception as e:
        result["status"] = "error"
        result["errors"].append(f"Qdrant 写入失败: {type(e).__name__}: {str(e)[:200]}")
        return result

    # === 4. 增量更新 Layer 3 JSON ===
    if update_layer3:
        try:
            from layer3 import Layer3Index
            l3 = Layer3Index(cfg.l3_dir)
            l3.load()
            is_new = paper_id not in l3._data
            title = _extract_title_from_md(md_path)
            abstract = _extract_abstract_from_md(md_path)
            authors = _extract_authors_from_md(md_path)
            meta = {
                "标题": title,
                "作者": authors,
                "摘要": abstract,
                "Qdrant_collection": collection,
                "原始文献路径": str(pdf.resolve()),
                "RAG_chunks": len(chunks),
                "extracted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            l3.upsert_paper(paper_id, meta)
            l3.save()
            action = "新增" if is_new else "更新"
            result["steps"].append(
                f"[4/5] Layer3: {action} {paper_id}（标题={title[:30]}...）"
            )
            result["stats"]["layer3_action"] = action
        except Exception as e:
            result["steps"].append(f"[4/5] Layer3: ⚠️ 更新失败: {e}")

    # === 5. 增量更新 KG entity collection ===
    if update_kg:
        try:
            from llm_factory import get_batch_llm
            from graphrag.entity_extractor import batch_extract_two_stage
            from graphrag.kg_store import KGStore, ENTITY_COLLECTION

            # 抽实体（两阶段：先抽 entity，再抽 relation）
            # 2026-09-02：KG 抽取是批处理 → 默认 ollama（省钱）
            # 必须传真实 llm（传 None 会被 except 吞掉返回空 list）
            llm = get_batch_llm("controller", streaming=False)
            extractions = batch_extract_two_stage(
                [
                    {
                        "paper_id": paper_id,
                        "chunk_id": c["chunk_id"],
                        "heading": c["heading"],
                        "text": c["text"],
                    }
                    for c in chunks
                ],
                llm=llm,
            )

            # 合并到 KG
            from graphrag.kg_builder import KGBuilder, Entity
            kg = KGBuilder()
            for ext in extractions:
                kg.add_extraction(ext)

            # 写 entity collection（merge：已存在的 entity 不覆盖）
            embedder_local = Embedder(model_key="m3")
            client_local = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
            store = KGStore(client_local, embedder_local)

            # 读已有 entity（避免重复）
            existing = {}
            if client_local.collection_exists(ENTITY_COLLECTION):
                hits = client_local.scroll(
                    collection_name=ENTITY_COLLECTION,
                    limit=10000, with_payload=True, with_vectors=False,
                )[0]
                for h in hits:
                    existing[h.payload["name"]] = h.payload

            # 合并
            entities_to_upsert = []
            for e in kg._entities.values():
                if e.name in existing:
                    # 合并：累加 frequency + paper_ids
                    old = existing[e.name]
                    e.frequency += old.get("frequency", 0)
                    paper_ids = set(e.paper_ids) | set(old.get("paper_ids", []))
                    e.paper_ids = sorted(paper_ids)
                entities_to_upsert.append(e)

            if entities_to_upsert:
                store.store_entities(entities_to_upsert, force=False)

            n_new = len(entities_to_upsert)
            result["steps"].append(
                f"[5/5] KG: upsert {n_new} entities（合并去重，paper_id={paper_id}）"
            )
            result["stats"]["n_entities"] = n_new
        except Exception as e:
            result["steps"].append(f"[5/5] KG: ⚠️ 更新失败: {e}")

    # === 总结 ===
    elapsed = time.time() - t_start
    result["stats"]["elapsed_s"] = round(elapsed, 1)
    result["steps"].append(f"[OK] 总耗时 {elapsed:.1f}s")
    return result


# ============================================================
# CLI 入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="agent_graph PDF 增量入库（真实实现 + 增量更新）"
    )
    parser.add_argument(
        "pdf_path", type=str,
        help="PDF 文件路径（或 PDF 所在目录，自动扫描 *.pdf）",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="强制重建所有内容（默认 False=增量）",
    )
    parser.add_argument(
        "--no-kg", action="store_true",
        help="不增量更新 KG（默认会更新 entity collection）",
    )
    parser.add_argument(
        "--no-layer3", action="store_true",
        help="不增量更新 Layer 3 JSON",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="详细日志",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config()

    pdf_arg = Path(args.pdf_path)
    pdfs = []
    if pdf_arg.is_dir():
        pdfs = sorted(pdf_arg.glob("*.pdf"))
    elif pdf_arg.is_file():
        pdfs = [pdf_arg]
    else:
        log.error(f"路径不存在或不是 PDF: {args.pdf_path}")
        sys.exit(1)

    if not pdfs:
        log.warning(f"未找到任何 PDF 文件: {args.pdf_path}")
        sys.exit(0)

    log.info(f"待入库 PDF 数: {len(pdfs)}")
    for pdf in pdfs:
        print(f"\n{'='*70}\n📄 {pdf.name}\n{'='*70}")
        result = ingest_pdf(
            str(pdf), cfg,
            force=args.force,
            update_kg=not args.no_kg,
            update_layer3=not args.no_layer3,
        )
        for step in result["steps"]:
            print(f"  {step}")
        if result["errors"]:
            print(f"\n  ❌ 错误:")
            for err in result["errors"]:
                print(f"    - {err}")
        else:
            stats = result["stats"]
            extras = ", ".join(f"{k}={v}" for k, v in stats.items())
            print(f"  📊 {extras}")

    print(f"\n{'='*70}\n✅ 全部完成\n{'='*70}")


if __name__ == "__main__":
    # 延迟 import 避免顶层 torch 依赖
    from config_loader import load_config
    main()
