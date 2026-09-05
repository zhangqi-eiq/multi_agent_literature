# -*- coding: utf-8 -*-
"""
build_graphrag.py —— 一次性构建 GraphRAG（KG + 社区检测 + 摘要）
=========================================================
流程：
  1. 扫描 EXTRACTED_DIR 下所有 paper 的 markdown
  2. 每个 markdown 切分成 chunks
  3. 每个 chunk 调一次 LLM 抽实体/关系（基于 DeepSeek）
  4. KGBuilder 合并 + 去重（同名合并 + 跨论文聚合 frequency）
  5. Leiden 社区检测（NetworkX + python-louvain）
  6. LLM 给每个社区生成 100-200 字摘要
  7. 实体 + 关系 + 社区摘要 → 写入 Qdrant 3 个 collection

支持：
  --clean    清空 3 个 collection 后重建
  --force    强制重新抽取（覆盖已有 KG）

依赖：
  pip install networkx python-louvain
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

# 把 agent_graph 目录加到 sys.path
_AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_AGENT_DIR))
sys.path.insert(0, str(_AGENT_DIR.parent))

from config_loader import load_config
from llm_factory import get_batch_llm
from pdf_text_image_index import chunk_text_with_image_refs
from graphrag import KGBuilder, detect_communities, KGStore, summarize_all_communities, summarize_communities_via_factory

log = logging.getLogger("build_graphrag")


# ============================================================
# Heading 过滤：只保留 method + 实验数据章节
# ============================================================
# 白名单关键词（heading 含这些就保留）
_KEEP_KEYWORDS = (
    # method 类
    "method", "methodology", "approach", "model", "framework", "architecture",
    "preliminary", "preliminaries", "formulation", "objective", "design",
    # experiment / evaluation 类
    "experiment", "experiments", "experimental",
    "evaluation", "result", "results",
    "comparison", "comparisons", "baseline",
    "ablation", "analysis",
    "implementation detail",
)

# 黑名单关键词（heading 含这些就跳过；优先于白名单）
_SKIP_KEYWORDS = (
    "abstract", "introduction", "background",
    "related work", "related works",
    "conclusion", "conclusions",
    "reference", "references", "bibliography",
    "acknowledgment", "acknowledgments", "acknowledgement", "acknowledgements",
    "appendix", "supplemental", "supplementary",
    "limitation", "limitations",
    "future work", "future works",
)


def should_keep_chunk_by_heading(heading: str) -> bool:
    """判断一个 heading 是否属于 method 或实验数据章节。

    Args:
        heading: 章节标题（如 "4 Methodology" / "5.1 Implementation details"）

    Returns:
        True 表示保留（参与 KG 抽取），False 表示跳过
    """
    h = (heading or "").lower().strip()
    if not h:
        return False  # 无 heading 视为前置内容，跳过

    # 1. 黑名单优先（related work 即使含 "model" 也要跳过）
    for kw in _SKIP_KEYWORDS:
        if kw in h:
            return False

    # 2. 白名单匹配
    for kw in _KEEP_KEYWORDS:
        if kw in h:
            return True

    return False


def filter_chunks_by_heading(
    chunks: list,
    *,
    keep_fn=should_keep_chunk_by_heading,
) -> list:
    """按 heading 过滤 chunks。

    跳过比例预计：20-30%（abstract/intro/refs/appendix 等占大部分篇幅）

    Args:
        chunks: list of {"paper_id", "chunk_id", "heading", "text"}
        keep_fn: heading 判断函数（默认 should_keep_chunk_by_heading）

    Returns:
        过滤后的 chunks（顺序不变）
    """
    before_n = len(chunks)
    kept = []
    skipped_count = 0
    skipped_heading_samples: dict = {}

    for c in chunks:
        heading = c.get("heading", "")
        if keep_fn(heading):
            kept.append(c)
        else:
            skipped_count += 1
            # 统计跳过的 heading 前缀（去掉章节号后的首词）
            key = heading.strip().split()[-1] if heading else "<no_heading>"
            skipped_heading_samples[key] = skipped_heading_samples.get(key, 0) + 1

    after_n = len(kept)
    skip_pct = (skipped_count / before_n * 100) if before_n else 0.0
    log.info(
        f"[heading_filter] {before_n} → {after_n} chunks "
        f"（跳过 {skipped_count} 个，{skip_pct:.1f}%）"
    )
    if skipped_heading_samples:
        # 按出现次数排序，展示 top 10
        top = sorted(skipped_heading_samples.items(), key=lambda x: -x[1])[:10]
        sample_str = ", ".join(f"{k}({v})" for k, v in top)
        log.info(f"[heading_filter] 跳过 heading 类型 top10: {sample_str}")

    return kept


def collect_chunks_from_extracted(cfg, max_chunks: int = 0, *, apply_heading_filter: bool = True) -> list:
    """扫描 EXTRACTED_DIR 下所有 paper 的 markdown，收集 chunks。

    Args:
        max_chunks: 0=全部，否则最多取这么多 chunks（每篇按比例）
        apply_heading_filter: 是否按 heading 过滤（默认 True，只保留 method + 实验章节）

    Returns:
        list of {"paper_id", "chunk_id", "heading", "text"}
    """
    out = []
    if not cfg.extracted_dir.exists():
        log.error(f"EXTRACTED_DIR 不存在: {cfg.extracted_dir}")
        return out

    paper_dirs = sorted(p for p in cfg.extracted_dir.iterdir() if p.is_dir())
    log.info(f"找到 {len(paper_dirs)} 个 paper 目录")

    for paper_dir in paper_dirs:
        paper_id = paper_dir.name
        md_path = paper_dir / "full.md"
        if not md_path.exists():
            log.warning(f"  {paper_id}: full.md 不存在，跳过")
            continue

        log.info(f"  {paper_id}: 切分 markdown ...")
        chunks, _ = chunk_text_with_image_refs(md_path, cfg.chunking.size, cfg.chunking.overlap)
        # 如果设置 max_chunks 且小于实际，按比例从每篇取
        if max_chunks > 0 and len(chunks) > max_chunks:
            # 简单策略：每个 paper 至少取 max_chunks / paper_dirs 几个
            per_paper = max(5, max_chunks // len(paper_dirs))
            chunks = chunks[:per_paper]
        for c in chunks:
            out.append({
                "paper_id": paper_id,
                "chunk_id": c.get("chunk_id", len(out)),
                "heading": c.get("heading", ""),
                "text": c.get("text", ""),
            })
        log.info(f"    -> {len(chunks)} chunks")

    log.info(f"总共 {len(out)} chunks 待抽取")
    return out


def build_knowledge_graph(cfg, llm, *, force: bool = False, max_chunks: int = 0,
                         apply_heading_filter: bool = True,
                         backend: Optional[str] = None) -> KGBuilder:
    """主流程：扫所有 chunks → LLM 抽实体/关系 → KGBuilder 合并 → 社区检测 → 摘要 → 写 Qdrant。

    Args:
        apply_heading_filter: 是否按 heading 过滤（默认 True，只保留 method + 实验章节）
        backend: LLM 后端（默认 None=走 config.json 的 llm.backend）
                 可选 'deepseek' / 'ollama'，仅影响社区摘要（实体抽取已用入参 llm）
    """
    from pdf_text_index import Embedder
    from qdrant_client import QdrantClient
    from graphrag.entity_extractor import batch_extract_entities, batch_extract_two_stage

    # 1. 收集 chunks
    chunks = collect_chunks_from_extracted(cfg, max_chunks=max_chunks)
    if not chunks:
        log.error("没有 chunks 可处理，请先跑 ingest.py")
        sys.exit(1)

    # 1.5 heading 过滤（默认开启，跳 abstract/intro/refs/appendix 等）
    if apply_heading_filter:
        chunks = filter_chunks_by_heading(chunks)
        if not chunks:
            log.error("heading 过滤后没有 chunks 可处理，请检查过滤规则")
            sys.exit(1)

    # 2. LLM 抽取（如果已有 KG 且不 force，跳过）
    cache_path = Path(cfg.l2_dir) / "kg_extractions.json"
    extractions = None
    if cache_path.exists() and not force:
        import json
        log.info(f"复用已有抽取结果: {cache_path}")
        extractions = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        log.info(f"开始抽取 {len(chunks)} 个 chunks（两阶段：每 chunk 2 次 LLM 调用）")
        t0 = time.time()
        # 两阶段：先抽实体（阶段1），再抽关系（阶段2）
        extractions = batch_extract_two_stage(chunks, llm, progress_every=20)
        log.info(f"两阶段抽取完成，耗时 {time.time() - t0:.1f}s")
        # 缓存
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        cache_path.write_text(json.dumps(extractions, ensure_ascii=False), encoding="utf-8")
        log.info(f"已缓存抽取结果: {cache_path}")

    # 3. KGBuilder 合并 + 去重
    log.info("合并实体/关系...")
    kg_builder = KGBuilder()
    for ext in extractions:
        kg_builder.add_extraction(ext)
    stats = kg_builder.stats()
    log.info(f"KG 统计: {stats}")

    # 4. Leiden 社区检测
    log.info("社区检测...")
    entities, relations = kg_builder.build_graph()
    communities = detect_communities(entities, relations)
    log.info(f"检测到 {len(communities)} 个社区（size >= 2）")

    # 5. LLM 生成社区摘要（自动切到 ollama 省钱，~¥0 vs DeepSeek ¥2）
    log.info("生成社区摘要（自动切到 ollama 省钱）...")
    entities_by_id = {e.name: e for e in entities.values()}
    relations_list = list(relations.values())
    communities = summarize_communities_via_factory(
        communities, entities_by_id, relations_list,
        role="controller",       # 复用 controller role（摘要不需要单独角色）
        force_backend=(backend or "ollama"),  # CLI --backend 优先；否则走 ollama 省钱
        progress_every=10,       # ollama 慢，进度日志更频繁
        restore_backend=False,   # build_graphrag.py 后续无 LLM 调用，无需恢复
    )

    # 6. 写入 Qdrant 3 个 collection
    log.info("写入 Qdrant KG collections...")
    embedder = Embedder(model_key="m3")
    client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
    store = KGStore(client, embedder)

    store.store_entities(list(entities.values()), force=force)
    store.store_relations(list(relations.values()), force=force)
    store.store_communities(communities, force=force)

    log.info("✅ GraphRAG 构建完成")
    return kg_builder


def main():
    parser = argparse.ArgumentParser(description="构建 GraphRAG KG + 社区摘要")
    parser.add_argument("--clean", action="store_true", help="清空 KG collections 后重建")
    parser.add_argument("--force", action="store_true", help="强制重新抽取（覆盖已有缓存）")
    parser.add_argument("--max-chunks", type=int, default=0,
                        help="限制每个 paper 取的 chunks 数（0=全部；用于测试，默认 0）")
    parser.add_argument("--no-heading-filter", action="store_true",
                        help="禁用 heading 过滤（默认开启，只保留 method + 实验章节）")
    parser.add_argument("--backend", choices=["deepseek", "ollama"], default=None,
                        help="LLM 后端（默认 None=走 config.json 的 llm.backend；指定后覆盖）")
    parser.add_argument("--verbose", "-v", action="store_true", help="详细日志")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config()

    # 后端切换（CLI --backend 优先；否则走 config.json 的 llm.backend）
    if args.backend:
        from llm_factory import set_backend, get_backend
        original = get_backend()
        set_backend(args.backend)
        log.info(f"[backend] CLI 指定: {original} → {args.backend}")

    # 2026-09-02：KG 抽取是批处理 → 默认 ollama（省钱）
    llm = get_batch_llm("controller")

    if args.clean:
        log.info("--clean 模式：删除 KG 3 个 collection")
        from pdf_text_index import Embedder
        from qdrant_client import QdrantClient
        from graphrag.kg_store import ENTITY_COLLECTION, RELATION_COLLECTION, COMMUNITY_COLLECTION
        client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)
        for c in [ENTITY_COLLECTION, RELATION_COLLECTION, COMMUNITY_COLLECTION]:
            if client.collection_exists(c):
                client.delete_collection(c)
                log.info(f"  删除 {c}")

    build_knowledge_graph(
        cfg, llm,
        force=args.force,
        max_chunks=args.max_chunks,
        apply_heading_filter=not args.no_heading_filter,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()