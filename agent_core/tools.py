# -*- coding: utf-8 -*-
"""
agent_graph 工具集
=========================================================
- search_layer3_json: 第三层 JSON 直查(标题/作者/摘要等)
- search_documents: 第一层 RAG 检索(bge-m3 dense + BM25 sparse + RRF 融合 + HyDE 改写)
- clone_github_repo: 拉取开源代码(mock 占位)
- load_document: 加载 PDF + 建索引(mock 占位,假设已预建)

设计:
  - 所有工具都基于 config.json 配置
  - 复用 layer3/ + qdrant_client + bge-m3 + BM25
  - 不依赖具体 RAG 实现细节(agent 通过工具名字判断路由)
"""

import logging
import sys
import time
from pathlib import Path
from typing import Optional

# 把上级目录加到 sys.path(让 `from pdf_text_image_index import ...` 能工作)
_AGENT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _AGENT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from langchain_core.tools import tool

log = logging.getLogger(__name__)


# ============================================================
# 全局状态(懒加载)
# ============================================================
_CFG = None
_LAYER3 = None
_EMBEDDER = None
_REWRITER = None
_RAG_CACHE: dict = {}  # paper_id -> RAG 句柄(BM25 + Qdrant client + headings)


def _get_config():
    """懒加载 config(避免循环依赖)."""
    global _CFG
    if _CFG is None:
        from config_loader import load_config
        _CFG = load_config()
    return _CFG


def _get_layer3():
    """懒加载 Layer3Index."""
    global _LAYER3
    if _LAYER3 is None:
        from layer3 import Layer3Index
        cfg = _get_config()
        _LAYER3 = Layer3Index(cfg.l3_dir)
        _LAYER3.load()
    return _LAYER3


def _get_embedder():
    """懒加载 bge-m3 Embedder(单例,约 3s 启动 + 2.3GB 显存)."""
    global _EMBEDDER
    if _EMBEDDER is None:
        from pdf_text_index import Embedder
        _EMBEDDER = Embedder(model_key="m3")
    return _EMBEDDER


def _get_rewriter():
    """懒加载 HyDE rewriter(单例)."""
    global _REWRITER
    if _REWRITER is None:
        from query_rewriter import get_rewriter
        _REWRITER = get_rewriter("hyde")
    return _REWRITER


def _get_rag_handle(paper_id: str, cfg):
    """懒加载某 paper 的 RAG 句柄(BM25 + Qdrant client + headings).

    缓存到 _RAG_CACHE:首次构建 ~0.5s,后续直接复用.
    """
    if paper_id in _RAG_CACHE:
        return _RAG_CACHE[paper_id]

    md_path = cfg.extracted_dir / paper_id / "full.md"
    if not md_path.exists():
        return None

    log.info(f"[RAG] 为 {paper_id} 构建 BM25 索引(首次)")
    t0 = time.time()

    # 从 markdown 重建 chunks + BM25
    from pdf_text_image_index import chunk_text_with_image_refs
    from bm25_index import build_bm25_from_chunks
    from qdrant_client import QdrantClient

    chunks, _ = chunk_text_with_image_refs(md_path, cfg.chunking.size, cfg.chunking.overlap)
    headings: list = []
    seen = set()
    for c in chunks:
        h = c.get("heading", "")
        if h and h not in seen:
            seen.add(h)
            headings.append(h)
    bm25 = build_bm25_from_chunks(chunks)

    # 查 layer3 JSON 找 collection
    layer3 = _get_layer3()
    paper = layer3.get_paper(paper_id)
    collection = paper.get("Qdrant_collection") if paper else None
    if not collection:
        log.warning(f"[RAG] {paper_id} 在第三层 JSON 中无 Qdrant_collection 映射")
        return None

    # Qdrant client
    client = QdrantClient(url=cfg.qdrant.url, api_key=cfg.qdrant.api_key)

    handle = {
        "bm25": bm25,
        "headings": headings,
        "qdrant_client": client,
        "collection": collection,
        "md_mtime": md_path.stat().st_mtime,
    }
    _RAG_CACHE[paper_id] = handle
    log.info(f"[RAG] {paper_id} 句柄构建完成:{len(chunks)} chunks, {len(headings)} sections, "
             f"耗时 {time.time() - t0:.2f}s")
    return handle


# ============================================================
# 工具 1: 第三层 JSON 直查
# ============================================================
@tool
def search_layer3_json(keyword: str, paper_id: Optional[str] = None) -> str:
    """查询第三层 JSON 索引(结构化字段直查).

    Args:
        keyword: 关键词(如 "3D 高斯泼溅","Mario"),用于字段匹配
        paper_id: 可选,已知 paper_id 时直接查该 paper(如 "3d-hgs")

    Returns:
        命中的 paper 元数据字符串(多 paper 用分隔线分开)
    """
    log.info(f"[tool] search_layer3_json(keyword={keyword!r}, paper_id={paper_id!r})")
    index = _get_layer3()

    if paper_id:
        paper = index.get_paper(paper_id)
        if paper is None:
            return f"paper_id={paper_id!r} 在第三层 JSON 中不存在"
        return _format_paper_fields(paper)

    # 关键词匹配(用优化后的 match_query:同义词 + 模糊匹配)
    hits = index.match_query(keyword)
    if not hits:
        return f"未命中任何 paper(关键词={keyword!r})"

    # Phase 3a: 所有论文全可见，无 ACL 过滤

    lines = [f"命中 {len(hits)} 篇(关键词={keyword!r}):"]
    for h in hits[:5]:  # 最多 5 个
        lines.append(f"\n--- {h['paper_key']} (score={h['score']}, fields={h['matched_fields']}) ---")
        lines.append(_format_paper_fields(h["paper"]))
    return "\n".join(lines)


# ============================================================
# 工具 2: 第一层 RAG 检索(真实 hybrid:bge-m3 + BM25 + HyDE + RRF)
# ============================================================
@tool
def search_documents(query: str, paper_id: str, top_k: int = 3) -> str:
    """第一层 RAG 检索:基于 bge-m3 + BM25 hybrid 检索单篇论文的 chunk.

    Pipeline:
      1. HyDE 改写(DeepSeek,章节感知注入)
      2. bge-m3 dense 检索(从 Qdrant 拿 top-30)
      3. BM25 稀疏检索(从重建的 BM25 索引拿 top-30)
      4. RRF 融合(k=60)
      5. 取 top-k chunk,返回 chunk_id + heading + text 预览

    Args:
        query: 检索 query
        paper_id: 目标 paper(必填,如 "contextgs")
        top_k: 返回 top-k 段落

    Returns:
        命中的 chunks 字符串(HyDE 改写 + Top-K 详细结果)
    """
    log.info(f"[tool] search_documents(query={query!r}, paper_id={paper_id!r}, top_k={top_k})")

    # 1. 查 layer3 JSON 找 paper
    layer3 = _get_layer3()
    paper = layer3.get_paper(paper_id)
    if paper is None:
        return f"paper_id={paper_id!r} 在第三层 JSON 中不存在,请先用 ingest.py 抽取"

    # 2. 加载 RAG 句柄
    cfg = _get_config()
    handle = _get_rag_handle(paper_id, cfg)
    if handle is None:
        return f"无法为 {paper_id} 加载 RAG 句柄(markdown 缺失?或第三层 JSON 无 collection 映射?)"

    # 3. 真实 hybrid 检索
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from bm25_index import rrf_fusion

        # HyDE 改写
        rewriter = _get_rewriter()
        effective_query = rewriter.rewrite(query, sections=handle["headings"])

        # bge-m3 dense 检索
        embedder = _get_embedder()
        qvec = embedder.encode([effective_query], is_query=True)
        text_limit = max(top_k * 4, 20)
        text_res = handle["qdrant_client"].query_points(
            collection_name=handle["collection"],
            query=qvec[0],
            query_filter=Filter(must=[FieldCondition(
                key="type", match=MatchValue(value="text")
            )]),
            limit=text_limit,
            with_payload=True,
        ).points

        # BM25 检索
        bm25_top = handle["bm25"].query(query, top_n=text_limit)

        # RRF 融合
        dense_rank = [(r.id, r.score) for r in text_res]
        fused = rrf_fusion(dense_rank, bm25_top, k=60)

        # 收集 top_k(BM25 命中但 dense 没拿到的,去 Qdrant 补)
        cid_to_payload = {r.id: r.payload for r in text_res}
        bm25_extra_ids = [cid for cid, _ in bm25_top if cid not in cid_to_payload]
        if bm25_extra_ids:
            extras = handle["qdrant_client"].retrieve(
                collection_name=handle["collection"],
                ids=bm25_extra_ids, with_payload=True, with_vectors=False,
            )
            for r in extras:
                cid_to_payload[r.id] = r.payload

        # 整理结果
        top_hits = []
        for cid, _ in fused[:top_k]:
            p = cid_to_payload.get(cid)
            if p is None:
                continue
            top_hits.append({
                "chunk_id": cid,
                "heading": p.get("heading", "(no heading)"),
                "text": p.get("text", ""),
            })

        if not top_hits:
            return f"未命中 chunk(query={query!r})"

        # 格式化输出
        lines = [
            f"[Hybrid RAG 命中] paper={paper_id}, top-{len(top_hits)}, query={query!r}",
        ]
        if effective_query != query:
            lines.append(f"[HyDE 改写] {effective_query[:200]}")
        for i, h in enumerate(top_hits, 1):
            text = h["text"].replace("\n", " ").strip()
            if len(text) > 500:
                text = text[:500] + "..."
            lines.append(f"\n[{i}] [§ {h['heading']}] (chunk #{h['chunk_id']})\n{text}")
        return "\n".join(lines)

    except Exception as e:
        log.error(f"[search_documents] RAG 调用失败: {e}")
        import traceback
        traceback.print_exc()
        return f"[search_documents ERROR] {type(e).__name__}: {str(e)[:300]}"


# ============================================================
# 工具 3: GraphRAG 多文档检索(实体匹配 + 社区摘要)
# ============================================================
@tool
def search_graphrag(query: str, top_k: int = 3) -> str:
    """GraphRAG 多文档跨篇检索:实体匹配 + 社区摘要聚合.

    适合 query 类型:
      - - 多篇论文对比 / 跨文档聚合
      - - 涉及多个相关方法的关系推理

    Pipeline:
      1. 在 Qdrant KG entity collection 中检索相似实体(bge-m3 向量)
      2. 找出实体所在的社区
      3. 在社区摘要 collection 中检索相关社区(top_k)
      4. 综合输出实体 + 社区摘要 + 跨论文关联

    Args:
        query: 检索 query(如 "3D 高斯泼溅和 NeRF 的对比")
        top_k: 检索几个社区摘要

    Returns:
        实体列表 + 社区摘要 + 跨论文关联标记
    """
    log.info(f"[tool] search_graphrag(query={query!r}, top_k={top_k})")
    # 动态 import(避免循环依赖)
    from graphrag import search_graphrag as _search_graphrag_impl
    return _search_graphrag_impl(query, top_k=top_k)


# ============================================================
# 工具 4: 拉取开源代码(真实 git clone,2026-09-02 升级)
# ============================================================
def _validate_github_url(url: str) -> tuple[bool, str]:
    """校验 GitHub URL 合法性.

    Returns:
        (ok, normalized_url)
    """
    if not url:
        return False, ""
    url = url.strip().rstrip("/")
    # 接受 https://github.com/owner/repo 或 git@github.com:owner/repo.git
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url[len("git@github.com:"):].rstrip(".git")
    if not url.startswith("https://github.com/"):
        return False, url
    # 必须有 owner/repo
    parts = url[len("https://github.com/"):].split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return False, url
    # 去掉可能的多余路径(只保留 owner/repo)
    return True, f"https://github.com/{parts[0]}/{parts[1]}"


@tool
def clone_github_repo(github_url: str, paper_id: str) -> str:
    """拉取论文对应开源代码到第二层缓存目录(真实 git clone 实现).

    行为:
      1. 校验 URL 合法性(必须 https://github.com/owner/repo)
      2. 目标目录已存在 -> 直接返回(不重复 clone)
      3. 不存在 -> 调 git clone --depth=1(最小下载)
      4. 超时 300s;网络失败返回错误但不让 agent 卡死

    Args:
        github_url: GitHub 仓库 URL(如 "https://github.com/yyy/ContextGS")
        paper_id: paper key(如 "contextgs"),用作本地目录名

    Returns:
        本地代码路径 + 简要状态

    Phase 3 ACL:paper_id 必须可见,否则拒绝.
    """
    import subprocess

    log.info(f"[tool] clone_github_repo(url={github_url!r}, paper_id={paper_id!r})")

    # 1. 校验 URL
    ok, url = _validate_github_url(github_url)
    if not ok:
        return f"[clone_github_repo ERROR] URL 不合法: {github_url!r}(应为 https://github.com/owner/repo)"

    cfg = _get_config()
    target_dir = Path(cfg.l2_dir) / "code" / paper_id

    # 2. 已存在 -> 直接返回(避免重复 clone 浪费带宽)
    if target_dir.exists():
        return f"[OK] 代码已存在: {target_dir}(跳过 clone,路径可直接读)"

    # 3. 真实 git clone
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        result = subprocess.run(
            ["git", "clone", "--depth=1", url, str(target_dir)],
            capture_output=True,
            text=True,
            timeout=300,   # 5 分钟超时(大仓库通常 <1 分钟)
        )
        elapsed = time.time() - t0
        if result.returncode != 0:
            err = (result.stderr or result.stdout or "").strip()[:500]
            log.error(f"[clone_github_repo] git clone 失败: {err}")
            return f"[clone_github_repo ERROR] git clone 失败({elapsed:.1f}s): {err}"
        log.info(f"[clone_github_repo] 成功 {url} -> {target_dir}({elapsed:.1f}s)")
        return f"[OK] 代码已 clone 到: {target_dir}({elapsed:.1f}s)\n可立即读源码."
    except subprocess.TimeoutExpired:
        log.error(f"[clone_github_repo] git clone 超时(300s)")
        return f"[clone_github_repo ERROR] git clone 超时(300s),网络可能较慢或仓库很大"
    except FileNotFoundError:
        # git 命令不存在
        return (
            f"[clone_github_repo ERROR] 系统未安装 git 命令\n"
            f"请先安装 Git for Windows: https://git-scm.com/download/win"
        )
    except Exception as e:
        log.error(f"[clone_github_repo] 异常: {e}")
        return f"[clone_github_repo ERROR] {type(e).__name__}: {e}"


# ============================================================
# 工具 5: 加载 PDF + 增量建索引(2026-09-02 真实实现 + 增量更新)
# ============================================================
@tool
def load_document(pdf_path: str, force: bool = False) -> str:
    """Load PDF + incrementally index. Real implementation 2026_09_02 upgrade.

    Pipeline (each step isolated failure/recovery):
      1. PDF -> Markdown (extract_pdf_smart: MinerU -> PyMuPDF fallback)
      2. chunk + embed (chunk_text_with_image_refs, image markdown filter)
      3. Write Qdrant collection (agent_graph_{paper_id}, incremental upsert)
      4. Update Layer 3 JSON (upsert_paper, merge if exists)
      5. Update KG entity collection (merge paper_ids + frequency)

    Args:
        pdf_path: absolute PDF path
        force: force rebuild (default False = incremental)

    Returns:
        status description (per-step result + stats)

    Phase 3 ACL: admin only (load_document mutates the shared library).
    """
    from acl import get_allowed_papers  # Phase 3 ACL
    if get_allowed_papers() is not None:
        return "load_document 仅管理员可用.请联系管理员上传 PDF."

    log.info(f"[tool] load_document({pdf_path!r}, force={force})")

    from incremental_ingest import ingest_pdf

    cfg = _get_config()
    result = ingest_pdf(
        pdf_path,
        cfg,
        force=force,
        update_kg=True,
        update_layer3=True,
    )

    # 格式化输出(每步一行)
    lines = []
    for step in result["steps"]:
        lines.append(step)
    if result["errors"]:
        lines.append("")
        lines.append("[ERR] 错误:")
        for err in result["errors"]:
            lines.append(f"  - {err}")
    if result["status"] == "ok" and result["stats"]:
        stats_str = ", ".join(f"{k}={v}" for k, v in result["stats"].items())
        lines.append(f"\n[stats] {stats_str}")

    return "\n".join(lines)


# ============================================================
# 辅助函数
# ============================================================
def _format_paper_fields(paper: dict) -> str:
    """把 paper dict 格式化成 LLM-friendly 字符串."""
    lines = []
    field_order = [
        "标题", "作者", "摘要", "关键词", "细分领域",
        "论文主要方法", "性能指标总结",
    ]
    for field in field_order:
        v = paper.get(field)
        if v is None:
            continue
        if isinstance(v, list):
            v = ",".join(str(x) for x in v)
        # 截断过长字段
        text = str(v)
        if len(text) > 400:
            text = text[:400] + "..."
        lines.append(f"  {field}: {text}")
    return "\n".join(lines)


# ============================================================
# 工具列表
# ============================================================
TOOLS = [
    search_layer3_json,
    search_documents,
    search_graphrag,        # 🆕 GraphRAG 多文档检索
    clone_github_repo,
    load_document,
]


# ============================================================
# 调试入口
# ============================================================
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  tools.py 调试入口")
    print("=" * 60)
    # 直接调工具(不走 LLM)
    for q, pid in [
        ("3D 高斯泼溅压缩", "contextgs"),
        ("depth estimation monocular", "depth_any_v2"),
        ("latent diffusion", "diff-gs"),
        ("distributed reconstruction", "dogaussian"),
    ]:  # for body
        print(f"\n>>> Q: {q}, paper: {pid}")
        result = search_documents.invoke({"query": q, "paper_id": pid, "top_k": 3})
        print(result[:1500])  # 截断
        print("-" * 60)
