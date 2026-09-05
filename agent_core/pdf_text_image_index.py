# -*- coding: utf-8 -*-
"""
PDF -> 文本 + 文本↔图片 关联索引 -> 多模态检索（无图像视觉向量）
=========================================================
目标：用户查询一段文字，能同时返回相关段落 + 该段落引用过的图片。
策略：不调用 CLIP/VLM 直接对图编码（成本太高），而是把每张图
      的"图注 + 紧邻段落"编码成向量，与文本 chunk 一起放入同一 Qdrant 集合。
      这样：
        - 问"3D Half-Gaussian 的渲染管线" -> 命中 §3 Methods 的文字 + §3 Methods 引用的图
        - 问"图1展示的是什么对比"         -> 直接命中"Figure 1: ..." 这条 image 点
      文本 chunk 的 payload 里同时存 `image_refs=[filename, ...]`，作为兜底关联。

运行：
  C:/Users/wuchun/.conda/envs/torch_demo/python.exe pdf_text_image_index.py

PDF 抽取器：默认 MinerU，失败回退 PyMuPDF（与 pdf_text_index.py 行为一致）

依赖：pymupdf, langchain-text-splitters, transformers, qdrant-client, tqdm, requests
"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 强制 stdout 用 UTF-8，避免 Windows GBK 控制台编码崩溃
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 统一重排序模块
from text_reranker import get_reranker, rerank_with
from query_rewriter import get_rewriter, rewrite_with  # HyDE / Expansion query 改写

import torch
from transformers import AutoTokenizer, AutoModel

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

import text_chunker as tc
from tqdm import tqdm

# MinerU 客户端路径（2026-09-03 修：env 可覆盖，默认指向 agent_core/ 自身）
# 历史 bug：硬编码 G:/project/mineru（磁盘上不存在），独立部署必挂
MINERU_DIR = Path(os.getenv("MINERU_DIR", str(Path(__file__).resolve().parent)))
if MINERU_DIR.exists() and str(MINERU_DIR) not in sys.path:
    sys.path.insert(0, str(MINERU_DIR))


# ============================================================
# 复用 pdf_text_index 的模块（抽取器、配置、Embedding）
# ============================================================
from pdf_text_index import (  # noqa: E402
    DEFAULT_PDF, ASSETS_DIR, IMAGES_DIR, EXTRACTED_MD,
    DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, DEFAULT_TOP_K, DEFAULT_QDRANT_URL,
    DEFAULT_QDRANT_API_KEY,
    MODEL_REGISTRY, DEFAULT_MODEL_KEY,
    _ensure_model_local, Embedder,
    extract_pdf_smart,
)


# ============================================================
# 1. 解析 markdown 找出 图片 ↔ 上下文/图注 的对应关系
# ============================================================
IMG_PATTERN = re.compile(r"!\[[^\]]*\]\(images/([^)\s]+)\)")
CAPTION_PATTERN = re.compile(r"^\s*(Figure\s+\d+|Fig\.\s*\d+|Table\s+\d+)\s*[:：]?\s*(.*)$", re.IGNORECASE)
SUBFIG_PATTERN = re.compile(r"^\s*\(([a-z])\)\s*(.+)$", re.IGNORECASE)


def _extract_caption(lines: List[str], img_line_idx: int) -> Tuple[str, str]:
    """从图片所在行向后扫描，提取图注（Figure N: ... 或 (a) ...）。

    返回 (caption_kind, caption_text)。kind ∈ {"figure", "subfig", "context", "none"}。
    跳过同样以 ![ 开头的相邻行（避免把相邻子图的 md 当成 caption）。
    """
    j = img_line_idx + 1
    while j < len(lines):
        line = lines[j].strip()
        if not line:
            j += 1
            continue
        # 跳过另一张图片的 markdown 标记
        if line.startswith("![") or IMG_PATTERN.search(line):
            j += 1
            continue
        m = CAPTION_PATTERN.match(line)
        if m:
            return "figure", line
        m = SUBFIG_PATTERN.match(line)
        if m:
            return "subfig", line
        # 其它有内容的行（说明性文字，但不是 Figure/Subfig 格式）
        return "context", line[:200]
    return "none", ""


def parse_markdown_links(md_path: Path) -> Dict[str, dict]:
    """扫描 markdown 文本，输出每张图的元信息：

    {
      filename.jpg: {
        "line": int,
        "caption": str,
        "caption_kind": "figure"/"subfig"/"context"/"none",
        "context": str,        # 该图所在段落（用于 embedding）
        "heading": str,        # 该图所属章节标题
      },
      ...
    }
    """
    text = md_path.read_text(encoding="utf-8")
    lines = text.split("\n")
    links: Dict[str, dict] = {}

    # 1) 把整篇文本切成段落（双换行），并记录每段的字符区间
    paragraphs = []
    cursor = 0
    for para in re.split(r"\n\s*\n", text):
        if not para.strip():
            cursor += len(para) + 2
            continue
        start = text.find(para, cursor)
        end = start + len(para)
        paragraphs.append((start, end, para))
        cursor = end

    # 2) 预计算每个行号最近的上一个 heading（用于给图片标注所在章节）
    heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$")
    last_heading_by_line: List[str] = [""] * len(lines)
    cur_heading = ""
    for i, line in enumerate(lines):
        m = heading_pattern.match(line)
        if m:
            cur_heading = m.group(2).strip()
        last_heading_by_line[i] = cur_heading

    for idx, line in enumerate(lines):
        m = IMG_PATTERN.search(line)
        if not m:
            continue
        fname = m.group(1)
        if fname in links:
            continue
        # 找图片所在的段落
        line_pos = sum(len(l) + 1 for l in lines[:idx])  # 粗略定位
        containing_para = ""
        for s, e, p in paragraphs:
            if s <= line_pos < e:
                containing_para = IMG_PATTERN.sub("", p).strip()
                break
        kind, caption = _extract_caption(lines, idx)
        links[fname] = {
            "line": idx + 1,
            "caption": caption,
            "caption_kind": kind,
            "context": containing_para[:600],
            "heading": last_heading_by_line[idx],
        }
    return links


# ============================================================
# MMR 多样性重排
# ============================================================
def mmr_rerank(
    query_vec: List[float],
    candidates: List[Tuple[str, List[float], float, dict]],
    top_k: int,
    lambda_rel: float = 0.6,
) -> List[Tuple[str, List[float], float, dict]]:
    """Maximal Marginal Relevance 重排，避免相似项集中在前列。

    candidates: [(id, vector, score, payload), ...]  按 score 降序
    lambda_rel: 1.0 = 仅相关性，0.0 = 仅多样性；默认 0.6

    向量已经 L2 归一化，所以点积 = 余弦相似度。
    """
    import numpy as np
    if len(candidates) <= top_k or top_k <= 0:
        return candidates

    q = np.asarray(query_vec, dtype=np.float32)
    cand_vecs = np.asarray([c[1] for c in candidates], dtype=np.float32)
    sim_to_query = cand_vecs @ q  # [n]

    selected: List[int] = []
    remaining = list(range(len(candidates)))

    while len(selected) < top_k and remaining:
        if not selected:
            # 第一个：纯按相关性
            best_local = int(np.argmax(sim_to_query[remaining]))
            best = remaining[best_local]
        else:
            # 后续：MMR 公式
            cand_vecs_rem = cand_vecs[remaining]                    # [m, d]
            cand_vecs_sel = cand_vecs[selected]                    # [s, d]
            # 每个候选与已选中的最大相似度
            sim_matrix = cand_vecs_rem @ cand_vecs_sel.T           # [m, s]
            max_sim_to_sel = sim_matrix.max(axis=1)                # [m]
            rel = sim_to_query[remaining]                          # [m]
            mmr_scores = lambda_rel * rel - (1.0 - lambda_rel) * max_sim_to_sel
            best_local = int(np.argmax(mmr_scores))
            best = remaining[best_local]
        selected.append(best)
        remaining.remove(best)

    return [candidates[i] for i in selected]


# ============================================================
# 2. 切分文本时记录每个 chunk 引用了哪些图片
# ============================================================
def chunk_text_with_image_refs(
    md_path: Path,
    chunk_size: int,
    overlap: int,
) -> Tuple[List[dict], Dict[int, List[str]]]:
    """返回:
        chunks: [{chunk_id, text, page, heading}, ...]
        chunk_images: {chunk_id: [filename, ...]}

    2026-09-02 修复 #4 缺陷：在切分前过滤 markdown 图片引用 `![...](images/xxx)`
    —— 避免 Ollama 把图片文件名（如 `8bf8cda...jpg`）当成实体名抽取出来。
    """
    raw_text = md_path.read_text(encoding="utf-8")

    # === 2026-09-02 修复 #4：过滤 markdown 图片引用 ===
    # 匹配 `![alt](images/xxx)` 或 `![alt](xxx)` 各种变体
    img_ref_pattern = re.compile(r"!\[[^\]]*\]\([^)\s]+\)")
    img_refs_before = len(img_ref_pattern.findall(raw_text))
    text = img_ref_pattern.sub("", raw_text)
    img_refs_after = len(img_ref_pattern.findall(text))
    if img_refs_before:
        print(f"[chunk] 过滤图片 markdown 引用: {img_refs_before} 个 → {img_refs_after} 个")

    # 根据 markdown 的实际语言自动选切分策略（避免硬编码 chinese 不适合英文文献）
    lang = tc.detect_language(text)
    strategy = {"zh": "chinese", "en": "english"}.get(lang, "universal")
    print(f"[切分] 自动检测语言 = {lang}，选用策略 = {strategy}（chunk_size={chunk_size}, overlap={overlap}）")
    splitter, _ = tc.build_splitter(strategy, chunk_size, overlap, lang=lang)

    # 先按 heading 分大段（同 pdf_text_index.build_text_kb 的 path B 思路）
    section_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    sections = []
    positions = [(m.start(), m.group(2).strip()) for m in section_pattern.finditer(text)]
    if not positions:
        sections = [("", 0, len(text))]
    else:
        if positions[0][0] > 0:
            sections.append(("", 0, positions[0][0]))
        for i, (pos, heading) in enumerate(positions):
            end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
            sections.append((heading, pos, end))

    # 对每个 section 切 chunk
    chunks = []
    cid = 0
    chunk_image_pos: List[Tuple[int, int, int]] = []   # (chunk_id, start, end) 字符区间
    for heading, s, e in sections:
        body = text[s:e].strip()
        if not body:
            continue
        # 找到 heading 行结束位置作为子区间起点
        if not heading:
            section_start = s
        else:
            # 跳过第一行（heading 自身）
            first_nl = text.find("\n", s)
            section_start = first_nl + 1 if first_nl != -1 and first_nl < e else s
        for sub in splitter(body):
            sub = sub.strip()
            if not sub:
                continue
            cid += 1
            # text_for_embedding：把章节标题前置，让 embedding 编码时也带上章节信号。
            #   - 用户搜"方法"时，method 章节下的 chunk 命中分数会显著提升
            #   - payload 里仍保留原始 text（用于回显展示），text_for_embedding 只用于编码
            #   - 加 "§" 前缀是约定俗成的章节标识，bge 能把它当结构信号
            text_for_emb = f"[§ {heading[:80]}] {sub}" if heading else sub
            chunks.append({
                "chunk_id": cid,
                "text": sub,
                "text_for_embedding": text_for_emb,
                "page": 0,
                "heading": heading[:80],
            })
            # 这个 chunk 在原文里的字符区间（近似）
            local_pos = body.find(sub)
            abs_start = section_start + (local_pos if local_pos != -1 else 0)
            abs_end = abs_start + len(sub)
            chunk_image_pos.append((cid, abs_start, abs_end))

    # 对每个图片，看它落在哪个 chunk 的区间里
    img_pattern_full = IMG_PATTERN
    img_locations: List[Tuple[str, int]] = []
    for m in img_pattern_full.finditer(text):
        img_locations.append((m.group(1), m.start()))

    chunk_images: Dict[int, List[str]] = {cid: [] for cid, _, _ in chunk_image_pos}
    for fname, pos in img_locations:
        # 找第一个 start <= pos <= end 的 chunk
        for cid, s, e in chunk_image_pos:
            if s <= pos <= e:
                chunk_images[cid].append(fname)
                break

    return chunks, chunk_images


# ============================================================
# 3. 构建统一知识库（text + image）到同一 Qdrant 集合
# ============================================================
def build_unified_kb(
    md_path: Path,
    collection: str,
    embedder: Embedder,
    chunk_size: int,
    overlap: int,
    qdrant_url: str,
    images_dir: Path,
    qdrant_api_key: str = None,
    build_bm25: bool = True,
) -> Tuple[int, int, List[str], Optional["BM25Index"]]:
    """返回 (text_chunks_n, image_points_n, headings, bm25_index)。

    bm25_index: 可选的 BM25 索引（--hybrid 时启用），为 None 表示未启用。
    headings: 文档去重后的章节列表，用于 query 改写时注入 LLM prompt。
    """
    chunks, chunk_images = chunk_text_with_image_refs(md_path, chunk_size, overlap)
    image_meta = parse_markdown_links(md_path)
    print(f"[解析] {len(chunks)} 个文本 chunk，{len(image_meta)} 张图片")

    # ----- 编码文本 -----
    print("[编码] 文本 chunk ...")
    t0 = time.time()
    # 用 text_for_embedding（带章节标题前缀）做编码，让 embedding 召回时也利用章节信号
    text_vecs = embedder.encode([c["text_for_embedding"] for c in chunks], is_query=False)
    print(f"[编码] 文本 {time.time() - t0:.1f}s")

    # ----- 编码图片（加强版：caption + heading + 段落上下文） -----
    img_records = []
    img_vecs_text = []
    for fname, meta in image_meta.items():
        # 拼一段更丰富的描述用于 embedding：
        #   [所属章节标题] + [图注] + [所在段落正文]
        #  这样 query 命中"§4.3 Ablation"或"kernel 比较"都能找到这张图
        parts = []
        if meta.get("heading"):
            parts.append(f"Section: {meta['heading']}")
        if meta["caption"]:
            parts.append(meta["caption"])
        if meta["context"]:
            parts.append(meta["context"][:500])
        embed_text = " ".join(parts) or fname
        img_records.append((fname, meta, embed_text))
    print(f"[编码] {len(img_records)} 张图片的图注+上下文 ...")
    t0 = time.time()
    if img_records:
        img_vecs = embedder.encode([r[2] for r in img_records], is_query=False)
    else:
        img_vecs = []
    print(f"[编码] 图片 {time.time() - t0:.1f}s")

    # ----- 写入 Qdrant -----
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    if client.collection_exists(collection):
        client.delete_collection(collection)
        print(f"[Qdrant] 删除旧集合 {collection}")
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
    )

    points: List[PointStruct] = []

    # text chunk 点
    for c, vec in zip(chunks, text_vecs):
        img_refs = chunk_images.get(c["chunk_id"], [])
        points.append(PointStruct(
            id=c["chunk_id"],
            vector=vec,
            payload={
                "type": "text",
                "text": c["text"],
                "chunk_id": c["chunk_id"],
                "heading": c["heading"],
                "image_refs": img_refs,
            },
        ))

    # image 点：id 从 100000 起，避免与 chunk id 冲突
    img_id_start = 100000
    for i, ((fname, meta, _), vec) in enumerate(zip(img_records, img_vecs)):
        points.append(PointStruct(
            id=img_id_start + i,
            vector=vec,
            payload={
                "type": "image",
                "filename": fname,
                "image_path": str(images_dir / fname) if images_dir.exists() else None,
                "caption": meta["caption"],
                "caption_kind": meta["caption_kind"],
                "context": meta["context"],
                "heading": meta.get("heading", ""),
            },
        ))

    client.upsert(collection_name=collection, points=points, wait=True)
    n_text = len(chunks)
    n_img = len(img_records)
    print(f"[Qdrant] 写入完成：{n_text} 文本 + {n_img} 图片 = {len(points)} 点\n")
    # 收集去重后的章节列表（用于后续 HyDE 改写 prompt 注入）
    headings: List[str] = []
    seen = set()
    for c in chunks:
        h = c.get("heading", "")
        if h and h not in seen:
            seen.add(h)
            headings.append(h)
    print(f"[解析] 文档共 {len(headings)} 个去重章节（用于 query 改写注入）")

    # ---- 4. 构建 BM25 索引（可选，用于 hybrid 检索） ----
    bm25_index = None
    if build_bm25:
        from bm25_index import build_bm25_from_chunks
        t0 = time.time()
        bm25_index = build_bm25_from_chunks(chunks)
        print(f"[BM25] 索引完成，耗时 {time.time() - t0:.1f}s（{len(chunks)} chunks）")
    return n_text, n_img, headings, bm25_index


# ============================================================
# 4. 检索：返回 Top-K 文本 + 关联图片
# ============================================================
def search_unified(
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    query: str,
    top_k: int,
    images_dir: Path,
    mmr_lambda: float = 0.6,
    reranker=None,
    text_recall_pool: int = 30,
    query_rewriter=None,
    sections=None,
    bm25_index=None,
):
    """检索流程：
      1. 可选用 query_rewriter（HyDE/Expansion）改写短 query
         sections: 文档章节列表，会注入到 LLM prompt 让其倾向用相关术语
      2. 用改写后的 query 编码，向量检索整个集合（多取候选用于 MMR）
      2.5. 可选 BM25 检索（hybrid 模式），用原始 query；与 bge-m3 走 RRF 融合
      3. 分离 text / image 命中
      4) text 命中可选走 reranker 重排（cross-encoder / llm），否则直接 top_k
      5) image 命中走 MMR 重排，避免相似图注集中在 Top-K
      6) 对每个 text 命中，把它的 image_refs 中的图片也展示出来
    """
    if not query.strip():
        return
    # ---- 1. Query 改写（短 query 召回不准时提升显著） ----
    effective_query = rewrite_with(query_rewriter, query, sections=sections)
    if effective_query != query:
        print(f"  [query 改写] 原 query ({len(query)} 字) -> 改写后 ({len(effective_query)} 字)")
        if "\n" in effective_query:
            # 多路 query（expansion 策略）
            for i, q in enumerate(effective_query.split("\n"), 1):
                print(f"    [{i}] {q[:80]}{'...' if len(q) > 80 else ''}")
        else:
            preview = effective_query[:120].replace("\n", " ")
            print(f"    -> {preview}{'...' if len(effective_query) > 120 else ''}")
        if sections:
            print(f"  [query 改写] 注入了 {len(sections)} 个章节作为 LLM 上下文")
    qvec = embedder.encode([effective_query], is_query=True)

    # 分两次查，确保两种类型都有足够的候选：
    #   1) 文本查询（type=text）：拿 recall_pool 候选，有 reranker 就多取
    #   2) 图片查询（type=image）：拿较大候选池供 MMR 重排
    text_limit = text_recall_pool if reranker is not None else top_k
    text_res = client.query_points(
        collection_name=collection,
        query=qvec[0],
        query_filter=Filter(must=[FieldCondition(
            key="type", match=MatchValue(value="text")
        )]),
        limit=text_limit,
        with_payload=True,
    ).points

    # ---- 2.5. BM25 检索 + RRF 融合（hybrid 模式）----
    bm25_top: List[Tuple[int, float]] = []
    if bm25_index is not None:
        # BM25 用原始 query（短 query 友好，且不依赖 HyDE 改写）
        bm25_top = bm25_index.query(query, top_n=text_limit)
        # 把 BM25 召回但 bge-m3 没召回的 chunk 补进 text_res
        dense_ids = {r.id for r in text_res}
        extra_ids = [cid for cid, _ in bm25_top if cid not in dense_ids]
        if extra_ids:
            extras = client.retrieve(
                collection_name=collection,
                ids=extra_ids,
                with_payload=True,
                with_vectors=False,
            )
            for r in extras:
                # 给 BM25-only 命中的点一个中性分数（不影响融合排名，只供展示）
                text_res.append(r)
        # 用 RRF 重新排序
        from bm25_index import rrf_fusion
        dense_rank = [(r.id, r.score) for r in text_res]   # 不严格按分数排，Qdrant 已按 cosine 排好
        fused = rrf_fusion(dense_rank, bm25_top, k=60)
        cid_to_res = {r.id: r for r in text_res}
        text_res = [cid_to_res[cid] for cid, _ in fused if cid in cid_to_res]
        print(f"  [hybrid] bge-m3={len(dense_rank)} BM25={len(bm25_top)} "
              f"RRF 融合后={len(text_res)}（前 3 个 chunk: {[r.id for r in text_res[:3]]}）")

    img_pool_size = max(top_k * 6, 30)
    img_res = client.query_points(
        collection_name=collection,
        query=qvec[0],
        query_filter=Filter(must=[FieldCondition(
            key="type", match=MatchValue(value="image")
        )]),
        limit=img_pool_size,
        with_payload=True,
        with_vectors=True,   # MMR 需要向量
    ).points

    # text 通道：可选 reranker
    text_hits_raw = []
    for r in text_res:
        h = dict(r.payload)
        h["_id"] = r.id
        h["score"] = r.score
        text_hits_raw.append(h)

    if reranker is not None:
        text_hits_dict = rerank_with(reranker, query, text_hits_raw, top_k=top_k)
        # 把 dict 形态转回类似 qdrant 的对象（保留字段访问兼容）
        text_hits = [
            type("Hit", (), {"id": h["_id"], "payload": h, "score": h.get("rerank_score", h["score"])})()
            for h in text_hits_dict
        ]
        text_tag = "（重排序后）"
    else:
        text_hits = text_res[:top_k]
        text_tag = ""

    # image 通道：MMR
    image_candidates = img_res
    cand_tuples = [
        (str(r.id), r.vector, r.score, r.payload) for r in image_candidates
    ]
    if cand_tuples:
        reranked = mmr_rerank(qvec[0], cand_tuples, top_k=top_k, lambda_rel=mmr_lambda)
        image_hits = [
            type("Hit", (), {"id": t[0], "vector": t[1], "score": t[2], "payload": t[3]})()
            for t in reranked
        ]
    else:
        image_hits = []

    print(f"\n  ===== 文本 Top-{len(text_hits)} {text_tag} =====")
    shown_images = set()
    for r in text_hits:
        p = r.payload
        preview = p["text"].replace("\n", " ")
        if len(preview) > 160:
            preview = preview[:160] + "..."
        loc = f"§{p['heading'][:30]}" if p.get("heading") else f"#{p['chunk_id']}"
        refs = p.get("image_refs", [])
        ref_str = f"  [引用 {len(refs)} 图]" if refs else ""
        if "rerank_score" in p:
            score_str = f"rerank={p['rerank_score']:.3f}  qdrant={p.get('score', 0):.3f}"
        else:
            score_str = f"score={r.score:.4f}"
        print(f"   [{loc:<35} #{p['chunk_id']:>3}]  {score_str}  {preview}{ref_str}")

        for fname in refs:
            if fname in shown_images:
                continue
            shown_images.add(fname)
            _print_image_card(fname, score=None, via="linked", images_dir=images_dir)

    mmr_tag = "（MMR 去重）" if mmr_lambda < 1.0 else "（纯相关）"
    print(f"\n  ===== 图片 Top-{len(image_hits)} {mmr_tag} =====")
    for r in image_hits:
        if r.payload["filename"] in shown_images:
            continue
        _print_image_card(r.payload["filename"], r.score, via="caption", images_dir=images_dir)


def _print_image_card(fname: str, score, via: str, images_dir: Path):
    meta = parse_markdown_links_cache.get(fname, {})
    caption = meta.get("caption", "")
    kind = meta.get("caption_kind", "none")
    img_path = images_dir / fname if images_dir else None
    exists = "[OK]" if img_path and img_path.exists() else "[缺失]"
    score_s = f"score={score:.4f}  " if score is not None else ""
    tag = "(直接命中)" if via == "caption" else "(通过文本引用)"
    print(f"    {exists} {score_s}{fname}  {tag}")
    if caption:
        print(f"        图注: {caption[:160]}")
    if img_path and img_path.exists():
        print(f"        路径: {img_path}")


# 给 _print_image_card 用的简单缓存
parse_markdown_links_cache: Dict[str, dict] = {}


# ============================================================
# 5. 主流程
# ============================================================
def main():
    args = {}
    for i in range(1, len(sys.argv), 2):
        if i + 1 < len(sys.argv):
            args[sys.argv[i]] = sys.argv[i + 1]

    pdf_path = args.get("--input", DEFAULT_PDF)
    collection = args.get("--collection", "pdf_unified_3dhgs")
    chunk_size = int(args.get("--chunk-size", DEFAULT_CHUNK_SIZE))
    overlap = int(args.get("--overlap", DEFAULT_OVERLAP))
    top_k = int(args.get("--top-k", DEFAULT_TOP_K))
    qdrant_url = args.get("--qdrant-url", DEFAULT_QDRANT_URL)
    qdrant_api_key = args.get("--qdrant-api-key", DEFAULT_QDRANT_API_KEY)
    skip_extract = "--skip-extract" in args
    no_mineru = "--no-mineru" in args
    model_key = args.get("--model", DEFAULT_MODEL_KEY)
    mmr_lambda = float(args.get("--mmr-lambda", "0.6"))
    rerank_method = args.get("--rerank", "cross")         # none / cross / llm
    text_recall_pool = int(args.get("--recall-pool", 30))
    rewrite_method = args.get("--rewrite", "hyde")        # none / hyde / expansion
    # 默认开启 Hybrid（BM25 + bge-m3 RRF 融合）；加 --no-hybrid 可关闭
    no_hybrid = "--no-hybrid" in args
    hybrid = (not no_hybrid)

    if not Path(pdf_path).exists():
        print(f"[ERROR] 找不到 PDF: {pdf_path}")
        sys.exit(1)
    if collection == "pdf_unified_3dhgs":
        collection = f"pdf_unified_{Path(pdf_path).stem}_{model_key}"

    print("=" * 60)
    print("  PDF -> 文本↔图片 关联知识库 -> 多模态检索")
    print("=" * 60)
    print(f"  PDF         : {pdf_path}")
    print(f"  集合        : {collection}")
    print(f"  抽取器      : {'MinerU+PyMuPDF' if not no_mineru else 'PyMuPDF'}")
    print(f"  模型        : {model_key}  ({MODEL_REGISTRY[model_key]['name']})")
    print(f"  chunk       : size={chunk_size}  overlap={overlap}  top_k={top_k}")
    print(f"  MMR lambda  : {mmr_lambda}  (1=纯相关, 0=纯多样)")
    print(f"  rerank      : {rerank_method}  (text_recall_pool={text_recall_pool})")
    print(f"  query rewrite: {rewrite_method}  (hyde=LLM 生成假设文档, expansion=多路扩展)")
    print(f"  hybrid      : {hybrid}  (BM25 + bge-m3 RRF 融合，--no-hybrid 关闭)")
    print(f"  Qdrant      : {qdrant_url}  (api_key={'<env/default>' if qdrant_api_key else '<none>'})")
    print()

    # 1. 抽取
    if not skip_extract:
        extract_pdf_smart(pdf_path, EXTRACTED_MD, IMAGES_DIR, use_mineru=not no_mineru)

    # 2. 模型 + 建库
    embedder = Embedder(model_key=model_key)
    # 预填充 _print_image_card 用到的缓存
    global parse_markdown_links_cache
    parse_markdown_links_cache = parse_markdown_links(EXTRACTED_MD)
    n_text, n_img, headings, bm25_index = build_unified_kb(
        EXTRACTED_MD, collection, embedder, chunk_size, overlap, qdrant_url, IMAGES_DIR, qdrant_api_key,
        build_bm25=hybrid,
    )

    # 3. 交互
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    reranker = get_reranker(rerank_method) if rerank_method != "none" else None
    # 3.1) Query 改写器（HyDE / Expansion，默认 hyde；缺 key 时自动回退 none）
    query_rewriter = get_rewriter(rewrite_method) if rewrite_method != "none" else None
    if rewrite_method != "none" and query_rewriter is None:
        print(f"[WARN] --rewrite {rewrite_method!r} 初始化失败（多半是缺 DeepSeek key），回退到原始 query")
        query_rewriter = None
    print(f"[就绪] 已索引 {n_text} 文本 + {n_img} 图片 + {len(headings)} 章节。quit/exit/Ctrl+C 退出。")
    try:
        while True:
            q = input("\n>>> ").strip()
            if not q:
                continue
            if q.lower() in {"quit", "exit", "q", "退出"}:
                print("bye.")
                break
            search_unified(client, collection, embedder, q, top_k, IMAGES_DIR,
                           mmr_lambda=mmr_lambda,
                           reranker=reranker, text_recall_pool=text_recall_pool,
                           query_rewriter=query_rewriter,
                           sections=headings,
                           bm25_index=bm25_index)
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")

    # client.delete_collection(collection)
    # print(f"[清理] 删除集合 {collection}")


if __name__ == "__main__":
    main()