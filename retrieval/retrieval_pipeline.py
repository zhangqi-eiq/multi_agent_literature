# -*- coding: utf-8 -*-
"""
retrieval.retrieval_pipeline
=============================
**核心检索流水线**。完整复现需求文档 §2 的多阶段打分流程：

    ┌─────────────────────────────────────────────────────────────┐
    │ Stage 1  粗检索 (Coarse)                                     │
    │   - 字段：title / abstract / keywords                         │
    │   - 关键词命中：+0.09 / 个                                    │
    │   - 向量余弦：cos(query, joined_text)                         │
    │   - 总分 = keyword_score + cosine_score                       │
    │   - 总分 ≥ 0.45 的文章进入【细检索池】                         │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │ Stage 2  排序 + 分层                                          │
    │   - 按粗检索分数降序                                          │
    │   - 分数最高的前 20% 直接进入细检索                            │
    │   - 后 80% 还要再做一次细检索才算正式候选                       │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │ Stage 3  细检索 (Fine)                                        │
    │   - 字段：extracted.md 的 chunk                               │
    │   - 命中相似度 > 0.5 的 chunk：+0.1 / 个                       │
    │   - 累加到该文章的 cumulative_score                            │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │ Stage 4  截断                                                 │
    │   - 保留累计分数最高的前 80% 文章                              │
    └─────────────────────────────────────────────────────────────┘
                              ↓
    ┌─────────────────────────────────────────────────────────────┐
    │ Stage 5  全文过滤                                             │
    │   - 对剩下文章做"全文"级细检索                                 │
    │   - 相似度 > 0.5 的 chunk 不足 10 个 → 剔除                    │
    │   - 否则保留                                                   │
    └─────────────────────────────────────────────────────────────┘

入口 ``RetrievalPipeline.run(query) -> List[RetrievalHit]``，
返回按 cumulative_score 倒序的结果。
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .embedder import Embedder
from .text_chunker import Chunk, chunk_markdown_file
from .vector_store import Hit, QdrantStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 配置常量（与需求文档一致）
# ---------------------------------------------------------------------------
KW_HIT_SCORE = 0.09            # 每个关键词命中 +0.09
VECTOR_WEIGHT = 1.0            # 余弦直接相加，不额外缩放
COARSE_THRESHOLD = 0.45        # 粗检索总分 ≥ 0.45 才进入细检索池
TOP_PERCENT_DIRECT = 0.20      # 前 20% 直接进入细检索（不做细检索也算候选）
KEEP_PERCENT_AFTER_FINE = 0.80 # 细检索后保留前 80%
FINE_SIM_THRESHOLD = 0.5       # 细检索相似度阈值
FINE_HIT_SCORE = 0.1           # 每个细检索命中 +0.1
FULL_TEXT_MIN_CHUNKS = 10      # 全文过滤阈值


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class PaperCandidate:
    """单篇文章在流水线中的累积状态。"""

    paper_stem: str
    paper_title: str = ""
    paper_keywords: List[str] = field(default_factory=list)
    paper_abstract: str = ""
    paper_path: str = ""
    md_path: str = ""

    # 阶段分数
    keyword_score: float = 0.0
    vector_score: float = 0.0
    coarse_total: float = 0.0          # keyword_score + vector_score

    fine_hit_count: int = 0            # 细检索命中 chunk 数
    full_text_hit_count: int = 0       # 全文过滤 chunk 数

    cumulative_score: float = 0.0      # 最终累计分数

    # 元信息
    passed_coarse: bool = False
    is_top_percent: bool = False       # 粗检索前 20%
    kept_after_fine: bool = False
    kept_after_full_text: bool = False

    fine_hits: List[Hit] = field(default_factory=list)
    full_text_hits: List[Hit] = field(default_factory=list)


@dataclass
class RetrievalHit:
    """最终对外返回的命中。"""

    paper_stem: str
    title: str
    abstract: str
    keywords: List[str]
    paper_path: str
    md_path: str
    cumulative_score: float
    keyword_score: float
    vector_score: float
    fine_hit_count: int
    full_text_hit_count: int
    fine_chunks: List[str] = field(default_factory=list)  # top 若干 chunk 文本


# ---------------------------------------------------------------------------
# 第三层知识库（最小化）：从 knowledge_base.json + pdf 目录拼装 PaperCandidate
# ---------------------------------------------------------------------------
class PaperRegistry:
    """
    文章元信息注册表。

    数据来源：
        1. 优先读 ``output_dir/knowledge_base.json``（旧工程的第三层 JSON）
        2. 兜底：扫 ``parsed_pdf_dir`` 下的子目录

    这里只关心粗检索阶段需要的字段：title / abstract / keywords / md_path /
    paper_path。
    """

    def __init__(self, parsed_pdf_dir: Path, knowledge_base_path: Optional[Path] = None):
        self.parsed_pdf_dir = Path(parsed_pdf_dir)
        self.knowledge_base_path = Path(knowledge_base_path) if knowledge_base_path else None
        self.papers: List[PaperCandidate] = []
        self._load()

    def _load(self) -> None:
        kb: Dict[str, Dict[str, Any]] = {}
        if self.knowledge_base_path and self.knowledge_base_path.exists():
            try:
                import json
                kb = json.loads(self.knowledge_base_path.read_text(encoding="utf-8"))
                # paper_count 是统计字段，跳过
                kb = {k: v for k, v in kb.items() if k != "paper_count"}
                logger.info(f"[registry] 从 knowledge_base.json 读取 {len(kb)} 篇")
            except Exception as e:
                logger.warning(f"[registry] 读 knowledge_base.json 失败: {e}")

        # 扫已解析目录
        if not self.parsed_pdf_dir or not self.parsed_pdf_dir.exists():
            logger.info(f"[registry] parsed_pdf_dir 不存在：{self.parsed_pdf_dir}")
            return

        # 兜底：尝试从相邻的 user_pdf 目录找原始 PDF（v2 默认布局）
        sibling_pdf_dir = self.parsed_pdf_dir.parent / "user_pdf"
        sibling_pdf_dir = sibling_pdf_dir if sibling_pdf_dir.exists() else None

        for sub in sorted(self.parsed_pdf_dir.iterdir()):
            if not sub.is_dir():
                continue
            stem = sub.name
            md_file = sub / "extracted.md"
            if not md_file.exists():
                continue
            meta = kb.get(f"{stem}.pdf", {})

            # 兜底 paper_path：先看 KB，再看 sibling test_pdf
            paper_path = meta.get("paper_path") or ""
            if not paper_path and sibling_pdf_dir:
                candidate_pdf = sibling_pdf_dir / f"{stem}.pdf"
                if candidate_pdf.exists():
                    paper_path = str(candidate_pdf)

            cand = PaperCandidate(
                paper_stem=stem,
                paper_title=meta.get("title") or stem,
                paper_keywords=list(meta.get("keywords") or []),
                paper_abstract=meta.get("abstract") or "",
                paper_path=paper_path,
                md_path=str(md_file),
            )
            # 没在 KB 的也保留（用文件名做 title）
            self.papers.append(cand)

        logger.info(f"[registry] 共 {len(self.papers)} 篇候选论文")

    # ------------------------------------------------------------------
    # 检索所需字段拼装
    # ------------------------------------------------------------------
    def joined_field_text(self, cand: PaperCandidate) -> str:
        """粗检索字段拼接：title + abstract + keywords。"""
        kw = " ".join(cand.paper_keywords) if cand.paper_keywords else ""
        return f"{cand.paper_title}\n{cand.paper_abstract}\n{kw}".strip()


# ---------------------------------------------------------------------------
# 流水线主类
# ---------------------------------------------------------------------------
class RetrievalPipeline:
    """
    多阶段检索流水线。

    使用::

        pipe = RetrievalPipeline(embedder, store, registry)
        hits = pipe.run("帮我找找 3D Gaussian Splatting 压缩方面的文章")
    """

    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        registry: PaperRegistry,
        model_key: str = "multi",
        chunk_size_chars: int = 600,
    ):
        self.embedder = embedder
        self.store = store
        self.registry = registry
        self.model_key = model_key
        self.chunk_size_chars = chunk_size_chars
        # 缓存：paper_stem -> List[Chunk]
        self._chunk_cache: Dict[str, List[Chunk]] = {}

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------
    def run(self, query: str, top_k: Optional[int] = None) -> List[RetrievalHit]:
        """
        执行完整 5 阶段检索。

        Args:
            query: 用户原始检索语（已经过主控清洗）。
            top_k: 截断到前 k 个，None 表示全部返回。

        Returns:
            按 cumulative_score 降序的命中列表。
        """
        if not self.registry.papers:
            logger.warning("[pipeline] 候选论文为空，跳过检索")
            return []

        query = (query or "").strip()
        if not query:
            return []

        logger.info(f"[pipeline] query='{query}', 候选 {len(self.registry.papers)} 篇")

        # 提取查询关键词
        keywords = self._extract_keywords(query)

        # 编码 query
        qvec = self.embedder.encode([query], is_query=True)[0]

        # ---------------- Stage 1: 粗检索 ----------------
        scored: List[PaperCandidate] = []
        for cand in self.registry.papers:
            # 关键词打分
            kw_score = self._keyword_score(cand, keywords)
            # 向量打分：与 (title + abstract + keywords) 文本的余弦
            cand_text = self.registry.joined_field_text(cand)
            if cand_text:
                cvec = self.embedder.encode([cand_text[:2000]], is_query=False)[0]
                vec_score = self._cosine(qvec, cvec)
            else:
                vec_score = 0.0
            cand.keyword_score = kw_score
            cand.vector_score = vec_score
            cand.coarse_total = kw_score + vec_score
            if cand.coarse_total >= COARSE_THRESHOLD:
                cand.passed_coarse = True
                scored.append(cand)

        if not scored:
            logger.info("[pipeline] 粗检索无候选")
            return []

        # ---------------- Stage 2: 分层 ----------------
        scored.sort(key=lambda c: c.coarse_total, reverse=True)
        n_top = max(1, math.ceil(len(scored) * TOP_PERCENT_DIRECT))
        for i, c in enumerate(scored):
            c.is_top_percent = i < n_top

        # ---------------- Stage 3: 细检索 ----------------
        # 只有 (非前 20%) 才需要细检索；前 20% 直接给满分细检索分 (视为已通过)
        for cand in scored:
            if cand.is_top_percent:
                # 前 20% 不做细检索，给一个固定的细检索分
                cand.cumulative_score = cand.coarse_total + 0.5
                cand.kept_after_fine = True
                continue

            hits = self._fine_search(cand, qvec)
            cand.fine_hits = hits
            cand.fine_hit_count = len(hits)
            fine_score = len(hits) * FINE_HIT_SCORE
            cand.cumulative_score = cand.coarse_total + fine_score
            cand.kept_after_fine = cand.cumulative_score > 0

        # ---------------- Stage 4: 保留前 80% ----------------
        pool = [c for c in scored if c.kept_after_fine]
        pool.sort(key=lambda c: c.cumulative_score, reverse=True)
        n_keep = max(1, math.ceil(len(pool) * KEEP_PERCENT_AFTER_FINE))
        keep = set(id(c) for c in pool[:n_keep])

        # ---------------- Stage 5: 全文过滤 ----------------
        survivors: List[PaperCandidate] = []
        for cand in scored:
            if id(cand) not in keep:
                continue
            hits = self._fine_search(cand, qvec)
            cand.full_text_hits = hits
            cand.full_text_hit_count = len(hits)
            if len(hits) >= FULL_TEXT_MIN_CHUNKS:
                cand.kept_after_full_text = True
                survivors.append(cand)
            else:
                logger.debug(
                    f"[pipeline] {cand.paper_stem} 全文命中 {len(hits)} < {FULL_TEXT_MIN_CHUNKS}, 剔除"
                )

        # ---------------- 输出 ----------------
        survivors.sort(key=lambda c: c.cumulative_score, reverse=True)
        if top_k:
            survivors = survivors[:top_k]

        results = [self._to_hit(c) for c in survivors]
        logger.info(f"[pipeline] 最终返回 {len(results)} 篇")
        return results

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------
    def _keyword_score(self, cand: PaperCandidate, keywords: List[str]) -> float:
        """每个关键词命中 +0.09（命中 = 出现在 title/abstract/keywords 任一）。"""
        if not keywords:
            return 0.0
        text = " ".join([
            cand.paper_title or "",
            cand.paper_abstract or "",
            " ".join(cand.paper_keywords or []),
        ]).lower()
        hits = sum(1 for kw in keywords if kw and kw.lower() in text)
        return hits * KW_HIT_SCORE

    def _extract_keywords(self, query: str) -> List[str]:
        """提取关键词：中文按 2~4 字 ngram，英文按空格分词。"""
        q = (query or "").strip()
        if not q:
            return []

        # 简易判断：是否含 CJK
        has_cjk = any("一" <= ch <= "鿿" for ch in q)
        if has_cjk:
            # 去掉标点与空白
            q2 = re.sub(r"[\s\.,;:!?\"'()\[\]{}<>，。；：！？”’‘【】《》、·\-]+", " ", q)
            tokens: List[str] = []
            # 2~4 字 ngram
            chars = [c for c in q2 if c.strip()]
            for n in (2, 3, 4):
                for i in range(0, max(0, len(chars) - n + 1)):
                    tok = "".join(chars[i : i + n])
                    if tok:
                        tokens.append(tok)
            # 去重保序
            seen, out = set(), []
            for t in tokens:
                if t not in seen:
                    seen.add(t)
                    out.append(t)
            return out
        else:
            return [w for w in re.split(r"[\s,;]+", q.lower()) if w]

    def _cosine(self, a: List[float], b: List[float]) -> float:
        # 由于 embedder 已 L2 normalize，点积 = 余弦
        if not a or not b or len(a) != len(b):
            return 0.0
        return float(sum(x * y for x, y in zip(a, b)))

    def _get_chunks(self, cand: PaperCandidate) -> List[Chunk]:
        """读 md 切 chunk，缓存。"""
        if cand.paper_stem in self._chunk_cache:
            return self._chunk_cache[cand.paper_stem]
        if not cand.md_path or not Path(cand.md_path).exists():
            self._chunk_cache[cand.paper_stem] = []
            return []
        chunks = chunk_markdown_file(Path(cand.md_path), chunk_size_chars=self.chunk_size_chars)
        self._chunk_cache[cand.paper_stem] = chunks
        return chunks

    def _fine_search(self, cand: PaperCandidate, qvec: List[float], top_k: int = 20) -> List[Hit]:
        """
        细检索：在该文章所有 chunk 上做相似度判断，> FINE_SIM_THRESHOLD 视为命中。

        这里有两种实现：
            A. 已有 Qdrant 索引 → 直接查
            B. 没有 → 实时切 + 编码 + 计算（耗时但可用）
        """
        coll = self.store.collection_name(cand.paper_stem, self.model_key)
        hits: List[Hit] = []

        if self.store.available and self.store.client.collection_exists(coll):
            # ---- 路径 A：用 Qdrant 索引 ----
            res = self.store.client.query_points(
                collection_name=coll,
                query=qvec,
                limit=top_k,
                with_payload=True,
                score_threshold=FINE_SIM_THRESHOLD,
            ).points
            for r in res:
                p = r.payload or {}
                hits.append(
                    Hit(
                        paper=cand.paper_stem,
                        chunk_id=int(p.get("chunk_id", 0)),
                        text=p.get("text", ""),
                        score=float(r.score or 0.0),
                        section=p.get("section", ""),
                    )
                )
        else:
            # ---- 路径 B：实时切 + 编码 ----
            chunks = self._get_chunks(cand)
            if not chunks:
                return []
            texts = [c.text for c in chunks]
            vecs = self.embedder.encode(texts, is_query=False)
            for c, v in zip(chunks, vecs):
                score = self._cosine(qvec, v)
                if score >= FINE_SIM_THRESHOLD:
                    hits.append(
                        Hit(
                            paper=cand.paper_stem,
                            chunk_id=c.chunk_id,
                            text=c.text,
                            score=score,
                            section=c.section,
                        )
                    )
            hits.sort(key=lambda h: h.score, reverse=True)
            hits = hits[:top_k]

        return hits

    def _to_hit(self, cand: PaperCandidate) -> RetrievalHit:
        return RetrievalHit(
            paper_stem=cand.paper_stem,
            title=cand.paper_title,
            abstract=cand.paper_abstract,
            keywords=cand.paper_keywords,
            paper_path=cand.paper_path,
            md_path=cand.md_path,
            cumulative_score=round(cand.cumulative_score, 4),
            keyword_score=round(cand.keyword_score, 4),
            vector_score=round(cand.vector_score, 4),
            fine_hit_count=cand.fine_hit_count,
            full_text_hit_count=cand.full_text_hit_count,
            fine_chunks=[h.text[:200] for h in cand.fine_hits[:5]],
        )
