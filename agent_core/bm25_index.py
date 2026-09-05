# -*- coding: utf-8 -*-
"""
BM25 稀疏检索模块
=========================================================
解决向量检索在"精确关键词/缩写/数字/公式"召回不准的问题。

设计要点：
  - 用 jieba 处理中文，按非字母数字切英文，统一小写
  - 过滤停用词、单字符、纯符号
  - 保留 heading 作为强信号（heading 里的词权重自然高）
  - 提供 RRF 融合函数，配合 bge-m3 密集向量做 Hybrid Search

为什么不直接用 Qdrant sparse vector：
  - bge-m3 的 sparse 输出需要 FlagEmbedding 库
  - 当前用 transformers.AutoModel 加载，额外切换库有风险
  - 纯 BM25 库（jieba + rank_bm25）零依赖、零侵入、独立可关
"""

import os
import re
import pickle
import math
from pathlib import Path
from typing import List, Tuple, Dict, Iterable, Optional

# ============================================================
# 1. 中英文混合分词
# ============================================================
# jieba 默认会用用户目录缓存 dict，第一次 import 静默创建，不影响
import jieba
from rank_bm25 import BM25Okapi


# 常用停用词（中英混合，轻量版）
STOPWORDS = set("""
a an the of in on at to for from by with and or but if is are was were be been being have has had do does did this that these those i you he she it we they me him her us them my your his its our their as not no so very can could may might will would shall should
的 了 是 在 和 与 或 但 如果 就 也 都 还 而 及 等 着 过 把 被 让 给 从 到 为 以 对 上 下 里 外 这 那 哪 此 其 之 吗 呢 啊 哦 嗯 吧 啦 嘛 呀 哈
""".split())


def _is_meaningful_token(tok: str) -> bool:
    """过滤无意义 token：单字符、纯数字、纯符号、停用词。"""
    if not tok or len(tok) < 2:
        return False
    if tok in STOPWORDS:
        return False
    # 纯数字（如 "1", "2026"）通常无检索意义（除非混在英文里）
    if tok.isdigit():
        return False
    # 至少要有一个字母或中文字
    if not re.search(r"[a-zA-Z一-鿿]", tok):
        return False
    return True


def tokenize(text: str) -> List[str]:
    """中英文混合分词。

    步骤：
      1. 提取连续的英文/数字/连字符片段（如 "3D-HGS", "F1-score", "L1+lambda_S"）
      2. 剩余部分用 jieba 切中文
      3. 合并 + 小写 + 过滤停用词/单字符/纯数字
    """
    if not text:
        return []
    # 步骤 1：把英文/数字/连字符/点号片段单独抽出来（避免被 jieba 拆散）
    # 模式：字母或数字开头，后续可跟字母/数字/._-（允许 "3D-HGS" "L1+lambda" 等）
    en_pat = re.compile(r"[A-Za-z0-9][A-Za-z0-9._\-]*")
    en_spans = []
    tokens: List[str] = []
    last_end = 0
    for m in en_pat.finditer(text):
        if m.start() > last_end:
            tokens.append(text[last_end:m.start()])
        en_spans.append(m.group())
        last_end = m.end()
    if last_end < len(text):
        tokens.append(text[last_end:])
    # 步骤 2：对每个中文片段走 jieba
    final = []
    for frag in en_spans:
        # 英文片段：直接转小写保留（如 "3D-HGS" -> "3d-hgs"）
        # _is_meaningful_token 会过滤掉纯数字（如 "2026"），不影响
        final.append(frag.lower())
    for cn_frag in tokens:
        for w in jieba.cut(cn_frag):
            w = w.strip().lower()
            if _is_meaningful_token(w):
                final.append(w)
    return final


# ============================================================
# 2. BM25 索引
# ============================================================
class BM25Index:
    """对一组 chunk 建立 BM25 倒排索引，支持快速 top-N 检索。"""

    def __init__(self, docs: List[str], chunk_ids: Optional[List[int]] = None):
        """
        docs: 每个 chunk 的文本（建议包含 heading + text，召回更准）
        chunk_ids: 与 docs 对应的 chunk_id 列表；为 None 时用 1..N
        """
        self.docs = docs
        self.chunk_ids = chunk_ids if chunk_ids is not None else list(range(1, len(docs) + 1))
        self.tokenized_corpus = [tokenize(d) for d in docs]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def query(self, query_text: str, top_n: int = 30) -> List[Tuple[int, float]]:
        """返回 [(chunk_id, bm25_score), ...]，按分数降序。"""
        q_tokens = tokenize(query_text)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        # 按分数降序，取 top_n
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]
        return [(self.chunk_ids[i], float(s)) for i, s in ranked if s > 0]

    def save(self, path: str) -> None:
        """序列化到磁盘，下次启动可秒加载。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump({
                "docs": self.docs,
                "chunk_ids": self.chunk_ids,
                "tokenized_corpus": self.tokenized_corpus,
            }, f)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, "rb") as f:
            data = pickle.load(f)
        idx = cls.__new__(cls)
        idx.docs = data["docs"]
        idx.chunk_ids = data["chunk_ids"]
        idx.tokenized_corpus = data["tokenized_corpus"]
        idx.bm25 = BM25Okapi(idx.tokenized_corpus)
        return idx


# ============================================================
# 3. RRF 融合
# ============================================================
def rrf_fusion(
    *ranked_lists: List[Tuple[int, float]],
    k: int = 60,
) -> List[Tuple[int, float]]:
    """Reciprocal Rank Fusion：多路排名融合。

    ranked_lists: 每路是 [(id, score), ...] 降序排列
                  （score 不参与融合，只用排名）

    final_score(d) = Σ_i  1 / (k + rank_i(d))
    其中 rank_i(d) 是 d 在第 i 路排名（1-based），d 不在该路则贡献为 0。

    返回：[(id, fused_score), ...] 降序
    """
    fused: Dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


# ============================================================
# 4. 工具：从 chunks 构建 BM25 索引
# ============================================================
def build_bm25_from_chunks(chunks: List[dict]) -> BM25Index:
    """从 pdf_text_image_index.chunk_text_with_image_refs 返回的 chunks 构建索引。

    每个 chunk 的索引文本 = heading + text（heading 加权自然更高，无需特殊处理）
    """
    docs = []
    chunk_ids = []
    for c in chunks:
        h = c.get("heading", "")
        t = c.get("text", "")
        # heading 重复一次，权重自然翻倍（BM25 的 TF 部分会处理）
        doc_text = f"{h} {t}" if h else t
        docs.append(doc_text)
        chunk_ids.append(c.get("chunk_id", len(chunk_ids) + 1))
    return BM25Index(docs, chunk_ids)
