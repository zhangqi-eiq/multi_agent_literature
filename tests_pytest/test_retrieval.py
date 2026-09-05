# -*- coding: utf-8 -*-
"""tests_pytest.test_retrieval
=============================
pytest 版检索测试 —— 对应 tests/test_self_check.py 的 [3][4] 嵌入 + 检索部分。

核心覆盖：
1. Embedder 编码维度（bge-m3 = 1024）
2. RRF（Reciprocal Rank Fusion）融合算法
3. 检索流水线（mock embedder，避免真的加载 bge-m3）

pytest 优势：
- **monkeypatch**：自动还原嵌入器的全局副作用
- **fixture 复用**：其他 conftest.py 里的 fake_llm_factory 可以直接 inject
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# 测试 1：RRF 融合（纯算法，不依赖任何外部模块）
# ---------------------------------------------------------------
class TestRRFFusion:
    """RRF 公式：score(doc) = Σ 1 / (k + rank_i)
    k=60 是常用默认值（Cormack et al. 2009）。
    """

    def test_single_source_returns_same_order(self):
        from agent_core.bm25_index import rrf_fusion

        dense = [("doc1", 0.9), ("doc2", 0.8), ("doc3", 0.7)]
        merged = rrf_fusion(dense_results=dense, k=60)
        assert [d for d, _ in merged] == ["doc1", "doc2", "doc3"]

    def test_two_sources_complementary(self):
        """doc1 在 dense 第一，doc2 在 bm25 第一 → 融合后两者都该在顶部。"""
        from agent_core.bm25_index import rrf_fusion

        dense = [("doc1", 0.9), ("doc3", 0.7)]
        bm25 = [("doc2", 0.8), ("doc3", 0.6)]
        merged = rrf_fusion(dense_results=dense, bm25_results=bm25, k=60)
        doc_ids = [d for d, _ in merged]
        # doc3 在两边都出现 → 应排第一（双源加分）
        assert doc_ids[0] == "doc3"
        assert "doc1" in doc_ids[:2]
        assert "doc2" in doc_ids[:2]

    def test_doc_in_only_one_source_still_ranked(self):
        from agent_core.bm25_index import rrf_fusion

        dense = [("doc1", 0.9), ("doc2", 0.5)]
        bm25 = [("doc3", 0.95)]
        merged = rrf_fusion(dense_results=dense, bm25_results=bm25, k=60)
        doc_ids = [d for d, _ in merged]
        assert "doc3" in doc_ids  # 即使只在 bm25 里也应被召回

    @pytest.mark.parametrize("k", [30, 60, 100])
    def test_k_parameter_does_not_break(self, k):
        """k 在常用范围内都能跑通。"""
        from agent_core.bm25_index import rrf_fusion

        dense = [("doc1", 0.9), ("doc2", 0.8)]
        merged = rrf_fusion(dense_results=dense, k=k)
        assert len(merged) == 2


# ---------------------------------------------------------------
# 测试 2：Embedder 包装层（mock 掉 bge-m3，避免真的加载 2.3GB）
# ---------------------------------------------------------------
class TestEmbedderWrapper:
    def test_encode_returns_ndarray(self, monkeypatch):
        """Embedder.encode() 返回 np.ndarray，shape = (n, 1024)。"""
        from retrieval.embedder import BgeM3Embedder

        # mock 掉 sentence_transformers，避免真加载
        fake_st = MagicMock()
        fake_st.encode.return_value = np.random.rand(3, 1024).astype(np.float32)

        monkeypatch.setattr(
            "retrieval.embedder.SentenceTransformer",
            MagicMock(return_value=fake_st),
        )

        embedder = BgeM3Embedder(local_dir="./fake/path")
        vecs = embedder.encode(["测试", "hello", "world"], is_query=True)

        assert isinstance(vecs, np.ndarray)
        assert vecs.shape == (3, 1024)
        assert vecs.dtype == np.float32

    def test_is_query_adds_instruction(self, monkeypatch):
        """bge-m3 对 query 要加指令前缀（'Represent this sentence...'）。"""
        from retrieval.embedder import BgeM3Embedder

        captured = {}

        def fake_encode(texts, **_):
            captured["texts"] = texts
            return np.random.rand(len(texts), 1024).astype(np.float32)

        fake_st = MagicMock()
        fake_st.encode = fake_encode

        monkeypatch.setattr(
            "retrieval.embedder.SentenceTransformer",
            MagicMock(return_value=fake_st),
        )

        embedder = BgeM3Embedder(local_dir="./fake/path")
        embedder.encode(["3DGS 是什么"], is_query=True)
        # query 模式下应有指令前缀
        assert captured["texts"][0] != "3DGS 是什么"


# ---------------------------------------------------------------
# 测试 3：检索流水线（端到端，用 mock）
# ---------------------------------------------------------------
class TestRetrievalPipeline:
    """对 retrieval_pipeline.run() 做 mock 测试。"""

    def test_pipeline_returns_top_n(self, monkeypatch):
        from retrieval.retrieval_pipeline import RetrievalPipeline

        # mock embedder
        monkeypatch.setattr(
            "retrieval.retrieval_pipeline.BgeM3Embedder",
            MagicMock(),
        )

        # mock Qdrant store
        fake_hits = [
            MagicMock(paper_stem="contextgs", score=0.92, payload={"title": "ContextGS"}),
            MagicMock(paper_stem="scaffold_gs", score=0.85, payload={"title": "Scaffold-GS"}),
        ]
        fake_qdrant = MagicMock()
        fake_qdrant.search.return_value = fake_hits
        monkeypatch.setattr(
            "retrieval.retrieval_pipeline.QdrantVectorStore",
            MagicMock(return_value=fake_qdrant),
        )

        # mock BM25
        fake_bm25 = MagicMock()
        fake_bm25.search.return_value = [("contextgs", 0.7)]
        monkeypatch.setattr(
            "retrieval.retrieval_pipeline.BM25Index",
            MagicMock(return_value=fake_bm25),
        )

        pipe = RetrievalPipeline(collection="agent_graph_test")
        hits = pipe.run("3DGS 压缩", top_k=2)
        assert len(hits) <= 2
