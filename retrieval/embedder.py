# -*- coding: utf-8 -*-
"""
retrieval.embedder
==================
Sentence-Transformers embedding 客户端。

与 qdrant 工程保持一致，使用 ``paraphrase-multilingual-MiniLM-L12-v2``
作为默认模型（中英混合 OK，384 维，启动快）。

支持 ``is_query=True`` 时自动添加 BGE 风格前缀；本工程对所有 sentence-
transformer 模型都使用同一前缀，对结果影响很小，但保持可解释。
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import List, Optional

# 国内镜像：避免 transformers 去 HF 官方拉模型超时
# 注意：仅在用户未设置 HF_HUB_OFFLINE=1 时才用镜像，避免离线模式下还试图联网
if os.environ.get("HF_HUB_OFFLINE", "").lower() not in ("1", "true", "yes"):
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

logger = logging.getLogger(__name__)

# 默认查询前缀（BGE 风格，对 sentence-transformer 影响较小）
_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """
    句向量编码器。

    Args:
        model_name: sentence-transformers hub 上的模型 id，
                     默认 ``paraphrase-multilingual-MiniLM-L12-v2``。
        device:     ``cuda`` / ``cpu``；None 时自动选。
    """

    def __init__(
        self,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"[embedder] loading {model_name} on {self.device}")
            self.model = SentenceTransformer(model_name, device=self.device)
            # sentence-transformers 4.x 重命名为 get_embedding_dimension
            getter = getattr(self.model, "get_embedding_dimension", None) or getattr(
                self.model, "get_sentence_embedding_dimension", None
            )
            self.dim = int(getter())
            logger.info(f"[embedder] ready, dim={self.dim}")
        except Exception as e:  # noqa: BLE001
            logger.error(f"[embedder] 加载 {model_name} 失败: {e}")
            raise

    def encode(self, texts: List[str], is_query: bool = False, batch_size: int = 32) -> List[List[float]]:
        """
        编码文本为向量（已 L2 normalize，余弦 = 点积）。

        Args:
            texts: 待编码文本列表。
            is_query: True 时添加检索前缀。
            batch_size: sentence-transformer 内部 batch。

        Returns:
            ``List[List[float]]``，每个向量长度 ``self.dim``。
        """
        if not texts:
            return []
        if is_query:
            texts = [_QUERY_PREFIX + (t or "") for t in texts]

        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()


# ---------------------------------------------------------------------------
# 模块级单例：避免重复加载模型
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def get_embedder(model_name: str = "paraphrase-multilingual-MiniLM-L12-v2") -> Embedder:
    """进程级单例 Embedder。"""
    return Embedder(model_name=model_name)
