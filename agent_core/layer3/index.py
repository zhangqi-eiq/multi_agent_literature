# -*- coding: utf-8 -*-
"""
Layer 3 JSON 索引的 CRUD
=========================================================
单文件 JSON：
  {
    "文献数量": n,
    "ContextGS": { ... paper fields ... },
    "depth_any_v2": { ... },
    ...
  }

设计参考：docs/graphrag_implementation.md § C.4
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


def paper_key_from_filename(pdf_path: Path) -> str:
    """PDF 文件名 → 第三层 JSON 字典 key。

    例: 'ContextGS.pdf' → 'contextgs'
        'depth_any_v2.pdf' → 'depth_any_v2'
    """
    return pdf_path.stem.lower().replace(" ", "_")


# ============================================================
# 中英术语同义词映射（用于 match_query 模糊匹配）
# ============================================================
TERM_SYNONYMS: Dict[str, List[str]] = {
    # 3D Gaussian Splatting 相关
    "高斯泼溅": ["3DGS", "3D Gaussian Splatting", "3D-GS", "splatting", "Gaussian"],
    "泼溅": ["splatting"],
    "gs": ["Gaussian Splatting"],
    "压缩": ["compact", "compression", "compactness"],
    "上下文": ["context", "contextual"],
    "分布式": ["distributed", "consensus"],

    # Depth estimation 相关
    "深度估计": ["depth estimation", "monocular depth", "depth"],
    "单目": ["monocular"],
    "基础模型": ["foundation model", "base model", "foundation"],

    # 3D 重建相关
    "重建": ["reconstruction"],
    "新视角合成": ["novel view synthesis", "NVS"],
    "神经渲染": ["neural rendering", "neural radiance fields", "nerf"],

    # 扩散模型
    "扩散": ["diffusion"],
    "潜在": ["latent"],
    "潜在扩散": ["latent diffusion"],

    # 通用
    "深度学习": ["deep learning"],
    "神经网络": ["neural network"],
    "对比": ["compare", "comparison"],
    "实验": ["experiment", "experimental"],
}


# 默认搜索字段（包含"细分领域"等所有元数据）
_SEARCH_FIELDS = [
    "标题", "作者", "关键词", "细分领域",
    "论文主要方法", "摘要", "性能指标总结",
]


def _expand_keywords(keywords: List[str]) -> List[str]:
    """扩展关键词：把中文术语转成英文同义词（中→英、英→中双向）。"""
    expanded = set()
    for kw in keywords:
        expanded.add(kw)
        kw_lower = kw.lower()
        # 中 → 英
        for cn_term, en_terms in TERM_SYNONYMS.items():
            if cn_term.lower() in kw_lower:
                expanded.update(en_terms)
        # 英 → 中
        for cn_term, en_terms in TERM_SYNONYMS.items():
            for en_term in en_terms:
                if en_term.lower() in kw_lower:
                    expanded.add(cn_term)
    return list(expanded)


# ============================================================
# Fuzzy match（拼写错误容忍，bigram+trigram 混合 Jaccard）
# ============================================================
# 注：这里**不**扩展同义词词典，只加拼写错误容忍。
# 区别于 TERM_SYNONYMS（语义层），fuzzy match 解决"打字打错"问题。
#
# 为什么用 bigram+trigram 混合？
#   - 纯 trigram：漏 1 字符会破坏 2 个相邻 trigram，Jaccard 分数掉得快
#   - 纯 bigram：太宽松，长词容易误命中
#   - 混合：取两者并集，容忍漏字符同时控制误命中
def _ngrams(s: str) -> set:
    """生成字符串的字符 n-gram 集合（bigram + trigram 并集）。"""
    s = s.lower().strip()
    if not s:
        return set()
    grams = set()
    for n in (2, 3):
        if len(s) < n:
            continue
        for i in range(len(s) - n + 1):
            grams.add(s[i:i + n])
    return grams


def _fuzzy_score(s1: str, s2: str) -> float:
    """两个字符串的 Jaccard 相似度（基于 bigram+trigram）。

    返回 0.0~1.0。
    - 1.0 = 完全相同（或字符串太短）
    - 0.0 = 完全不重叠
    - 0.4+ 通常表示"接近"
    """
    g1 = _ngrams(s1)
    g2 = _ngrams(s2)
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def _best_fuzzy_match(keyword: str, text: str, threshold: float) -> Optional[Dict[str, Any]]:
    """在 text 里找最像 keyword 的单词（按空格/标点切）。

    简化实现：按非字母数字切 text，对每个 word 算 fuzzy_score，取最高。
    进阶：可改为滑窗 / fuzzywuzzy。
    """
    keyword_lower = keyword.lower().strip()
    if not keyword_lower or len(keyword_lower) < 3:
        return None
    text_lower = text.lower()
    # 按非字母数字切（保留中英）
    words = re.split(r"[\s,，.。;；:：()（）\[\]【】/\\|]+", text_lower)
    best = None
    for w in words:
        if not w or len(w) < 2:
            continue
        score = _fuzzy_score(keyword_lower, w)
        if score >= threshold and (best is None or score > best["score"]):
            best = {"score": score, "match": w}
    return best


# ============================================================
# Layer3Index 类
# ============================================================
class Layer3Index:
    """维护 agent_graph 第三层 JSON（单文件 + 进程内缓存）。"""

    def __init__(self, json_path: Path):
        self.json_path = Path(json_path)
        self._data: Optional[Dict[str, Any]] = None

    # ---------- I/O ----------
    def load(self) -> Dict[str, Any]:
        """从 JSON 文件加载（首次创建空索引）。"""
        if self.json_path.exists():
            raw = self.json_path.read_text(encoding="utf-8")
            try:
                self._data = json.loads(raw)
            except json.JSONDecodeError as e:
                log.warning(f"[layer3] JSON 解析失败 {self.json_path}: {e}")
                self._data = self._empty_index()
        else:
            log.info(f"[layer3] JSON 不存在，创建空索引: {self.json_path}")
            self._data = self._empty_index()
        return self._data

    def save(self) -> None:
        """持久化到磁盘。"""
        if self._data is None:
            self.load()
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(
            json.dumps(self._data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info(f"[layer3] 保存到 {self.json_path}（共 {self._data.get('文献数量', 0)} 篇）")

    @staticmethod
    def _empty_index() -> Dict[str, Any]:
        return {"文献数量": 0}

    # ---------- CRUD ----------
    def list_papers(self) -> List[str]:
        """返回所有 paper 的 key 列表（不含"文献数量"）。"""
        if self._data is None:
            self.load()
        return [k for k in self._data.keys() if k != "文献数量"]

    def get_paper(self, paper_key: str) -> Optional[Dict[str, Any]]:
        if self._data is None:
            self.load()
        return self._data.get(paper_key)

    def upsert_paper(self, paper_key: str, meta: Dict[str, Any]) -> None:
        """插入或更新单篇 paper。"""
        if self._data is None:
            self.load()
        is_new = paper_key not in self._data
        self._data[paper_key] = meta
        if is_new:
            self._data["文献数量"] = self._data.get("文献数量", 0) + 1
            log.info(f"[layer3] 新增 paper: {paper_key}")
        else:
            log.info(f"[layer3] 更新 paper: {paper_key}")

    def remove_paper(self, paper_key: str) -> bool:
        """删除 paper，返回是否真的删了。"""
        if self._data is None:
            self.load()
        if paper_key in self._data:
            del self._data[paper_key]
            self._data["文献数量"] = max(0, self._data.get("文献数量", 0) - 1)
            log.info(f"[layer3] 删除 paper: {paper_key}")
            return True
        return False

    # ---------- 检索 ----------
    def search(
        self,
        keyword: str,
        fields: Optional[List[str]] = None,
        fuzzy_threshold: float = 0.4,
        enable_fuzzy: bool = True,
    ) -> List[Dict[str, Any]]:
        """单关键词搜索（精确子串 + fuzzy 回退）。

        Args:
            keyword: 单个关键词
            fields: 搜索字段列表，默认 = _SEARCH_FIELDS
            fuzzy_threshold: fuzzy 匹配的 Jaccard 阈值（0~1）
            enable_fuzzy: 精确匹配失败时是否启用 fuzzy 回退

        Returns:
            命中列表，每项含 paper_key / matched_field / paper / match_type ('exact' 或 'fuzzy')
        """
        if self._data is None:
            self.load()
        if not keyword:
            return []
        if fields is None:
            fields = _SEARCH_FIELDS
        keyword_lower = keyword.lower()

        # ---------- 阶段 1: 精确子串匹配 ----------
        results = []
        for key in self.list_papers():
            paper = self._data[key]
            for field in fields:
                v = paper.get(field)
                if v is None:
                    continue
                if isinstance(v, list):
                    text = " ".join(str(x) for x in v)
                else:
                    text = str(v)
                if keyword_lower in text.lower():
                    results.append({
                        "paper_key": key,
                        "matched_field": field,
                        "paper": paper,
                        "match_type": "exact",
                    })
                    break

        # ---------- 阶段 2: fuzzy 回退（精确没命中时）----------
        if not results and enable_fuzzy and len(keyword) >= 3:
            for key in self.list_papers():
                paper = self._data[key]
                for field in fields:
                    v = paper.get(field)
                    if v is None:
                        continue
                    if isinstance(v, list):
                        text = " ".join(str(x) for x in v)
                    else:
                        text = str(v)
                    hit = _best_fuzzy_match(keyword, text, fuzzy_threshold)
                    if hit:
                        results.append({
                            "paper_key": key,
                            "matched_field": field,
                            "paper": paper,
                            "match_type": "fuzzy",
                            "fuzzy_score": hit["score"],
                            "fuzzy_match": hit["match"],
                        })
                        break  # 每个 paper 只记最高分字段
            # fuzzy 结果按分数降序
            results.sort(key=lambda r: r.get("fuzzy_score", 0), reverse=True)

        return results

    def search_multi(self, query: str, fields: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """多关键词 OR 搜索 + 同义词扩展 + 评分排序。

        流程：
          1. 提取 query 关键词（中文 2+ 字 / 英文 1+ 词）
          2. 同义词扩展（中→英、英→中）
          3. 每个 paper 累计命中关键词数 + 命中字段数
          4. 按 score 降序排列

        Args:
            query: 原始 query
            fields: 搜索字段列表，默认 _SEARCH_FIELDS
        """
        if self._data is None:
            self.load()
        keywords = re.findall(r"[A-Za-z][\w\-]+|[一-鿿]{2,}", query)
        if not keywords:
            return []
        expanded = _expand_keywords(keywords)

        # 评分聚合
        paper_scores: Dict[str, Dict[str, Any]] = {}
        for kw in expanded:
            for hit in self.search(kw, fields=fields):
                key = hit["paper_key"]
                if key not in paper_scores:
                    paper_scores[key] = {
                        "paper": hit["paper"],
                        "matched_keywords": set(),
                        "matched_fields": set(),
                        "score": 0,
                    }
                paper_scores[key]["matched_keywords"].add(kw)
                paper_scores[key]["matched_fields"].add(hit["matched_field"])
                paper_scores[key]["score"] += 1

        # 排序
        sorted_results = sorted(
            paper_scores.items(),
            key=lambda x: (x[1]["score"], len(x[1]["matched_fields"])),
            reverse=True,
        )
        return [
            {
                "paper_key": k,
                "paper": v["paper"],
                "matched_keywords": sorted(v["matched_keywords"]),
                "matched_fields": sorted(v["matched_fields"]),
                "score": v["score"],
            }
            for k, v in sorted_results
        ]

    def match_query(self, query: str) -> List[Dict[str, Any]]:
        """智能字段匹配：从 query 抽取关键词 → 同义词扩展 → 多关键词 OR → 评分排序。

        用于 controller 类型 A 路由（命中后直接返回字段，不需要 RAG）。
        """
        results = self.search_multi(query)
        # 过滤：至少命中 1 个关键词
        return [r for r in results if r["score"] > 0]

    def stats(self) -> Dict[str, Any]:
        """返回索引统计信息。"""
        if self._data is None:
            self.load()
        papers = self.list_papers()
        return {
            "json_path": str(self.json_path),
            "文献数量": len(papers),
            "papers": papers,
            "size_kb": round(self.json_path.stat().st_size / 1024, 1) if self.json_path.exists() else 0,
        }
