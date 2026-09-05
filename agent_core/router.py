# -*- coding: utf-8 -*-
"""
Controller LLM 路由解析器
=========================================================
解析 controller prompt 输出的 `ROUTE: <type> | <reason> | <paper_id>` 为结构化决策。

输出 RouteDecision：
  - mode: 'layer3' / 'local_rag' / 'graph_rag' / 'code_review'
  - reason: LLM 给的路由理由
  - paper_id: 解析出的 paper key（可能为 None）
  - raw_output: LLM 原始输出（调试用）
  - confidence: 解析置信度（1.0=正则命中，<1.0=fallback 启发式）

路由类型含义：
  - layer3       (A): 第三层 JSON 直查（标题/作者/摘要等结构化字段）
  - local_rag    (B): 第一层 RAG 检索（单篇论文详细方法/公式）
  - graph_rag    (C): 多文档跨篇聚合（GraphRAG 流程，当前 mock）
  - code_review  (D): 代码解读（coder 角色 + git clone）
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Literal, Optional

log = logging.getLogger(__name__)

RouteMode = Literal["layer3", "local_rag", "graph_rag", "code_review"]


# ============================================================
# 1. 路由决策数据结构
# ============================================================
@dataclass
class RouteDecision:
    """controller 路由决策（parse_route 的返回类型）。"""
    mode: RouteMode                          # 路由类型
    reason: str                               # 路由理由（LLM 给出 或 fallback 启发式）
    paper_id: Optional[str] = None           # 目标 paper_key
    raw_output: str = ""                     # LLM 原始输出（调试用）
    confidence: float = 1.0                  # 1.0=正则命中，<1.0=fallback 启发式
    extra: dict = field(default_factory=dict)  # 扩展字段（如 paper_id 候选列表）


# ============================================================
# 2. ROUTE 行正则 + 别名映射
# ============================================================
# ROUTE: A | reason text | paper_id
# ROUTE: A | reason text | None      （无 paper_id）
# ROUTE:A | ...                      （无空格）
# ROUTE：B | ...                     （中文冒号）
# ROUTE: layer3 | ...                （也支持完整名）
_ROUTE_PATTERN = re.compile(
    r"ROUTE\s*[:：]?\s*"
    r"(?P<mode>[A-D]|layer3|local_rag|graph_rag|code_review)"
    r"\s*[|\|｜]\s*"
    r"(?P<reason>[^|\|｜\n]+?)"
    r"\s*[|\|｜]\s*"
    r"(?P<paper>\S*)",
    re.IGNORECASE,
)

_MODE_ALIASES = {
    "A": "layer3",
    "B": "local_rag",
    "C": "graph_rag",
    "D": "code_review",
    "LAYER3": "layer3",
    "LOCAL_RAG": "local_rag",
    "GRAPH_RAG": "graph_rag",
    "CODE_REVIEW": "code_review",
}


# ============================================================
# 3. 解析入口
# ============================================================
def parse_route(llm_output: str, query: str = "") -> RouteDecision:
    """从 controller LLM 输出中解析路由决策。

    强制覆盖（2026-09-02 修复 e2e 发现）：
      - 即便 LLM 输出 ROUTE: B，如果 query 含明显结构化字段词（标题/作者/摘要/...），
        强制改 ROUTE: A（小模型对路由指令理解不稳定，硬规则更可靠）

    Args:
        llm_output: controller LLM 的原始输出（应含 `ROUTE: X | ... | ...`）
        query: 用户原始 query（用于 fallback 启发式推断）

    Returns:
        RouteDecision 结构化对象
    """
    # 1. 尝试正则匹配
    m = _ROUTE_PATTERN.search(llm_output)
    if m:
        mode_raw = m.group("mode").strip().upper()
        reason = m.group("reason").strip()
        paper_raw = m.group("paper").strip()

        mode = _MODE_ALIASES.get(mode_raw, "local_rag")
        paper_id = _clean_paper_id(paper_raw)

        decision = RouteDecision(
            mode=mode,
            reason=reason,
            paper_id=paper_id,
            raw_output=llm_output,
            confidence=1.0,
        )

        # 1.5 关键词硬匹配：强制覆盖（修 Ollama 14b 路由偏好）
        forced = _force_layer3_override(query, decision)
        if forced:
            return forced

        return decision

    # 2. 正则失败 → fallback 启发式
    log.warning(f"[router] 无法从 LLM 输出解析 ROUTE 决策，启用 fallback:\n{llm_output[:300]}")
    decision = _fallback_route(query, llm_output)
    # fallback 后再硬匹配一次
    return _force_layer3_override(query, decision) or decision


# ============================================================
# 关键词硬匹配：query 含明确结构化字段词 → 强制 layer3（即使 LLM 选 B）
# ============================================================
_LAYER3_HARD_KEYWORDS = (
    # 中英文结构化字段词
    "标题", "作者", "摘要", "关键词", "细分领域", "主要方法", "性能指标",
    "开源链接", "开源", "哪个领域", "什么方法",
    "title", "author", "authors", "abstract", "keyword", "keywords",
    "which paper", "who wrote", "what is the title",
)


def _force_layer3_override(query: str, decision: RouteDecision) -> Optional[RouteDecision]:
    """如果 query 含明确结构化字段词，强制改 layer3。

    适用场景：小模型（Ollama 14b）路由判断不稳定，硬规则更可靠。
    """
    if not query or decision.mode == "layer3":
        return None  # 已经是 layer3，不需要覆盖
    q = query.lower()
    if any(kw in q for kw in _LAYER3_HARD_KEYWORDS):
        log.info(
            f"[router] 关键词硬匹配：query 含结构化字段词，强制 {decision.mode} → layer3"
        )
        return RouteDecision(
            mode="layer3",
            reason=f"关键词硬匹配: query 含结构化字段词（{_LAYER3_HARD_KEYWORDS}）",
            paper_id=decision.paper_id,
            raw_output=decision.raw_output,
            confidence=0.95,  # 介于正则(1.0) 和 fallback(0.5) 之间
        )
    return None


def _clean_paper_id(raw: str) -> Optional[str]:
    """清洗 paper_id：去掉 None / null / 空 / 末尾标点。"""
    if not raw:
        return None
    low = raw.lower().strip()
    if low in ("none", "null", "n/a", "无", "na", "nil"):
        return None
    # 去掉末尾标点
    return raw.strip().rstrip(".,，。；;：:\"'»")


# ============================================================
# 4. fallback 启发式（正则失败时按 query 关键词推断）
# ============================================================
_FALLBACK_RULES = [
    # (mode, reason, keywords)
    ("code_review", "启发式 fallback: query 含 '代码/实现/源码/repo' 关键词",
     ["代码", "实现", "源码", "repo", "function", "class", "怎么写", "如何实现", "github"]),
    ("graph_rag", "启发式 fallback: query 含 '对比/跨/全部/哪些论文' 关键词",
     ["对比", "比较", "哪些论文", "跨文档", "聚合", "全部论文", "所有论文", "汇总"]),
    ("layer3", "启发式 fallback: 短 query 且问结构化字段",
     ["标题", "作者", "摘要", "关键词", "是什么", "哪些作者", "哪个领域"]),
]


def _fallback_route(query: str, llm_output: str) -> RouteDecision:
    """启发式 fallback：基于 query 关键词判断路由类型。

    优先级 D → C → A → B（默认）。
    """
    q = (query or "").lower()

    # 规则匹配（按优先级）
    for mode, reason, keywords in _FALLBACK_RULES:
        if any(kw in q for kw in keywords):
            return RouteDecision(
                mode=mode,
                reason=reason,
                paper_id=None,
                raw_output=llm_output,
                confidence=0.5,
            )

    # 默认 fallback：B (local_rag)
    return RouteDecision(
        mode="local_rag",
        reason="启发式 fallback: 默认 local_rag",
        paper_id=None,
        raw_output=llm_output,
        confidence=0.4,
    )


# ============================================================
# 5. 执行路由（返回 LLM-friendly 的工具结果字符串）
# ============================================================
def execute_route(decision: RouteDecision, query: str) -> str:
    """根据路由决策执行，返回字符串给 LLM 继续生成。

    - mode='layer3'        → 查 Layer3 JSON，返回字段
    - mode='local_rag'     → 返回占位（实际检索在 graph.py 调 search_documents）
    - mode='graph_rag'     → 返回 mock 提示
    - mode='code_review'   → 返回占位（实际切 coder 角色 + clone_github_repo 在 graph.py）
    """
    if decision.mode == "layer3":
        return _execute_layer3(decision, query)
    elif decision.mode == "local_rag":
        return _execute_local_rag(decision, query)
    elif decision.mode == "graph_rag":
        return _execute_graph_rag(decision, query)
    elif decision.mode == "code_review":
        return _execute_code_review(decision, query)
    return f"[unknown mode] {decision.mode}"


def _execute_layer3(decision: RouteDecision, query: str) -> str:
    """layer3 路由：查 JSON，返回 paper 字段。"""
    try:
        from layer3 import Layer3Index
        from config_loader import load_config
    except ImportError as e:
        return f"[layer3 ERROR] 模块导入失败: {e}"

    cfg = load_config()
    index = Layer3Index(cfg.l3_dir)
    index.load()

    # 优先用 paper_id
    if decision.paper_id:
        paper = index.get_paper(decision.paper_id)
        if paper:
            return _format_paper_fields(paper)
        return f"[layer3] paper_id={decision.paper_id!r} 在第三层 JSON 中不存在"

    # fallback: 关键词匹配
    hits = index.match_query(query)
    if hits:
        paper = hits[0]["paper"]
        prefix = f"[layer3 自动匹配: paper_key={hits[0]['paper_key']}, matched_field={hits[0]['matched_field']}]\n"
        return prefix + _format_paper_fields(paper)
    return "[layer3] 未命中任何 paper"


def _execute_local_rag(decision: RouteDecision, query: str) -> str:
    """local_rag 路由：返回占位（实际检索在 graph.py 调 search_documents 工具）。"""
    paper_str = decision.paper_id or "<待 search_documents 自动匹配>"
    return (
        f"[local_rag] paper={paper_str}, query={query!r}\n"
        f"→ 实际检索由 graph.py 调 search_documents 工具完成；此处返回占位"
    )


def _execute_graph_rag(decision: RouteDecision, query: str) -> str:
    """graph_rag 路由：返回 mock 提示（GraphRAG 流程开发中）。"""
    return (
        f"[graph_rag] 多文档聚合场景：query={query!r}\n"
        f"→ 当前 mock 占位。GraphRAG 完整流程（实体抽取 + 社区检测 + 跨文档摘要）开发中。"
    )


def _execute_code_review(decision: RouteDecision, query: str) -> str:
    """Route D（code_review）占位实现。

    Phase 7 (2026-09-04)：返回友好提示，告知用户该功能即将上线。
    完整实现计划：
      1. 调 clone_github_repo 拉代码 → cfg.l2_dir/code/<repo>
      2. 切 coder 角色读 README + 关键文件
      3. 答代码结构 / 函数签名 / 实现细节类问题

    占位文案保证：
      - 解释为什么返回此占位（路线识别成功、但下游功能未接入）
      - 给出后续步骤（提示用户可改问其他类型的问题）
      - 保持中文以便与 controller prompt 风格一致
    """
    paper_str = decision.paper_id or "<待确定>"
    return (
        f"📘 已识别为「代码阅读」意图（Route D · paper={paper_str}）。\n\n"
        f"⚠️ 当前代码阅读功能尚未完全接入。\n\n"
        f"实际完整流程：\n"
        f"  1. 调 `clone_github_repo` 克隆仓库 → `cfg.l2_dir/code/<repo>`\n"
        f"  2. 切 coder 角色（deepseek-v4-flash + 较低 temperature）\n"
        f"  3. 读 README.md + 主要模块代码 → 回答代码结构 / API / 实现细节\n\n"
        f"📌 你可以：\n"
        f"  · 换个问题试试（如「这篇论文用了什么方法？」→「Route B」可答）\n"
        f"  · 或在「文献」→「拉取代码」按钮先 git clone，再回到这里问\n"
    )


def _format_paper_fields(paper: dict) -> str:
    """把 paper dict 格式化成 LLM-friendly 字符串。"""
    lines = ["[paper metadata from 第三层 JSON]"]
    field_order = [
        "标题", "作者", "摘要", "关键词", "细分领域",
        "论文主要方法", "性能指标总结",
        "原始文献路径", "是否开源", "开源链接",
    ]
    for field in field_order:
        v = paper.get(field)
        if v is None:
            continue
        if isinstance(v, list):
            v = "、".join(str(x) for x in v)
        lines.append(f"  {field}: {v}")
    return "\n".join(lines)


# ============================================================
# 6. 调试入口
# ============================================================
if __name__ == "__main__":
    import sys  # noqa: E402  延迟到 __main__ 中导入
    # 测试各种 ROUTE 格式
    test_cases = [
        # (llm_output, query)
        ("ROUTE: A | query 问标题，JSON 已有 | depth-anything-v2", "depth anything v2 标题"),
        ("ROUTE：B | 单篇方法细节 | contextgs", "ContextGS 怎么做的"),
        ("ROUTE:C | 跨多篇对比|None", "3 篇 3D GS 论文对比"),
        ("ROUTE: D | 代码解读 | 3d-hgs", "代码怎么写的"),
        ("ROUTE: layer3 | 字段直查 | depth_any_v2", "depth anything v2 作者"),
        # 无 ROUTE 行（fallback）
        ("我建议使用工具 search_layer3_json 来回答这个问题。", "depth anything v2 标题"),
        ("让我想想怎么处理", "3D GS 论文的核心方法"),  # 默认 local_rag
        # fallback D：代码关键词
        ("", "代码怎么实现？"),
        # fallback C：跨文档关键词
        ("", "对比所有论文的实验结果"),
        # 异常情况：只有 ROUTE 没 paper_id
        ("ROUTE: A | 字段直查 | ", "字段查询"),
        ("ROUTE: A | 字段直查 | None", "字段查询"),
    ]

    print("=" * 70)
    for out, query in test_cases:
        decision = parse_route(out, query=query)
        print(f"输入: {out!r}")
        print(f"  query: {query!r}")
        print(f"  → mode={decision.mode}, paper_id={decision.paper_id}, "
              f"confidence={decision.confidence:.1f}, reason={decision.reason[:60]!r}")
        print()
    print("=" * 70)

    # 测试 execute_route
    print("\n=== execute_route 测试 ===")
    from pathlib import Path
    import os
    sys.path.insert(0, str(Path(__file__).parent))

    for out, query in [
        ("ROUTE: A | 标题字段 | depth_any_v2", "depth anything v2 标题"),
        ("ROUTE: C | 多文档聚合 | None", "对比几篇论文"),
    ]:
        decision = parse_route(out, query=query)
        result = execute_route(decision, query)
        print(f"decision.mode = {decision.mode}")
        print(f"execute_route output ({len(result)} chars):")
        print(result[:500])
        print("-" * 70)
