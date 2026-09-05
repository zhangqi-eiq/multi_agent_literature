# -*- coding: utf-8 -*-
"""
社区摘要生成（用 LLM 给每个社区生成 100-200 字中文摘要）
=========================================================

两层 API：
- 底层 (summarize_community / summarize_all_communities)：接收 llm 实例，
  解耦设计，方便测试 + 多后端切换
- 高层 (summarize_communities_via_factory)：内部走 llm_factory，
  自动切换 backend（如 deepseek → ollama 省钱），build_graphrag.py 用这个
"""

import logging
from typing import List, Optional

from .kg_builder import Community, Entity, Relation

log = logging.getLogger(__name__)


COMMUNITY_SUMMARY_PROMPT = """你是学术文献分析助手。基于以下社区内的实体和关系，生成一段简短的中文摘要，说明这个社区的主题。

【要求】
1. 严格基于提供的实体和关系，不要补充原文外的信息
2. 突出社区的核心主题/方法族/技术路线
3. 如果社区跨多篇论文，说明它们的共同点
4. 中文输出，专业但不晦涩
5. **简洁优先**：摘要不要太长，最好别超过 350 字（Ollama 等小模型容易写长，尽量克制）

【社区内实体】({n_entities} 个)：
{entities}

【社区内关系】({n_relations} 个)：
{relations}

【输出】（简短中文摘要，建议 200-300 字，不超过 350）：
"""


def _format_entities_for_prompt(entities: List[Entity], max_n: int = 30) -> str:
    """格式化实体列表（截断到 max_n）。"""
    lines = []
    for e in entities[:max_n]:
        desc = e.description[:80] if e.description else ""
        lines.append(f"- [{e.type}] {e.name}: {desc}")
    if len(entities) > max_n:
        lines.append(f"  ... +{len(entities) - max_n} more")
    return "\n".join(lines)


def _format_relations_for_prompt(relations: List[Relation], max_n: int = 30) -> str:
    """格式化关系列表（截断到 max_n）。"""
    lines = []
    for r in relations[:max_n]:
        desc = r.description[:80] if r.description else ""
        lines.append(f"- {r.source} --[{r.type}]--> {r.target}: {desc}")
    if len(relations) > max_n:
        lines.append(f"  ... +{len(relations) - max_n} more")
    return "\n".join(lines)


def summarize_community(
    community: Community,
    entities_by_id: dict,
    relations: List[Relation],
    llm,
) -> str:
    """生成单个社区的摘要。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    # 收集社区内的实体
    community_entities = [entities_by_id[eid] for eid in community.entity_ids if eid in entities_by_id]
    # 收集社区内的关系（边两端都在社区内）
    entity_names = set(e.name for e in community_entities)
    community_relations = [
        r for r in relations
        if r.source in entity_names and r.target in entity_names
    ]

    prompt = COMMUNITY_SUMMARY_PROMPT.format(
        n_entities=len(community_entities),
        n_relations=len(community_relations),
        entities=_format_entities_for_prompt(community_entities),
        relations=_format_relations_for_prompt(community_relations),
    )

    try:
        resp = llm.invoke([
            SystemMessage(content="你是学术文献分析助手，严格基于提供的实体和关系生成摘要。"),
            HumanMessage(content=prompt),
        ])
        summary = resp.content.strip()
        # 软约束：超过 350 字强制截断（实际由 prompt 软引导）
        if len(summary) > 350:
            log.debug(f"[community_summary] {community.id} 摘要超长 ({len(summary)}字)，截断到 350")
            summary = summary[:350]
        return summary
    except Exception as e:
        log.error(f"[community_summary] {community.id} LLM 调用失败: {e}")
        return f"[社区 {community.id}] 摘要生成失败（含 {len(community_entities)} 个实体）"


def summarize_all_communities(
    communities: List[Community],
    entities_by_id: dict,
    relations: List[Relation],
    llm,
    *,
    progress_every: int = 10,
) -> List[Community]:
    """批量生成所有社区摘要（原地修改 communities 的 summary 字段）。"""
    n = len(communities)
    for i, c in enumerate(communities):
        if progress_every and i > 0 and i % progress_every == 0:
            log.info(f"[community_summary] 进度 {i}/{n}")
        c.summary = summarize_community(c, entities_by_id, relations, llm)
    log.info(f"[community_summary] 完成 {n} 个社区摘要")
    return communities


# ============================================================
# 高层 API：走 llm_factory，自动切 backend（省钱）
# ============================================================
def summarize_communities_via_factory(
    communities: List[Community],
    entities_by_id: dict,
    relations: List[Relation],
    *,
    role: str = "controller",
    force_backend: str = "ollama",
    progress_every: int = 10,
    restore_backend: bool = True,
) -> List[Community]:
    """通过 llm_factory 自动切 backend，批量生成社区摘要。

    用途：让 build_graphrag.py 在摘要阶段强制走本地 ollama（省钱 ¥2/全量）。
    摘要质量略低于 DeepSeek，但社区摘要是 100-200 字概述，可接受。

    Args:
        communities: 社区列表（会被原地修改 summary 字段）
        entities_by_id: KGBuilder.build_graph() 返回的实体 dict
        relations: 同上，关系 list
        role: llm_factory 角色（默认 controller，因为只有一套模型切换）
        force_backend: 强制切换的 backend（默认 'ollama' 省钱）
            设为 None 表示不切换，沿用当前 backend
        progress_every: 进度日志间隔
        restore_backend: 完成后是否恢复原 backend（默认 True）

    Returns:
        修改后的 communities（同样对象，summary 已填充）

    Examples:
        # 摘要阶段强制 ollama，跑完恢复 deepseek
        summarize_communities_via_factory(communities, ..., force_backend="ollama")
    """
    # 延迟导入（避免模块加载时强制依赖 llm_factory）
    try:
        from llm_factory import get_role_llm, get_backend, set_backend
    except ImportError as e:
        raise ImportError(
            f"summarize_communities_via_factory 需要 llm_factory，"
            f"请确保 agent_graph/ 在 sys.path 中: {e}"
        )

    # 1. 记录当前 backend，必要时切换
    original_backend = get_backend()
    if force_backend is not None and original_backend != force_backend:
        log.info(
            f"[community_summary] 切换 backend: {original_backend} → {force_backend}"
        )
        set_backend(force_backend)
        # set_backend 内部已 reset_llm_cache，所以下面 get_role_llm 会拿到新 backend 的实例

    # 2. 拿 LLM（用新 backend）
    llm = get_role_llm(role, streaming=False)  # 摘要不流式，简单调用
    # ChatOpenAI 的 model_name 属性可能在不同版本命名不同（model_name / model）
    model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "?")
    log.info(
        f"[community_summary] 使用 {role} @ {force_backend or original_backend} "
        f"（{model_name}, T={llm.temperature}）"
    )

    try:
        # 3. 调底层批量函数
        return summarize_all_communities(
            communities, entities_by_id, relations, llm,
            progress_every=progress_every,
        )
    finally:
        # 4. 恢复原 backend（让后续流程不受影响）
        if restore_backend and force_backend is not None and original_backend != force_backend:
            log.info(f"[community_summary] 恢复 backend: {force_backend} → {original_backend}")
            set_backend(original_backend)