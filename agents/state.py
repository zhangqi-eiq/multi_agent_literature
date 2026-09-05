# -*- coding: utf-8 -*-
"""
agents.state
============
智能体间共享的 State 定义。

设计原则：
    - 单 State 贯穿主控 → 阅读 → 代码阅读 → 工作流
    - ``messages`` / ``execution_history`` 使用 ``Annotated[..., add]``
      实现 reducer，多个节点都能 append
    - ``intent`` 用强类型 ``IntentType``（字符串枚举）防止拼错
"""

from __future__ import annotations

from enum import Enum
from operator import add
from typing import Annotated, Any, Dict, List, Optional, Sequence

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# 意图类型
# ---------------------------------------------------------------------------
class IntentType(str, Enum):
    """用户意图三分类 + 一个兜底。"""

    RETRIEVAL = "retrieval"     # 检索：找文章
    READING = "reading"         # 阅读：单篇详细分析
    COMPARISON = "comparison"   # 对比：多篇方法总结
    CHITCHAT = "chitchat"       # 闲聊/直接问答（无文献语义）
    UNKNOWN = "unknown"         # 模型无法判断时的兜底


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    """
    多智能体共享状态。

    字段约定：
        task:                本轮用户输入
        intent:              主控解析出的 IntentType
        intent_confidence:   主控给的置信度（0~1）
        intent_reason:       主控简短理由（便于调试 / LangSmith 检索）
        target_papers:       intent=reading 时命中的文献条目列表（一般 1 篇）
        comparison_papers:   intent=comparison 时命中的文献条目列表（>=2）
        selected_from_front: intent=reading 且用户提到"已选中"时为 True
        retrieval_query:     intent=retrieval 时清洗后的检索 query
        retrieval_results:   检索流水线返回的命中列表
        reader_result:       文献阅读 Agent 输出
        coder_result:        代码阅读 Agent 输出
        plan:                plan-and-execute 工作流生成的执行计划
        plan_step_index:     当前执行到第几步
        plan_outputs:        每一步的输出（dict 列表）
        final_response:      最终对用户的回复
        error:               错误信息（若有）
        messages:            LangChain 消息累加
        execution_history:   节点执行流水（append-only）
    """

    # 输入
    task: str

    # 意图
    intent: str                       # IntentType 的值
    intent_confidence: float
    intent_reason: str

    # 文献相关
    target_papers: List[Dict[str, Any]]       # reading
    comparison_papers: List[Dict[str, Any]]   # comparison
    selected_from_front: bool

    # 检索相关
    retrieval_query: str
    retrieval_results: List[Dict[str, Any]]

    # Agent 输出
    reader_result: Optional[str]
    coder_result: Optional[str]

    # 工作流
    plan: List[Dict[str, Any]]
    plan_step_index: int
    plan_outputs: List[Dict[str, Any]]

    # 最终输出
    final_response: Optional[str]

    # 模型反向提问：当主控希望用户补充信息时填充此字段
    # 结构：{"questions": [{"id": ..., "type": "select|text", "label": ..., "options": [...], "multi": bool}, ...]}
    awaiting_clarification: Optional[Dict[str, Any]]

    # 错误
    error: Optional[str]

    # LangChain & 调试
    messages: Annotated[Sequence[BaseMessage], add]
    execution_history: Annotated[List[Dict[str, Any]], add]


def make_initial_state(task: str) -> AgentState:
    """构造初始 State，所有可变字段给空默认值。"""
    return AgentState(
        task=task,
        intent=IntentType.UNKNOWN.value,
        intent_confidence=0.0,
        intent_reason="",
        target_papers=[],
        comparison_papers=[],
        selected_from_front=False,
        retrieval_query="",
        retrieval_results=[],
        reader_result=None,
        coder_result=None,
        plan=[],
        plan_step_index=0,
        plan_outputs=[],
        final_response=None,
        awaiting_clarification=None,
        error=None,
        messages=[],
        execution_history=[],
    )
