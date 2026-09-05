# -*- coding: utf-8 -*-
"""
Agent 状态定义
=========================================================
继承 langgraph MessagesState（自动管理消息列表），
加自定义字段：
  - active_paper_id: 当前激活的 paper（router 决策后写入）
  - last_route: 上一次 router 决策（调试用）
  - last_error: 上一次工具调用错误
"""

from typing import Optional
from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """agent_graph 全局状态：消息流 + 路由上下文。"""
    active_paper_id: Optional[str] = None
    last_route: Optional[dict] = None
    last_error: Optional[str] = None
