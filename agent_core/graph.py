# -*- coding: utf-8 -*-
"""
Langgraph Agent 图构建
=========================================================
节点：
  agent  : controller LLM + bind_tools
  tools  : ToolNode 执行工具调用

边：
  START → agent → (条件) → tools → agent → END

条件路由：LLM 返回 tool_calls → tools 节点；否则 → END
Checkpoint：默认 SqliteSaver（持久化到 checkpoints.db），可通过环境变量切换

切换 checkpoint backend：
  AGENT_GRAPH_CHECKPOINT=sqlite  # 默认，持久化到 checkpoints.db
  AGENT_GRAPH_CHECKPOINT=memory  # 内存版（重启丢失，演示/测试用）
"""

import os
import sqlite3
from typing import Literal
from pathlib import Path
import sys

# 把 agent_graph 目录加到 sys.path（支持直接 python graph.py 调试）
_AGENT_DIR = Path(__file__).resolve().parent
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from state import AgentState
from llm_factory import get_role_llm, get_interactive_llm
from system_prompts import make_system_message
from tools import TOOLS


# Agent 循环防护（2026-09-02 端到端测试发现的问题，2026-09-02 调整适配 DeepSeek）
MAX_TOOL_CALLS_PER_TURN = 20     # 单 turn 最多调用工具次数（防死循环）
MAX_SAME_TOOL_CALLS = 10         # 同一工具连续最多调用次数（DeepSeek 倾向"再确认"循环）


# 单例 LLM + tools（避免每次重新加载）
_LLM_WITH_TOOLS = None


def _llm_with_tools():
    global _LLM_WITH_TOOLS
    if _LLM_WITH_TOOLS is None:
        # 实时交互 → 默认 deepseek（高质量，2026-09-02 调整）
        llm = get_interactive_llm("controller")
        _LLM_WITH_TOOLS = llm.bind_tools(TOOLS)
    return _LLM_WITH_TOOLS


def _sanitize_messages(messages):
    """清理 messages 序列（2026-09-02 修复 DeepSeek 400 错误）。

    DeepSeek API 严格要求：每个含 tool_calls 的 assistant message
    必须紧跟对应的 tool message 响应。Ollama 不检查，所以之前
    checkpoints.db 里残留的"未完成"AIMessage 在切换 deepseek 后会触发 400。

    清理规则：
      1. 移除孤儿的 ToolMessage（没有对应 tool_calls）
      2. 移除"未完成"的 AIMessage（tool_calls 后无 ToolMessage 响应）
      3. 保留 HumanMessage / SystemMessage
    """
    from langchain_core.messages import AIMessage, ToolMessage

    # 第一遍：找出所有 AIMessage 的 tool_call_id
    valid_tool_ids = set()
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                valid_tool_ids.add(tc["id"])

    # 第二遍：清理
    cleaned = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if isinstance(m, ToolMessage):
            # 孤儿 ToolMessage：跳过
            if m.tool_call_id not in valid_tool_ids:
                log = logging.getLogger(__name__) if False else None
                print(f"[graph] sanitize: 跳过孤儿 ToolMessage (tool_call_id={m.tool_call_id!r})")
                i += 1
                continue
            cleaned.append(m)
            i += 1
        elif isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            # 检查后续是否有 ToolMessage 响应
            tool_ids = {tc["id"] for tc in m.tool_calls}
            has_response = any(
                isinstance(messages[j], ToolMessage) and messages[j].tool_call_id in tool_ids
                for j in range(i + 1, len(messages))
            )
            if has_response:
                cleaned.append(m)
                i += 1
            else:
                # 未完成的 AIMessage：跳过（避免 DeepSeek 400 错误）
                print(f"[graph] sanitize: 移除未完成的 AIMessage (tool_ids={tool_ids})")
                i += 1
                continue
        else:
            cleaned.append(m)
            i += 1
    return cleaned


def call_llm(state: AgentState):
    """agent 节点：把 messages 喂给 controller LLM，绑定系统 prompt。

    首次调用注入 controller system prompt（路由决策），后续保持。

    路由强制覆盖（2026-09-02 修复）：
      - 检测 controller 输出 ROUTE 行
      - 如果 router 强制改 layer3（query 含结构化字段词），改写 tool_calls
      - 避免 Ollama 14b 路由不稳定导致的错误工具调用
    """
    llm = _llm_with_tools()
    from langchain_core.messages import SystemMessage
    from langchain_core.messages import AIMessage
    from router import parse_route
    from tools import TOOLS

    # 把 system prompt 作为第一条 message（只在 messages 为空时注入，避免重复）
    # Phase 3a (2026-09-04): 撤销 ACL 限制，所有人全可见，用通用 system message
    messages = list(state["messages"])
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [make_system_message("controller")] + messages

    # 2026-09-02 修复：清理未完成的消息序列（防 DeepSeek 400 错误）
    messages = _sanitize_messages(messages)

    # 2026-09-02：上下文压缩（每轮对话前检查，超过 80% 触发）
    from context_compressor import compress_messages
    messages = compress_messages(messages)

    response = llm.invoke(messages)

    # === 路由强制覆盖：检查 ROUTE 行 ===
    if isinstance(response, AIMessage) and response.tool_calls and response.content:
        # 拿最后一个 HumanMessage 作为 query（用于 router.parse_route）
        last_human = None
        for m in reversed(state["messages"]):
            if hasattr(m, "type") and m.type == "human":
                last_human = m.content
                break
        if last_human and "ROUTE" in response.content.upper():
            decision = parse_route(response.content, query=last_human)
            # 如果 router 强制改 layer3（但 LLM 选了 local_rag），替换 tool_calls
            if decision.mode == "layer3" and any(
                tc["name"] in ("search_documents", "search_graphrag")
                for tc in response.tool_calls
            ):
                print(f"[graph] 路由强制覆盖: 替换 tool_calls 为 search_layer3_json")
                # 找 search_layer3_json tool
                layer3_tool = next((t for t in TOOLS if t.name == "search_layer3_json"), None)
                if layer3_tool:
                    # 替换第一个 tool_call 为 search_layer3_json
                    new_tool_calls = [
                        {
                            "id": response.tool_calls[0]["id"],
                            "name": "search_layer3_json",
                            "args": {"keyword": last_human},
                        }
                    ]
                    response = response.model_copy(update={"tool_calls": new_tool_calls})

    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """条件边：检查最后一条消息是否有 tool_calls。

    防护（2026-09-02 修复 e2e 测试发现的重复调用问题）：
      - MAX_TOOL_CALLS_PER_TURN：单 turn 内最多调用工具次数（防止 agent 死循环）
      - MAX_SAME_TOOL_CALLS：同一工具连续调用次数（防止 mock 工具导致循环确认）
    """
    from langchain_core.messages import AIMessage

    last = state["messages"][-1]
    if not (hasattr(last, "tool_calls") and last.tool_calls):
        return END

    # 统计工具调用次数
    ai_messages = [m for m in state["messages"] if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)]
    total_tool_calls = sum(len(m.tool_calls) for m in ai_messages)
    if total_tool_calls > MAX_TOOL_CALLS_PER_TURN:
        print(f"[graph] ⚠️  单 turn 工具调用超限 ({total_tool_calls} > {MAX_TOOL_CALLS_PER_TURN})，强制 END")
        return END

    # 统计同一工具的最近连续调用次数
    last_tool_name = last.tool_calls[0]["name"]
    consecutive_same = 1
    for m in reversed(ai_messages[:-1]):
        if m.tool_calls and m.tool_calls[0]["name"] == last_tool_name:
            consecutive_same += 1
        else:
            break
    if consecutive_same > MAX_SAME_TOOL_CALLS:
        print(f"[graph] ⚠️  工具 {last_tool_name!r} 连续调用 {consecutive_same} 次，强制 END")
        return END

    return "tools"


# ============================================================
# Checkpoint 后端（默认 SqliteSaver 持久化，2026-09-02 升级）
# ============================================================
_CHECKPOINT_PATH = _AGENT_DIR / "checkpoints.db"


def _make_checkpointer():
    """根据环境变量决定 checkpoint 后端。

    AGENT_GRAPH_CHECKPOINT=sqlite (默认) → 持久化到 checkpoints.db
    AGENT_GRAPH_CHECKPOINT=memory        → MemorySaver（演示/测试用）
    """
    backend = os.environ.get("AGENT_GRAPH_CHECKPOINT", "sqlite").lower()
    if backend == "memory":
        from langgraph.checkpoint.memory import MemorySaver
        log_path = "(in-memory, 重启丢失)"
        saver = MemorySaver()
    elif backend == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(str(_CHECKPOINT_PATH), check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()  # 首次建表
        log_path = str(_CHECKPOINT_PATH)
    else:
        raise ValueError(
            f"未知 AGENT_GRAPH_CHECKPOINT={backend!r}（应为 sqlite / memory）"
        )
    print(f"[graph] checkpoint backend = {backend} → {log_path}")
    return saver


# 构建图
_builder = StateGraph(AgentState)
_builder.add_node("agent", call_llm)
_builder.add_node("tools", ToolNode(TOOLS))

_builder.add_edge(START, "agent")
_builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
_builder.add_edge("tools", "agent")

# 编译时挂上 checkpointer（默认 SqliteSaver，跨重启持久化）
GRAPH = _builder.compile(checkpointer=_make_checkpointer())


def reset_llm_cache():
    """清除 LLM 实例缓存（切换模型/调试时用）。"""
    global _LLM_WITH_TOOLS
    _LLM_WITH_TOOLS = None
    from llm_factory import reset_llm_cache as _reset
    _reset()
