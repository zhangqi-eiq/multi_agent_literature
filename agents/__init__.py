"""agents package - 三个 Agent 解耦的实现。

包含：
- main_controller: 用户意图识别与路由（主控）
- reader_agent:    文献阅读智能体
- code_reader_agent: 代码阅读智能体

每个 Agent 都是一个工厂函数 + Node 闭包结构，可独立调用，也可被
plan-and-execute 工作流组合。
"""

from .state import AgentState, IntentType, make_initial_state
from .main_controller import MainController
from .reader_agent import ReaderAgent
from .code_reader_agent import CodeReaderAgent

__all__ = [
    "AgentState",
    "IntentType",
    "make_initial_state",
    "MainController",
    "ReaderAgent",
    "CodeReaderAgent",
]
