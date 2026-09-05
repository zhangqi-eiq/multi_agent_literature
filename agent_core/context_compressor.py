# -*- coding: utf-8 -*-
"""
context_compressor.py —— 上下文压缩（2026-09-02 实现）
=========================================================

触发时机：每轮对话后（即每次 call_llm 前检查 messages token 数）
压缩策略：
  1. 永远保留第 1 条 SystemMessage
  2. 永远保留最后 keep_last_n 条（最近对话上下文，默认 7）
  3. 中间历史用 LLM 总结成 1 条 SystemMessage
  4. 触发阈值 = context_window * threshold_ratio（默认 0.8 = 80%）

context_window 自动检测：
  - backend=ollama → 根据 ollama_model 查表
  - backend=deepseek → 32K（deepseek-chat 默认）

测试方法：
  - 设小阈值：export COMPRESS_THRESHOLD=2000（强制快速触发）
  - 用 ollama 总结：export LLM_INTERACTIVE_BACKEND=ollama（省钱）
"""

import logging
import os
from typing import List, Optional

import tiktoken
from langchain_core.messages import (
    SystemMessage, HumanMessage, AIMessage, ToolMessage, BaseMessage,
)

log = logging.getLogger(__name__)


# ============================================================
# 模型 context window 映射（2026-09-02）
# ============================================================
_MODEL_CONTEXT_WINDOWS = {
    # DeepSeek（2026-09-02 更新：deepseek-chat 系列支持 1M 上下文）
    "deepseek-chat": 1_000_000,           # deepseek-chat 系列 1M（v3.1+）
    "deepseek-v4-flash": 1_000_000,        # 当前 .env 用的模型
    "deepseek-reasoner": 1_000_000,        # 推理版也支持长上下文
    "deepseek-coder": 128_000,
    # Ollama（按模型名字带 "64k" 后缀判定）
    "qwen2.5:14b-64k": 65_536,             # 64K
    "qwen2.5:14b-instruct": 32_768,
    "qwen2.5:7b-instruct-1m": 1_000_000,   # 7B 也支持 1M
    "qwen3:14b": 32_768,
}

# 模糊匹配规则（model 名字含这些子串 → 对应 context window）
_MODEL_NAME_PATTERNS = [
    ("-64k", 65_536),
    ("-1m", 1_000_000),
    ("-128k", 128_000),
    ("-32k", 32_768),
    ("deepseek", 1_000_000),    # DeepSeek 默认按 1M 算
]


# ============================================================
# 工具函数
# ============================================================
def get_context_window() -> int:
    """根据当前 backend + model 推断 context window。

    优先级：
      1. 环境变量 CONTEXT_WINDOW（手动覆盖，测试用）
      2. 模糊匹配 model 名字（"-64k"/"-1m"/"-128k" 等后缀）
      3. 已知模型精确查表
      4. 默认 32K

    2026-09-02：DeepSeek 默认 1M（v3.1+），Ollama 看 model 后缀（64k/128k/1m）
    """
    env_window = os.environ.get("CONTEXT_WINDOW")
    if env_window and env_window.isdigit() and int(env_window) > 0:
        return int(env_window)

    try:
        from llm_factory import get_backend
        from config_loader import load_config
        backend = get_backend()
        cfg = load_config()

        # 取当前 role 用的 model
        if backend == "ollama" and cfg.llm:
            model = cfg.llm.ollama_model
        else:  # deepseek
            model = cfg.controller_model.model if cfg.controller_model else "deepseek-chat"

        # 1. 精确查表
        if model in _MODEL_CONTEXT_WINDOWS:
            return _MODEL_CONTEXT_WINDOWS[model]

        # 2. 模糊匹配（看后缀）
        model_lower = model.lower()
        for pattern, window in _MODEL_NAME_PATTERNS:
            if pattern in model_lower:
                return window

        # 3. fallback
        return 32_768
    except Exception:
        return 32_768


def count_tokens(messages: List[BaseMessage]) -> int:
    """用 tiktoken 近似统计 messages token 数（cl100k_base 编码）。"""
    try:
        enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        return sum(len(str(m.content)) for m in messages) // 4  # fallback 粗估

    total = 0
    for m in messages:
        # 文本内容
        if isinstance(m.content, str):
            total += len(enc.encode(m.content))
        elif isinstance(m.content, list):
            for c in m.content:
                if isinstance(c, dict):
                    total += len(enc.encode(str(c.get("text", ""))))
                else:
                    total += len(enc.encode(str(c)))
        # 工具调用
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                total += len(enc.encode(str(tc)))
        # 元数据开销（role + tool_call_id 等）
        total += 4
    return total


def _summarize_middle(messages: List[BaseMessage], llm) -> str:
    """让 LLM 总结中间历史 messages。

    设计：保留关键信息（用户问题、agent 决策、工具结果、最终答案要点）。
    """
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            content = str(m.content)[:600] if m.content else ""
            lines.append(f"[User] {content}")
        elif isinstance(m, AIMessage):
            content = str(m.content)[:600] if m.content else ""
            tools = ", ".join(tc["name"] for tc in (m.tool_calls or []))
            prefix = f"[Agent: {tools}]" if tools else "[Agent]"
            lines.append(f"{prefix} {content}")
        elif isinstance(m, ToolMessage):
            content = str(m.content)[:400] if m.content else ""
            lines.append(f"[Tool: {m.name}] {content}")
        elif isinstance(m, SystemMessage):
            # 历史 system message（如之前的"摘要"）
            content = str(m.content)[:400]
            lines.append(f"[System] {content}")

    middle_text = "\n".join(lines)

    prompt = f"""请用 200-400 字内总结以下对话历史的关键信息（用中文，简洁专业）：

1. 用户问了什么问题（多个问题分别列出）
2. agent 做了什么决策（路由选择、关键工具调用）
3. 重要工具结果（核心发现、数据、结论）
4. 关键实体/数字/引用

对话历史：
{middle_text}

摘要："""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip()
    except Exception as e:
        log.error(f"[compressor] LLM 总结失败: {e}")
        # fallback：纯文本拼接
        return f"历史摘要（fallback）：共 {len(messages)} 条消息"


# ============================================================
# 主函数：压缩 messages
# ============================================================
def compress_messages(
    messages: List[BaseMessage],
    *,
    keep_last_n: int = 7,
    threshold_ratio: Optional[float] = None,
    threshold_tokens: Optional[int] = None,
    llm=None,
) -> List[BaseMessage]:
    """检查并压缩 messages（如果超过阈值）。

    阈值优先级（2026-09-02）：
      1. threshold_tokens 参数（显式传入）
      2. env COMPRESS_THRESHOLD（测试模式）
      3. config.llm_context_token_threshold（持久化配置）
      4. threshold_ratio × context_window（fallback，默认 0.8）

    Args:
        messages: 当前 messages 列表
        keep_last_n: 保留最后 N 条（默认 7）
        threshold_ratio: 触发压缩的比例（默认 0.8 = 80%）
        threshold_tokens: 显式 token 数阈值（优先于 ratio）
        llm: 用于压缩总结的 LLM（None = 自动 get_interactive_llm）

    Returns:
        压缩后的 messages（原样返回 if 未触发压缩）
    """
    # 0. 消息太少，不压缩
    if len(messages) <= keep_last_n + 1:
        return messages

    # 1. 计算阈值
    if threshold_tokens is not None:
        threshold = threshold_tokens
        log.info(f"[compressor] 显式阈值: threshold_tokens={threshold}")
    elif os.environ.get("COMPRESS_THRESHOLD"):
        env_threshold = os.environ["COMPRESS_THRESHOLD"]
        if env_threshold.isdigit() and int(env_threshold) > 0:
            threshold = int(env_threshold)
            log.info(f"[compressor] 测试模式：使用 COMPRESS_THRESHOLD={threshold}")
        else:
            threshold = _resolve_default_threshold(threshold_ratio)
    else:
        threshold = _resolve_default_threshold(threshold_ratio)

    current_tokens = count_tokens(messages)
    context_window = get_context_window()

    log.debug(
        f"[compressor] tokens={current_tokens} / threshold={threshold} (window={context_window})"
    )

    if current_tokens < threshold:
        return messages  # 未达阈值，不压缩

    log.info(
        f"[compressor] ⚠️ 触发压缩: tokens={current_tokens} ≥ threshold={threshold}"
        f"（context_window={context_window}）"
    )

    # 2. 分离头/中间/尾
    system_msg = messages[0] if messages and isinstance(messages[0], SystemMessage) else None
    recent = messages[-keep_last_n:]
    middle = (
        messages[1:-keep_last_n] if system_msg
        else messages[:-keep_last_n]
    )

    if not middle:
        log.warning("[compressor] middle 为空，跳过压缩")
        return messages

    # 3. 用 LLM 总结
    if llm is None:
        from llm_factory import get_interactive_llm
        llm = get_interactive_llm()  # 默认 deepseek，可设 LLM_INTERACTIVE_BACKEND=ollama

    log.info(f"[compressor] 用 LLM 总结 {len(middle)} 条中间历史")
    summary = _summarize_middle(middle, llm)

    # 4. 重组
    compressed = []
    if system_msg:
        compressed.append(system_msg)
    compressed.append(SystemMessage(content=f"[历史对话摘要]\n{summary}\n[/历史对话摘要]"))
    compressed.extend(recent)

    new_tokens = count_tokens(compressed)
    log.info(
        f"[compressor] ✅ 压缩完成: {current_tokens} → {new_tokens} tokens"
        f"（{len(messages)} 条 → {len(compressed)} 条，节省 {(current_tokens - new_tokens) / current_tokens * 100:.1f}%）"
    )
    return compressed


def _resolve_default_threshold(threshold_ratio: Optional[float]) -> int:
    """解析压缩触发阈值。

    优先级（2026-09-02）：
      1. 参数 threshold_ratio × context_window（实际值）
      2. config.llm_context_token_threshold × context_window（**取较小值**，防止超过窗口）
      3. fallback: 0.8 × context_window

    关键修复：之前 config_threshold=400000 会**绕过** context_window 计算，
    导致 ollama 64K 模型用 400000 阈值永远触发不了。现在改为取 min，
    保证阈值永远 ≤ context_window。
    """
    ratio = threshold_ratio or 0.8
    window = get_context_window()
    auto_threshold = int(window * ratio)

    # 1. config 字段如果设了，与 auto_threshold 取 min
    try:
        from config_loader import load_config
        cfg = load_config()
        config_threshold = getattr(cfg, "llm_context_token_threshold", 0)
        if config_threshold > 0 and config_threshold < window:
            log.debug(
                f"[compressor] 阈值: config={config_threshold} < window={window}, "
                f"使用 config 值"
            )
            return config_threshold
        elif config_threshold >= window:
            log.warning(
                f"[compressor] config 阈值 {config_threshold} ≥ context_window {window}, "
                f"忽略，使用 auto={auto_threshold}（80%）"
            )
    except Exception:
        pass

    # 2. fallback: ratio × context_window
    log.debug(f"[compressor] 阈值: auto={auto_threshold} (80% × {window})")
    return auto_threshold
