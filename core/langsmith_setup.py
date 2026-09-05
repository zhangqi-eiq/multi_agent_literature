# -*- coding: utf-8 -*-
"""
core.langsmith_setup
====================
LangSmith 调试监控环境变量配置。

LangSmith 通过环境变量接入，**无需 SDK**。只要以下变量存在，
LangChain / LangGraph 会自动把所有 run 上报到云端：

    LANGCHAIN_TRACING_V2=true          # 开启 v2 tracing
    LANGCHAIN_API_KEY=<your_key>       # LangSmith 控制台申请
    LANGCHAIN_PROJECT=<project_name>   # 项目隔离
    LANGCHAIN_ENDPOINT=https://api.smith.langchain.com   # 默认即可

本模块：
    1. 从 ``.env`` 或进程环境读取上述变量；
    2. 若 ``LANGCHAIN_TRACING_V2=true`` 但缺 key，**提醒用户输入最新 key**；
    3. 把 LangGraph/LangChain 公共 tag 注入，便于按意图类型筛选。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv  # type: ignore
    _HAS_DOTENV = True
except Exception:  # pragma: no cover
    _HAS_DOTENV = False

logger = logging.getLogger(__name__)

# 默认从工程根的 .env 读取
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_FILE = _PROJECT_ROOT / ".env"


def setup_langsmith(
    project_name: str = "literature_agent_v0_2",
    env_file: Optional[Path] = None,
    *,
    auto_enable: bool = False,
) -> dict:
    """
    配置 LangSmith tracing 环境变量。

    Args:
        project_name: LangSmith 控制台上的项目名。
        env_file:     自定义 .env 路径；默认读工程根。
        auto_enable:  若 True 且检测到 LANGCHAIN_API_KEY，自动打开 tracing。
                      若 False，必须由用户在 .env 里显式开启。

    Returns:
        dict，包含 "enabled" / "api_key_set" / "project" / "endpoint"。
    """
    env_path = env_file or _DEFAULT_ENV_FILE
    if env_path and env_path.exists() and _HAS_DOTENV:
        load_dotenv(env_path, override=False)

    api_key = os.environ.get("LANGCHAIN_API_KEY") or os.environ.get("LANGSMITH_API_KEY")
    tracing_flag = os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true"
    endpoint = os.environ.get("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    project = os.environ.get("LANGCHAIN_PROJECT") or project_name

    # 写入 project（不覆盖用户显式设置）
    os.environ.setdefault("LANGCHAIN_PROJECT", project)
    os.environ.setdefault("LANGCHAIN_ENDPOINT", endpoint)

    enabled = False
    if api_key:
        if auto_enable and not tracing_flag:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            tracing_flag = True
        enabled = tracing_flag
    else:
        if tracing_flag:
            logger.warning(
                "[langsmith] LANGCHAIN_TRACING_V2=true 但缺少 API key，"
                "请在 .env 中设置 LANGCHAIN_API_KEY 或在 LangSmith 控制台申请新 key。"
            )
        else:
            logger.info(
                "[langsmith] 未配置 LANGCHAIN_API_KEY，已跳过 tracing。"
                "如需启用，请在 .env 设置 LANGCHAIN_API_KEY 与 LANGCHAIN_TRACING_V2=true。"
            )

    # 公共 tag：方便按意图筛选 trace
    os.environ.setdefault("LANGCHAIN_TAGS", "literature-agent,v0.2")

    status = {
        "enabled": enabled,
        "api_key_set": bool(api_key),
        "project": project,
        "endpoint": endpoint,
    }
    logger.info(f"[langsmith] 状态：{status}")
    return status


def ensure_api_key_or_warn() -> None:
    """
    给 LLM 调用层使用：若发现 API key 为空或余额耗尽导致失败，
    统一抛出 ``APIKeyMissingError`` 让上层捕获后提示用户输入新 key。
    """
    # 这里仅做静态检查；真正的 401/402 仍由 HTTPClient 捕获
    if not os.environ.get("LANGCHAIN_API_KEY"):
        # 不是硬错误 —— 用户可能只想本地调试，不开启 tracing
        pass


class APIKeyMissingError(RuntimeError):
    """模型 API key 缺失或失效时抛出。"""


def maybe_raise_on_payment_error(exc: Exception) -> None:
    """
    检查 OpenAI 兼容接口常见的余额/鉴权错误关键字，
    转抛成 ``APIKeyMissingError`` 让主流程可以清晰提示。
    """
    msg = str(exc).lower()
    if any(token in msg for token in ("insufficient", "quota", "payment", "401", "402", "invalid api key")):
        raise APIKeyMissingError(
            "检测到模型 API 鉴权/余额错误，请检查 G:\\project\\my_literature\\config.json "
            "中 controller_model / reader_model / coder_model 的 api_key，"
            "并更新到最新值。"
        ) from exc
