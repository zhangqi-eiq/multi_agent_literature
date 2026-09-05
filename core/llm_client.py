# -*- coding: utf-8 -*-
"""
core.llm_client
===============
统一的 LLM Client 工厂。

特点：
    - 基于 LangChain ``ChatOpenAI``，兼容 OpenAI / DeepSeek / Doubao / MiniMax 等
      任何 OpenAI 兼容接口。
    - 自动注入 LangSmith 公共 tag（如 "intent=reading"），便于按意图筛选 trace。
    - 捕获 401/402/insufficient_quota 等错误并转 ``APIKeyMissingError``。
    - 默认开启 ``streaming=True``，暴露 ``.astream()`` 供 M2 真流式使用。
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult

from .config import AppConfig, ModelConfig
from .langsmith_setup import APIKeyMissingError, maybe_raise_on_payment_error

logger = logging.getLogger(__name__)


class LLMClientFactory:
    """
    根据配置生成三类角色的 ChatModel。

    使用示例::

        cfg = load_config()
        factory = LLMClientFactory(cfg)

        ctrl = factory.controller()      # 主控
        reader = factory.reader()        # 文献阅读
        coder = factory.coder()          # 代码阅读

        resp = ctrl.invoke([SystemMessage(...), HumanMessage(...)])
    """

    # 公共 client kwargs
    _DEFAULT_KWARGS = {
        "temperature": 0.3,
        "max_tokens": 50000,
        "timeout": 120,
        "max_retries": 2,
    }

    def __init__(self, config: AppConfig):
        self.config = config

    # ------------------------------------------------------------------
    # 工厂
    # ------------------------------------------------------------------
    def controller(self) -> BaseChatModel:
        """主控模型（DeepSeek）。"""
        return self._build(
            self.config.controller_model,
            role="controller",
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )

    def reader(self) -> BaseChatModel:
        """文献阅读模型（Doubao 等）。"""
        return self._build(
            self.config.reader_model,
            role="reader",
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )

    def coder(self) -> BaseChatModel:
        """代码阅读模型（MiniMax 等）。"""
        return self._build(
            self.config.coder_model,
            role="coder",
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )

    # ------------------------------------------------------------------
    # 内部构造
    # ------------------------------------------------------------------
    def _build(
        self,
        model_cfg: ModelConfig,
        role: str,
        temperature: float,
        max_tokens: int,
    ) -> BaseChatModel:
        if not model_cfg.is_valid():
            raise APIKeyMissingError(
                f"[{role}] 模型配置不完整（api_key/model/base_url 必须都有）。\n"
                f"请到 G:\\project\\my_literature\\config.json 填写对应字段。"
            )

        from langchain_openai import ChatOpenAI  # 延迟导入避免硬依赖

        try:
            return ChatOpenAI(
                model=model_cfg.model,
                api_key=model_cfg.api_key,
                base_url=model_cfg.base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self._DEFAULT_KWARGS["timeout"],
                max_retries=self._DEFAULT_KWARGS["max_retries"],
                # M2：默认开启流式（M0.x 之前默认 False；M2 起全量切到 astream）
                streaming=True,
                # LangSmith 公共 tag（role 用于在控制台筛选）
                tags=[f"role:{role}", "literature-agent", "v0.2"],
            )
        except Exception as e:
            # 构造失败几乎都是 key 问题
            maybe_raise_on_payment_error(e)
            raise


# ----------------------------------------------------------------------
# 便捷调用：处理 APIKeyMissingError 让上层更易处理
# ----------------------------------------------------------------------
def safe_invoke(llm: BaseChatModel, messages: list[BaseMessage]) -> ChatResult:
    """
    在 invoke 之前/之后包一层异常处理，把鉴权/余额错误统一成 ``APIKeyMissingError``。
    """
    try:
        return llm.invoke(messages)
    except Exception as e:
        maybe_raise_on_payment_error(e)
        raise


# ----------------------------------------------------------------------
# M2：流式便利函数
# ----------------------------------------------------------------------
def _coerce_content(content: Any) -> str:
    """把 LangChain chunk.content 统一成 str。

    LangChain 1.x：content 通常是 ``str``。
    新版多模态可能返回 ``list[dict]``（带 type=text 的部分）。这里只取 text 段。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict):
                if c.get("type") in ("text", None) and isinstance(c.get("text"), str):
                    parts.append(c["text"])
            elif isinstance(c, str):
                parts.append(c)
        return "".join(parts)
    return str(content)


async def safe_astream(
    llm: BaseChatModel,
    messages: list[BaseMessage],
) -> AsyncIterator[str]:
    """对 ``llm.astream()`` 包一层异常处理 + content 归一。

    用法::

        async for token in safe_astream(llm, [SystemMessage(...), HumanMessage(...)]):
            print(token, end="", flush=True)
    """
    try:
        async for chunk in llm.astream(messages):
            tok = _coerce_content(getattr(chunk, "content", ""))
            if tok:
                yield tok
    except Exception as e:
        maybe_raise_on_payment_error(e)
        raise


__all__ = [
    "LLMClientFactory",
    "safe_invoke",
    "safe_astream",
]
