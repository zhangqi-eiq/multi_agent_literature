# -*- coding: utf-8 -*-
"""
LLM 工厂：基于 role 返回 ChatOpenAI + temperature
=========================================================
- 三个 role: controller / reader / coder
- 每个 role 用对应 model config + temperature（从 config.json 读取）
- **全局 LLM backend 切换**（config.llm.backend）:
  - "deepseek"（默认）: 用 controller_model / reader_model / coder_model 三套独立配置
  - "ollama":         用 cfg.llm.ollama_base_url + cfg.llm.ollama_model，所有角色共用
- 单例缓存 ChatOpenAI 实例（同 role 复用，避免重复加载）
- 提供动态调整 temperature、清除缓存等运维接口

设计参考：
  - 配置文件: agent_graph/config.json
  - 与 my_literature 三角色分工对齐
  - 复用 LangChain ChatOpenAI（DeepSeek + Ollama 都兼容 OpenAI 协议）

切换 backend：
  修改 config.json 的 "llm.backend" 字段 → 调用 reload_config() → reset_llm_cache()
"""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional, Tuple

# 启动时自动加载 .env 文件（避免每次手动设环境变量）
# 2026-09-02 增加 .env 支持
try:
    from dotenv import load_dotenv
    # 自动找 .env：优先 agent_graph/.env，再回退到当前目录
    for _env_path in [
        Path(__file__).parent / ".env",       # agent_graph/.env
        Path.cwd() / ".env",                    # cwd/.env
    ]:
        if _env_path.exists():
            load_dotenv(_env_path, override=False)  # 已有 env 变量优先（不覆盖）
            print(f"[llm_factory] 已加载 .env: {_env_path}")
            break
except ImportError:
    pass  # python-dotenv 未装，跳过

from langchain_openai import ChatOpenAI

from config_loader import RootConfig, load_config

log = logging.getLogger(__name__)

# 可用角色（与 config.json 三套模型字段对齐）
RoleKey = Literal["controller", "reader", "coder"]


# ============================================================
# 1. role → config 字段映射
# ============================================================
_ROLE_TO_MODEL_KEY = {
    "controller": "controller_model",
    "reader": "reader_model",
    "coder": "coder_model",
}

_ROLE_TO_TEMP_KEY = {
    "controller": "controller_temperature",
    "reader": "reader_temperature",
    "coder": "coder_temperature",
}


# ============================================================
# 2. config 单例缓存（避免每次重读 config.json + 重做 env 展开）
# ============================================================
@lru_cache(maxsize=1)
def _get_config() -> RootConfig:
    return load_config()


# ============================================================
# 3. backend 解析
# ============================================================
def get_backend() -> str:
    """当前配置的 LLM backend：'deepseek' 或 'ollama'。

    优先级（2026-09-02 修复）：
      1. set_backend 运行时设置（覆盖一切）
      2. config.json llm.backend 字段
      3. 默认 'deepseek'

    2026-09-02 修复：之前总是优先读 LLM_BACKEND env var，导致 .env 设了
    LLM_BACKEND=deepseek 后 set_backend('ollama') 不生效（env 永远胜出）。
    现在改为：cfg.llm.backend 优先（set_backend 修改它），env 仅作为初始值。
    """
    # 1. 优先 cfg.llm.backend（set_backend 会改这里）
    cfg = _get_config()
    if cfg.llm and cfg.llm.backend in ("deepseek", "ollama"):
        return cfg.llm.backend

    # 2. fallback env var（避免 .env 加载延迟导致的初始空值）
    env_backend = os.environ.get("LLM_BACKEND")
    if env_backend and env_backend.lower() in ("deepseek", "ollama"):
        return env_backend.lower()

    # 3. 默认 deepseek
    return "deepseek"


# ============================================================
# 双 backend helper（2026-09-02 加）：实时调用 vs 批处理调用
# ============================================================
def _resolve_backend(default: str, override_env: str) -> str:
    """解析 backend：专用 env var > default（不读全局 LLM_BACKEND）。

    Args:
        default: 默认 backend（interactive='deepseek' / batch='ollama'）
        override_env: 专用环境变量名（LLM_INTERACTIVE_BACKEND / LLM_BATCH_BACKEND）

    说明：两级 backend 独立配置，**不被全局 LLM_BACKEND 覆盖**。
    这样可以：
      - .env 设 LLM_BACKEND=deepseek（向后兼容老代码）
      - LLM_INTERACTIVE_BACKEND=deepseek（实时走 deepseek）
      - LLM_BATCH_BACKEND=ollama（离线走 ollama）
    """
    env = os.environ.get(override_env)
    if env and env.lower() in ("deepseek", "ollama"):
        return env.lower()
    return default


def get_interactive_llm(role: RoleKey = "controller", **kwargs) -> ChatOpenAI:
    """实时交互 LLM（路由 / HyDE / 回答 / GraphRAG 检索）。

    默认 deepseek（高质量 + 中文好）。
    可被 LLM_INTERACTIVE_BACKEND 单独覆盖。
    """
    backend = _resolve_backend(default="deepseek", override_env="LLM_INTERACTIVE_BACKEND")
    return get_role_llm(role, backend_override=backend, **kwargs)


def get_batch_llm(role: RoleKey = "controller", **kwargs) -> ChatOpenAI:
    """离线/批处理 LLM（KG 抽取 / Layer3 / build_graphrag）。

    默认 ollama（本地免费 + 24GB 显存够用）。
    可被 LLM_BATCH_BACKEND 单独覆盖。
    """
    backend = _resolve_backend(default="ollama", override_env="LLM_BATCH_BACKEND")
    return get_role_llm(role, backend_override=backend, **kwargs)


def _resolve_llm_config(role: RoleKey) -> Tuple[str, str, str, float, int, int]:
    """根据 role + backend 解析 LLM 配置。

    Returns:
        (api_key, base_url, model_name, temperature, timeout, max_retries)
    """
    cfg = _get_config()
    backend = get_backend()

    # 解析 temperature（每个角色独立的温度）
    temp_key = _ROLE_TO_TEMP_KEY[role]
    temperature = getattr(cfg, temp_key)

    if backend == "ollama" and cfg.llm is not None:
        # 全部角色共用 ollama 配置
        return (
            cfg.llm.ollama_api_key,
            cfg.llm.ollama_base_url,
            cfg.llm.ollama_model,
            temperature,
            cfg.llm.timeout,
            cfg.llm.max_retries,
        )

    # 默认：deepseek（按 role 选 controller_model/reader_model/coder_model）
    model_cfg = getattr(cfg, _ROLE_TO_MODEL_KEY[role])
    return (
        model_cfg.api_key,
        model_cfg.base_url,
        model_cfg.model,
        temperature,
        120,   # DeepSeek 默认 timeout
        2,     # 默认 max_retries
    )


# ============================================================
# 4. role LLM 工厂
# ============================================================
@lru_cache(maxsize=None)
def get_role_llm(role: RoleKey, *, streaming: bool = True, backend_override: Optional[str] = None) -> ChatOpenAI:
    """根据 role + backend 返回 ChatOpenAI 实例（自动缓存）。

    Args:
        role: 'controller' / 'reader' / 'coder'
        streaming: 是否启用流式输出（默认 True，agent/runner 用）
        backend_override: 显式覆盖 backend（'deepseek' / 'ollama' / None=用全局）

    Returns:
        ChatOpenAI 实例，已绑定：
          - api_key
          - base_url
          - model
          - temperature

    Examples:
        # 默认用全局 backend（LLM_BACKEND 或 config）
        llm = get_role_llm("controller")

        # 显式指定 backend（不受 LLM_BACKEND 影响）
        llm = get_role_llm("controller", backend_override="ollama")
    """
    if role not in _ROLE_TO_MODEL_KEY:
        raise ValueError(
            f"未知 role: {role!r}（应为 {list(_ROLE_TO_MODEL_KEY.keys())}）"
        )

    # backend_override 优先于全局 backend（用于 per-call 切换）
    backend = backend_override or get_backend()

    # 直接根据 backend 解析（不走 _resolve_llm_config 以支持 backend_override）
    cfg = _get_config()
    temp_key = _ROLE_TO_TEMP_KEY[role]
    temperature = getattr(cfg, temp_key)

    if backend == "ollama" and cfg.llm is not None:
        api_key = cfg.llm.ollama_api_key
        base_url = cfg.llm.ollama_base_url
        model = cfg.llm.ollama_model
        timeout = cfg.llm.timeout
        max_retries = cfg.llm.max_retries
    else:
        # deepseek（按 role 选 controller_model/reader_model/coder_model）
        model_cfg = getattr(cfg, _ROLE_TO_MODEL_KEY[role])
        api_key = model_cfg.api_key
        base_url = model_cfg.base_url
        model = model_cfg.model
        timeout = 120
        max_retries = 2

    log.debug(
        f"[llm_factory] {role} [{backend}]: {model} @ {base_url} "
        f"(T={temperature}, timeout={timeout}, streaming={streaming})"
    )

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        streaming=streaming,
        timeout=timeout,
        max_retries=max_retries,
    )


# ============================================================
# 5. 运维辅助
# ============================================================
def list_roles() -> list[str]:
    """列出所有可用 role。"""
    return list(_ROLE_TO_MODEL_KEY.keys())


def get_role_temperature(role: RoleKey) -> float:
    """获取指定 role 的当前 temperature。"""
    cfg = _get_config()
    return getattr(cfg, _ROLE_TO_TEMP_KEY[role])


def set_role_temperature(role: RoleKey, temperature: float) -> None:
    """运行时动态调整 role temperature（0.0~2.0）。

    注意：只改 config 内存对象，不改 config.json 文件。
    已缓存的 ChatOpenAI 实例不会自动更新，需要 reset_llm_cache()。
    """
    if role not in _ROLE_TO_MODEL_KEY:
        raise ValueError(f"未知 role: {role!r}")
    if not (0.0 <= temperature <= 2.0):
        raise ValueError(f"temperature 必须在 0.0~2.0 之间，得到 {temperature}")
    cfg = _get_config()
    setattr(cfg, _ROLE_TO_TEMP_KEY[role], temperature)
    log.info(f"[llm_factory] {role} temperature → {temperature}")


def reset_llm_cache():
    """清除 LLM 实例缓存（保留 config 单例）。

    下次调用 get_role_llm(role) 会基于当前 config 重新创建 ChatOpenAI 实例。
    注意：内存中的 config 修改（如 set_role_temperature）会被保留。

    如果要从 config.json 重新读文件，请用 reload_config()。
    """
    get_role_llm.cache_clear()
    log.info("[llm_factory] LLM 实例缓存已清空（config 保留）")


def reload_config():
    """强制重新从 config.json 读取（覆盖内存中的任何 set 修改）。

    用法：
      - 修改了 config.json 文件后，调用 reload_config() 让变更生效
      - 注意：会丢失 set_role_temperature 等运行时内存修改
      - 切换 backend 后必须调 reload_config() + reset_llm_cache()
    """
    _get_config.cache_clear()
    log.info("[llm_factory] config 已重新加载")


def describe_role(role: RoleKey) -> dict:
    """返回 role 的配置摘要（用于日志/调试）。"""
    api_key, base_url, model, temperature, timeout, max_retries = _resolve_llm_config(role)
    return {
        "role": role,
        "backend": get_backend(),
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "api_key_prefix": api_key[:10] + "..." if len(api_key) > 14 else api_key,
        "timeout": timeout,
        "max_retries": max_retries,
    }


def set_backend(backend: str) -> None:
    """运行时切换 backend（不修改 config.json 文件，仅内存对象）。"""
    if backend not in ("deepseek", "ollama"):
        raise ValueError(f"backend 必须是 'deepseek' 或 'ollama'，得到 {backend!r}")
    cfg = _get_config()
    if cfg.llm is None:
        from config_loader import LLMBackendConfig
        cfg.llm = LLMBackendConfig()
    cfg.llm.backend = backend
    log.info(f"[llm_factory] backend → {backend}")
    # 同时清缓存让下次 get_role_llm 用新 backend
    reset_llm_cache()


# ============================================================
# 6. 命令行调试入口
# ============================================================
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    role_arg = sys.argv[1] if len(sys.argv) > 1 else None

    print()
    print("=" * 64)
    print("  llm_factory 调试")
    print("=" * 64)
    print(f"  当前 backend: {get_backend()}")
    print()

    if role_arg:
        if role_arg not in list_roles():
            print(f"  ❌ 未知 role: {role_arg}（可用: {list_roles()}）")
            sys.exit(1)
        llm = get_role_llm(role_arg)
        info = describe_role(role_arg)
        print(f"  [{role_arg}]")
        print(f"    backend     : {info['backend']}")
        print(f"    model       : {info['model']}")
        print(f"    base_url    : {info['base_url']}")
        print(f"    temperature : {info['temperature']}")
        print(f"    api_key     : {info['api_key_prefix']}")
        print(f"    timeout     : {info['timeout']}")
        print(f"    streaming   : {llm.streaming}")
        print(f"    ChatOpenAI  : {llm.model_name}")
    else:
        # 默认：列出全部 role
        for role in list_roles():
            info = describe_role(role)
            print(f"  [{role}]")
            print(f"    backend     : {info['backend']}")
            print(f"    model       : {info['model']}")
            print(f"    base_url    : {info['base_url']}")
            print(f"    temperature : {info['temperature']}")
            print(f"    api_key     : {info['api_key_prefix']}")
            print()
