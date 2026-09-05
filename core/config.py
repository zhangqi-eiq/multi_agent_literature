# -*- coding: utf-8 -*-
"""
core.config
============
配置加载与运行时路径管理。

本工程**不维护自己的 config.json**，统一从
``G:\\project\\my_literature\\config.json`` 读取模型 API 配置，
与原项目共享同一套主控/阅读/代码模型 key。

新增字段（相对于原 config）：
    - retrieval_dir   : Qdrant 索引与解析后 md 的根目录，默认指向 qdrant 工程
    - qdrant_url      : Qdrant 服务地址，默认 ``http://localhost:6333``
    - parsed_pdf_dir  : 已解析的 PDF markdown 目录（含 images/ 子目录）
    - embedding_model : 检索用的 sentence-transformers 模型 key
    - langsmith_*     : LangSmith 监控相关环境变量 key（运行时读取环境变量）
    - pdf_parser_backend : "auto" | "local" | "mineru"，PDF 第一层解析后端
    - mineru_api_key  : MinerU 精准解析 API Bearer Token（可为空）
    - mineru_api_key_file : 备选，从文件读 Token（优先级低于 mineru_api_key）
    - mineru_language : MinerU 解析语言（默认 "en"）
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# 路径常量
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# 默认配置：本工程**独立**使用自己的 config.json。
# 不再硬编码依赖 G:\project\my_literature\config.json；
# 仅当用户**首次运行**且本工程 config.json 不存在时，从老工程**一次性迁移**。
_DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config.json"
_LEGACY_CONFIG_FILE = Path(r"G:\project\my_literature\config.json")

# 默认检索相关路径：v2 之后完全独立，全部指向工程自己的目录
_DEFAULT_USER_PDF_DIR = PROJECT_ROOT / "user_pdf"
_DEFAULT_USER_CODE_DIR = PROJECT_ROOT / "user_code"
_DEFAULT_PARSED_PDF_DIR = PROJECT_ROOT / "user_parsed"
_DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data"
_DEFAULT_RETRIEVAL_DIR = PROJECT_ROOT / "data" / "qdrant"

DEFAULT_QDRANT_URL = "http://localhost:6333"

# 默认 embedding 模型（与 qdrant 工程一致，使用 multi-lingual mini）。
# 优先使用本地缓存目录（避免每次都连 hf-mirror 下载），路径可在 .env 覆盖。
_DEFAULT_LOCAL_MODEL_DIR = Path(r"C:\Users\wuchun\.cache\lit_agent_models\multi")
DEFAULT_EMBEDDING_MODEL = (
    str(_DEFAULT_LOCAL_MODEL_DIR)
    if _DEFAULT_LOCAL_MODEL_DIR.exists()
    else "paraphrase-multilingual-MiniLM-L12-v2"
)
EMBEDDING_DIM = 384  # mini-LM L12 -> 384


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """单个 LLM 模型配置。对应 config.json 的 controller/reader/coder 字段。"""

    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    # 模型上下文窗口（token）。Q13 摘要触发器需用：累计 tokens >= 0.7 * context_window 时压缩。
    # 已知常见模型默认值见 _KNOWN_CONTEXT_WINDOWS，未匹配则用 8192 兜底。
    context_window: int = 8192

    def is_valid(self) -> bool:
        """三项必填字段都非空才算有效。"""
        return bool(self.api_key and self.model and self.base_url)


# 已知模型的 context_window 默认值（用户没在 config.json 显式写时按 model 名查表）
_KNOWN_CONTEXT_WINDOWS: dict[str, int] = {
    # OpenAI
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-4-turbo": 128000,
    "gpt-3.5-turbo": 16385,
    "o1-preview": 128000,
    "o1-mini": 128000,
    # DeepSeek
    "deepseek-chat": 32768,
    "deepseek-reasoner": 65536,
    "deepseek-coder": 32768,
    # Anthropic (走 OpenAI 兼容接口时也按这个估)
    "claude-3-5-sonnet": 200000,
    "claude-3-opus": 200000,
    "claude-3-haiku": 200000,
    # MiniMax（v0.2 主控 / 阅读）
    "MiniMax-Text-01": 1000192,
    "abab6.5s-chat": 8192,
    # Doubao
    "doubao-pro-32k": 32768,
    "doubao-pro-128k": 131072,
    # 火山方舟
    "ep-20240620-...": 4096,
}

_DEFAULT_CONTEXT_WINDOW = 8192


def _resolve_context_window(model_cfg: "ModelConfig") -> int:
    """从显式配置 / 已知模型表 / 兜底 三段取值。"""
    # 1) 用户在 config.json 里显式写过 → 优先
    if model_cfg.context_window and model_cfg.context_window != 8192:
        return model_cfg.context_window
    # 2) 已知模型表
    name = (model_cfg.model or "").strip()
    if name in _KNOWN_CONTEXT_WINDOWS:
        return _KNOWN_CONTEXT_WINDOWS[name]
    # 3) 模糊匹配（按前缀）
    for k, v in _KNOWN_CONTEXT_WINDOWS.items():
        if name.startswith(k):
            return v
    return _DEFAULT_CONTEXT_WINDOW


@dataclass
class AppConfig:
    """应用全局配置（v2：完全独立，不再依赖 my_literature）。"""

    # --- 三模型 ---
    controller_model: ModelConfig = field(default_factory=ModelConfig)
    reader_model: ModelConfig = field(default_factory=ModelConfig)
    coder_model: ModelConfig = field(default_factory=ModelConfig)

    # --- 路径（默认指向本工程目录） ---
    papers_dir: str = str(_DEFAULT_USER_PDF_DIR)
    code_dir: str = str(_DEFAULT_USER_CODE_DIR)
    parsed_pdf_dir: str = str(_DEFAULT_PARSED_PDF_DIR)
    output_dir: str = str(_DEFAULT_OUTPUT_DIR)
    retrieval_dir: str = str(_DEFAULT_RETRIEVAL_DIR)

    # --- LLM 行为参数 ---
    max_abstract_length: int = 2000
    similarity_threshold: float = 0.6
    llm_temperature: float = 0.3
    llm_max_tokens: int = 50000

    # --- 检索参数（用户自定义） ---
    qdrant_url: str = DEFAULT_QDRANT_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL

    # --- LangSmith（运行时通过环境变量注入，这里仅记录 project name） ---
    langsmith_project: str = "literature_agent_v0_2"

    # --- PDF 解析后端（v0.2 新增） ---
    pdf_parser_backend: str = "auto"          # auto | local | mineru
    mineru_api_key: str = ""                  # 直接配置的 Token
    mineru_api_key_file: str = ""             # 备选：从文件读
    mineru_language: str = "en"               # MinerU 解析语言
    mineru_model_version: str = "pipeline"    # pipeline | vlm | MinerU-HTML
    mineru_enable_formula: bool = True
    mineru_enable_table: bool = True

    # ------------------------------------------------------------------
    # 路径工具
    # ------------------------------------------------------------------
    def layer3_path(self) -> Path:
        """第三层知识库 JSON 路径。"""
        return Path(self.output_dir) / "knowledge_base.json" if self.output_dir else None

    def md_dir(self) -> Path:
        """第二层 md 输出目录。"""
        return Path(self.output_dir) / "md" if self.output_dir else None

    def parsed_paper_dir(self, paper_stem: str) -> Path:
        """某篇论文已解析后的目录（含 extracted.md 与 images/）。"""
        return Path(self.parsed_pdf_dir) / paper_stem

    def resolve_mineru_api_key(self) -> str:
        """
        解析出实际可用的 MinerU Bearer Token。

        优先级（2026-09-03 调整，Phase 0）：
            1. 环境变量 ``MINERU_API_KEY``（**最高优先级**，密钥不入版本库）
            2. 配置中的 ``mineru_api_key`` 字段（直接配置；支持 ${ENV_VAR} 展开）
            3. 配置中 ``mineru_api_key_file`` 指向的文件内容（支持相对项目根）
            4. ``data/mineru_api_key.txt``（工程内默认位置）
        """
        # 1. 环境变量（最高优先级）
        env_token = os.environ.get("MINERU_API_KEY")
        if env_token and env_token.strip():
            return env_token.strip()

        # 2. 直接配置
        if self.mineru_api_key and self.mineru_api_key.strip():
            return self.mineru_api_key.strip()

        # 3. 显式配置的文件
        candidate_paths = []
        if self.mineru_api_key_file:
            p = Path(self.mineru_api_key_file)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            candidate_paths.append(p)

        # 4. 工程内默认位置
        candidate_paths.append(PROJECT_ROOT / "data" / "mineru_api_key.txt")

        for p in candidate_paths:
            try:
                if p.exists():
                    txt = p.read_text(encoding="utf-8").strip()
                    if txt:
                        return txt
            except Exception:
                continue
        return ""


# ---------------------------------------------------------------------------
# 加载函数
# ---------------------------------------------------------------------------
# 2026-09-03 新增（Phase 0）：${ENV_VAR} 与 ${ENV_VAR:-default} 占位符展开
_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")
_LOGGER = logging.getLogger(__name__)


def _expand_env(value: str) -> str:
    """展开单字符串中的 ${ENV_VAR} 或 ${ENV_VAR:-default}。

    - env 已设置 → 用 env 值
    - 未设置但有 :-default → 用 default
    - 未设置无 default → 保留 ${VAR} 原样 + 打 WARNING（保持向后兼容）
    """
    def _replace(m: re.Match) -> str:
        body = m.group(1)
        if ":-" in body:
            var_name, default = body.split(":-", 1)
        else:
            var_name, default = body, None
        env_val = os.environ.get(var_name)
        if env_val is not None:
            return env_val
        if default is not None:
            return default
        _LOGGER.warning("[config] env %r 未设置且无默认值，保留占位符", var_name)
        return m.group(0)

    return _ENV_PATTERN.sub(_replace, value)


def _expand_env_recursive(obj: Any) -> Any:
    """递归展开 dict/list/str 中的 ${ENV_VAR}。"""
    if isinstance(obj, dict):
        return {k: _expand_env_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_recursive(x) for x in obj]
    if isinstance(obj, str):
        return _expand_env(obj)
    return obj


def _resolve_config_file() -> Path:
    """决定要读取的 config.json 路径。优先环境变量，其次默认本工程。"""
    env_path = os.environ.get("LIT_AGENT_CONFIG")
    if env_path:
        return Path(env_path)
    return _DEFAULT_CONFIG_FILE


def load_config(config_file: Optional[Path] = None) -> AppConfig:
    """
    从 ``config_file`` (默认本工程根的 ``config.json``) 加载配置。

    v2 行为：
        - 优先读本工程 ``config.json``；
        - 若不存在且**老工程** ``G:\\project\\my_literature\\config.json``
          存在，**一次性迁移**到本工程 ``config.json``（保持 key 不变）；
        - 都没有则用默认值（不会抛异常）。
    """
    cfg = AppConfig()
    target = config_file or _DEFAULT_CONFIG_FILE

    # 一次性迁移：老 config → 新 config
    if not target.exists() and _LEGACY_CONFIG_FILE.exists() and not os.environ.get("LIT_AGENT_NO_MIGRATE"):
        try:
            with open(_LEGACY_CONFIG_FILE, "r", encoding="utf-8") as f:
                legacy_data = json.load(f)
            target.parent.mkdir(parents=True, exist_ok=True)
            # 同时把老路径字段映射成本工程默认（user_pdf / user_code）
            migrated = dict(legacy_data)
            if "papers_dir" in migrated:
                migrated["papers_dir"] = str(_DEFAULT_USER_PDF_DIR)
            if "code_dir" in migrated:
                migrated["code_dir"] = str(_DEFAULT_USER_CODE_DIR)
            if "output_dir" in migrated:
                migrated["output_dir"] = str(_DEFAULT_OUTPUT_DIR)
            with open(target, "w", encoding="utf-8") as f:
                json.dump(migrated, f, ensure_ascii=False, indent=2)
            print(f"[config] 已从 {_LEGACY_CONFIG_FILE} 迁移到 {target}（首次运行）")
        except Exception as e:  # noqa: BLE001
            print(f"[config] 从老工程迁移失败：{e}")

    if target.exists():
        try:
            with open(target, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:  # noqa: BLE001
            print(f"[config] 读取 {target} 失败：{e}，使用默认配置。")
            return cfg

        # 2026-09-03 新增（Phase 0）：递归展开 ${ENV_VAR} 占位符。
        # 必须在所有字段读取之前完成，否则 ModelConfig 拿到的是字面 "${...}"。
        data = _expand_env_recursive(data)

        # --- 模型块 ---
        controller = data.get("controller_model") or data.get("主控模型") or {}
        reader = data.get("reader_model") or data.get("文献阅读模型") or {}
        coder = data.get("coder_model") or data.get("代码阅读模型") or {}

        # 兼容旧 key 大写
        for src in (controller, reader, coder):
            if "API_KEY" in src:
                src["api_key"] = src.pop("API_KEY")
                src["model"] = src.pop("MODEL")
                src["base_url"] = src.pop("BASE_URL")

        cfg.controller_model = ModelConfig(**{k: controller.get(k) for k in ("api_key", "model", "base_url", "context_window")})
        cfg.reader_model = ModelConfig(**{k: reader.get(k) for k in ("api_key", "model", "base_url", "context_window")})
        cfg.coder_model = ModelConfig(**{k: coder.get(k) for k in ("api_key", "model", "base_url", "context_window")})
        # 已知模型补默认 context_window
        cfg.controller_model.context_window = _resolve_context_window(cfg.controller_model)
        cfg.reader_model.context_window = _resolve_context_window(cfg.reader_model)
        cfg.coder_model.context_window = _resolve_context_window(cfg.coder_model)

        # --- 路径块 ---
        cfg.papers_dir = data.get("papers_dir") or data.get("用户文献") or cfg.papers_dir
        cfg.output_dir = data.get("output_dir") or data.get("模型输出目录") or cfg.output_dir
        cfg.code_dir = data.get("code_dir") or data.get("代码保存目录") or cfg.code_dir
        cfg.parsed_pdf_dir = data.get("parsed_pdf_dir") or cfg.parsed_pdf_dir

        # --- LLM 行为参数 ---
        cfg.max_abstract_length = int(data.get("max_abstract_length", cfg.max_abstract_length))
        cfg.similarity_threshold = float(data.get("similarity_threshold", cfg.similarity_threshold))
        cfg.llm_temperature = float(data.get("llm_temperature", cfg.llm_temperature))
        cfg.llm_max_tokens = int(data.get("llm_max_tokens", cfg.llm_max_tokens))

        # --- 检索参数 ---
        cfg.qdrant_url = data.get("qdrant_url") or cfg.qdrant_url
        cfg.embedding_model = data.get("embedding_model") or cfg.embedding_model

        # --- PDF 解析后端（v0.2 新增） ---
        cfg.pdf_parser_backend = (
            data.get("pdf_parser_backend") or cfg.pdf_parser_backend
        )
        cfg.mineru_api_key = data.get("mineru_api_key") or cfg.mineru_api_key
        cfg.mineru_api_key_file = (
            data.get("mineru_api_key_file") or cfg.mineru_api_key_file
        )
        cfg.mineru_language = data.get("mineru_language") or cfg.mineru_language
        cfg.mineru_model_version = (
            data.get("mineru_model_version") or cfg.mineru_model_version
        )
        cfg.mineru_enable_formula = bool(
            data.get("mineru_enable_formula", cfg.mineru_enable_formula)
        )
        cfg.mineru_enable_table = bool(
            data.get("mineru_enable_table", cfg.mineru_enable_table)
        )

    # 自动创建默认目录
    for p in (cfg.papers_dir, cfg.code_dir, cfg.parsed_pdf_dir, cfg.output_dir):
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    return cfg


def save_config(cfg: AppConfig) -> None:
    """把 AppConfig 写回本工程 config.json。"""
    out = {
        "controller_model": {
            "api_key": cfg.controller_model.api_key,
            "model": cfg.controller_model.model,
            "base_url": cfg.controller_model.base_url,
        },
        "reader_model": {
            "api_key": cfg.reader_model.api_key,
            "model": cfg.reader_model.model,
            "base_url": cfg.reader_model.base_url,
        },
        "coder_model": {
            "api_key": cfg.coder_model.api_key,
            "model": cfg.coder_model.model,
            "base_url": cfg.coder_model.base_url,
        },
        "papers_dir": cfg.papers_dir,
        "code_dir": cfg.code_dir,
        "parsed_pdf_dir": cfg.parsed_pdf_dir,
        "output_dir": cfg.output_dir,
        "retrieval_dir": cfg.retrieval_dir,
        "max_abstract_length": cfg.max_abstract_length,
        "similarity_threshold": cfg.similarity_threshold,
        "llm_temperature": cfg.llm_temperature,
        "llm_max_tokens": cfg.llm_max_tokens,
        "qdrant_url": cfg.qdrant_url,
        "embedding_model": cfg.embedding_model,
        "langsmith_project": cfg.langsmith_project,
        "pdf_parser_backend": cfg.pdf_parser_backend,
        "mineru_api_key": cfg.mineru_api_key,
        "mineru_api_key_file": cfg.mineru_api_key_file,
        "mineru_language": cfg.mineru_language,
        "mineru_model_version": cfg.mineru_model_version,
        "mineru_enable_formula": cfg.mineru_enable_formula,
        "mineru_enable_table": cfg.mineru_enable_table,
    }
    _DEFAULT_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(_DEFAULT_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def get_controller_context_window(cfg: "AppConfig") -> int:
    """便捷取主控模型 context_window。"""
    return _resolve_context_window(cfg.controller_model)


# ---------------------------------------------------------------------------
# 简易自检
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = load_config()
    print(f"controller : {cfg.controller_model}")
    print(f"reader     : {cfg.reader_model}")
    print(f"coder      : {cfg.coder_model}")
    print(f"papers_dir : {cfg.papers_dir}")
    print(f"parsed_pdf : {cfg.parsed_pdf_dir}")
    print(f"output_dir : {cfg.output_dir}")
    print(f"qdrant_url : {cfg.qdrant_url}")
