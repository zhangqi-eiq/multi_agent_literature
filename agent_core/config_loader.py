# -*- coding: utf-8 -*-
"""
config.json 加载器（Pydantic 校验 + env 变量 + 路径展开）
=========================================================
功能：
  1. 读取 config.json，移除 // 注释行，解析 JSON
  2. 递归展开 ${ENV_VAR} 语法（env 优先 fallback 默认值）
  3. 递归展开 ./xxx 和 ~/xxx 路径
  4. Pydantic v2 严格校验所有字段

使用：
    from config_loader import load_config
    cfg = load_config()                       # 默认 ./config.json
    cfg = load_config("./custom_config.json")
    print(cfg.pdf_dir)                          # Path 对象
    print(cfg.controller_model.api_key)         # 已展开的 key
"""

import json
import os
import re
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

log = logging.getLogger(__name__)


# ============================================================
# 1. 子配置 schema（Pydantic v2）
# ============================================================
class LLMConfig(BaseModel):
    """三角色 LLM 共用的模型配置。"""
    api_key: str = Field(min_length=1, description="支持 ${ENV_VAR} 语法")
    model: str = Field(min_length=1)
    base_url: str = Field(min_length=1)


class LLMBackendConfig(BaseModel):
    """全局 LLM 后端切换（控制所有角色用同一个 backend）。

    backend='deepseek'（默认）: 用 controller_model / reader_model / coder_model 三套独立配置
    backend='ollama':          用 ollama_base_url + ollama_model，所有角色共用
    """
    backend: Literal["deepseek", "ollama"] = "deepseek"
    # Ollama 配置（backend='ollama' 时生效）
    ollama_base_url: str = "http://127.0.0.1:11434/v1"
    ollama_model: str = "qwen2.5:14b-64k"
    ollama_api_key: str = "ollama"   # Ollama 不校验 key，任意非空字符串
    # 调用超时（Ollama 首次加载模型慢）
    timeout: int = 120
    max_retries: int = 2

    model_config = {"extra": "ignore"}


class EmbeddingConfig(BaseModel):
    """Embedding 模型配置（默认 bge-m3）。"""
    name: str
    local_dir: Path = Field(description="项目内本地目录，优先于远端下载")
    trust_remote_code: bool = True
    dim: int = Field(gt=0, le=4096)
    device: Literal["cuda", "cpu", "auto"] = "auto"


class RerankerConfig(BaseModel):
    """Cross-encoder reranker 配置。"""
    name: str
    local_dir: Path


class QdrantConfig(BaseModel):
    """Qdrant 服务连接配置。"""
    url: str = Field(min_length=1)
    api_key: str = Field(min_length=1)
    collection_prefix: str = ""


class ChunkingConfig(BaseModel):
    """PDF 切分参数。"""
    size: int = Field(gt=0, le=2000)
    overlap: int = Field(ge=0)
    strategy: Literal["auto", "chinese", "english", "universal"] = "auto"

    @field_validator("overlap")
    @classmethod
    def overlap_less_than_size(cls, v, info):
        size = info.data.get("size")
        if size is not None and v >= size:
            raise ValueError(f"overlap ({v}) 必须小于 size ({size})")
        return v


class RetrievalConfig(BaseModel):
    """RAG 检索参数。"""
    top_k: int = Field(gt=0, le=50)
    recall_pool: int = Field(gt=0)
    mmr_lambda: float = Field(ge=0.0, le=1.0)


class FeaturesConfig(BaseModel):
    """特性开关。"""
    hyde: bool = True
    bm25: bool = True
    graphrag: bool = False


class LoggingConfig(BaseModel):
    """日志与 chatlog 配置。"""
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    chatlog_path: Path


# ============================================================
# 2. 顶层 RootConfig
# ============================================================
class RootConfig(BaseModel):
    """agent_graph 顶层配置。"""
    schema_version: str

    # 三角色 LLM
    controller_model: LLMConfig
    reader_model: LLMConfig
    coder_model: LLMConfig

    # 温度（抑制幻觉，0.2 起步）
    controller_temperature: float = Field(ge=0.0, le=2.0, default=0.2)
    reader_temperature: float = Field(ge=0.0, le=2.0, default=0.2)
    coder_temperature: float = Field(ge=0.0, le=2.0, default=0.2)

    # 上下文 token 阈值（超过自动压缩）
    llm_context_token_threshold: int = Field(gt=0, default=8000)

    # LLM 后端（全局切换 deepseek / ollama）
    llm: Optional["LLMBackendConfig"] = None

    # 模型
    embedding_model: EmbeddingConfig
    reranker_model: RerankerConfig

    # Qdrant
    qdrant: QdrantConfig

    # 路径（用 alias 接受大写 JSON 字段）
    pdf_dir: Path = Field(alias="PDF_DIR")
    extracted_dir: Path = Field(alias="EXTRACTED_DIR")
    l2_dir: Path = Field(alias="L2_DIR")
    l3_dir: Path = Field(alias="L3_DIR")

    # 切分 + 检索 + 特性 + 日志
    chunking: ChunkingConfig
    retrieval: RetrievalConfig
    features: FeaturesConfig
    logging: LoggingConfig

    model_config = {"populate_by_name": True, "extra": "ignore"}

    @model_validator(mode="after")
    def warn_paths(self):
        """路径存在性检查（警告而非失败，允许未来路径动态创建）。"""
        for field_name in ["pdf_dir", "extracted_dir", "l2_dir"]:
            p = getattr(self, field_name)
            if not p.exists():
                log.warning(f"[config] {field_name}={p} 不存在（首次运行会被创建）")
        # l3_dir 是单文件路径
        if not self.l3_dir.parent.exists():
            log.warning(f"[config] l3_dir 父目录 {self.l3_dir.parent} 不存在（首次运行会被创建）")
        # embedding/reranker 本地目录不存在时警告
        for field_name in ["embedding_model.local_dir", "reranker_model.local_dir"]:
            obj = self
            for part in field_name.split("."):
                obj = getattr(obj, part)
            if not obj.exists():
                log.warning(f"[config] {field_name}={obj} 不存在（首次运行会下载模型）")
        return self


# ============================================================
# 3. env 变量展开
# ============================================================
_ENV_PATTERN = re.compile(r"\$\{([^}]+)\}")


def expand_env(value: str, *, missing: Literal["keep", "warn", "error"] = "warn") -> str:
    """展开字符串中的 ${ENV_VAR} 占位符。

    Args:
        value: 原始字符串（可能含 ${VAR} 或普通文本）
        missing: env 变量缺失时的处理
            - "keep": 保留原 ${VAR} 占位符
            - "warn": 保留占位符但打印 warning
            - "error": 抛出 ValueError
    """
    def replace(m):
        var_name = m.group(1)
        env_val = os.environ.get(var_name)
        if env_val is None:
            if missing == "warn":
                log.warning(f"[config] env 变量 {var_name} 未设置，保留占位符")
            elif missing == "error":
                raise ValueError(f"env 变量 {var_name} 未设置")
            return m.group(0)  # 保留 ${VAR}
        return env_val

    return _ENV_PATTERN.sub(replace, value)


def _expand_env_recursive(obj: Any) -> Any:
    """递归展开 dict/list/str 中的 ${ENV_VAR}。"""
    if isinstance(obj, dict):
        return {k: _expand_env_recursive(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_expand_env_recursive(x) for x in obj]
    elif isinstance(obj, str):
        return expand_env(obj)
    return obj


# ============================================================
# 4. 路径展开
# ============================================================
_PATH_KEYS = {
    "local_dir",        # EmbeddingConfig / RerankerConfig
    "chatlog_path",     # LoggingConfig
    "pdf_dir", "extracted_dir", "l2_dir", "l3_dir",  # RootConfig（最终路径字段名）
    "PDF_DIR", "EXTRACTED_DIR", "L2_DIR", "L3_DIR",  # JSON 原始大写字段名（expand 前）
}


def expand_path(value: Union[str, Path], base_dir: Path) -> Path:
    """展开 ./xxx 和 ~/xxx 到绝对路径。"""
    s = str(value)
    if s.startswith("~/"):
        s = os.path.expanduser(s)
    p = Path(s)
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def _expand_paths_recursive(obj: Any, base_dir: Path) -> Any:
    """递归展开 dict/list 中以路径字段名为 key 的字符串。"""
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            if k in _PATH_KEYS and isinstance(v, str):
                result[k] = expand_path(v, base_dir)
            else:
                result[k] = _expand_paths_recursive(v, base_dir)
        return result
    elif isinstance(obj, list):
        return [_expand_paths_recursive(x, base_dir) for x in obj]
    return obj


# ============================================================
# 5. config.json 读取 + // 注释处理
# ============================================================
def _strip_json_comments(raw: str) -> str:
    """移除 // 开头的注释行（保留 // 在字符串内的部分）。"""
    lines = []
    for line in raw.splitlines():
        stripped = line.lstrip()
        # 整行注释跳过
        if stripped.startswith("//"):
            continue
        # 行内注释（// 不在字符串里）—— 简单跳过，复杂场景不考虑
        if "//" in line:
            # 启发式：找不在引号里的 //
            in_str = False
            quote_char = None
            for i, ch in enumerate(line):
                if ch in ('"', "'"):
                    if not in_str:
                        in_str = True
                        quote_char = ch
                    elif ch == quote_char:
                        in_str = False
                elif ch == "/" and i + 1 < len(line) and line[i + 1] == "/" and not in_str:
                    line = line[:i].rstrip()
                    break
        lines.append(line)
    return "\n".join(lines)


# ============================================================
# 6. 加载入口
# ============================================================
def load_config(path: Union[str, Path, None] = None,
                *, missing_env: Literal["keep", "warn", "error"] = "warn") -> RootConfig:
    """加载 agent_graph/config.json，返回 Pydantic 校验后的 RootConfig。

    Args:
        path: config.json 路径，默认 ./agent_graph/config.json
        missing_env: env 变量缺失处理（keep/warn/error）

    Raises:
        FileNotFoundError: 配置文件不存在
        ValueError: Pydantic 校验失败 或 env 变量缺失且 missing_env='error'
        json.JSONDecodeError: JSON 解析失败
    """
    if path is None:
        path = Path(__file__).parent / "config.json"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config.json 不存在: {path}")

    log.info(f"[config_loader] 加载 {path}")
    raw = path.read_text(encoding="utf-8")

    # 1. 移除 // 注释
    cleaned = _strip_json_comments(raw)

    # 2. 解析 JSON
    try:
        raw_dict = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"config.json JSON 解析失败: {e}")

    # 3. 展开 env 变量（按 missing_env 策略）
    raw_dict = _recursive_env_expand(raw_dict, missing_env)

    # 4. 展开路径（以 config.json 所在目录为 base_dir）
    base_dir = path.parent
    raw_dict = _expand_paths_recursive(raw_dict, base_dir)

    # 5. Pydantic 校验
    try:
        cfg = RootConfig.model_validate(raw_dict)
    except Exception as e:
        raise ValueError(f"config.json 校验失败:\n{e}")

    log.info(f"[config_loader] 加载成功 (schema_version={cfg.schema_version})")
    return cfg


def _recursive_env_expand(obj: Any, missing: str) -> Any:
    """递归展开 env 变量，传递 missing 策略。"""
    if isinstance(obj, dict):
        return {k: _recursive_env_expand(v, missing) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_recursive_env_expand(x, missing) for x in obj]
    elif isinstance(obj, str):
        return expand_env(obj, missing=missing)
    return obj


# ============================================================
# 7. 命令行调试入口
# ============================================================
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config_path = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        cfg = load_config(config_path)
        print()
        print("=" * 60)
        print(f"  ✅ 配置加载成功 (schema_version={cfg.schema_version})")
        print("=" * 60)
        print(f"  PDF_DIR          : {cfg.pdf_dir}")
        print(f"  EXTRACTED_DIR    : {cfg.extracted_dir}")
        print(f"  L2_DIR           : {cfg.l2_dir}")
        print(f"  L3_DIR           : {cfg.l3_dir}")
        print(f"  Qdrant           : {cfg.qdrant.url}")
        print(f"  embedding_model  : {cfg.embedding_model.name} ({cfg.embedding_model.dim}d, device={cfg.embedding_model.device})")
        print(f"  reranker_model   : {cfg.reranker_model.name}")
        print(f"  chunking         : {cfg.chunking}")
        print(f"  retrieval        : {cfg.retrieval}")
        print(f"  features         : {cfg.features}")
        print(f"  chatlog          : {cfg.logging.chatlog_path}")
        print(f"  controller_model: {cfg.controller_model.model} @ {cfg.controller_model.base_url}")
        print(f"    api_key        : {cfg.controller_model.api_key[:10]}...{cfg.controller_model.api_key[-4:] if len(cfg.controller_model.api_key) > 14 else ''}")
    except Exception as e:
        print(f"\n❌ 配置加载失败: {type(e).__name__}: {e}")
        sys.exit(1)
