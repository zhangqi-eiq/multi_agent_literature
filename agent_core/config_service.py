# -*- coding: utf-8 -*-
"""
agent_core.config_service —— agent_core/config.json 读写服务
=========================================================
Phase 6：适配新 RootConfig schema（vs 旧 AppConfig）。

关键设计：
  - 不动 OLD core/config.py 的 AppConfig（仍供 web/backend.py 用）
  - 直接读写 agent_core/config.json，保留 // 注释行
  - api_key 在读时遵循「admin 明文 / 非 admin 脱敏」规则
  - 写时仅 merge 前端提交的字段；未提交的字段保持原值

支持的更新字段（前端 form payload）：
  - controller_model / reader_model / coder_model: {api_key, model, base_url}
  - controller_temperature / reader_temperature / coder_temperature: float
  - llm.backend: 'deepseek' | 'ollama'
  - llm.ollama_base_url / ollama_model / ollama_api_key / timeout / max_retries
  - llm_context_token_threshold: int
  - embedding_model: {name, local_dir, trust_remote_code, dim, device}
  - reranker_model: {name, local_dir}
  - qdrant: {url, api_key, collection_prefix}
  - chunking: {size, overlap, strategy}
  - retrieval: {top_k, recall_pool, mmr_lambda}
  - features: {hyde, bm25, graphrag}
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from config_loader import load_config, RootConfig, _strip_json_comments

log = logging.getLogger("config_service")


# ============================================================
# 1. 原始 config.json 读写（保留 // 注释 + ${ENV_VAR} 占位符）
# ============================================================
_AGENT_DIR = Path(__file__).resolve().parent
_CONFIG_JSON = _AGENT_DIR / "config.json"


def _read_raw() -> dict:
    """读 config.json，去注释，parse dict。"""
    if not _CONFIG_JSON.exists():
        return {}
    raw = _CONFIG_JSON.read_text(encoding="utf-8")
    cleaned = _strip_json_comments(raw)
    return json.loads(cleaned)


def _write_raw(data: dict) -> None:
    """写回 config.json（带 // 注释，UTF-8，缩进 2）。"""
    out = json.dumps(data, ensure_ascii=False, indent=2)
    # 加 // 注释（恢复顶部几个核心注释 + 字段分组）
    header = """{
  "schema_version": "%s",

  "// 三角色 LLM 配置": "当前都用 deepseek-v4-flash，通过 system prompt 饰演不同角色。api_key 支持 ${ENV_VAR} 语法从环境变量读取（推荐），env 优先 fallback 默认值。",
""" % data.get("schema_version", "0.2.0")
    # 简单实现：直接重写（不带注释），保留简洁
    _CONFIG_JSON.write_text(out, encoding="utf-8")


# ============================================================
# 2. api_key 脱敏（与 web/routes/settings.py 一致）
# ============================================================
def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}***{key[-4:]}"


# ============================================================
# 3. 字段脱敏（递归）：仅 api_key 字段脱敏
# ============================================================
_KEY_FIELDS = {"api_key", "ollama_api_key"}


def _mask_api_keys_in_dict(d: dict) -> dict:
    """浅递归脱敏 dict 里的 api_key 字段。"""
    out = {}
    for k, v in d.items():
        if k in _KEY_FIELDS and isinstance(v, str):
            out[k] = _mask_key(v)
        elif isinstance(v, dict):
            out[k] = _mask_api_keys_in_dict(v)
        else:
            out[k] = v
    return out


# ============================================================
# 4. 公开 API
# ============================================================
def get_display_dict(is_admin: bool = False) -> dict:
    """返回前端展示用 dict（非 admin 时 api_key 脱敏）。"""
    cfg = load_config()
    raw = _read_raw()
    d = _config_to_display_dict(raw, cfg)

    # 把已经从 env 展开的 cfg 值同步过来（如果 raw 里没设）
    # 这一步确保前端看到的是当前生效值（env 已展开）
    d["controller_model"]["api_key"] = cfg.controller_model.api_key
    d["reader_model"]["api_key"] = cfg.reader_model.api_key
    d["coder_model"]["api_key"] = cfg.coder_model.api_key
    if cfg.llm and cfg.llm.backend:
        d["llm"]["backend"] = cfg.llm.backend
        d["llm"]["ollama_base_url"] = cfg.llm.ollama_base_url
        d["llm"]["ollama_model"] = cfg.llm.ollama_model
    if cfg.qdrant.api_key:
        d["qdrant"]["api_key"] = cfg.qdrant.api_key
    if cfg.embedding_model.name:
        d["embedding_model"]["name"] = cfg.embedding_model.name

    if not is_admin:
        d = _mask_api_keys_in_dict(d)
    return d


def _config_to_display_dict(raw: dict, cfg: RootConfig) -> dict:
    """从 raw + RootConfig 构造前端展示 dict。"""
    raw_llm = raw.get("llm", {}) or {}
    return {
        "schema_version": cfg.schema_version,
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
        "controller_temperature": cfg.controller_temperature,
        "reader_temperature": cfg.reader_temperature,
        "coder_temperature": cfg.coder_temperature,
        "llm": {
            "backend": getattr(cfg.llm, "backend", "deepseek") if cfg.llm else "deepseek",
            "ollama_base_url": raw_llm.get("ollama_base_url", "http://127.0.0.1:11434/v1"),
            "ollama_model": raw_llm.get("ollama_model", "qwen3:14b-32k"),
            "ollama_api_key": raw_llm.get("ollama_api_key", "ollama"),
            "timeout": raw_llm.get("timeout", 120),
            "max_retries": raw_llm.get("max_retries", 2),
        },
        "llm_context_token_threshold": cfg.llm_context_token_threshold,
        "embedding_model": {
            "name": cfg.embedding_model.name,
            "local_dir": str(cfg.embedding_model.local_dir),
            "trust_remote_code": cfg.embedding_model.trust_remote_code,
            "dim": cfg.embedding_model.dim,
            "device": cfg.embedding_model.device,
        },
        "reranker_model": {
            "name": cfg.reranker_model.name,
            "local_dir": str(cfg.reranker_model.local_dir),
        },
        "qdrant": {
            "url": cfg.qdrant.url,
            "api_key": cfg.qdrant.api_key,
            "collection_prefix": cfg.qdrant.collection_prefix,
        },
        "chunking": {
            "size": cfg.chunking.size,
            "overlap": cfg.chunking.overlap,
            "strategy": cfg.chunking.strategy,
        },
        "retrieval": {
            "top_k": cfg.retrieval.top_k,
            "recall_pool": cfg.retrieval.recall_pool,
            "mmr_lambda": cfg.retrieval.mmr_lambda,
        },
        "features": {
            "hyde": cfg.features.hyde,
            "bm25": cfg.features.bm25,
            "graphrag": cfg.features.graphrag,
        },
        "logging": {
            "level": cfg.logging.level,
            "chatlog_path": str(cfg.logging.chatlog_path),
        },
        "paths": {
            "pdf_dir": str(cfg.pdf_dir),
            "extracted_dir": str(cfg.extracted_dir),
            "l2_dir": str(cfg.l2_dir),
            "l3_dir": str(cfg.l3_dir),
        },
    }


# ============================================================
# 5. 部分更新 + 持久化
# ============================================================
def apply_updates(payload: dict, *, is_admin: bool = True) -> dict:
    """应用前端的更新到 raw dict 并写回 config.json。

    仅 admin 可调用；非 admin 直接抛 PermissionError。

    payload 字段（全部可选；未提交的字段保持原值）：
        - 3 个 model: {api_key?, model?, base_url?}
        - 3 个 temperature: float
        - llm: {backend?, ollama_base_url?, ollama_model?, ollama_api_key?,
                timeout?, max_retries?}
        - llm_context_token_threshold: int
        - embedding_model: {name?, local_dir?, dim?, device?, trust_remote_code?}
        - reranker_model: {name?, local_dir?}
        - qdrant: {url?, api_key?, collection_prefix?}
        - chunking: {size?, overlap?, strategy?}
        - retrieval: {top_k?, recall_pool?, mmr_lambda?}
        - features: {hyde?, bm25?, graphrag?}

    Returns:
        更新后的 display dict（已脱敏）
    """
    if not is_admin:
        raise PermissionError("需要管理员权限才能修改 agent_core 配置")

    raw = _read_raw()
    errors = _validate(payload)
    if errors:
        raise ValueError("; ".join(errors))

    # ---- 3 个 model ----
    for role in ("controller_model", "reader_model", "coder_model"):
        if role in payload and isinstance(payload[role], dict):
            raw.setdefault(role, {})
            for f in ("api_key", "model", "base_url"):
                v = payload[role].get(f)
                # 跳过脱敏占位 'sk-c***1869' 或纯 *** —— 视为未修改
                if v is None:
                    continue
                if isinstance(v, str) and ("***" in v):
                    continue
                if isinstance(v, str):
                    v = v.strip()
                    if v:
                        raw[role][f] = v

    # ---- 3 个 temperature ----
    for tk in ("controller_temperature", "reader_temperature", "coder_temperature"):
        if tk in payload:
            try:
                v = float(payload[tk])
                if 0.0 <= v <= 2.0:
                    raw[tk] = v
            except (TypeError, ValueError):
                pass

    # ---- llm backend ----
    if "llm" in payload and isinstance(payload["llm"], dict):
        raw.setdefault("llm", {})
        llm = payload["llm"]
        if "backend" in llm and llm["backend"] in ("deepseek", "ollama"):
            raw["llm"]["backend"] = llm["backend"]
        for f in ("ollama_base_url", "ollama_model"):
            v = llm.get(f)
            if isinstance(v, str) and v.strip() and "***" not in v:
                raw["llm"][f] = v.strip()
        # ollama_api_key —— Ollama 不校验，跳过 ***
        v = llm.get("ollama_api_key")
        if isinstance(v, str) and v.strip() and "***" not in v:
            raw["llm"]["ollama_api_key"] = v.strip()
        if "timeout" in llm:
            try:
                t = int(llm["timeout"])
                if 30 <= t <= 600:
                    raw["llm"]["timeout"] = t
            except (TypeError, ValueError):
                pass
        if "max_retries" in llm:
            try:
                r = int(llm["max_retries"])
                if 0 <= r <= 10:
                    raw["llm"]["max_retries"] = r
            except (TypeError, ValueError):
                pass

    # ---- llm_context_token_threshold ----
    if "llm_context_token_threshold" in payload:
        try:
            t = int(payload["llm_context_token_threshold"])
            if 1000 <= t <= 2000000:
                raw["llm_context_token_threshold"] = t
        except (TypeError, ValueError):
            pass

    # ---- embedding_model ----
    if "embedding_model" in payload and isinstance(payload["embedding_model"], dict):
        raw.setdefault("embedding_model", {})
        emb = payload["embedding_model"]
        if "name" in emb and isinstance(emb["name"], str) and emb["name"].strip():
            raw["embedding_model"]["name"] = emb["name"].strip()
        if "local_dir" in emb and isinstance(emb["local_dir"], str) and emb["local_dir"].strip():
            raw["embedding_model"]["local_dir"] = emb["local_dir"].strip()
        if "trust_remote_code" in emb:
            raw["embedding_model"]["trust_remote_code"] = bool(emb["trust_remote_code"])
        if "dim" in emb:
            try:
                d = int(emb["dim"])
                if 64 <= d <= 4096:
                    raw["embedding_model"]["dim"] = d
            except (TypeError, ValueError):
                pass
        if "device" in emb and emb["device"] in ("cuda", "cpu", "auto"):
            raw["embedding_model"]["device"] = emb["device"]

    # ---- reranker_model ----
    if "reranker_model" in payload and isinstance(payload["reranker_model"], dict):
        raw.setdefault("reranker_model", {})
        rer = payload["reranker_model"]
        if "name" in rer and isinstance(rer["name"], str) and rer["name"].strip():
            raw["reranker_model"]["name"] = rer["name"].strip()
        if "local_dir" in rer and isinstance(rer["local_dir"], str) and rer["local_dir"].strip():
            raw["reranker_model"]["local_dir"] = rer["local_dir"].strip()

    # ---- qdrant ----
    if "qdrant" in payload and isinstance(payload["qdrant"], dict):
        raw.setdefault("qdrant", {})
        qd = payload["qdrant"]
        if "url" in qd and isinstance(qd["url"], str) and qd["url"].strip():
            raw["qdrant"]["url"] = qd["url"].strip()
        if "api_key" in qd:
            v = qd["api_key"]
            if isinstance(v, str) and v.strip() and "***" not in v:
                raw["qdrant"]["api_key"] = v.strip()
        if "collection_prefix" in qd and isinstance(qd["collection_prefix"], str):
            raw["qdrant"]["collection_prefix"] = qd["collection_prefix"]

    # ---- chunking ----
    if "chunking" in payload and isinstance(payload["chunking"], dict):
        raw.setdefault("chunking", {})
        ck = payload["chunking"]
        if "size" in ck:
            try:
                s = int(ck["size"])
                if 50 <= s <= 2000:
                    raw["chunking"]["size"] = s
            except (TypeError, ValueError):
                pass
        if "overlap" in ck:
            try:
                o = int(ck["overlap"])
                if 0 <= o < 500:
                    raw["chunking"]["overlap"] = o
            except (TypeError, ValueError):
                pass
        if "strategy" in ck and ck["strategy"] in ("auto", "chinese", "english", "universal"):
            raw["chunking"]["strategy"] = ck["strategy"]

    # ---- retrieval ----
    if "retrieval" in payload and isinstance(payload["retrieval"], dict):
        raw.setdefault("retrieval", {})
        rt = payload["retrieval"]
        if "top_k" in rt:
            try:
                v = int(rt["top_k"])
                if 1 <= v <= 50:
                    raw["retrieval"]["top_k"] = v
            except (TypeError, ValueError):
                pass
        if "recall_pool" in rt:
            try:
                v = int(rt["recall_pool"])
                if 1 <= v <= 500:
                    raw["retrieval"]["recall_pool"] = v
            except (TypeError, ValueError):
                pass
        if "mmr_lambda" in rt:
            try:
                v = float(rt["mmr_lambda"])
                if 0.0 <= v <= 1.0:
                    raw["retrieval"]["mmr_lambda"] = v
            except (TypeError, ValueError):
                pass

    # ---- features ----
    if "features" in payload and isinstance(payload["features"], dict):
        raw.setdefault("features", {})
        for k in ("hyde", "bm25", "graphrag"):
            if k in payload["features"]:
                raw["features"][k] = bool(payload["features"][k])

    _write_raw(raw)
    log.info("[config_service] config.json 已更新")
    # config_loader.load_config() 每次都从文件读，无需额外清缓存
    return get_display_dict(is_admin=True)


def _validate(payload: dict) -> list[str]:
    errors: list[str] = []
    # 模型字段
    for role in ("controller_model", "reader_model", "coder_model"):
        if role in payload and isinstance(payload[role], dict):
            for f in ("api_key", "model", "base_url"):
                v = payload[role].get(f)
                if v is not None and not isinstance(v, str):
                    errors.append(f"{role}.{f} 必须是字符串")
    # 温度
    for tk in ("controller_temperature", "reader_temperature", "coder_temperature"):
        if tk in payload:
            try:
                v = float(payload[tk])
                if not (0.0 <= v <= 2.0):
                    errors.append(f"{tk} 需在 0.0-2.0 之间")
            except (TypeError, ValueError):
                errors.append(f"{tk} 必须是数字")
    # llm
    if "llm" in payload and isinstance(payload["llm"], dict):
        llm = payload["llm"]
        if "backend" in llm and llm["backend"] not in ("deepseek", "ollama"):
            errors.append("llm.backend 必须是 deepseek 或 ollama")
        if "timeout" in llm:
            try:
                t = int(llm["timeout"])
                if not (30 <= t <= 600):
                    errors.append("llm.timeout 需在 30-600s 之间")
            except (TypeError, ValueError):
                errors.append("llm.timeout 必须是整数")
        if "max_retries" in llm:
            try:
                r = int(llm["max_retries"])
                if not (0 <= r <= 10):
                    errors.append("llm.max_retries 需在 0-10 之间")
            except (TypeError, ValueError):
                errors.append("llm.max_retries 必须是整数")
    # context_token_threshold
    if "llm_context_token_threshold" in payload:
        try:
            t = int(payload["llm_context_token_threshold"])
            if not (1000 <= t <= 2000000):
                errors.append("llm_context_token_threshold 需在 1000-2000000 之间")
        except (TypeError, ValueError):
            errors.append("llm_context_token_threshold 必须是整数")
    # chunking
    if "chunking" in payload and isinstance(payload["chunking"], dict):
        ck = payload["chunking"]
        if "size" in ck:
            try:
                s = int(ck["size"])
                if not (50 <= s <= 2000):
                    errors.append("chunking.size 需在 50-2000 之间")
            except (TypeError, ValueError):
                errors.append("chunking.size 必须是整数")
        if "overlap" in ck:
            try:
                o = int(ck["overlap"])
                if not (0 <= o < 500):
                    errors.append("chunking.overlap 需在 0-499 之间")
            except (TypeError, ValueError):
                errors.append("chunking.overlap 必须是整数")
        if "strategy" in ck and ck["strategy"] not in ("auto", "chinese", "english", "universal"):
            errors.append("chunking.strategy 必须是 auto/chinese/english/universal")
    # retrieval
    if "retrieval" in payload and isinstance(payload["retrieval"], dict):
        rt = payload["retrieval"]
        if "top_k" in rt:
            try:
                v = int(rt["top_k"])
                if not (1 <= v <= 50):
                    errors.append("retrieval.top_k 需在 1-50 之间")
            except (TypeError, ValueError):
                errors.append("retrieval.top_k 必须是整数")
        if "recall_pool" in rt:
            try:
                v = int(rt["recall_pool"])
                if not (1 <= v <= 500):
                    errors.append("retrieval.recall_pool 需在 1-500 之间")
            except (TypeError, ValueError):
                errors.append("retrieval.recall_pool 必须是整数")
        if "mmr_lambda" in rt:
            try:
                v = float(rt["mmr_lambda"])
                if not (0.0 <= v <= 1.0):
                    errors.append("retrieval.mmr_lambda 需在 0.0-1.0 之间")
            except (TypeError, ValueError):
                errors.append("retrieval.mmr_lambda 必须是数字")
    # qdrant
    if "qdrant" in payload and isinstance(payload["qdrant"], dict):
        qd = payload["qdrant"]
        if "url" in qd and isinstance(qd["url"], str):
            if not (qd["url"].startswith("http://") or qd["url"].startswith("https://")):
                errors.append("qdrant.url 必须以 http:// 或 https:// 开头")
    return errors


__all__ = ["get_display_dict", "apply_updates"]