# -*- coding: utf-8 -*-
"""
LLM 抽取论文结构化 metadata
=========================================================
从 PDF 正文（前 N 页）用 LLM 抽取：
  标题 / 作者 / 摘要 / 关键词 / 细分领域 / 论文主要方法 / 性能指标总结

设计原则：
  - 严格基于原文，找不到的字段返回 null（不瞎编）
  - 输出严格 JSON 格式（便于直接合并到第三层 JSON）
  - 中文为主，标题/作者保留原文（英文）
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)


# Prompt：让 LLM 从正文抽结构化字段
METADATA_EXTRACT_PROMPT = """你是学术文献分析助手。请从以下论文正文（前 2 页）抽取结构化字段。

# 要求

1. **严格基于原文**，不要补充原文外的信息
2. 字段找不到时返回 `null`（不要瞎编、不要推测）
3. "细分领域" 用 1-3 个简短中文标签（如 ["3D重建", "神经渲染"]）
4. "论文主要方法" 控制在 100-200 字中文简介，**忠诚原文核心**
5. "性能指标总结" 仅在原文有具体数据（如 PSNR/FPS/精度）时填写，否则 `null`
6. 标题、作者、关键词保留**原文**（中英文都行，不要翻译）
7. 如果标题被 Abstract 段截断，尝试合并补全

# 输出 JSON 格式（严格遵守）

```json
{
  "标题": "完整论文标题（保留英文/原文）",
  "作者": ["作者1", "作者2", "..."],
  "摘要": "Abstract 段原文或简明中文摘要",
  "关键词": "原文关键词（英文逗号分隔，无则 null）",
  "细分领域": ["领域1", "领域2"],
  "论文主要方法": "100-200 字中文简介",
  "性能指标总结": "100 字内简短总结 或 null"
}
```

# 论文正文

{text}
"""


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """从 LLM 输出中提取 JSON（容忍 markdown ```json 包裹、前后多余文字）。"""
    # 尝试找 ```json ... ``` 块
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        candidate = m.group(1)
    else:
        # 找第一个 { 到最后一个 }
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        candidate = text[start:end + 1]

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # 尝试简单修复：去掉注释/多余逗号
        cleaned = re.sub(r",\s*}", "}", candidate)
        cleaned = re.sub(r",\s*]", "]", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


async def extract_metadata_from_text(text: str, llm) -> Dict[str, Any]:
    """用 LLM 从 PDF 文本抽结构化字段。

    Args:
        text: PDF 前 N 页文本（< 6000 chars）
        llm: ChatOpenAI 实例（from get_role_llm）

    Returns:
        dict with keys: 标题 / 作者 / 摘要 / 关键词 / 细分领域 / 论文主要方法 / 性能指标总结
        任何字段缺失时为 None
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    # 用 replace 而非 format，避免与 JSON 模板的 {} 冲突
    prompt = METADATA_EXTRACT_PROMPT.replace("{text}", text[:6000])
    try:
        resp = await llm.ainvoke([
            SystemMessage(content="你是学术文献分析助手，严格基于原文抽取字段。"),
            HumanMessage(content=prompt),
        ])
        parsed = _extract_json_from_text(resp.content)
        if parsed is None:
            log.warning(f"[llm_extractor] 无法解析 LLM 输出为 JSON: {resp.content[:200]}")
            return _empty_metadata()
        # 字段补全（缺失填 None）
        return _normalize_metadata(parsed)
    except Exception as e:
        log.error(f"[llm_extractor] LLM 调用失败: {type(e).__name__}: {e}")
        return _empty_metadata()


def extract_metadata_from_text_sync(text: str, llm) -> Dict[str, Any]:
    """同步版本的 metadata 抽取。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    # 用 replace 而非 format，避免与 JSON 模板的 {} 冲突
    prompt = METADATA_EXTRACT_PROMPT.replace("{text}", text[:6000])
    try:
        resp = llm.invoke([
            SystemMessage(content="你是学术文献分析助手，严格基于原文抽取字段。"),
            HumanMessage(content=prompt),
        ])
        parsed = _extract_json_from_text(resp.content)
        if parsed is None:
            log.warning(f"[llm_extractor] 无法解析 LLM 输出为 JSON: {resp.content[:200]}")
            return _empty_metadata()
        return _normalize_metadata(parsed)
    except Exception as e:
        log.error(f"[llm_extractor] LLM 调用失败: {type(e).__name__}: {e}")
        return _empty_metadata()


# ============================================================
# 辅助函数
# ============================================================
def _empty_metadata() -> Dict[str, Any]:
    return {
        "标题": None,
        "作者": [],
        "摘要": None,
        "关键词": None,
        "细分领域": [],
        "论文主要方法": None,
        "性能指标总结": None,
    }


def _normalize_metadata(raw: Dict[str, Any]) -> Dict[str, Any]:
    """字段规范化：缺字段补 None，多余字段忽略，类型统一。"""
    defaults = _empty_metadata()
    out = defaults.copy()
    for key in defaults.keys():
        if key in raw:
            v = raw[key]
            if v is None or v == "" or v == "null":
                out[key] = defaults[key]   # 用默认空值
            elif key == "作者" and isinstance(v, str):
                # 兼容 LLM 返回字符串作者
                out[key] = [s.strip() for s in re.split(r"[,，;；]\s*", v) if s.strip()]
            elif key == "细分领域" and isinstance(v, str):
                out[key] = [s.strip() for s in re.split(r"[,，;；]\s*", v) if s.strip()]
            elif key == "关键词" and isinstance(v, list):
                out[key] = ", ".join(str(x).strip() for x in v if x)
            else:
                out[key] = v
    return out
