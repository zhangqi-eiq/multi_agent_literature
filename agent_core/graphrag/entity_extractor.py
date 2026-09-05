# -*- coding: utf-8 -*-
"""
实体抽取（LLM 从 chunk 抽取实体和关系）
=========================================================
- 兼容 DeepSeek / Ollama / 其他 OpenAI 兼容后端
- 鲁棒 prompt：完整英文字段名示例（避免 Qwen 输出中文字段名）
- 5 级 JSON 容错解析：```json → ``` → 第一个 {} → 容错修复 → 字段名映射 → 失败空
- 重试机制：失败 retry 1-2 次
- 字段名归一化：把 LLM 输出的中文/拼写错误字段名映射回标准英文

设计参考：docs/local_llm_setup.md § 8
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


# ============================================================
# 1. 5 级 JSON 容错解析
# ============================================================
def _extract_json_from_text(text: str) -> Dict[str, Any]:
    """5 级容错从 LLM 输出提取 JSON。

    Level 1: ```json ... ``` 块
    Level 2: ``` ... ``` 块（无 json 标记）
    Level 3: 第一个 { 到最后一个 }
    Level 4: 容错修复（去注释/多余逗号）
    Level 5: 字段名映射（中文 → 英文）+ 强制结构
    """
    candidate = _try_extract_json_block(text)
    if candidate is None:
        return {"entities": [], "relations": []}

    parsed = _parse_json_lenient(candidate)
    if parsed is None:
        log.warning(f"[entity_extractor] JSON 5 级解析都失败: {text[:200]}")
        return {"entities": [], "relations": []}

    # 字段名归一化（中文 → 英文）
    normalized = _normalize_field_names(parsed)

    # 强制结构（确保 entities / relations 是 list）
    return {
        "entities": normalized.get("entities", []) or [],
        "relations": normalized.get("relations", []) or [],
    }


def _try_extract_json_block(text: str) -> Optional[str]:
    """Level 1-3：尝试提取 JSON 字符串。"""
    # Level 1: ```json ... ``` 块
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)

    # Level 2: ``` ... ``` 块（无 json 标记）
    m = re.search(r"```\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)

    # Level 3: 第一个 { 到最后一个 }
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start:end + 1]


def _parse_json_lenient(candidate: str) -> Optional[Dict[str, Any]]:
    """Level 4：尝试解析 + 容错修复。"""
    # 直接解析
    try:
        obj = json.loads(candidate)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass

    # 容错修复（去注释/多余逗号/控制字符）
    cleaned = candidate

    # 去掉 // 单行注释
    cleaned = re.sub(r"//[^\n]*", "", cleaned)
    # 去掉 /* */ 多行注释
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)
    # 去多余逗号（, } / , ]）
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    # 修复单引号为双引号（key）
    cleaned = re.sub(r"'([^']*?)'\s*:", r'"\1":', cleaned)
    cleaned = re.sub(r":\s*'([^']*?)'", r':"\1"', cleaned)

    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


# ============================================================
# 2. 字段名归一化（中文 → 英文）
# ============================================================
# 常见字段名映射（覆盖 Qwen2.5 / DeepSeek / 其他模型的中英文差异）
_FIELD_ALIASES = {
    # entities 容器
    "entities": "entities",
    "实体": "entities",
    "Entity": "entities",
    "Entities": "entities",
    "实体列表": "entities",
    "entityList": "entities",
    # relations 容器
    "relations": "relations",
    "关系": "relations",
    "Relation": "relations",
    "Relations": "relations",
    "关系列表": "relations",
    "relationList": "relations",
    # entity 字段
    "name": "name",
    "名称": "name",
    "实体名": "name",
    "实体名称": "name",
    "实体名字": "name",
    "标题": "name",
    # type 字段
    "type": "type",
    "类型": "type",
    "实体类型": "type",
    "category": "type",
    # description 字段
    "description": "description",
    "描述": "description",
    "说明": "description",
    "definition": "description",
    # relation 字段
    "source": "source",
    "源实体": "source",
    "主体": "source",
    "源": "source",
    "from": "source",
    "head": "source",
    "target": "target",
    "目标实体": "target",
    "客体": "target",
    "目标": "target",
    "to": "target",
    "tail": "target",
}


# ============================================================
# 关系 type 枚举（与 _FIELD_ALIASES 配套）
# ============================================================
_RELATION_TYPE_ALIASES = {
    "EXTENDS": "EXTENDS",
    "扩展": "EXTENDS",
    "BASED_ON": "BASED_ON",
    "基于": "BASED_ON",
    "USES": "USES",
    "使用": "USES",
    "MEASURES": "MEASURES",
    "测量": "MEASURES",
    "EVALUATES_ON": "EVALUATES_ON",
    "在...上评测": "EVALUATES_ON",
    "PROPOSED_BY": "PROPOSED_BY",
    "由...提出": "PROPOSED_BY",
    "IMPROVES": "IMPROVES",
    "改进了": "IMPROVES",
    "COMPARED_WITH": "COMPARED_WITH",
    "与...对比": "COMPARED_WITH",
    "APPLIES_TO": "APPLIES_TO",
    "应用于": "APPLIES_TO",
    "RELATED_TO": "RELATED_TO",
    "与...相关": "RELATED_TO",
}


def _normalize_relation_type(t: str) -> str:
    """把关系 type 归一化到标准枚举值（不在枚举里 → RELATED_TO）。"""
    if not t:
        return "RELATED_TO"
    normalized = _RELATION_TYPE_ALIASES.get(t, t.upper())
    # 二次校验：必须是标准枚举之一
    valid_types = {
        "EXTENDS", "BASED_ON", "USES", "MEASURES", "EVALUATES_ON",
        "PROPOSED_BY", "IMPROVES", "COMPARED_WITH", "APPLIES_TO", "RELATED_TO",
    }
    if normalized in valid_types:
        return normalized
    return "RELATED_TO"  # fallback


def _normalize_field_names(obj: Dict[str, Any]) -> Dict[str, Any]:
    """把 obj 的 key 归一化到标准字段名（递归）。"""
    out = {}
    for k, v in obj.items():
        new_k = _FIELD_ALIASES.get(k, k)
        if new_k == "entities" and isinstance(v, list):
            # 递归处理 entity list（用 entity 归一化器）
            out[new_k] = [_normalize_entity_item(item) for item in v]
        elif new_k == "relations" and isinstance(v, list):
            # 递归处理 relation list（用 relation 归一化器）
            out[new_k] = [_normalize_relation_item(item) for item in v]
        else:
            out[new_k] = v
    return out


def _normalize_entity_item(item: Any) -> Any:
    """归一化单个 entity dict（字段名 + entity.type）。"""
    if not isinstance(item, dict):
        return item
    out = {}
    for k, v in item.items():
        new_k = _FIELD_ALIASES.get(k, k)
        # entity.type 归一化（不在枚举里 → CONCEPT）
        if new_k == "type" and isinstance(v, str):
            v = _normalize_entity_type(v)
        out[new_k] = v
    return out


def _normalize_relation_item(item: Any) -> Any:
    """归一化单个 relation dict（字段名 + relation.type）。"""
    if not isinstance(item, dict):
        return item
    out = {}
    for k, v in item.items():
        new_k = _FIELD_ALIASES.get(k, k)
        # relation.type 归一化（不在枚举里 → RELATED_TO）
        if new_k == "type" and isinstance(v, str):
            v = _normalize_relation_type(v)
        out[new_k] = v
    return out


# 向后兼容：保留旧函数名（修复 bug 前调用方可能依赖）
_normalize_item = _normalize_entity_item


# ============================================================
# Entity type 归一化（修复 2026-09-02 bug：之前 entity.type 被错误归一化到 RELATED_TO）
# ============================================================
_ENTITY_TYPE_ALIASES = {
    "METHOD": "METHOD",
    "方法": "METHOD", "算法": "METHOD", "模型": "METHOD", "架构": "METHOD", "框架": "METHOD", "模型架构": "METHOD",
    "CONCEPT": "CONCEPT",
    "概念": "CONCEPT", "理论": "CONCEPT", "原理": "CONCEPT", "思想": "CONCEPT",
    "DATASET": "DATASET",
    "数据集": "DATASET", "基准": "DATASET", "数据库": "DATASET",
    "METRIC": "METRIC",
    "指标": "METRIC", "评估指标": "METRIC", "度量": "METRIC", "评价指标": "METRIC",
    "TASK": "TASK",
    "任务": "TASK", "应用": "TASK", "场景": "TASK",
    "HARDWARE": "HARDWARE",
    "硬件": "HARDWARE", "GPU": "HARDWARE", "CPU": "HARDWARE",
    "PARAMETER": "PARAMETER",
    "参数": "PARAMETER", "超参数": "PARAMETER", "公式符号": "PARAMETER",
    "LIBRARY": "LIBRARY",
    "库": "LIBRARY", "框架库": "LIBRARY", "工具": "LIBRARY", "工具包": "LIBRARY",
    "PERSON": "PERSON",
    "人": "PERSON", "作者": "PERSON", "研究者": "PERSON", "人物": "PERSON",
}


def _normalize_entity_type(t: str) -> str:
    """把 entity type 归一化到标准枚举值（不在枚举里 → CONCEPT）。"""
    if not t:
        return "CONCEPT"
    normalized = _ENTITY_TYPE_ALIASES.get(t, t.upper())
    valid_types = {
        "METHOD", "CONCEPT", "DATASET", "METRIC", "TASK",
        "HARDWARE", "PARAMETER", "LIBRARY", "PERSON",
    }
    if normalized in valid_types:
        return normalized
    return "CONCEPT"  # entity fallback（区别于 relation 的 RELATED_TO）


# ============================================================
# 启发式 type 推断（从 entity.name 反推 type，用于修复 2026-09-02 之前丢失的 type 数据）
# ============================================================
# 常见 PERSON 姓氏（中英文常见姓氏，覆盖学术论文作者）
_PERSON_SURNAMES = {
    # 中文姓氏
    "wang", "li", "zhang", "chen", "liu", "yang", "huang", "wu", "zhou", "sun",
    "zhao", "xu", "sun", "ma", "zhu", "hu", "guo", "lin", "luo", "gao",
    "梁", "王", "李", "张", "陈", "刘", "杨", "黄", "吴", "周",
    # 英文姓氏
    "smith", "johnson", "williams", "brown", "jones", "miller", "davis", "garcia",
    "kim", "lee", "park", "choi", "kang", "jeong", "yamamoto", "tanaka", "sato",
    "kot", "wen", "guo", "fei",
}

# 常见 DATASET 关键词（精确匹配）
_DATASET_KEYWORDS = {
    "kitti", "nyu", "ade20k", "cityscapes", "imagenet", "coco", "voc", "pascal",
    "dogaussian", "blendedmvs", "hypersim", "virtual kitti", "da-2k", "diw",
    "tanks and temples", "scannet", "matterport3d", "replica", "deepfashion",
    "modelnet", "shapenet", "nerf-synthetic", "llff", "mip-nerf", "bleff",
    "eth3d", "middlebury", "diod", "apolloscapes", "waymo", "argoverse",
    "stanford3d", "omniobject3d", "objaverse", "hypersim",
}

# 常见 METRIC 名称（精确匹配）
_METRIC_KEYWORDS = {
    "psnr", "lpips", "ssim", "fid", "is", "mse", "mae", "rmse", "absrel",
    "δ<1.25", "δ<1.25^2", "δ<1.25^3", "mIoU", "iou", "ap", "map",
    "f1", "precision", "recall", "accuracy", "auc", "ber", "nll",
    "chamfer", "chamfer distance", "earth mover", "emd", "fid-score",
    "spectral", "mems", "fps", "ms", "spl", "t-closeness", "kl",
}

# 常见 LIBRARY 名称
_LIBRARY_KEYWORDS = {
    "pytorch", "tensorflow", "keras", "jax", "flax", "numpy", "scipy",
    "opencv", "pillow", "matplotlib", "scikit-learn", "sklearn",
    "huggingface", "transformers", "diffusers", "accelerate",
    "cuda", "cudnn", "opengl", "three.js", "threestudio", "tiny-cuda-nn",
    "nerfacc", "torch", "triton", "kaolin", "pytorch3d", "mmcv", "mmdet",
}

# 常见 HARDWARE 关键词
_HARDWARE_KEYWORDS = {
    "gpu", "cpu", "tpu", "fpga", "asic", "rtx", "rtx 3090", "rtx 4090",
    "a100", "a800", "h100", "v100", "t4", "k80", "titan", "tesla",
    "gtx", "quadro", "radeon",
}

# 常见 TASK 关键词（含这些词的 entity 多半是 task）
_TASK_KEYWORDS = {
    "estimation", "synthesis", "segmentation", "classification", "detection",
    "reconstruction", "tracking", "generation", "rendering", "compression",
    "novel view", "depth estimation", "depth prediction", "depth completion",
    "denoising", "super-resolution", "upsampling", "registration", "matching",
    "inpainting", "colorization", "transfer",
}


def _infer_entity_type_from_name(name: str) -> str:
    """从 entity.name 启发式推断 type（修复 cache 数据时使用，无需 LLM）。

    规则（优先级从高到低）：
      1. PERSON：纯人名（含常见姓氏 + 名字部分）
      2. DATASET：精确匹配已知数据集
      3. METRIC：精确匹配已知指标
      4. LIBRARY：精确匹配已知库/框架
      5. HARDWARE：精确匹配已知硬件
      6. TASK：含 task 关键词
      7. METHOD：含 method 关键词（loss/network/transformer/encoder/decoder/...）
      8. CONCEPT：默认

    Args:
        name: entity name

    Returns:
        标准 type 字符串
    """
    if not name:
        return "CONCEPT"

    n = name.strip().lower()

    # 1. PERSON：含常见姓氏 + 至少 2 个 token（如 "Yufei Wang"）
    tokens = name.split()
    if 2 <= len(tokens) <= 4:
        # 检查任意 token 是常见姓氏
        for t in tokens:
            if t.lower().strip(".,") in _PERSON_SURNAMES:
                # 排除组织名（如 "Sun Yat-sen University"）
                org_words = {"university", "laboratory", "institute", "inc", "corp", "公司", "大学", "实验室", "研究所"}
                if not any(o in name.lower() for o in org_words):
                    return "PERSON"

    # 2-5. 精确关键词匹配（小写比较）
    if n in _DATASET_KEYWORDS or any(k in n for k in _DATASET_KEYWORDS if len(k) > 4):
        return "DATASET"
    if n in _METRIC_KEYWORDS or n.upper() in {m.upper() for m in _METRIC_KEYWORDS}:
        return "METRIC"
    if n in _LIBRARY_KEYWORDS or any(k in n for k in _LIBRARY_KEYWORDS if len(k) > 4):
        return "LIBRARY"
    if n in _HARDWARE_KEYWORDS or any(k in n for k in _HARDWARE_KEYWORDS if len(k) > 3):
        return "HARDWARE"

    # 6. TASK 关键词
    for kw in _TASK_KEYWORDS:
        if kw in n:
            return "TASK"

    # 7. METHOD 关键词
    method_keywords = {
        "loss", "network", "transformer", "encoder", "decoder", "diffusion",
        "attention", "gaussian", "nerf", "3dgs", "splatting", "model",
        "method", "approach", "framework", "algorithm", "architecture",
        "training", "optimization", "regularization", "loss function",
        "cnn", "vit", "mvit", "gnn", "llm", "mlp", "rnn", "lstm",
    }
    for kw in method_keywords:
        if kw in n:
            return "METHOD"

    # 8. 默认 CONCEPT
    return "CONCEPT"
    return out


# ============================================================
# 3. 鲁棒 prompt（避免字段名是中文）
# ============================================================
def _build_robust_prompt(heading: str, text: str) -> str:
    """构造实体抽取 prompt：完整英文字段名 + 中文说明 + 强化输出要求。"""
    from .prompts import ENTITY_TYPES, RELATION_TYPES

    entity_types_str = " | ".join(ENTITY_TYPES)
    relation_types_str = " | ".join(RELATION_TYPES)
    return f"""你是学术文献知识图谱构建助手。请从以下论文段落抽取实体和关系。

【输出 JSON 格式】（严格按以下字段名，**不要改名、不要用中文**）
{{
  "entities": [
    {{
      "name": "3D Gaussian Splatting",
      "type": "METHOD",
      "description": "基于高斯椭球的神经渲染方法"
    }}
  ],
  "relations": [
    {{
      "source": "3D-HGS",
      "target": "3D-GS",
      "type": "EXTENDS",
      "description": "Half-Gaussian 扩展了 3D-GS"
    }}
  ]
}}

【字段名严格规范】
- entities: 实体数组
  - name: 实体名（保留英文原文）
  - type: {entity_types_str}
  - description: 一句话中文描述
- relations: 关系数组
  - source: 源实体 name
  - target: 目标实体 name
  - type: {relation_types_str}
  - description: 一句话中文描述

【要求】
1. **只输出一个 JSON 对象**（不要 ```json``` 包裹，不要任何额外文字）
2. 字段名严格用英文 entities/name/type/description/source/target（**绝不要用中文键名**）
3. type 必须是上面枚举之一（不要创造新类型）
4. 严格基于原文，不要瞎编
5. 实体去重：同概念不同写法视为同一实体（保留最规范的）
6. 跳过套话，专注真正重要的实体（方法、概念、指标、数据集）

【段落】（chunk 来自 §{heading}）：
{text[:4000]}

【输出 JSON】：
"""


# ============================================================
# 4. 单 chunk 抽取（含重试）
# ============================================================
def extract_entities_from_chunk(
    chunk_text: str,
    heading: str,
    llm,
    chunk_id: int = 0,
    *,
    max_retries: int = 2,
) -> Dict[str, Any]:
    """从单个 chunk 抽取实体和关系（带重试）。

    Args:
        chunk_text: chunk 文本
        heading: chunk 所在章节标题
        llm: ChatOpenAI 实例（DeepSeek / Ollama 都兼容）
        chunk_id: 用于日志
        max_retries: 失败重试次数

    Returns:
        {"entities": [...], "relations": [...]}（失败时为 {"entities": [], "relations": []}）
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = _build_robust_prompt(heading, chunk_text)
    system = (
        "你是学术文献知识图谱构建助手。"
        "严格基于原文抽取实体和关系，**只输出 JSON 对象**（英文字段名，不要任何解释）。"
    )

    for attempt in range(max_retries + 1):
        try:
            resp = llm.invoke([
                SystemMessage(content=system),
                HumanMessage(content=prompt),
            ])
            result = _extract_json_from_text(resp.content)
            if result["entities"] or result["relations"]:
                return result
            log.warning(f"[entity_extractor] chunk #{chunk_id} attempt {attempt + 1} 返回空，retry...")
        except Exception as e:
            log.error(f"[entity_extractor] chunk #{chunk_id} attempt {attempt + 1} 异常: {type(e).__name__}: {e}")

    return {"entities": [], "relations": []}


# ============================================================
# 4.5 两阶段抽取（先抽实体，再抽关系）
# ============================================================
def _build_entities_only_prompt(heading: str, text: str) -> str:
    """阶段 1 prompt：只抽实体，不考虑关系。"""
    from .prompts import ENTITY_TYPES
    entity_types_str = " | ".join(ENTITY_TYPES)
    return f"""你是学术文献知识图谱构建助手。请从以下论文段落中**只抽取实体**，不要抽取关系。

【输出 JSON 格式】（严格遵守）
```json
{{
  "entities": [
    {{"name": "实体名（保留英文原文）", "type": "{entity_types_str}", "description": "一句话中文描述"}}
  ]
}}
```

【要求】
1. **只输出一个 JSON 对象**（不要 ```json``` 包裹）
2. 字段名严格用英文 entities / name / type / description（**绝不要用中文键名**）
3. type 必须是上面枚举之一
4. **宁可多抽不要漏抽**——所有出现的名词性概念（方法、概念、指标、数据集、人物）都列出
5. 严格基于原文，不要瞎编
6. 实体去重：同概念不同写法视为同一实体

【完整 3 个示例】
输入: "We propose ContextGS, a compact method for 3D Gaussian Splatting based on anchor-level context."
输出: {{"entities": [{{"name":"ContextGS","type":"METHOD","description":"基于 anchor 级别上下文的紧凑 3DGS 压缩方法"}},{{"name":"3D Gaussian Splatting","type":"METHOD","description":"3D 高斯泼溅渲染方法"}},{{"name":"anchor-level context","type":"CONCEPT","description":"anchor 级别上下文机制"}}]}}

输入: "We use bitstream coding and propose an anchor partitioning strategy."
输出: {{"entities": [{{"name":"bitstream coding","type":"METHOD","description":"比特流编码方法"}},{{"name":"anchor partitioning strategy","type":"CONCEPT","description":"anchor 划分策略"}}]}}

输入: "Results on the Quebec, Pompidou, Hollywood scenes show +0.5 dB."
输出: {{"entities": [{{"name":"Quebec","type":"DATASET","description":"魁北克场景数据集"}},{{"name":"Pompidou","type":"DATASET","description":"蓬皮杜场景数据集"}},{{"name":"Hollywood","type":"DATASET","description":"好莱坞场景数据集"}},{{"name":"0.5 dB","type":"METRIC","description":"性能提升 0.5 dB"}}]}}

【段落】（chunk 来自 §{heading}）：
{text[:4000]}

【输出 JSON】：
"""


def _build_relations_only_prompt(entities: List[Dict], heading: str, text: str) -> str:
    """阶段 2 prompt：给定实体列表 + chunk 文本，抽取关系。"""
    from .prompts import RELATION_TYPES
    relation_types_str = " | ".join(RELATION_TYPES)

    # 实体列表（name + type 简短展示）
    entity_lines = []
    for e in entities:
        name = e.get("name", "")
        type_ = e.get("type", "")
        if name:
            entity_lines.append(f"- {name} ({type_})")
    entities_str = "\n".join(entity_lines) if entity_lines else "（无）"

    return f"""你是学术文献知识图谱构建助手。请基于以下**已识别的实体**和论文段落，抽取这些实体之间的**关系**。

【已知实体列表】（共 {len(entities)} 个）
{entities_str}

【输出 JSON 格式】（严格遵守）
```json
{{
  "relations": [
    {{"source": "实体A name", "target": "实体B name", "type": "EXTENDS", "description": "一句话中文描述"}}
  ]
}}
```

【要求】
1. **只输出一个 JSON 对象**（不要 ```json``` 包裹）
2. 字段名严格用英文 relations / source / target / type / description
3. type 必须是：{relation_types_str}（绝不要创造新类型）
4. source / target 必须**精确匹配**上面"已知实体列表"中的 name
5. 只抽取**这个段落里明确表达**的关系（不要推测）
6. 段子里没有任何关系的，返回 `{{"relations": []}}`

【段落】（chunk 来自 §{heading}）：
{text[:4000]}

【输出 JSON】：
"""


def _extract_entities_only(text: str, llm) -> List[Dict[str, Any]]:
    """阶段 1：只抽实体。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    prompt = _build_entities_only_prompt("", text)  # heading 由外部传入
    system = "你是实体抽取助手。**只输出 JSON 对象**（英文字段名）。"

    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        result = _extract_json_from_text(resp.content)
        return result.get("entities", [])
    except Exception:
        return []


def _extract_relations_only(entities: List[Dict], heading: str, text: str, llm) -> List[Dict[str, Any]]:
    """阶段 2：抽关系（给定实体列表 + chunk）。"""
    from langchain_core.messages import HumanMessage, SystemMessage

    if not entities:
        return []

    prompt = _build_relations_only_prompt(entities, heading, text)
    system = "你是关系抽取助手。**只输出 JSON 对象**（英文字段名）。"

    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        result = _extract_json_from_text(resp.content)
        return result.get("relations", [])
    except Exception:
        return []


def extract_two_stage(
    chunk_text: str,
    heading: str,
    llm,
    chunk_id: int = 0,
    *,
    max_retries: int = 1,
) -> Dict[str, Any]:
    """两阶段抽取：先抽实体（阶段1）→ 再抽关系（阶段2）。

    优势：每次 LLM 只做一个任务，小模型表现更稳。
    代价：2× 延迟（5.8s → 11.6s/chunk）。

    Returns:
        {"entities": [...], "relations": [...]}
    """
    # 阶段 1：只抽实体
    entities = _extract_entities_only(chunk_text, llm)
    if not entities:
        return {"entities": [], "relations": []}

    # 阶段 2：抽关系
    relations = _extract_relations_only(entities, heading, chunk_text, llm)

    return {"entities": entities, "relations": relations}


def batch_extract_two_stage(
    chunks: List[Dict[str, Any]],
    llm,
    *,
    progress_every: int = 20,
) -> List[Dict[str, Any]]:
    """批量两阶段抽取。"""
    results = []
    n = len(chunks)
    n_retry = 0

    for i, ch in enumerate(chunks):
        result = extract_two_stage(
            chunk_text=ch["text"],
            heading=ch.get("heading", ""),
            llm=llm,
            chunk_id=ch.get("chunk_id", i),
        )
        if not (result["entities"] or result["relations"]):
            n_retry += 1

        # 注入 source 字段
        for e in result["entities"]:
            e["_source_chunk_id"] = ch.get("chunk_id", i)
            e["_paper_id"] = ch.get("paper_id", "")
        for r in result["relations"]:
            r["_source_chunk_id"] = ch.get("chunk_id", i)
            r["_paper_id"] = ch.get("paper_id", "")

        results.append(result)

        if progress_every and (i + 1) % progress_every == 0:
            log.info(f"[entity_extractor] 两阶段进度 {i + 1}/{n}（空结果 {n_retry} 个）")

    log.info(f"[entity_extractor] 两阶段完成 {n}/{n}（{n_retry} 个空结果）")
    return results


# ============================================================
# 5. 批量抽取（含重试 + 进度日志 + source 字段注入）
# ============================================================
def batch_extract_entities(
    chunks: List[Dict[str, Any]],
    llm,
    *,
    progress_every: int = 20,
    max_retries: int = 2,
) -> List[Dict[str, Any]]:
    """批量抽取：每个 chunk 一次 LLM 调用（带重试 + 进度日志）。

    Args:
        chunks: list of {"chunk_id", "text", "heading", "paper_id"} dict
        llm: ChatOpenAI 实例
        progress_every: 每 N 个打印一次进度（0=不打印）
        max_retries: 每个 chunk 的重试次数

    Returns:
        与 chunks 等长的 list，每个是 {"entities": [...], "relations": [...]}
    """
    results = []
    n = len(chunks)
    n_retry = 0  # 统计触发了重试的 chunk 数

    for i, ch in enumerate(chunks):
        result = extract_entities_from_chunk(
            chunk_text=ch["text"],
            heading=ch.get("heading", ""),
            llm=llm,
            chunk_id=ch.get("chunk_id", i),
            max_retries=max_retries,
        )
        if not (result["entities"] or result["relations"]):
            n_retry += 1

        # 注入 source_chunk_id + paper_id，方便 KGBuilder 关联
        for e in result["entities"]:
            e["_source_chunk_id"] = ch.get("chunk_id", i)
            e["_paper_id"] = ch.get("paper_id", "")
        for r in result["relations"]:
            r["_source_chunk_id"] = ch.get("chunk_id", i)
            r["_paper_id"] = ch.get("paper_id", "")

        results.append(result)

        if progress_every and (i + 1) % progress_every == 0:
            log.info(f"[entity_extractor] 进度 {i + 1}/{n}（空结果 {n_retry} 个）")

    log.info(f"[entity_extractor] 完成 {n}/{n} chunks（{n_retry} 个返回空，{n - n_retry} 个有结果）")
    return results