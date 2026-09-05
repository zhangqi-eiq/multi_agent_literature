# -*- coding: utf-8 -*-
"""
GraphRAG Prompt 模板 + 实体/关系类型定义
=========================================================
- 学术通用型实体类型（覆盖 CV/NLP/ML 等多领域）
- 关系类型（覆盖"扩展/使用/评测"等常见关系）
- 实体抽取 prompt
"""

# ============================================================
# 学术通用型实体类型
# ============================================================
ENTITY_TYPES = [
    "METHOD",      # 方法/算法/模型架构
    "CONCEPT",     # 概念/理论/原理
    "DATASET",     # 数据集/基准
    "METRIC",      # 评估指标 (PSNR, LPIPS, F1...)
    "TASK",        # 任务 (depth estimation, novel view synthesis)
    "HARDWARE",    # 硬件 (RTX 3090, GPU)
    "PARAMETER",   # 超参数/公式符号
    "LIBRARY",     # 库/框架 (PyTorch, CUDA)
    "PERSON",      # 作者/研究者（可选）
]


# ============================================================
# 关系类型
# ============================================================
RELATION_TYPES = [
    "EXTENDS",            # A 扩展 B（如 3D-HGS extends 3DGS）
    "BASED_ON",           # A 基于 B
    "USES",               # A 使用 B
    "MEASURES",           # A 用 B 测量/评估
    "EVALUATES_ON",       # A 在 B 上评测
    "PROPOSED_BY",        # A 由 B 提出
    "IMPROVES",           # A 改进了 B
    "COMPARED_WITH",      # A 与 B 对比
    "APPLIES_TO",         # A 应用于 B
    "RELATED_TO",         # A 与 B 相关（兜底）
]


# ============================================================
# 实体抽取 Prompt（运行时拼接，不用 format）
# ============================================================
def _build_entity_extract_prompt(heading: str, text: str) -> str:
    """构造实体抽取 prompt（避免 str.format 与 JSON 模板的 {} 冲突）。"""
    entity_types_str = " | ".join(ENTITY_TYPES)
    relation_types_str = " | ".join(RELATION_TYPES)
    return f"""你是学术文献知识图谱构建助手。请从以下论文段落抽取实体和关系。

【输出 JSON 格式】（严格遵守）
```json
{{
  "entities": [
    {{"name": "实体名（保留英文原文，如 '3D Gaussian Splatting'）",
     "type": "{entity_types_str}",
     "description": "一句话中文描述"}}
  ],
  "relations": [
    {{"source": "源实体名",
      "target": "目标实体名",
      "type": "{relation_types_str}",
      "description": "一句话中文描述"}}
  ]
}}
```

【要求】
1. **严格基于原文**，不要瞎编，不要补充原文外知识
2. 实体去重：同概念不同写法视为同一实体（保留最规范的写法）
3. 关系要具体（如 "uses" 而不是 "related_to"）
4. 类型必须严格按上面枚举，**不要创造新类型**
5. 没出现的实体不抽；段落里没有关系的就返回空 relations
6. **专注**真正重要的实体（方法、概念、指标、数据集），跳过套话

【论文段落】（chunk 来自该章节，§heading 是章节标题）：
§ {heading}

{text}

【输出】：
"""


ENTITY_EXTRACT_PROMPT = _build_entity_extract_prompt  # 暴露构建函数，调用方按需调用