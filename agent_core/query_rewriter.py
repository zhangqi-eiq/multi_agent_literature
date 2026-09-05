# -*- coding: utf-8 -*-
"""
Query 改写模块（HyDE / 扩展改写）
=========================================================
解决"用户短 query 召回不准"的问题。

策略：
  - hyde（Hypothetical Document Embeddings）：
      让 LLM 根据短 query 生成一段**假设性文档**（包含具体技术词），
      用这段文档代替原始 query 去检索。
      论文证明可提升短 query 检索精度 10~30%。
  - rewrite（Query Expansion）：
      让 LLM 把短 query 改写成多个更详细的子查询，并行检索后融合。
  - none：禁用改写，直接用原始 query 检索（baseline）。

后端：
  - 默认走 llm_factory（按 llm.backend 自动切 deepseek/ollama）
  - 可显式 use_factory=False 强制走旧 DeepSeek key_file 逻辑

设计参考 text_reranker.py：工厂 + 统一入口 + 失败 fallback。
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# 让 query_rewriter.py 能 import agent_graph.llm_factory
# （query_rewriter.py 在工程根目录，agent_graph 是子目录）
_AGENT_DIR = Path(__file__).resolve().parent / "agent_graph"
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))


def _should_use_factory(use_factory: Optional[bool] = None) -> bool:
    """自动检测是否走 llm_factory。

    Args:
        use_factory: None=自动检测 / True=强制走 / False=强制不走

    Returns:
        bool: 是否走 llm_factory

    自动检测逻辑：
      - 如果 llm_factory 可用且 backend='ollama'，返回 True（省钱）
      - 否则返回 False（走旧 DeepSeek key_file 逻辑）
    """
    if use_factory is not None:
        return use_factory
    try:
        from llm_factory import get_backend
        return get_backend() == "ollama"
    except ImportError:
        return False


# ============================================================
# 1. HyDE 改写器：生成假设性文档
# ============================================================
class HydeRewriter:
    """用 DeepSeek 生成假设性文档，再用它去检索（代替短 query）。"""

    DEFAULT_BASE_URL = "https://api.deepseek.com"
    DEFAULT_MODEL = "deepseek-v4-flash"

    PROMPT_TEMPLATE = """你是一位学术论文专家。用户提了一个简短的问题，请写一段**假设性的论文段落**（3-5 句，约 150-250 字），作为这个问题的可能答案。

要求：
  1. 段落必须包含具体的技术术语、方法名称、关键概念（这是检索的关键信号）
  2. 风格像学术论文 abstract 或 method 章节的描述，不要对话式
  3. 中英文都要支持：中文问题用中文回答，英文问题用英文回答
  4. 不要加"以下是假设性段落"这类前缀，直接写正文

【文档已有的章节结构】（请在改写时倾向用相关章节的术语与方法论词汇）：
{sections}

用户问题：{query}

假设性论文段落："""

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 key_file: str = "deepseek.txt",
                 max_chars: int = 400,
                 use_factory: Optional[bool] = None,
                 role: str = "controller"):
        """初始化 HyDE 改写器。

        Args:
            api_key/base_url/model: 仅 use_factory=False 时生效
            key_file: 仅 use_factory=False 时生效（旧 key 文件）
            max_chars: 输出截断
            use_factory: None=自动检测 / True=强制 llm_factory / False=强制旧逻辑
            role: llm_factory 角色（仅 use_factory=True 时生效）
        """
        from langchain_core.prompts import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        if _should_use_factory(use_factory):
            # 2026-09-02：HyDE 实时改写 → 默认 deepseek（高质量影响检索）
            from llm_factory import get_interactive_llm
            self.llm = get_interactive_llm(role, streaming=False)
            print(f"[HyDE] interactive_llm: {role} ({self.llm.model_name if hasattr(self.llm, 'model_name') else self.llm.model})")
        else:
            from langchain_openai import ChatOpenAI
            api_key = api_key or self._load_api_key(key_file)
            base_url = base_url or self.DEFAULT_BASE_URL
            model = model or self.DEFAULT_MODEL
            self.llm = ChatOpenAI(
                api_key=api_key,
                base_url=base_url,
                model=model,
                temperature=0.3,   # 略高于 0，让生成有变化
                max_tokens=512,
            )
            print(f"[HyDE] 模型 {model} @ {base_url}")

        self.prompt = PromptTemplate.from_template(self.PROMPT_TEMPLATE)
        self.chain = self.prompt | self.llm | StrOutputParser()
        self.max_chars = max_chars

    @staticmethod
    def _load_api_key(key_file: str) -> str:
        """优先环境变量 DEEPSEEK_API_KEY，否则从文件 deepseek_api: 字段读。"""
        env_key = os.getenv("DEEPSEEK_API_KEY")
        if env_key:
            return env_key.strip()
        p = Path(key_file)
        if not p.exists():
            raise FileNotFoundError(f"找不到 DeepSeek key 文件: {key_file}，也未设置 DEEPSEEK_API_KEY")
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("deepseek_api:"):
                return line.split(":", 1)[1].strip()
        raise ValueError(f"{key_file} 中未找到 deepseek_api 字段")

    def rewrite(self, query: str, sections: Optional[List[str]] = None) -> str:
        """生成假设性文档。失败抛异常，由调用方 fallback。

        sections: 文档已有的章节列表（heading 集合），注入到 prompt 中让 LLM
                  倾向用相关章节的术语；为 None 时不注入。
        """
        if sections:
            # 最多给 30 个章节（避免 prompt 过长），去重保持顺序
            seen, sec = set(), []
            for s in sections:
                if s and s not in seen:
                    seen.add(s)
                    sec.append(s)
                if len(sec) >= 30:
                    break
            sec_str = "\n  - ".join(sec)
        else:
            sec_str = "(无章节信息)"
        result = self.chain.invoke({"query": query, "sections": sec_str}).strip()
        if self.max_chars and len(result) > self.max_chars:
            result = result[: self.max_chars].rstrip()
        return result


# ============================================================
# 2. Query Expansion 改写器：多角度 query
# ============================================================
class QueryExpansionRewriter:
    """把短 query 改写成多个角度的子查询，返回 list[str]。"""

    DEFAULT_BASE_URL = "https://api.deepseek.com"
    DEFAULT_MODEL = "deepseek-v4-flash"

    PROMPT_TEMPLATE = """你是文档检索专家。用户提了一个简短问题，请改写出 3 个不同角度的查询，每个查询 1-2 句，用换行分隔。

要求：
  1. 每个查询覆盖不同的关键词（方法 / 流程 / 概念 / 应用）
  2. 优先使用文档已有章节中的术语
  3. 中英文问题都要支持
  4. 只输出 3 行查询，不要任何解释或编号前缀

【文档已有的章节结构】：
{sections}

用户问题：{query}

改写后的 3 个查询："""

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None,
                 key_file: str = "deepseek.txt",
                 use_factory: Optional[bool] = None,
                 role: str = "controller"):
        """初始化 Query Expansion 改写器（参数含义同 HydeRewriter）。"""
        from langchain_core.prompts import PromptTemplate
        from langchain_core.output_parsers import StrOutputParser

        if _should_use_factory(use_factory):
            # 2026-09-02：实时改写 → 默认 deepseek
            from llm_factory import get_interactive_llm
            self.llm = get_interactive_llm(role, streaming=False)
            print(f"[QueryExpansion] interactive_llm: {role} ({self.llm.model_name if hasattr(self.llm, 'model_name') else self.llm.model})")
        else:
            from langchain_openai import ChatOpenAI
            api_key = api_key or HydeRewriter._load_api_key(key_file)
            base_url = base_url or self.DEFAULT_BASE_URL
            model = model or self.DEFAULT_MODEL
            self.llm = ChatOpenAI(
                api_key=api_key, base_url=base_url,
                model=model, temperature=0.3, max_tokens=256,
            )
            print(f"[QueryExpansion] 模型 {model} @ {base_url}")

        self.prompt = PromptTemplate.from_template(self.PROMPT_TEMPLATE)
        self.chain = self.prompt | self.llm | StrOutputParser()

    def rewrite(self, query: str, sections: Optional[List[str]] = None) -> List[str]:
        sec_str = "\n  - ".join(sections[:30]) if sections else "(无章节信息)"
        result = self.chain.invoke({"query": query, "sections": sec_str}).strip()
        lines = [ln.strip(" -•\t") for ln in result.splitlines() if ln.strip()]
        # 去重 + 保留原始 query
        seen, out = set(), [query]
        for ln in lines:
            if ln and ln not in seen and ln != query:
                seen.add(ln)
                out.append(ln)
        return out[:4]   # 最多 3 个改写 + 1 个原始


# ============================================================
# 3. 工厂 + 统一入口
# ============================================================
def get_rewriter(method: str, **kwargs) -> Optional[Union[HydeRewriter, QueryExpansionRewriter]]:
    """根据 method 创建改写器。

    method: "hyde" / "expansion" / "none"
    返回 None 表示禁用改写。

    kwargs:
      use_factory: None=自动检测（backend='ollama' 时走工厂）/ True=强制 llm_factory / False=强制旧 key_file
      role: llm_factory 角色（默认 'controller'，仅 use_factory=True 时生效）
      其余参数透传给具体类（api_key/base_url/model/key_file）
    """
    method = method.lower().strip()
    if method in ("none", "", "off", "disable"):
        return None
    if method in ("hyde", "hypothetical"):
        return HydeRewriter(
            api_key=kwargs.get("api_key"),
            base_url=kwargs.get("base_url"),
            model=kwargs.get("model"),
            key_file=kwargs.get("key_file", "deepseek.txt"),
            use_factory=kwargs.get("use_factory"),
            role=kwargs.get("role", "controller"),
        )
    if method in ("expansion", "expand", "multi-query"):
        return QueryExpansionRewriter(
            api_key=kwargs.get("api_key"),
            base_url=kwargs.get("base_url"),
            model=kwargs.get("model"),
            key_file=kwargs.get("key_file", "deepseek.txt"),
            use_factory=kwargs.get("use_factory"),
            role=kwargs.get("role", "controller"),
        )
    raise ValueError(f"未知的 query rewrite method: {method!r}（应为 hyde / expansion / none）")


def rewrite_with(rewriter, query: str, sections: Optional[List[str]] = None) -> str:
    """统一入口：把 query 改写成用于检索的文本。

    - 无 rewriter：返回原始 query
    - HydeRewriter：返回假设性文档（单字符串）
    - QueryExpansionRewriter：返回 "\n" 拼接的多个查询（便于多路召回）
    - 失败 fallback：返回原始 query，不抛出异常

    sections: 文档的章节列表（可选），注入到 HyDE/Expansion prompt 中
              让 LLM 倾向用相关章节的术语。
    """
    if rewriter is None:
        return query
    try:
        # 优先用支持 sections 的新签名；若旧 rewriter 不支持则 fallback
        try:
            out = rewriter.rewrite(query, sections=sections)
        except TypeError:
            out = rewriter.rewrite(query)
        if isinstance(out, list):
            return "\n".join(out)
        return out
    except Exception as e:
        print(f"  [warn] query rewrite 失败（fallback 到原始 query）: {type(e).__name__}: {str(e)[:120]}")
        return query
