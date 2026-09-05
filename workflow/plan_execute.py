# -*- coding: utf-8 -*-
"""
workflow.plan_execute
=====================
**plan-and-execute** 工作流实现。

需求文档 §3 §4 要求：
    - reading/comparison 意图下，主控**先输出「计划安排表」**，再依次执行
    - 多篇文章独立阅读（不共享上下文），最后汇总

实现思路（避免引入 LangGraph 复杂依赖）：

    PlanStep = {
        "id": int,
        "kind": "read" | "read_code" | "compare" | "summarize",
        "paper_stem": str,
        "description": str,
        "status": "pending" | "running" | "done" | "failed",
        "result": Any,
        "error": str,
    }

执行器 ``PlanExecutor`` 提供：
    - execute_single_reading(state, user_question)  → 单篇阅读
    - execute_reading_plan(state, user_question)     → 多篇阅读
    - execute_comparison_plan(state, user_question)  → 对比

对 LangSmith：
    - 每个 step 包成 ``langsmith_extra`` metadata，便于在控制台按 step 过滤
    - LLM 调用的 tag 已由 ``LLMClientFactory`` 注入
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.llm_client import safe_astream

from agents.code_reader_agent import CoderResult
from agents.reader_agent import ReaderResult
from agents.state import AgentState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据类
# ---------------------------------------------------------------------------
@dataclass
class PlanStep:
    id: int
    kind: str                       # read / read_code / compare / summarize
    paper_stem: str = ""
    description: str = ""
    status: str = "pending"         # pending / running / done / failed
    result: Any = None
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # result 可能是 dataclass，转 dict
        if hasattr(self.result, "__dict__") and not isinstance(self.result, (str, int, float, list, dict)):
            d["result"] = getattr(self.result, "__dict__", str(self.result))
        return d


@dataclass
class Plan:
    title: str
    steps: List[PlanStep] = field(default_factory=list)
    user_question: str = ""

    def to_markdown(self) -> str:
        lines = [f"### {self.title}", ""]
        lines.append("| # | 步骤 | 状态 | 备注 |")
        lines.append("|---|------|------|------|")
        for s in self.steps:
            note = ""
            if s.error:
                note = f"❌ {s.error[:60]}"
            elif s.result and isinstance(s.result, dict):
                note = "; ".join(f"{k}={v}" for k, v in list(s.result.items())[:2])
            lines.append(f"| {s.id} | {s.description} | {s.status} | {note} |")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 执行器
# ---------------------------------------------------------------------------
class PlanExecutor:
    """
    plan-and-execute 工作流执行器。

    依赖：ReaderAgent + CodeReaderAgent + 主控 LLM（用于「总结/创新」步骤）。
    """

    def __init__(self, config, reader_agent, code_reader_agent, llm_factory):
        self.config = config
        self.reader = reader_agent
        self.coder = code_reader_agent
        self.llm_factory = llm_factory

    # ------------------------------------------------------------------
    # 单篇阅读
    # ------------------------------------------------------------------
    def execute_single_reading(self, state: AgentState, user_question: str) -> AgentState:
        paper = state["target_papers"][0]
        stem = paper.get("paper_stem") or Path(paper.get("paper_path", "")).stem
        plan = Plan(title=f"阅读 {paper.get('title') or stem}", user_question=user_question)
        plan.steps.append(PlanStep(id=1, kind="read", paper_stem=stem, description="阅读文献并生成详细解释"))

        reader_res, err = self._safe(self.reader.read, paper, user_question, progress_cb=progress_cb)
        if err:
            plan.steps[0].status = "failed"
            plan.steps[0].error = str(err)
            state["error"] = str(err)
        else:
            plan.steps[0].status = "done"
            plan.steps[0].result = reader_res.summary
            state["reader_result"] = reader_res.summary
            state["execution_history"] = [
                {
                    "agent": "reader_agent",
                    "action": "read",
                    "paper": stem,
                    "used_existing_md": reader_res.used_existing_md,
                    "md_path": reader_res.md_path,
                }
            ]

            # 如果开源，尝试异步拉代码 + 代码阅读
            if paper.get("is_open_source") and paper.get("github_url"):
                plan.steps.append(
                    PlanStep(id=2, kind="read_code", paper_stem=stem, description="拉取并阅读开源代码")
                )
                coder_res, code_err = self._safe(self.coder.read, paper, reader_res.summary)
                if code_err:
                    plan.steps[1].status = "failed"
                    plan.steps[1].error = str(code_err)
                else:
                    plan.steps[1].status = "done"
                    plan.steps[1].result = coder_res.summary
                    state["coder_result"] = coder_res.summary
                    state["execution_history"] = [
                        {
                            "agent": "code_reader_agent",
                            "action": "read",
                            "paper": stem,
                            "code_path": coder_res.code_path,
                            "files": coder_res.files_analyzed,
                        }
                    ]

        state["plan"] = [s.to_dict() for s in plan.steps]
        # 拼装最终回复
        state["final_response"] = (
            state.get("final_response", "") + "\n\n" + self._format_reading_output(plan, state, paper)
        )
        return state

    # ------------------------------------------------------------------
    # 多篇阅读（plan-and-execute，每篇独立）
    # ------------------------------------------------------------------
    def execute_reading_plan(self, state: AgentState, user_question: str) -> AgentState:
        papers = state["target_papers"]
        plan = Plan(title=f"多篇阅读（共 {len(papers)} 篇）", user_question=user_question)
        for i, p in enumerate(papers, 1):
            stem = p.get("paper_stem") or Path(p.get("paper_path", "")).stem
            plan.steps.append(
                PlanStep(
                    id=i,
                    kind="read",
                    paper_stem=stem,
                    description=f"阅读 {p.get('title') or stem}",
                )
            )

        # 顺序执行；每一步独立失败不影响其他
        per_paper_outputs: List[Dict[str, Any]] = []
        for i, p in enumerate(papers):
            step = plan.steps[i]
            step.status = "running"
            stem = step.paper_stem
            reader_res, err = self._safe(self.reader.read, p, user_question, progress_cb=progress_cb)
            if err:
                step.status = "failed"
                step.error = str(err)
                per_paper_outputs.append({"paper": stem, "error": str(err)})
                continue
            step.status = "done"
            step.result = reader_res.summary
            entry: Dict[str, Any] = {
                "paper": stem,
                "title": p.get("title") or stem,
                "reader_summary": reader_res.summary,
                "md_path": reader_res.md_path,
            }
            # 开源 → 拉代码 + 阅读
            if p.get("is_open_source") and p.get("github_url"):
                coder_res, code_err = self._safe(self.coder.read, p, reader_res.summary)
                if code_err:
                    entry["code_error"] = str(code_err)
                else:
                    entry["code_summary"] = coder_res.summary
                    entry["code_path"] = coder_res.code_path
            per_paper_outputs.append(entry)

        # 总结步骤（用主控 LLM 聚合）
        plan.steps.append(
            PlanStep(
                id=len(plan.steps) + 1,
                kind="summarize",
                description="主控汇总多篇阅读结论",
            )
        )
        summary, sum_err = self._summarize_multiple_readings(per_paper_outputs, user_question)
        if sum_err:
            plan.steps[-1].status = "failed"
            plan.steps[-1].error = str(sum_err)
        else:
            plan.steps[-1].status = "done"
            plan.steps[-1].result = summary

        state["plan"] = [s.to_dict() for s in plan.steps]
        state["plan_outputs"] = per_paper_outputs
        state["final_response"] = (
            state.get("final_response", "")
            + "\n\n## 📚 多篇阅读汇总\n\n"
            + (summary or "（无可用汇总）")
        )
        return state

    # ------------------------------------------------------------------
    # 对比（plan-and-execute：先确保每篇都有详细解释，再对比，再生成创新想法）
    # ------------------------------------------------------------------
    def execute_comparison_plan(self, state: AgentState, user_question: str) -> AgentState:
        papers = state["comparison_papers"]
        plan = Plan(title=f"对比 {len(papers)} 篇文献", user_question=user_question)
        outputs: List[Dict[str, Any]] = []

        # Step 1..N: 确保每篇都有 reader_result
        for i, p in enumerate(papers, 1):
            stem = p.get("paper_stem") or Path(p.get("paper_path", "")).stem
            plan.steps.append(
                PlanStep(id=i, kind="read", paper_stem=stem, description=f"确保 {p.get('title') or stem} 有详细解释")
            )

            # 优先复用已有的"详细解释 md"（命名约定：<stem>_detail.md）
            existing_md = p.get("md_path") or ""
            has_detail = (
                existing_md
                and Path(existing_md).exists()
                and Path(existing_md).name.endswith("_detail.md")
            )
            if has_detail:
                summary = Path(existing_md).read_text(encoding="utf-8", errors="replace")
                plan.steps[-1].status = "done"
                plan.steps[-1].result = f"复用 {existing_md}"
                outputs.append({"paper": stem, "title": p.get("title") or stem, "reader_summary": summary})
                continue

            reader_res, err = self._safe(self.reader.read, p, "请详细分析这篇论文，包括主要方法和 baseline 对比", progress_cb=progress_cb)
            if err:
                plan.steps[-1].status = "failed"
                plan.steps[-1].error = str(err)
                outputs.append({"paper": stem, "title": p.get("title") or stem, "error": str(err)})
                continue
            plan.steps[-1].status = "done"
            plan.steps[-1].result = reader_res.summary
            outputs.append({"paper": stem, "title": p.get("title") or stem, "reader_summary": reader_res.summary})

        # Step N+1: 主控 LLM 生成对比 + 创新想法
        plan.steps.append(
            PlanStep(id=len(plan.steps) + 1, kind="compare", description="主控生成对比与创新点")
        )
        comparison_md, cmp_err = self._compare_papers(outputs, user_question)
        if cmp_err:
            plan.steps[-1].status = "failed"
            plan.steps[-1].error = str(cmp_err)
        else:
            plan.steps[-1].status = "done"
            plan.steps[-1].result = comparison_md

        state["plan"] = [s.to_dict() for s in plan.steps]
        state["plan_outputs"] = outputs
        state["reader_result"] = "\n\n---\n\n".join(
            o.get("reader_summary", "") for o in outputs if o.get("reader_summary")
        )
        state["final_response"] = (
            state.get("final_response", "")
            + "\n\n## 📊 对比结论与创新想法\n\n"
            + (comparison_md or "（对比失败）")
        )
        return state

    # ------------------------------------------------------------------
    # 输出格式化
    # ------------------------------------------------------------------
    def _format_reading_output(self, plan: Plan, state: AgentState, paper: Dict[str, Any]) -> str:
        stem = paper.get("paper_stem") or Path(paper.get("paper_path", "")).stem
        lines = [
            "",
            "### 执行结果",
            plan.to_markdown(),
            "",
        ]
        if state.get("reader_result"):
            lines.append("#### 📄 文献详解\n")
            lines.append(state["reader_result"])
            lines.append("")
        if state.get("coder_result"):
            lines.append("#### 💻 代码分析\n")
            lines.append(state["coder_result"])
            lines.append("")
        if state.get("error"):
            lines.append(f"\n> ⚠️ 错误：{state['error']}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def _safe(self, fn, *args, **kwargs):
        """调用 fn，捕获所有异常返回 (result, error)。

        M3.x：kwargs 透传给 fn（支持 progress_cb 等）。
        """
        try:
            res = fn(*args, **kwargs)
            return res, None
        except Exception as e:  # noqa: BLE001
            logger.exception("[plan_executor] %s 失败", getattr(fn, "__name__", "fn"))
            return None, e

    # ------------------------------------------------------------------
    # LLM 聚合：多篇阅读总结
    # ------------------------------------------------------------------
    def _summarize_multiple_readings(self, outputs: List[Dict[str, Any]], user_question: str) -> tuple[str, Optional[Exception]]:
        """用主控 LLM 把多篇阅读结果汇总为一段结构化 markdown。"""
        try:
            llm = self.llm_factory.controller()
        except Exception as e:
            return "", e

        from langchain_core.messages import HumanMessage, SystemMessage

        parts = [f"## 用户问题\n{user_question}\n"]
        for i, o in enumerate(outputs, 1):
            parts.append(f"\n### 论文 {i}: {o.get('title') or o.get('paper')}\n")
            if o.get("error"):
                parts.append(f"> ❌ 阅读失败：{o['error']}\n")
            else:
                parts.append(o.get("reader_summary", "")[:2500])
                if o.get("code_summary"):
                    parts.append("\n**代码分析摘录**：\n" + o["code_summary"][:1500])

        prompt = (
            "请基于以上多篇论文的阅读结果，生成一份**结构化对比与综合总结**。\n"
            "要求：\n"
            "1. 每篇论文的核心方法（一句话）\n"
            "2. 它们之间的相同点与差异点（用表格或列表）\n"
            "3. 综合这些方法后，你（作为研究者）认为**下一步可以尝试的创新方向**（2~3 条）\n"
            "4. 直接输出 Markdown，不要再提问\n"
        )

        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content="\n".join(parts)),
                ]
            )
            return resp.content if hasattr(resp, "content") else str(resp), None
        except Exception as e:
            return "", e

    # ------------------------------------------------------------------
    # LLM 对比 + 创新想法
    # ------------------------------------------------------------------
    def _compare_papers(self, outputs: List[Dict[str, Any]], user_question: str) -> tuple[str, Optional[Exception]]:
        try:
            llm = self.llm_factory.controller()
        except Exception as e:
            return "", e

        from langchain_core.messages import HumanMessage, SystemMessage

        parts = [f"## 用户问题\n{user_question}\n"]
        for i, o in enumerate(outputs, 1):
            parts.append(f"\n### 论文 {i}: {o.get('title') or o.get('paper')}\n")
            if o.get("error"):
                parts.append(f"> ❌ 阅读失败：{o['error']}\n")
            else:
                # 优先只用"主要方法"和"baseline 对比"两节，减少 token
                txt = o.get("reader_summary", "")
                parts.append(txt[:4000])

        prompt = (
            "请对比上述文献，并完成以下任务：\n\n"
            "## 1. 方法对比\n"
            "用表格列出：模型架构、关键技术、实验数据集、主要指标、是否开源、对比的 baseline\n\n"
            "## 2. 性能/指标对比\n"
            "把每篇论文报告的关键数字抽出来做对比表\n\n"
            "## 3. 差异与创新点\n"
            "逐项说明两/多篇论文**做了什么不同**的事，并指出**未来可结合的方向**\n\n"
            "## 4. 创新想法\n"
            "作为研究者，**基于这些差异**提出 2~3 条可落地的新想法（每条要包含：问题、方法、预期收益、可能风险）\n\n"
            "请直接输出 Markdown，结构清晰，不要反复提问。"
        )

        try:
            resp = llm.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content="\n".join(parts)),
                ]
            )
            return resp.content if hasattr(resp, "content") else str(resp), None
        except Exception as e:
            return "", e

    # ==================================================================
    # M2：流式执行入口（astream）
    # ==================================================================
    async def stream_execute_single_reading(
        self,
        state: AgentState,
        user_question: str,
        *,
        on_tool: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_delta: Optional[Callable[[str], Any]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """单篇阅读流式版。

        事件类型：
            {"type": "tool", "data": {...}}        每步状态变化
            {"type": "delta", "data": "token"}   最终汇总（astream）
        """
        paper = state["target_papers"][0]
        stem = paper.get("paper_stem") or Path(paper.get("paper_path", "")).stem
        title = paper.get("title") or stem

        def _fire_tool(kind: str, status: str, **extra):
            payload = {"tool": kind, "paper": stem, "status": status, **extra}
            if on_tool:
                on_tool(payload)
            return {"type": "tool", "data": payload}

        # Step 1: read
        yield _fire_tool("reader", "running", description=f"阅读 {title}")
        reader_res, err = self._safe(self.reader.read, paper, user_question, progress_cb=progress_cb)
        if err:
            yield _fire_tool("reader", "failed", error=str(err))
            state["error"] = str(err)
            return
        yield _fire_tool("reader", "done", used_existing_md=reader_res.used_existing_md)
        state["reader_result"] = reader_res.summary
        state["execution_history"] = [
            {"agent": "reader_agent", "action": "read", "paper": stem,
             "used_existing_md": reader_res.used_existing_md, "md_path": reader_res.md_path}
        ]

        # Step 2: code_read（仅开源）
        coder_summary = ""
        if paper.get("is_open_source") and paper.get("github_url"):
            yield _fire_tool("code_reader", "running", description="拉取并阅读开源代码")
            coder_res, code_err = self._safe(self.coder.read, paper, reader_res.summary)
            if code_err:
                yield _fire_tool("code_reader", "failed", error=str(code_err))
            else:
                yield _fire_tool("code_reader", "done",
                                 code_path=coder_res.code_path, files=coder_res.files_analyzed)
                coder_summary = coder_res.summary
                state["coder_result"] = coder_summary
                state["execution_history"] = [
                    {"agent": "code_reader_agent", "action": "read", "paper": stem,
                     "code_path": coder_res.code_path, "files": coder_res.files_analyzed}
                ]

        # Step 3: 主控汇总（astream）
        yield _fire_tool("synthesizer", "running", description="主控汇总")
        try:
            chunks: List[str] = []
            async for tok in self._stream_synthesize_reading(title, reader_res.summary, coder_summary, user_question):
                chunks.append(tok)
                if on_delta:
                    try:
                        on_delta(tok)
                    except Exception:
                        pass
                yield {"type": "delta", "data": tok}
            summary_text = "".join(chunks)
            yield _fire_tool("synthesizer", "done", chars=len(summary_text))
        except Exception as e:  # noqa: BLE001
            logger.exception("[plan_executor.stream_single_reading] 汇总失败")
            yield _fire_tool("synthesizer", "failed", error=str(e))
            summary_text = reader_res.summary

        state["final_response"] = (
            state.get("final_response", "")
            + "\n\n## 📚 阅读总结\n\n" + summary_text
        )

    async def _stream_synthesize_reading(
        self, title: str, reader_summary: str, coder_summary: str,
        user_question: str,
    ) -> AsyncIterator[str]:
        """用主控 LLM 汇总单篇阅读；走 astream。"""
        llm = self.llm_factory.controller()
        sys_prompt = (
            "你是「文献智能体 v0.2」的主控模型。\n"
            "基于下面的论文阅读结果 + 代码阅读结果，给用户一个**结构化的总结**。\n"
            "要求：\n"
            "1. 用 Markdown，层次清晰（## / ### / 列表）\n"
            "2. 包含：核心思路、关键公式/算法、实验对比、与基线的差异\n"
            "3. 回答用户的具体问题（如果有）\n"
            "4. 直接输出，不要再问用户"
        )
        parts = [f"## 用户问题\n{user_question}\n", f"## 论文 {title} 详解\n{reader_summary[:4000]}\n"]
        if coder_summary:
            parts.append(f"\n## 代码分析\n{coder_summary[:2000]}\n")

        from agents.main_controller import MATH_NOTE
        sys_prompt = sys_prompt + MATH_NOTE

        async for tok in safe_astream(llm, [
            SystemMessage(content=sys_prompt),
            HumanMessage(content="\n".join(parts)),
        ]):
            yield tok

    async def stream_execute_reading_plan(
        self,
        state: AgentState,
        user_question: str,
        *,
        on_tool: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_delta: Optional[Callable[[str], Any]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        papers = state["target_papers"]
        per_paper_outputs: List[Dict[str, Any]] = []

        def _fire_tool(kind: str, status: str, **extra):
            payload = {"tool": kind, "status": status, **extra}
            if on_tool:
                on_tool(payload)
            return {"type": "tool", "data": payload}

        # 1) 每篇 paper 走 reader（不开源的跳过 code）
        for i, p in enumerate(papers):
            stem = p.get("paper_stem") or Path(p.get("paper_path", "")).stem
            title = p.get("title") or stem

            yield _fire_tool("reader", "running", paper=stem, step=i + 1,
                             description=f"阅读 {title}")
            reader_res, err = self._safe(self.reader.read, p, user_question, progress_cb=progress_cb)
            if err:
                yield _fire_tool("reader", "failed", paper=stem, step=i + 1, error=str(err))
                per_paper_outputs.append({"paper": stem, "title": title, "error": str(err)})
                continue
            yield _fire_tool("reader", "done", paper=stem, step=i + 1)
            entry = {
                "paper": stem, "title": title,
                "reader_summary": reader_res.summary,
                "md_path": reader_res.md_path,
            }
            if p.get("is_open_source") and p.get("github_url"):
                yield _fire_tool("code_reader", "running", paper=stem, step=i + 1)
                coder_res, code_err = self._safe(self.coder.read, p, reader_res.summary)
                if code_err:
                    yield _fire_tool("code_reader", "failed", paper=stem, step=i + 1, error=str(code_err))
                    entry["code_error"] = str(code_err)
                else:
                    yield _fire_tool("code_reader", "done", paper=stem, step=i + 1)
                    entry["code_summary"] = coder_res.summary
                    entry["code_path"] = coder_res.code_path
            per_paper_outputs.append(entry)

        # 2) 主控汇总（astream）
        yield _fire_tool("synthesizer", "running", stage="summarize_multiple")
        try:
            chunks: List[str] = []
            async for tok in self._astream_summarize_multiple_readings(per_paper_outputs, user_question):
                chunks.append(tok)
                if on_delta:
                    try:
                        on_delta(tok)
                    except Exception:
                        pass
                yield {"type": "delta", "data": tok}
            summary = "".join(chunks)
            yield _fire_tool("synthesizer", "done", chars=len(summary))
        except Exception as e:  # noqa: BLE001
            logger.exception("[plan_executor.stream_reading_plan] 汇总失败")
            yield _fire_tool("synthesizer", "failed", error=str(e))
            summary = "（汇总失败）"

        state["final_response"] = (
            state.get("final_response", "") + "\n\n## 📚 多篇阅读汇总\n\n" + summary
        )

    async def _astream_summarize_multiple_readings(
        self, outputs: List[Dict[str, Any]], user_question: str,
    ) -> AsyncIterator[str]:
        llm = self.llm_factory.controller()
        parts = [f"## 用户问题\n{user_question}\n"]
        for i, o in enumerate(outputs, 1):
            parts.append(f"\n### 论文 {i}: {o.get('title') or o.get('paper')}\n")
            if o.get("error"):
                parts.append(f"> ❌ 阅读失败：{o['error']}\n")
            else:
                parts.append(o.get("reader_summary", "")[:2500])
                if o.get("code_summary"):
                    parts.append("\n**代码分析摘录**：\n" + o["code_summary"][:1500])
        prompt = (
            "请基于以上多篇论文的阅读结果，生成一份**结构化对比与综合总结**。\n"
            "要求：\n"
            "1. 每篇论文的核心方法（一句话）\n"
            "2. 它们之间的相同点与差异点（用表格或列表）\n"
            "3. 综合这些方法后，你（作为研究者）认为**下一步可以尝试的创新方向**（2~3 条）\n"
            "4. 直接输出 Markdown，不要再提问"
        )
        from agents.main_controller import MATH_NOTE
        prompt = prompt + MATH_NOTE

        async for tok in safe_astream(llm, [
            SystemMessage(content=prompt),
            HumanMessage(content="\n".join(parts)),
        ]):
            yield tok

    async def stream_execute_comparison_plan(
        self,
        state: AgentState,
        user_question: str,
        *,
        on_tool: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_delta: Optional[Callable[[str], Any]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        papers = state["comparison_papers"]
        outputs: List[Dict[str, Any]] = []

        def _fire_tool(kind: str, status: str, **extra):
            payload = {"tool": kind, "status": status, **extra}
            if on_tool:
                on_tool(payload)
            return {"type": "tool", "data": payload}

        # 1) 每篇 paper 复用 / 读
        for i, p in enumerate(papers, 1):
            stem = p.get("paper_stem") or Path(p.get("paper_path", "")).stem
            title = p.get("title") or stem

            existing_md = p.get("md_path") or ""
            has_detail = (
                existing_md
                and Path(existing_md).exists()
                and Path(existing_md).name.endswith("_detail.md")
            )
            if has_detail:
                yield _fire_tool("reader", "done", paper=stem, step=i,
                                 note=f"复用 {existing_md}")
                outputs.append({"paper": stem, "title": title,
                                "reader_summary": Path(existing_md).read_text(encoding="utf-8", errors="replace")})
                continue

            yield _fire_tool("reader", "running", paper=stem, step=i)
            reader_res, err = self._safe(
                self.reader.read, p,
                "请详细分析这篇论文，包括主要方法和 baseline 对比",
                progress_cb=progress_cb,
            )
            if err:
                yield _fire_tool("reader", "failed", paper=stem, step=i, error=str(err))
                outputs.append({"paper": stem, "title": title, "error": str(err)})
                continue
            yield _fire_tool("reader", "done", paper=stem, step=i)
            outputs.append({"paper": stem, "title": title,
                            "reader_summary": reader_res.summary})

        # 2) 主控对比（astream）
        yield _fire_tool("synthesizer", "running", stage="compare_and_innovate")
        try:
            chunks: List[str] = []
            async for tok in self._astream_compare_papers(outputs, user_question):
                chunks.append(tok)
                if on_delta:
                    try:
                        on_delta(tok)
                    except Exception:
                        pass
                yield {"type": "delta", "data": tok}
            comparison = "".join(chunks)
            yield _fire_tool("synthesizer", "done", chars=len(comparison))
        except Exception as e:  # noqa: BLE001
            logger.exception("[plan_executor.stream_comparison_plan] 对比失败")
            yield _fire_tool("synthesizer", "failed", error=str(e))
            comparison = "（对比失败）"

        state["final_response"] = (
            state.get("final_response", "") + "\n\n## 📊 对比结论与创新想法\n\n" + comparison
        )

    async def _astream_compare_papers(
        self, outputs: List[Dict[str, Any]], user_question: str,
    ) -> AsyncIterator[str]:
        llm = self.llm_factory.controller()
        parts = [f"## 用户问题\n{user_question}\n"]
        for i, o in enumerate(outputs, 1):
            parts.append(f"\n### 论文 {i}: {o.get('title') or o.get('paper')}\n")
            if o.get("error"):
                parts.append(f"> ❌ 阅读失败：{o['error']}\n")
            else:
                parts.append(o.get("reader_summary", "")[:4000])
        prompt = (
            "请对比上述文献，并完成以下任务：\n\n"
            "## 1. 方法对比\n"
            "用表格列出：模型架构、关键技术、实验数据集、主要指标、是否开源、对比的 baseline\n\n"
            "## 2. 性能/指标对比\n"
            "把每篇论文报告的关键数字抽出来做对比表\n\n"
            "## 3. 差异与创新点\n"
            "逐项说明两/多篇论文**做了什么不同**的事，并指出**未来可结合的方向**\n\n"
            "## 4. 创新想法\n"
            "作为研究者，**基于这些差异**提出 2~3 条可落地的新想法（每条要包含：问题、方法、预期收益、可能风险）\n\n"
            "请直接输出 Markdown，结构清晰，不要反复提问。"
        )
        from agents.main_controller import MATH_NOTE
        prompt = prompt + MATH_NOTE

        async for tok in safe_astream(llm, [
            SystemMessage(content=prompt),
            HumanMessage(content="\n".join(parts)),
        ]):
            yield tok
