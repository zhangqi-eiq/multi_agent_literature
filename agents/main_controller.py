# -*- coding: utf-8 -*-
"""
agents.main_controller
======================
**用户意图识别主控智能体** —— v0.2 的核心。

将用户输入分类为三类意图之一（+ 一个 CHITCHAT 兜底），并完成：

    1. 意图识别：调主控 LLM，要求结构化 JSON 输出
    2. 文章匹配：
         - intent=reading：解析用户提到的「论文名 / 简称 / 已选中」
         - intent=comparison：解析两篇及以上
         - intent=retrieval：清洗检索 query
    3. 任务路由：
         - retrieval  -> RetrievalPipeline.run(query)
         - reading    -> PlanExecutor.execute_reading_plan(...)
         - comparison -> PlanExecutor.execute_comparison_plan(...)
    4. 输出最终的 final_response（Markdown）

M2 升级：
    - 新增 ``stream_run()``：基于 ``safe_astream`` 的真流式入口；
      同步推送 ``decision`` / ``target`` / ``tool`` / ``delta`` 事件给前端 SSE。
    - ``run()`` 保留不变（非流式 JSON 模式仍可用）。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import AppConfig
from core.langsmith_setup import APIKeyMissingError
from core.llm_client import LLMClientFactory, safe_astream, safe_invoke

from .state import AgentState, IntentType, make_initial_state

logger = logging.getLogger(__name__)


# M2：流式事件类型
STREAM_EVT_START = "start"
STREAM_EVT_DECISION = "decision"
STREAM_EVT_TARGET = "target"
STREAM_EVT_PLAN = "plan"
STREAM_EVT_RETRIEVAL_RESULTS = "retrieval_results"
STREAM_EVT_TOOL = "tool"
STREAM_EVT_CLARIFICATION = "clarification"
STREAM_EVT_DELTA = "delta"
STREAM_EVT_ERROR = "error"
STREAM_EVT_DONE = "done"


# ---------------------------------------------------------------------------
# 主控 Prompt
# ---------------------------------------------------------------------------
CONTROLLER_SYSTEM_PROMPT = """你是「文献智能体 v0.2」的主控模型，负责**意图识别 + 任务路由**。

你的输出必须是严格的 JSON，字段如下：
{
    "intent": "<retrieval|reading|comparison|chitchat|unknown>",
    "confidence": <0~1 浮点>,
    "reason": "<一句话理由，便于人工排查>",
    "query": "<清洗后用于检索/阅读的查询语；reading/comparison 时可保留原句>",
    "mentioned_papers": ["<论文名/简称>", ...],   // 用户直接提到的论文（reading/comparison 时使用）
    "is_selected_from_front": <bool>,             // 用户是否说"已选中"/"选中"/"selected"
    "user_question": "<真实问题>"                  // reading 时拼到阅读 prompt 的具体问题
}

## 意图分类规则
1. **retrieval** —— 用户表达「找/搜/检索」语义
   - 触发词：帮我找找、搜一搜、xx方向、xx方面的文章/进展/综述、有哪些、推荐
2. **reading** —— 用户提到具体一篇文献（名称/简称/缩写/已选中）
   - 触发词：阅读、解释、详细说一下、主要方法、baseline 对比、这篇
   - 显式触发："已选中"、"选中这篇"
3. **comparison** —— 用户希望在多篇文献之间做对比
   - 触发词：对比、区别、差异、xx 和 yy、xx vs yy、两者哪个好
4. **chitchat** —— 闲聊/与文献无关的问题（"你好"、"今天天气"）
5. **unknown** —— 信息不足，无法判断

## 注意
- 用户可能同时提到"找 xx 方向的论文" + "重点看 baseline 对比"：
  → 主要意图按用户最核心诉求判断（这里为 retrieval）
- mentioned_papers 一定要抽取出来，**不要省略**
- 严格输出 JSON，不要包裹 ```json``` 标签
- **数学公式**必须用 ``\\(`` ``\\)`` 包裹行内公式、``\\[`` ``\\]`` 包裹块级公式，
  禁止用 ``$...$``（避免 chunk 边界误判）
"""


# ---------------------------------------------------------------------------
# 公式规范（注入到所有走 astream 的 LLM prompt 末尾）
# ---------------------------------------------------------------------------
MATH_NOTE = (
    "\n\n## 公式格式\n"
    "行内公式用 \\(...\\) 包裹（如 \\(\\alpha + \\beta\\)），"
    "块级公式用 \\[...\\] 包裹（如 \\[\\int_0^1 f(x)dx\\]）。"
    "**禁止** 使用未配对的 ``$...$``（流式 chunk 边界不可靠）。"
)


# ---------------------------------------------------------------------------
# 辅助：mention 解析
# ---------------------------------------------------------------------------
def _extract_mentioned_papers(text: str) -> List[str]:
    """
    用启发式从用户输入里抓论文名：
       - 引号包裹的短语（"..." / "..." / '...'）
       - CamelCase / 全大写缩写
       - 含常见论文词缀：*GS / *Net / *Former / *Diff
    """
    if not text:
        return []

    found: List[str] = []
    seen = set()

    def _push(s: str):
        s = s.strip().strip(".,;:?!\"'""''()[]{}<>")
        if s and s not in seen and len(s) >= 2:
            seen.add(s)
            found.append(s)

    # 引号
    for m in re.finditer(r"[\"'""'']([^\"\'""'']{2,40})[\"'""'']", text):
        _push(m.group(1))

    # 常见论文名 pattern：CamelCase 含数字，或以 -GS / -Net / -Former / -Diff 结尾
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9]*(?:[A-Z][A-Za-z0-9]*)+(?:[-_][A-Za-z0-9]+)*\b", text):
        _push(m.group(0))

    # 末尾 -GS / -Net / -Former / -Diff
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*[-_]?(?:GS|Net|Former|Diff|NeRF|Splat|Model))\b", text):
        _push(m.group(1))

    # 全大写缩写
    for m in re.finditer(r"\b([A-Z]{2,8})\b", text):
        _push(m.group(1))

    return found


def _detect_selected_marker(text: str) -> bool:
    """检测"已选中" / "selected" 等标记。"""
    if not text:
        return False
    text_low = text.lower()
    return any(kw in text_low for kw in ("已选中", "我选中", "选中的", "selected", "chosen"))


# ---------------------------------------------------------------------------
# 主控 Agent
# ---------------------------------------------------------------------------
@dataclass
class ControllerDecision:
    """主控决策结果。"""

    intent: IntentType
    confidence: float
    reason: str
    query: str
    mentioned_papers: List[str]
    is_selected_from_front: bool
    user_question: str
    raw_response: Dict[str, Any]


class MainController:
    """
    用户意图识别主控智能体。

    使用::

        cfg = load_config()
        controller = MainController(cfg)
        state = controller.run("帮我找找 3D Gaussian Splatting 压缩方面的文章")
        print(state["final_response"])
    """

    def __init__(
        self,
        config: AppConfig,
        llm_factory: Optional[LLMClientFactory] = None,
        retrieval_pipeline=None,
        plan_executor=None,
    ):
        self.config = config
        self.llm_factory = llm_factory or LLMClientFactory(config)
        self.retrieval_pipeline = retrieval_pipeline
        self.plan_executor = plan_executor

    # ------------------------------------------------------------------
    # 顶层入口
    # ------------------------------------------------------------------
    def run(
        self,
        task: str,
        *,
        selected_papers: Optional[List[Dict[str, Any]]] = None,
        clarifications: Optional[Dict[str, Any]] = None,
        selected_messages: Optional[List[Dict[str, str]]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_summary: Optional[str] = None,
    ) -> AgentState:
        """
        处理一轮用户输入。

        Args:
            task: 用户原始输入。
            selected_papers: 前端「已选中」的文献条目列表（若有）。
            clarifications: 前一轮主控提出澄清问题的答案，``{question_id: value, ...}``。
            selected_messages: 短期上下文窗口（DB 加载的最近 N 条历史消息，M1.b）。
            user_profile: 用户画像（M1.c 长记忆）；包含 research_focus / expertise_level / answer_style。
            conversation_summary: 本会话的历史摘要（M1.c 长记忆压缩结果）。

        Returns:
            完整填充的 AgentState（包含 final_response）。
        """
        state = make_initial_state(task)
        if selected_papers:
            state["selected_from_front"] = True

        # 若 clarifications 包含明确的 intent/target_paper 等，直接覆盖 LLM 决策
        # 修复：若 clarification 里有 target_paper / comparison_papers 但 intent 没填 → 推断
        forced_intent = None
        if clarifications:
            intent_hint = clarifications.get("intent")
            if intent_hint in ("retrieval", "reading", "comparison", "chitchat"):
                forced_intent = intent_hint
            else:
                # 推断：选了具体论文 → reading；选了多篇 → comparison
                if clarifications.get("target_paper"):
                    forced_intent = "reading"
                elif clarifications.get("comparison_papers"):
                    forced_intent = "comparison"

        # 把 clarifications 合成为任务前缀（给 LLM 看，避免污染原文）
        effective_task = self._merge_clarifications(task, clarifications)
        # M1.b/c：再拼上「历史摘要 + 短期窗口 + 用户偏好」
        effective_task = self._enrich_with_memory(
            effective_task,
            selected_messages=selected_messages,
            user_profile=user_profile,
            conversation_summary=conversation_summary,
        )
        state["task"] = effective_task

        try:
            # 1. 主控意图识别
            decision = self._decide_intent(task, selected_papers)
            # 1a. clarifications 强制 intent 覆盖
            if forced_intent:
                decision.intent = IntentType(forced_intent)
                decision.confidence = max(decision.confidence, 0.9)
                decision.reason = f"用户通过澄清表单确认：{forced_intent}"
            # 1b. clarifications.target_paper / comparison_papers 注入 mentions
            if clarifications and clarifications.get("target_paper"):
                tp = clarifications["target_paper"]
                if isinstance(tp, list):
                    decision.mentioned_papers = tp + decision.mentioned_papers
                else:
                    decision.mentioned_papers = [tp] + decision.mentioned_papers
                decision.is_selected_from_front = True
            if clarifications and clarifications.get("comparison_papers"):
                cp = clarifications["comparison_papers"]
                if isinstance(cp, list):
                    decision.mentioned_papers = cp + decision.mentioned_papers
                else:
                    decision.mentioned_papers = [cp] + decision.mentioned_papers
                decision.is_selected_from_front = True
            state["intent"] = decision.intent.value
            state["intent_confidence"] = decision.confidence
            state["intent_reason"] = decision.reason
            state["retrieval_query"] = decision.query
            state["execution_history"] = [
                {
                    "agent": "main_controller",
                    "action": "intent_decision",
                    "intent": decision.intent.value,
                    "confidence": decision.confidence,
                    "reason": decision.reason,
                    "raw": decision.raw_response,
                }
            ]

            # 2. 根据意图路由
            if decision.intent == IntentType.RETRIEVAL:
                state = self._route_retrieval(state, decision)
            elif decision.intent == IntentType.READING:
                state = self._route_reading(state, decision, selected_papers)
            elif decision.intent == IntentType.COMPARISON:
                state = self._route_comparison(state, decision)
            elif decision.intent == IntentType.CHITCHAT:
                state["final_response"] = self._handle_chitchat(task)
            else:
                state["final_response"] = (
                    "抱歉，我没能识别你的需求。你可以：\n"
                    "- **检索**：帮我找找 xx 方向的论文\n"
                    "- **阅读**：详细说说 xxx 这篇论文\n"
                    "- **对比**：xxx 和 yyy 的区别"
                )

            # 3. 检查是否需要反向澄清（先于返回 final_response）
            # 若用户已通过 clarifications 给过答复，跳过再次提问
            if not clarifications:
                self._maybe_request_clarification(state, decision, selected_papers)

        except APIKeyMissingError as e:
            state["error"] = str(e)
            state["final_response"] = (
                "❌ 模型 API key 缺失或已失效。\n\n"
                "请到 `G:\\project\\my_literature\\config.json` 更新 "
                "controller_model / reader_model / coder_model 的 api_key 后重启。"
            )
        except Exception as e:
            logger.exception("[main_controller] 处理失败")
            state["error"] = str(e)
            state["final_response"] = f"❌ 处理失败：{e}"

        return state

    # ------------------------------------------------------------------
    # M2：流式入口（astream）
    # ------------------------------------------------------------------
    async def stream_run(
        self,
        task: str,
        *,
        # 兼容旧参数名：M1 早期 web/routes/qa.py 用 target_filenames；现在统一为 selected_papers
        target_filenames: Optional[List[str]] = None,
        selected_papers: Optional[List[Dict[str, Any]]] = None,
        clarifications: Optional[Dict[str, Any]] = None,
        selected_messages: Optional[List[Dict[str, str]]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_summary: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> AsyncIterator[Tuple[str, Any]]:
        """
        流式跑一轮用户输入。

        每次 ``yield`` 一个 ``(event_type, data)`` 元组。事件类型见模块顶部常量。
        约定：
            - ``start`` 在做任何 LLM 调用前 yield（让前端建占位气泡）
            - ``decision`` 在主控意图识别完后 yield（让前端着色 banner）
            - ``target`` 在锁定目标论文后 yield
            - ``tool`` 每个 plan step 状态变化时 yield（running/done/failed）
            - ``delta`` 仅来自**最终合成步骤**（reader_summarize / compare_summarize / chitchat）的 LLM token
            - ``clarification`` 反向澄清表单（与 run() 逻辑一致）
            - ``error`` 任意步骤异常
            - ``done`` 必须**最后一个** yield（即便之前 yield 过 error）
        """
        # 兼容旧注册器：让 plan_executor 也能 yield tool 事件
        def _on_tool(payload: Dict[str, Any]) -> None:
            # asyncio 不能直接 yield；改把事件推进到 _queue 队列里，让调用方消费
            _queue.append((STREAM_EVT_TOOL, payload))

        # 给 _summarize_multiple_readings / _compare_papers 用的 astream hook
        # 同步回调：把 token 推到 _queue，由 stream_run 主循环 yield 出去
        # （这里不能 async；workflow/plan_execute.py:496 直接 on_delta(tok) 调用，async 协程没 await 会被 asyncio 警告）
        def _on_delta(token: str) -> None:
            _queue.append((STREAM_EVT_DELTA, token))

        _queue: List[Tuple[str, Any]] = []

        try:
            # ---- start（早于任何 LLM 调用） ----
            yield (STREAM_EVT_START, {"ts": datetime.utcnow().isoformat()})

            # ---- 注入 retrieval_pipeline（UserBackend 通常在 stream 前已注入；兜底） ----
            if self.retrieval_pipeline is None and hasattr(self, "_pending_retrieval_pipeline"):
                self.retrieval_pipeline = self._pending_retrieval_pipeline  # type: ignore[attr-defined]

            # ---- 兼容旧 target_filenames（qa.py 早期用 filename 字符串列表）----
            if selected_papers is None and target_filenames:
                selected_papers = self._filenames_to_papers(target_filenames)

            # ---- 拼 effective_task ----
            effective_task = self._merge_clarifications(task, clarifications)
            effective_task = self._enrich_with_memory(
                effective_task,
                selected_messages=selected_messages,
                user_profile=user_profile,
                conversation_summary=conversation_summary,
                user_id=user_id,
            )

            # ---- 1) 意图识别（非流式 / 快速） ----
            decision = self._decide_intent(task, selected_papers)
            forced_intent = None
            if clarifications:
                hint = clarifications.get("intent")
                if hint in ("retrieval", "reading", "comparison", "chitchat"):
                    forced_intent = hint
            if forced_intent:
                decision.intent = IntentType(forced_intent)
                decision.confidence = max(decision.confidence, 0.9)
                decision.reason = f"用户通过澄清表单确认：{forced_intent}"
            if clarifications and clarifications.get("target_paper"):
                tp = clarifications["target_paper"]
                decision.mentioned_papers = (
                    (tp if isinstance(tp, list) else [tp]) + decision.mentioned_papers
                )
                decision.is_selected_from_front = True
            if clarifications and clarifications.get("comparison_papers"):
                cp = clarifications["comparison_papers"]
                decision.mentioned_papers = (
                    (cp if isinstance(cp, list) else [cp]) + decision.mentioned_papers
                )
                decision.is_selected_from_front = True

            yield (STREAM_EVT_DECISION, {
                "intent": decision.intent.value,
                "confidence": decision.confidence,
                "reason": decision.reason,
            })

            # ---- 2) 反向澄清（如有） ----
            state = make_initial_state(effective_task)
            state["intent"] = decision.intent.value
            state["intent_confidence"] = decision.confidence
            state["intent_reason"] = decision.reason
            state["retrieval_query"] = decision.query
            if selected_papers:
                state["selected_from_front"] = True
            if not clarifications:
                self._maybe_request_clarification(state, decision, selected_papers)
            if state.get("awaiting_clarification"):
                yield (STREAM_EVT_CLARIFICATION, state["awaiting_clarification"])
                yield (STREAM_EVT_DONE, {"conversation_id": None, "final_response": state.get("final_response") or ""})
                return

            # ---- 3) 路由 + 流式 ----
            if decision.intent == IntentType.RETRIEVAL:
                async for evt in self._stream_route_retrieval(state, decision):
                    yield evt
            elif decision.intent == IntentType.READING:
                async for evt in self._stream_route_reading(state, decision, selected_papers, _on_tool, _on_delta):
                    yield evt
            elif decision.intent == IntentType.COMPARISON:
                async for evt in self._stream_route_comparison(state, decision, _on_tool, _on_delta):
                    yield evt
            elif decision.intent == IntentType.CHITCHAT:
                async for evt in self._stream_chitchat(effective_task):
                    yield evt
            else:
                msg = (
                    "抱歉，我没能识别你的需求。你可以：\n"
                    "- **检索**：帮我找找 xx 方向的论文\n"
                    "- **阅读**：详细说说 xxx 这篇论文\n"
                    "- **对比**：xxx 和 yyy 的区别"
                )
                yield (STREAM_EVT_DELTA, msg)
                state["final_response"] = msg

            # ---- 4) 清空 _queue 残留的 tool/delta 事件 ----
            while _queue:
                yield _queue.pop(0)

            # ---- 5) done ----
            yield (STREAM_EVT_DONE, {
                "conversation_id": None,
                "final_response": state.get("final_response") or "",
                "intent": decision.intent.value,
            })

        except APIKeyMissingError as e:
            yield (STREAM_EVT_ERROR, {"message": str(e), "code": "api_key_missing"})
            yield (STREAM_EVT_DONE, {"conversation_id": None, "final_response": ""})
        except Exception as e:  # noqa: BLE001
            logger.exception("[main_controller.stream_run] 失败")
            yield (STREAM_EVT_ERROR, {"message": str(e), "code": "internal"})
            yield (STREAM_EVT_DONE, {"conversation_id": None, "final_response": ""})

    # ------------------------------------------------------------------
    # 流式路由：retrieval（同步，但走 done 后返回）
    # ------------------------------------------------------------------
    async def _stream_route_retrieval(
        self, state: AgentState, decision: ControllerDecision,
    ) -> AsyncIterator[Tuple[str, Any]]:
        if not self.retrieval_pipeline:
            msg = "❌ 检索流水线未初始化，请先在 main.py 中装配。"
            yield (STREAM_EVT_DELTA, msg)
            state["final_response"] = msg
            return

        # 同步跑检索（CPU 不重，1~2s 内完成）
        try:
            hits = self.retrieval_pipeline.run(decision.query)
            state["retrieval_results"] = [
                {
                    "paper_stem": h.paper_stem,
                    "title": h.title,
                    "abstract": h.abstract,
                    "keywords": h.keywords,
                    "paper_path": h.paper_path,
                    "md_path": h.md_path,
                    "cumulative_score": h.cumulative_score,
                    "keyword_score": h.keyword_score,
                    "vector_score": h.vector_score,
                    "fine_hit_count": h.fine_hit_count,
                    "full_text_hit_count": h.full_text_hit_count,
                }
                for h in hits
            ]
            formatted = self._format_retrieval_response(decision.query, hits)
            yield (STREAM_EVT_RETRIEVAL_RESULTS, state["retrieval_results"])
        except Exception as e:
            logger.exception("[main_controller.stream_retrieval] 失败")
            msg = f"❌ 检索失败：{e}"
            yield (STREAM_EVT_ERROR, {"message": msg, "code": "retrieval_failed"})
            state["final_response"] = msg
            return

        # 把整段检索结果作为 1 个 delta 推送（检索是模板格式化，无须真流式）
        yield (STREAM_EVT_DELTA, formatted)
        state["final_response"] = formatted

    # ------------------------------------------------------------------
    # 流式路由：reading
    # ------------------------------------------------------------------
    async def _stream_route_reading(
        self,
        state: AgentState,
        decision: ControllerDecision,
        selected_papers: Optional[List[Dict[str, Any]]],
        on_tool: Callable[[Dict[str, Any]], None],
        on_delta: Callable[[str], Any],
    ) -> AsyncIterator[Tuple[str, Any]]:
        if not self.plan_executor:
            msg = "❌ PlanExecutor 未初始化"
            yield (STREAM_EVT_DELTA, msg)
            state["final_response"] = msg
            return

        target_papers = self._resolve_papers(decision, selected_papers, expected_count=1)
        state["target_papers"] = target_papers
        yield (STREAM_EVT_TARGET, [
            {"title": p.get("title") or p.get("paper_stem"), "stem": p.get("paper_stem")}
            for p in target_papers
        ])

        if not target_papers:
            msg = (
                "❌ 没有匹配到你说的论文。\n"
                f"提到的关键词：{decision.mentioned_papers or '（无）'}\n"
                "可尝试：直接给出论文标题，或说「已选中」+ 前端勾选文献。"
            )
            yield (STREAM_EVT_DELTA, msg)
            state["final_response"] = msg
            return

        # 单篇 vs 多篇
        if len(target_papers) > 1:
            # 多篇：先给计划，再走 plan_executor（流式汇总）
            plan_md = self._format_reading_plan(target_papers, decision)
            state["final_response"] = (
                f"⚠️ 你似乎要求阅读 **{len(target_papers)}** 篇文献。\n"
                "我会逐篇并行阅读，最后汇总。下面先输出计划：\n\n" + plan_md
            )
            yield (STREAM_EVT_PLAN, [{"step": i + 1, "kind": "read", "paper": p.get("paper_stem")}
                                     for i, p in enumerate(target_papers)])
            async for evt in self.plan_executor.stream_execute_reading_plan(
                state, decision.user_question, on_tool=on_tool, on_delta=on_delta,
            ):
                yield evt
        else:
            paper = target_papers[0]
            state["final_response"] = (
                f"## 📄 准备阅读：{paper.get('title') or paper.get('paper_stem')}\n\n"
                f"## 计划安排\n"
                f"1. 调用文献阅读模型生成详细解释\n"
                f"2. 若开源，git clone 代码 + 阅读\n"
                f"3. 汇总输出\n"
            )
            yield (STREAM_EVT_PLAN, [{"step": 1, "kind": "read", "paper": paper.get("paper_stem")}])
            async for evt in self.plan_executor.stream_execute_single_reading(
                state, decision.user_question, on_tool=on_tool, on_delta=on_delta,
            ):
                yield evt

    # ------------------------------------------------------------------
    # 流式路由：comparison
    # ------------------------------------------------------------------
    async def _stream_route_comparison(
        self,
        state: AgentState,
        decision: ControllerDecision,
        on_tool: Callable[[Dict[str, Any]], None],
        on_delta: Callable[[str], Any],
    ) -> AsyncIterator[Tuple[str, Any]]:
        if not self.plan_executor:
            msg = "❌ PlanExecutor 未初始化"
            yield (STREAM_EVT_DELTA, msg)
            state["final_response"] = msg
            return

        papers = self._resolve_papers(decision, None, expected_count=2)
        state["comparison_papers"] = papers
        yield (STREAM_EVT_TARGET, [
            {"title": p.get("title") or p.get("paper_stem"), "stem": p.get("paper_stem")}
            for p in papers
        ])
        if len(papers) < 2:
            msg = (
                "❌ 对比至少需要 2 篇文献。\n"
                f"匹配到 {len(papers)} 篇：{[p.get('paper_stem') for p in papers]}\n"
                "请明确说出要对比的两篇（论文名 / 简称 / 「已选中」）。"
            )
            yield (STREAM_EVT_DELTA, msg)
            state["final_response"] = msg
            return

        plan_md = self._format_comparison_plan(papers, decision)
        state["final_response"] = "## 📊 对比计划安排\n\n" + plan_md
        yield (STREAM_EVT_PLAN, [{"step": 1, "kind": "compare", "papers": [p.get("paper_stem") for p in papers]}])
        async for evt in self.plan_executor.stream_execute_comparison_plan(
            state, decision.user_question, on_tool=on_tool, on_delta=on_delta,
        ):
            yield evt

    def attach_retrieval_pipeline(self, pipeline):
        """M2 流式路径用：让 MainController 拿到 retrieval_pipeline。"""
        self.retrieval_pipeline = pipeline

    # ------------------------------------------------------------------
    # 流式闲聊（直接调主控 LLM 走 astream）
    # ------------------------------------------------------------------
    async def _stream_chitchat(self, task: str) -> AsyncIterator[Tuple[str, Any]]:
        llm = self.llm_factory.controller()
        sys = SystemMessage(content=(
            "你是「文献智能体 v0.2」的主控模型。当前轮次被识别为 *chitchat* "
            "（与文献管理无关的闲聊 / 直接提问 / 自我介绍 / 工具使用问题等）。\n\n"
            "请直接、自然地回答用户问题。**简洁（≤300 字）、中文、自然**，避免 Markdown 表格。"
            + MATH_NOTE
        ))
        try:
            buf: List[str] = []
            async for tok in safe_astream(llm, [sys, HumanMessage(content=task)]):
                buf.append(tok)
                yield (STREAM_EVT_DELTA, tok)
            # 保存完整响应到调用方（通过 STREAM_EVT_DONE 字段带出）
        except Exception as e:  # noqa: BLE001
            logger.exception("[main_controller.stream_chitchat] 失败")
            fallback = (
                f"你好 👋 我是文献智能体 v0.2。\n\n"
                f"我当前主要负责：\n- 上传 / 解析 PDF\n- 生成 LLM 详解、知识库检索\n- 问答与多论文对比"
            )
            yield (STREAM_EVT_ERROR, {"message": str(e), "code": "chitchat_failed", "fallback": fallback})
            yield (STREAM_EVT_DELTA, fallback)

    # ------------------------------------------------------------------
    # 意图识别
    # ------------------------------------------------------------------
    def _enrich_with_memory(
        self,
        task: str,
        *,
        selected_messages: Optional[List[Dict[str, str]]] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        conversation_summary: Optional[str] = None,
        user_id: Optional[int] = None,
    ) -> str:
        """M1.b/c + M4：把「短期窗口 + 用户偏好 + 会话摘要 + 长期记忆实体」拼到 task 里。

        注意：这些只是**追加上下文**，真正的语义理解仍由主控 LLM 自行判断。
        """
        chunks: List[str] = []

        # 1) 用户偏好
        if user_profile:
            parts = []
            if user_profile.get("research_focus"):
                parts.append(f"研究方向：{user_profile['research_focus']}")
            if user_profile.get("expertise_level"):
                lvl_map = {"student": "学生", "researcher": "研究员", "professor": "教授"}
                parts.append(f"专业等级：{lvl_map.get(user_profile['expertise_level'], user_profile['expertise_level'])}")
            if user_profile.get("answer_style"):
                style_map = {"concise": "简洁", "detailed": "详尽", "academic": "学术"}
                parts.append(f"回答风格：{style_map.get(user_profile['answer_style'], user_profile['answer_style'])}")
            if user_profile.get("custom_keywords"):
                parts.append(f"关注关键词：{user_profile['custom_keywords']}")
            if parts:
                chunks.append("## 用户偏好\n" + "\n".join(f"- {p}" for p in parts))

        # 2) 会话历史摘要
        if conversation_summary:
            chunks.append(f"## 本会话历史摘要\n{conversation_summary}")

        # 3) 短期窗口（最近 N 条消息）
        if selected_messages:
            lines = []
            for m in selected_messages:
                role = m.get("role", "?")
                content = (m.get("content") or "").strip()
                if not content:
                    continue
                # 太长的截断（避免 prompt 爆）
                if len(content) > 800:
                    content = content[:800] + "…"
                lines.append(f"[{role}] {content}")
            if lines:
                chunks.append("## 最近对话\n" + "\n".join(lines))

        # 4) M4：长期记忆实体（论文 / 主题 / 参数 / 偏好）
        if user_id is not None:
            try:
                from web.api.memory import memory_to_prompt_chunk
                mem_chunk = memory_to_prompt_chunk(user_id, top_k=10)
                if mem_chunk:
                    chunks.append(mem_chunk)
            except Exception as e:  # noqa: BLE001
                logger.debug("[main_controller] 长期记忆注入跳过：%s", e)

        if not chunks:
            return task

        # 拼到原始 task 前面（与现有 _merge_clarifications 风格一致）
        return "\n\n".join(chunks) + f"\n\n## 当前用户问题\n{task}"

    def _decide_intent(self, task: str, selected_papers: Optional[List[Dict[str, Any]]]) -> ControllerDecision:
        """调主控 LLM 解析意图；带 JSON 容错。"""
        llm = self.llm_factory.controller()

        # 启发式前置：若用户提到「已选中」+ 有选中文献，强制 reading
        forced_selected = _detect_selected_marker(task) and bool(selected_papers)
        forced_mentions = _extract_mentioned_papers(task)

        user_prompt = (
            f"用户输入：\n{task}\n\n"
            f"前端已选中的文献数：{len(selected_papers) if selected_papers else 0}\n"
            f"启发式检测到的论文名/简称：{forced_mentions or '（无）'}\n"
            f"启发式检测到「已选中」标记：{forced_selected}\n\n"
            "请输出严格 JSON。"
        )

        try:
            resp = safe_invoke(
                llm,
                [
                    SystemMessage(content=CONTROLLER_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ],
            )
            raw_text = resp.content if hasattr(resp, "content") else str(resp)
        except APIKeyMissingError:
            raise
        except Exception as e:
            logger.warning(f"[main_controller] LLM 调用失败，回退启发式：{e}")
            return self._fallback_decision(task, forced_selected, forced_mentions)

        # 解析 JSON（容错：剥 markdown code fence）
        raw_text = raw_text.strip()
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)
        try:
            data = json.loads(raw_text)
        except Exception:
            m = re.search(r"\{[\s\S]*\}", raw_text)
            if m:
                try:
                    data = json.loads(m.group(0))
                except Exception:
                    return self._fallback_decision(task, forced_selected, forced_mentions)
            else:
                return self._fallback_decision(task, forced_selected, forced_mentions)

        # 归一 intent
        raw_intent = str(data.get("intent", "unknown")).strip().lower()
        try:
            intent = IntentType(raw_intent)
        except ValueError:
            intent = IntentType.UNKNOWN

        # 若启发式明确检测到已选中 + 选中文献，强制为 reading
        if forced_selected and selected_papers and intent not in (IntentType.READING,):
            intent = IntentType.READING

        return ControllerDecision(
            intent=intent,
            confidence=float(data.get("confidence", 0.5)),
            reason=str(data.get("reason", "")),
            query=str(data.get("query") or task).strip(),
            mentioned_papers=list(data.get("mentioned_papers") or []),
            is_selected_from_front=bool(data.get("is_selected_from_front") or forced_selected),
            user_question=str(data.get("user_question") or task).strip(),
            raw_response=data,
        )

    # ------------------------------------------------------------------
    # 澄清机制：模型希望用户补充信息
    # ------------------------------------------------------------------
    def _merge_clarifications(
        self,
        task: str,
        clarifications: Optional[Dict[str, Any]],
    ) -> str:
        """把 clarifications 拼成前缀。"""
        if not clarifications:
            return task
        lines = ["## 用户上一轮澄清答复"]
        for k, v in clarifications.items():
            if v in (None, "", [], {}):
                continue
            if isinstance(v, list):
                v = "、".join(str(x) for x in v)
            lines.append(f"- {k}: {v}")
        return "\n".join(lines) + f"\n\n## 用户原始问题\n{task}"

    def _maybe_request_clarification(
        self,
        state: AgentState,
        decision: "ControllerDecision",
        selected_papers: Optional[List[Dict[str, Any]]],
    ) -> None:
        """当主控缺信息时，把 clarification 写进 state；前端拿到后弹表单。"""
        questions: List[Dict[str, Any]] = []

        intent = decision.intent
        kb_size = 0
        if self.config.layer3_path() and self.config.layer3_path().exists():
            try:
                kb = json.loads(self.config.layer3_path().read_text(encoding="utf-8"))
                kb_size = sum(1 for k in kb if k != "paper_count")
            except Exception:
                pass

        # A. intent == UNKNOWN 或 低置信度 → 让用户确认意图
        if intent == IntentType.UNKNOWN or decision.confidence < 0.45:
            questions.append({
                    "id": "intent",
                    "type": "select",
                    "label": "你想做什么？",
                    "options": ["帮我找相关文献", "阅读 / 解释一篇论文", "对比多篇论文", "只是闲聊"],
                    "value_map": ["retrieval", "reading", "comparison", "chitchat"],
                    "multi": False,
                })

        # B. reading 没匹配到目标文献 → 让用户挑一篇
        # 修复：先尝试 mention → KB / parsed_dir 匹配；若命中，直接跳过澄清（路由阶段会 resolve）
        if intent == IntentType.READING and not state.get("target_papers"):
            mention_hits = self._mention_resolves(decision.mentioned_papers)
            if not mention_hits:
                options = self._candidate_titles(decision.mentioned_papers, limit=8)
                if options:
                    questions.append({
                        "id": "target_paper",
                        "type": "select",
                        "label": "选一篇要详细阅读的论文",
                        "options": options,
                        "multi": False,
                    })

        # C. comparison 没匹配到 ≥2 篇 → 让用户挑多篇
        if intent == IntentType.COMPARISON and len(state.get("comparison_papers") or []) < 2:
            mention_hits = self._mention_resolves(decision.mentioned_papers)
            if len(mention_hits) < 2:
                options = self._candidate_titles(decision.mentioned_papers, limit=10)
                if options:
                    questions.append({
                        "id": "comparison_papers",
                        "type": "select",
                        "label": "选择要对比的论文（至少 2 篇，可多选）",
                        "options": options,
                        "multi": True,
                    })

        # D. retrieval 但知识库是空的 → 让用户确认意图 + 提示先上传
        if intent == IntentType.RETRIEVAL and kb_size == 0:
            questions.append({
                "id": "no_papers_hint",
                "type": "select",
                "label": "知识库为空，你想先？",
                "options": [
                    "我先上传 PDF",
                    "我先做'解析 PDF 为 Markdown'",
                    "仍然尝试直接检索（会失败）",
                ],
                "multi": False,
            })

        # E. 自由补充（任何场景都给一个文本框，但仅作为可选项，不强制提问）
        has_required_question = bool(questions)
        if has_required_question:
            questions.append({
                "id": "extra",
                "type": "text",
                "label": "补充信息（可选）",
                "placeholder": "例如：重点关注压缩率 / 速度 / 鲁棒性...",
            })

        if not questions:
            return

        # 写进 state，并把 final_response 设为引导文字
        state["awaiting_clarification"] = {"questions": questions}
        state["final_response"] = (
            "🤔 我需要再确认几个细节才能更准确地回答：\n\n"
            "请在下方表单中回答后再次提交。"
        )

    def _candidate_titles(
        self,
        mentions: List[str],
        limit: int = 8,
    ) -> List[str]:
        """从 KB + parsed_dir 子目录里抓候选标题，用于澄清问题选项。"""
        seen: set = set()
        out: List[str] = []

        # 从 KB
        if self.config.layer3_path() and self.config.layer3_path().exists():
            try:
                kb = json.loads(self.config.layer3_path().read_text(encoding="utf-8"))
                for fname, entry in kb.items():
                    if fname == "paper_count":
                        continue
                    title = entry.get("title") or fname[:-4]
                    stem = fname[:-4] if fname.endswith(".pdf") else fname
                    if stem in seen:
                        continue
                    seen.add(stem)
                    # 优先匹配 mentions
                    if mentions and any(m.lower() in title.lower() or m.lower() in stem.lower() for m in mentions):
                        out.insert(0, title)
                    else:
                        out.append(title)
                    if len(out) >= limit:
                        break
            except Exception:
                pass

        # 从 parsed_dir 补
        parsed_dir = Path(self.config.parsed_pdf_dir)
        if parsed_dir.exists() and len(out) < limit:
            for p in sorted(parsed_dir.iterdir()):
                if p.is_dir() and p.name not in seen:
                    seen.add(p.name)
                    out.append(p.name)
                    if len(out) >= limit:
                        break

        # 兜底：把 mentions 也列出
        if mentions:
            for m in mentions:
                if m not in out:
                    out.insert(0, m)

        return out[:limit]

    def _fallback_decision(
        self,
        task: str,
        forced_selected: bool,
        forced_mentions: List[str],
    ) -> ControllerDecision:
        """LLM 不可用时，用关键词规则兜底。"""
        t = task or ""
        t_low = t.lower()

        if forced_selected:
            intent = IntentType.READING
            reason = "启发式：用户说「已选中」且前端有选中文献"
        elif any(kw in t for kw in ("帮我找", "搜", "找找", "推荐", "xx方向", "方面的文章", "进展", "综述")):
            intent = IntentType.RETRIEVAL
            reason = "启发式：含检索语义关键词"
        elif any(kw in t for kw in ("对比", "区别", "差异", "vs", "和", "哪个好", "比较")) and len(forced_mentions) >= 2:
            intent = IntentType.COMPARISON
            reason = "启发式：含对比关键词且提到 ≥2 篇"
        elif forced_mentions or any(kw in t for kw in ("阅读", "详细", "方法", "baseline", "基线", "这篇", "这篇")):
            intent = IntentType.READING
            reason = "启发式：提到具体论文或阅读关键词"
        elif len(t) < 6:
            intent = IntentType.CHITCHAT
            reason = "启发式：输入过短，视为闲聊"
        else:
            intent = IntentType.UNKNOWN
            reason = "启发式：无法判断"
        return ControllerDecision(
            intent=intent,
            confidence=0.3,
            reason=reason,
            query=t,
            mentioned_papers=forced_mentions,
            is_selected_from_front=forced_selected,
            user_question=t,
            raw_response={"fallback": True},
        )

    # ------------------------------------------------------------------
    # 路由：retrieval
    # ------------------------------------------------------------------
    def _route_retrieval(self, state: AgentState, decision: ControllerDecision) -> AgentState:
        if not self.retrieval_pipeline:
            state["error"] = "检索流水线未初始化"
            state["final_response"] = "❌ 检索流水线未初始化，请先在 main.py 中装配。"
            return state

        try:
            hits = self.retrieval_pipeline.run(decision.query)
            state["retrieval_results"] = [
                {
                    "paper_stem": h.paper_stem,
                    "title": h.title,
                    "abstract": h.abstract,
                    "keywords": h.keywords,
                    "paper_path": h.paper_path,
                    "md_path": h.md_path,
                    "cumulative_score": h.cumulative_score,
                    "keyword_score": h.keyword_score,
                    "vector_score": h.vector_score,
                    "fine_hit_count": h.fine_hit_count,
                    "full_text_hit_count": h.full_text_hit_count,
                }
                for h in hits
            ]
            state["final_response"] = self._format_retrieval_response(decision.query, hits)
            state["execution_history"] = [
                {"agent": "retrieval_pipeline", "action": "run", "hit_count": len(hits)}
            ]
        except Exception as e:
            logger.exception("[main_controller] 检索失败")
            state["error"] = str(e)
            state["final_response"] = f"❌ 检索失败：{e}"
        return state

    def _format_retrieval_response(self, query: str, hits) -> str:
        if not hits:
            return f"🔍 没有找到与「{query}」强相关的论文。\n（粗检索阈值 0.45）"
        lines = [f"## 🔍 检索结果：{query}", ""]
        lines.append(f"共 **{len(hits)}** 篇命中（按累计分排序）：\n")
        for i, h in enumerate(hits, 1):
            kw = ", ".join(h.keywords[:5]) if h.keywords else "（无）"
            lines.append(
                f"### {i}. {h.title or h.paper_stem}\n"
                f"- 累计分：**{h.cumulative_score:.3f}**  "
                f"(kw={h.keyword_score:.3f}, vec={h.vector_score:.3f})\n"
                f"- 细检索命中 chunk：{h.fine_hit_count}；全文命中：{h.full_text_hit_count}\n"
                f"- 关键词：{kw}\n"
                f"- 摘要：{(h.abstract or '')[:200]}{'...' if len(h.abstract or '') > 200 else ''}\n"
                f"- 路径：`{h.paper_path or '(未知)'}`\n"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 路由：reading
    # ------------------------------------------------------------------
    def _route_reading(
        self,
        state: AgentState,
        decision: ControllerDecision,
        selected_papers: Optional[List[Dict[str, Any]]],
    ) -> AgentState:
        if not self.plan_executor:
            state["error"] = "PlanExecutor 未初始化"
            state["final_response"] = "❌ PlanExecutor 未初始化，请先在 main.py 中装配。"
            return state

        # 解析目标文献
        target_papers = self._resolve_papers(decision, selected_papers, expected_count=1)
        state["target_papers"] = target_papers
        if not target_papers:
            state["final_response"] = (
                "❌ 没有匹配到你说的论文。\n"
                f"提到的关键词：{decision.mentioned_papers or '（无）'}\n"
                "可尝试：直接给出论文标题，或说「已选中」+ 前端勾选文献。"
            )
            return state

        # 多篇：plan-and-execute 分别阅读
        if len(target_papers) > 1:
            state["final_response"] = (
                f"⚠️ 你似乎要求阅读 **{len(target_papers)}** 篇文献。\n"
                "我会逐篇并行阅读，最后汇总。下面先输出计划：\n\n"
                + self._format_reading_plan(target_papers, decision)
            )
            try:
                state = self.plan_executor.execute_reading_plan(state, decision.user_question)
            except Exception as e:
                logger.exception("[main_controller] 多篇阅读失败")
                state["error"] = str(e)
                state["final_response"] += f"\n\n❌ 阅读失败：{e}"
            return state

        # 单篇
        paper = target_papers[0]
        state["final_response"] = (
            f"## 📄 准备阅读：{paper.get('title') or paper.get('paper_stem')}\n\n"
            f"## 计划安排\n"
            f"1. 调用文献阅读模型生成详细解释（含主要方法 + baseline 对比）\n"
            f"2. 若论文开源，异步 git clone 代码到 `{self.config.code_dir}`\n"
            f"3. 调代码阅读模型做论文-代码对照（若代码就绪）\n"
            f"4. 汇总输出\n"
        )
        try:
            state = self.plan_executor.execute_single_reading(state, decision.user_question)
        except Exception as e:
            logger.exception("[main_controller] 阅读失败")
            state["error"] = str(e)
            state["final_response"] += f"\n\n❌ 阅读失败：{e}"
        return state

    def _format_reading_plan(self, papers: List[Dict[str, Any]], decision: ControllerDecision) -> str:
        lines = []
        for i, p in enumerate(papers, 1):
            lines.append(
                f"### 步骤 {i}: 阅读 {p.get('title') or p.get('paper_stem')}\n"
                f"- 用户问题：{decision.user_question[:100]}\n"
                f"- 论文路径：{p.get('paper_path') or '(未知)'}\n"
                f"- 是否开源：{p.get('is_open_source', False)}\n"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 路由：comparison
    # ------------------------------------------------------------------
    def _route_comparison(self, state: AgentState, decision: ControllerDecision) -> AgentState:
        if not self.plan_executor:
            state["error"] = "PlanExecutor 未初始化"
            state["final_response"] = "❌ PlanExecutor 未初始化，请先在 main.py 中装配。"
            return state

        papers = self._resolve_papers(decision, None, expected_count=2)
        state["comparison_papers"] = papers
        if len(papers) < 2:
            state["final_response"] = (
                "❌ 对比至少需要 2 篇文献。\n"
                f"匹配到 {len(papers)} 篇：{[p.get('paper_stem') for p in papers]}\n"
                "请明确说出要对比的两篇（用论文名 / 简称 / 「已选中」）。"
            )
            return state

        # 输出计划安排表 + 执行
        plan_md = self._format_comparison_plan(papers, decision)
        state["final_response"] = "## 📊 对比计划安排\n\n" + plan_md
        try:
            state = self.plan_executor.execute_comparison_plan(state, decision.user_question)
        except Exception as e:
            logger.exception("[main_controller] 对比失败")
            state["error"] = str(e)
            state["final_response"] += f"\n\n❌ 对比失败：{e}"
        return state

    def _format_comparison_plan(self, papers: List[Dict[str, Any]], decision: ControllerDecision) -> str:
        rows = ["| # | 论文 | 是否有详细解释 | 是否开源 | 步骤 |", "|---|------|---------------|----------|------|"]
        for i, p in enumerate(papers, 1):
            has_md = "✅" if p.get("md_path") and Path(p["md_path"]).exists() else "❌"
            oss = "✅" if p.get("is_open_source") else "❌"
            rows.append(
                f"| {i} | {p.get('title') or p.get('paper_stem')} | {has_md} | {oss} | 阅读 → 代码(若开源) → 对比 |"
            )
        rows.append("")
        rows.append(f"**用户问题**：{decision.user_question}")
        rows.append(f"**主控对比点**：方法差异、实验指标、可迁移的创新点")
        return "\n".join(rows)

    # ------------------------------------------------------------------
    # 论文解析（name → entry）
    # ------------------------------------------------------------------
    def _filenames_to_papers(self, filenames: List[str]) -> List[Dict[str, Any]]:
        """M3 兼容：web 早期传 filename 字符串列表；这里按 KB / parsed_dir 子目录查 entry。"""
        if not filenames:
            return []
        out: List[Dict[str, Any]] = []
        kb: Dict[str, Any] = {}
        kb_path = self.config.layer3_path()
        if kb_path and kb_path.exists():
            try:
                kb = json.loads(kb_path.read_text(encoding="utf-8"))
                kb = {k: v for k, v in kb.items() if k != "paper_count"}
            except Exception:
                kb = {}
        parsed_dir = Path(self.config.parsed_pdf_dir)
        stems: List[str] = []
        if parsed_dir.exists():
            stems = [p.name for p in parsed_dir.iterdir() if p.is_dir()]

        for fn in filenames:
            fn = (fn or "").strip()
            if not fn:
                continue
            key = fn if fn.endswith(".pdf") else f"{fn}.pdf"
            if key in kb:
                e = dict(kb[key])
                e.setdefault("paper_stem", fn[:-4] if fn.lower().endswith(".pdf") else fn)
                out.append(e)
                continue
            stem = fn[:-4] if fn.lower().endswith(".pdf") else fn
            if stem in stems:
                out.append({"paper_stem": stem, "title": stem,
                             "md_path": str(parsed_dir / stem / "extracted.md")})
        return out

    # ------------------------------------------------------------------
    # Mention → KB / parsed_dir 预匹配（无副作用，只判定"有没有命中"）
    # ------------------------------------------------------------------
    def _mention_resolves(self, mentions: Optional[List[str]]) -> List[str]:
        """对 mentions 做 KB / parsed_dir 模糊匹配，返回命中到的 paper_stem 列表。

        与 _resolve_papers 同等匹配逻辑；只返回 stem 列表，用于澄清前判断
        "用户提到的论文是否在知识库里"——是则跳过 target_paper 选框。
        """
        if not mentions:
            return []
        kb: Dict[str, Any] = {}
        kb_path = self.config.layer3_path()
        if kb_path and kb_path.exists():
            try:
                kb = json.loads(kb_path.read_text(encoding="utf-8"))
                kb = {k: v for k, v in kb.items() if k != "paper_count"}
            except Exception:
                pass
        stems: List[str] = []
        parsed_dir = Path(self.config.parsed_pdf_dir)
        if parsed_dir.exists():
            stems = [p.name for p in parsed_dir.iterdir() if p.is_dir()]

        hits: List[str] = []
        for mention in mentions:
            mention = (mention or "").strip()
            if not mention:
                continue
            low = mention.lower()
            # 精确文件名命中
            if f"{mention}.pdf" in kb:
                hits.append(mention)
                continue
            # title / stem 模糊命中
            hit = None
            for fname, entry in kb.items():
                title = (entry.get("title") or "").lower()
                stem = fname[:-4].lower() if fname.endswith(".pdf") else fname.lower()
                if low and (low in title or low in stem or stem in low):
                    hit = fname[:-4]
                    break
            if hit:
                hits.append(hit)
                continue
            # parsed_dir 子目录兜底
            for stem in stems:
                if low in stem.lower():
                    hits.append(stem)
                    break
        # 去重保序
        seen, out = set(), []
        for h in hits:
            if h not in seen:
                seen.add(h)
                out.append(h)
        return out

    def _resolve_papers(
        self,
        decision: ControllerDecision,
        selected_papers: Optional[List[Dict[str, Any]]],
        expected_count: int,
    ) -> List[Dict[str, Any]]:
        """根据 decision.mentioned_papers / selected_papers 找 KB 条目。"""
        candidates: List[Dict[str, Any]] = []
        # 1) 优先用前端的"已选中"
        if selected_papers:
            candidates.extend(selected_papers)

        # 2) 用提到的论文名在第三层知识库中模糊匹配
        if decision.mentioned_papers:
            kb_path = self.config.layer3_path()
            kb: Dict[str, Any] = {}
            if kb_path and kb_path.exists():
                try:
                    kb = json.loads(kb_path.read_text(encoding="utf-8"))
                    kb = {k: v for k, v in kb.items() if k != "paper_count"}
                except Exception:
                    pass

            # 同时回退到 parsed_pdf_dir 子目录名
            stems: List[str] = []
            parsed_dir = Path(self.config.parsed_pdf_dir)
            if parsed_dir.exists():
                stems = [p.name for p in parsed_dir.iterdir() if p.is_dir()]

            for mention in decision.mentioned_papers:
                # 精确命中文件名
                key = f"{mention}.pdf"
                if key in kb:
                    entry = dict(kb[key])
                    entry.setdefault("paper_stem", mention)
                    candidates.append(entry)
                    continue
                # 模糊命中 title 或 stem
                low = mention.lower()
                hit = None
                for fname, entry in kb.items():
                    title = (entry.get("title") or "").lower()
                    stem = fname[:-4].lower() if fname.endswith(".pdf") else fname.lower()
                    if low and (low in title or low in stem or stem in low):
                        hit = dict(entry)
                        hit.setdefault("paper_stem", fname[:-4])
                        break
                if hit:
                    candidates.append(hit)
                    continue
                # 最后兜底：在 parsed_pdf_dir 子目录里找包含 mention 的
                for stem in stems:
                    if low in stem.lower():
                        entry = next((dict(v) for k, v in kb.items() if k == f"{stem}.pdf"), None)
                        if not entry:
                            entry = {"paper_stem": stem, "title": stem, "paper_path": ""}
                        entry.setdefault("paper_stem", stem)
                        entry["md_path"] = str(parsed_dir / stem / "extracted.md")
                        candidates.append(entry)
                        break

        # 去重保序
        seen, out = set(), []
        for p in candidates:
            stem = p.get("paper_stem") or Path(p.get("paper_path", "")).stem
            if stem and stem not in seen:
                seen.add(stem)
                # 兜底填充 md_path
                if not p.get("md_path"):
                    p["md_path"] = str(Path(self.config.parsed_pdf_dir) / stem / "extracted.md")
                out.append(p)
        return out

    # ------------------------------------------------------------------
    # 闲聊
    # ------------------------------------------------------------------
    def _handle_chitchat(self, task: str) -> str:
        """闲聊 / 直答：直接调主控 LLM 回答用户问题，而不是用固定话术敷衍。

        主控既要能识别"这是闲聊"，也要能直接面对用户回答常识 / 自我介绍 /
        工具用法等问题。系统里仍然有「文献检索 / 阅读 / 对比」能力，但当用户
        主动询问与文献无关的内容时，主控应当**有自己的人格**直接作答。
        """
        llm = self.llm_factory.controller()
        system_prompt = (
            "你是「文献智能体 v0.2」的主控模型。当前轮次被识别为 *chitchat* "
            "（与文献管理无关的闲聊 / 直接提问 / 自我介绍 / 工具使用问题等）。\n\n"
            "请直接、自然地回答用户问题。不要回避，也不要把对话强行拉回文献检索。\n"
            "你可以：\n"
            "1. 用一两句话介绍自己（基于 v0.2 的能力：上传 PDF、解析第一层、"
            "生成 LLM 详解、知识库检索、问答主控、对比阅读等）；\n"
            "2. 直接回答用户的常识 / 技术 / 操作问题；\n"
            "3. 简短提示用户，文献相关问题可以用自然语言（找 / 阅读 / 对比）触发。\n\n"
            "回答要 **简洁（≤300 字）、中文、自然**，避免 Markdown 表格。"
        )
        try:
            resp = safe_invoke(
                llm,
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=task),
                ],
            )
            text = (resp.content if hasattr(resp, "content") else str(resp)).strip()
            if text:
                return text
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[main_controller.chitchat] LLM 调用失败：{e}")

        # LLM 失败兜底：保留人格 + 引导
        return (
            f"你好 👋 我是文献智能体 v0.2。\n\n"
            f"我当前主要负责：\n"
            f"- 上传 / 解析 PDF（PyMuPDF 本地 + MinerU 精准解析 API 可选）\n"
            f"- 生成 LLM 详解、知识库检索\n"
            f"- 问答与多论文对比\n\n"
            f"你刚才问的是「{task}」。你可以：\n"
            f"- 直接问技术 / 操作问题，我会用 LLM 当场回答\n"
            f"- 用「帮我找找 xx 方向的论文」/「阅读 xxx」/「A 和 B 的对比」切到文献流程"
        )
