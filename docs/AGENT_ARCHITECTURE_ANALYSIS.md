# Agent 交互流程分析报告（基于 3 层知识框架 + LangGraph）

> **范围**：`g:\project\literature_agent_v0.2\agents\` + `workflow\` + `web\routes\qa.py`
> **代码体量**：~3900 行（main_controller 1304 / plan_execute 744 / qa routes 424）
> **报告日期**：2026-08-30
> **修订**：v2 — 围绕"3 层知识 + LangGraph 循环调用"重构分析

---

## 一、当前架构全景

```
用户输入
 ↓
web/routes/qa.py::api_ask
   ↓
MainController.run() / stream_run()   ← 单体同步/异步函数（1300 行）
   ├─ _decide_intent()                  ← 1 次 LLM 调用，输出 JSON
   ├─ _maybe_request_clarification()    ← 触发前端表单（手动 interruption）
   ├─ if/elif 4 路硬编码路由
   │ ├─ _route_retrieval   → RetrievalPipeline.run()
   │ ├─ _route_reading     → PlanExecutor.execute_single_reading / _reading_plan
   │ ├─ _route_comparison  → PlanExecutor.execute_comparison_plan
   │ └─ _route_chitchat    → 直接调 controller LLM
   └─ PlanExecutor（744 行）
        ├─ execute_single / execute_plan / execute_comparison  (同步)
        └─ stream_execute_*                                       (异步真流式)
```

每个 Agent（reader / code_reader / main_controller）的实现都是 **Python 类 + 同步/异步方法 + if/elif**，没有任何形式化的状态机、也没有持久化层。

---

## 二、3 层知识框架 + 用户描述的目标架构

### 2.1 3 层知识结构（已存在）

| 层 | 内容 | 体量 | 用途 |
|----|------|------|------|
| **L3** | `knowledge_base.json`（KB）：每篇文献的标题 / 摘要 / 关键词 / method_summary | KB JSON | 粗筛索引（≥几百篇也能塞进上下文） |
| **L2** | `<stem>_detail.md`：reader_agent **提炼**出来的"方法 + 性能对比"文档 | 中 md（2~3k tokens / 篇） | 中粒度的"论文详解"；**直接包含可对比的 claims** |
| **L1** | 原始 PDF + PDF 解析出的 `extracted.md`（章节级） + 图片 | 大文件（5~50k tokens / 篇） | 终极粒度（默认不读，必要时再打开） |

**关键区分**：
- L2 ≠ L1 的 extracted.md。L2 是**经过 LLM 提炼**的（reader_agent 输出），可直接给出"方法+基线对比"等结构化观点
- L1 的 extracted.md 是 MinerU/PyMuPDF **机械提取**的（章节文字 + 图片），未做总结

### 2.2 目标流程（用户设计 + LangGraph 友好）

```
┌──────────────────────────────────────────────────────────┐
│ 用户问题："帮我对比 3DGS / NeRF / Mip-NeRF 在 novel view 上的差异" │
└────────────────────────┬─────────────────────────────────┘
                         ↓
            ┌─────────────────────────┐
            │ ① classify_intent       │   LLM: 阅读/对比 意图 + 列出提到的论文名
            │    (model: controller)    │
            └────────────┬────────────┘
                         ↓
            ┌─────────────────────────┐
            │ ② l3_filter              │   读 L3 KB JSON；
            │    (LLM + KB lookup)      │   粗排"3D 神经渲染"相关候选
            │                            │   输出 top-K = 5~10 篇（带 score）
            └────────────┬────────────┘
                         ↓
            ┌─────────────────────────┐
            │ ③ l2_enrich              │   读 L2 <stem>_detail.md（若存在）
            │    (LLM + KB lookup)      │   重新排序候选 + 决定是否需要更多
            │                            │   候选 > 阈值 → interrupt 让用户聚焦
            │                            │   已细化 → 跳过 L1
            │                            │   L2 信息不足 → 进 L1
            └────────────┬────────────┘
                         ↓
        ┌────────────────┴───────────────┐
        │ ④ read_papers (parallel via Send)   │
        │    每个 paper 一个 sub-node:           │
        │    a) 读 L1（PDF + extracted.md）     │
        │    b) reader_agent.read()            │
        │    c) 写回 L2 _detail.md              │
        └────────────────┬─────────────────┘
                         ↓
            ┌─────────────────────────┐
            │ ⑤ synthesize            │   主控 LLM 流式汇总：
            │    (LLM streaming)       │   输入：所有 L2 + 用户问题 + memory
            │                           │   输出：Markdown 对比报告（逐 token）
            └────────────┬────────────┘
                         ↓
                       END
```

**L1 / L2 / L3 在流程中的角色**：

| 节点 | 主要读哪一层 | 体量约束 |
|------|-------------|----------|
| ② l3_filter | **L3**（KB JSON） | 全量几百篇都可塞入 1 次 LLM 调用 |
| ③ l2_enrich | **L2**（detail.md） | top-K=5~10 篇 × 2~3k tokens ≈ 30k tokens，1 次 LLM 可处理 |
| ④ read_papers | **L1**（PDF / extracted.md） | 每个 paper 50k+ tokens，**必须并行**（Send()）否则超时 |
| ⑤ synthesize | **L2 产物** + 用户问题 + memory | 同上 30k tokens |

**关键观察**：L2 是**最划算的中间层**——既比 L3 详细，又比 L1 短。所以流程的核心目标是"**让 L2 尽量齐全**"，L1 只在 L2 缺失/不足时才动。

### 2.3 这个流程对 LangGraph 的天然契合点

| LangGraph 特性 | 在本流程的作用 | 对应节点 |
|----------------|---------------|----------|
| **StateGraph** | 整个 5 步是一个声明式 DAG；nodes + conditional edges | 整体 |
| **Send() / Map** | 节点④ `read_papers` 真正并行（10 篇文献 60s+ → 10s） | ④ |
| **conditional edges** | 节点③根据"候选是否太多 / 是否已读"分流到 ④ / interrupt | ③→④ vs ③→interrupt |
| **interrupt** | 候选 > 10 时暂停 state，等用户聚焦后再 resume | ③→interrupt |
| **SqliteSaver / PostgresSaver** | `thread_id = conversation_id`；任何 step 可重试不重跑全流程 | 全流程 |
| **astream_events** | 节点开始/结束/工具调用/LLM token 自动 emit → 直接 map 到我们 SSE 协议 | ④⑤ |
| **time-travel** | "如果当初没排除 X 这篇会怎样？" → 从 checkpoint 回放 | debug |
| **store (跨 thread)** | 长期记忆（论文名 / 偏好）→ 不同会话自动带入 | 全流程 |

---

## 三、当前实现没有用上的 LangGraph 核心特性

| LangGraph 特性 | 当前项目状态 | 影响 |
|----------------|-------------|------|
| **StateGraph** 声明式状态机 | ❌ 用 TypedDict + 手写 if/elif | 700+ 行重复路由逻辑 |
| **Send() API 并行 sub-agent** | ❌ `_route_reading` 多篇时 sequential 跑 | 10 篇文献 60s+，并行可压到 10s |
| **subgraph 子图 checkpoint** | ❌ PlanExecutor 没有 checkpoint | reader_agent 失败后整轮 retry，没法"只重试最后一步" |
| **MemorySaver / SqliteSaver / PostgresSaver** | ❌ 没有 checkpoint，断线 /5xx 后整轮重跑 | 长任务失败需从头开始 |
| **astream_events** 统一事件流 | ⚠️ 手写 SSE `_sse({type, data})` 在 4 个 stream 路径里复制 | 加事件类型要改 4 处 |
| **interrupt / interrupt_before** | ❌ 用 `_maybe_request_clarification` 模拟（前端往返） | clarification 无法 inline 修状态；要先完整返回前端，等用户回复，再发起第二次请求（浪费一轮 token） |
| **tool_calls 结构化输出** | ❌ 用 prompt + regex 解析 JSON | 解析失败回退 heuristic，识别率波动 |
| **time-travel**（`get_state_history`） | ❌ 单步历史追加到 `execution_history` list | 调试困难，看不到"如果 X 步骤换了会怎样" |
| **Send / Conditional edges** | ❌ `_decide_intent` 之后硬 if | 加新 intent 路径要改 4 个地方 |
| **LangGraph Studio 可视化** | ❌ | PM / 用户无法看到 agent 推理过程 |
| **跨 thread store**（长期记忆） | ⚠️ 用 `memory.py` 线程实现 | 跨会话记忆提取需手工管理 |

---

## 四、当前识别率低的 6 个根本原因

| # | 症状 | 根因 |
|---|------|------|
| **1** | "3DGS 怎么做渲染加速的？"被识别成 chitchat 而非 reading | `_decide_intent` 单次 LLM 调用、没有 chain-of-thought；置信度 < 0.45 才追问，其它全靠 LLM 直觉 |
| **2** | "帮我对比 A 和 B，顺便解释 A 的方法"被截断成 comparison | 一次输出只能一个 intent，多意图被前一个覆盖 |
| **3** | "已选中 A 和 B，怎么对比"在没选文件时被识别成 chitchat | `_resolve_papers` 失败时静默 fallback 到 chitchat，没有 fallback path 让用户重选 |
| **4** | LLM JSON 解析失败 → fallback 到启发式 → 随机 intent | `_decide_intent` 用 `re.search(r"\{[\s\S]*\}", raw)` 容错，失败时回退到 `_fallback_decision`（关键词匹配），用户无感知 |
| **5** | 同一问题上次答对了这次答错 | 没有 memory 反馈机制；用户不能纠正"你说错了" |
| **6** | 候选 > 10 篇时 LLM 一锅端，prompt 长度爆掉 | L3 粗筛和 L2 精筛没分层级，全部塞一个 prompt |

**第 6 点尤其致命**——这正是用户描述的"3 层知识框架要分阶段注入"的核心痛点。

---

## 五、优化建议（按用户的 3 层框架重新设计）

### Tier 1 — 1~2 周可落地（保留现有架构，先把识别率救活）

| # | 改动 | 文件 | 预期收益 |
|---|------|------|---------|
| **1A** | `CONTROLLER_SYSTEM_PROMPT` 加 8~10 个 few-shot 示例（含歧义 case） | `agents/main_controller.py` | 单一 LLM 调用准确率 +15~25% |
| **1B** | Prompt 加 chain-of-thought：先写 `<reasoning>` 再输出 JSON | 同上 | 复杂 case 准确率 +20% |
| **1C** | 用 `ChatOpenAI.with_structured_output(IntentDecision)` 替代 regex 解析 | `core/llm_client.py` | 解析失败率从 10% 降到 <1% |
| **1D** | 引入 **IntentMulti**：`List[IntentType]` 支持 "对比 A 和 B，解释 A" 这种多意图 | `agents/state.py` | 多意图支持 |
| **1E** | `_maybe_request_clarification` 触发条件改为：置信度 < 0.7 **OR** 多个 intent 候选 | `main_controller.py` | 减少误判 |
| **1F** | intent 错误反馈接口：用户点"答错了"→ 写 `intent_corrections` 表 → 用作下次 few-shot | 新建 + settings | 在线学习 |
| **1G** | L3 粗筛拆出独立 step（`l3_filter` 函数）：先读 KB JSON → LLM 评分 → top-K → 再决定下一步 | 新建 `agents/l3_filter.py` | prompt 长度爆问题缓解 |

### Tier 2 — 2~3 周（迁移到 LangGraph 但保留 Flask；按用户的 3 层流程重设计）

> **核心目标**：把"3 层知识 + LangGraph 循环"做出来，**不引入 WebSocket / FastAPI**。

```
StateGraph(
    nodes=[
        classify_intent,    # 1 LLM call
        l3_filter,          # 1 LLM + KB scan
        decide_next,        # 1 LLM + interrupt (可选)
        read_papers,        # Send() 并行多篇 reader_agent
        synthesize,         # 1 LLM streaming
    ],
    edges=[
        START → classify_intent,
        classify_intent → l3_filter (intents ∈ {retrieval, reading, comparison}),
        classify_intent → synthesize (intent == chitchat),
        l3_filter → decide_next,
        decide_next → read_papers [Send()] (cond=需要精读),
        decide_next → synthesize (cond=已有detail),
        decide_next → interrupt (cond=候选过多),
        read_papers → synthesize,
        synthesize → END,
    ],
)
+ SqliteSaver(thread_id=conversation_id)   # 任何 step 可重试
+ astream_events → 映射到现有 SSE 协议
```

| # | 改动 | 收益 |
|---|------|------|
| **2A** | 把 `MainController` 包成 LangGraph `StateGraph`：5 个 node + conditional edges | 路由逻辑从 1300 行 → ~400 行；可被 LangGraph Studio 可视化 |
| **2B** | `read_papers` 用 `Send()` API 并行读 N 篇（vs 当前 sequential） | 多论文任务 60s+ → 10s |
| **2C** | 接入 `SqliteSaver`（thread_id = conversation_id） | 断线 / 5xx 后可从最近 checkpoint 恢复，不重跑全流程 |
| **2D** | `interrupt()` 替代 clarification 往返 | clarification inline（state 暂停 → 用户答 → state 恢复）；省一轮 token |
| **2E** | `astream_events` 替代手写 SSE `_sse({type, data})` | SSE 事件源统一；加事件类型 = 加一个回调，不再复制 4 处 |
| **2F** | reader_agent 内部 `progress_cb` 已经在 M3.x 接通（5 处 read 调用），正好给 LangGraph 的节点 → `on_tool_end` 事件用 | 复用 |
| **2G** | 长期记忆 subgraph：`memory.py` 改造为 subgraph 节点（抽实体 + 衰减 + 合并已有），自动 checkpoint | 跨会话记忆更可靠 |

### Tier 3 — 1+ 月（完整 LangGraph + 可选 FastAPI）

| # | 改动 | 收益 |
|---|------|------|
| **3A** | 多 agent supervisor pattern：MainController = supervisor；reader / coder / retrieval = worker agents | 加新 worker = 加一个 node + edge，不改其它代码 |
| **3B** | LangGraph Studio 部署可视化 | 用户 / PM 能看到完整推理图 |
| **3C** | LangSmith 时间旅行调试 | 看任意历史 step 的 state 快照 |
| **3D** | LangGraph Memory Store + Vector Store | 长期记忆 = 原生 LangGraph 概念 |

#### 关于 FastAPI 的修订

**Tier 3 的 3D 不强制要求 FastAPI**——这是 v1 报告里写得太轻飘的地方，纠正如下：

| 维度 | Flask 现状 | FastAPI 优势 | 是否值得迁移 |
|------|-----------|-------------|------------|
| 异步流式 | Flask 2.0+ 路由默认同步，`stream_with_context` 用 generator 但 worker 线程被占住 | FastAPI 原生 async；async generator 直接 streaming | 仅当需要撑 50+ 并发才有意义 |
| WebSocket / HITL | 需 `flask-sock` 或 `flask-socketio` | FastAPI 原生 WS | 看是否真要 HITL inline |
| LangGraph Studio | 不直接支持（需要适配） | LangGraph 官方 FastAPI server | **要上 LangGraph Studio 才需要** |
| Pydantic | 需 marshmallow / 手写 | 自动 | 状态机校验用 |
| OpenAPI | 需 apispec | 自动 | 给第三方接入用 |

**结论**：
- 不上 LangGraph / Studio / WebSocket → Flask 完全够用，**不推荐迁移**
- 上 LangGraph → FastAPI 几乎是硬约束（Studio 强依赖）
- 单纯为了"撑高并发" → 横向加 gunicorn worker 就够了，不必换框架

因此 Tier 3 是否要 FastAPI，**取决于是否做 3B（LangGraph Studio）**，其它不构成迁移理由。

---

## 六、迁移路径建议（结合用户的 3 层流程）

```
Phase 1 (1 周) — Tier 1 全做
                ↓ 简单加 few-shot + chain-of-thought + structured output + L3 粗筛
                ↓ 用户立即感受到识别率提升 + prompt 不再爆

Phase 2 (2~3 周) — Tier 2 全做
                ↓ MainController 包成 LangGraph StateGraph（5 个 node + conditional edges）
                ↓ SqliteSaver 持久化
                ↓ Send() 并行读
                ↓ astream_events 替代 SSE
                ↓ interrupt() 替代 clarification 往返
                ↓ 这一步恰好就是用户的"3 层 + LangGraph"目标架构

**Phase 2 的状态机（5 节点）**：

```python
class AgentState(TypedDict):
    user_question: str
    user_id: int
    intent: IntentDecision          # 节点①
    l3_candidates: List[PaperEntry] # 节点②
    l2_dossier: List[PaperDetail]   # 节点③
    parallel_jobs: List[Send]       # 节点④ Send() fan-out
    paper_results: List[ReaderResult]  # 节点④ fan-in
    final_response: str
    memory_to_prompt: str

graph = StateGraph(AgentState)
graph.add_node("classify_intent", classify_intent_node)
graph.add_node("l3_filter",       l3_filter_node)
graph.add_node("l2_enrich",       l2_enrich_node)
graph.add_node("read_papers",     read_papers_node)  # Send() Map
graph.add_node("synthesize",      synthesize_node)

graph.add_edge(START, "classify_intent")
graph.add_conditional_edges("classify_intent", route_after_intent, {
    "chitchat":   "synthesize",
    "research":   "l3_filter",
})
graph.add_edge("l3_filter", "l2_enrich")
graph.add_conditional_edges("l2_enrich", decide_after_l2, {
    "interrupt":  END,                 # 等用户聚焦
    "enough":     "synthesize",        # L2 够用，直接汇总
    "need_l1":    "read_papers",       # 并行读 L1
})
graph.add_edge("read_papers", "synthesize")
graph.add_edge("synthesize", END)

checkpointer = SqliteSaver.from_conn_string("agent.db")
app = graph.compile(checkpointer=checkpointer)
```

每次 user 提问：
- `config={"configurable": {"thread_id": conversation_id}}`
- 失败重试只需 `app.invoke(None, config)` 从 checkpoint 恢复
- `interrupt()` 候选过多 → state 暂停 → 用户答 → state 恢复

Phase 3 (1 月+) — Tier 3
                ↓ Supervisor pattern
                ↓ 视是否需要 LangGraph Studio 决定是否换 FastAPI
                ↓ Memory Store + Vector Store
```

每阶段可独立 ship、独立测试、独立回滚。

---

## 七、立即可做的 3 个改动（如果资源紧张）

| 改动 | 工作量 | 用户可见收益 |
|------|--------|------------|
| ① Prompt 加 few-shot + CoT | 半天 | 识别率 +15~20% |
| ② `with_structured_output` | 1 天 | 解析稳定，不再随机 fallback |
| ③ L3 粗筛拆出独立 step（`l3_filter`） | 半天 | 候选太多时不再 prompt 爆；为 Phase 2 的 StateGraph 打基础 |

合计 **2 天**就能把"agent 总是无法很好识别我的意图"的问题缓解到可接受水平，且③为 Phase 2 的 LangGraph 改造铺路。

---

**我的建议**：先做 ① + ② + ③（2 天），看用户反馈；若仍不够，再上 Phase 2 的 LangGraph 改造。

需要的话可以现在开始 ① + ② + ③ 的实现。

---

## 八、多论文对比工作流设计

### 8.1 总体思路

**3 阶段渐进对比**：
1. **粗筛**（秒级）→ 拿到 5~10 篇候选
2. **建档**（10~30 秒）→ 提炼每篇方法/性能成结构化 dossier
3. **横切对比**（10~20 秒）→ LLM 找对比维度 → 写报告

每阶段都有**用户 checkpoint**（可选 interrupt），避免一次跑完发现候选不对路。

### 8.2 LangGraph 工作流图

```
START
  ↓
classify_intent ──── intent == "chitchat" ─→ synthesize → END
  ↓ paper_resolver ──── 查 L3 + 用户已选
                ↓
                interrupt("候选 OK 吗？")   ← 候选 > 6 时触发
                ↓
dossier_loader ──── 读 L2 (并行 fetch markdown)
                ↓
                是否每篇都有 L2？
                ├─ 全有 → common_axes
                └─ 有缺失 → read_papers_l1 (Send() 并行补)
                                     ↓
                              dossier_loader (回到 L2 抓)
                ↓
common_axes (LLM) ──── 从 dossier 里挑 3~5 个最有意义的对比维度
                ↓                      - 表格 vs 文字 vs 公式？
                                     - 主控动态决定
                ↓
synthesize (LLM streaming)
  ├─ overview table
  ├─ per-paper summary (point to L2)
  ├─ axes × papers 对比表
  ├─ 创新方向 (3 条)
  └─ 关键引用 (每条 claim 标 [paper_stem])
  ↓ END
```

### 8.3 各节点职责

| 节点 | 输入 | 输出 | LLM? |
|------|------|------|------|
| **classify_intent** | user_question, selected_papers | IntentDecision (intent, papers_mentioned) | ✅ controller |
| **paper_resolver** | papers_mentioned + L3 KB + selected_papers | candidates: List[PaperEntry] + score | ⚠️ LLM 仅在语义匹配 |
| **dossier_loader** | candidates | dossier: Dict[stem, PaperDossier] | ❌（文件 IO） |
| **read_papers_l1** | dossier 中缺失 L2 的 papers | 触发 reader_agent.read，生成 L2 | ❌（IO+LLM）Send() 并行 |
| **common_axes** | dossier | axes: List[CompareAxis] | ✅ controller |
| **synthesize** | dossier + axes + user_question | final_markdown | ✅ controller（流式） |

### 8.4 数据结构

```python
class PaperEntry(TypedDict):
    stem: str
    title: str
    pdf_path: str
    md_path: str           # L2 detail.md 路径
    has_l2: bool           # 是否已有 L2
    score: float           # L3 评分

class PaperDossier(TypedDict):
    stem: str
    title: str
    method_summary: str    # "用 Gaussian 表示场景 + 各向异性 splatting"
    key_claims: List[str]  # ["在1080p 下达到 60+ FPS", ...]
    baseline_comparison: str  # "相比 NeRF: 训练快 100×, 推理快 50×"
    key_figures: List[str]  # ["tab1: PSNR 26.5 vs 25.2", ...]

class CompareAxis(TypedDict):
    name: str              # "渲染速度"
    description: str       # "FPS / 训练时长 / 推理延迟"
    values: Dict[str, str] # {stem: "3DGS: 60 FPS, NeRF: 0.5 FPS"}

class AgentState(TypedDict, total=False):
    user_question: str
    user_id: int
    intent: IntentDecision
    candidates: List[PaperEntry]
    dossier: Dict[str, PaperDossier]
    axes: List[CompareAxis]
    final_markdown: str
```

### 8.5 用户 checkpoint 策略

| Trigger | Interrupt 内容 | 用户响应 |
|---------|---------------|---------|
| 候选 < 2 | 不 interrupt（"对比至少 2 篇"提示） | — |
| 候选 2~6 | 不 interrupt（直接对比） | — |
| 候选 > 6 | interrupt: "Top 10 候选已列出，请确认聚焦哪几篇" | 选中具体 stem 或说"全要" |
| L2 全缺失 | interrupt: "需要花 5~10 分钟读这 N 篇原文生成 detail md，继续吗？" | 确认 / 缩到 1~2 篇 |
| 维度生成后 | interrupt: "对比维度：渲染速度 / 内存 / 视觉质量。还要加什么吗？" | 增删维度 |

### 8.6 错误降级

- **某篇 L2 读失败** → dossier 标注 `{stem: error: "xxx"}`，synthesize 时明确说"无法对比 X"
- **某篇 read_papers 失败** → 跳过该篇，报告里说明"N 篇中 M 篇成功"
- **synthesize 失败** → 退回到"per-paper 列表 + 用户手动比较"模式

### 8.7 用户可见输出（synthesize 的最终 markdown 结构）

```markdown
# 多论文对比：A vs B vs C

> 用户问题：xxx
> 对比文献：3 篇（A1, B2, C3）

## 📊 总览

| 论文 | 核心方法 | 主要结果 | L2 详情 |
|------|---------|---------|--------|
| A1   | 方法1   | PSNR 26.5 | [查看详情](xxx_detail.md) |
| B2   | 方法 2   | PSNR 24.0 | ... |
| C3   | 方法 3   | PSNR 27.0 | ... |

## 🔍 对比维度

### 1. 渲染速度
- A1: 60 FPS [来自 A1 §4]
- B2: 0.5 FPS [来自 B2 §3.2]
- C3: 30 FPS [来自 C3 §5]
- **结论**: A1 显著领先

### 2. ...

## 💡 创新方向（3 条）
1. ...
2. ...

## 📚 引文说明
- [A1] "..." — A1 §X.Y
- [B2] "..." — B2 §X.Y
```

每条 claim 都能追溯到具体论文 + 章节 → 用户可点 L2 链接看全文。

### 8.8 与现有代码的映射

| 当前实现 | LangGraph 节点 | 重构难度 |
|----------|---------------|----------|
| `MainController._decide_intent` | classify_intent | 低（包成 node） |
| `MainController._resolve_papers` | paper_resolver | 低 |
| `PlanExecutor.stream_execute_comparison_plan` | dossier_loader + common_axes + synthesize | **中**（重写） |
| reader_agent.read | read_papers_l1（Send()） | 低 |
| SSE delta/yield | astream_events → map | 中 |

### 8.9 推荐实施路径

```
Phase A (1 周) — 把 execute_comparison_plan 重写为 LangGraph subgraph
   ↓ 不动前端，只换后端
   ↓ 文件 IO / Send() / interrupt 都能跑通

Phase B (1 周) — dossier 结构化抽取（reader_agent 输出加 structured output）
   ↓ 现有 reader_agent 输出纯 Markdown → 加 JSON 抽取

Phase C (1 周) — common_axes 节点 + synthesize 写报告
   ↓ 新增维度选择 prompt
   ↓ synthesize 流式输出统一 SSE 协议
```

Phase A 完成后用户立即能感受到"对比报告"质量提升。

要开始 Phase A 吗？或者先调整这个工作流的某个环节？