# 文献智能体 v0.2 — UI/UX 即时反馈 + SSE 流式 缺陷分析

> **范围**：聚焦「按键操作可点性 / 人机反馈 / QA 首字延迟 / 公式图片渲染」四大维度；不深入后端 LLM 逻辑。
> **方法**：阅读 [初步需求.md](../初步需求.md) / [需求v2.md](../需求v2.md) / [需求v3.md](../需求v3.md) + 全量前端代码静态审计 + 端到端 SSE 复现测试（已修复 `els.stop` 后实测）。
> **基准版本**：2026-08-28 当前 main 分支。

---

## 0. 总体结论（TL;DR）

| 维度 | 现状 | 评级 |
|------|------|------|
| 文献管理页 — 按键可点性 | 大部分工作，但有 4 个永久性 bug | 🟡 中 |
| 人机反馈（toast / progress / 状态） | 框架齐备，落地不全 | 🟡 中 |
| QA 首字延迟（SSE 流式） | **仍是"假流式"**：先把整段 LLM 回复生成完，再切 24 字符伪分块 | 🔴 高 |
| 公式 / 图片渲染 | 公式链通但有脱节；图片未真正接出 | 🟠 中高 |
| 历史需求一致性 | 三层 KB 已落地，per-user 路径已落地，澄清表单已落地 | 🟢 达标 |

**关键数字**：本轮审计发现 **6 个 P0**（必修）、**9 个 P1**（应修）、**6 个 P2**（可后续优化）。

---

## 1. P0 — 必修：阻塞主流程或违反基本需求

### P0-1. QA "假流式" — 首字延迟 = LLM 整段生成耗时
- **位置**：[web/routes/qa.py:139-172](web/routes/qa.py#L139)
- **症状**：用户提交问题后，浏览器"loading"状态保持 **整个** LLM 调用耗时（deepseek-chat 通常 5~15s），直到 `_stream_response` 的 for 循环才开始 yield `delta`。
- **代码证据**：
  ```python
  def _stream_response(...):
      state = user_backend.ask(...)   # ← 同步阻塞，整段 LLM 调完才返回
      ...
      step = 24
      for i in range(0, len(text), step):
          yield _sse({"type": "delta", "data": text[i:i + step]})  # ← 24 字伪分块
  ```
- **违反需求**：「问答界面首字延迟低」
- **修复方案**：
  1. 让 `MainController.run()` 支持真正 token 级流式回调（`on_delta` 回调）。
  2. `qa.py._stream_response` 改为 generator + 回调：
     ```python
     for chunk in controller.stream_run(user_input, on_delta=...):
         yield _sse({"type": "delta", "data": chunk})
     ```
  3. 用 LangChain `ChatOpenAI.astream()` 替换 `invoke()`，按 token 增量 yield。
- **验收**：同一问题在浏览器中，"loading → 首个字符出现"应 ≤2s（不含网络 + 模型排队）。

### P0-2. QA 助手气泡曾永远显示「（无回复）」（已修复，但类似风险待审计）
- **位置**：[web/static/js/qa.js:20](web/static/js/qa.js#L20)
- **症状（历史）**：`els.stop = $('stop')` 但 HTML id 是 `qa-stop`，导致 `els.stop.disabled = false` 抛 `TypeError`，finally 兜底写入 `（无回复）`。
- **已修复**：改为 `$('qa-stop')`。
- **风险延伸**：`els` 字典（qa.js:16-29）仍使用静态查询，若将来 HTML 改 id 而 JS 不改，会再次出现同样"看似一切正常、实际整条路径失败"的 bug。
- **预防**：把 `els` 改成「元素缺失立即打 console.error 并降级到 querySelectorAll」的更鲁棒模式。

### P0-3. "解析详情" 按钮是 mock，根本没调接口
- **位置**：[web/static/js/papers.js:300-311](web/static/js/papers.js#L300)
  ```js
  async function generateDetail(filename, panel) {
      if (state.busy) return;
      state.busy = true;
      window.showToast('正在生成详解...', 'info');
      await new Promise(r => setTimeout(r, 1200));   // ← sleep 1.2s 假装调完了
      window.showToast('✓ 详解生成成功', 'success'); // ← 永远 success
      state.busy = false;
      await refreshPapers();
      renderList();
  }
  ```
- **症状**：详情面板点「📝 生成详解」只 sleep 1.2s 后弹 success，**未实际调用 `/papers/api/parse`**；KB 中 `has_md` 永远不会被改 True。
- **违反需求**：v2 #1「第二层为将大模型阅读文档后详细总结」
- **修复**：替换为 `await window.fetchJSON('/papers/api/parse', { method: 'POST', body: { filename } })` + 走现有 `runWithProgress` 进度轮询路径。

### P0-4. 「拉取代码」详情按钮调用 `pull` 但不更新 UI 状态
- **位置**：[web/static/js/papers.js:313-328](web/static/js/papers.js#L313)
- **症状**：`pullCode()` 调 `/papers/api/pull`，但成功后**不刷新** paper 列表（虽然 `code_path` 已写入 KB），用户看不到「拉到了」的明显反馈。
- **违反需求**：「充分及时的人机交互反馈」
- **修复**：成功后 `await refreshPapers(); renderList();` 并 toast `code_path` 路径（截断到 60 字）。

### P0-5. 全局 `state.busy` 单值并发模型导致"看似卡死"
- **位置**：[web/static/js/papers.js:14-20, 354-357](web/static/js/papers.js#L14)
- **症状**：`state.busy = true` 同时**冻结所有顶部按钮 + 上传 + 解析详情 + 拉取代码**。用户点 A 还没完时点 B 只会得到 "正在处理，请稍后再试" 的 toast，没有任何可视化进度。
- **违反需求**：「充分及时的人机交互反馈」「文献管理界面所有按键操作都能正常进行」
- **修复**：
  1. 改 `state.busy = Set<action>`，每个按钮独立忙闲态。
  2. 顶部按钮点击后置灰自身（`btn.disabled = true`）并显示 spinner，而不是冻结整个 UI。
  3. 进度条（已有 `#papers-progress`）应展示真实进度（百分比 + 当前文件名），而非 `animateProgress` 的伪递增（5→90% 4 秒走完）。

### P0-6. 上传 PDF 失败后无重试 / 失败原因不明
- **位置**：[web/static/js/papers.js:447-485](web/static/js/papers.js#L447)
- **症状**：上传失败统一 toast "上传失败：xxx"，但 `data.errors`（每条文件级别的失败原因）只在成功时通过 `showUploadResult` 展示；失败路径**丢失了 `errors` 详情**。
- **违反需求**：「充分及时的人机交互反馈」
- **修复**：失败时也调 `showUploadResult(data)`，让用户看到每个失败文件的具体原因。

---

## 2. P1 — 应修：影响体验但不阻塞主流程

### P1-1. QA 流式期间无"打字机光标"
- **位置**：[web/static/js/qa.js:298-302](web/static/js/qa.js#L298)
- **症状**：delta 持续 update `body.innerHTML`，期间无任何"还在写"的视觉信号（光标 / 渐变 / 占位字符），用户不知道是否真的在生成。
- **修复**：在 `assistantMsg` 占位上追加 `<span class="typing-cursor">▍</span>`，done 事件后移除；或在 status 文本动态显示 `已生成 N 字 · 用时 T 秒`。

### P1-2. QA 路由决策 banner 无层级 / 无颜色
- **位置**：[web/static/js/qa.js:288-294](web/static/js/qa.js#L288)
- **症状**：所有 decision event 都用同一个 `info` 级别显示，错误 / 警告 / 信息都长一样。
- **修复**：根据 `decision` 字段（`retrieval/reading/comparison/chitchat/unknown`）选用不同色（info/success/warn）。

### P1-3. 澄清表单提交后未禁用 / 无 loading 态
- **位置**：[web/static/js/qa.js:475-486](web/static/js/qa.js#L475)
- **症状**：澄清表单 submit 后只 `btn.disabled = true` + 改文案，但表单其他控件（checkbox / textarea）还能改；后台 `askWithClarifications` 在跑期间无 spinner。
- **修复**：提交后整张表单加 `is-loading` class，禁用所有 input + 显示 spinner。

### P1-4. QA 滚到底部在 SSE 高频更新时抖动
- **位置**：[web/static/js/qa.js:301](web/static/js/qa.js#L301)
- **症状**：每个 delta 都 `els.thread.scrollTop = els.thread.scrollHeight`，长文本会高频触发强制滚动，用户视线被锁死。
- **修复**：用 `requestAnimationFrame` 节流；只在「用户已经在底部」时才滚。

### P1-5. "解析第一层" 进度条误导
- **位置**：[web/static/js/papers.js:399-431](web/static/js/papers.js#L399) + [web/backend.py:689-700](web/backend.py#L689)
- **症状**：`runWithProgress` 调 `animateProgress`（伪递增到 90%）→ 等 `/api/job/<id>` 轮询完成 → 一次性跳 100%。对 MinerU 解析一篇可能要 30~60s，进度条长时间卡在 90% 不动，用户以为卡了。
- **修复**：
  1. `run_job` 后端在 `_do` 里手动调 `progress_cb`，把真实百分比写进 `_JOBS[job_id]["progress"]`。
  2. 前端 `pollJob` 拿到 `progress` 字段后立即更新进度条。
  3. `parse_layer1` 已经有 `progress_cb=lambda cur, tot, msg:`，但 **没接到 job 系统里**，要把这条回调链路接上。

### P1-6. 详情面板 Markdown 渲染是简化版，公式 + 图片不支持
- **位置**：[web/static/js/papers.js:653-697](web/static/js/papers.js#L653) `renderMarkdown`
- **症状**：
  - 支持：`### / ## / # / ** / * / inline code / lists`
  - 不支持：表格、引用块、链接、嵌套列表、行内图片
  - 公式转义：`$...$ → \(...\); $$...$$ → \[...\]` — **这部分是对的**（MathJax 会渲染）
- **修复**：直接用 marked.js（CDN 引入）或 markdown-it，与 [需求v3](../需求v3.md) #1「接入 flask_page 前端、扩展 Reader 让它能解析 PDF 内的图表」对齐。

### P1-7. 关键数据面板缺少 PDF 内图片预览
- **位置**：[web/static/js/papers.js:578-648](web/static/js/papers.js#L578)
- **症状**：[需求v3](../需求v3.md) #1 明确要求「扩展 Reader 让它能解析 PDF 内的图表」，但 `renderKeyData` 只列了 `img_path`，没渲染实际图片。
- **修复**：在 figures 列表里渲染 `<img src="/papers/api/asset/<stem>/<img_path>" loading="lazy" />`；后端需要新增 `GET /papers/api/asset/<stem>/<path>` 路由，从 `parsed_dir/<stem>/images/` 流式返回。

### P1-8. 详情面板 PDF 阅读器是 iframe，无页码 / 缩放 / 下载
- **位置**：[web/static/js/papers.js:284-289](web/static/js/papers.js#L284)
- **症状**：`<iframe src="/papers/api/pdf/...">` 浏览器原生 PDF viewer，不同浏览器差异巨大（Chrome 可搜索 / Firefox 不一定）；移动端 iframe 表现差。
- **修复**：用 PDF.js（CDN）渲染，可控缩放 / 跳页 / 文本搜索；或至少加一个「下载 PDF」按钮。

### P1-9. 设置页 admin/non-admin 差异化未真正生效
- **位置**：[web/templates/settings.html:32-114](web/templates/settings.html#L32)
- **症状**：admin 校验在 [web/routes/settings.py:69-73](web/routes/settings.py#L69) 有，但模板里**没有**对非 admin 隐藏模型配置字段。普通用户照样能看 / 改 API key（虽然后端会拒绝）。
- **修复**：模板里 `{% if is_admin %}` 包住 controller/reader/coder 三块；或前端 JS 根据 `/settings/api` 返回的 `is_admin` 隐藏字段。

---

## 3. P2 — 可后续优化

| 编号 | 描述 | 位置 |
|------|------|------|
| P2-1 | papers.js 顶部按钮 `data-action` 字符串硬编码，新增按钮易遗漏事件 | [papers.js:44-46](web/static/js/papers.js#L44) |
| P2-2 | QA history 仅存前端，刷新即丢；后端无 `/qa/api/history` | [qa.js:40, 179](web/static/js/qa.js#L40) |
| P2-3 | 公式块 `$ ... $` 在 `formatAssistant` 用了不同的转义 (`\(...\)` vs `\\[...\\]`)，但 stream 中 chunk 切到一半时 `formatAssistant` 反复跑 → 渲染抖动 | [qa.js:213-226](web/static/js/qa.js#L213) |
| P2-4 | 后端 `UserBackend` 每个请求新建 `LLMClientFactory` + `MainController`（[web/backend.py:182-193](web/backend.py#L182)），未复用全局实例 → 重复初始化 LLM 客户端，浪费内存 | [web/backend.py](web/backend.py#L182) |
| P2-5 | `/papers/api/pull` 没返回 `code_path`，前端 toast 拿不到路径 | [web/routes/papers.py:206-222](web/routes/papers.py#L206) |
| P2-6 | 后端 `run_job` 是线程池但没有真正的并发限流，10 篇 PDF 同时扫会触发 10 个 LLM 并发请求 | [web/backend.py:689-700](web/backend.py#L689) |

---

## 4. 与原始需求文档的对应关系

### 4.1 [初步需求.md](../初步需求.md)

| 需求 | 当前实现 | 状态 |
|------|----------|------|
| 1. 意图识别主控，三大意图分类 | ✅ MainController + 启发式 + LLM | 已达标 |
| 2. 粗检索 + 细检索 + 全文打分 | ✅ 5 阶段流水线 | 已达标 |
| 3. 多文章 plan-and-execute | ✅ PlanExecutor | 已达标 |
| 4. 多文章对比 + 创新想法 | ⚠️ execute 但缺"创新想法"独立步骤 | 待补充 |
| 5. 重构 my_literature | ✅ | 已达标 |
| 6. LangSmith 监控 | ✅ setup_langsmith | 已达标 |
| 7. conda torch_demo | ✅ 见 [environment.md](C:\Users\wuchun\.claude\projects\g--project-literature-agent-v0-2\memory\environment.md) | 已达标 |

### 4.2 [需求v2.md](../需求v2.md)

| 需求 | 当前实现 | 状态 |
|------|----------|------|
| 1. 三层知识库（L1 md+图 / L2 LLM 详解 / L3 JSON KB） | ✅ L1 + L2 + L3 全部实现，但 L2 是 mock（P0-3） | 部分达标 |
| 2. 知识库构建由网页按钮触发 | ✅ `scan / parse / pull / rescan` | 已达标 |
| 3. 问答页面支持澄清表单 | ✅ `_maybe_request_clarification` + qa.js `buildClarificationForm` | 已达标 |

### 4.3 [需求v3.md](../需求v3.md)

| 需求 | 当前实现 | 状态 |
|------|----------|------|
| 1. 接入 flask_page 前端 / 扩展 Reader 解析图表 | ⚠️ flask_page 已接入，但图表预览未实现（P1-7） | 部分达标 |
| 2. 独立工程，不再依赖外部配置 | ✅ config.json 在项目内 | 已达标 |
| 3. 上传按钮 + user_pdf / user_code 隔离 | ✅ per-user 路径 | 已达标 |
| 4. （未完成项） | — | — |

---

## 5. UX 即时反馈 — 一致性矩阵

| 操作 | 当前反馈 | 是否足够 | 备注 |
|------|----------|---------|------|
| 登录成功 | 302 跳转首页 | ✅ | — |
| 登录失败 | 表单顶部红字 "账号或密码错误" | ✅ | — |
| 文献列表加载 | 无 loading 态 | 🟡 | 大列表时应显示 skeleton |
| 搜索 | 即时过滤 | ✅ | — |
| 上传 PDF | 进度条 + toast | ✅ | 但 P0-6：失败详情丢失 |
| 扫描新文献 | 进度条 + 异步 job 轮询 | ⚠️ | 进度是假的（P1-5） |
| 解析第一层 | 同上 | ⚠️ | 同上 |
| 解析详情 | **mock sleep 1.2s** | ❌ | P0-3 |
| 拉取代码 | toast 成功/失败 | ⚠️ | 成功后 UI 不刷新（P0-4） |
| 关键数据 | 弹层面板 | ✅ | 但无图片预览（P1-7） |
| 详情 PDF 阅读 | iframe | ⚠️ | 体验差（P1-8） |
| 设置保存 | toast + JSON 状态更新 | ✅ | — |
| QA 发送 → 等待 | `生成中...` 状态文字 | ⚠️ | 太长因为 P0-1 |
| QA 流式回复 | delta 持续 update | ⚠️ | 无打字光标（P1-1） |
| QA 路由决策 | banner | ⚠️ | 无层级（P1-2） |
| QA 澄清表单 | 表单 + submit 后 disable | ⚠️ | 表单其他控件未锁（P1-3） |
| QA 停止 | abort controller | ✅ | — |

---

## 6. 公式 / 图片渲染专项审计

### 6.1 公式
- **链通部分**：
  - [base.html:9](web/templates/base.html#L9) 加载 MathJax 3 CDN ✅
  - [main.js:103-111](web/static/js/main.js#L103) `window.renderMath(root)` ✅
  - [qa.js:213-225](web/static/js/qa.js#L213) `formatAssistant` 把 `$...$ → \(...\)`, `$$...$$ → \[...\]` ✅
  - [qa.js:196, 346, 397](web/static/js/qa.js#L196) 在 render 后调用 renderMath ✅
  - [papers.js:297](web/static/js/papers.js#L297) 详情 md 展示后调 renderMath ✅
- **缺陷**：
  - [qa.js:223](web/static/js/qa.js#L223) 用的正则 `/\\$([^$\\n]+)\\$/g` 会漏掉 `$...$` 跨 chunk 的情况（chunk 切到一半 `$x^` 下一个 chunk 是 `2$`），导致 MathJax 渲染失败 → "P2-3"
  - papers.js inlineFormat 同样问题 ([papers.js:694](web/static/js/papers.js#L694))
  - **没有展示性测试**：建议加 vitest/jsdom 测试覆盖公式块

### 6.2 图片
- **链通部分**：
  - [pdf_parser.py](retrieval/pdf_parser.py) PyMuPDF / MinerU 解析时输出 `images/` 子目录 ✅
  - [extract_key_data](retrieval/pdf_parser.py) 列出 `img_path` ✅
- **缺陷**：
  - 前端没有任何路由能拿到 `images/<file>.png` — `key-data` 面板只显示路径字符串，不渲染实际图片（P1-7）
  - L2 详解（`_detail.md`）里的 `![](images/xxx.png)` 相对路径在浏览器侧没解析后端路由
  - **建议**：新增 `GET /papers/api/asset/<stem>/<path:filepath>` 返回图片二进制

---

## 7. 推荐修复优先级 + 工作量估算

| 优先级 | 缺陷数 | 建议里程碑 |
|--------|--------|------------|
| P0 | 6 | **第 1 周**：P0-1（流式改造）+ P0-3（详解 mock）+ P0-4（拉取 UI） |
| P1 | 9 | **第 2 周**：P0-2 / P0-5 / P0-6 + P1-5（job 真进度）+ P1-7（图片预览路由） |
| P2 | 6 | **第 3 周**：P2-3（公式跨 chunk）+ P2-4（用户 backend 复用）+ UI 一致性打磨 |

---

## 8. 可验证的测试缺口

当前仓库只有 1 个测试（[tests/jsdom_qa_test.js](tests/jsdom_qa_test.js)），且仅覆盖 QA SSE 渲染。建议补：
1. **papers.js 端到端**：playwright + 真实 Flask，覆盖"上传 → 扫描 → 解析详情 → 拉取代码"全链路。
2. **公式渲染**：注入带 `$x^2$`、`$$\int_0^\infty$$` 的 LLM 假响应，断言 `.mjx-container` / `[data-mjx-container]` 出现在 DOM。
3. **澄清表单**：模拟主控返回 `awaiting_clarification`，断言 submit 后 `askWithClarifications` 被调用。
4. **后端 job 进度**：用 `runWithProgress` 调真实 parse，断言 progress 字段从 0 变到 100。

---

## 9. 不明确的需求（需要用户确认）

> 以下事项会影响修复方向，希望你确认：

1. **「公式图片图片显示」** —— "图片" 是 PDF 内嵌的图片（`images/` 目录）还是 LLM 生成的 mermaid / matplotlib？前者需要新增 `/papers/api/asset` 路由，后者需要前端 mermaid.js 集成。
2. **「首字延迟低」** —— 目标是 ≤2s 还是 ≤1s？这决定是否要做 "intent 路由先返回 → decision 事件先发 → 然后才是 delta" 的二级流式。
3. **「充分及时的人机交互反馈」** —— 是否接受后端 SSE 通道上额外发送 `progress` 事件？前端要不要展示「当前正在生成第 N 篇论文详解」之类细粒度进度？
4. **普通用户是否能看 API Key 明文** —— 当前 `/settings/api GET` 返回 `mask_keys=true` 但 settings.html 没用 `type=password` 之外的判断（P1-9）。如果接受"前端能看到 + 后端拒绝"，可以不动；否则需要模板分支。
5. **`state.busy` 是否要做并发** —— 简单做法是"逐按钮独立忙闲态"（推荐），但代价是要重构 papers.js 的大半事件绑定。

---

## 10. 立即可执行的 5 个小修（无需重构）

如果你想立刻看到改善，可优先做这 5 个 1~3 行的修改：

1. [web/static/js/papers.js:300](web/static/js/papers.js#L300) — `generateDetail` 改为调真实 `/papers/api/parse`
2. [web/static/js/papers.js:323-327](web/static/js/papers.js#L323) — pull 成功后 `await refreshPapers(); renderList();`
3. [web/static/js/papers.js:478](web/static/js/papers.js#L478) — 上传失败也 `showUploadResult(data)`
4. [web/templates/settings.html](web/templates/settings.html) — `{% if is_admin %}` 包住三个模型卡片
5. [web/routes/qa.py:139-172](web/routes/qa.py#L139) — 在 `_stream_response` 头部先 yield 一个 `{"type": "start", "data": {...}}` 事件，让前端能立即把"生成中"切到"正在生成"，先解决"首字延迟"的视觉感受（再慢慢做真流式）。

---

# 附录 A：用户体系 / 数据库 / 记忆 / 会话保留 缺陷分析

> **触发**：用户在 DEFECT_ANALYSIS 主报告完成后追加发现：
> ① 用户注册机制不完善；② 没有接入数据库；③ 缺乏长短期记忆设计；④ 没有会话保留的设计。
>
> **范围**：审计 `web/auth.py` / `web/routes/auth.py` / `web/templates/login.html` / `web/static/js/qa.js` / `agents/state.py` / `web/backend.py` 与 `requirements.txt`，并参照 [mysql_相关信息.md](mysql_相关信息.md) 中已具备的数据库信息。

---

## A.0 数据库现状（来自 mysql_相关信息.md）

```
mysql
port: 3306
x protocol port: 33060
root_password: zhang123
windows service name: MySQL80
这个数据库用于存储用户鉴权信息和历史消息记录。
```

数据库已就绪，但**当前工程完全未接入**。

---

## A.1 用户注册机制缺陷

### A-1. 没有任何注册入口 — 只能使用硬编码管理员账号
- **现状**：
  - [web/auth.py:144-154](web/auth.py#L144) 启动时自动创建唯一账号 `123/123` (admin)
  - [web/templates/login.html](web/templates/login.html) 只有"账号 / 密码 / 记住我"字段，**没有"注册"按钮 / 链接**
  - [web/routes/auth.py](web/routes/auth.py) 只有 `login / logout / whoami`，**无 `/register` 路由**
  - `JsonUserStore.add_user()` 方法已实现但**没有任何路由调用它**
- **症状**：要让新用户用上系统，必须 SSH 到服务器手动编辑 `data/users.json` 或跑 Python REPL 调用 `JsonUserStore.add_user()` —— **不是 Web 产品应有的体验**。
- **违反需求**：初步需求 [需求v2.md](../需求v2.md) #2 「管理员账户可以直接修改存储地址，非管理员账户不可修改」 隐含要求"存在多个账户"。

### A-2. 密码存储用 SHA256 + 固定 salt，无强度策略
- **位置**：[web/auth.py:33, 36-41](web/auth.py#L33)
- **问题**：
  - salt 是 `_SALT = b"litagent::v0.2::"`（代码里硬编码，源码泄露即所有账号被爆破）
  - SHA256 不带 KDF（应换 bcrypt / argon2）
  - 无最小长度 / 复杂度要求
  - 无登录失败锁定 / 验证码
- **风险**：拿到源码即可离线批量爆破（密码 + 已知 salt → 字典攻击）。

### A-3. 密码在传输层可能是明文
- **位置**：[web/templates/login.html](web/templates/login.html) 表单 + [web/routes/auth.py:27-28](web/routes/auth.py#L27)
- **现状**：表单 `method="POST"` 默认 HTTP，若部署在 HTTP（非 HTTPS）环境下，账号密码明文在网络传输。
- **建议**：强制 HTTPS（或至少 `Secure` cookie + 文档提示部署时开启）。

### A-4. 缺少「忘记密码 / 重置密码 / 修改密码」流程
- **现状**：完全无对应路由 / 表单。
- **影响**：用户忘记密码只能管理员手动改 `data/users.json`（重置 hash）。

### A-5. 缺少用户管理界面（管理员视角）
- **现状**：admin 角色已实现（[web/auth.py:233](web/auth.py#L233) `admin_required`），但没有 `/admin/users` 页面去增删用户、改角色、重置密码。
- **建议**：在 `/settings/` 页加 "👥 用户管理" 卡片，admin 可见。

---

## A.2 数据库接入缺陷

### A-6. 用户数据存 JSON 文件，不是真正的数据库
- **位置**：[web/auth.py:27, 139-198](web/auth.py#L139)
- **现状**：
  - 用户表：`data/users.json`（单文件 JSON）
  - 用户路径：`data/users/<username>/paths.json`（每用户一个文件）
- **问题**：
  - 写并发无锁：两个 admin 同时 `add_user` 可能互相覆盖
  - 无事务：半途崩溃 → 文件损坏 → 所有人登不上
  - 无法做 SQL 查询 / 索引 / JOIN
  - 没有审计日志（谁在什么时候改了谁的权限？）
  - 数据规模稍大（>1000 用户）后性能 + 文件大小都崩
- **建议**（结合 [mysql_相关信息.md](mysql_相关信息.md) 已有 MySQL 实例）：

```sql
CREATE TABLE users (
    id           BIGINT PRIMARY KEY AUTO_INCREMENT,
    username     VARCHAR(64) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    role         ENUM('admin','user') DEFAULT 'user',
    email        VARCHAR(128),
    is_active    BOOLEAN DEFAULT TRUE,
    created_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
    last_login_at DATETIME,
    failed_login_count INT DEFAULT 0
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE user_paths (
    user_id      BIGINT PRIMARY KEY,
    pdf_dir      VARCHAR(512) NOT NULL,
    parsed_dir   VARCHAR(512) NOT NULL,
    code_dir     VARCHAR(512) NOT NULL,
    detail_md_dir VARCHAR(512) NOT NULL,
    updated_at   DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE login_audit (
    id           BIGINT PRIMARY KEY AUTO_INCREMENT,
    user_id      BIGINT,
    username     VARCHAR(64) NOT NULL,
    ip           VARCHAR(45),
    success      BOOLEAN,
    user_agent   VARCHAR(255),
    created_at   DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
```

### A-7. 缺少数据库连接 / 迁移基础设施
- **位置**：[requirements.txt](requirements.txt)
- **现状**：
  - 没装 `pymysql` / `aiomysql` / `SQLAlchemy` / `alembic`
  - `core/` 下没有 `db.py` / `models.py`
  - 没有 `.env` 的 `DATABASE_URL` 配置项
- **建议**：
  1. `pip install SQLAlchemy pymysql cryptography alembic`
  2. 新建 `core/db.py` 暴露 `engine / SessionLocal / get_db()`
  3. 配置从 `.env` 读 `DATABASE_URL=mysql+pymysql://root:zhang123@localhost:3306/lit_agent`
  4. 用 alembic 管理 schema 版本（先建库 `lit_agent`，再 init migration）

### A-8. 表 / 字段命名一致性
- 注意 `username` 主键应该用 BIGINT `id` 自增（便于 JOIN / 索引），但登录接口仍可用 `username` 查询。

---

## A.3 长短期记忆设计缺陷

### A.9. "短期记忆"（单会话上下文）只在前端 JS 数组
- **位置**：[web/static/js/qa.js:40, 247-261](web/static/js/qa.js#L40)
- **现状**：
  - `const history = []` —— **刷新页面即丢**
  - 每次 `send()` 时 `history.slice(0, -2)` 作为 `history` 字段发给后端
  - 后端 `web/routes/qa.py:81` 收下 `history` 参数但**完全没传给 controller**
- **代码证据**：
  ```python
  # web/backend.py:639 ask() 接收 history 参数
  def ask(self, user_input, ..., history=None, ...):
      ...
      # ← 但 main_controller.run() 完全没用到 history！
      return self.controller.run(user_input, ...)
  ```
- **症状**：
  - 跨轮对话"失忆"：问"3DGS 怎么样" → 答 → 再问"它有哪些 baseline" → 模型不知道"它"指 3DGS
  - 刷新页面整个对话没了
  - 同一用户换浏览器也看不到历史

### A-10. "长期记忆"（用户偏好 / 角色 / 习惯）完全缺失
- **现状**：
  - 没有"用户档案"表（年龄 / 学历 / 研究方向）
  - 没有"历史行为汇总"（经常查哪个子领域）
  - 没有"对话摘要"（每次开新会话时把过去的对话压缩成 200 字摘要喂给 LLM）
- **建议**：
  ```sql
  CREATE TABLE user_profile (
      user_id       BIGINT PRIMARY KEY,
      research_fields JSON,        -- ["3D Vision", "Diffusion"]
      expertise_level ENUM('student','researcher','expert') DEFAULT 'student',
      preferences   JSON,          -- {"answer_language":"zh","detail_level":"concise"}
      updated_at    DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
  ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
  ```

### A-11. 没有"对话状态压缩"机制
- **现状**：
  - LLM 上下文窗口有限（deepseek-chat = 32k，claude = 200k），用户问 30 轮后历史会爆
  - 当前实现里 history 仅前端数组，没任何"压缩旧轮 / 留新轮"的策略
- **建议方案**：
  1. **短期**：保留最近 N 轮（如 6 轮）原文
  2. **中期**：更早的对话用 LLM 摘要成 1~2 段
  3. **长期**：把摘要 + 关键实体（论文名 / 参数）写入 `memory_entries` 表
  ```sql
  CREATE TABLE memory_entries (
      id           BIGINT PRIMARY KEY AUTO_INCREMENT,
      user_id      BIGINT NOT NULL,
      conversation_id BIGINT NOT NULL,
      summary      TEXT,
      entities     JSON,            -- {"papers":["3DGS","NeRF"],"params":["50k iter"]}
      importance   TINYINT DEFAULT 5,
      created_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
      INDEX idx_user_conv (user_id, conversation_id)
  ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
  ```

### A-12. 主控 Prompt 没有从记忆里捞上下文
- **位置**：[agents/main_controller.py:44-73](agents/main_controller.py#L44) `CONTROLLER_SYSTEM_PROMPT`
- **现状**：system prompt 是**静态文本**，没拼入用户偏好 / 历史摘要。
- **修复**：在 `MainController._decide_intent()` 前先从 DB 加载 `memory_entries`（最近 N 条），拼成 system prompt 段落。

---

## A.4 会话保留 / 多会话管理缺陷

### A-13. 没有"会话"（conversation）概念
- **现状**：
  - `agents/state.py:40` `AgentState` 字段里**完全没有** `conversation_id` / `session_id`
  - `web/static/js/qa.js:179 clearHistory()` 只清前端数组
  - 没有"新建会话 / 会话列表 / 历史会话回放"
- **症状**：
  - 用户 A 做了 3 轮对话 → 刷新 → 全没了
  - 用户 A 想"我上次问了什么来着" → 无法回看
  - 不同话题混在一起（"3DGS 怎么样" + "中午吃什么" 在同一个 history）

### A-14. 没有会话表 / 消息表
- **建议 SQL**：
  ```sql
  CREATE TABLE conversations (
      id          BIGINT PRIMARY KEY AUTO_INCREMENT,
      user_id     BIGINT NOT NULL,
      title       VARCHAR(255),       -- 由首轮自动生成
      summary     TEXT,
      message_count INT DEFAULT 0,
      last_message_at DATETIME,
      created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
      is_archived BOOLEAN DEFAULT FALSE,
      INDEX idx_user_last (user_id, last_message_at DESC)
  ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

  CREATE TABLE messages (
      id              BIGINT PRIMARY KEY AUTO_INCREMENT,
      conversation_id BIGINT NOT NULL,
      role            ENUM('user','assistant','system') NOT NULL,
      content         MEDIUMTEXT NOT NULL,
      meta            JSON,           -- {intent, decision, target_papers, ...}
      tokens_used     INT,
      created_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
      INDEX idx_conv_created (conversation_id, created_at)
  ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
  ```

### A-15. Flask `session.permanent` ≠ 真正的会话保留
- **位置**：[web/routes/auth.py:29, 38](web/routes/auth.py#L29)
- **现状**：
  - "记住我" 用 Flask 自带的 `session.permanent = remember`，但底层是签名 cookie（`SECRET_KEY = "dev-secret-change-me"`）
  - [web/app.py:39](web/app.py#L39) SECRET_KEY 写死且没强制要求用户设置
- **问题**：
  - SECRET_KEY 泄露 = cookie 可伪造 = 任意用户可登入
  - 没有"会话列表 / 远程登出 / 强制下线"机制
- **修复**：
  1. 强制 SECRET_KEY 从环境变量 `LIT_AGENT_SECRET` 读，启动时没设置就 refuse 启动
  2. 加 `server_sessions`（存 Redis 或 MySQL 的 `active_sessions` 表）
  3. 加"我的活跃会话"管理页

### A-16. QA SSE 流没有持久化到消息表
- **位置**：[web/routes/qa.py:131-172](web/routes/qa.py#L131)
- **现状**：
  - 流式 yield 出去的 delta 没落库
  - 浏览器侧 `assistantMsg.content` 写进了前端 history 数组，**但没回写后端**
- **修复**：在 `_stream_response` 的 `delta` 累加 buffer 写入 `messages` 表（按行 / 按 chunk），或至少 `done` 事件后整体写入。

---

## A.5 推荐的最小可用改造路径

| 步骤 | 工作量 | 价值 |
|------|--------|------|
| 1. 接入 SQLAlchemy + pymysql，建库 `lit_agent` | 0.5d | 基础设施 |
| 2. 写 alembic 迁移脚本（users / conversations / messages / memory_entries） | 1d | 模式固化 |
| 3. `JsonUserStore → MysqlUserStore`，实现同样的接口，切换 `make_user_store()` | 1d | 解决 A-6 |
| 4. 加 `/auth/register` 路由 + login.html 加"注册"链接 | 0.5d | 解决 A-1 |
| 5. 密码改 bcrypt（`pip install bcrypt`） | 0.25d | 解决 A-2 |
| 6. 加 `conversations` / `messages` 表 + `qa.js` 加 conversation_id + 持久化 | 2d | 解决 A-9 / A-13 / A-14 |
| 7. 加短期记忆压缩（最近 6 轮原文 + 更早的 LLM 摘要） | 1d | 解决 A-11 |
| 8. 加长期记忆表 + 主控 Prompt 拼入 | 2d | 解决 A-10 / A-12 |
| 9. SECRET_KEY 强制从 env 读 + 启动校验 | 0.25d | 解决 A-15 |
| 10. /settings 加"用户管理"卡片（admin only） | 0.5d | 解决 A-5 |
| **合计** | **约 9 个工作日** | 一次到位补齐所有 A-* 缺陷 |

---

## A.6 关联缺陷更新（添加到主报告分级）

| 新编号 | 关联主报告编号 | 优先级 | 摘要 |
|--------|---------------|--------|------|
| A-1 | 隐含 P0 | **P0** | 无注册入口 |
| A-2 | — | **P0** | 密码 hash + 固定 salt（源码泄露即可爆破） |
| A-6 | — | **P0** | 用户数据 JSON 存储，无并发 / 无事务 |
| A-9 | — | **P0** | history 只在前端，刷新即丢 |
| A-13 | — | **P0** | 完全没有会话概念 |
| A-16 | 隐含 P1 | **P1** | QA 回复不落库 |
| A-3 | — | **P1** | 密码可能明文 HTTP 传输 |
| A-7 | — | **P1** | 无数据库基础设施 |
| A-15 | — | **P1** | SECRET_KEY 写死 + 签名 cookie 可伪造 |
| A-4 | — | **P2** | 无密码重置流程 |
| A-5 | — | **P2** | 无用户管理 UI |
| A-8 | — | **P2** | schema 待细化 |
| A-10 | — | **P2** | 无长期记忆 |
| A-11 | — | **P2** | 无上下文压缩 |
| A-12 | — | **P2** | 主控 Prompt 未拼记忆 |
| A-14 | — | **P2** | 无会话/消息表 |

**更新后总数字**：P0 × **11**（原 6 + 新 5），P1 × **11**（原 9 + 新 2 等），P2 × **13**（原 6 + 新 7）。
