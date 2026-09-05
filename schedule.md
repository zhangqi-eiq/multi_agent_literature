# 文献智能体改造执行计划（细化版 v3）

> 目标：把 `G:\ai_proj\qdrant\agent_graph` 的 LangGraph agent **复制**进本工程，替换失败的旧后端；
> QA 页改悬浮式对话；文献页接真实入库流水线并做管理员/普通用户分权；本工程**独立可部署**。
>
> 2026-09-03 制定 · 测试环境 conda `torch_demo`（`D:\soft\conda_env\torch_demo\python.exe`）

**版本变更**
- v2（2026-09-03）：新增 Phase 0（密钥外置 + git 初始化）、Phase 5（文献页流水线 + 分权）、
  Phase 6（dashboard/settings 参数适配）；补齐三处安全缺陷与两处流水线阻塞点。
- v3（2026-09-03）：4 项待确认已锁 / Git LFS 流程落进 Phase 0.7 / 新增 Phase 8 多租户前置
  接缝（用户上传 + 管理员维护 L2）。

---

## 0. 已验证现状（实测，非推测）

### 0.1 服务依赖（均在线）

| 服务 | 端口 | 状态 | 备注 |
|---|---|---|---|
| Qdrant | 6333 | ✅ | 需 `api-key` 头，密钥在 `qdrant/qdrant_api_key.txt` |
| Ollama | 11434 | ✅ | `qwen3:14b-32k`（离线批处理 / KG 抽取用） |
| MySQL | 3306 | ✅ | `conversations` / `messages` / `user_profiles` / `memory_entries` 可用 |

### 0.2 agent_graph 实测表现

```python
GRAPH.stream({"messages": [HumanMessage(content=q)]},
             config={"configurable": {"thread_id": tid}},
             stream_mode=["values", "messages"])   # 双模式：整状态 + token 增量
```

| 指标 | 实测 |
|---|---|
| 模块导入 | **17.3s** |
| bge-m3 首载 | **14.3s / ~2.3GB 显存 / cuda** |
| 路由 A（layer3 元数据） | **12s** |
| 路由 B（混合 RAG） | **49s**，检索+HyDE+回答质量正常 |
| token 级流式 | ✅ 单轮 **647** 增量块 |
| Qdrant 宕机时 | ⚠️ 工具报错但 agent 继续硬答，**141s** 且内容不可信 |

### 0.3 知识库：**5 篇**

| paper_id | 标题 | Qdrant collection |
|---|---|---|
| `contextgs` | ContextGS: Compact 3DGS with Anchor Level Context Model | `agent_graph_contextgs` |
| `3d-hgs` | 3D-HGS: 3D Half-Gaussian Splatting | `agent_graph_3d-hgs` |
| `diff-gs` | L3DG: Latent 3D Gaussian Diffusion | `agent_graph_diff-gs` |
| `dogaussian` | DOGS: Distributed-Oriented Gaussian Splatting | `agent_graph_dogaussian` |
| `depth_any_v2` | Depth Anything V2 | `agent_graph_depth_any_v2` |

KG 三件套：`agent_graph_kg_entity` / `agent_graph_kg_relation` / `agent_graph_community`

> ⚠️ `3d-hgs` 的 layer3 只有 7 个字段（缺「论文主要方法」「性能指标总结」「细分领域」），
> 是后期增量入库的。问这几项会答不全 → Phase 6.9 补抽。

### 0.4 ACL 可行性（已查 Qdrant 真实 payload）

| collection | payload 关键字段 | 能否按论文过滤 |
|---|---|---|
| `agent_graph_<paper_id>`（每篇独立） | `type, text, chunk_id, heading, image_refs, paper_id` | ✅ 天然隔离，只需 collection 名把关 |
| `agent_graph_kg_entity` | `id, name, type, description, source_chunks, **paper_ids**, frequency` | ✅ `MatchAny` 过滤 |
| `agent_graph_community` | `id, level, entity_ids, size, summary` | ❌ **无 paper 归属** |

> **社区无法直接按论文过滤。** 但普通用户只能看 1 篇，跨文献聚合对他本就无意义
> → **非 admin 直接禁用 `search_graphrag`**，既安全又符合语义，无需二次查表。

### 0.5 集成缝（改动量比预期小得多）

前端**已有完整可用的 SSE 流式对话管线**，无需重写：`#qa-thread` 渲染、
`formatAssistant()`（markdown + KaTeX）、`readSse()`、`AbortController` 停止、
`smartScrollToBottom()`、打字光标、跳到底部按钮、会话侧栏 + MySQL 持久化。

**后端唯一要换的**：[web/routes/qa.py:340-357](web/routes/qa.py#L340-L357) 里
`_runner()` 调的 `user_backend.controller.stream_run(...)`。

SSE 协议保持不变，前端零改动即可复用：
```
start → decision → (target) → (plan) → (retrieval_results) → tool* → delta* → (clarification) → error? → done
```

### 0.6 可复用的异步任务系统

`run_job(name, fn, *, supports_progress=False)` @ [web/backend.py:701-735](web/backend.py#L701-L735)
- 模块级 `_JOBS` dict + `threading.Lock`，`threading.Thread(daemon=True)`
- 任务态：`{id, name, status: running|done|failed, progress, message, result, error, started_at, updated_at}`
- 前端轮询 `GET /papers/api/job/<id>`，间隔 800ms
- **纯内存，重启即丢**

### 0.7 已知缺陷清单（本次全部处理）

| # | 缺陷 | 位置 | 处理阶段 |
|---|---|---|---|
| **S1** | **config.json 内有 3 个真实付费密钥**（DeepSeek 35 字符 / 火山 46 / MiniMax 125），即将进版本库 | `config.json` | **Phase 0** |
| **S2** | **任何登录用户可读明文密钥**：`GET /settings/api` 仅 `@login_required`，`_config_to_dict()` 返回原始 `api_key`，`mask_keys: True` 是假的 | [settings.py:59-71](web/routes/settings.py#L59-L71), [289-314](web/routes/settings.py#L289-L314) | **Phase 3** |
| **S3** | **密钥渲染进所有人的页面**：`config_json` 被塞进 `<pre id="config-json">`，而该块在 `{% if is_admin %}` 之外 | [settings.html:195-206](web/templates/settings.html#L195-L206) | **Phase 3** |
| D1 | `ROUTE: B \| 理由 \| paper_id` 行泄漏进用户可见回答，实测重复 2 次 | controller prompt | Phase 2 |
| D2 | 代码阅读（Route D）未就绪：无 coder 节点、无源码工具、`CODER_PROMPT` 未被引用 | `graph.py` | Phase 7 |
| D3 | `config.json` / `knowledge_base.json` 里是 `G:\project\...` 死路径 | 本工程 | Phase 6 |
| D4 | Qdrant 宕机时工具报错却继续硬答 | 桥接层 | Phase 2 |
| **D5** | **前端 `pollJob` 5 分钟超时**，但含 KG 的入库要 30+ 分钟 → UI 必然显示失败 | [papers.js:641-654](web/static/js/papers.js#L641-L654) | **Phase 5** |
| **D6** | `pdf_text_image_index.py:53` 写死 `G:/project/mineru`（无 env 兜底，且该路径不存在） | qdrant 根模块 | Phase 1 |
| D7 | 文献页 8 个写操作端点全是 `@login_required`，普通用户可上传/解析/扫描 | `papers.py` | Phase 5 |
| D8 | `POST /settings/api` 非 admin 也能改 `papers_dir/output_dir/code_dir` | [settings.py:80-98](web/routes/settings.py#L80-L98) | Phase 3 |
| D9 | 本工程**不是 git 仓库**（无 `.git`、无 `.gitignore`） | — | Phase 0 |

### 0.8 torch_demo 环境

```
Python 3.12.5        langgraph 1.1.6          langchain 1.2.15      langchain-core 1.6.1
flask 3.1.2          langchain-openai 1.1.12  langgraph-checkpoint-sqlite 3.1.1
qdrant-client 1.19.0 pydantic 2.11.7          sentence-transformers 5.4.1
rank-bm25 0.2.2      python-dotenv 1.2.2      tiktoken ✓   sse-starlette 3.4.1
fastapi 0.141.1      uvicorn 0.37.0           (后两者本方案不用，走 Flask)
```
缺失不影响：`flask-cors`（同源）、`langchain-ollama`（走 ChatOpenAI 兼容）、`FlagEmbedding`（走 transformers）
**Phase 1 需实测确认**：`jieba`（bm25_index 依赖）、`langchain_text_splitters`（text_chunker）、`colorama`、`pymupdf`

---

## 1. 目标架构

### 1.1 目录布局

```
literature_agent_v0.2/
├── agent_core/                    ← 【新】复制自 qdrant，扁平布局
│   ├── graph.py  state.py  tools.py  router.py
│   ├── llm_factory.py  config_loader.py  system_prompts.py  context_compressor.py
│   ├── ingest.py  incremental_ingest.py  build_graphrag.py  build_layer3.py
│   ├── pdf_text_index.py  pdf_text_image_index.py  bm25_index.py     ← qdrant 根
│   ├── query_rewriter.py  text_chunker.py  text_reranker.py          ← qdrant 根
│   ├── pdf_to_md_v2.py                                               ← G:\ai_proj\mineru
│   ├── layer3/  graphrag/
│   ├── acl.py                     ← 【新】论文可见性
│   ├── bridge.py                  ← 【新】GRAPH → SSE 事件适配
│   ├── ingest_service.py          ← 【新】入库流水线包装（两段式 + 进度）
│   └── config.json
├── agent_data/                    ← 【新】运行期数据
│   ├── layer3_index.json          (5 篇)
│   ├── layer2_cache/              (kg_extractions.json + code/)
│   ├── pdf_assets/                (5 篇 full.md + images/，10MB)
│   ├── paper_acl.json             ← 【新】账号→可见论文
│   └── checkpoints.db             (LangGraph checkpoint)
├── shared_pdf/                    ← 【新】5 篇源 PDF（85MB，LFS）
├── web/                           ← 现有前端
│   └── routes/qa.py  papers.py  settings.py  dashboard.py   ← 改
├── agents/  workflow/  retrieval/ ← 旧后端，摘除调用不删文件
├── .gitignore                     ← 【新】
└── DEPLOY.md                      ← 【新】
```

**为什么扁平 `agent_core/`（关键决策）**

1. agent_graph 全是**扁平绝对导入**（`from state import AgentState`），放子包会全挂。
   扁平 + `sys.path.insert(agent_core)` → **零导入改写**，风险最低。
2. 存在**反向依赖**：qdrant 根的 `query_rewriter.py` / `text_reranker.py` 反过来
   `import llm_factory`（agent_graph 内）。两者必须同层。
3. `config_loader` 相对路径按 **config.json 所在目录**解析（非 CWD，已验证
   `base_dir = path.parent`）→ Flask 从任意 CWD 启动都不错位，这点不用改。

**不复制** `qdrant/models/`（9.6GB）：bge-m3 实测走 HF 缓存
`C:\Users\wuchun\.cache\huggingface\hub\models--BAAI--bge-m3`，改 env `BGE_M3_DIR` 可配。

### 1.2 共享库 + ACL（替代原「按用户目录」模型）

**架构变更**：原工程是「每用户独立 `user_pdf/<username>/` + 独立 `knowledge_base.json`」。
新模型是**单一共享知识库 + 可见性过滤**：

| 维度 | 旧（每用户） | 新（共享 + ACL） |
|---|---|---|
| PDF 源 | `user_pdf/<username>/` | `shared_pdf/`（唯一，Git LFS） |
| 解析产物 | `user_parsed/<username>/<stem>/` | `agent_data/pdf_assets/<paper_id>/` |
| 元数据 | `data/users/<u>/knowledge_base.json` | `agent_data/layer3_index.json`（唯一） |
| 论文列表 | 扫用户目录 | 读 layer3 → **按 ACL 过滤** |
| 上传/解析 | 所有登录用户 | **仅 admin**（Phase 8 起普通用户可上传私有） |

`current_paths()`（per-user `UserPathStore`）在本轮只保留 `code_dir`（clone 落点）；
`pdf_dir` / `parsed_dir` 统一指向共享目录。

**`agent_data/paper_acl.json`**
```json
{
  "_default": ["contextgs"],
  "by_role":     { "admin": ["*"] },
  "by_username": { "abc": ["contextgs"] }
}
```

**强制点必须在工具层，不能只靠 prompt** —— 否则 LLM 可把 `paper_id` 传成别的论文绕过：

| 工具 | ACL 处理 |
|---|---|
| `search_layer3_json` | 结果按 allowed 过滤 |
| `search_documents` | `paper_id ∉ allowed` → 返回「无权访问」，不查 Qdrant |
| `search_graphrag` | **非 admin 直接禁用**（见 §0.4） |
| `clone_github_repo` | `paper_id ∉ allowed` → 拒绝 |
| `load_document` | **仅 admin**（走文献页，不暴露给 QA） |

实现：`contextvars.ContextVar` 持有当轮 allowed 集合，Flask 视图调 GRAPH 前 `set`。
同时 `system_prompts.py` 的论文清单按可见集动态生成，避免 LLM 引用看不见的文献。

### 1.3 两段式入库（解决 30 分钟阻塞）

实测/代码分析：`ingest_pdf(pdf, cfg, force, update_kg, update_layer3)` 是**同步阻塞、无进度回调**，
`update_kg=True` 时走 Ollama 14B 两阶段抽取（~10s/chunk），单篇 30+ 分钟。
而前端 `pollJob` 5 分钟超时（D5）。

**方案：拆两段**

```
上传 PDF
  └─ 快路径 job（1~3 分钟，UI 等这个）
       ingest_pdf(update_kg=False, update_layer3=True)
       = PDF→full.md(MinerU/PyMuPDF) → chunk → bge-m3 → agent_graph_<id> → layer3
       ✅ 完成后论文立刻可被 QA 检索（路由 A + B 都通）
  └─ 慢路径 job（后台，UI 只显示徽章）
       ingest_pdf(update_kg=True, update_layer3=False)   # 仅补 kg_entity
       ⚠️ relation/community 需 build_graphrag 全量重跑（无单篇增量能力）
       → 落 pending_kg 队列，管理员手动触发「重建知识图谱」
```

同时把前端 `pollJob` 超时从 5 分钟提到 40 分钟（D5）。

**产物名对齐**：agent_graph 产 `pdf_assets/<paper_id>/full.md`，
前端 md 预览读 `extracted.md` → 建同名副本（旧 `pdf_parser` 已有 `_make_extracted_alias` 先例）。

`paper_id` 派生规则：`Path(pdf.name).stem.lower().replace(" ", "_")[:64]`

---

## 2. 执行阶段

### Phase 0 — 密钥外置 + 版本库初始化（**必须最先做**）

> S1：`config.json` 里 3 个真实付费密钥即将被 commit。D9：本工程还不是 git 仓库。

- [ ] 0.1 三个密钥移出 `config.json` → `.env`，`config.json` 改占位符
      `${DEEPSEEK_API_KEY}` / `${ARK_API_KEY}` / `${MINIMAX_API_KEY}`
      （agent_graph 的 `config_loader` 已原生支持 `${ENV_VAR}` 展开）
- [ ] 0.2 `core/config.py` 的 `load_config` 加同样的 `${ENV_VAR}` 展开
- [ ] 0.3 MinerU 密钥：`G:\ai_proj\mineru\api_key.txt` → env `MINERU_API_KEY`，
      并删掉 `core/config.py:204` 对 `G:\project\mineru\api_key.txt` 的兜底
- [ ] 0.4 写 `.gitignore`：
      `.env` / `*.db` / `__pycache__/` / `logs/` / `api_key.txt` / `chatlog.md`
      / `agent_data/checkpoints.db` / `data/users.json` / `agent_data/users/`
- [ ] 0.5 `.env.example` 补全所有 KEY（空值），作为部署模板
- [ ] 0.6 `git init` + 首次 commit
- [ ] **0.7 Git LFS（已锁：必须走 LFS）**
      ```bash
      # 1) 安装 Git LFS（Windows 上 git for windows 自带 git-lfs.exe，若未装：
      #    winget install GitHub.GitLFS  或  https://git-lfs.com 下载安装）
      git lfs install

      # 2) 追踪共享 PDF
      git lfs track "shared_pdf/*.pdf"
      git add .gitattributes

      # 3) 把 5 篇 PDF 加入 staging（LFS hook 会在 commit 时改写为指针）
      git add shared_pdf/*.pdf
      git commit -m "feat: initial scaffold with 5 shared papers via LFS"
      ```
      ⚠️ **时序约束**：Phase 1.6 复制 5 篇 PDF 到 `shared_pdf/` 之后必须**先
      `git lfs track` 再 `git add`**，否则会以普通大文件入库。验证：
      ```bash
      git lfs ls-files              # 应列出 5 个 .pdf
      git rev-parse HEAD:shared_pdf/ContextGS.pdf | head -c 60
      # 输出应以 "oid sha256:" 开头（LFS 指针），而非 PDF 魔数 "%PDF-"
      ```
      若此前已经 `git add` 过这些 PDF 而未启用 LFS，需先 `git rm --cached shared_pdf/*.pdf`
      再走 LFS 流程。
- [ ] **验收**：`git status` 干净；`grep -rE "sk-|ark-" --include=*.json .` 无命中

### Phase 1 — 复制代码与数据（无逻辑改动，先跑通）

- [ ] 1.1 建 `agent_core/`，复制 `qdrant/agent_graph/` 的 `.py` + `config.json` + `layer3/` + `graphrag/`
      **排除**：`chatlog.md`、`checkpoints.db`、`__pycache__/`、`defect_fix_history/`、
      `docs/`、`test_ollama_api.py`、`eval_*.py`、`*.log`
- [ ] 1.2 复制 qdrant 根 6 模块到 `agent_core/`：
      `pdf_text_index.py` `pdf_text_image_index.py` `bm25_index.py`
      `query_rewriter.py` `text_chunker.py` `text_reranker.py`
- [ ] 1.3 复制 `G:\ai_proj\mineru\pdf_to_md_v2.py` → `agent_core/`
- [ ] 1.4 **修 D6**：`pdf_text_image_index.py:53` 的写死 `G:/project/mineru`
      → `Path(os.getenv("MINERU_DIR", str(Path(__file__).parent)))`；
      `pdf_text_index.py:62` 同样指向 `agent_core/` 自身
- [ ] 1.5 复制数据 → `agent_data/`：`layer3_index.json`、`layer2_cache/`、`pdf_assets/`（~16MB）
      （`pdf_assets/mineru_parsed/` 是历史遗留，**不复制**）
- [ ] 1.6 复制 5 篇源 PDF → `shared_pdf/`（85MB；走 LFS 见 Phase 0.7）
- [ ] 1.7 改 `agent_core/config.json`：
      `PDF_DIR` → `../shared_pdf`；`EXTRACTED_DIR` → `../agent_data/pdf_assets`；
      `L2_DIR` → `../agent_data/layer2_cache`；`L3_DIR` → `../agent_data/layer3_index.json`；
      `embedding_model.local_dir` → env `BGE_M3_DIR` 可覆盖（默认 HF 缓存）；
      删掉 `reranker_model`（当前无任何代码消费）
- [ ] 1.8 `.env` 合并（已确认两边 KEY **无重名冲突**）：
      新增 `DEEPSEEK_API_KEY` `QDRANT_API_KEY` `LLM_BACKEND=deepseek`
      `AGENT_GRAPH_CHECKPOINT=sqlite` `MINERU_API_KEY` `BGE_M3_DIR` `PYTHONIOENCODING=utf-8`
- [ ] 1.9 `requirements.txt` 补：`langgraph>=1.1` `langgraph-checkpoint-sqlite`
      `jieba` `rank-bm25` `langchain-text-splitters` `tiktoken` `colorama`
- [ ] **验收**：
      ```bash
      PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -c \
        "import sys;sys.path.insert(0,'agent_core');from graph import GRAPH;from tools import TOOLS;print([t.name for t in TOOLS])"
      ```
      5 个工具全列出，且跑一次路由 A + 路由 B 查询成功

### Phase 2 — 桥接层（后端接入，前端先不动）

- [ ] 2.1 新建 `agent_core/bridge.py`
      - 模块加载时 `sys.path.insert(0, <agent_core 绝对路径>)` 再 `from graph import GRAPH`
      - `warmup()`：预热 `_get_layer3()` / `_get_embedder()` / `_get_rewriter()`
        —— 消掉首请求的 17.3s + 14.3s 冷启动
      - `stream_turn(user_input, thread_id, allowed_papers) -> Iterator[(evt, data)]`
        用 `stream_mode=["values","messages"]`
      - 复用 agent_graph 的 `_safe()` surrogate 清洗（Windows 下 LLM 输出含 `\udcXX` 会炸 json.dumps）
- [ ] 2.2 **ROUTE 行过滤器（修 D1）**：token 流经小状态机
      - 行首匹配 `^ROUTE\s*[:：]\s*([A-D]|layer3|local_rag|graph_rag|code_review)\s*[|｜]` → 整行吞掉
      - 解析结果转 `decision` 事件喂现有 `#route-banner`
      - **实测重复 2 次 → 必须全局过滤，不能只过滤首行**
      - 配单测：确保不误吞正文里以 "ROUTE" 开头的普通句子
- [ ] 2.3 事件映射
      | agent_graph 产出 | SSE 事件 |
      |---|---|
      | `AIMessage.tool_calls` | `tool` `{tool, status:"start", description}` |
      | `ToolMessage` | `tool` `{tool, status:"done"}` + `retrieval_results` |
      | `messages` 模式 token | `delta`（经 ROUTE 过滤） |
      | 工具异常 | `error`（**修 D4**，不再静默硬答） |
      | 流结束 | `done` |
- [ ] 2.4 `thread_id = f"conv_{conversation_id}"`
      → LangGraph checkpoint 管 agent 工作记忆，MySQL 管前端展示历史。
      「新对话 / 清空」必须同时换新 thread_id，否则旧上下文残留
- [ ] 2.5 改 `web/routes/qa.py`：`_stream_response` 的 `_runner()` → `bridge.stream_turn()`；
      **删掉 `asyncio.new_event_loop()`**（agent_graph 同步 `stream` 即可，少一层脆弱异步）；
      保留全部 DB 落库 / summary / memory 触发；`target_filenames` 参数废弃
- [ ] 2.6 `web/app.py:158` 的 `with app.app_context():` 块内加 `bridge.warmup()`；
      **确保 `debug=False`**（否则 reloader 让 bge-m3 加载两次、吃双倍显存）；
      `app.run(threaded=True)`（单轮 12~50s，默认单线程会阻塞全站）
- [ ] **验收**：
      ```bash
      curl -N -H "Accept: text/event-stream" -H "Content-Type: application/json" \
        -b cookie.txt -d '{"user_input":"contextgs 怎么做压缩的"}' \
        http://127.0.0.1:5100/qa/api/ask
      ```
      收到完整事件序列，回答**无 ROUTE 行**；停 Qdrant 再试 → 收到 `error` 而非硬答

### Phase 3 — 权限与密钥防护

- [ ] 3.1 建 `agent_data/paper_acl.json`（见 §1.2）
- [ ] 3.2 新建 `agent_core/acl.py`：`ContextVar` + `set_allowed_papers()` /
      `get_allowed_papers()` / `is_visible(paper_id, username)` /
      `resolve_for_user(username, role)` —— **ID-级 ACL**，Phase 8 直接复用
- [ ] 3.3 改 `agent_core/tools.py` 五个工具加 ACL（见 §1.2 表）
- [ ] 3.4 改 `agent_core/system_prompts.py`：论文清单按可见集动态生成
- [ ] 3.5 建普通用户 `abc` / 密码 `abc`（role=`user`）；admin 沿用 `123`
      —— 走 `make_user_store().add_user("abc", "abc", role="user")`（MySQL，bcrypt）
- [ ] 3.6 **修 S2**：`_config_to_dict()` 对非 admin 脱敏 —— `api_key` 返回
      `"sk-***" if key else ""`，并让 `mask_keys` 反映真实行为
- [ ] 3.7 **修 S3**：`settings.html` 的 `<pre id="config-json">` 块移进 `{% if is_admin %}`；
      `index()` 对非 admin 不传 `config_json`
- [ ] 3.8 **修 D8**：`POST /settings/api` 的路径字段也纳入 admin 门（或拆出独立的用户级端点）
- [ ] **验收**：
      - admin 问 DOGS 能答；`abc` 问 DOGS 应答「知识库中没有」且**不泄漏标题/摘要**
      - `abc` 登录后 `GET /settings/api` 与 `/settings/` 页面**均看不到任何明文密钥**
      - `abc` 直接 POST `/papers/api/upload` → 403

### Phase 4 — QA 页面改造

**4a. 删除文献框选**

- [ ] 4.1 删 [qa.html:55-90](web/templates/qa.html#L55-L90)（`#paper-modal` 整块）
- [ ] 4.2 删 [qa.html:40-51](web/templates/qa.html#L40-L51)（`.form-grid-2` 触发行），
      `#clear-chat` 移入新悬浮条
- [ ] 4.3 删 [qa.js:127-275](web/static/js/qa.js#L127-L275)（modal 逻辑 + `window.*` 导出
      + Esc 监听 + checkbox 监听 + `#paper-modal-search` 过滤）
- [ ] 4.4 删 `selectedFiles` / `workingFiles`（qa.js:131-132）与请求体
      `target_filenames`（qa.js:451）
- [ ] 4.5 删 [qa.py:96-105](web/routes/qa.py#L96-L105) 的 `paper_titles` 构造与模板传参；
      `/qa/api/papers` 端点可留（无消费者）
- [ ] 4.6 清理 `pages.css:189-329` 里仅 modal 用的样式（`.modal-paper-item` 等），
      **保留** `.modal-backdrop` / `.modal-dialog` 通用壳（papers 页在用）

**4b. 悬浮输入框**

需求：浮于页面之上；历史上下翻动不影响输入框位置；始终在「除去左侧边栏」区域水平居中、垂直靠下。

- [ ] 4.7 `.qa-composer` 改固定定位，自动居中于非侧栏区域：
      ```css
      .qa-composer {
        position: fixed;
        bottom: 24px;
        left: var(--sidebar-width);   /* 240px */
        right: 0;
        margin: 0 auto;               /* left/right + margin auto → 自动居中 */
        width: min(820px, calc(100vw - var(--sidebar-width) - 48px));
        z-index: 150;                 /* 高于内容，低于 modal(200) */
        background: var(--color-bg-card);
        border: 1px solid var(--color-border);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-md);
      }
      body.sidebar-collapsed .qa-composer { left: 0; width: min(820px, calc(100vw - 48px)); }
      @media (max-width: 880px)          { .qa-composer { left: 0; width: calc(100vw - 32px); } }
      ```
      > 用 `left + right + margin:0 auto` 而非 `transform: translateX(-50%)`：
      > 侧栏折叠时无需 JS 重算，纯 CSS 自适应三态。
- [ ] 4.8 `.qa-thread` 加 `padding-bottom: 140px`，避免末条消息被盖；
      滚动容器与 composer 解耦 → **滚动历史时输入框绝对不动**
- [ ] 4.9 `#jump-to-bottom` 上移到 `bottom: 110px`，避免与悬浮框重叠
- [ ] 4.10 `#route-banner` 接 `decision` 事件，显示路由徽章
      （A 元数据 / B 正文检索 / C 跨文献 / D 代码）
- [ ] 4.11 textarea 自适应高度（1~6 行），`Enter` 发送 / `Shift+Enter` 换行
- [ ] **验收**：长对话滚动时输入框位移为 0；侧栏展开 / 折叠 / <880px 三态均正确居中

### Phase 5 — 文献页：接真实流水线 + 分权

**5a. 后端分权（修 D7）**

- [ ] 5.1 `web/routes/papers.py` 加 `@admin_required`（现全为 `@login_required`）：
      `api_upload`(292) `api_scan`(100) `api_parse`(116) `api_parse_pdf`(132)
      `api_rescan`(228) `api_pull`(209)
      **保持 `@login_required`**：`index`(42) `api_list`(61) `api_detail`(81)
      `api_pdf`(255) `api_asset`(266) `api_layer_status`(166) `api_job`(354) `api_key_data`(176)
- [ ] 5.2 `papers.py` 的 `render_template` 传 `is_admin=is_admin()`（现在没传）

**5b. 前端分权**

- [ ] 5.3 `papers.html` 加 `<script>window.IS_ADMIN = {{ 'true' if is_admin else 'false' }};</script>`
- [ ] 5.4 `#papers-actions`（papers.html:21）整块包 `{% if is_admin %}`
      —— 隐藏 扫描/全部重扫/解析第一层/解析详情/拉取代码/上传PDF + `#parser-backend-select`
- [ ] 5.5 `papers.js` 的卡片内联按钮按 `window.IS_ADMIN` 条件注入
      （papers.js:293 生成详解 / :294 拉取代码 / :295 重新扫描 / :577-585 pull 批量循环）

**5c. 接 agent_graph 入库流水线**

- [ ] 5.6 新建 `agent_core/ingest_service.py`：
      - `list_papers(allowed) -> list[dict]` 读 `layer3_index.json` 按 ACL 过滤，
        输出**兼容现有前端字段** `{filename, title, authors, subfields, has_md, is_open_source, github_url}`
      - `ingest_fast(pdf_path, owner_user_id=None, progress_cb)` →
        `ingest_pdf(update_kg=False, update_layer3=True)`
        —— `owner_user_id` 留口：None=共享、`u{user_id}`=私有（Phase 8 启用）
      - `ingest_kg(pdf_path, owner_user_id=None, progress_cb)` →
        `ingest_pdf(update_kg=True, update_layer3=False)`
      - `layer_status(allowed)` → 供 `/papers/api/layer-status`
      - **`ingest_pdf` 无进度回调** → 包一层：按 5 步固定权重上报
        （PDF→MD 40% / chunk 10% / embed+Qdrant 30% / layer3 10% / KG 10%）
- [ ] 5.7 改 `web/backend.py` 的 `UserBackend`，把这几个方法重指向 `ingest_service`：
      `list_papers` `paper_detail` `parse_layer1` `scan_layer3` `layer1_status` `pull_code`
      —— 保持返回结构不变，前端零改动
- [ ] 5.8 `POST /papers/api/upload` 落盘目标从 `paths.pdf_dir`（per-user）
      改为共享 `shared_pdf/`；上传成功后自动触发 `ingest_fast` job
- [ ] 5.9 **修 D5**：`papers.js:641-654` 的 `pollJob` 超时 5min → **40min**；
      慢路径 KG job 只显示徽章不阻塞 UI
- [ ] 5.10 `full.md` → `extracted.md` 同名副本（前端 md 预览读后者）
- [ ] 5.11 **「重建知识图谱」仅管理员可触发**：
      - 端点 `@admin_required`，前端按钮 `{% if is_admin %}` 包裹
      - 跑 `build_graphrag.py` 全量（**无单篇增量能力**）
      - 落 `agent_data/pending_kg.json` 队列，UI 提示「N 篇待入图谱」
- [ ] 5.12 丢弃旧 `data/users/123/` 三篇 PDF（已锁决策）：
      不再 copy 到 `shared_pdf/`，原 `user_pdf/123/` 内容不迁移
- [ ] **验收**：admin 上传 1 篇新 PDF → 快路径 3 分钟内完成 → QA 立刻能检索到；
      `abc` 登录看不到任何写操作按钮，页面只列 contextgs；`abc` 直接调 `/papers/api/upload` → 403

### Phase 6 — dashboard / settings 参数适配

**6a. settings 参数映射**（旧 `AppConfig` → 新 agent_graph schema）

| 旧字段 | 新字段 | 处置 |
|---|---|---|
| `controller_model{api_key,model,base_url}` | 同名 | 保留；`api_key` 改 `${ENV}` 引用，UI 只显示「已配置/未配置」 |
| `reader_model` / `coder_model` | 同名 | 同上 |
| `llm_temperature`（单个） | `controller_temperature` / `reader_temperature` / `coder_temperature` | **拆成 3 个** |
| `llm_max_tokens` | `llm_context_token_threshold` | 语义改为上下文压缩阈值 |
| `similarity_threshold` | `retrieval{top_k, recall_pool, mmr_lambda}` | 旧字段删除，换 3 个新项 |
| `max_abstract_length` | — | 删除（无消费者） |
| `qdrant_url` | `qdrant{url, api_key, collection_prefix}` | 扩成 3 项 |
| `embedding_model`（str） | `embedding_model{name, local_dir, dim, device}` | 扩成对象 |
| `papers_dir` | `PDF_DIR` | 指向 `shared_pdf/`，admin only |
| `parsed_pdf_dir` | `EXTRACTED_DIR` | 指向 `agent_data/pdf_assets/` |
| `output_dir` | `L2_DIR` | 指向 `agent_data/layer2_cache/` |
| — | `L3_DIR` | 新增 |
| — | `llm{backend, ollama_base_url, ollama_model}` | **新增**：deepseek/ollama 切换 |
| — | `features{hyde, bm25, graphrag}` | **新增** 3 个检索开关 |
| — | `chunking{size, overlap, strategy}` | **新增** |
| `mineru_*`（6 项） | 保留 | `mineru_api_key` 改走 env |

- [ ] 6.1 改 `core/config.py` 的 `AppConfig`：按上表增删字段，`save_config`/`load_config` 同步
- [ ] 6.2 改 `web/routes/settings.py` 的 `_config_to_dict()` + `_validate()` 校验区间
- [ ] 6.3 改 `settings.html` 表单：删 `max_abstract_length`/`similarity_threshold`，
      加「LLM 后端切换」「检索开关（hyde/bm25/graphrag）」「chunking」「retrieval」分组，
      temperature 拆 3 个 —— 全部包在 `{% if is_admin %}` 内
- [ ] 6.4 改 `settings.js` 的 payload builder（现 lines 27-56）对齐新字段
- [ ] 6.5 `reload_config()` 后要一并 `bridge.reset()`（清 LLM 缓存），否则改配置不生效

**6b. dashboard 指标适配**

| 旧指标 | 来源 | 新指标 | 新来源 |
|---|---|---|---|
| 文献总数 | `len(papers)` | 可见文献数 / 总数 | layer3 经 ACL 过滤 / `文献数量` |
| 已生成详解 | `sum(has_md)` | 已建索引篇数 | Qdrant `agent_graph_*` collection 计数 |
| 开源论文 | `sum(is_open_source)` | KG 规模 | `kg_entity` / `kg_relation` / `community` 点数 |
| — | — | 服务健康 | Qdrant / Ollama / DeepSeek 连通性徽章 |
| — | — | 待入图谱 | `pending_kg.json` 长度 |

- [ ] 6.6 改 `web/routes/dashboard.py` 的 `stats` 计算 + `_template_config`
- [ ] 6.7 改 `dashboard.html` 的 metric-card（现无 element id，按 `.metric-card` 顺序改）
- [ ] 6.8 **修 D3**：`config.json` + `data/users/*/knowledge_base.json` 的
      `G:\project\...` → 实际路径（或直接弃用旧 KB 文件）
- [ ] 6.9 **补 `3d-hgs` 元数据**：`build_layer3_for_pdf(pdf, llm, index, force=True,
      qdrant_collection="agent_graph_3d-hgs")` 单篇重抽（CLI 只支持全量，需直接调底层函数）

### Phase 7 — 收尾

- [ ] 7.1 **Route D 友好占位（修 D2）**：命中代码类问题回「代码阅读功能开发中」
      并降级到正文 RAG；保留 `clone_github_repo` 可用
- [ ] 7.2 旧后端摘除调用链：`web/backend.py` 的 `Backend.__init__`(95-114) 不再构造
      `ReaderAgent`/`CodeReaderAgent`/`MainController`/`PlanExecutor`；
      `agents/`、`workflow/`、`retrieval/embedder.py`、`retrieval/vector_store.py`、
      `retrieval/retrieval_pipeline.py` **保留文件不删**（便于回溯）
- [ ] 7.3 更新 `README.md`（现内容已过期：仍写 `G:\project\my_literature` 与旧三 agent 架构）
- [ ] 7.4 写 `DEPLOY.md`：Qdrant/Ollama/MySQL 启动 → env 配置 → warmup → 启动命令 →
      新建用户 → ACL 配置
- [ ] 7.5 冒烟脚本 `scripts/smoke_test.py`：服务连通 + 5 工具 + 两条路由 + ACL 双账号

### Phase 8 — 多租户前置（**本轮不做**，但本轮须落下面预留点）

> 目标：未来普通用户可上传自己的 PDF → 走快路径自动构建 Layer 1（RAG）+ Layer 3（元数据）→
> 管理员手动全量跑 Layer 2（GraphRAG）→ 用户此后才能跨文献对比。
> 新用户刚上传的文档，**默认只能问这篇文档的问题**；跨文献对比问询时，若仅涉及两篇且上下文充足，
> 则直接拉取两篇文献相关内容综合回答。
> 本轮阶段 0–7 的所有架构决策必须让该路径**零重构接入**。

#### 8.0 本轮必须预留的接缝

- [ ] **8.0.1 双域 paper_id 命名空间**（Phase 5.6 立刻落实）
      - 共享论文：`{stem}`，与现 layer3 完全一致（`contextgs` / `3d-hgs` / …）
      - 用户私有论文：`u{user_id}__{stem}`，双下划线分隔避免冲突
        （例 `u2__diffusers`）
      - `paper_acl.json` 改用 list：`"abc": ["contextgs", "u2__diffusers"]`，
        命中共享域的 paper_id 走 `agent_graph_*` collection，私有域走
        `user_graph_u2__diffusers` collection（Phase 8 才创建）
- [ ] **8.0.2 `agent_core/acl.py` 改为 ID-级别 ACL**（不仅是角色）
      - `is_visible(paper_id, username) -> bool` 不仅看角色，还看 paper_id 是否在
        用户私有集合里。**Phase 3 已按此设计可复用**
- [ ] **8.0.3 Qdrant collection 命名 + ACL 过滤**（Phase 5.6 预留）
      - `ingest_service.ingest_fast()` 接受 `owner_user_id` 参数，决定 collection
        名前缀（`agent_graph_` vs `user_graph_`）。共享论文传 `None`
      - `ingest_service.list_papers()` 把共享论文与 `u{user_id}__*` 合并，**不**写死来源
- [ ] **8.0.4 Layer 3 双池**（Phase 5.6 预留）
      - 共享论文元数据：`agent_data/layer3_index.json`（当前文件）
      - 私有论文元数据：`agent_data/users/{user_id}/layer3.json`（Phase 8 新建）
      - `ingest_service.upsert_layer3(paper, owner_user_id)` 写入对应池
- [ ] **8.0.5 三层独立触发**（Phase 5.6 / 5.11 预留）
      - Layer 1（RAG）：用户上传即自动跑
      - Layer 3（元数据）：用户上传即自动跑（轻量正则 + LLM，与现 `incremental_ingest` 一致）
      - Layer 2（GraphRAG）：**仅管理员全量触发**，状态机显式标注每篇论文的
        `L2_status: none | pending | ready`。用户私有论文默认 `pending`，
        `build_graphrag.py` 全量重跑后才变 `ready`
- [ ] **8.0.6 路由「仅单文档」模式**（Phase 3.4 prompt 已按 ACL 列论文，Phase 8 扩语义）
      - 用户私有论文在 `L2_status != ready` 时，**强制路由降级**：
        `search_graphrag` 不允许；`search_documents` 只接受 `paper_id ∈ {私有+共享可见集}`；
        跨文献对比类关键词（「对比」「比较」）→ 友好提示
          「跨文献对比需要管理员重建知识图谱后可用，当前基于您的文档单独回答」
      - L2 ready 后，ACL 范围内跨文献对比正常开放
- [ ] **8.0.7 「两篇文献 + 上下文充足」直接综合**（Phase 8 行为）
      - 新增 `search_two_papers(query, paper_id_a, paper_id_b) -> str` 工具：
        对两篇各取 top-k chunk，LLM 综合。供 controller 在「对比」意图且仅两篇命中时调用
      - 实现位置：`agent_core/tools.py`，与现有 5 工具并列
      - 在 system_prompt 里新增规则：
          「命中『对比』意图 + 候选论文 = 2 篇 + 任一篇 `RAG_chunks` > 阈值 →
           调 `search_two_papers` 而非 `search_graphrag`」
- [ ] **8.0.8 共享 vs 私有互不可见**（安全边界，Phase 3 落实）
      - 用户 `abc` 不可见 `u2__xxx`（其他用户私有）；管理员可见全部
      - `paper_acl.json` 的 `_default` 仅控制**新账号**默认可见集，
        用户私有集由「他上传过的 paper_id」动态计算
- [ ] **8.0.9 私有 PDF 落盘位置**（Phase 5.8 预留）
      - 共享：`shared_pdf/`（Git LFS，5 篇随仓）
      - 私有：`agent_data/users/{user_id}/pdfs/`（**不入仓**，运行时产生）
      - `.gitignore` 已加 `agent_data/users/`
- [ ] **8.0.10 前端分权已铺好**（Phase 5.1–5.5 已包含）
      - 上传按钮对普通用户显示，但写入私有目录；对管理员显示且可写共享目录
      - 「重建知识图谱」按钮**只对管理员可见**，且要求 `@admin_required`

#### 8.1 触发流程（Phase 8 实际新增功能，本轮不做）

```
普通用户上传 PDF
   ↓
落 agent_data/users/{user_id}/pdfs/{stem}.pdf
   ↓
ingest_fast(update_kg=False, update_layer3=True, owner_user_id=u{id})
   ├─→ PDF→MD → chunk → bge-m3 → user_graph_u{id}__{stem} collection
   ├─→ agent_data/users/{user_id}/layer3.json 增条目
   └─→ 该论文 L2_status = pending
   ↓
QA 立即可问「这篇论文」（路由 A 元数据 + 路由 B 本篇 RAG）
   ↓
管理员手动「重建知识图谱」（@admin_required）
   ↓
build_graphrag.py 全量跑（含共享 + 所有私有）
   ↓
所有论文 L2_status = ready
   ↓
QA 跨文献对比开放（含 search_two_papers 路径）
```

#### 8.2 待 Phase 8 启动前再确认

1. 用户上传 PDF 的**最大体积限制**？是否走病毒扫描？
2. 单用户**最多上传多少篇**？是否做磁盘配额？
3. 用户私有 PDF 是否允许管理员查看/删除？出于支持诉求可能需要。
4. 私有论文的 layer3 元数据是否要求用户填写部分字段（标题必填？摘要选填？）
   还是完全自动抽取？

---

## 3. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| **密钥已在 config.json 且即将入库** | 3 个付费 key 泄漏 | **Phase 0 最先做**；已 commit 过则需轮换密钥 |
| **85MB PDF 入 git 不走 LFS** | 仓库不可瘦身，clone 慢 | Phase 0.7 强制 LFS |
| bge-m3 占 2.3GB 显存进 Flask 进程 | 显存不足即崩 | `debug=False` 防双载；紧张时 `device=cpu` 兜底 |
| 单轮 12~50s，Flask 默认单线程 | 多人同时用即卡死 | `threaded=True`；后续 waitress/gunicorn |
| `run_job` 纯内存 | 重启丢任务，30min 的 KG job 尤其疼 | 落 `agent_data/jobs.json`，或至少重启后标记为 failed |
| GraphRAG 无单篇增量 | 新论文进不了 KG relation/community | pending 队列 + 管理员手动全量重建（已在 5.11） |
| `3d-hgs` layer3 不完整 | 问「主要方法/性能指标」答不全 | Phase 6.9 单篇补抽 |
| DeepSeek key 失效 | 全站问答挂 | 启动自检 + 前端友好报错 |
| ROUTE 过滤器误吞正文 | 回答缺内容 | 严格锚定行首 + 路由名白名单 + 单测 |
| SqliteSaver 并发写 | 高并发锁竞争 | 已 `check_same_thread=False`，单机够用；多用户再换 Postgres |

---

## 4. 已锁决策（2026-09-03 用户确认）

| # | 决策 | 备注 |
|---|---|---|
| ✅ | **85MB PDF 走 Git LFS** | Phase 0.7 含完整流程 |
| ✅ | **仅 `abc` 一个普通账号**（密码 `abc`，role=user） | 不再扩粒度 |
| ✅ | **「重建知识图谱」只能管理员触发** | 端点 `@admin_required`；普通用户接口完全隐藏 |
| ✅ | **丢弃 `user_pdf/123/` 旧三篇 PDF** | 旧 `data/knowledge_base.json` 同步弃用 |
| ✅ | **文献页架构：读共享 layer3 → 按 ACL 过滤** | 本轮即按此实现（Phase 5） |

---

## 5. 下一轮迭代范围（用户提及，**本轮不做**，架构需预留接口）

普通用户后续允许上传文档，构建第 1 层和第 3 层知识库；第 2 层知识库由管理员维护控制。
新用户刚上传的文档，**默认只能问这篇文档的问题**；跨文献对比问询时，若仅涉及两篇且上下文充足，
则直接拉取两篇文献相关内容综合回答。

→ 本轮需在架构层预留以下能力，避免后续重构。具体落地见 Phase 8。

---

## 6. 建议执行顺序

```
Phase 0 密钥+git  →  Phase 1 复制  →  Phase 2 后端接入
      【此时 QA 全链路可用，可先验一版】
   →  Phase 4 QA 悬浮框  →  Phase 3 权限+密钥防护
   →  Phase 5 文献页  →  Phase 6 dashboard/settings  →  Phase 7 收尾
   →  【未来】Phase 8 多租户迭代（仅留接缝，本轮不动）
```

- Phase 0 **不可后置** —— 密钥必须在 `git init` 前离开源码；PDF 必须 LFS 化。
- Phase 4 排在 Phase 3 前：悬浮框是最关心的可见改动，权限对单人演示不阻塞。
- 急演示的最小集：**Phase 0 + 1 + 2**（admin 视角、5 篇全可见、QA 可用）。
- **Phase 8 不在本轮执行**，仅留接缝；本轮结束（Phase 7）后单独排期。
