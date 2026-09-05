# literature_agent_v0.2

> **多智能体文献管理系统 · LangGraph + bge-m3 + 共享 LLM 后端**
>
> Phase 0–7 完成。当前可独立部署，前端 + 后端 agent 全部可用。

---

## ✨ 已实现功能

| 模块 | 端点 / 文件 | 状态 |
|---|---|---|
| **认证 / 多用户** | `/login` `123/123` (admin) + `abc/abc` (user) | ✅ MySQL 优先，JSON 兜底 |
| **首页仪表盘** | `/` | ✅ Phase 6：四维指标（文献 / 三层 / Qdrant+KG / 服务健康） |
| **文献列表** | `/papers/` | ✅ Phase 5：admin 分权 + 接真实入库 |
| **问答** | `/qa/` 悬浮输入框 | ✅ Phase 2+4：bridge GRAPH → SSE 流式 |
| **设置** | `/settings/` | ✅ Phase 6：完整 RootConfig schema + my_paths + profile |
| **用户管理** | `/admin/users/` (admin only) | ✅ M1.d |

### 数据来源
- **共享 PDF 库**：`shared_pdf/` (Git LFS，5 篇论文)
- **layer3 索引**：`agent_data/layer3_index.json` (5 篇 metadata)
- **Qdrant collections**：`agent_graph_*` (5 个 collection, bge-m3 1024d)
- **配置文件**：`agent_core/config.json`（密钥全部走 `${ENV_VAR}`）

---

## 🚀 快速开始

```bash
# 1. 准备环境变量（密钥不入仓）
cat > .env <<EOF
LIT_AGENT_SECRET=$(python -c "import secrets; print(secrets.token_hex(32))")
DEEPSEEK_API_KEY=sk-your-deepseek-key
QDRANT_API_KEY=your-qdrant-key
DATABASE_URL=mysql+pymysql://root:zhang123%21%21%40%40@127.0.0.1:3306/lit_agent?charset=utf8mb4
EOF

# 2. 安装依赖
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 \
    -m pip install -r requirements.txt

# 3. 启动 Flask（5100 端口）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 \
    -m web.app
```

打开 http://127.0.0.1:5100 → 登录 → 「文献」→「扫描新文献」→「全量入库」即可。

完整部署说明：[DEPLOY.md](DEPLOY.md)

---

## 📁 工程结构（Phase 7 后）

```
literature_agent_v0.2/
├── agent_core/                    # LangGraph 多智能体核心（独立部署）
│   ├── graph.py                   # StateGraph 编译（SqliteSaver checkpoint）
│   ├── router.py                  # 意图识别 A/B/C/D 路由
│   ├── tools.py                   # 5 tool：search_layer3/search_documents/
│   │                              #      search_graphrag/clone_github_repo/load_document
│   ├── system_prompts.py          # controller/reader/coder 三角色 prompt
│   ├── bridge.py                  # GRAPH → SSE 事件适配层（含 ROUTE 过滤）
│   ├── ingest_service.py          # 【Phase 5】入库服务（PDF→Qdrant+KG）
│   ├── papers_service.py          # 【Phase 5】只读查询（中文→英文键标准化）
│   ├── config_service.py          # 【Phase 6】agent_core/config.json 读写
│   ├── dashboard_service.py       # 【Phase 6】dashboard 指标聚合
│   ├── repair_layer3.py           # 【Phase 7】补抽缺失 layer3 字段
│   ├── layer3/                    # 第三层 KB（标题/作者/摘要/method/性能）
│   ├── graphrag/                  # KG entity/relation/community
│   ├── config.json                # RootConfig（Pydantic 校验）
│   └── checkpoints.db             # LangGraph 短期记忆
│
├── shared_pdf/                    # 5 篇源 PDF（Git LFS）
├── agent_data/
│   ├── layer3_index.json          # 第三层 KB（5 篇 metadata）
│   ├── pdf_assets/                # L1 抽取产物（full.md + images/）
│   ├── layer2_cache/              # L2 reader 生成 + code 拉取
│   └── pending_kg.json            # 【Phase 5】KG 重建队列
│
├── web/                           # Flask 前端
│   ├── app.py                     # Flask 工厂 + 启动期 warmup
│   ├── auth.py                    # 用户存储 + @login_required/@admin_required
│   ├── backend.py                 # [LEGACY] per-user Backend，仅保留 config/paths
│   ├── routes/
│   │   ├── papers.py              # 【Phase 5】8 个写端点 @admin_required
│   │   ├── qa.py                  # 主控问答
│   │   ├── settings.py            # 【Phase 6】GET/POST /settings/api/agent
│   │   ├── dashboard.py           # 【Phase 6】换源到 dashboard_service
│   │   ├── auth.py / admin_users.py
│   └── templates/
│       ├── papers.html            # 【Phase 5】admin-only 条件渲染
│       ├── dashboard.html         # 【Phase 6】4 大区域
│       └── settings.html          # 【Phase 6】Agent Core + my_paths + profile
│
├── data/users/                    # per-user paths.json（已 .gitignore）
├── user_pdf/  user_parsed/        # .gitignore（per-user 旧版残留）
├── fix_record.md                  # 实战 bug 修复记录（v4）
├── schedule.md                    # v3 Phase 0-8 计划
├── README.md                      # 本文件
└── DEPLOY.md                      # 详细部署文档
```

---

## 🔐 权限模型（Phase 3a）

| 操作 | admin (123) | abc (普通) |
|---|:---:|:---:|
| 登录 / 查看文献 / 问答 / 浏览设置 | ✅ | ✅ |
| 文献「扫描 / 上传 / 解析 / 拉代码 / 重扫 / 全量入库」 | ✅ | ❌ 403 |
| KG「全量重建」按钮 + 队列查看 | ✅ | ❌ 403 |
| 设置：修改 Agent Core 配置 / api_key | ✅ | ❌ 403 |
| 设置：修改「我的存储路径」 | ✅ | ✅ 自己 |
| 用户管理 | ✅ | ❌ 403 |
| **论文可见性** | **所有 5 篇** | **所有 5 篇**（Phase 3a 撤销 ACL）|

**api_key 脱敏规则**：非 admin 时 `sk-c5f9085b8c3b4b83af55b2838abc1869` → `sk-c***1869`

---

## 🧪 三角色 LLM 路由

```
用户提问 ─► controller（主控：意图识别）
              │
              ├─ ROUTE A (layer3)    → 直接读 layer3 KB → 标题/作者/摘要
              ├─ ROUTE B (local_rag) → bge-m3 + BM25 hybrid + RRF 融合
              ├─ ROUTE C (graph_rag) → 跨文献 GraphRAG 对比
              └─ ROUTE D (code_review) → 【Phase 7】友好占位，提示切换其他类型问题
```

**ROUTE 行过滤**：bridge.stream_turn 用 text_buffer + line flush 避免 ROUTE 行泄漏到 delta 事件

---

## 📊 三层知识库

| 层 | 内容 | 存储 | 构建工具 |
|---|---|---|---|
| L1 | PDF → Markdown + images | `agent_data/pdf_assets/<stem>/` | `parse_layer1()` (PyMuPDF / MinerU) |
| L2 | LLM 生成的详解 MD + git clone 的代码 | `agent_data/layer2_cache/` | reader agent + clone_github_repo |
| L3 | metadata JSON（标题/作者/摘要/method/性能） | `agent_data/layer3_index.json` | `scan_layer3_quick()` + `repair_layer3.py` |

---

## 🛠 常用命令

```bash
# 扫描新文献（LLM 抽 metadata，写 layer3）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -c "
import sys; sys.path.insert(0, 'agent_core')
from ingest_service import scan_layer3_quick
scan_layer3_quick(rescan_all=False)
"

# 全量入库单篇（PDF→md→Qdrant→layer3→KG，约 5-10 分钟/篇）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -c "
import sys; sys.path.insert(0, 'agent_core')
from ingest_service import ingest_pdf_full
r = ingest_pdf_full('shared_pdf/3d-hgs.pdf')
print(r)
"

# 补抽某篇缺失字段（如 3d-hgs）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m agent_core.repair_layer3 --stem 3d-hgs

# 测试问答（绕过 Web）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -c "
import sys; sys.path.insert(0, 'agent_core')
from bridge import stream_turn, warmup
warmup()
for evt, data in stream_turn('3D-HGS 用了什么核心方法？', 'manual_test'):
    print(evt, data if evt != 'delta' else str(data)[:60])
"

# 配置 LFS
git lfs install
git lfs track "shared_pdf/*.pdf"
git add .gitattributes
```

---

## 📦 依赖

- Python 3.12+ (conda env `torch_demo`)
- Flask 3.x
- LangChain + LangGraph
- Qdrant (server, port 6333)
- Ollama (optional, 本地 LLM 替代 deepseek)
- MySQL 8.x (可选，JSON 兜底)
- bge-m3 9.6GB embedding 模型（不入仓，本地缓存 `models/bge-m3/`）

完整依赖：[requirements.txt](requirements.txt)

---

## 📝 关键决策与坑（详见 fix_record.md）

- ❌ **不要**把密钥写进 `config.json`：`api_key` 字段填 `${ENV_VAR}` 占位符
- ❌ **不要**用 `conda run -n torch_demo ...`：会卡 "unexpected error"
- ✅ Flask 必须 `threaded=True`：单轮 12-50s 会阻塞全站
- ✅ `ContextVar` 跨 Flask 线程 + LangGraph threadpool 会失效：撤销 ACL 解决
- ✅ `bridge.stream_turn` 用 text_buffer 累积 token，按行 flush 避免 ROUTE 行泄漏
- ✅ 大文件（85MB PDF）走 Git LFS
- ✅ 改 .py 必须 `taskkill //F //PID <flask_pid>` 后重启，Flask non-debug 不监听文件变更

---

## 📈 Phase 进度

| Phase | 内容 | Commit |
|---|---|---|
| 0 | 密钥外置 + Git init + LFS | `8b9ba45` |
| 1 | 复制 agent_graph + 本地模型权重 | `8e1b516` |
| 2 | bridge GRAPH→SSE + auth fix | `cfe0ad8` |
| 3a | 撤销论文 ACL，admin 分权 | `41d8364` |
| 4 | QA 悬浮输入框 + 丢弃 paper picker | `651dcb1` 等 |
| 5 | 文献页分权 + 接真实入库 | `2f9dfd7` |
| 6 | dashboard / settings 适配 RootConfig | `2d12e47` |
| 7 | 收尾（Route D 占位 + 3d-hgs 补抽 + README/DEPLOY） | (本阶段) |

---

## 📄 相关文档

- [DEPLOY.md](DEPLOY.md) — 详细部署 / 故障排查
- [fix_record.md](fix_record.md) — 实战 bug 修复记录
- [schedule.md](schedule.md) — v3 Phase 0-8 完整计划
- [agent_data/paper_acl.json](agent_data/paper_acl.json) — Phase 3a ACL 撤销说明 + admin 操作清单

---

## 📜 License

TBD
