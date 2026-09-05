# 文献智能体 v0.2 — Web 层

本目录包含 v0.2 的 Flask 前端层，集成了：

- 真实后端（主控 / 阅读 / 代码阅读 Agent） — 见 [../agents/](../agents/)
- 5 阶段检索流水线 — 见 [../retrieval/](../retrieval/)
- Per-user 存储路径（管理员可改全局配置；普通用户可改自己路径）
- PDF 上传接口（v2 需求 #3）
- 完整中文 UI（沿用 `G:\project\flask_page` 的样式与布局）

## 目录结构

```
web/
├── __init__.py
├── auth.py            # JsonUserStore + UserPathStore + 装饰器
├── backend.py         # Backend 单例 + UserBackend (per-user 隔离)
├── app.py             # Flask 工厂
├── routes/
│   ├── __init__.py
│   ├── auth.py        # /login /logout /api/whoami
│   ├── dashboard.py   # /  (首页统计)
│   ├── papers.py      # /papers/ + /papers/api/* (含 /upload)
│   ├── qa.py          # /qa/ + /qa/api/ask (SSE)
│   └── settings.py    # /settings/ + /settings/api + /settings/api/paths
├── templates/         # HTML 模板（沿用 flask_page 的 layout）
└── static/            # CSS + JS（main.js / papers.js / qa.js / settings.js）
```

## 启动

```bash
# 激活 conda 环境
conda activate torch_demo

# 启动（默认 5100 端口）
python -m web.app

# 或自定义端口
LIT_AGENT_PORT=5200 python -m web.app

# 或用 flask CLI
flask --app web.app run --port 5100
```

打开 <http://localhost:5100>，使用 **123 / 123**（admin）登录。

## v0.2 的 3 项需求

### 1. 接入 flask_page 前端
✅ 把 `G:\project\flask_page` 的 templates/static 复制到 `web/templates/` 与 `web/static/`，
路由把 `mock_data` 全部替换为真实 `Backend` / `UserBackend`。

### 2. 独立项目
✅ 拥有自己的 `config.json`（首次启动一次性从 `G:\project\my_literature\config.json` 迁移）；
不再依赖任何外部配置文件。

### 3. PDF 上传 + per-user 路径
✅ `POST /papers/api/upload`：上传的 PDF 默认保存到 `<username>/pdf_dir/`
（默认 `<PROJECT_ROOT>/user_pdf/<username>/`）。

✅ Per-user 路径：
- 普通用户：可改自己的 4 个路径（`pdf_dir` / `parsed_dir` / `code_dir` / `detail_md_dir`），存在 `data/users/<username>/paths.json`。
- 管理员：可改全局模型配置（API Key / 模型名 / base_url）以及全局默认路径，普通用户的路径不受影响。

## 关键路由

| Method | Path | 说明 |
|--------|------|------|
| GET / POST | `/login` | 登录 |
| GET | `/logout` | 登出 |
| GET | `/` | 首页统计 |
| GET | `/papers/` | 文献管理页 |
| GET | `/papers/api/list` | 文献列表 |
| GET | `/papers/api/detail/<fn>` | 文献详情 |
| POST | `/papers/api/scan` | 增量/全量扫描（异步任务） |
| POST | `/papers/api/parse` | 调阅读模型生成 _detail.md |
| POST | `/papers/api/pull` | git clone 开源代码 |
| POST | `/papers/api/rescan` | 重扫单篇 |
| POST | `/papers/api/upload` | **上传 PDF**（v2 #3） |
| GET | `/papers/api/pdf/<fn>` | 流式返回 PDF |
| GET | `/papers/api/job/<id>` | 轮询异步任务进度 |
| GET | `/qa/` | 问答页 |
| POST | `/qa/api/ask` | 主控入口（SSE 流式） |
| GET | `/settings/` | 设置页 |
| GET / POST | `/settings/api` | 全局配置（管理员可写） |
| GET / POST | `/settings/api/paths` | 当前用户路径（任何人可改自己） |

## 集成测试

```bash
# 应用启动 + 22 个路由加载
python -c "from web.app import create_app; create_app()"
```

完整流程测试（已在 v0.2 完成）：

1. ✅ 登录（`POST /login` 302 → `/`）
2. ✅ 首页（`GET /` 200，5139 字节）
3. ✅ 文献列表（`GET /papers/api/list` 返回 PDF）
4. ✅ **PDF 上传**（`POST /papers/api/upload` 保存到 `user_pdf/123/`）
5. ✅ 重复上传自动加序号（`uploaded_smoke_1.pdf`）
6. ✅ 主控问答 JSON（`POST /qa/api/ask` 返 `intent=chitchat` 0.8）
7. ✅ 主控问答 SSE 流式（`Accept: text/event-stream` 返回 4 个事件）
8. ✅ 设置页（管理员：`is_admin=True`，可改 API Key；普通用户：只读模型配置，可改路径）

## 注意事项

- **LangSmith / Qdrant 离线**：会自动 graceful degrade（`run_job` 仍然返回成功的错误信息；检索返回 `[]`）。
- **PDF 解析**：上传后点「扫描新文献」才会被扫到第三层知识库；点「解析详情」才会调阅读模型生成 `_detail.md`。
- **超大 PDF**：`MAX_CONTENT_LENGTH = 64 MB`；多文件上传会按 `stem_1.pdf / stem_2.pdf` 命名。
- **会话**：默认 7 天有效（`PERMANENT_SESSION_LIFETIME`）。