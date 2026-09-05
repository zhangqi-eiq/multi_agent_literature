# DEPLOY.md — 部署与故障排查

> literature_agent_v0.2 详细部署文档（Phase 7）
>
> 适用环境：Windows 11 + conda `torch_demo` (Python 3.12.5)

---

## 1. 环境前置

### 1.1 必备服务

| 服务 | 端口 | 验证命令 | 备注 |
|---|---|---|---|
| Qdrant | 6333 | `curl http://127.0.0.1:6333/collections` | 需 api-key |
| MySQL（可选） | 3306 | `mysql -u root -p` | 不通则降级 JSON user store |
| Ollama（可选） | 11434 | `curl http://127.0.0.1:11434/api/tags` | 仅 backend='ollama' 时用 |

### 1.2 conda 环境

```bash
conda create -n torch_demo python=3.12.5 -y
conda activate torch_demo
# 注：本机 conda run 已损坏，必须用绝对路径调用
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m pip install -r requirements.txt
```

### 1.3 模型权重

`models/bge-m3/` 目录存 bge-m3 embedding（9.6GB），不在 git 仓内。首次启动会自动从 HF 下载到 `C:\Users\<user>\.cache\huggingface\`，或预先放置到 `models/bge-m3/`。

---

## 2. 环境变量配置

### 2.1 必填项

| 变量 | 说明 | 示例 |
|---|---|---|
| `LIT_AGENT_SECRET` | Flask session 加密 key（生产必填）| `python -c "import secrets; print(secrets.token_hex(32))"` |
| `DEEPSEEK_API_KEY` | DeepSeek LLM key | `sk-c5f9...1869` |
| `QDRANT_API_KEY` | Qdrant api key | `f9aB...` |

### 2.2 可选项

| 变量 | 默认 | 说明 |
|---|---|---|
| `MINERU_API_KEY` | 空 | 有则走 MinerU 精准 PDF 解析 |
| `MINERU_LANGUAGE` | `en` | MinerU 解析语言 |
| `LIT_AGENT_ALLOW_REGISTER` | `0` | 是否开放注册（开发可设 1）|
| `LIT_AGENT_BOOTSTRAP_ADMIN` | `123:123` | 首次启动时创建的 admin 账号 |
| `LIT_AGENT_REQUIRE_HTTPS` | `0` | 设为 1 强制 HTTPS（生产） |
| `LIT_AGENT_PORT` | `5100` | Flask 监听端口 |
| `DATABASE_URL` | 无 | MySQL 连接串；密码含 `@` 必须 URL 编码为 `%40` |
| `HF_HUB_OFFLINE=1` | 0 | 设为 1 禁止 transformers 联网校验（断网 / 离线机器必备）|
| `TRANSFORMERS_OFFLINE=1` | 0 | 同上，transformers 库的等价开关 |

### 2.3 `.env` 模板

```env
# ==== 必须 ====
LIT_AGENT_SECRET=<64位hex>
DEEPSEEK_API_KEY=sk-your-deepseek-key
QDRANT_API_KEY=your-qdrant-key

# ==== MySQL（可选；密码含特殊字符 URL 编码） ====
DATABASE_URL=mysql+pymysql://root:zhang123%21%21%40%40@127.0.0.1:3306/lit_agent?charset=utf8mb4

# ==== MinerU（可选） ====
MINERU_API_KEY=
MINERU_LANGUAGE=en

# ==== LangSmith（可选，trace 监控） ====
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=literature_agent_v0_2
```

**密码 URL 编码规则**：原密码 `zhang123!!@@` → URL 编码 `zhang123%21%21%40%40`（`!` → `%21`，`@` → `%40`）。

---

## 3. 启动流程

### 3.1 首次部署

```bash
cd /g/ai_proj/literature_agent_v0.2

# 1. 复制 .env 模板并填写
cp .env.example .env  # 或手动创建
nano .env

# 2. 初始化数据库（仅 MySQL 模式需要）
mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS lit_agent DEFAULT CHARSET utf8mb4;"

# 3. 启动 Flask
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m web.app
```

启动期日志应显示：
```
[llm_factory] 已加载 .env: G:\ai_proj\literature_agent_v0.2\.env
[graph] checkpoint backend = sqlite → ...\checkpoints.db
[加载模型] BAAI/bge-m3  ...
  完成 30s，设备 cuda，维度 1024
[HyDE] 模型 deepseek-v4-flash @ https://api.deepseek.com
 * Running on http://127.0.0.1:5100
```

### 3.2 重新部署

如果只改了 Python 代码（无 .env / 数据库变更）：
```bash
# 1. 杀掉旧 Flask
netstat -ano | grep ":5100 " | grep LISTENING | awk '{print $5}' | while read pid; do taskkill //F //PID $pid; done

# 2. 重启
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m web.app
```

**重要**：Flask `debug=False` 不监听文件变更，必须手动重启。

### 3.3 生产部署（推荐）

`web.app` 自带的 `app.run()` 仅用于开发。生产建议：

```bash
# 用 waitress（跨平台）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m pip install waitress
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m waitress --listen=0.0.0.0:5100 web.app:app
```

---

## 4. 故障排查

### 4.1 启动期错误

| 现象 | 原因 | 解决 |
|---|---|---|
| `RuntimeError: LIT_AGENT_SECRET 未设置或仍是默认值` | 没设 env / .env | 设置或 `LIT_AGENT_ALLOW_DEV_SECRET=1` |
| `MySQL ping failed: (1045, "Access denied")` | 密码未 URL 编码 | 把 `@` 改为 `%40`，`!` 改为 `%21` |
| `Qdrant 不可达 (401 Unauthorized)` | api_key 错或缺失 | 在 .env 设置 `QDRANT_API_KEY` |
| `HF ReadTimeout` | 首次拉 bge-m3 模型慢 | 等待 60-90s；或预先下载到 `models/bge-m3/` |
| `expected ')' (line 1)` | 复制粘贴时 CRLF 污染 | `replace(b'\r\n', b'\n')` |
| `POST /login → 302 Location: /login?next=/login` | Flask 3.x `request.endpoint` 在 before_request 偶发为 None | 已修（web/app.py _enforce_login） |

### 4.2 运行时错误

| 现象 | 原因 | 解决 |
|---|---|---|
| 登录后页面 401 | session cookie 没持久化 | 浏览器开发者工具 → Application → Cookies 检查 `session` |
| `/qa/api/ask` SSE 无响应 | bge-m3 没加载 | 启动期等待 30s；检查 [加载模型] 日志 |
| `/papers/api/upload` 403 | abc 普通用户 | 换 admin 账号，或确认按钮被条件渲染（普通用户看不到上传按钮）|
| HTML 显示乱码 | Windows GBK 编码 | 所有 Python 调用加 `PYTHONIOENCODING=utf-8` + `-X utf8` |

### 4.3 常见 5xx 错误

| Endpoint | 错误 | 排查 |
|---|---|---|
| `/qa/api/ask` | `stream_failed` | 检查 DeepSeek api_key 余额；Ollama 是否运行 |
| `/papers/api/parse-pdf` | `parse_pdf 失败` | MinerU key 缺失会走 PyMuPDF；查 PDF 是否损坏 |
| `/papers/api/scan` | `LLM 调用失败` | DeepSeek 限流；设超时 `llm.timeout=180` |
| `/settings/api/agent` | 500 | 检查 `agent_core/config.json` 格式；用 `config_loader.load_config()` 单测 |

---

## 5. 性能与限额

| 指标 | 实测 |
|---|---|
| bge-m3 模型加载 | ~30s (cuda) / ~50s (cpu) |
| 单轮问答（Route A） | ~12s |
| 单轮问答（Route B） | ~20-50s（含 RAG 检索）|
| 单轮问答（Route C） | ~60s+ |
| 全量入库单篇 PDF | 5-10 分钟（含 L1 + Qdrant + KG）|
| batch 全量入库 5 篇 | 30-50 分钟 |
| 首请求冷启动 | 17.3s（图）+ 14.3s（embedder）+ 14s（rewriter）|

`app.py` 启动期 `bridge.warmup()` 预热，**首请求不再卡 30s+**。

---

## 6. 数据备份与迁移

### 6.1 必须备份

```
.env                              # 密钥
agent_core/config.json            # 模型/检索参数
agent_data/layer3_index.json      # 第三层 KB（手工维护）
shared_pdf/*.pdf                  # 源 PDF（已 Git LFS）
```

### 6.2 可重建

```
agent_data/pdf_assets/            # 从 PDF 重跑 parse_layer1 重建
agent_data/layer2_cache/          # 从 PDF 重跑 parse + clone_github_repo
agent_core/checkpoints.db         # LangGraph 短期记忆（可丢失）
```

### 6.3 迁移到新机器

```bash
# 1. 复制 .env + agent_core/config.json + shared_pdf/ + agent_data/layer3_index.json
# 2. 重建：agent_data/pdf_assets/ + layer2_cache/
#    PYTHONIOENCODING=utf-8 python -m agent_core.ingest_service ingest_directory shared_pdf --force
# 3. 启动 Flask
```

---

## 7. 安全建议

1. **生产环境必须设 `LIT_AGENT_REQUIRE_HTTPS=1`**
2. **不要把 .env / config.json 提交到 git**（.gitignore 已包含）
3. **首启后立即修改 `123/123` 默认密码**
4. **abc 普通账号只有 1 个**（M3 设计：不开放注册、不多权限粒度）
5. **api_key 定期轮换**——支持 `${ENV_VAR}` 占位符，env 改完无需重启 Flask
6. **Qdrant api_key 不要跟 DeepSeek 混用**

---

## 8. 监控

### 8.1 LangSmith（推荐）

`.env` 设置 `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY=lsv2_pt_xxx` + `LANGCHAIN_PROJECT=literature_agent_v0_2` 后，所有 LLM 调用会自动上报到 LangSmith。

### 8.2 Dashboard

`/` 首页会显示：
- 文献总数 / 详解覆盖 / Qdrant 入库
- L1/L2/L3 三层覆盖
- Qdrant collections + KG 实体/关系/社区
- Qdrant / Ollama / LLM 服务健康（Ping）

---

## 9. 升级流程

```bash
# 1. 备份 .env + config.json + layer3_index.json
cp .env .env.bak && cp agent_core/config.json agent_core/config.json.bak

# 2. 拉代码
git pull origin main

# 3. 装新依赖
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m pip install -r requirements.txt

# 4. 重启 Flask（必杀旧进程）
netstat -ano | grep ":5100 " | grep LISTENING | awk '{print $5}' | while read pid; do taskkill //F //PID $pid; done
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 -m web.app
```

---

## 10. 已知限制

| 限制 | 原因 | 后续 phase |
|---|---|---|
| Route D（代码阅读）返回占位 | clone_github_repo + coder 角色未完全接通 | Phase 8+ |
| 普通用户上传 PDF 不开放 | Phase 5 决定：仅 admin 可写文献库 | Phase 8（多租户）|
| GraphRAG 关闭（features.graphrag=false） | 当前优先保证 A/B/C 路由稳定 | Phase 8 |
| 旧 backend.py 仍在调用链 | per-user paths + LLM 工厂依赖 | 长期兼容（不删）|
| `3d-hgs` 部分论文早期缺失字段 | 历史遗留 | 已用 `repair_layer3.py` 修复 |

---

## 11. 联系方式

内部项目，GitHub Issues / Slack 不开放。直接联系 admin。
