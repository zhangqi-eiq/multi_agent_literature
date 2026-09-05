# Changelog

按 [fix_programes_260830.md](fix_programes_260830.md) 的里程碑划分，每个 M 完成追加一节。
本文件只记录 **已通过验收** 的变更；未完成项写在对应 M 小节的 *Pending* 子段。

---

## [M0] 数据库 + 鉴权基础设施  (2026-08-30)

### 验收清单
| ID  | 验收项                                                                 | 结果 |
|-----|------------------------------------------------------------------------|------|
| A-1 | 用户可注册 / 登录 / 注销 / 改密                                        | ✅    |
| A-2 | 密码用 bcrypt (rounds=12) 存储；旧 SHA256+salt 格式能验证且自动升级    | ✅    |
| A-6 | LIT_AGENT_SECRET 强制设置，默认值或空值会让启动失败                    | ✅    |
| A-7 | MySQL `lit_agent` 库可达，`users` / `user_paths` / `active_sessions` 存在 | ✅ |
| A-15| 默认管理员 `123/123` 可登录，并强烈提示首次登录后改密                  | ✅    |

### 新增文件
| 路径                                              | 作用                                              |
|---------------------------------------------------|---------------------------------------------------|
| `core/db.py`                                      | SQLAlchemy engine + SessionLocal + get_db + ping |
| `core/models.py`                                  | `User` / `UserPath` / `ActiveSession` ORM         |
| `web/auth_password.py`                            | bcrypt + 旧 SHA256 兼容 + needs_upgrade 检测     |
| `web/auth_mysql.py`                               | `MysqlUserStore` 实现 `UserStore` ABC，含 bootstrap / 锁定 / 升级 |
| `web/templates/register.html`                     | 注册表单（用户名/密码/确认/邀请码可选）          |
| `scripts/init_db.py`                              | 幂等建表 + 触发默认管理员 bootstrap               |
| `scripts/migrate_json_to_mysql.py`                | 一次性 JSON→MySQL 导入脚本（保留旧 hash）         |
| `tests/__init__.py`                               | 让 `python -m unittest tests` 能发现子模块       |
| `tests/test_auth_mysql.py`                        | 15 个验收用例（A-1/A-2/A-6/A-7/A-15）             |

### 修改文件
| 路径                              | 变更摘要                                                                            |
|-----------------------------------|-------------------------------------------------------------------------------------|
| `web/auth.py`                     | `make_user_store()` 默认走 MySQL，ping 失败降级 `JsonUserStore`；json bootstrap 用 `sha256$` 前缀 |
| `web/app.py`                      | 新增 `_resolve_secret_key()`，默认 secret 启动抛 `RuntimeError`；启动时 `init_db()`  |
| `web/routes/auth.py`              | 新增 `/register` 与 `/change-password` 路由，含用户名/密码强度校验                 |
| `web/templates/login.html`        | 注册链接根据 `LIT_AGENT_ALLOW_REGISTER` 条件渲染                                    |
| `requirements.txt`                | `SQLAlchemy>=2.0` / `PyMySQL>=1.1` / `cryptography>=42.0` / `alembic>=1.13` / `bcrypt>=4.1` |
| `.env.example` / `.env`           | 新增 `LIT_AGENT_SECRET` / `LIT_AGENT_ALLOW_REGISTER` / `LIT_AGENT_USE_MYSQL` / `LIT_AGENT_BOOTSTRAP_ADMIN` / `LIT_AGENT_LOCKOUT_THRESHOLD` / `LIT_AGENT_PORT` |

### 测试结果
```
$ python -m unittest tests.test_auth_mysql -v
Ran 15 tests in 9.818s
OK
```

E2E 冒烟（手动）：
- 启动 → 自动 `init_db()` + bootstrap admin `123/123`
- 用迁移过来的账号登录：成功，hash 格式从 `sha256$...` 自动升级到 `$2b$12$...`
- `GET /register`：
  - 默认 (`LIT_AGENT_ALLOW_REGISTER=0`) 未登录 → **403**
  - 显式开启 (`=1`) 未登录 → **200**
  - 已登录 → **302 → /**（避免重复注册）

### 安全注意事项（请运维/上线时处理）
1. **`LIT_AGENT_SECRET`** 当前 `.env` 仍是 `dev-secret-change-me`，**生产前必须**改为 ≥64 字节随机串
   （建议 `python -c "import secrets; print(secrets.token_hex(32))"`）
2. **`LIT_AGENT_ALLOW_DEV_SECRET`** 永远保持 `0`；仅本地调试可临时打开
3. 默认管理员 `123/123` 必须在第一次登录后通过 `/change-password` 改密
4. MySQL root 密码 (zhang123) 仅来自 [docs/mysql_相关信息.md](mysql_相关信息.md)，建议改用专用账户
   （如 `lit_agent_app`），并配置只对 `lit_agent` 库的 DML 权限
5. `LIT_AGENT_ALLOW_REGISTER` 默认 `0`（仅管理员邀请），打开公网注册需评估风险

### Pending (留给后续 M)
- [ ] **M0.5** alembic 迁移脚本（目前靠 `init_db` 幂等建表，schema 变更尚未版本化）
- [ ] **M0.6** 把 `LIT_AGENT_BOOTSTRAP_ADMIN=123:123` 改成仅在 DB 为空时生效，并加首次启动强警告
- [ ] **M0.7** `ActiveSession` 已建表，但还没接 session 失效逻辑（依赖 M2）

---

## [M1] 会话持久化 + 长短期记忆  (2026-08-30)

### 验收清单
| ID    | 验收项                                                                | 结果 |
|-------|-----------------------------------------------------------------------|------|
| M1.a  | `/qa/api/conversations` CRUD 5 个路由齐全 + IDOR 防护（跨用户一律 404）| ✅    |
| M1.a  | 会话自动标题：首轮 query 前 30 字（Q15）                              | ✅    |
| M1.a  | 归档（DELETE）= 软删 `is_archived=True`，列表默认不含归档              | ✅    |
| M1.b  | `/qa/api/ask` 落库 user+assistant 两条 message，返回 conversation_id   | ✅    |
| M1.b  | 短期窗口：最近 12 条 messages 通过 `selected_messages` 注入 controller | ✅    |
| M1.c  | 摘要触发：`message_count≥50` 或 `tokens≥0.7×context_window`（Q13）     | ✅    |
| M1.c  | 摘要位置由 `summary_up_to_message_id` 记录，只覆盖其后消息              | ✅    |
| M1.c  | `/settings/api/profile` GET/PATCH，enum 校验（expertise/style）        | ✅    |
| M1.d  | `/admin/users` 列表 + 改 role + 停用 + 重置 token                      | ✅    |
| M1.d  | 32-byte url-safe token + 24h 过期 + `used_at` 防重放                   | ✅    |
| M1.d  | admin 不能对自己 reset/toggle/改 role                                  | ✅    |
| 鉴权 | 非 admin 访问 `/admin/api/*` → 403；访问 `/admin/users` → 302→dashboard | ✅    |
| 鉴权 | 未登录访问 `/qa/api/*` 等 API → 401 JSON（不再 302 重定向）             | ✅    |

### 新增文件
| 路径                                                  | 作用                                                                       |
|-------------------------------------------------------|----------------------------------------------------------------------------|
| `web/api/conversations.py`                            | `/qa/api/conversations` 蓝图 + CRUD + IDOR helper + `ensure_conversation` / `append_message` / `conversation_token_sum` |
| `web/api/summary.py`                                  | `should_compress()` + `compress_now()` + `maybe_trigger_summary()`（异步线程） + `_do_compress()` 增量压缩 |
| `web/api/admin_users.py`                              | `/admin/api/users` 列表/role/toggle/reset/consume 5 个 admin 接口         |
| `web/static/js/chat.js`                               | 会话侧栏管理：`loadList` / `switchTo` / `newConversation` / `renameConv` / `archiveConv` |
| `web/templates/admin_users.html`                      | 用户管理表格 + reset token 卡片                                            |
| `web/templates/reset_password.html`                   | 用户重置密码页（输入 token + 新密码）                                      |
| `tests/test_m1.py`                                    | 22 个验收用例（5 个 TestCase：ConversationsAPI / AskPersist / SummaryTrigger / ProfileAPI / AdminUsers） |

### 修改文件
| 路径                              | 变更摘要                                                                                  |
|-----------------------------------|-------------------------------------------------------------------------------------------|
| `core/models.py`                  | 新增 4 张表：`Conversation` / `Message` / `UserProfile` / `PasswordResetToken`             |
| `core/config.py`                  | `ModelConfig.context_window: int = 8192` + `_KNOWN_CONTEXT_WINDOWS` 查表 + `get_controller_context_window()` |
| `web/app.py`                      | 注册 `conversations_bp` / `admin_users_bp`；`_enforce_login` 全局钩子对 `/qa/api/` 等 API 路径放行（让 `login_required` 返回 401） |
| `web/auth.py`                     | `login_required` / `admin_required` 识别 `/qa/api/` 等 API 前缀（401/403 vs 302）         |
| `web/routes/auth.py`              | `/logout` 改为支持 POST；新增 `/reset-password` GET                                       |
| `web/routes/qa.py`                | `_load_short_term_messages()` + `_estimate_tokens()`；`/api/ask` 注入 conversation_id + selected_messages + user_profile + conversation_summary；流式 SSE 增加 `start` 事件（带回 conv_id） + `done` 后异步触发 `maybe_trigger_summary` |
| `web/backend.py`                  | `Backend.ask` / `UserBackend.ask` 签名扩展三参数                                          |
| `agents/main_controller.py`       | `MainController.run` 接受三参数；新增 `_enrich_with_memory()` 把用户偏好/历史摘要/最近对话注入 prompt |
| `web/routes/settings.py`          | `/settings/api/profile` GET/PATCH + `/api/profile/compress` 手动触发                     |
| `web/templates/base.html`         | admin nav 加 `/admin/users` 链接（条件渲染）                                              |
| `web/templates/settings.html`     | 新增 Profile 卡片（4 字段 + 保存）+ admin-only "用户管理" 卡片                            |
| `web/templates/qa.html`           | `.qa-layout` grid + `<aside class="conv-sidebar">` 会话列表 + chat.js 加载顺序调整        |
| `web/static/js/qa.js`             | 发送 `payload.conversation_id`；处理 `start`/`done` 事件同步 chat.js                       |
| `web/static/js/settings.js`       | profile load/save handler                                                                 |
| `web/static/css/pages.css`        | `.qa-layout` / `.conv-sidebar` / `.conv-item` 样式                                       |

### 关键决策（Q11–Q16 结论）
- **Q11 摘要 LLM**：用主对话模型（同 controller_model）做 summary，避免新增一个 chat-completion 配额
- **Q13 触发条件**：`message_count ≥ 50` **OR** `tokens_used ≥ 0.7 × controller_model.context_window`（任一满足即触发）
- **Q15 自动标题**：首轮 user message 前 30 字（超过加 …）；空时给"新对话"
- **Q16 旧数据**：保留只读，老会话列表展示但不允许切换（待 M2 引入 conversation 迁移工具时再补）

### 测试结果
```
$ cd g:/project/literature_agent_v0.2
$ python -m unittest tests.test_m1 -v
Ran 22 tests in 21.5s
OK
```

E2E 冒烟（手动）：
- 关闭浏览器 → 重新登录 → 上一会话的标题/消息仍在侧栏（依赖 M2 cookie 持久化，**部分支持**）
- LLM 看到最近 12 条历史：前端发送 `history` + 后端 `selected_messages` 双管齐下
- 会话达 50 条或 token 触发 → `conversations.summary` 自动写入（异步，不阻塞 SSE）
- admin 触发 reset → 拿到 token → 用户访问 `/reset-password?token=...` → 设新密码 → 可登录

### 安全注意事项
1. **IDOR**：所有 conversations/messages 路由用 `_load_owned_conv(db, conv_id, user_id)` 做行级过滤
2. **密码重置 token**：32-byte `secrets.token_urlsafe(32)` + `expires_at=now+24h` + `used_at` 单次使用
3. **admin 自操作保护**：admin 重置/停用/改自己的 role → 400，避免误操作锁死
4. **`/admin/users` 页面 vs `/admin/api/*`**：前者非 admin 访问 302 到 dashboard，后者 403 JSON，避免泄露"该路径存在"

### Pending (留给后续 M)
- [ ] **M1.x** 短期窗口超出 12 条时截断（已 partial：limit=12 控制，但 summary 后旧消息不删）
- [x] **M1.x** token 估算改用 tiktoken ✅ 已完成（cl100k_base；web/routes/qa.py:_estimate_tokens）
- [ ] **M1.x** 前端 IndexedDB 持久化（Q16 暂不接入，待 M2 客户端存储方案定）
- [ ] **M2** 会话列表分页（`limit=50`）和按时间筛选
- [ ] **M2** 多标签登录的 `ActiveSession` 接入（已建表，未启用）

---

## [M2] QA 真流式 + 首字延迟 + 打字机  (2026-08-30)

### 验收清单
| ID    | 验收项                                                                | 结果 |
|-------|-----------------------------------------------------------------------|------|
| P0-1  | 真流式：MainController.stream_run 走 ChatOpenAI.astream              | ✅    |
| P0-1  | SSE 协议事件齐全：start / decision / target / retrieval_results / plan / tool / delta / clarification / error / done | ✅    |
| P1-1  | 打字机光标：流式期间 `.typing-cursor` 闪烁，`done` 后移除            | ✅    |
| P1-1  | 占位气泡："正在思考..." + 光标，首 delta 到达立即替换                  | ✅    |
| P1-2  | decision 事件按 intent 着色（retrieval=info / reading=success / comparison=warn / chitchat=info / unknown=error） | ✅    |
| P1-4  | rAF 节流的滚动跟随 + 距底 > 50px 显示 ↓ 跳到底部按钮                  | ✅    |
| P2-3  | KaTeX 替换 MathJax；后端 LLM prompt 强制 `\(...\)` / `\[...\]` 包裹    | ✅    |
| 异常  | LLM 断流/异常 → yield error 事件 + 仍 yield done（partial 保留）     | ✅    |
| 子任务 | plan-and-execute 每步 emit tool 事件（reader / code_reader / synthesizer running/done/failed） | ✅    |

### 新增文件
| 路径                                              | 作用                                                                       |
|---------------------------------------------------|----------------------------------------------------------------------------|
| `tests/test_streaming_qa.py`                      | 10 个验收用例（safe_astream / stream_run 事件顺序 / SSE 协议 / KaTeX prompt / plan 流式 / 异常恢复） |

### 修改文件
| 路径                              | 变更摘要                                                                                  |
|-----------------------------------|-------------------------------------------------------------------------------------------|
| `core/llm_client.py`              | `ChatOpenAI(streaming=True)`；新增 `safe_astream()` 异步迭代 + `_coerce_content()` 兼容 `str` / `list[dict]` 两种 chunk.content |
| `agents/main_controller.py`       | 新增 `async stream_run()` + `_stream_route_retrieval` / `_reading` / `_comparison` / `_stream_chitchat`；`on_tool` / `on_delta` 回调；所有 prompt 末尾追加 `MATH_NOTE` |
| `workflow/plan_execute.py`        | 新增 `stream_execute_single_reading` / `_plan` / `_comparison` + `_stream_synthesize_*`；保留旧同步 `execute_*` 给非流式 JSON 模式 |
| `web/routes/qa.py`                | `_stream_response` 改用 `MainController.stream_run` 异步生成器；同步 JSON 模式保留旧 `Backend.ask` 路径 |
| `web/templates/base.html`         | KaTeX CSS/JS CDN 替换 MathJax                                                              |
| `web/static/js/main.js`           | 新增 `window.renderKatex()`（按 data-katex-pending 选择性渲染）；`renderMath` 走 KaTeX |
| `web/static/js/qa.js`             | `formatAssistant(text, {streaming, placeholder})`；新增 `showIntentBanner` / `showToolProgress` / `smartScrollToBottom` + jump-to-bottom 按钮 + rAF 节流 |
| `web/static/css/pages.css`        | `.typing-cursor` 闪烁动画、`.thinking-placeholder`、`.jump-to-bottom`、`.route-banner.success`、KaTeX 占位样式 |

### 关键决策（来自 M2 启动前的 AskUserQuestion）
- **P2-3 公式方案**：**KaTeX 替换 MathJax**（CDN 加载，无构建步骤；后端 LLM prompt 切到 `\(...\)` / `\[...\]`；前端 `renderKatex` 选择性渲染 `data-katex-pending` 占位）
- **中间事件**：**暴露每个子任务**（tool events for reader / code_reader / synthesizer）+ synthesizer 走 astream
- **首字延迟**：**占位气泡 + 打字机**（immediate "正在思考..." + 闪烁光标；首 delta 到达即替换为实际文本）
- **错误处理**：**yield error + done**（partial 保留；不报错；不重试；给用户明确反馈）

### 测试结果
```
$ python -m unittest tests.test_m1 tests.test_streaming_qa -v
Ran 32 tests in 22.0s
OK
```

E2E 冒烟（手动）：
- 启动 → 进入 `/qa` → 发"你好" → 50ms 内看到"正在思考..." + 闪烁光标 → 首 token 200~500ms 后开始填入
- 鼠标向上滚动 → "↓ 跳到底部" 按钮出现 → 点 → 跳回最新
- 选 2 篇文献做"对比" → banner 颜色变黄；tool 事件显示 reader/code_reader/synthesizer 状态
- 发包含 `$x^2$` 的提问 → LLM 不再输出（已 prompt 改为 `\(x^2\)`），前端 KaTeX 实时渲染
- 故意把 controller_model 的 api_key 改错 → 流式断流 → 气泡显示"⚠ ..."，banner 显示红色 error，partial 内容保留，不报错

### 安全注意事项
1. **错误事件不泄露栈**：`_sse error` 只发 `{message, code}`，不含 traceback
2. **done 永远最后一个**：`finally` 块兜底发 done，避免 SSE 连接挂起

### Pending (留给后续 M)
- [x] **M2.x** 流式期间 loading 状态显示 ✅ 已部分实现（qa-send disable + qa-status="生成中..."）
- [x] **M2.x** KaTeX 渲染失败的 fallback ✅ 已完成（data-katex-retry 标记 + 库加载后自动重试）
- [ ] **M3** 流式 SSE 的 backpressure（高频 token 时主动 yield sleep 让浏览器喘气）

---

## [M3] papers.js UI 完备 + 公式图片  (2026-08-30)

### 验收清单
| ID    | 验收项                                                                | 结果 |
|-------|-----------------------------------------------------------------------|------|
| P0-3  | 详解按钮真调 `/papers/api/parse {filename}`，生成 _detail.md            | ✅    |
| P0-4  | 拉取代码成功后 paper list 立刻 refreshPapers + renderList                | ✅    |
| P0-5  | `state.busy: Set<action>` 每按钮独立忙闲（parse/scan/pull/parse-pdf/upload） | ✅    |
| P0-6  | 上传失败 errors 字段透传到 `showUploadResult`（HTML 列表）              | ✅    |
| P1-3  | 澄清表单提交后整张 `.is-loading` + 禁用全部 input + spinner                | ✅    |
| P1-5  | `run_job(supports_progress=True)` + `progress_cb` 透传 + 前端 `pollJob` 实时刷进度 | ✅    |
| P1-6  | Markdown CDN 升级：markdown-it@14.1.0；CDN 失败时回退自实现               | ✅    |
| P1-7  | `/papers/api/asset/<stem>/<path>` 路由 + 路径穿越防御 + key-data 渲染 `<img>` | ✅    |
| P1-8  | PDF.js 替换 iframe；翻页 + 缩放控件；CDN 失败时回退 iframe                | ✅    |
| P1-9  | settings 三块 model 配置 `{% if is_admin %}` 隐藏；后端 POST 403 兜底     | ✅    |
| A-3   | HTTPS 强制：env `LIT_AGENT_REQUIRE_HTTPS=1` → abort(400)；默认仅 WARN 日志 | ✅    |

### 新增文件
| 路径                                              | 作用                                                                       |
|---------------------------------------------------|----------------------------------------------------------------------------|
| `tests/test_m3.py`                                | 14 个验收用例（busy Set / parse per-paper / progress_cb / asset 路径穿越 / settings 隐藏 / HTTPS） |

### 修改文件
| 路径                              | 变更摘要                                                                                  |
|-----------------------------------|-------------------------------------------------------------------------------------------|
| `web/app.py`                      | 新增 `_enforce_https` before_request：`LIT_AGENT_REQUIRE_HTTPS=1` 严格模式 abort(400)，默认 WARN 日志 |
| `web/backend.py`                  | `run_job(fn, *, supports_progress=False)`：当 True 时把 `progress_cb(cur,total,msg)` 注入 fn；完成后强制 progress=100 |
| `web/routes/papers.py`            | `/api/asset/<stem>/<path>` 新路由（路径穿越防御）；`/api/parse` 接受 per-paper body；scan/parse-pdf 注入 progress_cb |
| `web/templates/base.html`         | 新增 markdown-it@14.1.0 CDN                                                                |
| `web/templates/papers.html`       | `extra_head` 块加载 PDF.js@3.11.174 (mjs)                                                  |
| `web/templates/settings.html`     | `{% if is_admin %}` 包 controller/reader/coder 三块；非 admin 看只读提示 + 当前模型名        |
| `web/static/js/papers.js`         | `state.busy: Set<action>` + `setBusy/isBusy/refreshActionButtons`；真调 `/papers/api/parse`；pull 后 refreshPapers；upload errors 走 `showUploadResult`；`renderMarkdown` 优先 markdown-it CDN（带 fallback）；`renderPdfWithPdfJs` 翻页 + 缩放；`renderKeyData` 渲染 `<img>` |
| `web/static/js/qa.js`             | `buildClarificationForm` 提交后整张 `.is-loading` + 禁用 input                            |
| `web/static/js/settings.js`       | PATCH payload 按 `has(id)` 决定是否包含 model 三块                                          |
| `web/static/css/pages.css`        | `.btn.is-loading` spinner；`.pdfjs-toolbar` 工具栏；`.clarification-form.is-loading` 锁定样式 |
| `tests/test_auth_mysql.py`        | `setUpClass` 临时把 `.env` 改名 → 避免本地 `.env` 污染 `_resolve_secret_key` 兜底分支        |

### 关键决策（来自 M3 启动前的 AskUserQuestion）
- **P1-6 Markdown 渲染**：**JS markdown-it CDN 动态渲染**（CDN 失败 → 自实现 fallback）
- **P0-5 state.busy 拆分**：**每按钮独立 busy**（Set<action>，上传期间全局屏蔽其它）
- **A-3 HTTPS 强制**：**env 控制 + warn**（默认 WARN 日志；`LIT_AGENT_REQUIRE_HTTPS=1` 才严格 abort(400)）
- **P1-5 job 进度**：**progress_cb 透传**（`run_job(fn, supports_progress=True)` 注入回调；前端 `pollJob(job_id, onTick)` 实时刷条）

### 测试结果
```
$ python -m unittest tests.test_auth_mysql tests.test_m1 tests.test_streaming_qa tests.test_m3
Ran 61 tests in 36.466s
OK
```

E2E 冒烟（手动）：
- 上传 PDF → "解析"按钮独立 spinner，其它按钮（解析代码/拉取）仍可用
- 点击「详解」 → 后端真调 `/papers/api/parse {filename}` → job 进度从 0 → 100 平滑走动 → KB 中 `has_md=true`
- 选中开源论文 → 「拉取代码」 → 成功后 paper 列表立刻刷新显示 `code_path`
- 进 `/qa` → 问"对比 A 和 B" → 反向澄清表单 → 提交后整张卡片半透明 + spinner，无重复提交
- 关键数据 → 选中文献 → 看到 PDF 解析出的图片（`<img src="/papers/api/asset/.../fig.png">`）
- 设置页用普通账号登录 → 三个 model 字段消失，只显示"当前账号为普通用户，模型配置仅管理员可见"
- `LIT_AGENT_REQUIRE_HTTPS=1 python -m web.app` → http 请求被 abort(400)；默认仅 WARN

### 安全注意事项
1. **`/api/asset` 路径穿越防御**：`Path.resolve() + relative_to(parsed_root)` 校验，逃逸 → 403
2. **`/api/upload` 文件名校验**：保留现有 `secure_filename`；M3 把 errors 字段展示出来便于用户看到失败原因
3. **settings POST 403 兜底**：非 admin 即使绕过前端，POST 也会被后端拒绝

### Pending (留给后续 M)
- [x] **M3.x** PDF.js 文本搜索 ✅ 已完成（p.streamTextContent + Enter 跳下一匹配）
- [ ] **M3.x** key-data 大图懒加载（当前用 loading="lazy" 即可，多图时再升级）
- [x] **M3.x** progress_cb 在 reader_agent 调用链中透传 ✅ 已完成（5 处 reader.read 全接通）

---

## [M4] 长记忆 + 偏好  (2026-08-30)

### 验收清单
| ID    | 验收项                                                                | 结果 |
|-------|-----------------------------------------------------------------------|------|
| A-10  | `user_profile` 表 + `/settings/api/profile` GET/PATCH（M1.c 已完成） | ✅    |
| A-11  | `conversations.summary` 自动压缩（M1.c）+ `memory_entries` 实体级补充 | ✅    |
| A-12  | `_enrich_with_memory(user_id=N)` 拼长期记忆实体到主控 prompt          | ✅    |
| A-8   | `users.id BIGINT PK`（M0 已完成）                                       | ✅    |
| A-11+ | QA done 后异步触发实体抽取（threading，不阻塞 SSE）                   | ✅    |
| UI    | 设置页"🧠 长期记忆"卡片：列表 / 权重 / 刷新 / 清空                       | ✅    |

### 新增文件
| 路径                                              | 作用                                                                       |
|---------------------------------------------------|----------------------------------------------------------------------------|
| `web/api/memory.py`                               | `extract_memory_sync` / `maybe_extract_memory` / `get_user_memory` / `prune_user_memory` / `memory_to_prompt_chunk` |
| `tests/test_m4.py`                                | 11 个验收用例（model unique / extract_sync / get / prune / prompt_chunk / enrich / API） |

### 修改文件
| 路径                              | 变更摘要                                                                                  |
|-----------------------------------|-------------------------------------------------------------------------------------------|
| `core/models.py`                  | 新增 `MemoryEntry` ORM（id BIGINT PK / kind / content VARCHAR(512) / weight / last_used_at + unique constraint (user_id, kind, content)）+ `MemoryKind` 枚举 |
| `agents/main_controller.py`       | `run()` + `stream_run()` 新增 `user_id` kwarg；`_enrich_with_memory(user_id=...)` 拼 `memory_to_prompt_chunk(user_id)` |
| `web/routes/qa.py`                | 流式 + JSON 两种路径 done 后调 `maybe_extract_memory(conv_id, user_id, recent_n=12)`     |
| `web/routes/settings.py`          | 新增 `GET /settings/api/memory` / `DELETE /settings/api/memory`（清空全部）              |
| `web/templates/settings.html`     | 新增"🧠 长期记忆"卡片（id="memory-card"）+ 列表 / 刷新 / 清空按钮                            |
| `web/static/js/settings.js`       | `loadMemory()` / `clearMemory()` handlers                                                  |
| `web/static/css/pages.css`        | `.memory-list` / `.memory-item` / `.memory-kind-tag` / `.memory-content` / `.memory-weight` |

### 关键决策（M4 启动前的 AskUserQuestion）
- **M4 范围**：**实体级 memory_entries 表**（不是"宣告 M4 已完成"）
  - 新增 paper/topic/param/preference 四类实体抽取
  - settings 页独立卡片展示
  - 主控 prompt 拼入「长期记忆（用户最近常关注）」段落

### 测试结果
```
$ python -m unittest tests.test_auth_mysql tests.test_m1 tests.test_streaming_qa tests.test_m3 tests.test_m4
Ran 72 tests in 44.340s
OK
```

E2E 冒烟（手动）：
- 进 `/qa` → 问"3DGS 是什么" → 完成
- 等几秒 → 进 `/settings` → "🧠 长期记忆" 卡片自动显示 📄 3DGS / 🔍 3D Gaussian Splatting 等条目（带 ×N 权重）
- 再问几次同样主题 → 卡片权重累加
- 再开新会话问"上次的论文" → 主控 LLM 自动从记忆里捞到对应 paper 名
- 清空按钮 → 一键删除所有长期记忆

### 安全注意事项
1. **跨用户隔离**：`get_user_memory(user_id)` / `prune_user_memory(user_id)` 都按 `user_id == X` 过滤，跨用户不可见
2. **content 长度上限**：VARCHAR(512) + `len(content) > 512` 截断，避免恶意长 prompt injection
3. **kind 白名单**：`valid_kinds = {k.value for k in MemoryKind}`，LLM 输出非白名单 kind 直接忽略

### Pending (留给后续 M)
- [ ] **M4.x** 实体级 memory 跨设备同步（当前仅本地 DB）
- [x] **M4.x** 记忆合并 ✅ 已完成（Jaccard ≥ 0.6 触发合并；web/api/memory.py:_try_merge_similar）
- [x] **M4.x** 记忆衰减曲线 ✅ 已完成（半衰期 90 天，weight *= 0.5^(age/halflife)；web/api/memory.py:decay_old_memory）
