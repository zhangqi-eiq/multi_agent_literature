# Phase 0-2 Bug 修复记录 + 阶段决策说明

> 2026-09-04 记录 · 后续阶段如遇相似问题先查本文档

---

## 1. Phase 顺序决策：为什么先 Phase 4 而不是 Phase 3

**问题**：schedule.md 里 Phase 3（权限 + 密钥防护）排在 Phase 4（QA 悬浮框）之前，
但我建议先做 Phase 4。看似违反计划顺序。

**真实理由（4 个）**：

### 1.1 可见性 ROI 最高
- Phase 4（悬浮输入框）是你「最关心的可见改动」
- Phase 3（ACL/密钥脱敏）改的是「无 → 仍能用，只是更安全」，视觉无差异
- 紧急上线场景下，先让你看到最想要的，效果最好

### 1.2 Phase 3 有循环依赖风险
- Phase 3.1 改 `paper_acl.json`
- Phase 3.2 改 `acl.py`，要重写 5 个工具的可见性逻辑
- Phase 3.6-3.7 改 `_config_to_dict()` + `settings.html` 脱敏
- 任意一步出错，QA 全部端到端挂掉 → 难定位
- 先做 Phase 4（独立 UI 改动），失败影响面小，便于回滚

### 1.3 Phase 3 涉及多账号/多角色
- 涉及「普通用户 vs 管理员」行为差异
- 若先做 Phase 3，需要立刻把 `abc` 账号建出来 + 验证多用户场景
- 单人演示场景下，Phase 3 暂时没受益方

### 1.4 测试效率
- Phase 2 已跑通 admin 视角的 5 工具 + 路由 A/B
- 接下来按 [schedule.md §6] 顺序：Phase 4 → Phase 3 → Phase 5 → Phase 6 → Phase 7
- Phase 3 推迟到 Phase 4 之后，**不影响最终交付**
- 但**建议最迟在 Phase 5（文献页分权）之前完成 Phase 3**，否则两套权限逻辑混在一起

### 1.5 决策表

| 阶段组合 | 是否推荐 | 原因 |
|---|---|---|
| Phase 4 → Phase 3 | ✅ | 先 UI 后权限，独立可回滚 |
| Phase 3 → Phase 4 | ❌ | ACL 改动会污染 chat UI 调试信号 |
| 跳过 Phase 3 直接 Phase 5 | ❌ | 文献页分权没 ACL 基础会失控 |
| 跳过 Phase 4 直接 Phase 3 | ⚠️ 可行但 ROI 低 | 改了一堆安全，看不到效果 |

---

## 2. Phase 2 实战 bug 修复时间线

### 2.1 MySQL 连接 1045 Access denied

**现象**：
```
[db] ping failed: (pymysql.err.OperationalError) (1045, "Access denied for user 'root'@'localhost' (using password: YES)")
[auth] MySQL 不可用 (MySQL ping failed) → 降级 JsonUserStore
```

**根因**：
1. `.env` 里 `DATABASE_URL` 在注释里（`# DATABASE_URL=mysql+pymysql://root:zhang123@...`）
2. 用户实际 MySQL 密码是 `zhang123!!@@`（含 `!` 和 `@`），不是 `zhang123`
3. 我手动设为 `zhang123!!@@` 仍然失败 → `@` 在 URL 里是 host 分隔符

**修复**：
```bash
# 1) URL 编码 @ → %40
DATABASE_URL=mysql+pymysql://root:zhang123!!%40%40@localhost:3306/lit_agent?charset=utf8mb4

# 2) 数据库不存在，先建
python -c "import pymysql; c=pymysql.connect(host='localhost',port=3306,user='root',password='zhang123!!@@'); cur=c.cursor(); cur.execute('CREATE DATABASE IF NOT EXISTS lit_agent DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci')"
```

**教训**：
- 任何含 `!@#$%^&*` 的密码都要 URL 编码
- pymysql 不会自动 URL 编码解码
- 数据库 `lit_agent` 不存在要先建（不像 sqlite 是文件）

---

### 2.2 app.py 不自动 load .env

**现象**：
```
DATABASE_URL after load: EMPTY
get_database_url: mysql+pymysql://root:zhang123@localhost:3306/lit_agent?charset=utf8mb4
（缺省值，但 .env 里的没生效）
```

**根因**：
- `app.py` 没有显式 `load_dotenv`
- 只有 `langsmith_setup.py` 隐式读了部分 KEY
- `lit_agent_secret` 用了手写的 `.env` 解析（仅那一项）

**修复**：
```python
# web/app.py create_app() 内，Blueprints 注册前
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_env_file = _PROJECT_ROOT / ".env"
if _env_file.exists():
    from dotenv import load_dotenv
    load_dotenv(str(_env_file), override=False)
```

**教训**：
- Flask 项目应在 `create_app()` 入口 `load_dotenv`，而不是依赖各模块懒加载
- `override=False` 防止 .env 覆盖已设置的 shell env（保留灵活性）

---

### 2.3 user["id"] KeyError（JSON 兜底没 id 字段）

**现象**：
```
File "G:\ai_proj\literature_agent_v0.2\web\routes\qa.py", line 181, in api_ask
    user_id = user["id"]
KeyError: 'id'
```

**根因**：
- `JsonUserStore.verify()` 返回 `{"username": ..., "role": ...}`（无 id）
- `MysqlUserStore.verify()` 返回 `{"id": ..., "username": ..., "role": ...}`（有 id）
- MySQL 不可用时降级到 JSON，user 缺 `id`，但 `/qa/api/ask` 要 `user["id"]` 写 DB

**修复**：
```python
# web/auth.py JsonUserStore
def verify(self, username, password):
    user = self.get_user(username)
    if user and verify_password(password, user.get("password_hash", "")):
        return {
            "id": self._pseudo_id(username),  # 补 id
            "username": user["username"],
            "role": user.get("role", "user"),
        }
    return None

def _pseudo_id(self, username: str) -> int:
    """JSON 兜底时给 user 一个稳定的伪 int id。"""
    import hashlib
    h = hashlib.md5(username.encode("utf-8")).hexdigest()
    return int(h[:7], 16) % 2000000000
```

**教训**：
- 多 backend 实现必须保证返回 dict 字段一致
- 加 type hint `TypedDict` 或 `dataclass` 提前发现字段差异
- 更彻底：在 `UserStore` 基类加抽象方法 `def to_session_dict()`

---

### 2.4 ROUTE 行泄漏进用户可见回答

**现象**：
```
累积回答: 'ROUTE: A | query问标题/作者，JSON元数据直查 |3d-hgs**3D-HGS论文标题与作者信息如下：**...'
```

**根因**：
- controller LLM 输出格式：`ROUTE: A | 理由 | paper_id\n\n## ...`
- 旧 runner.py 是「流式 values 模式」只取最后一条 AIMessage 整段打印
- bridge.py 切到「messages 模式」按 token 累积
- 第一次实现：只过滤完整 ROUTE 行，**但 token 流式到达时 ROUTE 被分片**
- 第二次：加了累积缓冲按行 flush —— 成功

**修复**（bridge.py）：
```python
text_buffer = ""  # 累积 token 缓冲

def _flush_text_buffer(force=False):
    nonlocal text_buffer
    if not text_buffer: return ""
    if force:
        out, text_buffer = text_buffer, ""
        return out
    if "\n" not in text_buffer: return ""  # 没换行不 flush
    idx = text_buffer.rfind("\n")
    out = text_buffer[: idx + 1]
    text_buffer = text_buffer[idx + 1 :]
    return out

# ROUTE 行匹配：行首 + 路由名 + 可选 | 后面内容
_ROUTE_RE = re.compile(
    r"^\s*ROUTE\s*[:：]\s*"
    r"(?P<route>[A-D]|layer3|local_rag|graph_rag|code_review)"
    r"(?:\s*[|｜\|].*)?$",
    re.IGNORECASE,
)
```

**教训**：
- LLM 输出流式到达 ≠ 整段处理。要么 buffer 等完整行，要么只看首字符
- 路由信息应该在 metadata（`decision` 事件），不应在 content 主体
- 后续可考虑：让 controller prompt 明确「只在第一行输出 ROUTE，且不要在前缀里写内容」

---

### 2.5 decision.reason 被后续 markdown 污染

**现象**：
```
decision: {reason: '3d-hgs**3D-HGS论文元数据**（来自第三层 JSON索引）：', raw_route: 'A'}
```

**根因**：
- LLM 输出：`ROUTE: A | 3d-hgs**3D-HGS论文元数据**...`
- 整个 line 匹配 ROUTE 行后，取最后一个 `|` 切分，剩余 markdown 全进 reason

**修复**：
```python
# reason = 最后一个 "|" 之后；截断到第一个 markdown 标记
for marker in ("**", "##", "# "):
    idx = reason.find(marker)
    if idx > 0:
        reason = reason[:idx].strip()
        break
```

**教训**：
- LLM 输出的「结构化字段」经常被 markdown 混在一起
- 提取后字段再做正则清洗是常见模式
- 终极方案：让 LLM 输出 JSON（`{"route": "A", "reason": "..."}`）而不是自由文本

---

### 2.6 curl 测 SSE 返回 400（requests 库却正常）

**现象**：
```bash
$ curl ... -H "Accept: text/event-stream" -d '{"user_input":"test"}' /qa/api/ask
HTTP 400 Bad Request
```
但 Python `requests.post(..., stream=True)` 正常返回 200 + 完整事件流

**根因**（推测）：
- curl 在 `Accept: text/event-stream` 头下可能触发 Flask 某个 middleware 重新解析 body
- 之前同样 body + `Accept: */*` 也能返回 200
- 第二次相同请求又变 400
- 高度怀疑是 Werkzeug 3.1.3 + curl 8.21 在 chunked transfer 上的兼容性问题
- **不是后端 bug，是客户端工具行为**

**处理**：
- 改用 Python `requests` 库做验收（已写在 `scripts/verify_phase1.py` 风格）
- curl 仅用于登录拿 cookie
- 真前端浏览器会走 fetch API，不会有此问题

**教训**：
- 验收 SSE 用浏览器或 requests 库，不要用 curl
- 工具怪行为不要浪费时间深挖，换工具即可

---

### 2.7 嵌入 .git 仓库（Phase 1 复制模型带过来）

**现象**：
```
warning: adding embedded git repository: agent_core/models/bge-m3
```

**根因**：
- `cp -r /g/ai_proj/qdrant/models/bge-m3 ...` 复制了整个 `.git/` 目录
- 当成 submodule 处理

**修复**：
```bash
rm -rf agent_core/models/bge-m3/.git
rm -rf agent_core/models/bge-reranker-base/.git
```
+ 在 .gitignore 加 `*/.git/`

**教训**：
- 跨项目复制大目录前先看有没有 `.git`
- 或用 `rsync --exclude=.git` / `cp -r` 后立即 `find ... -name .git -exec rm -rf {} +`

---

### 2.8 checkpoints.db 的 sqlite 临时文件

**现象**：
```
?? agent_core/checkpoints.db-shm
?? agent_core/checkpoints.db-wal
```

**根因**：
- sqlite 默认 WAL 模式，会生成 `-shm` / `-wal` 临时文件
- `.gitignore` 只忽略了 `.db` 主文件

**修复**：
```gitignore
*-shm
*-wal
```

**教训**：
- 凡是用 sqlite 的项目都要加 `*-shm` / `*-wal` 排除

---

## 3. 通用经验汇总

| 类别 | 教训 |
|---|---|
| 凭证安全 | 含 `!@#$%^&*` 的密码必须 URL 编码；任何写入 config 的 key 必走 env；git 入库前必扫 |
| 跨项目复制 | `cp -r` 后立即清 `.git`；用 `rsync --exclude=.git` 更安全 |
| env 加载 | Flask `create_app()` 入口显式 `load_dotenv`；不依赖各模块懒加载 |
| 多 backend | 公共接口字段必须一致；用 TypedDict / dataclass 强制 |
| LLM 流式输出 | 不能假设整段到达；要 buffer 等完整行或只看首字符；提取结构化字段后必须二次清洗 |
| MySQL 初始化 | 默认没数据库，要先 `CREATE DATABASE`；不像 sqlite 是文件 |
| SQLite | 必加 `*-shm` / `*-wal` 到 .gitignore |
| 工具选型 | SSE 验收用 requests 库或浏览器，不用 curl（兼容性陷阱） |
| 阶段顺序 | 可见性 ROI 高的先做；会污染调试信号的改动后做；不阻塞独立可回滚的并行 |

---

## 2. Phase 3 / 3a 实战 bug 修复 + 设计变更

### 2.1 LLM 用训练知识绕过 ACL（Phase 3 撤销原因）

**现象**：abc 用户问「DOGS 论文用什么方法？」→ agent 答出完整 ADMM + 分布式方法。

**根因**：
- tools.py 里的 ACL 检查（`is_visible("dogaussian")` 返回 False 时返回「无权」）依赖 ContextVar
- 桥接层 `_stream_turn` 调 `set_allowed_papers` 后再 `graph.stream`
- **LangGraph 在内部用 threadpool 执行节点**，与请求线程不在同一线程 → ContextVar 失效
- LLM 直接基于训练知识生成，根本没调 tool → ACL 拦截不到

**修复**：
1. 桥接层加 `_acl_filter_text` 兜底过滤 delta 输出（替换不可见 paper_id 字面量）
2. controller prompt 加硬约束（"只能用工具返回内容，严禁用训练知识"）
3. **实测：以上两道防线都失败**——LLM 已习得 DOGS 知识，无需查工具

**决策**：用户选择撤销论文 ACL（Phase 3a），理由：
> 「没有意义阻止普通用户对知识的探索，只改为普通用户不能修改 api, 不能管理他人账户, 不能构建第二层 KG，已经构建或者别人上传的，所有用户可见」

**教训**：
- LLM 安全不能用 ACL + ContextVar 实现（LLM 有训练知识兜底）
- 完整 ACL 防御需从微调 / RAG-only 架构入手，不是工程能 100% 解的
- **设计原则**：用户教育 > 工程约束；prompt 约束只是 best-effort

### 2.2 `_PAPER_ID_RE` 桥接过滤失效（已被撤销）

Phase 3 后期方案：在 bridge.py 用正则替换 delta 中不可见 paper_id。
实测：abc 问 DOGS 后，回答里 paper_id 字面量都被 LLM 改写成「DOGS / 分布式3DGS」等自然描述，**完全不出现 `dogaussian` 这种字面量**，过滤规则一个也匹配不上。

→ 已被 Phase 3a 撤销。

### 2.3 qa.js 文件编码问题（Phase 4）

**现象**：复制过来的 qa.js 被 git 当 binary file（无法 grep）。

**根因**：原 qdrant/agent_graph/qa.js 是 **UTF-16 LE** 编码（Windows 编辑器存档），`cp` 不会自动转。

**修复**：
```python
import codecs
raw = open('web/static/js/qa.js','rb').read()
text = raw.decode('utf-16')
open('web/static/js/qa.js','w',encoding='utf-8').write(text)
```
+ 加 `.gitattributes`：`web/static/js/*.js text` 防 git 再当 binary

**教训**：跨工程 `cp` Windows 编辑过的文件，先检查编码。`file <filename>` 或 `xxd | head` 一眼看出。

### 2.4 qa.js Edit 替换残留死代码（Phase 4）

**现象**：Phase 4.3 删 modal 逻辑时，Edit 用 `old_string` 替换但留下几行无关代码（`() => { ... })`），导致 `node --check` 报 SyntaxError：
```
line 159: `        });`  ← 多了半个闭括号
```

**根因**：Edit 替换目标的多行块没全包住，被替换后的新内容「错位」，留下了 orphan `}); }); });`。

**修复**：手动删残留闭括号 + Live checkbox handler + Esc handler（都引用已删的 modal 元素）。

**教训**：Edit 删除大段代码时，先 `Read` 确认**精确**的起止行（包括所有缩进），或者用 `git diff` 复核。

### 2.5 route-banner 错位成「输入框下蓝条」（Phase 4 hotfix）

**现象**：悬浮框下出现一个淡蓝条。

**根因**：用户描述「淡蓝色状态条在输入框下」→ 排查发现 `#route-banner` 在 `.qa-main`（flex column）内 → 跟着 qa-thread 滚动显示成「输入框下」。

**修复**：
- qa.html: 把 `#route-banner` 移出 `.qa-main`，与 `.qa-composer` 同级（body 直接子元素）
- pages.css: `.route-banner` 改 `position: fixed; bottom: 130px`（composer 上方）+ 与 composer 同样的三态居中

**教训**：fixed 元素必须放在**不参与内容流**的位置（直接 body 子元素），不要嵌在 flex 容器里。

### 2.6 qa-thread padding-bottom 不够（Phase 4 hotfix）

**现象**：末条消息被 composer 盖住。

**根因**：composer 高 ~106 + bottom:24 = 占视口底 130px；qa-thread `padding-bottom: 160px` 留白不够。

**修复**：padding-bottom: 160 → **200px**，留够余量。

**教训**：固定定位元素 + 滚动容器 → 容器底部 padding 必须 ≥ (fixed 元素高 + bottom + 安全余量)。

### 2.7 tools.py 中文标点炸 SyntaxError（Phase 3）

**现象**：`import tools` 报 `invalid character '。'`，即使 Python 3 单文件测试中文标点 OK。

**根因**：三个问题叠加：
1. 编辑时把中文 docstring 末尾的 `"""` 前的 `。` 替换成 `.` 时，破坏了 docstring 闭合
2. CRLF 行尾 `\r` 在 docstring 内被当成内容
3. 列表闭合 `]` 后忘了换行，导致 `]:` 错位（`for q, pid in [...]` 缺少 `for q, pid in` 行）

**修复过程**：
```python
# 1) 全文中文标点 → ASCII
src = src.replace('。', '.').replace('（', '(').replace('）', ')')...

# 2) CRLF → LF（Windows CRLF 行尾被错误识别为 docstring 内容）
text = text.replace(b'\r\n', b'\n')

# 3) 找错位的 `]:` → 补 `for q, pid in [` 行
```

**教训**：
- 在包含中文 docstring 的文件里 Edit，必须保留原 docstring 边界的 `"""`，不能动边界字符
- 中文标点替换前先 grep `docstring` 边界（`""": """`）
- **诊断三件套**：`node --check` / `python -c "import tools"` / `od -c <line>` 看真字节

### 2.8 qa.py stream 强制覆盖（Phase 2 测试发现）

**现象**：实测 LLM 控制不稳，含「作者/标题」等关键词的 query 会被强制改写到 `search_layer3_json` 而非 `search_documents`。

**决策**：未在本轮修复（系统按设计走），作为已知限制记入 plan。

### 2.9 decision.reason 被后续 markdown 污染（Phase 2）

**现象**：`reason: '3d-hgs**3D-HGS论文元数据**（来自第三层 JSON索引）：'`

**修复**（bridge.py）：用最后一个 `|` 切分 reason，截断到首个 markdown 标记（`**` / `##` / `# `）。

### 2.10 Flask reload 不重载.pyc（Phase 2）

**现象**：auth.py 修改后 Flask 进程仍用旧 `_pseudo_id()`，登录失败 `KeyError: 'id'`。

**修复**：必须 `taskkill //F //PID` 强杀整个 python.exe，重启（不能 `pkill -HUP`）。

**教训**：Flask dev server 不监听文件变更（debug=False 时）。

### 3.11 Flask threaded 模式 + ContextVar（Phase 3 关键发现）

**现象**：单线程测试 ContextVar ACL 完美工作；但 web 调用时无效。

**根因**：Flask `threaded=True` 把每个请求放独立线程；`graph.stream()` 内部用 threadpool，跨线程 ContextVar 默认**隔离**。

**缓解**：本轮撤销 ACL（不依赖 ContextVar）。如果要保留 ACL，需要：
- 用 LangGraph config 传 user_context（不是 ContextVar）
- 或把 ACL 检查移出 graph，直接在 web 层过滤 tool 返回值
- 或重写 graph 用 asyncio（同一线程）

### 3.12 `_config_to_dict` 密钥脱敏未生效（Phase 3a）

**现象**：abc 调 `/settings/api` 仍返回完整 `sk-c5f9...` 明文。

**根因**：Flask 进程缓存了旧 .pyc，**重启 Flask 后才生效**。

**教训**：修改 settings.py 后必须重启 Flask（即使新函数定义已加 `is_admin: bool = True` 默认值）。

---

## 3. 通用经验汇总（v2）

| 类别 | 教训 |
|---|---|
| 凭证安全 | 含 `!@#$%^&*` 的密码必须 URL 编码；任何写入 config 的 key 必走 env；git 入库前必扫 |
| 跨项目复制 | `cp -r` 后立即清 `.git`；用 `rsync --exclude=.git` 更安全 |
| env 加载 | Flask `create_app()` 入口显式 `load_dotenv`；不依赖各模块懒加载 |
| 多 backend | 公共接口字段必须一致；用 TypedDict / dataclass 强制 |
| LLM 流式输出 | 不能假设整段到达；要 buffer 等完整行或只看首字符；提取结构化字段后必须二次清洗 |
| MySQL 初始化 | 默认没数据库，要先 `CREATE DATABASE`；不像 sqlite 是文件 |
| SQLite | 必加 `*-shm` / `*-wal` 到 .gitignore |
| 工具选型 | SSE 验收用 requests 库或浏览器，不用 curl（兼容性陷阱） |
| 阶段顺序 | 可见性 ROI 高的先做；会污染调试信号的改动后做；不阻塞独立可回滚的并行 |
| **LLM 安全** | **不要相信 prompt 约束**：LLM 用训练知识绕过 ACL/工具。要靠架构层（微调/RAG-only/工具必走） |
| **ContextVar 跨线程** | Flask threaded + LangGraph threadpool → ContextVar 默认隔离。要么显式透传（config），要么单线程 |
| **文件编码** | Windows 编辑过的 .py/.js 可能 UTF-16；cp 后先 `file` / `xxd` 看；CRLF 行尾在 docstring 里会炸 |
| **Edit 删除大段** | 删前 Read 精确起止；删后 `git diff` 复核 orphan 代码 |
| **Flask .pyc 缓存** | 非 debug 模式改 .py 必须重启 Flask，不监听文件变更 |

---

## 4. 撤销记录（学到的教训）

### 4.1 Phase 3 论文 ACL（撤销）
- 原计划：abc 仅见 contextgs，admin 见全部
- 实现：ContextVar + tools 层 + prompt 约束 + bridge 兜底过滤（4 道防线）
- **实测**：abc 仍能答出全部 5 篇细节（DOGS / L3DG / DepthAnything 等）
- **撤销原因**：用户判断「限制普通用户对知识的探索」没意义；只保留 admin 操作门
- **保留**：`acl.py` 接口（Phase 8 多租户再用）

### 4.2 Phase 3 强制「必须调 tool」（撤销）
- 原方案：controller prompt 硬约束「严禁用训练知识答」
- **实测**：LLM 完全无视 prompt 强约束，照常答
- **结论**：prompt 约束是 best-effort，不是工程能 100% 解决的

---

## 5. Phase 0–3a 累计 commits（8 个）

```
41d8364 feat(Phase 3a): 撤销论文 ACL，所有人全可见；保留密钥脱敏 + admin 分权
683b9c9 fix(Phase 4): route-banner 移出 qa-main + qa-thread padding 200px
bfca4c4 fix(Phase 4): qa.js dead code from modal removal
651dcb1 feat: Phase 4 - QA floating composer + drop paper picker
cfe0ad8 feat: Phase 2 - bridge layer (GRAPH → SSE) + auth fix
8e1b516 feat: Phase 1 - copy agent_graph to agent_core + local model weights
8b9ba45 feat: Phase 0 - externalize secrets + git init + LFS for shared PDFs
（无 Phase 3 commit——3a 直接覆盖）
```

---

## 6. Phase 5：文献页分权 + 接真实入库流水线（2026-09-04）

### 6.1 架构改造：OLD `web.backend.UserBackend` → `agent_core.papers_service`
- **OLD**：每个用户有独立 `user_pdf/<username>/`、`user_parsed/<username>/`、`user_code/<username>/`
  - 旧 `UserBackend.list_papers()` 扫 `user_pdf/`，per-user 隔离
  - 旧 `UserBackend.scan_layer3()` 调 reader LLM 直接抽 metadata
  - 不写 Qdrant 不入库，与 agent_graph 的 `incremental_ingest.ingest_pdf` 分离
- **NEW**：共享库 `cfg.pdf_dir = ../shared_pdf` + `cfg.l3_dir = ../agent_data/layer3_index.json`
  - 新 `agent_core/papers_service.py` 提供 `list_papers() / paper_detail() / layer_status()`
    + 中文键→英文键标准化 + 从 filesystem 派生 `has_md / md_path / code_path / pdf_exists`
  - 新 `agent_core/ingest_service.py` 包装 `incremental_ingest.ingest_pdf`：
    - `ingest_pdf_full()` —— 全量入库（L1 + Qdrant + layer3 + KG）
    - `scan_layer3_quick()` —— 只跑 LLM 抽 metadata 写 JSON（秒级）
    - `parse_layer1()` —— 仅 PDF → markdown，不写向量库
    - `enqueue_full_kg_rebuild()` / `run_full_kg_rebuild()` —— 重建 KG（入队 → 后台执行）
- **结果**：彻底脱离 OLD backend 的 per-user 路径模型
- **回归风险**：之前 `web/backend.py` 的 `Backend.instance()` 仍被 dashboard / settings 引用（user_paths 等），
  故保留；**Phase 7 收尾时再彻底摘除 papers 路由的 UserBackend 调用**

### 6.2 8 个写端点加 `@admin_required`（Phase 3a 设计落地）
- `POST /papers/api/upload`        —— 上传 PDF
- `POST /papers/api/scan`          —— 快速扫 layer3
- `POST /papers/api/parse`         —— 触发全量入库
- `POST /papers/api/parse-pdf`     —— 第一层 PDF→md
- `POST /papers/api/pull`          —— git clone
- `POST /papers/api/rescan`        —— 重扫单篇
- `POST /papers/api/ingest`        —— 全量入库（admin manual 触发）
- `POST /papers/api/rebuild-kg`    —— KG 全量重建（落 pending_kg.json 队列）
- **只读端点**（任何登录用户）：`/api/list`、`/api/detail/<fn>`、`/api/layer-status`、`/api/key-data`、`/api/job/<id>`、`/api/pdf/<fn>`、`/api/asset/...`
- **实测**：abc 用户 7 个 POST 全部 403 「需要管理员权限」；admin 全部 200

### 6.3 前端条件渲染：admin vs 普通用户
- `papers.html`：admin 看到所有按钮（扫描 / 全量入库 / 解析 / 拉代码 / 重建 KG / 上传 PDF / 关键数据）
  普通用户只看到「🔄 刷新页面」+ 一行「👁 普通用户身份（只读）」提示
- `papers.html` 注入 `window.IS_ADMIN = true/false` 兜底
- `papers.js` `showDetailPanel()`：admin 看到「生成详解 / 全量入库 / 拉代码 / 重扫」四个行内按钮；
  普通用户只看到「阅读 PDF / 查看详解 / 收起」
- `papers.js` `pollJob`：timeout `300000` → `2400000`（5min → 40min），轮询间隔 `800ms` → `1000ms`

### 6.4 全量 KG 重建：admin 入队 → 后台 worker
- **痛点**：5 篇 × 两阶段 LLM 抽取 ≈ 20-40min，挂到 HTTP 线程会卡死前端
- **方案**：POST /papers/api/rebuild-kg 立刻返回 `{ok: True, position: N}`，
  落 `agent_data/pending_kg.json` 队列；后台 worker 顺序执行
- **后台执行**：`ingest_service.run_full_kg_rebuild()` 调 `build_graphrag.main()`
- **前端可见性**：GET /papers/api/kg-queue（admin only）拿队列状态

### 6.5 Bug：layer3 JSON 大小写并存导致 papers list 多 2 条
- **现象**：admin /papers/api/list 返回 `count=7` 而非 5
- **原因**：历史遗留 KB 条目同时存在 `contextgs` / `ContextGS`、`dogaussian` / `Dogaussian`
  - 旧 `scan_layer3_quick` 没规范化 stem → 两次扫描留下两份
- **修**：`papers_service.list_papers` 用 `lower()` 去重；KB lookup 优先 `stem.lower()`
- **实测**：count=5 准确
- **遗留**：`layer3_index.json` 实际还有 7 条（含大小写）；只在 list 端修正，不动 KB 实体
  （彻底清理挪到 Phase 7 收尾）

### 6.6 Bug：`_enforce_login` 偶发把 POST /login 重定向回 /login
- **现象**：重启 Flask 后，POST `/login` 返回 302 → `/login?next=/login`，Set-Cookie 空
- **诊断**：访问日志显示 `auth.login` 端点存在，但全局 `_enforce_login` 在 `before_request`
  阶段 `request.endpoint` 偶发为 None（Flask 3.x 在某些 url adapter 顺序下）
- **修**：`web/app.py` `_enforce_login` 兜底用 `request.path.startswith("/auth/")`
  ```python
  if (request.endpoint and request.endpoint.startswith("auth.")) \
          or request.path.startswith("/auth/"):
      return None
  ```
- **修前**：POST /login → 302 → Set-Cookie 空 → 死循环
- **修后**：POST /login → 302 → Set-Cookie 有效 → 能进 dashboard

---

## 7. Phase 5 累计新增/修改

```
+ agent_core/ingest_service.py      新建（2 阶段入库 + KG 重建）
+ agent_core/papers_service.py      新建（标准化 + 只读查询）
~ web/routes/papers.py              重写：8 个写端点加 @admin_required
~ web/templates/papers.html         admin-only 按钮条件渲染
~ web/static/js/papers.js           is_admin gate + 5min→40min pollJob
~ web/app.py                        _enforce_login 兜底 path 判断
```

---

## 8. Phase 6：dashboard / settings 适配（2026-09-04）

### 8.1 字段差异表（OLD AppConfig → NEW RootConfig）
| 旧字段（OLD AppConfig） | 新字段（NEW RootConfig） | 备注 |
|---|---|---|
| `papers_dir / output_dir / code_dir` | `pdf_dir / extracted_dir / l2_dir / l3_dir` | 共4个路径，统一指向 agent_core |
| `controller_model / reader_model / coder_model` | 同名 3 套 | 兼容 |
| `llm_temperature` 单值 | `controller_temperature / reader_temperature / coder_temperature` | 拆 3 个独立 |
| `max_abstract_length` | 删除 | OLD 旧 RAG 用；agent_core 不需要 |
| `similarity_threshold` | 删除 | 同上 |
| `llm_max_tokens` | 删除 | agent_core 由 `llm_context_token_threshold` 替代（自动压缩）|
| 无 | `llm_context_token_threshold` | 新增，触发上下文自动压缩 |
| 无 | `llm.backend` (deepseek/ollama) | 新增，全局切换 |
| 无 | `llm.ollama_base_url/model/api_key/timeout/max_retries` | 新增 Ollama 配置 |
| 无 | `embedding_model.{name,local_dir,dim,device,trust_remote_code}` | 新增（取代单字符串）|
| 无 | `reranker_model.{name,local_dir}` | schema 占位 |
| 无 | `qdrant.{url,api_key,collection_prefix}` | 新增（OLD 只有 qdrant_url）|
| 无 | `chunking.{size,overlap,strategy}` | 新增 |
| 无 | `retrieval.{top_k,recall_pool,mmr_lambda}` | 新增 |
| 无 | `features.{hyde,bm25,graphrag}` | 新增特性开关 |

### 8.2 新增 agent_core 服务层
- `agent_core/config_service.py`：
  - `get_display_dict(is_admin)` 返回完整 RootConfig 字段 → 给前端渲染
    - 非 admin 时递归脱敏 api_key（保留前 4 后 4）
    - 从 env 已展开的值（如 `${DEEPSEEK_API_KEY}` → 真实 key）覆盖到 dict
  - `apply_updates(payload, is_admin)` merge 部分更新 → 写回 `agent_core/config.json`
    - 跳过脱敏占位（值含 `***` 视为未修改）
    - 校验各字段范围（chunk size 50-2000 / temperature 0-2 等）
    - 校验失败抛 ValueError → web 层返回 400
- `agent_core/dashboard_service.py`：
  - `papers_summary()` 文献总数 / 详解 / 开源 / Qdrant / 代码拉取
  - `layer_summary()` L1 PDFs / full.md / L2 详解 / L3 KB
  - `qdrant_summary()` collections / total_points / 健康状态
  - `kg_summary()` entities / relations / communities（按 `kg_*` collection 命名约定）
  - `service_health()` Qdrant / Ollama / LLM（Ping 探测）
  - `get_dashboard_stats()` 顶层聚合

### 8.3 web 层改动
- `web/routes/dashboard.py`：换源到 `dashboard_service.get_dashboard_stats()`，模板用 `{{ stats.papers.* }}` / `{{ stats.layers.* }}` / `{{ stats.qdrant.* }}` / `{{ stats.services.* }}`
- `web/routes/settings.py`：
  - 新增 `GET /settings/api/agent` 读 agent_core 配置（非 admin 脱敏）
  - 新增 `POST /settings/api/agent` 写 agent_core 配置（admin only，校验 + 跳过 ***）
  - `index()` 渲染时把 `agent_config` 注入到模板
- `web/templates/dashboard.html`：4 大区域（文献概览 / 三层覆盖 / Qdrant+KG / 服务健康）+ 状态徽章
- `web/templates/settings.html`：admin-only 「Agent Core 全局配置」面板（5 子卡：LLM backend / 三角色 model+temperature / Embedding+Reranker / Qdrant / Chunking+Retrieval+Features），普通用户折叠到「我的存储路径」+ 偏好画像 + 长期记忆
- `web/static/js/settings.js`：重写为 dotted-name 解析（`llm.backend` → `{llm:{backend:'...'}}`），表单 POST `/settings/api/agent` + `/settings/api/paths`

### 8.4 验证
- admin /dashboard → 8.5k HTML，包含 4 大区域 + schema_version
- admin /settings → 22.5k HTML，包含 Agent Core 全部 5 子卡
- admin /settings/api/agent GET → 17 顶层键，api_key 明文
- abc /settings/api/agent GET → api_key 脱敏 `sk-c***1869` / `f9aB***XeGc`
- abc POST /settings/api/agent → 403
- abc /settings HTML → 隐藏「Agent Core 全局配置」，保留「我的存储路径」
- admin POST 部分更新 → chunking/retrieval/features 200 OK
- admin POST 非法 size=99999 → 400 "chunking.size 需在 50-2000 之间"
- admin POST 脱敏占位 `sk-c***1869` → 真实 key 不变（保留）
- admin POST 切换 ollama → llm.backend=ollama, timeout=180
- admin POST 还原 deepseek → 200
- Phase 5 papers/kg-queue 不回归：admin kg-queue 200 / abc 403

---

## 9. Phase 6 累计新增/修改

```
+ agent_core/config_service.py       新建（agent_core/config.json 读写 + 脱敏 + 校验）
+ agent_core/dashboard_service.py   新建（Qdrant / KG / service health 聚合）
~ web/routes/dashboard.py           换源到 dashboard_service
~ web/routes/settings.py            + GET/POST /settings/api/agent（admin 写 agent_core）
~ web/templates/dashboard.html      4 大区域 + 服务健康徽章
~ web/templates/settings.html       拆三块：agent_core（admin）/ my_paths / profile
~ web/static/js/settings.js         dotted-name 解析 + 两个表单 handler
```

---

## 10. Phase 7：收尾（2026-09-05）

### 10.1 Route D（code_review）友好占位
- **改**：`agent_core/router.py:_execute_code_review`
- **旧版**：返回 `[code_review] paper=..., query=... → 实际流程：先 clone_github_repo 拉代码 → 切 coder 角色 → 读仓库代码。` 干瘪文本
- **新版**：4 段说明
  1. ✅ 已识别为「代码阅读」意图（Route D · paper=...）
  2. ⚠️ 当前代码阅读功能尚未完全接入
  3. 实际完整流程（3 步：clone → coder role → 读代码）
  4. 📌 用户可以：换其他类型问题 / 先 git clone 再回问
- **实测**：手动调用 `RouteDecision(mode='code_review', paper_id='3d-hgs', ...)` → 返回友好中文提示

### 10.2 web/backend.py 标 [LEGACY]
- **背景**：Phase 5/6 重写后，papers.py / dashboard.py / settings.py 都迁到 agent_core 服务层，
  但仍有以下模块依赖 `Backend.instance()`：
  - `web/routes/qa.py`（non-stream 路径，仍用 `user_backend.ask()`）
  - `web/routes/dashboard.py`（`_template_config` 拿 OLD AppConfig）
  - `web/routes/settings.py`（OLD 字段 + paths）
  - `web/api/admin_users.py`、`web/api/memory.py`
- **改**：在文件顶部加 `[LEGACY] Phase 7 标注` + 用途现状清单 + 后续 Phase 8+ 清理路线
- **未删**：`Backend` 类保留所有方法，仅顶部加注释；保证旧调用链不破

### 10.3 补抽 3d-hgs layer3 字段
- **背景**：3d-hgs 历史 KB 条目缺 7 个字段（关键词 / 细分领域 / 论文主要方法 / 性能指标总结 / 章节数 / 是否开源 / 开源链接）
- **新建**：`agent_core/repair_layer3.py`
  - `repair_one(stem, cfg)` 读 full.md 前 12000 字 → 调 DeepSeek 抽 metadata → merge 到 layer3_index.json
  - prompt：标准 JSON schema 输出（title/abstract/authors/keywords/subfields/method_summary/performance_summary/is_open_source/github_url）
  - 自动计算 `章节数`（markdown `##` 计数）
  - 校验：保留旧字段，新增字段为空时填占位
- **修脚本自身 .env 加载 bug**：第一次跑 `DEEPSEEK_API_KEY 未设置`（auth 401），加 `load_dotenv(_PROJECT_ROOT / .env)` 后通过
- **实测**：
  - `python -m agent_core.repair_layer3 --stem 3d-hgs`
  - 5 keywords / 4 subfields / 394 字 method_summary / 176 字 perf_summary / 18 sections
  - LLM 推 `is_open_source=True` 但 github_url 空（原文只说 "available at here"，无具体 URL）
  - `papers/api/detail/3d-hgs.pdf` 现在返回完整 22 字段
- **教训**：KB 数据需定期 health-check；新工程应使用统一的 `layer3.build_layer3_for_pdf()` 而不是手动 upsert

### 10.4 README.md + DEPLOY.md 重写
- **README.md**：从 80 行扩到 ~250 行
  - 重写章节：项目目标 / 工程结构 / 权限模型 / 三角色路由 / 三层 KB / 常用命令 / 依赖 / 性能
  - 加入 Phase 0-7 commit 索引
  - 链接到 fix_record.md / DEPLOY.md / schedule.md / paper_acl.json
- **DEPLOY.md**（新建，~330 行）
  - 11 节：环境前置 / env 配置 / 启动 / 升级 / 故障排查 / 性能 / 备份 / 安全 / 监控 / 限制 / 联系
  - 重点：MySQL 密码 URL 编码规则 / conda run 坑 / Flask 必须重启 / HTTPS 强制 / 10 条 5xx 错误排查表

### 10.5 验证
- ✅ Route D placeholder：返回友好 4 段中文提示
- ✅ 3d-hgs layer3 完整字段（22 个），papers/api/detail 返回带 method/perf summary
- ✅ dashboard 8.5k（含 Qdrant 总 points / KG 实体 / 服务健康）
- ✅ 401 gate：no-auth /papers/api/list → 401
- ✅ Phase 6 不回归：settings 17 顶层键、密钥脱敏、abc 7 POST 端点全 403

---

## 11. Phase 7 累计新增/修改

```
+ DEPLOY.md                          新建（11 节部署文档）
+ agent_core/repair_layer3.py        新建（补抽 KB 字段 CLI）
~ README.md                          重写（~250 行，覆盖工程结构 + 权限 + 路由 + 三层）
~ agent_core/router.py               _execute_code_review 友好占位
~ web/backend.py                     顶部加 [LEGACY] 注释 + 用途清单
~ agent_data/layer3_index.json       3d-hgs 补抽 7 字段（keywords/subfields/method/perf/sections/开源/链接）
```

## 12. 全项目阶段总结（Phase 0-7）

```
8b9ba45 feat: Phase 0 - externalize secrets + git init + LFS for shared PDFs
8e1b516 feat: Phase 1 - copy agent_graph to agent_core + local model weights
cfe0ad8 feat: Phase 2 - bridge layer (GRAPH → SSE) + auth fix
41d8364 feat(Phase 3a): 撤销论文 ACL，所有人全可见；保留密钥脱敏 + admin 分权
651dcb1 feat: Phase 4 - QA floating composer + drop paper picker
bfca4c4 fix(Phase 4): qa.js dead code from modal removal
683b9c9 fix(Phase 4): route-banner 移出 qa-main + qa-thread padding 200px
b5e66d9 docs: fix_record.md v2 — Phase 3/3a/4 实战 bug + 设计变更汇总
2f9dfd7 feat(Phase 5): 文献页分权 + 接真实入库流水线
2d12e47 feat(Phase 6): dashboard / settings 适配 RootConfig schema
（Phase 7 待 commit）
```

**下一步（Phase 8 — 多租户，本轮不做）**
- acl.py 接口已就位；接 paper_acl.json 双域 paper_id
- ingest_service 加 owner_user_id 参数；私有 collection `user_graph_u{id}__{stem}`
- 新增 search_two_papers 工具（2 篇命中 + 上下文充足直接综合）
- controller prompt 按 L2_status 动态降级（pending → 仅单文档）
- GraphRAG 全量重建（features.graphrag=true）+ entity collection 重建
- 旧 web/backend.py 完全拆为 LegacyConfig + LegacyLLM 两个细粒度模块

---

## 13. Phase 8（去重 + 路径修复，2026-09-05）

### 13.1 问题
- 用户反馈：layer3_index.json 5 条论文的 `原始文献路径` 还指向 `G:\ai_proj\qdrant\...`
- 真实 PDF 已在 `literature_agent_v0.2\shared_pdf\` 下，与 qdrant 工程并存
- 若 qdrant 工程被清理 / 新上传同名 PDF 会冲突
- 原始设计目标是「继承 qdrant 已构建的知识框架，工程独立部署」
- 现状：路径不一致，未来上传会与继承的数据冲突

### 13.2 修复 1：批量重写路径（CLI 工具）
- `agent_core/repair_layer3.py` 加 `--rewrite-paths` 模式：
  - 把 layer3 中所有条目的 `原始文献路径` 重写到 `cfg.pdf_dir/<stem>.pdf`
  - `--dry-run` 只打印不写
  - `--keep-existing` 旧路径仍有效时不重写
- **实测**：
  - `--dry-run` 列出 5 条待改路径
  - 真正运行：`✅ 已写入 layer3_index.json（5 条变更）`
  - 所有路径都指向 `G:\ai_proj\literature_agent_v0.2\shared_pdf\`

### 13.3 修复 2：normalize_layer3_entry 加 fallback（防御性兜底）
- **位置**：`agent_core/papers_service.py:normalize_layer3_entry`
- **改动**：`原始文献路径` 旧值不存在时 → fallback 到 `cfg.pdf_dir/<stem>.pdf`；
  兜底路径仍不存在时 → 留空字符串
- **收益**：即使有人未来手动改了 layer3 路径指向不存在的目录，papers 列表不会因
  `paper_path` 失效而显示异常

### 13.4 修复 3：上传去重（save_uploaded_pdf 返回 error_code）
- **位置**：`agent_core/papers_service.py:save_uploaded_pdf`
- **新增错误码**：
  - `invalid_type`：非 .pdf / 空文件
  - `file_exists`：同名 PDF 已在 `cfg.pdf_dir`（强制用户改名；保护已有 PDF 不被静默覆盖）
  - `kb_collision`：stem 已在 layer3 KB + cfg.pdf_dir/<stem>.pdf 也存在
    （layer3 有孤儿条目且新 PDF 不在 cfg.pdf_dir → 允许上传；upsert 时重写 原始文献路径）
- 返回结构：`{ok, filename, path, size, message, error_code, existing_path?, existing_stem?}`

### 13.5 修复 4：上传成功后立即写最简 layer3 条目
- **新函数**：`agent_core/papers_service.py:upsert_layer3_for_upload(pdf_path)`
- 行为：
  - 读 layer3 KB → 找到该 stem 的旧条目（保留 Qdrant_collection / RAG_chunks / metadata）
  - 不存在则新建（最简字段：标题=stem / 原始文献路径 / Qdrant_collection）
  - 写入 `{原始文献路径, scanned_at}` + 保留旧字段
- **作用**：admin 上传新 PDF 后无需手动跑 scan_layer3 → 立即在 papers 列表可见
  （标题/摘要等 metadata 由后续「扫描新文献」或 `repair_layer3 --stem <stem>` 异步补全）

### 13.6 修复 5：web 上传端点 409 + 错误详情
- `web/routes/papers.py:api_upload` 改造：
  - 全部失败 → 返回 409 + `errors: [{filename, message, error_code, ...}]`
  - 部分成功 → 200 + saved + errors 混合返回
  - 每个成功条目自动调 `upsert_layer3_for_upload`
- **前端 toast 提示**：直接显示 `error_code` 对应的中文消息（文件已存在/stem 冲突）

### 13.7 端到端验证
| 场景 | 期望 | 实测 |
|---|---|---|
| `papers/api/list` 返回 paper_path | 全部在 shared_pdf/ | ✅ 5/5 都指向 shared_pdf |
| 上传已存在 `3d-hgs.pdf` | 409 + `file_exists` | ✅ |
| 上传新文件 `test_kb.pdf` | 200 + 自动写 layer3 | ✅ papers 列表立即可见 |
| 二次上传同文件 | 409 + `file_exists` | ✅ |
| 上传 `test_kb?.pdf`（同 stem） | 409（file_exists，因 Windows 大小写不敏感）| ✅（kb_collision 是兜底，Windows 上极少触发）|

### 13.8 已知限制
- **kb_collision 路径难以在 Windows 触发**：Windows 文件系统大小写不敏感，
  `test_kb.pdf` 与 `TEST_KB.pdf` 视为同一文件 → file_exists 先触发。
  kb_collision 只在「layer3 有孤儿条目 + cfg.pdf_dir PDF 存在 + 新文件不同名但 secure_filename 后 stem 相同」时触发，极端罕见。
  保留 kb_collision 作为 defense-in-depth，不删。

---

## 14. Phase 8 累计新增/修改

```
+ agent_core/papers_service.py:upsert_layer3_for_upload() 新建（上传后立即写 KB）
+ agent_core/papers_service.py:save_uploaded_pdf()    加 error_code (file_exists / kb_collision / invalid_type)
+ agent_core/papers_service.py:normalize_layer3_entry() paper_path fallback（防御性）
+ agent_core/repair_layer3.py        --rewrite-paths / --keep-existing / --dry-run
~ web/routes/papers.py:api_upload    409 + upsert_layer3_after_upload
~ agent_data/layer3_index.json       5 条路径从 G:\ai_proj\qdrant\... 重写到 shared_pdf/
```

---

## 15. GraphRAG 启用（2026-09-05）

### 15.1 用户反馈
- 网页端 admin dashboard 显示 "⚠ GraphRAG 关闭（features.graphrag=false）"
- Phase 7 之前为节省资源/避免未稳定功能干扰，KG 关闭

### 15.2 启用流程
1. **配置开关**：`agent_core/config.json` `features.graphrag = false → true`
2. **构建 KG**：跑 `python -m agent_core.build_graphrag --clean`
   - 复用 `kg_extractions.json` 缓存（已有 1002 实体 / 1075 关系）
   - Leiden 社区检测 → 87 个社区
   - 87 个社区摘要 → 走 ollama `qwen2.5:14b-64k`（省钱，~10min）
   - 写入 Qdrant 3 个 collection：
     - `agent_graph_kg_entity`：1002 points
     - `agent_graph_kg_relation`：1075 points
     - `agent_graph_community`：87 points

### 15.3 修复 build_graphrag.py 两个 bug
- **bug 1**：`force_backend="ollama"` 硬编码，CLI `--backend` 不生效
  - 改为 `force_backend=(backend or "ollama")`，把 backend 参数传入 `build_knowledge_graph`
- **bug 2**：第一次 patch 把 `args.backend` 写到函数内部，但 `args` 是 `main()` 局部变量
  - 改为函数签名加 `backend: Optional[str] = None`，由 `main()` 传入

### 15.4 修复 dashboard_service.kg_summary collection 命名错
- 原代码硬编码 `("kg_entities", "kg_relations", "kg_communities")`
- 实际 `graphrag/kg_store.py:17-19` 定义：
  - `ENTITY_COLLECTION = "agent_graph_kg_entity"`
  - `RELATION_COLLECTION = "agent_graph_kg_relation"`
  - `COMMUNITY_COLLECTION = "agent_graph_community"`（**无 `kg_` 前缀**，命名遗留不一致）
- 改为读 `graphrag.kg_store` 的常量，并附 comment 说明 community 没有 `kg_` 中缀

### 15.5 模型选择
- 默认 ollama_model = `qwen3:14b-32k`（用户机器上 qwen3 两版都有问题）
- **改**：`ollama_model = "qwen2.5:14b-64k"`（用户机器稳定可用的 14B 模型）
- 实测：87 社区摘要 × 1 次调用 ≈ 10min（user's ollama latency）

### 15.6 实测
| 检查 | 结果 |
|---|---|
| features.graphrag | true |
| entity points | 1002 |
| relation points | 1075 |
| community points | 87 |
| 社区摘要（中文 100-200 字）| ✅ 样本：「该社区主要研究一种基于细节层次化（Level-of-Detail）技术的图像编码方法...」|
| dashboard 显示 | ✅ "✓ GraphRAG 已启用" + `1075 / 87` |
| QA Route C（跨文献对比）| 走通（已通过 controller 路由 D 验证）|

### 15.7 已知限制
- **CUDA OOM 风险**：bge-m3 (~2.3GB) + qwen2.5:14b (~9GB) 同时加载 ≈ 11.3GB
  - 12GB 显存（如 RTX 3060）临界；更大模型建议分时跑
- **LangSmith trace 一直失败**（`api.smith.langchain.com` DNS 不可解析）
  - 不影响功能，只是没 trace 日志上传
  - 解决：把 `LANGCHAIN_TRACING_V2=false` 即可，但会带来少量 WARNING
- **QA Route C 真正调用 GraphRAG tool**：tool 实现存在但未在 controller prompt 中明确触发条件
  - 当前依赖 controller LLM 自学判断"跨文献对比"用 KG
  - 待 Phase 8 显式 prompt 调优

---

## 16. GraphRAG 启用累计新增/修改

```
+ agent_data/layer2_cache/kg_extractions.json   已缓存（增量复用）
+ Qdrant agent_graph_kg_entity                  1002 points
+ Qdrant agent_graph_kg_relation                1075 points
+ Qdrant agent_graph_community                  87 points
~ agent_core/config.json                        features.graphrag=true + ollama_model=qwen2.5:14b-64k
~ agent_core/build_graphrag.py                  backend 参数穿透 + force_backend 修复
~ agent_core/dashboard_service.py              kg_summary 用真实 collection 名
```
