# pytest 学习版测试套

> 对应 `tests/`（原始 unittest 版本）的 1:1 重写，专为学习 pytest 设计。
>
> **运行不依赖 LLM key / MySQL / bge-m3** —— 全用 mock + tmp 文件。

## 📂 目录结构

```
tests_pytest/
├── __init__.py                  # 让 pytest 把它当 package
├── conftest.py                  # 共享 fixture（autouse 隔离 .env）
├── README_PYTEST.md             # 本文件
├── test_router.py               # 4 路由决策 + 9 意图 parametrize
├── test_text_chunker.py         # markdown 切块 + 长段重叠窗口
├── test_retrieval.py            # RRF 融合 + Embedder + Pipeline
├── test_bridge.py               # GRAPH→SSE ROUTE 行过滤（核心 bug 修复）
├── test_layer3_path.py          # 路径去重 + 双域 paper_id
└── test_auth_admin.py           # bcrypt + admin 分权
```

## 🚀 快速运行

```bash
# 进入项目根
cd /g/ai_proj/literature_agent_v0.2

# 跑全部（约 30 秒，不依赖任何外部服务）
PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 \
    -m pytest tests_pytest/ -v

# 跑单个文件
... -m pytest tests_pytest/test_router.py -v

# 跑单个 case
... -m pytest tests_pytest/test_router.py::TestRouteDecision::test_route_a_layer3 -v

# 显示 print 输出（替代 unittest 的 -v）
... -m pytest tests_pytest/ -v -s

# 失败时进入 pdb（替代 unittest 的 --pdb）
... -m pytest tests_pytest/ -v --pdb

# 收集但不执行（看哪些 case 会被跑）
... -m pytest tests_pytest/ --collect-only
```

## 🎯 pytest vs unittest 对照表

| unittest                              | pytest                                      | 优势 |
|---------------------------------------|---------------------------------------------|------|
| `unittest.TestCase` 继承             | **不继承**，直接 `def test_xxx():`          | 简单 |
| `setUp(self)` / `tearDown(self)`      | `@pytest.fixture`                           | 灵活、可复用 |
| `assertEqual(a, b)`                   | `assert a == b`                             | 失败时自动打印 a/b 的值 |
| `assertRaises(Exception)`            | `pytest.raises(Exception)`                  | 可作为 context manager |
| `assertIn(x, lst)`                    | `assert x in lst`                           | 直观 |
| `subTest` 嵌套循环                    | `@pytest.mark.parametrize`                  | 每个组合是独立 test |
| `mock.patch` (手写 with)              | **`monkeypatch` fixture（自动还原）**       | 防泄漏 |
| `tempfile.NamedTemporaryFile`        | **`tmp_path` fixture**                      | 自动清理 |
| `redirect_stdout` 抓 print            | **`capsys` / `caplog`**                     | 抓 stdout/stderr/logging |
| `unittest.main()`                     | **`-m pytest`**                             | 失败时打印源码上下文 |
| 必须继承 base class 才能共享 setup    | **fixture 注入（按参数名）**                | 解耦 |
| 无 test_id                           | **`test_xxx[a-b-c]` 自动生成**              | 失败定位精确 |

## 💡 5 个 pytest 杀手锏

### 1️⃣ `@pytest.mark.parametrize` —— 自动展开

**unittest 写法**（重复 9 遍）：
```python
def test_intent_retrieval(self):
    state = app.controller.run("帮我找 3DGS")
    self.assertEqual(state["intent"], "retrieval")

def test_intent_reading(self):
    state = app.controller.run("阅读 ContextGS")
    self.assertEqual(state["intent"], "reading")
# ... 7 more ...
```

**pytest 写法**（一次写完 9 条）：
```python
@pytest.mark.parametrize(
    "user_input,expected_intent",
    [
        ("帮我找 3DGS", "retrieval"),
        ("阅读 ContextGS", "reading"),
        # ...
    ],
)
def test_intent_classification(user_input, expected_intent):
    ...
```

展开后自动生成：
```
test_intent_classification[帮我找 3DGS-retrieval]
test_intent_classification[阅读 ContextGS-reading]
...
```

失败时 pytest 直接告诉你**「第几条」**挂了。

---

### 2️⃣ `fixture` 注入 —— 按参数名自动调

**unittest 写法**（继承 base class）：
```python
class _M2Base(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()
        _truncate_all()
        _bootstrap_admin()

class TestA(_M2Base):
    def test_x(self):
        self.client.post(...)  # 隐式依赖 setUp
```

**pytest 写法**（fixture 即依赖）：
```python
@pytest.fixture
def flask_client():
    app = create_app()
    app.config["TESTING"] = True
    yield app.test_client()  # 用 yield 做 teardown

@pytest.fixture
def bootstrap_admin(truncate_all_tables):  # 嵌套 fixture！
    MysqlUserStore()
    yield

def test_x(flask_client, bootstrap_admin):
    flask_client.post(...)  # 显式声明依赖，更清晰
```

**作用域控制**（fixture 的 lifecycle）：
- `scope="function"`（默认）—— 每个 case 一次
- `scope="class"` —— 每个 class 一次
- `scope="module"` —— 每个文件一次
- `scope="session"` —— 整个 pytest 跑一次

---

### 3️⃣ `monkeypatch` —— 比 `mock.patch` 更安全

**unittest 写法**（手写 with，忘写就泄漏）：
```python
with mock.patch("os.path.exists", return_value=False):
    ...  # 如果这里 raise，下面的还原不会执行！
```

**pytest 写法**（自动还原）：
```python
def test_x(monkeypatch):
    monkeypatch.setattr("os.path.exists", lambda x: False)
    # 即使这里 raise，pytest 也会在 teardown 还原 os.path.exists
    raise RuntimeError("测一下")  # monkeypatch 仍会还原
```

---

### 4️⃣ `tmp_path` fixture —— 内置临时目录

**unittest 写法**（手写 tempfile + 清理）：
```python
def setUp(self):
    self.tmp = tempfile.mkdtemp()
def tearDown(self):
    shutil.rmtree(self.tmp)
```

**pytest 写法**（一行）：
```python
def test_x(tmp_path):
    f = tmp_path / "test.json"
    f.write_text("...")  # 用完自动清理
```

---

### 5️⃣ `capsys` / `caplog` —— 抓 stdout/logging

**unittest 写法**：
```python
import io
from contextlib import redirect_stdout
buf = io.StringIO()
with redirect_stdout(buf):
    func()
output = buf.getvalue()
```

**pytest 写法**：
```python
def test_print(capsys):
    print("hello")
    captured = capsys.readouterr()
    assert "hello" in captured.out

def test_log(caplog):
    with caplog.at_level("INFO"):
        do_something()
    assert "expected message" in caplog.text
```

---

## 📚 推荐学习顺序

| 步骤 | 文件 | 学到的技能 |
|---|---|---|
| 1️⃣ | `conftest.py` | fixture 作用域 / autouse / `monkeypatch` |
| 2️⃣ | `test_router.py` | `parametrize` + 字符串断言 |
| 3️⃣ | `test_text_chunker.py` | `tmp_path` + 边界用例 |
| 4️⃣ | `test_retrieval.py` | mock 外部依赖 + numpy 断言 |
| 5️⃣ | `test_bridge.py` | `parametrize` 枚举分片场景 |
| 6️⃣ | `test_layer3_path.py` | fixture 工厂 + JSON 数据驱动 |
| 7️⃣ | `test_auth_admin.py` | 嵌套 fixture + Flask test_client |

## 🔍 与 `tests/` 并存

| 维度 | `tests/`（原始） | `tests_pytest/`（新） |
|---|---|---|
| 框架 | `unittest` | `pytest` |
| 依赖 | MySQL + LLM key | **零**（全 mock） |
| 速度 | ~2 分钟 | ~30 秒 |
| 定位 | 业务回归 | 学习 pytest 语法 |
| CI | 待集成 | **已可集成**（无需 DB） |

## 🛠 调试技巧

```bash
# 1. 只跑上次失败的 case
... -m pytest tests_pytest/ --lf

# 2. 看 case 列表（不执行）
... -m pytest tests_pytest/ --collect-only -q

# 3. 失败时立刻进 pdb
... -m pytest tests_pytest/test_router.py -v --pdb

# 4. 显示覆盖率
... -m pytest tests_pytest/ --cov=agent_core --cov-report=term-missing

# 5. 跑最快的 N 个 case（加速调试）
... -m pytest tests_pytest/ -v -x --ff  # fail-fast
```

## 📖 推荐阅读

- pytest 官方文档：<https://docs.pytest.org/>
- parametrize 详解：<https://docs.pytest.org/en/stable/how-to/parametrize.html>
- fixture 详解：<https://docs.pytest.org/en/stable/explanation/fixtures.html>
- monkeypatch：<https://docs.pytest.org/en/stable/how-to/monkeypatch.html>

---

**下一步**：当你熟悉 pytest 后，可以把 `tests/test_m1.py` / `test_m3.py` 里的 mock-heavy 测试也迁过来，进一步压缩 CI 时间。
