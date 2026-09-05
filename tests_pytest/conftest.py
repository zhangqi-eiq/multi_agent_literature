# -*- coding: utf-8 -*-
"""tests_pytest.conftest
======================
pytest 共享 fixture —— 重点讲清 pytest 比 unittest 强在哪。

pytest 的核心思想：
1. **fixture 注入**：通过参数名自动调用，不需要继承 base class。
2. **autouse=True**：自动应用到所有用例，无需手动声明。
3. **scope**：function（默认） / class / module / session —— 控制生命周期。
4. **tmp_path**：pytest 内置临时目录，自动清理。
5. **monkeypatch**：替代 unittest.mock.patch，**自动还原**（更安全）。
6. **capsys / caplog**：捕获 stdout/stderr 和日志（替代手写 redirect）。

执行顺序：session → module → class → function（外层 → 内层）
tearDown 顺序反过来。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------
# 把项目根加到 sys.path（pytest 的 rootdir 处理不需要，但本工程
# 习惯显式 import，更稳）
# ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# session 级 fixture：跑测试前确保 .env 没污染
# ---------------------------------------------------------------
@pytest.fixture(scope="session", autouse=True)
def _isolate_dotenv():
    """临时把 .env 改名（如果存在），避免 LIT_AGENT_SECRET 等污染。

    pytest 的优势：fixture 写一次，所有用例都受益；不用每个 TestCase 写 setUpClass。
    """
    env_path = PROJECT_ROOT / ".env"
    bak_path = PROJECT_ROOT / ".env.pytestbak"
    if env_path.exists():
        import shutil
        shutil.move(str(env_path), str(bak_path))
    # 设一组安全的测试环境变量（每个 case 需要的密钥都是占位）
    os.environ.setdefault("LIT_AGENT_SECRET", "pytest-test-secret-xxxxxxxxxxxxxxxx")
    os.environ.setdefault("LIT_AGENT_ALLOW_DEV_SECRET", "1")
    os.environ.setdefault("LIT_AGENT_REQUIRE_HTTPS", "0")
    yield
    # teardown：还原 .env
    if bak_path.exists():
        import shutil
        shutil.move(str(bak_path), str(env_path))


# ---------------------------------------------------------------
# function 级 fixture：写一份临时 layer3 JSON 给 router / papers 用
# ---------------------------------------------------------------
@pytest.fixture
def sample_layer3_json(tmp_path: Path) -> Path:
    """生成一份 3 篇论文的 layer3 元数据（替代项目里的真实 layer3_index.json）。"""
    data = {
        "contextgs.pdf": {
            "paper_stem": "contextgs",
            "title": "ContextGS: Compact 3D Gaussian Splatting",
            "title_en": "ContextGS",
            "authors": ["A. Author", "B. Author"],
            "venue": "CVPR 2024",
            "year": 2024,
            "abstract": "A compact 3DGS via context-aware pruning.",
            "tags": ["3DGS", "compression"],
        },
        "scaffold_gs.pdf": {
            "paper_stem": "scaffold_gs",
            "title": "Scaffold-GS: Structured 3D Gaussians",
            "title_en": "Scaffold-GS",
            "authors": ["C. Author"],
            "venue": "CVPR 2024",
            "year": 2024,
            "abstract": "Anchored 3D Gaussians for city-scale scenes.",
            "tags": ["3DGS", "structure"],
        },
        "3d_gs.pdf": {
            "paper_stem": "3d_gs",
            "title": "3D Gaussian Splatting for Real-Time Radiance Field Rendering",
            "title_en": "3D Gaussian Splatting",
            "authors": ["B. Kerbl", "G. Kopanas"],
            "venue": "SIGGRAPH 2023",
            "year": 2023,
            "abstract": "The original 3DGS paper.",
            "tags": ["3DGS", "novel view synthesis"],
        },
    }
    p = tmp_path / "layer3_index.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------
# 演示 monkeypatch 的威力（替代 unittest.mock.patch）
# ---------------------------------------------------------------
@pytest.fixture
def fake_llm_factory(monkeypatch):
    """mock 一个 LLM 工厂，让 controller 不发真请求。

    pytest 的 monkeypatch 比 unittest.mock.patch 更安全：
    - 自动在 teardown 还原
    - 不需要手动写 with 块
    - 不污染全局 import 缓存
    """
    from unittest.mock import MagicMock

    class FakeChunk:
        def __init__(self, c):
            self.content = c

    async def fake_astream(_messages):
        for tok in ["你", "好", "世界"]:
            yield FakeChunk(tok)

    fake_llm = MagicMock()
    fake_llm.astream = fake_astream
    fake_llm.invoke = MagicMock(return_value=MagicMock(content="你好世界"))

    factory = MagicMock()
    factory.controller = MagicMock(return_value=fake_llm)
    factory.reader = MagicMock(return_value=fake_llm)
    factory.coder = MagicMock(return_value=fake_llm)
    return factory


# ---------------------------------------------------------------
# pytest parametrize 示例（最实用的特性之一）
# ---------------------------------------------------------------
# 用法：见 test_router.py::TestRouteParametrized
# 等价于 unittest.subTest，但更简洁 + 自动生成独立的 test id。


# ---------------------------------------------------------------
# pytest 的 tmp_path / tmp_path_factory（替代 tempfile）
# ---------------------------------------------------------------
# pytest 内置，不需要 import tempfile。
# tmp_path → function 级（每个用例一个）
# tmp_path_factory → session 级（跨用例共享）
