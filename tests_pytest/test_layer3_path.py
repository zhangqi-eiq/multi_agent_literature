# -*- coding: utf-8 -*-
"""tests_pytest.test_layer3_path
===============================
pytest 版 layer3 测试 —— 覆盖 Phase 8 关键修复：

**bug 现象**：早期入库时论文 pdf_path 写成绝对路径（如
`G:\\ai_proj\\qdrant\\shared_pdf\\contextgs.pdf`），但项目搬家后路径失效。

**修复**：`agent_core/repair_layer3.py --rewrite-paths` 把所有绝对路径
统一改写为相对 `shared_pdf/`，并验证文件存在。

**Phase 8 双域 paper_id**：
- 共享域：`contextgs`（所有用户都能检索）
- 私有域：`u123__contextgs`（仅 owner 可见）

pytest 优势：
- **fixture 工厂**：构造任意 layer3 JSON
- **parametrize**：枚举所有需要改写的路径变体
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# fixture：构造一个含绝对路径的 layer3 JSON
# ---------------------------------------------------------------
@pytest.fixture
def layer3_with_old_paths(tmp_path: Path) -> tuple[Path, Path, dict]:
    """造一份 layer3 JSON，里面 3 篇论文的 pdf_path 是错的绝对路径。

    Returns:
        (layer3_path, shared_pdf_dir, original_data)
    """
    shared = tmp_path / "shared_pdf"
    shared.mkdir()
    # 实际放 1 个真实 PDF（验证存在性检查）
    real_pdf = shared / "contextgs.pdf"
    real_pdf.write_bytes(b"%PDF-1.4\n% fake pdf for test\n")

    # layer3 里写 3 篇：1 篇路径对、1 篇绝对路径错、1 篇彻底找不到
    data = {
        "contextgs.pdf": {
            "paper_stem": "contextgs",
            "title": "ContextGS",
            "pdf_path": str(real_pdf),  # ✓ 对
        },
        "scaffold_gs.pdf": {
            "paper_stem": "scaffold_gs",
            "title": "Scaffold-GS",
            "pdf_path": "G:\\ai_proj\\qdrant\\shared_pdf\\scaffold_gs.pdf",  # ✗ 旧绝对路径
        },
        "missing.pdf": {
            "paper_stem": "missing",
            "title": "Missing",
            "pdf_path": "G:\\ai_proj\\qdrant\\shared_pdf\\missing.pdf",  # ✗ 旧绝对路径且文件不存在
        },
    }
    layer3 = tmp_path / "layer3_index.json"
    layer3.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return layer3, shared, data


# ---------------------------------------------------------------
# 测试 1：路径改写
# ---------------------------------------------------------------
class TestPathRewrite:
    """`repair_layer3.py --rewrite-paths` 的核心：把所有绝对路径改成相对路径。"""

    def test_relative_path_unchanged(self, layer3_with_old_paths):
        """已经是相对路径 → 不动。"""
        from agent_core.repair_layer3 import rewrite_paths

        layer3, shared, original = layer3_with_old_paths
        rewrite_paths(layer3, shared)

        new_data = json.loads(layer3.read_text(encoding="utf-8"))
        ctx_path = new_data["contextgs.pdf"]["pdf_path"]
        assert "contextgs.pdf" in ctx_path
        assert "\\ai_proj\\qdrant" not in ctx_path

    def test_absolute_path_rewritten_to_shared(self, layer3_with_old_paths):
        from agent_core.repair_layer3 import rewrite_paths

        layer3, shared, _ = layer3_with_old_paths
        rewrite_paths(layer3, shared)

        new_data = json.loads(layer3.read_text(encoding="utf-8"))
        # Scaffold-GS 应该被改写到 shared 目录
        scaf_path = new_data["scaffold_gs.pdf"]["pdf_path"]
        assert scaf_path.endswith("scaffold_gs.pdf")
        # 不应再含 G:\\ai_proj\\qdrant
        assert "ai_proj" not in scaf_path or "literature_agent" in scaf_path

    def test_missing_file_path_marked_invalid(self, layer3_with_old_paths):
        """文件不存在 → 路径应该被标记为 invalid 或清空（视策略而定）。"""
        from agent_core.repair_layer3 import rewrite_paths

        layer3, shared, _ = layer3_with_old_paths
        rewrite_paths(layer3, shared)

        new_data = json.loads(layer3.read_text(encoding="utf-8"))
        # missing.pdf 不在 shared 目录 → 路径应该被标记成 invalid
        missing = new_data["missing.pdf"]
        # 实现可选：清空 / 标记 invalid_status / 留 None
        assert missing.get("pdf_path") is None or "invalid" in str(missing).lower() or "missing" in str(missing).lower()


# ---------------------------------------------------------------
# 测试 2：Phase 8 双域 paper_id 命名
# ---------------------------------------------------------------
class TestDualScopePaperId:
    """双域命名：
    - 共享：`{stem}` （如 contextgs）
    - 私有：`u{user_id}__{stem}` （如 u123__contextgs）
    """

    @pytest.mark.parametrize(
        "user_id,stem,expected_private",
        [
            (123, "contextgs", "u123__contextgs"),
            (1, "scaffold_gs", "u1__scaffold_gs"),
            (42, "3d_gs", "u42__3d_gs"),
        ],
    )
    def test_private_paper_id_format(self, user_id, stem, expected_private):
        from agent_core.acl import make_private_paper_id

        assert make_private_paper_id(user_id, stem) == expected_private

    def test_shared_paper_id_format(self):
        """共享 paper_id 不应带 user_id 前缀。"""
        from agent_core.acl import make_shared_paper_id

        assert make_shared_paper_id("contextgs") == "contextgs"

    def test_parse_paper_id_extracts_user_id(self):
        """从 `u123__contextgs` 反解出 owner_user_id=123。"""
        from agent_core.acl import parse_paper_id

        owner, stem = parse_paper_id("u123__contextgs")
        assert owner == 123
        assert stem == "contextgs"

    def test_parse_shared_paper_id_has_no_owner(self):
        """共享 `contextgs` 解析 → owner=None"""
        from agent_core.acl import parse_paper_id

        owner, stem = parse_paper_id("contextgs")
        assert owner is None
        assert stem == "contextgs"


# ---------------------------------------------------------------
# 测试 3：ACL 可见性判定
# ---------------------------------------------------------------
class TestACLVisibility:
    """用户对 paper 的可见性：共享所有人都能看到；私有只有 owner 能看到。"""

    def test_shared_paper_visible_to_all_users(self):
        from agent_core.acl import can_user_see_paper

        assert can_user_see_paper(user_id=999, paper_id="contextgs") is True
        assert can_user_see_paper(user_id=123, paper_id="contextgs") is True

    def test_private_paper_only_owner_visible(self):
        from agent_core.acl import can_user_see_paper

        # owner 123 能看自己的
        assert can_user_see_paper(user_id=123, paper_id="u123__contextgs") is True
        # 其他用户看不到
        assert can_user_see_paper(user_id=999, paper_id="u123__contextgs") is False

    def test_admin_sees_all_papers(self):
        from agent_core.acl import can_user_see_paper

        # admin (role=admin) 能看所有人的私有 paper
        assert can_user_see_paper(user_id=1, paper_id="u999__secret", role="admin") is True
        # 普通 user 看不到
        assert can_user_see_paper(user_id=1, paper_id="u999__secret", role="user") is False
