# -*- coding: utf-8 -*-
"""tests_pytest.test_text_chunker
================================
pytest 版文本切块测试 —— 对应 tests/test_self_check.py 的 [2] 切分测试。

切块策略（Phase 8）：
1. 按 markdown 标题（# / ## / ###）分层
2. 同标题下按字数切（默认 512 字 + 50 重叠）
3. 保留 section 路径（如 "Method > Loss > Eq.3"）

pytest 优势：
- **tmp_path fixture**：每个用例拿到独立临时目录，用完自动清理
- **@pytest.fixture 工厂**：构造测试数据更简洁
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------
# fixture：造一份临时 markdown 文件
# ---------------------------------------------------------------
@pytest.fixture
def sample_md(tmp_path: Path) -> Path:
    """写一份典型的 3DGS 论文风格 markdown，含 3 个一级标题 + 长段。"""
    md = tmp_path / "contextgs.md"
    md.write_text(
        """# ContextGS: Compact 3D Gaussian Splatting

## Abstract
A compact 3D Gaussian Splatting via context-aware pruning and vector quantization.

## Method

### Pruning
We prune low-importance Gaussians based on gradient magnitude.

### Vector Quantization
We use a codebook of 256 entries to compress color attributes.

### Loss
The training loss is the sum of L1 and SSIM, with a regularizer on codebook usage.

## Experiments
We evaluate on Tanks and Temples and Deep Blending datasets.
""",
        encoding="utf-8",
    )
    return md


# ---------------------------------------------------------------
# 测试 1：基本切块
# ---------------------------------------------------------------
class TestMarkdownChunking:
    def test_chunker_returns_list(self, sample_md: Path):
        from agent_core.text_chunker import chunk_markdown_file

        chunks = chunk_markdown_file(sample_md)
        assert isinstance(chunks, list)
        assert len(chunks) > 0

    def test_each_chunk_has_required_fields(self, sample_md: Path):
        from agent_core.text_chunker import chunk_markdown_file

        chunks = chunk_markdown_file(sample_md)
        for c in chunks:
            assert hasattr(c, "chunk_id")
            assert hasattr(c, "section")
            assert hasattr(c, "text")
            assert len(c.text) > 0

    def test_section_path_preserved(self, sample_md: Path):
        """Method > Pruning 这种路径要保留在 section 字段里。"""
        from agent_core.text_chunker import chunk_markdown_file

        chunks = chunk_markdown_file(sample_md)
        sections = {c.section for c in chunks if c.section}
        # 至少有一个 chunk 的 section 含 "Method"
        assert any("Method" in s for s in sections), f"section 字段应保留方法章节路径，实际 {sections}"


# ---------------------------------------------------------------
# 测试 2：边界条件（parametrize 演示）
# ---------------------------------------------------------------
@pytest.mark.parametrize(
    "md_content,min_chunks,reason",
    [
        ("# Title\n\nshort content", 1, "单段也至少切出 1 块"),
        ("# Title\n\n" + ("x " * 2000), 2, "超长段应被切成多块"),
        ("", 0, "空文件应返回 []"),
    ],
)
def test_chunking_edge_cases(md_content, min_chunks, reason, tmp_path):
    from agent_core.text_chunker import chunk_markdown_file

    f = tmp_path / "test.md"
    f.write_text(md_content, encoding="utf-8")
    chunks = chunk_markdown_file(f)
    assert len(chunks) >= min_chunks, f"失败原因：{reason}，实际 {len(chunks)} 块"


# ---------------------------------------------------------------
# 测试 3：长段强制切块（演示「重叠窗口」概念）
# ---------------------------------------------------------------
class TestLongSectionSplitting:
    def test_long_section_is_split_with_overlap(self):
        """单段超长时，相邻 chunk 应有重叠（默认 50 字），保证上下文连续。"""
        from agent_core.text_chunker import chunk_text

        long_text = "ABCDEFGH" * 200  # 1600 字
        chunks = chunk_text(long_text, section="Test", chunk_size=512, overlap=50)
        assert len(chunks) >= 2
        # 相邻 chunk 末尾应与下一 chunk 开头有重叠
        first_tail = chunks[0].text[-50:]
        assert first_tail in chunks[1].text, "相邻 chunk 应有 50 字重叠"
