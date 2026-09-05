# -*- coding: utf-8 -*-
"""
tests.test_self_check
=====================
不调 LLM 的端到端冒烟测试。

覆盖：
    1. 配置加载
    2. PaperRegistry 读盘
    3. Qdrant 连通
    4. 文本切分
    5. Embedder 编码（不写库）
    6. 检索流水线（不依赖 LLM，仅向量+关键词打分）
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main():
    from main import App
    app = App()

    print("\n[1] 自检报告（无 LLM）")
    import json
    print(json.dumps(app.self_check(), ensure_ascii=False, indent=2))

    print("\n[2] 切分测试")
    from retrieval.text_chunker import chunk_markdown_file
    if app.registry.papers:
        cand = app.registry.papers[0]
        chunks = chunk_markdown_file(Path(cand.md_path))
        print(f"  {cand.paper_stem}: {len(chunks)} chunks; sample:")
        for c in chunks[:2]:
            print(f"    [{c.chunk_id}] section={c.section!r} text={c.text[:80]!r}...")
    else:
        print("  无可切分的论文")

    print("\n[3] Embedder 测试")
    try:
        embedder = app.embedder or app.ensure_retrieval().embedder
        vecs = embedder.encode(["测试一句中文", "test an English sentence"], is_query=True)
        print(f"  dim={len(vecs[0])}; first 4 dim: {[round(v, 4) for v in vecs[0][:4]]}")
    except Exception as e:
        print(f"  embedder 加载失败：{e}")

    print("\n[4] 检索流水线测试（不调 LLM）")
    try:
        pipe = app.ensure_retrieval()
        # 用一个明显与 3DGS 相关的查询
        hits = pipe.run("3D Gaussian Splatting 压缩")
        print(f"  命中 {len(hits)} 篇")
        for h in hits[:5]:
            print(f"   - {h.paper_stem} score={h.cumulative_score:.3f} kw={h.keyword_score:.3f} vec={h.vector_score:.3f}")
    except Exception as e:
        print(f"  检索失败：{e}")


if __name__ == "__main__":
    main()
