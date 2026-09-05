# -*- coding: utf-8 -*-
"""
tests.test_intent
=================
意图识别冒烟测试。

会调主控 LLM（DeepSeek），请确保 config.json 中 controller_model 已填好 key。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TEST_CASES = [
    ("帮我找找 3D Gaussian Splatting 压缩方面的文章", "retrieval"),
    ("ContextGS 方向的最新进展", "retrieval"),
    ("详细说说 ContextGS 这篇论文", "reading"),
    ("阅读 ContextGS，重点关注 baseline 对比", "reading"),
    ("已选中，把选中的论文详细解释一下", "reading"),
    ("ContextGS 和 Scaffold-GS 的区别", "comparison"),
    ("两篇文章哪个好", "comparison"),
    ("你好", "chitchat"),
    ("谢谢", "chitchat"),
]


def main():
    from main import App
    app = App()
    ok = 0
    for text, expected in TEST_CASES:
        state = app.controller.run(text)
        got = state.get("intent", "unknown")
        marker = "✓" if got == expected else "✗"
        if got == expected:
            ok += 1
        print(f"  {marker} expected={expected:<10} got={got:<10} | {text}")
    print(f"\n通过 {ok}/{len(TEST_CASES)}")


if __name__ == "__main__":
    main()
