# -*- coding: utf-8 -*-
"""
tests.test_full_flow
====================
端到端测试：跑三类意图各一次。

依赖 LLM key 有效。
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
    pipe = app.ensure_retrieval()

    cases = [
        "帮我找找 3D Gaussian Splatting 压缩方面的文章",     # retrieval
        "阅读 ContextGS，重点关注 baseline 对比",            # reading
        "ContextGS 和 Scaffold-GS 的区别",                  # comparison
    ]

    for text in cases:
        print("\n" + "#" * 60)
        print(f"# TASK: {text}")
        print("#" * 60)
        state = app.controller.run(text)
        print(f"\nintent={state['intent']}  confidence={state['intent_confidence']:.2f}")
        print(f"reason: {state['intent_reason']}")
        print("\n--- final_response（前 1500 字）---")
        print((state.get("final_response") or "")[:1500])
        if state.get("error"):
            print(f"\n⚠️ error: {state['error']}")


if __name__ == "__main__":
    main()
