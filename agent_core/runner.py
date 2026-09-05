# -*- coding: utf-8 -*-
"""
agent_graph CLI 主循环
=========================================================
- 启动时加载第三层 JSON（必须先跑 build_layer3.py）
- 用户输入 → graph.stream 流式输出
- 全量消息写入 chatlog.md
- 控制台只显示关键状态（工具调用、最终回答）
"""

import sys
import json
import logging
from datetime import datetime
from pathlib import Path

# 把 agent_graph 目录加到 sys.path
_AGENT_DIR = Path(__file__).resolve().parent
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))

# 2026-09-02：强制 stdin/stdout/stderr UTF-8（避免 Windows GBK 乱码 + surrogate 错误）
try:
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# 2026-09-02：surrogate-safe 字符串清洗（避免 LLM 输出含 \udc80 等字符导致 print 抛错）
def _safe(s) -> str:
    """强制把任意字符串转为合法 UTF-8，surrogate 替换为 U+FFFD。"""
    if not isinstance(s, str):
        s = str(s)
    try:
        # 先转 bytes（surrogate 会被 'replace' 替换为 U+FFFD），再解码回 str
        return s.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    except Exception:
        return repr(s)

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from graph import GRAPH
from config_loader import load_config
from layer3 import Layer3Index

log = logging.getLogger(__name__)


CHATLOG = _AGENT_DIR / "chatlog.md"
THREAD_ID = "default"


# ============================================================
# chatlog 写入（2026-09-02 加 errors="replace" 避免 surrogate 错误）
# ============================================================
def _open_chatlog():
    """打开 chatlog.md 用于追加，errors="replace" 跳过 surrogate 字符。"""
    CHATLOG.parent.mkdir(parents=True, exist_ok=True)
    return open(CHATLOG, "a", encoding="utf-8", errors="replace")


def _init_chatlog():
    """追加 session header。"""
    with _open_chatlog() as f:
        f.write(f"\n\n## Session: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")


def _log(role: str, content: str):
    with _open_chatlog() as f:
        f.write(f"### {role}\n\n{content}\n\n")


def _log_tool_call(name: str, args: dict):
    with _open_chatlog() as f:
        f.write(f"### Agent (tool call)\n\n**{name}**\n\n```json\n{json.dumps(args, ensure_ascii=False, indent=2)}\n```\n\n")


def _log_tool_result(content: str):
    with _open_chatlog() as f:
        preview = content if len(content) <= 3000 else content[:3000] + f"\n\n... (truncated, total {len(content)} chars)"
        f.write(f"### Tool Result\n\n{preview}\n\n")


# ============================================================
# 控制台输出（所有 print 前用 _safe 清洗避免 surrogate 错误）
# ============================================================
def _print_user(text: str):
    print(f"\n>>> {_safe(text)}")


def _print_tool_call(name: str, args: dict):
    safe_args = {k: _safe(v) for k, v in args.items()}
    arg_str = ", ".join(f"{k}={v!r:.80s}" for k, v in safe_args.items())
    print(f"  [tool call] {name}({arg_str})")


def _print_tool_done(name: str, content_preview: str):
    preview = _safe(content_preview)[:200].replace("\n", " ")
    print(f"  [tool done] {name} -> {preview}{'...' if len(content_preview) > 200 else ''}")


def _print_assistant(content: str):
    """打印 assistant 最终回答（带字数截断）。"""
    content = _safe(content)
    first_line = content.split("\n", 1)[0][:200]
    print(f"\n  [assistant] {first_line}{'...' if len(content) > len(first_line) else ''}")
    if len(content.split("\n")) > 1:
        print(f"  (完整回答 {len(content)} 字已写入 chatlog.md)")


# ============================================================
# 主循环
# ============================================================
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # 启动前检查
    cfg = load_config()
    l3 = Layer3Index(cfg.l3_dir)
    l3.load()
    stats = l3.stats()
    log.info(f"第三层 JSON: {stats['json_path']}（{stats['文献数量']} 篇）")
    if stats['文献数量'] == 0:
        log.warning(f"第三层 JSON 为空！请先运行: python build_layer3.py")

    _init_chatlog()
    _log("System", f"Agent 启动。controller: deepseek-v4-flash, hybrid RAG: mock 占位, Layer 3: {stats['文献数量']} 篇")

    config = {"configurable": {"thread_id": THREAD_ID}}

    print("=" * 64)
    print("  agent_graph —— 三角色 Langgraph Agent")
    print("=" * 64)
    print(f"  PDF_DIR      : {cfg.pdf_dir}")
    print(f"  L3_DIR       : {cfg.l3_dir}（{stats['文献数量']} 篇）")
    print(f"  chatlog      : {CHATLOG}")
    print("  退出         : quit / exit / q / Ctrl+C")
    print()
    print("  示例 query:")
    print("    3D-HGS 论文的标题和作者是谁？           → 路由 A（layer3）")
    print("    contextgs 怎么做的 3D 压缩？              → 路由 B（local_rag mock）")
    print("    对比几篇 3D GS 论文的方法                  → 路由 C（graph_rag mock）")
    print("    contextgs 的代码怎么写？                   → 路由 D（code_review mock）")
    print()

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q", "退出"}:
            print("bye.")
            break

        _print_user(user_input)
        _log("User", _safe(user_input))

        try:
            _run_turn(user_input, config)
        except Exception as e:
            err = _safe(f"{type(e).__name__}: {e}")
            print(f"  [ERROR] {err}")
            _log("ERROR", err)


def _sanitize_for_log(s: str) -> str:
    """清洗字符串里的 surrogate 字符（避免 chatlog 写入抛 UnicodeEncodeError）。"""
    if not isinstance(s, str):
        s = str(s)
    # 用 errors='replace' 重新编码解码，surrogate 自动变 U+FFFD
    return s.encode("utf-8", errors="replace").decode("utf-8", errors="replace")


def _run_turn(user_input: str, config: dict):
    """跑一轮：stream 模式 values，监控 messages 增量。"""
    in_tool_phase = False
    final_content = None

    for event in GRAPH.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
        stream_mode="values",
    ):
        if "messages" not in event:
            continue
        msgs = event["messages"]
        if not msgs:
            continue
        last = msgs[-1]

        if isinstance(last, AIMessage):
            # 工具调用
            if last.tool_calls:
                for tc in last.tool_calls:
                    _print_tool_call(tc["name"], tc["args"])
                    _log_tool_call(tc["name"], tc["args"])
                in_tool_phase = True
                continue

            # 最终回答
            content = last.content
            if isinstance(content, list):
                content = "".join(
                    c.get("text", "") if isinstance(c, dict) else str(c)
                    for c in content
                )
            if content:
                if in_tool_phase:
                    print()  # 工具结束后的最终回答
                _print_assistant(content)
                _log("Assistant", _sanitize_for_log(content))
                final_content = content
                in_tool_phase = False

        elif isinstance(last, ToolMessage):
            content = last.content if last.content else ""
            _print_tool_done(last.name or "tool", content)
            _log_tool_result(_sanitize_for_log(content))


if __name__ == "__main__":
    main()
