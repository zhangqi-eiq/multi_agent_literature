# -*- coding: utf-8 -*-
"""
main.py
=======
literature_agent_v0.2 CLI 入口。

子命令：

    python main.py build-index     # 构建/重建所有 PDF 的 Qdrant 索引
    python main.py chat            # 交互式问答（主控入口）
    python main.py ask "..."        # 单次问答
    python main.py intent "..."     # 只跑意图识别（不进入下游）
    python main.py search "..."     # 只跑检索流水线
    python main.py self-check       # 内部自检（不调 LLM）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

# 强制 stdout/stderr 用 UTF-8，避免 Windows GBK 控制台把 CJK 输出成乱码
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 让 ``python main.py`` 也能 import 到项目内模块
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import load_config
from core.langsmith_setup import setup_langsmith
from core.llm_client import LLMClientFactory
from agents.main_controller import MainController
from agents.reader_agent import ReaderAgent
from agents.code_reader_agent import CodeReaderAgent
from agents.state import IntentType
from retrieval.embedder import Embedder, get_embedder
from retrieval.vector_store import QdrantStore
from retrieval.retrieval_pipeline import PaperRegistry, RetrievalPipeline
from workflow.plan_execute import PlanExecutor

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
logging.basicConfig(
    level=os.environ.get("LIT_AGENT_LOG_LEVEL", "INFO"),
    format=LOG_FORMAT,
    datefmt="%H:%M:%S",
)


# ---------------------------------------------------------------------------
# 装配：把 config + 各个 Agent / 流水线串起来
# ---------------------------------------------------------------------------
class App:
    """运行时容器：持有 config + 三个 Agent + 检索流水线。"""

    def __init__(self):
        self.config = load_config()
        setup_langsmith(project_name=self.config.langsmith_project)
        self.llm_factory = LLMClientFactory(self.config)

        # 检索模块（延迟构造，先准备好工厂方法）
        self.embedder: Optional[Embedder] = None
        self.store = QdrantStore(self.config.qdrant_url)
        self.registry = PaperRegistry(
            parsed_pdf_dir=Path(self.config.parsed_pdf_dir),
            knowledge_base_path=self.config.layer3_path(),
        )
        self.retrieval_pipeline: Optional[RetrievalPipeline] = None

        # Agent
        self.reader = ReaderAgent(self.config, self.llm_factory)
        self.coder = CodeReaderAgent(self.config, self.llm_factory)
        self.plan_executor = PlanExecutor(self.config, self.reader, self.coder, self.llm_factory)
        self.controller = MainController(
            self.config,
            self.llm_factory,
            retrieval_pipeline=None,        # 懒加载，避免 chat 时强制建索引
            plan_executor=self.plan_executor,
        )

    # ------------------------------------------------------------------
    def ensure_retrieval(self) -> RetrievalPipeline:
        """懒加载 Embedder + 检索流水线。"""
        if self.retrieval_pipeline is None:
            if self.embedder is None:
                self.embedder = get_embedder(self.config.embedding_model)
            self.retrieval_pipeline = RetrievalPipeline(
                embedder=self.embedder,
                store=self.store,
                registry=self.registry,
                model_key="multi",
            )
            self.controller.retrieval_pipeline = self.retrieval_pipeline
        return self.retrieval_pipeline

    # ------------------------------------------------------------------
    def build_index(self) -> int:
        """
        把 parsed_pdf_dir 下每篇 extracted.md 切分并写入 Qdrant。

        返回成功入库的论文数。
        """
        from retrieval.text_chunker import chunk_markdown_file

        embedder = self.embedder or get_embedder(self.config.embedding_model)
        self.embedder = embedder

        if not self.registry.papers:
            print("[build-index] 没有发现任何已解析的 PDF（检查 parsed_pdf_dir）")
            return 0

        success = 0
        for cand in self.registry.papers:
            md_path = Path(cand.md_path) if cand.md_path else None
            if not md_path or not md_path.exists():
                print(f"[build-index] 跳过 {cand.paper_stem}: 无 extracted.md")
                continue
            chunks = chunk_markdown_file(md_path, chunk_size_chars=600)
            if not chunks:
                print(f"[build-index] {cand.paper_stem}: 切分为 0 块，跳过")
                continue
            texts = [c.text for c in chunks]
            vecs = embedder.encode(texts, is_query=False)
            section_labels = [c.section for c in chunks]
            try:
                self.store.upsert_chunks(
                    paper_stem=cand.paper_stem,
                    chunks=texts,
                    vectors=vecs,
                    section_labels=section_labels,
                    model_key="multi",
                    recreate=True,
                )
                success += 1
                print(f"[build-index] ✓ {cand.paper_stem}: {len(chunks)} chunks")
            except Exception as e:
                print(f"[build-index] ✗ {cand.paper_stem}: {e}")
        print(f"[build-index] 完成，成功 {success}/{len(self.registry.papers)}")
        return success

    # ------------------------------------------------------------------
    def self_check(self) -> dict:
        """不调 LLM 的自检：检查配置 / 路径 / Qdrant / Embedder / Registry。"""
        report = {
            "config": {
                "controller_valid": self.config.controller_model.is_valid(),
                "reader_valid": self.config.reader_model.is_valid(),
                "coder_valid": self.config.coder_model.is_valid(),
                "papers_dir": self.config.papers_dir,
                "parsed_pdf_dir": self.config.parsed_pdf_dir,
                "output_dir": self.config.output_dir,
                "code_dir": self.config.code_dir,
                "qdrant_url": self.config.qdrant_url,
                "embedding_model": self.config.embedding_model,
            },
            "paths": {
                "papers_dir_exists": Path(self.config.papers_dir).exists(),
                "parsed_pdf_dir_exists": Path(self.config.parsed_pdf_dir).exists(),
                "code_dir_exists": Path(self.config.code_dir).exists() if self.config.code_dir else False,
                "output_dir_exists": Path(self.config.output_dir).exists() if self.config.output_dir else False,
            },
            "registry": {
                "paper_count": len(self.registry.papers),
                "papers": [
                    {
                        "stem": c.paper_stem,
                        "title": c.paper_title,
                        "keywords": c.paper_keywords,
                        "md_path": c.md_path,
                        "md_exists": Path(c.md_path).exists() if c.md_path else False,
                    }
                    for c in self.registry.papers
                ],
            },
            "qdrant": {"reachable": False, "collections": []},
        }
        report["qdrant"]["reachable"] = bool(self.store.available)
        try:
            cols = self.store.list_collections()
            report["qdrant"]["collections"] = cols
        except Exception as e:
            report["qdrant"]["error"] = str(e)
        return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_intent(state):
    print("=" * 60)
    print(f"  intent         : {state.get('intent')}")
    print(f"  confidence     : {state.get('intent_confidence', 0):.2f}")
    print(f"  reason         : {state.get('intent_reason', '')}")
    print(f"  retrieval_qry  : {state.get('retrieval_query', '')}")
    print(f"  error          : {state.get('error') or '(none)'}")
    print("=" * 60)


def cmd_intent(app: App, text: str):
    """只跑意图识别（不进入下游）。"""
    decision = app.controller._decide_intent(text, None)
    state = {
        "intent": decision.intent.value,
        "intent_confidence": decision.confidence,
        "intent_reason": decision.reason,
        "retrieval_query": decision.query,
        "error": None,
        "final_response": None,
    }
    _print_intent(state)
    print("\n--- 原始 JSON ---")
    print(json.dumps(decision.raw_response, ensure_ascii=False, indent=2))


def cmd_search(app: App, text: str):
    """只跑检索流水线。"""
    pipe = app.ensure_retrieval()
    hits = pipe.run(text)
    print(f"检索 query: {text}")
    print(f"命中 {len(hits)} 篇")
    for i, h in enumerate(hits, 1):
        print(f"  {i}. {h.title or h.paper_stem}  score={h.cumulative_score:.3f}")


def cmd_ask(app: App, text: str):
    """单次问答：主控自动路由。"""
    # 检索意图时确保检索流水线已就绪
    pipe = app.ensure_retrieval()
    state = app.controller.run(text)
    _print_intent(state)
    print()
    print(state.get("final_response", "(无输出)"))


def cmd_chat(app: App):
    """交互式问答。"""
    pipe = app.ensure_retrieval()
    print("=" * 60)
    print("  文献智能体 v0.2 - 交互模式")
    print("  输入问题开始（quit / q 退出）")
    print("=" * 60)
    while True:
        try:
            text = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not text:
            continue
        if text.lower() in {"quit", "exit", "q", "退出"}:
            break
        cmd_ask(app, text)


def cmd_self_check(app: App):
    report = app.self_check()
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_build_index(app: App):
    n = app.build_index()
    sys.exit(0 if n > 0 else 1)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="literature_agent_v0.2 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("self-check", help="内部自检（不调 LLM）")
    sub.add_parser("build-index", help="构建 Qdrant 索引")

    p_intent = sub.add_parser("intent", help="只跑意图识别")
    p_intent.add_argument("text", nargs="+")

    p_search = sub.add_parser("search", help="只跑检索")
    p_search.add_argument("text", nargs="+")

    p_ask = sub.add_parser("ask", help="单次问答")
    p_ask.add_argument("text", nargs="+")

    sub.add_parser("chat", help="交互模式")

    args = parser.parse_args()
    app = App()

    if args.cmd == "self-check":
        cmd_self_check(app)
    elif args.cmd == "build-index":
        cmd_build_index(app)
    elif args.cmd == "intent":
        cmd_intent(app, " ".join(args.text))
    elif args.cmd == "search":
        cmd_search(app, " ".join(args.text))
    elif args.cmd == "ask":
        cmd_ask(app, " ".join(args.text))
    elif args.cmd == "chat":
        cmd_chat(app)


if __name__ == "__main__":
    main()
