# -*- coding: utf-8 -*-
"""
agents.code_reader_agent
========================
代码阅读智能体（**简单实现**）。

负责：
    1. 拿到目标文献对应的代码目录（已 git clone 到本地）
    2. 收集主要源码（py/cpp/...）
    3. 调用代码阅读模型，输出「整体架构 / 核心函数 / 实现细节 / 与论文对应」
    4. 与论文阅读结果做关联，输出综合报告
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from core.config import AppConfig
from core.llm_client import LLMClientFactory, safe_invoke

logger = logging.getLogger(__name__)


CODER_SYSTEM_PROMPT = """你是一个资深的软件工程师 + 学术代码读者。请分析以下从 GitHub 拉取的开源代码，
并结合对应的论文方法，输出一份**论文-代码对照**报告。

请包含：
1. **代码整体架构与目录结构**（200 字）：列出主要模块及其职责
2. **与论文方法的对应关系**（300 字）：论文中的"模块A/损失函数B/解码流程C"在代码里对应哪些文件/类/函数
3. **核心算法实现要点**（300 字）：挑 2~3 个最关键函数，说明输入输出与计算逻辑
4. **使用与复现建议**（150 字）：如何跑起来 / 关键超参 / 常见坑

输出 Markdown 格式。
"""


@dataclass
class CoderResult:
    paper_stem: str
    code_path: str
    summary: str
    files_analyzed: List[str]
    total_chars: int


class CodeReaderAgent:
    """代码阅读 Agent。"""

    SUPPORTED_EXTS = ("*.py", "*.cpp", "*.cc", "*.c", "*.h", "*.hpp", "*.java", "*.js", "*.ts")

    def __init__(
        self,
        config: AppConfig,
        llm_factory: Optional[LLMClientFactory] = None,
        max_total_chars: int = 12000,
        max_files: int = 15,
    ):
        self.config = config
        self.llm_factory = llm_factory or LLMClientFactory(config)
        self.max_total_chars = max_total_chars
        self.max_files = max_files

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def read(
        self,
        paper_entry: Dict[str, Any],
        paper_summary: str = "",
        force_pull: bool = False,
    ) -> CoderResult:
        """
        读取并分析一篇论文对应的代码。

        Args:
            paper_entry: 知识库条目，必须含 ``github_url`` 与 ``is_open_source=True``。
            paper_summary: 论文阅读 Agent 的输出，用于交叉对照。
            force_pull: True 时即使本地已有代码也重新 git clone。

        行为：
            1. 若代码目录不存在/force_pull → git clone 到 ``code_dir/<repo_name>``
            2. 收集源码（前 max_files 个，总字符 ≤ max_total_chars）
            3. 调用代码阅读模型
        """
        stem = paper_entry.get("paper_stem") or Path(paper_entry.get("paper_path", "")).stem
        is_open = bool(paper_entry.get("is_open_source"))
        github_url = paper_entry.get("github_url") or ""
        existing = paper_entry.get("code_path") or ""

        if not is_open or not github_url:
            raise RuntimeError(f"[coder] {stem} 未标记为开源或缺少 GitHub URL")

        # 1) 决定 / 拉取 代码目录
        code_path = existing if (existing and Path(existing).exists() and not force_pull) else None
        if not code_path:
            code_path = self._pull_code(github_url)
            self._update_layer3_code_path(stem, code_path, github_url)

        # 2) 收集源码
        files, total_chars = self._collect_sources(Path(code_path))
        if not files:
            raise RuntimeError(f"[coder] {code_path} 下未发现受支持源码")

        # 3) 调 LLM
        llm = self.llm_factory.coder()
        prompt_parts = []
        if paper_summary:
            prompt_parts.append(f"## 论文方法概述\n{paper_summary[:3000]}\n")
        prompt_parts.append(f"## 仓库路径\n{code_path}\n")
        prompt_parts.append(f"## 源码（已截断，共 {len(files)} 个文件，{total_chars} 字符）\n")
        for fname, content in files:
            prompt_parts.append(f"### `{fname}`\n```\n{content}\n```\n")
        user_msg = "\n".join(prompt_parts)

        resp = safe_invoke(
            llm,
            [
                SystemMessage(content=CODER_SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ],
        )
        summary = resp.content if hasattr(resp, "content") else str(resp)

        return CoderResult(
            paper_stem=stem,
            code_path=str(code_path),
            summary=summary,
            files_analyzed=[f for f, _ in files],
            total_chars=total_chars,
        )

    # ------------------------------------------------------------------
    # git clone
    # ------------------------------------------------------------------
    def _pull_code(self, github_url: str) -> str:
        """git clone 到 code_dir/<repo>，并把路径返回。"""
        code_root = self.config.code_dir
        if not code_root:
            raise RuntimeError("[coder] config.code_dir 未配置，无法拉取代码")
        code_root = Path(code_root)
        code_root.mkdir(parents=True, exist_ok=True)

        repo_name = github_url.rstrip("/").split("/")[-1]
        if repo_name.endswith(".git"):
            repo_name = repo_name[:-4]
        project_dir = code_root / repo_name

        # 已存在则跳过
        if project_dir.exists() and any(project_dir.iterdir()):
            logger.info(f"[coder] {project_dir} 已存在，跳过 clone")
            return str(project_dir)

        project_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", github_url, str(project_dir)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if result.returncode != 0:
                import shutil
                shutil.rmtree(project_dir, ignore_errors=True)
                raise RuntimeError(f"git clone 失败：{result.stderr.strip()}")
        except subprocess.TimeoutExpired:
            import shutil
            shutil.rmtree(project_dir, ignore_errors=True)
            raise RuntimeError("git clone 超时（180s）")

        logger.info(f"[coder] 拉取成功 -> {project_dir}")
        return str(project_dir)

    # ------------------------------------------------------------------
    # 源码收集
    # ------------------------------------------------------------------
    def _collect_sources(self, code_dir: Path) -> List[tuple[str, str]]:
        """遍历受支持后缀，按优先级（小文件优先）取前 max_files 个，总字符不超 max_total_chars。"""
        collected: List[tuple[Path, int]] = []
        for ext in self.SUPPORTED_EXTS:
            collected.extend((p, p.stat().st_size) for p in code_dir.rglob(ext))
        # 跳过 .git/ 与很大文件
        collected = [
            (p, sz) for p, sz in collected
            if ".git" not in p.parts and sz < 200_000
        ]
        collected.sort(key=lambda x: x[1])
        selected: List[tuple[Path, int]] = []
        total = 0
        for p, sz in collected:
            if len(selected) >= self.max_files:
                break
            if total + sz > self.max_total_chars:
                continue
            selected.append((p, sz))
            total += sz

        out: List[tuple[str, str]] = []
        total_chars = 0
        for p, _ in selected:
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                logger.warning(f"[coder] 读 {p} 失败: {e}")
                continue
            out.append((str(p.relative_to(code_dir)), txt))
            total_chars += len(txt)
        return out, total_chars

    # ------------------------------------------------------------------
    # 更新第三层
    # ------------------------------------------------------------------
    def _update_layer3_code_path(self, stem: str, code_path: str, github_url: str) -> None:
        kb_path = self.config.layer3_path()
        if not kb_path or not kb_path.exists():
            return
        try:
            data = json.loads(kb_path.read_text(encoding="utf-8"))
            key = f"{stem}.pdf"
            if key in data:
                data[key]["code_path"] = code_path
                data[key]["is_open_source"] = True
                data[key]["github_url"] = github_url
                kb_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception as e:
            logger.warning(f"[coder] 更新 knowledge_base.json 失败: {e}")


# ---------------------------------------------------------------------------
# CLI 自检（不会被默认调用）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from core.config import load_config

    cfg = load_config()
    agent = CodeReaderAgent(cfg)
    paper = {
        "paper_stem": "ContextGS",
        "is_open_source": True,
        "github_url": "https://github.com/wyf0912/ContextGS",
        "code_path": "",
    }
    try:
        res = agent.read(paper)
        print(res.summary[:1000])
    except Exception as e:
        print(f"跳过自检：{e}")
