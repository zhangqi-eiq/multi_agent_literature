# -*- coding: utf-8 -*-
"""
agent_core.repair_layer3 —— 补抽缺失的 layer3 metadata
=========================================================
Phase 7：用 LLM 给指定 stem 补抽「论文主要方法 / 性能指标总结 / 关键词 /
细分领域 / 是否开源 / 开源链接 / 章节数」等缺失字段，merge 到 layer3_index.json。

用法：
    PYTHONIOENCODING=utf-8 /d/soft/conda_env/torch_demo/python.exe -X utf8 \
        -m agent_core.repair_layer3 --stem 3d-hgs

    # 一次修多篇
    /d/soft/conda_env/torch_demo/python.exe -X utf8 \
        -m agent_core.repair_layer3 --stems 3d-hgs contextgs
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

# 把上级目录加到 sys.path（让 config_loader 等可被找到）
_AGENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_AGENT_DIR))
sys.path.insert(0, str(_AGENT_DIR.parent))

# 加载工程根 .env（与 bridge.py 一致；保证 DEEPSEEK_API_KEY 等被展开）
_PROJECT_ROOT = _AGENT_DIR.parent
_ENV_FILE = _PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(str(_ENV_FILE), override=False)
    except Exception:
        pass


def _read_md_text(stem: str, cfg) -> str:
    """读 full.md 的前 N 字作为 LLM 输入。"""
    md_path = cfg.extracted_dir / stem / "full.md"
    if not md_path.exists():
        return ""
    text = md_path.read_text(encoding="utf-8")
    # 取前 12000 字（避免太长超 token）
    if len(text) > 12000:
        text = text[:12000]
    return text


def _build_prompt(md_text: str) -> str:
    return """你是一名学术文献元数据抽取专家。请阅读以下论文 markdown 内容，输出严格 JSON：

{
    "title": "...",
    "abstract": "...",
    "authors": ["...", "..."],
    "keywords": ["...", "..."],
    "subfields": ["...", "..."],
    "method_summary": "300-500 字中文方法概述",
    "performance_summary": "100-200 字中文性能指标概述",
    "is_open_source": true|false,
    "github_url": "https://github.com/..."  // 没有就 ""
}

注意：
- keywords 3-6 个英文/中文关键词
- subfields 2-4 个细分领域（如"3D重建"、"神经辐射场"）
- method_summary 必须描述核心技术贡献
- performance_summary 列出具体数据集和指标
- 不要输出 JSON 以外的任何文字

论文内容：
""" + md_text


def _parse_json(text: str) -> dict:
    """从 LLM 输出中提取 JSON（容忍 ```json 包装、前后废话）。"""
    text = text.strip()
    # 去掉 ```json ... ``` 包装
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    if m:
        text = m.group(1)
    # 直接 search
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _count_sections(md_path: Path) -> int:
    """统计 markdown 中的二级章节数（## 1 / ## 2 / ...）。"""
    if not md_path.exists():
        return 0
    text = md_path.read_text(encoding="utf-8")
    return len(re.findall(r"^##\s+", text, re.MULTILINE))


def repair_one(stem: str, cfg, *, log: logging.Logger) -> dict:
    """补抽单篇 layer3 metadata。"""
    # 读 md
    md_text = _read_md_text(stem, cfg)
    if not md_text:
        return {"stem": stem, "ok": False, "error": f"no markdown at {cfg.extracted_dir / stem / 'full.md'}"}

    # 调 LLM
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model=cfg.controller_model.model,
        api_key=cfg.controller_model.api_key,
        base_url=cfg.controller_model.base_url,
        temperature=0.1,
    )
    try:
        resp = llm.invoke([
            SystemMessage(content="你是学术文献元数据抽取专家。输出严格 JSON。"),
            HumanMessage(content=_build_prompt(md_text)),
        ])
        meta = _parse_json(resp.content or "")
    except Exception as e:
        return {"stem": stem, "ok": False, "error": f"LLM 调用失败: {type(e).__name__}: {e}"}

    if not meta:
        return {"stem": stem, "ok": False, "error": "LLM 未返回有效 JSON"}

    # 清洗
    github_url = (meta.get("github_url") or "").strip()
    github_url = re.sub(r"[.,;)\]]+$", "", github_url)

    authors = meta.get("authors") or []
    if isinstance(authors, str):
        authors = [a.strip() for a in re.split(r"[,，;；]", authors) if a.strip()]
    elif not isinstance(authors, list):
        authors = []

    keywords = meta.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [k.strip() for k in re.split(r"[,，;；]", keywords) if k.strip()]
    elif not isinstance(keywords, list):
        keywords = []

    subfields = meta.get("subfields") or []
    if isinstance(subfields, str):
        subfields = [s.strip() for s in re.split(r"[,，;；]", subfields) if s.strip()]
    elif not isinstance(subfields, list):
        subfields = []

    is_open = bool(meta.get("is_open_source"))
    method = (meta.get("method_summary") or "").strip()
    perf = (meta.get("performance_summary") or "").strip()
    abstract = (meta.get("abstract") or "").strip()
    title = (meta.get("title") or "").strip()

    # merge 到 layer3 JSON
    l3_path = cfg.l3_dir
    if not l3_path.exists():
        return {"stem": stem, "ok": False, "error": f"layer3 JSON 不存在：{l3_path}"}
    kb = json.loads(l3_path.read_text(encoding="utf-8"))
    old = kb.get(stem) or {}
    is_new = stem not in kb

    section_count = _count_sections(cfg.extracted_dir / stem / "full.md")
    paper_path = old.get("原始文献路径") or str((cfg.pdf_dir / f"{stem}.pdf").resolve())

    new_entry = {
        **old,
        "标题": title or old.get("标题") or stem,
        "作者": authors or old.get("作者") or [],
        "摘要": abstract or old.get("摘要") or "",
        "关键词": keywords,
        "细分领域": subfields,
        "论文主要方法": method,
        "性能指标总结": perf,
        "原始文献路径": paper_path,
        "Qdrant_collection": old.get("Qdrant_collection") or f"agent_graph_{stem}",
        "RAG_chunks": old.get("RAG_chunks") or 0,
        "章节数": section_count or old.get("章节数") or 0,
        "是否开源": is_open,
        "开源链接": github_url,
        "extracted_at": old.get("extracted_at") or time.strftime("%Y-%m-%d %H:%M:%S"),
        "scanned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # 保留旧字段（如 has_md / md_path / code_path 等），但补 None
    new_entry.setdefault("详细方法解释路径", None)
    new_entry.setdefault("是否已有详细解释md", False)
    new_entry.setdefault("代码详细路径", None)

    kb[stem] = new_entry
    kb["文献数量"] = sum(1 for k in kb if k != "文献数量")
    l3_path.write_text(
        json.dumps(kb, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "stem": stem,
        "ok": True,
        "is_new": is_new,
        "fields_added": ["关键词", "细分领域", "论文主要方法", "性能指标总结", "章节数", "是否开源", "开源链接"],
        "method_summary_len": len(method),
        "perf_summary_len": len(perf),
        "keywords_count": len(keywords),
        "subfields_count": len(subfields),
        "is_open_source": is_open,
        "github_url": github_url,
    }


def main():
    parser = argparse.ArgumentParser(description="补抽 layer3 metadata")
    parser.add_argument("--stem", help="单 stem")
    parser.add_argument("--stems", nargs="+", help="多 stem")
    parser.add_argument("--rewrite-paths", action="store_true",
                        help="批量重写 原始文献路径 到 cfg.pdf_dir（不调 LLM）")
    parser.add_argument("--keep-existing", action="store_true",
                        help="与 --rewrite-paths 配合：原路径仍有效时不重写")
    parser.add_argument("--dry-run", action="store_true",
                        help="与 --rewrite-paths 配合：只打印不写")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    log = logging.getLogger("repair_layer3")

    from config_loader import load_config
    cfg = load_config()

    # 批量重写路径（特殊模式，不调 LLM）
    if args.rewrite_paths:
        return rewrite_paths(cfg, dry_run=args.dry_run, keep_existing=args.keep_existing, log=log)

    if args.stem:
        stems = [args.stem]
    elif args.stems:
        stems = args.stems
    else:
        # 默认：layer3 JSON 中所有 stem 都扫一遍
        kb = json.loads(cfg.l3_dir.read_text(encoding="utf-8"))
        stems = [k for k in kb if k != "文献数量"]

    results = []
    for stem in stems:
        log.info(f"=== 补抽 {stem} ===")
        r = repair_one(stem, cfg, log=log)
        results.append(r)
        if r.get("ok"):
            log.info(
                f"  ✓ {stem}：keywords={r['keywords_count']} subfields={r['subfields_count']} "
                f"method_chars={r['method_summary_len']} perf_chars={r['perf_summary_len']} "
                f"open={r['is_open_source']} github={r['github_url'][:40] or '(empty)'}"
            )
        else:
            log.error(f"  ✗ {stem}：{r.get('error')}")

    print()
    print("=" * 60)
    print("  ✅ repair_layer3 完成")
    print("=" * 60)
    for r in results:
        print(f"  {r.get('stem', '?')}: {'✓' if r.get('ok') else '✗ ' + r.get('error', '')}")
    print()
    print(f"  layer3 JSON：{cfg.l3_dir}")


def rewrite_paths(cfg, *, dry_run: bool = False, keep_existing: bool = False, log: logging.Logger) -> int:
    """批量重写 layer3 条目的「原始文献路径」到 cfg.pdf_dir/<stem>.pdf。

    设计（Phase 8）：
      - 旧路径若失效（不存在）→ 强制重写到 cfg.pdf_dir/<stem>.pdf
      - 旧路径若有效 → 默认也重写（用 --keep-existing 跳过）
      - 检查 cfg.pdf_dir/<stem>.pdf 是否存在；不存在给出 WARN（PDF 还没搬到新位置）

    Returns:
        0 = 成功；1 = 错误
    """
    if not cfg.l3_dir.exists():
        log.error(f"layer3 JSON 不存在：{cfg.l3_dir}")
        return 1
    kb = json.loads(cfg.l3_dir.read_text(encoding="utf-8"))
    pdf_dir = cfg.pdf_dir
    changed = []
    skipped = []
    warnings = []

    for stem, entry in kb.items():
        if stem == "文献数量":
            continue
        old_path = entry.get("原始文献路径") or ""
        new_path = str((pdf_dir / f"{stem}.pdf").resolve())
        pdf_in_new = (pdf_dir / f"{stem}.pdf").exists()

        # 1) PDF 在 cfg.pdf_dir 不存在 → warn
        if not pdf_in_new:
            warnings.append(f"  ⚠ {stem}: cfg.pdf_dir/{stem}.pdf 不存在（旧路径 {old_path} 是否有效？）")

        # 2) 旧路径仍有效且 --keep-existing → 跳过
        if old_path and Path(old_path).exists() and keep_existing:
            skipped.append(f"  → {stem}: 跳过（旧路径仍有效 {old_path}）")
            continue

        # 3) 旧路径 == 新路径 → 跳过
        try:
            if old_path and Path(old_path).resolve() == Path(new_path):
                skipped.append(f"  → {stem}: 已正确（{new_path}）")
                continue
        except Exception:
            pass

        # 4) 重写
        changed.append((stem, old_path, new_path))

    if not changed and not warnings:
        log.info("无需重写：所有条目路径都已正确。")
        return 0

    print()
    print("=" * 64)
    print("  🔧 重写 原始文献路径 → cfg.pdf_dir/<stem>.pdf")
    print("=" * 64)
    if warnings:
        print("\n[WARNING]")
        for w in warnings:
            print(w)
    if skipped:
        print("\n[SKIPPED]")
        for s in skipped:
            print(s)
    if changed:
        print("\n[TO CHANGE]")
        for stem, old, new in changed:
            print(f"  {stem}:")
            print(f"    OLD: {old}")
            print(f"    NEW: {new}")

    if dry_run:
        print("\n[DRY-RUN] 未写入。去掉 --dry-run 真正保存。")
        return 0

    # 真正写
    for stem, _, new in changed:
        kb[stem]["原始文献路径"] = new
        kb[stem]["scanned_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    kb["文献数量"] = sum(1 for k in kb if k != "文献数量")
    cfg.l3_dir.write_text(
        json.dumps(kb, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n✅ 已写入 {cfg.l3_dir}（{len(changed)} 条变更）")
    return 0


if __name__ == "__main__":
    main()