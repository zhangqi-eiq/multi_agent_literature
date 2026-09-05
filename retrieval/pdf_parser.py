# -*- coding: utf-8 -*-
"""
retrieval.pdf_parser
====================
**第一层 PDF 解析**：从用户 PDF → ``<parsed_dir>/<stem>/extracted.md`` + ``<parsed_dir>/<stem>/images/``。

支持两种后端：

1. **本地 PyMuPDF** —— 离线、零依赖（只需 ``pymupdf`` + ``Pillow``）；
   - 逐页 ``get_text()`` 抽文本 + ``get_pixmap()`` 渲染 150 DPI 整页图；
   - 适合：内网/无 token 的本地小规模解析。

2. **MinerU 精准解析 API** —— 在线、高质量（识别公式 / 表格 / 跨页结构 / 图片命名）；
   - 调用 ``retrieval.mineru_client.MineruClient.parse_file``；
   - 输出：``full.md`` + ``images/`` + ``layout.json`` + ``content_list.json`` + ``model.json``；
   - 适合：发表级论文，需要结构化数据（章节、图表、参考文献）。

两种后端**对外**统一接口 ``parse_pdf()``，输出 ``ParseResult`` 字段一致。

输出目录约定（兼容已有 pipeline ``retrieval_pipeline.py``）：
    <parsed_root>/<stem>/
        extracted.md            # 主入口（两套后端都会生成）
        full.md                 # 仅 MinerU（原始结构化 md）
        images/                 # 截图目录
        layout.json             # 仅 MinerU（页面版式 + 文字块 bbox）
        content_list.json       # 仅 MinerU（按块类型分类：title/text/image/table/...）
        model.json              # 仅 MinerU（模型原始输出，用于复现）
        origin.pdf              # 仅 MinerU（带标注的原 PDF，便于溯源）

便捷：
    - ``extract_key_data(content_list_path)`` —— 从 content_list.json 抽取结构化数据
      （标题 / 章节 / 图片 / 表格 / 摘要 / 作者）作为"关键数据"。

线程：
    - PyMuPDF 不是线程安全的，每次解析在一个独立 doc 实例里完成
    - MinerU 调用是阻塞的（上传 + 轮询 + 下载），用同步 API；长任务应放到 worker 线程
"""
from __future__ import annotations

import hashlib
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Union

logger = logging.getLogger(__name__)

ProgressCB = Optional[Callable[[int, int, str], None]]


# ---------------------------------------------------------------------------
# 后端选择
# ---------------------------------------------------------------------------
class Backend:
    """解析后端选择常量。"""

    LOCAL = "local"      # PyMuPDF 本地
    MINERU = "mineru"    # MinerU 精准解析 API
    AUTO = "auto"        # 自动：有 token 则 mineru，否则降级 local


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class ParseResult:
    """单篇 PDF 解析结果（两种后端共用）。"""

    stem: str
    pdf_path: str
    backend: str = ""               # "local" | "mineru"
    md_path: str = ""               # extracted.md
    full_md_path: str = ""          # MinerU 的 full.md（local 为空）
    images_dir: str = ""
    image_count: int = 0
    page_count: int = 0
    char_count: int = 0
    layout_path: str = ""           # MinerU 的 layout.json
    content_list_path: str = ""     # MinerU 的 content_list.json
    model_path: str = ""            # MinerU 的 model.json
    elapsed_seconds: float = 0.0
    skipped: bool = False           # 已存在 extracted.md 且未 force
    error: str = ""

    def to_dict(self) -> dict:
        """返回 dict 形式，方便前端展示。"""
        return {
            "stem": self.stem,
            "pdf_path": self.pdf_path,
            "backend": self.backend,
            "md_path": self.md_path,
            "full_md_path": self.full_md_path,
            "images_dir": self.images_dir,
            "image_count": self.image_count,
            "page_count": self.page_count,
            "char_count": self.char_count,
            "layout_path": self.layout_path,
            "content_list_path": self.content_list_path,
            "model_path": self.model_path,
            "elapsed_seconds": round(self.elapsed_seconds, 2),
            "skipped": self.skipped,
            "error": self.error,
        }


@dataclass
class BatchResult:
    """批量解析汇总。"""

    results: List[ParseResult] = field(default_factory=list)
    total: int = 0
    new_count: int = 0
    skipped_count: int = 0
    error_count: int = 0
    errors: List[str] = field(default_factory=list)
    backend: str = ""               # 本批实际用的后端


# ---------------------------------------------------------------------------
# 通用工具：文件存在性 + 强制重解析
# ---------------------------------------------------------------------------
def _should_skip(out_md: Path, force: bool) -> bool:
    return out_md.exists() and not force


def _ensure_dirs(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)


def _make_extracted_alias(full_md: Path, out_dir: Path) -> Path:
    """
    用 MinerU 的 full.md 生成 extracted.md 别名（拷贝）。
    这样下游 pipeline 只认 extracted.md，对两种后端完全透明。
    """
    target = out_dir / "extracted.md"
    if not target.exists():
        try:
            shutil.copy2(str(full_md), str(target))
        except Exception as e:  # noqa: BLE001
            logger.warning("[pdf_parser] 复制 full.md→extracted.md 失败: %s", e)
    return target


def _stabilize_mineru_files(out_dir: Path) -> dict:
    """
    MinerU v2 输出文件名前带 UUID，本函数把核心文件**重命名**成稳定名：
        <uuid>_content_list.json → content_list.json
        <uuid>_model.json        → model.json
        <uuid>_origin.pdf        → origin.pdf
        layout.json              → layout.json（已是稳定名）
        full.md                  → full.md（已是稳定名）

    返回每个稳定文件路径，找不到的字段为空串。
    """
    paths = {
        "layout": "",
        "content_list": "",
        "model": "",
        "origin_pdf": "",
        "full_md": "",
    }
    if not out_dir.exists():
        return paths

    # full.md
    full_md = next((p for p in out_dir.glob("full*.md")), None)
    if full_md:
        target = out_dir / "full.md"
        if full_md != target:
            full_md.rename(target)
        full_md = target
        paths["full_md"] = str(full_md)

    # layout.json (通常已是稳定名)
    for p in out_dir.glob("layout*.json"):
        target = out_dir / "layout.json"
        if p != target:
            p.rename(target)
        paths["layout"] = str(target)
        break

    # content_list.json (v2 输出形如 <uuid>_content_list.json)
    for p in out_dir.glob("*content_list*.json"):
        if "_v2" in p.name.lower():
            continue
        target = out_dir / "content_list.json"
        if p != target:
            p.rename(target)
        paths["content_list"] = str(target)
        break

    # model.json
    for p in out_dir.glob("*model*.json"):
        target = out_dir / "model.json"
        if p != target:
            p.rename(target)
        paths["model"] = str(target)
        break

    # origin.pdf
    for p in out_dir.glob("*origin*.pdf"):
        target = out_dir / "origin.pdf"
        if p != target:
            p.rename(target)
        paths["origin_pdf"] = str(target)
        break

    return paths


# ===========================================================================
# 后端 1：本地 PyMuPDF
# ===========================================================================
def parse_pdf_to_markdown(
    pdf_path: Path,
    parsed_root: Path,
    *,
    force: bool = False,
    image_dpi: int = 150,
    image_quality: int = 85,
    progress_cb: ProgressCB = None,
) -> ParseResult:
    """把一篇 PDF 解析到 ``parsed_root/<stem>/extracted.md`` + ``images/``（本地 PyMuPDF）。"""
    import time

    pdf_path = Path(pdf_path)
    parsed_root = Path(parsed_root)
    stem = pdf_path.stem

    out_dir = parsed_root / stem
    out_md = out_dir / "extracted.md"
    out_imgs = out_dir / "images"

    res = ParseResult(stem=stem, pdf_path=str(pdf_path), backend=Backend.LOCAL)

    if not pdf_path.exists():
        res.error = f"PDF 不存在：{pdf_path}"
        return res

    # 已解析过 → 跳过
    if _should_skip(out_md, force):
        res.skipped = True
        res.md_path = str(out_md)
        res.images_dir = str(out_imgs) if out_imgs.exists() else ""
        try:
            res.char_count = out_md.stat().st_size
            if res.images_dir:
                res.image_count = sum(1 for _ in Path(res.images_dir).iterdir() if _.is_file())
        except Exception:
            pass
        return res

    _ensure_dirs(out_dir)

    try:
        import fitz  # PyMuPDF
    except ImportError:
        res.error = "缺少 PyMuPDF（pip install pymupdf）"
        return res

    t0 = time.time()
    try:
        doc = fitz.open(str(pdf_path))
        res.page_count = len(doc)

        pages_md: List[str] = []
        img_count_total = 0

        for page_idx, page in enumerate(doc, start=1):
            if progress_cb:
                progress_cb(page_idx, res.page_count, f"解析 {stem} 第 {page_idx}/{res.page_count} 页")

            # 1) 文本（PyMuPDF 自带布局感知）
            text = page.get_text("text") or ""
            text = text.strip()

            # 2) 渲染页面为图片
            page_md = ""
            if text:
                paragraphs = re.split(r"\n{3,}", text)
                cleaned = []
                for p in paragraphs:
                    p = p.strip()
                    if not p:
                        continue
                    if len(p) < 80 and "\n" not in p and re.match(r"^[#0-9A-Za-z一-龥]", p):
                        cleaned.append(f"## {p}\n")
                    else:
                        cleaned.append(p + "\n")
                page_md = "\n".join(cleaned)

            # 3) 渲染页面图（确定性文件名）
            try:
                pix = page.get_pixmap(dpi=image_dpi, alpha=False)
                png_bytes = pix.tobytes("png")
                h = hashlib.sha256(png_bytes).hexdigest()
                img_name = f"{h}.jpg"
                img_path = out_imgs / img_name
                if not img_path.exists():
                    try:
                        from PIL import Image
                        import io as _io
                        with Image.open(_io.BytesIO(png_bytes)) as im:
                            if im.mode != "RGB":
                                im = im.convert("RGB")
                            im.save(img_path, "JPEG", quality=image_quality, optimize=True)
                    except Exception:
                        img_path.write_bytes(png_bytes)
                if page_md:
                    page_md += "\n\n"
                page_md += f"![](images/{img_name})\n"
                img_count_total += 1
            except Exception as e:
                logger.warning(f"[pdf_parser.local] {stem} 第 {page_idx} 页渲染失败: {e}")

            if page_md.strip():
                pages_md.append(f"<!-- Page {page_idx} -->\n\n{page_md}\n")

        doc.close()

        body = f"# {stem}\n\n" + "\n".join(pages_md)
        out_md.write_text(body, encoding="utf-8")

        res.md_path = str(out_md)
        res.images_dir = str(out_imgs)
        res.image_count = img_count_total
        res.char_count = len(body)
        res.elapsed_seconds = time.time() - t0
        return res

    except Exception as e:  # noqa: BLE001
        logger.exception(f"[pdf_parser.local] {stem} 失败")
        res.error = str(e)
        return res


# ===========================================================================
# 后端 2：MinerU 精准解析 API
# ===========================================================================
def parse_pdf_with_mineru(
    pdf_path: Path,
    parsed_root: Path,
    *,
    api_key: str = "",
    force: bool = False,
    language: str = "en",
    model_version: str = "pipeline",
    enable_formula: bool = True,
    enable_table: bool = True,
    is_ocr: bool = False,
    keep_zip: bool = False,
    timeout: int = 1800,
    progress_cb: ProgressCB = None,
) -> ParseResult:
    """
    用 MinerU 精准解析 API 把 PDF → Markdown + 结构化 JSON。

    Args:
        api_key:      Bearer Token（不能为空）
        language:     "en" / "ch" —— 适配英文学术论文传 "en"
        model_version: "pipeline" / "vlm" / "MinerU-HTML"
        enable_formula / enable_table / is_ocr: 解析能力开关
    """
    import time

    pdf_path = Path(pdf_path)
    parsed_root = Path(parsed_root)
    stem = pdf_path.stem

    out_dir = parsed_root / stem
    out_md = out_dir / "extracted.md"

    res = ParseResult(stem=stem, pdf_path=str(pdf_path), backend=Backend.MINERU)

    if not pdf_path.exists():
        res.error = f"PDF 不存在：{pdf_path}"
        return res

    if not api_key:
        res.error = "MinerU api_key 为空，无法调用 MinerU"
        return res

    # 已存在 → 跳过
    if _should_skip(out_md, force):
        res.skipped = True
        res.md_path = str(out_md)
        if (out_dir / "full.md").exists():
            res.full_md_path = str(out_dir / "full.md")
        if (out_dir / "images").exists():
            res.images_dir = str(out_dir / "images")
        if (out_dir / "layout.json").exists():
            res.layout_path = str(out_dir / "layout.json")
        if (out_dir / "content_list.json").exists():
            res.content_list_path = str(out_dir / "content_list.json")
        if (out_dir / "model.json").exists():
            res.model_path = str(out_dir / "model.json")
        try:
            res.char_count = out_md.stat().st_size
        except Exception:
            pass
        # 估算 image_count
        if res.images_dir:
            try:
                res.image_count = sum(1 for _ in Path(res.images_dir).iterdir())
            except Exception:
                pass
        return res

    _ensure_dirs(out_dir)

    try:
        from retrieval.mineru_client import MineruClient
    except ImportError as e:  # noqa: BLE001
        res.error = f"无法 import mineru_client: {e}"
        return res

    t0 = time.time()

    def _cb(cur: int, tot: int, msg: str):
        if progress_cb:
            progress_cb(cur, tot, f"[MinerU] {msg}")

    try:
        if progress_cb:
            progress_cb(0, 100, f"申请 MinerU 上传链接 ...")

        client = MineruClient(api_key=api_key)
        mineru_res = client.parse_file(
            pdf_path=str(pdf_path),
            output_dir=str(parsed_root),
            formats=("md", "json", "images"),
            model_version=model_version,
            language=language,
            is_ocr=is_ocr,
            enable_formula=enable_formula,
            enable_table=enable_table,
            extra_formats=(),
            timeout=timeout,
            poll_interval=5,
            keep_zip=keep_zip,
        )

        # 稳定化文件名
        paths = _stabilize_mineru_files(out_dir)
        res.full_md_path = paths.get("full_md", "")
        res.layout_path = paths.get("layout", "")
        res.content_list_path = paths.get("content_list", "")
        res.model_path = paths.get("model", "")

        # 创建 extracted.md 别名（拷贝 full.md），下游 pipeline 只看 extracted.md
        if res.full_md_path and Path(res.full_md_path).exists():
            res.md_path = str(_make_extracted_alias(Path(res.full_md_path), out_dir))
            try:
                res.char_count = Path(res.md_path).stat().st_size
            except Exception:
                pass
        else:
            # 兜底：MinerU 没产出 full.md（极少见）
            res.error = "MinerU 未产出 full.md"

        # 图片目录
        img_dir = out_dir / "images"
        if img_dir.exists():
            res.images_dir = str(img_dir)
            try:
                res.image_count = sum(1 for _ in img_dir.iterdir() if _.is_file())
            except Exception:
                pass

        # 页数：从 layout.json 估算（若 layout 有 page_idx 字段）
        if res.layout_path:
            try:
                import json
                with open(res.layout_path, "r", encoding="utf-8") as f:
                    layout = json.load(f)
                pdf_info = layout.get("pdf_info") or []
                if pdf_info:
                    res.page_count = len(pdf_info)
            except Exception:
                pass

        res.elapsed_seconds = time.time() - t0
        return res

    except Exception as e:  # noqa: BLE001
        logger.exception(f"[pdf_parser.mineru] {stem} 失败")
        res.error = str(e)
        return res


# ===========================================================================
# 统一入口
# ===========================================================================
def parse_pdf(
    pdf_path: Path,
    parsed_root: Path,
    *,
    backend: str = Backend.AUTO,
    mineru_api_key: str = "",
    mineru_language: str = "en",
    mineru_model_version: str = "pipeline",
    mineru_enable_formula: bool = True,
    mineru_enable_table: bool = True,
    force: bool = False,
    progress_cb: ProgressCB = None,
    **kwargs,
) -> ParseResult:
    """
    统一 PDF 解析入口。

    Args:
        backend:         "auto" | "local" | "mineru"
        mineru_api_key:  当 backend ∈ {auto, mineru} 时使用；auto 模式下为空则降级 local
        mineru_language: 传给 MinerU 的语言代码（默认 "en"，适配学术论文）

    其余 kwargs 透传给具体后端。
    """
    backend = (backend or Backend.AUTO).lower()

    if backend == Backend.AUTO:
        backend = Backend.MINERU if mineru_api_key else Backend.LOCAL

    if backend == Backend.MINERU:
        if not mineru_api_key:
            logger.warning("[pdf_parser] backend=mineru 但 api_key 为空，自动降级为 local")
            backend = Backend.LOCAL

    if backend == Backend.MINERU:
        return parse_pdf_with_mineru(
            pdf_path,
            parsed_root,
            api_key=mineru_api_key,
            force=force,
            language=mineru_language,
            model_version=mineru_model_version,
            enable_formula=mineru_enable_formula,
            enable_table=mineru_enable_table,
            progress_cb=progress_cb,
        )

    # fallback: local
    return parse_pdf_to_markdown(
        pdf_path,
        parsed_root,
        force=force,
        progress_cb=progress_cb,
    )


# ---------------------------------------------------------------------------
# 批量解析
# ---------------------------------------------------------------------------
def parse_directory(
    pdf_dir: Path,
    parsed_root: Path,
    *,
    backend: str = Backend.AUTO,
    mineru_api_key: str = "",
    mineru_language: str = "en",
    force: bool = False,
    progress_cb: ProgressCB = None,
    **kwargs,
) -> BatchResult:
    """把 ``pdf_dir`` 下所有 PDF 解析到 ``parsed_root``（自动按 backend 分发）。"""
    pdf_dir = Path(pdf_dir)
    parsed_root = Path(parsed_root)

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    batch = BatchResult(total=len(pdfs), backend=backend)

    if not pdfs:
        if progress_cb:
            progress_cb(0, 0, f"目录 {pdf_dir} 中没有 PDF")
        return batch

    for i, pdf in enumerate(pdfs, start=1):
        if progress_cb:
            progress_cb(i - 1, len(pdfs), f"({i}/{len(pdfs)}) {pdf.name[:30]}")
        r = parse_pdf(
            pdf,
            parsed_root,
            backend=backend,
            mineru_api_key=mineru_api_key,
            mineru_language=mineru_language,
            force=force,
            progress_cb=lambda cur, tot, msg, _p=pdf.name: (
                progress_cb and progress_cb(cur, tot, f"{_p[:20]} {msg}")
            ),
            **kwargs,
        )
        batch.results.append(r)
        if r.error:
            batch.error_count += 1
            batch.errors.append(f"{pdf.name}: {r.error}")
        elif r.skipped:
            batch.skipped_count += 1
        else:
            batch.new_count += 1

    if progress_cb:
        progress_cb(
            len(pdfs), len(pdfs),
            f"完成（{backend}）：新增 {batch.new_count}，跳过 {batch.skipped_count}，失败 {batch.error_count}",
        )
    return batch


# ===========================================================================
# 关键数据提取（从 MinerU content_list.json）
# ===========================================================================
def extract_key_data(content_list_path: Union[str, Path]) -> dict:
    """
    从 MinerU 输出的 content_list.json 抽取结构化"关键数据"。

    Returns:
        {
          "title":     str | None,
          "authors":   [str, ...],
          "abstract":  str | None,
          "sections":  [{"level": int, "title": str, "page": int}, ...],
          "figures":   [{"caption": str, "page": int, "img_path": str}, ...],
          "tables":    [{"caption": str, "page": int}, ...],
          "references": [str, ...],
          "total_blocks": int,
        }
    """
    import json

    p = Path(content_list_path)
    if not p.exists():
        return {"error": f"找不到 {p}", "total_blocks": 0}

    try:
        with open(p, "r", encoding="utf-8") as f:
            blocks = json.load(f)
    except Exception as e:
        return {"error": f"读取失败：{e}", "total_blocks": 0}

    if not isinstance(blocks, list):
        return {"error": "content_list.json 顶层不是 list", "total_blocks": 0}

    title = None
    authors: List[str] = []
    abstract: Optional[str] = None
    sections: List[dict] = []
    figures: List[dict] = []
    tables: List[dict] = []
    references: List[str] = []
    in_abstract = False
    in_references = False

    for blk in blocks:
        btype = blk.get("type", "")
        text = (blk.get("text") or blk.get("content") or "").strip()
        page_idx = blk.get("page_idx", 0)
        text_level = blk.get("text_level")

        # 标题：btype=="title"（v1） OR text_level==1 且在 page 0/1（v2 实际结构）
        if title is None and text and page_idx <= 1:
            if btype == "title" or (text_level == 1 and len(text) < 300):
                title = text
                continue

        # 作者：title 之后第一个非空文本块（典型"姓 名 姓 名"或含 @email）
        if title and not authors and btype == "text" and page_idx <= 1 and text:
            # 含 email → 学术作者 + 单位信息
            if "@" in text or re.search(r"[A-Z][a-z]+\s+[A-Z][a-z]+", text):
                # 多行：第一行是作者列表，第二行是单位 / email
                lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
                # 选含"姓 名"模式但不含 @ 的那些行作为作者
                author_lines = [
                    ln for ln in lines
                    if not "@" in ln
                    and re.search(r"[A-Z][a-z]+\s+[A-Z]", ln)
                ]
                if author_lines:
                    # 把第一作者行按"首字母大写的双字"切成多个名字
                    first = author_lines[0]
                    # 名字 = 一个大写开头的词 + 空格 + 一个大写开头的词（可多字母）
                    names = re.findall(r"[A-Z][a-z]+\s+[A-Z][a-zA-Z]+", first)
                    if names:
                        authors = names
                    else:
                        authors = [first]
            continue

        # 摘要
        if (text_level == 2 or (btype == "text" and len(text) < 30)) and re.match(r"^Abstract$", text, re.IGNORECASE):
            in_abstract = True
            in_references = False
            continue
        if in_abstract and btype == "text" and text:
            abstract = text
            in_abstract = False
            continue

        # 章节
        if btype == "text" and text_level and text_level >= 2:
            # 类似 "1 Introduction" / "2 Method" / "2.1 Related work"
            if re.match(r"^(\d+(\.\d+)*\s+|[A-Z][A-Za-z]+\s*$)", text):
                sections.append({
                    "level": int(text_level),
                    "title": text,
                    "page": page_idx,
                })

        # 图片（v2 的 image_caption 是 list[str]，需要 join）
        if btype in ("image", "figure"):
            fig_caption = blk.get("image_caption") or blk.get("caption") or ""
            if isinstance(fig_caption, list):
                fig_caption = " ".join(str(x) for x in fig_caption)
            img_path = blk.get("img_path") or blk.get("image_path") or ""
            figures.append({
                "caption": str(fig_caption).strip(),
                "page": page_idx,
                "img_path": img_path,
            })

        # 表格
        if btype == "table":
            tbl_caption = blk.get("table_caption") or blk.get("caption") or ""
            if isinstance(tbl_caption, list):
                tbl_caption = " ".join(str(x) for x in tbl_caption)
            tables.append({
                "caption": str(tbl_caption).strip(),
                "page": page_idx,
            })

        # 参考文献区：text 包含 References / Bibliography（任意 text_level）
        if btype == "text" and re.match(r"^\s*(References?|Bibliography)\s*$", text, re.IGNORECASE):
            in_references = True
            in_abstract = False
            continue

        # v2 格式：参考文献是 type=='list' + sub_type=='ref_text'，每条在 list_items
        if btype == "list":
            sub_type = blk.get("sub_type") or ""
            if "ref" in sub_type.lower() or in_references:
                items = blk.get("list_items") or []
                for it in items:
                    if isinstance(it, str) and it.strip():
                        references.append(it.strip())
                in_references = True
            continue

        if in_references and btype == "text" and text:
            # 一条参考文献通常以 [n] 或 "1." 开头
            for line in text.splitlines():
                line = line.strip()
                if line and (line.startswith("[") or re.match(r"^\d+\.", line)):
                    references.append(line)

    return {
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "sections": sections,
        "figures": figures,
        "tables": tables,
        "references": references[:50],     # 截断前 50 条
        "total_blocks": len(blocks),
    }


# ---------------------------------------------------------------------------
# 简易自检
# ---------------------------------------------------------------------------
if __name__ == "__main__":  # pragma: no cover
    import sys
    if len(sys.argv) < 3:
        print("usage: python -m retrieval.pdf_parser <pdf_dir> <parsed_root> [--force] [--backend local|mineru|auto]")
        sys.exit(1)
    pdf_dir = Path(sys.argv[1])
    parsed_root = Path(sys.argv[2])
    force = "--force" in sys.argv
    backend = "auto"
    for i, a in enumerate(sys.argv):
        if a == "--backend" and i + 1 < len(sys.argv):
            backend = sys.argv[i + 1]
    batch = parse_directory(pdf_dir, parsed_root, backend=backend, force=force)
    print(f"backend={batch.backend} total={batch.total} new={batch.new_count} skipped={batch.skipped_count} errors={batch.error_count}")
    for e in batch.errors:
        print("  err:", e)