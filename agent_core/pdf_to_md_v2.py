"""
MinerU 精准解析 API 库与 CLI 工具

为什么不用 Agent 轻量解析 API：
    - 文件大小上限 10MB，页数上限 20 页
    - 大文档直接超限

本模块使用精准解析 API：
    - 文件 ≤200MB，页数 ≤200 页
    - 每日 1000 页高优先级额度
    - 需要 Bearer Token
    - 输出 zip 包，含 full.md / *.json / images/ 等

两种使用方式：

1. 作为库：
    from pdf_to_md_v2 import MineruClient, ParseOptions, ParseResult
    client = MineruClient(api_key="...")
    result = client.parse_file(
        "doc.pdf",
        output_dir="./out",
        formats=("md", "images"),
        model_version="pipeline",
        language="en",
    )

2. 作为 CLI：
    python pdf_to_md_v2.py --pdf doc.pdf --output-dir ./out \\
                           --format md,images --log-file parse.log
"""

import argparse
import logging
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import requests

# ===================== 常量 =====================

BASE_URL = "https://mineru.net/api/v4"
DEFAULT_API_KEY_FILE = "api_key.txt"
DEFAULT_TIMEOUT = 1800          # 秒
DEFAULT_POLL_INTERVAL = 5       # 秒
DEFAULT_MODEL_VERSION = "pipeline"
DEFAULT_LANGUAGE = "en"        # 适配英文论文场景；中文文档请传 ch
DEFAULT_FORMATS = ("md", "images")
VALID_FORMATS = ("md", "markdown", "json", "images", "html", "all")

logger = logging.getLogger("mineru")


# ===================== 库 API =====================

@dataclass
class ParseResult:
    """单次解析的结果摘要，方便调用方继续处理。"""
    pdf_path: str
    output_dir: str
    markdown_path: str | None = None
    json_paths: list[str] = field(default_factory=list)
    image_dir: str | None = None
    zip_path: str | None = None
    zip_url: str = ""
    batch_id: str = ""
    elapsed_seconds: float = 0.0


@dataclass
class ParseOptions:
    """解析选项，全部字段都有默认值。"""
    output_dir: str = "."
    formats: tuple[str, ...] = DEFAULT_FORMATS
    model_version: str = DEFAULT_MODEL_VERSION
    language: str = DEFAULT_LANGUAGE
    is_ocr: bool = False
    enable_formula: bool = True
    enable_table: bool = True
    extra_formats: tuple[str, ...] = ()       # 提交时附加 docx / html
    timeout: int = DEFAULT_TIMEOUT
    poll_interval: int = DEFAULT_POLL_INTERVAL
    keep_zip: bool = False                    # 解压后是否保留 result.zip


class MineruClient:
    """MinerU 精准解析 API 客户端。"""

    def __init__(self, api_key: str, base_url: str = BASE_URL):
        if not api_key:
            raise ValueError("api_key 不能为空")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    # ----------- 主入口（其他脚本调用此方法） -----------

    def parse_file(self, pdf_path: str, **kwargs) -> ParseResult:
        """解析单个 PDF，返回 ParseResult。

        关键字参数全部透传给 ParseOptions，常用字段：
            output_dir, formats, model_version, language, is_ocr,
            enable_formula, enable_table, extra_formats,
            timeout, poll_interval, keep_zip
        """
        opts = ParseOptions(**kwargs)
        pdf = Path(pdf_path)
        self._validate_pdf(pdf)

        out_dir = Path(opts.output_dir) / pdf.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        size_mb = pdf.stat().st_size / 1024 / 1024
        logger.info("目标 PDF:   %s (%.1f MB)", pdf, size_mb)
        logger.info("输出目录:   %s", out_dir)
        logger.info("输出格式:   %s", ",".join(opts.formats))
        logger.info("解析模型:   %s / 语言=%s", opts.model_version, opts.language)

        t0 = time.time()
        batch_id, file_url = self._apply_upload_urls(pdf, opts)
        self._upload_to_oss(pdf, file_url)
        data = self._poll_batch_result(batch_id, opts)
        zip_url, zip_path = self._download_extract(data, out_dir, opts.keep_zip)
        self._filter_formats(out_dir, opts.formats, opts.keep_zip)

        return ParseResult(
            pdf_path=str(pdf),
            output_dir=str(out_dir),
            markdown_path=self._find_full_md(out_dir),
            json_paths=[str(p) for p in sorted(out_dir.rglob("*.json"))],
            image_dir=str(out_dir / "images") if (out_dir / "images").is_dir() else None,
            zip_path=str(zip_path) if opts.keep_zip else None,
            zip_url=zip_url,
            batch_id=batch_id,
            elapsed_seconds=time.time() - t0,
        )

    # ----------- 各步骤 -----------

    @staticmethod
    def _validate_pdf(pdf: Path):
        if not pdf.exists():
            raise FileNotFoundError(f"找不到 PDF: {pdf}")
        size_mb = pdf.stat().st_size / 1024 / 1024
        if size_mb > 200:
            raise ValueError(f"PDF {size_mb:.1f} MB 超过精准解析 API 200 MB 上限")

    def _apply_upload_urls(self, pdf: Path, opts: ParseOptions):
        payload = {
            "enable_formula": opts.enable_formula,
            "enable_table": opts.enable_table,
            "language": opts.language,
            "model_version": opts.model_version,
            "files": [
                {"name": pdf.name, "is_ocr": opts.is_ocr, "data_id": pdf.stem}
            ],
        }
        if opts.extra_formats:
            payload["extra_formats"] = list(opts.extra_formats)

        url = f"{self.base_url}/file-urls/batch"
        resp = requests.post(url, headers=self._headers(), json=payload, timeout=60)
        resp.raise_for_status()
        r = resp.json()
        if r.get("code") != 0:
            raise RuntimeError(f"申请上传链接失败: code={r.get('code')} msg={r.get('msg')}")

        batch_id = r["data"]["batch_id"]
        file_url = r["data"]["file_urls"][0]
        logger.info("已创建批量任务 batch_id=%s", batch_id)
        return batch_id, file_url

    def _upload_to_oss(self, pdf: Path, file_url: str):
        size_mb = pdf.stat().st_size / 1024 / 1024
        logger.info("上传 %s (%.1f MB) ...", pdf.name, size_mb)
        with open(pdf, "rb") as f:
            resp = requests.put(file_url, data=f, timeout=1800)
        if resp.status_code not in (200, 201, 204):
            raise RuntimeError(f"OSS 上传失败 HTTP {resp.status_code}: {resp.text[:300]}")
        logger.info("OSS 上传成功")

    def _poll_batch_result(self, batch_id: str, opts: ParseOptions) -> dict:
        url = f"{self.base_url}/extract-results/batch/{batch_id}"
        labels = {
            "pending": "排队中",
            "waiting-file": "等待文件",
            "running": "解析中",
            "converting": "格式转换中",
            "done": "完成",
            "failed": "失败",
        }
        start = time.time()
        last_log = 0.0

        while time.time() - start < opts.timeout:
            resp = requests.get(url, headers=self._headers(), timeout=60)
            resp.raise_for_status()
            r = resp.json()
            if r.get("code") != 0:
                raise RuntimeError(f"查询任务失败: {r.get('msg')}")

            data = r.get("data") or {}
            items = data.get("extract_result") or []
            elapsed = int(time.time() - start)

            if items and all(it.get("state") == "done" for it in items):
                logger.info("[%ds] 全部解析完成", elapsed)
                return data

            failed = [it for it in items if it.get("state") == "failed"]
            active = [
                it for it in items
                if it.get("state") in ("pending", "running", "waiting-file", "converting")
            ]
            if failed and not active:
                for it in failed:
                    logger.error("[FAIL] %s: %s", it.get("file_name"), it.get("err_msg"))
                raise RuntimeError("解析失败（详见上方日志）")

            if time.time() - last_log >= 10:
                summary = ", ".join(
                    f"{it.get('file_name')}={labels.get(it.get('state'), it.get('state'))}"
                    for it in items
                )
                logger.info("[%ds] %s", elapsed, summary)
                last_log = time.time()

            time.sleep(opts.poll_interval)

        raise TimeoutError(f"轮询超时 ({opts.timeout}s)，batch_id={batch_id}。可稍后手动重查。")

    def _download_extract(self, data: dict, out_dir: Path, keep_zip: bool):
        items = data.get("extract_result") or []
        done = next(
            (it for it in items if it.get("state") == "done" and it.get("full_zip_url")),
            None,
        )
        if not done:
            raise RuntimeError("未获取到 full_zip_url，请检查上方日志")
        zip_url = done["full_zip_url"]
        zip_path = out_dir / "result.zip"

        logger.info("下载结果包 ...")
        with requests.get(zip_url, stream=True, timeout=1800) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    if chunk:
                        f.write(chunk)

        logger.info("解压到 %s ...", out_dir)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(out_dir)

        if not keep_zip:
            zip_path.unlink()
            zip_path = None
        return zip_url, zip_path

    @staticmethod
    def _filter_formats(out_dir: Path, formats: Iterable[str], keep_zip: bool):
        """根据 formats 过滤解压目录。formats ∈ {md,json,images,html,all}"""
        formats_set = {f.lower().strip() for f in formats}
        if "all" in formats_set:
            return

        keep_exts: set[str] = set()
        keep_dirs: set[str] = set()
        for f in formats_set:
            if f in ("md", "markdown"):   keep_exts.add(".md")
            elif f == "json":             keep_exts.add(".json")
            elif f == "html":             keep_exts.add(".html")
            elif f == "images":           keep_dirs.add("images")
        if keep_zip:
            keep_exts.add(".zip")

        for entry in list(out_dir.iterdir()):
            if entry.is_dir():
                if entry.name not in keep_dirs:
                    shutil.rmtree(entry, ignore_errors=True)
            else:
                if entry.suffix.lower() not in keep_exts:
                    entry.unlink(missing_ok=True)

    @staticmethod
    def _find_full_md(root: Path) -> str | None:
        for p in root.rglob("*.md"):
            if p.name.lower() == "full.md":
                return str(p)
        mds = sorted(root.rglob("*.md"), key=lambda p: p.stat().st_size, reverse=True)
        return str(mds[0]) if mds else None

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }


# ===================== CLI =====================

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pdf_to_md_v2",
        description="调用 MinerU 精准解析 API 把本地 PDF 转为 Markdown 等格式",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 输入
    p.add_argument("--pdf", "-i", required=True, help="输入 PDF 路径")
    p.add_argument("--api-key-file", default=DEFAULT_API_KEY_FILE,
                   help="Bearer Token 文件路径")

    # 输出
    p.add_argument("--output-dir", "-o", default=".",
                   help="结果输出根目录（每个 PDF 自动建一个子目录）")
    p.add_argument("--format", "-f", default=",".join(DEFAULT_FORMATS),
                   help=f"输出格式，逗号分隔；可选 {','.join(VALID_FORMATS)}")
    p.add_argument("--keep-zip", action="store_true",
                   help="解压后保留 result.zip，便于排查")

    # 解析参数
    p.add_argument("--model", default=DEFAULT_MODEL_VERSION,
                   choices=["pipeline", "vlm", "MinerU-HTML"], help="解析模型版本")
    p.add_argument("--language", default=DEFAULT_LANGUAGE,
                   help="文档语言代码（如 ch / en）")
    p.add_argument("--no-formula", dest="enable_formula", action="store_false",
                   help="关闭公式识别")
    p.add_argument("--no-table", dest="enable_table", action="store_false",
                   help="关闭表格识别")
    p.add_argument("--ocr", dest="is_ocr", action="store_true", help="启用 OCR")
    p.add_argument("--extra-format", action="append", default=[],
                   choices=["docx", "html"],
                   help="提交时附加导出格式（可多次指定）")

    # 轮询
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                   help="轮询超时秒数")
    p.add_argument("--poll-interval", type=int, default=DEFAULT_POLL_INTERVAL,
                   help="轮询间隔秒数")

    # 日志
    p.add_argument("--log-file", help="日志输出文件路径（同时输出到 stderr）")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    return p


def setup_logging(log_file: str | None, level: str):
    handlers = [logging.StreamHandler(sys.stderr)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)-5s %(name)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def parse_cli(argv=None) -> ParseResult:
    """命令行入口；返回 ParseResult，方便测试时直接拿到结果。"""
    args = build_argparser().parse_args(argv)
    setup_logging(args.log_file, args.log_level)

    token_path = Path(args.api_key_file)
    if not token_path.exists():
        sys.exit(f"❌ 找不到 Token 文件: {args.api_key_file}")
    token = token_path.read_text(encoding="utf-8").strip()
    if not token:
        sys.exit(f"❌ Token 文件为空: {args.api_key_file}")

    formats = tuple(f.strip() for f in args.format.split(",") if f.strip())
    bad = [f for f in formats if f not in VALID_FORMATS]
    if bad:
        sys.exit(f"❌ 不支持的 format: {bad}；可选 {VALID_FORMATS}")

    client = MineruClient(api_key=token)
    result = client.parse_file(
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        formats=formats,
        model_version=args.model,
        language=args.language,
        is_ocr=args.ocr,
        enable_formula=args.enable_formula,
        enable_table=args.enable_table,
        extra_formats=tuple(args.extra_format),
        timeout=args.timeout,
        poll_interval=args.poll_interval,
        keep_zip=args.keep_zip,
    )

    logger.info("=" * 60)
    logger.info("✅ 解析完成 (%.1fs)", result.elapsed_seconds)
    logger.info("   输出目录:  %s", result.output_dir)
    if result.markdown_path:
        size_kb = Path(result.markdown_path).stat().st_size / 1024
        logger.info("   Markdown:  %s (%.1f KB)", result.markdown_path, size_kb)
    if result.image_dir:
        logger.info("   图片目录:  %s", result.image_dir)
    if result.json_paths:
        logger.info("   JSON 个数: %d", len(result.json_paths))
    logger.info("   batch_id:  %s", result.batch_id)
    logger.info("=" * 60)
    return result


if __name__ == "__main__":
    parse_cli()
