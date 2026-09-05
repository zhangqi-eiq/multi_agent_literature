# -*- coding: utf-8 -*-
"""
PDF 文本提取 + 文本知识库构建 + 语义检索（第一步：仅文本）
=========================================================
目标 PDF：3d_gaussian_splatting_high.pdf（SIGGRAPH 2023 论文，14 页）

本脚本完成三件事：
  1. 用 PyMuPDF 逐页抽取文本和图片
     - 文本按页写入一个 .md 文件，每页用 ## 标题分隔
     - 图片提取到 ./pdf_assets/images/，并在 .md 中插入 `![](images/...)` 引用
  2. 把抽取的 markdown 用 langchain chinese 切分器切成 chunk
     - 用 BGE 中文 embedding 模型把每个 chunk 编码为 512 维向量
     - 写入 Qdrant 集合 `pdf_text_3dgs`，payload 存原文+页码+chunk_id
  3. 进入交互循环：用户输入问题 -> 编码 -> 向量检索 -> 返回 Top-K 最相关段落
     （后续步骤会再加图像向量库和多模态融合）

运行：
  C:/Users/wuchun/.conda/envs/torch_demo/python.exe pdf_text_index.py

PDF 抽取器：
  默认尝试 MinerU 精准解析 API（更高精度：保留公式、表格、层级结构）。
  如果失败（无 Token / 网络问题 / 额度用尽），自动回退到 PyMuPDF。
  --no-mineru    强制跳过 MinerU，直接用 PyMuPDF

可选 embedding 模型（--model）：
  m3     BAAI/bge-m3                         1024 维，100+ 语言，max_length 8192（默认，推荐）
  zh     BAAI/bge-small-zh-v1.5              512 维，中文最优
  en     BAAI/bge-small-en-v1.5              384 维，英文最优

依赖：pymupdf, langchain-text-splitters, transformers, qdrant-client, tqdm, requests
MinerU API 客户端位置：G:/project/mineru/pdf_to_md_v2.py
"""

import os

# 必须在 import transformers 之前设置 HF 镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")  # 避免 Windows 终端解码 PDF 里的特殊字符报错

import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoTokenizer, AutoModel

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

import pymupdf  # PyMuPDF，pip install pymupdf

import text_chunker as tc   # 复用中文切分与编码识别
from tqdm import tqdm

from text_reranker import get_reranker, rerank_with   # 可选重排序
from query_rewriter import get_rewriter, rewrite_with  # HyDE / Expansion query 改写

# MinerU API 客户端（可选，失败时回退到 PyMuPDF）
# 默认路径：G:/ai_proj/mineru；可通过环境变量 MINERU_DIR 覆盖
MINERU_DIR = Path(os.getenv("MINERU_DIR", str(Path(__file__).resolve().parent)))
if MINERU_DIR.exists() and str(MINERU_DIR) not in sys.path:
    sys.path.insert(0, str(MINERU_DIR))


# ============================================================
# 配置
# ============================================================
DEFAULT_PDF = "3d-hgs.pdf"
ASSETS_DIR = Path("./pdf_assets")
IMAGES_DIR = ASSETS_DIR / "images"
EXTRACTED_MD = ASSETS_DIR / "extracted.md"

DEFAULT_COLLECTION = "pdf_text_3dgs"   # Qdrant 集合名（文本库）
DEFAULT_CHUNK_SIZE = 400              # 中文学术论文段落较长，300~500 都常见
DEFAULT_OVERLAP = 60
DEFAULT_TOP_K = 8
DEFAULT_QDRANT_URL = "http://localhost:6333"
# API Key：默认使用 docker-compose.yml 中配置的 key，可通过环境变量 QDRANT_API_KEY 覆盖
DEFAULT_QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "f9aB3vPZ7mLxUj6qRk11234W8nHtXeGc")


# ============================================================
# Embedding 模型注册表
# ============================================================
# 不同模型：
#   - 维度不同（zh=512, en=384, e5=384）
#   - 检索时需要给 query 加不同的前缀才能达到论文宣称的效果
#   - E5 系列还要求文档侧加 "passage: " 前缀；BGE 系列文档侧不加
MODEL_REGISTRY = {
    "zh": {
        "name": "BAAI/bge-small-zh-v1.5",
        "dim": 512,
        "query_prefix": "为这个句子生成表示以用于检索相关文章：",
        "doc_prefix": "",
        "note": "中文最优，BGE 官方论文同款模型",
    },
    "en": {
        "name": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "note": "英文最优，MiniLM 同架构",
    },
    "m3": {
        "name": "BAAI/bge-m3",
        "dim": 1024,
        # bge-m3 官方推荐的中文检索前缀（与 bge-small-zh 一致）
        "query_prefix": "为这个句子生成表示以用于检索相关文章：",
        "doc_prefix": "",
        # bge-m3 仓库含自定义 EncoderModel 代码，必须 trust_remote_code=True
        "trust_remote_code": True,
        "local_dir": "./models/bge-m3",   # 优先从项目内本地目录加载
        "note": "BGE-M3 多语种检索专家（1024 维，max_length 8192，约 2.3GB）",
    },
}
DEFAULT_MODEL_KEY = "m3"


# ============================================================
# 1. PDF 抽取：文本 + 图片 -> 一个 markdown 文件
# ============================================================
def _clean_text(s: str) -> str:
    """清理 PyMuPDF 抽取文本里的常见噪声。"""
    # 多余空行压成单换行
    s = re.sub(r"\n{3,}", "\n\n", s)
    # 行末空格
    s = re.sub(r"[ \t]+\n", "\n", s)
    # 软连字符（PDF 排版常插入 \\u00ad 让单词在行尾断开，去掉以便检索）
    s = s.replace("\u00ad", "")
    return s.strip()


def extract_pdf_to_markdown(
    pdf_path: str,
    out_md: Path,
    images_dir: Path,
) -> Tuple[int, int]:
    """PyMuPDF 兜底方案：逐页抽取文本和图片，返回 (页数, 图片数)。"""
    images_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    n_pages = doc.page_count
    print(f"[PyMuPDF] {pdf_path}  共 {n_pages} 页")

    lines: List[str] = []
    lines.append(f"# {Path(pdf_path).stem}  文本提取结果\n")
    lines.append(f"> 来源文件: `{pdf_path}`  页数: {n_pages}  "
                 f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    total_images = 0
    img_idx = 0  # 全局图片编号，用于生成唯一文件名

    for page_no in tqdm(range(n_pages), desc="抽取 PDF 页", unit="页"):
        page = doc[page_no]
        text = _clean_text(page.get_text())
        lines.append(f"\n## 第 {page_no + 1} 页\n")
        if text:
            lines.append(text + "\n")
        else:
            lines.append("*(本页无文本内容，可能是纯图页或封面)*\n")

        # 抽取本页图片
        try:
            for img_info in page.get_images(full=True):
                xref = img_info[0]
                base = doc.extract_image(xref)
                ext = base["ext"]
                img_bytes = base["image"]
                # 用 (页号+全局编号+xref) 命名，避免重名
                fname = f"p{page_no + 1:02d}_img{img_idx:03d}_xref{xref}.{ext}"
                (images_dir / fname).write_bytes(img_bytes)
                lines.append(f"![图 {img_idx + 1}，位于第 {page_no + 1} 页]({IMAGES_DIR.name}/{fname})\n")
                img_idx += 1
                total_images += 1
        except Exception as e:
            # PyMuPDF 偶尔会报颜色空间/xref 错误（不影响文本）
            lines.append(f"\n> [警告] 第 {page_no + 1} 页图片抽取出错: {type(e).__name__}: {str(e)[:80]}\n")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[PyMuPDF] 文本已写入 {out_md}")
    print(f"[PyMuPDF] 图片共 {total_images} 张，已保存到 {images_dir}")
    return n_pages, total_images


def extract_pdf_via_mineru(
    pdf_path: str,
    out_md: Path,
    images_dir: Path,
) -> Tuple[int, int]:
    """MinerU 精准解析方案（精度更高：保留公式、表格、层级结构）。

    返回 (页数, 图片数)。
    失败抛异常，由调用方回退到 PyMuPDF。
    """
    try:
        from pdf_to_md_v2 import MineruClient
    except ImportError as e:
        raise RuntimeError(f"MinerU 客户端导入失败: {e}") from e

    # 找 Token：优先项目根目录的 api_key.txt，否则用 mineru 目录的
    api_key_file = Path("api_key.txt")
    if not api_key_file.exists():
        api_key_file = MINERU_DIR / "api_key.txt"
    if not api_key_file.exists():
        raise RuntimeError("找不到 api_key.txt，请把它放到 ./api_key.txt 或 G:/project/mineru/api_key.txt")

    api_key = api_key_file.read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError("api_key.txt 为空")

    client = MineruClient(api_key=api_key)
    print(f"[MinerU] 调用精准解析 API: {pdf_path}")
    # 输出到 mineru 子目录，再把产物搬到统一目录
    mineru_out = ASSETS_DIR / "mineru_parsed"
    result = client.parse_file(
        pdf_path=pdf_path,
        output_dir=str(mineru_out),
        formats=("md", "images"),
        model_version="pipeline",
        language="en",  # 改成 ch 处理中文
        enable_formula=True,
        enable_table=True,
        timeout=1800,
    )

    # MinerU 输出在 mineru_out/{stem}/full.md 与 mineru_out/{stem}/images/
    src_md = Path(result.markdown_path) if result.markdown_path else None
    src_img = Path(result.image_dir) if result.image_dir else None
    if not src_md or not src_md.exists():
        raise RuntimeError("MinerU 解析完成但未找到 full.md")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(src_md.read_text(encoding="utf-8"), encoding="utf-8")

    images_dir.mkdir(parents=True, exist_ok=True)
    n_imgs = 0
    if src_img and src_img.exists():
        # 把 MinerU 抽出的图按页+文件名复制到统一 images 目录
        for f in src_img.iterdir():
            if f.is_file():
                (images_dir / f.name).write_bytes(f.read_bytes())
                n_imgs += 1

    # 用 pymupdf 拿一下页数（MD 里不一定有页码）
    try:
        doc = pymupdf.open(pdf_path)
        n_pages = doc.page_count
        doc.close()
    except Exception:
        n_pages = 0

    print(f"[MinerU] 解析成功 ({result.elapsed_seconds:.1f}s)")
    print(f"[MinerU] full.md -> {out_md} ({out_md.stat().st_size // 1024} KB)")
    print(f"[MinerU] 图片 {n_imgs} 张 -> {images_dir}")
    return n_pages, n_imgs


def extract_pdf_smart(
    pdf_path: str,
    out_md: Path,
    images_dir: Path,
    use_mineru: bool = True,
) -> Tuple[str, int, int]:
    """智能选择抽取器：默认 MinerU，失败则回退 PyMuPDF。

    返回 (extractor_name, n_pages, n_images)。
    """
    if use_mineru:
        try:
            n_pages, n_imgs = extract_pdf_via_mineru(pdf_path, out_md, images_dir)
            return "MinerU", n_pages, n_imgs
        except Exception as e:
            print(f"\n[WARN] MinerU 解析失败: {type(e).__name__}: {str(e)[:120]}")
            print("[WARN] 回退到 PyMuPDF 兜底方案 ...\n")
    return ("PyMuPDF",) + extract_pdf_to_markdown(pdf_path, out_md, images_dir)


# ============================================================
# 2. Embedding 模型（与前面脚本一致）
# ============================================================
def _ensure_model_local(repo_id: str, mirror: str) -> Path:
    """用 requests 直接下载模型文件到标准 HF 缓存目录，避开 huggingface_hub 对
    镜像 308 重定向的校验问题。

    返回 snapshots 目录的路径，可用于 local_files_only=True 加载。
    """
    import requests
    from huggingface_hub.constants import HF_HUB_CACHE

    cache_root = Path(HF_HUB_CACHE)
    repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    blobs = repo_dir / "blobs"
    snapshots = repo_dir / "snapshots" / "main"
    blobs.mkdir(parents=True, exist_ok=True)
    snapshots.mkdir(parents=True, exist_ok=True)

    # 需要下载的关键文件（按需扩展）
    files = [
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "pytorch_model.bin",
        "model.safetensors",
    ]
    session = requests.Session()
    session.headers["User-Agent"] = "transformers-pdf-index/1.0"

    for fname in files:
        target = snapshots / fname
        if target.exists() and target.stat().st_size > 0:
            continue  # 已下载
        url = f"{mirror}/{repo_id}/resolve/main/{fname}"
        try:
            with session.get(url, allow_redirects=True, timeout=15, stream=True) as r:
                if r.status_code != 200:
                    continue  # 文件不存在（这个模型没有该文件），跳过
                blob_path = blobs / fname
                with open(blob_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                # snapshots 下用符号链接或直接复制（小文件直接复制更稳）
                target.write_bytes(blob_path.read_bytes())
                print(f"    downloaded: {fname} ({blob_path.stat().st_size // 1024} KB)")
        except Exception as e:
            print(f"    skip {fname}: {type(e).__name__}")

    return snapshots


class Embedder:
    """按所选模型自动加正确的前缀。"""

    def __init__(self, model_key: str = DEFAULT_MODEL_KEY):
        if model_key not in MODEL_REGISTRY:
            raise ValueError(
                f"未知模型 key={model_key}，可选: {list(MODEL_REGISTRY)}"
            )
        cfg = MODEL_REGISTRY[model_key]
        self.model_key = model_key
        self.model_name = cfg["name"]
        self.query_prefix = cfg["query_prefix"]
        self.doc_prefix = cfg["doc_prefix"]
        self.expected_dim = cfg["dim"]
        # 是否需要 trust_remote_code（bge-m3 仓库含自定义代码，必需）
        self.trust_remote_code = cfg.get("trust_remote_code", False)
        # 可选：模型本地优先目录（如 ./models/bge-m3）
        self.local_dir = cfg.get("local_dir")

        mirror = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
        print(f"[加载模型] {cfg['name']}  ({cfg['note']})")

        t0 = time.time()
        # ---- 优先从项目内本地目录加载（可断网）----
        if self.local_dir and Path(self.local_dir).exists() and any(Path(self.local_dir).iterdir()):
            local_path = Path(self.local_dir)
            print(f"  本地缓存: {local_path}（离线加载，不联网）")
        else:
            # 备用：走老路径，从 HF mirror 把模型拉到标准缓存目录
            local_path = _ensure_model_local(self.model_name, mirror)
            print(f"  本地缓存: {local_path}")

        kw = {"trust_remote_code": self.trust_remote_code} if self.trust_remote_code else {}
        # Phase 9 修：强制本地加载，不发 HEAD 请求去 HF 验证
        # 之前会看到 \"skip vocab.txt: ConnectTimeout\" 是因为
        # transformers 默认会去 HF 校验文件完整性，断网时浪费 30s 超时
        kw["local_files_only"] = True
        self.tokenizer = AutoTokenizer.from_pretrained(str(local_path), **kw)
        try:
            self.model = AutoModel.from_pretrained(str(local_path), **kw)
        except EnvironmentError as e:
            if "TensorFlow weights" in str(e):
                print("  [提示] 模型只有 .h5 权重，启用 from_tf 转换（仅首次需要）")
                self.model = AutoModel.from_pretrained(str(local_path), from_tf=True, **kw)
            else:
                raise
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.dim = self.model.config.hidden_size
        if self.dim != self.expected_dim:
            print(f"  [注意] 注册表标注维度 {self.expected_dim}，模型实际 {self.dim}，以实际为准")
        print(f"  完成 {time.time() - t0:.1f}s，设备 {self.device}，维度 {self.dim}")
        if self.query_prefix:
            print(f"  查询前缀: {self.query_prefix!r}")
        if self.doc_prefix:
            print(f"  文档前缀: {self.doc_prefix!r}")

    @torch.no_grad()
    def encode(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        prefix = self.query_prefix if is_query else self.doc_prefix
        if prefix:
            texts = [prefix + t for t in texts]
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        return vec.cpu().tolist()


# ============================================================
# 3. 文本库构建：md -> chunk -> 向量 -> Qdrant
# ============================================================
def build_text_kb(
    md_path: Path,
    collection: str,
    embedder: Embedder,
    chunk_size: int,
    overlap: int,
    qdrant_url: str,
    qdrant_api_key: str = None,
) -> int:
    """读取 markdown，切分成 chunk，编码后入库。

    切分策略：
      - 若 MD 里有 "## 第 N 页" 标记（PyMuPDF 方案），按页先分段再切句
      - 否则（MinerU 等用真实标题的方案），用 headings 先分大段，再对每段
        用 chinese 切分器切到目标大小，并在 payload 里记录所在 heading
    """
    md_text = md_path.read_text(encoding="utf-8")
    print(f"[读取] markdown {md_path}，{len(md_text)} 字符")

    page_pattern = re.compile(r"## 第 \d+ 页")
    splitter, _ = tc.build_splitter("chinese", chunk_size, overlap, lang="zh")
    all_chunks: List[Tuple[int, str, int, str]] = []   # (page, heading, chunk_id, text)
    cid = 0

    if page_pattern.search(md_text):
        # ---- 路径 A：PyMuPDF 风格，带显式页码 ----
        page_chunks: List[Tuple[int, str]] = []
        parts = re.split(r"(## 第 \d+ 页)", md_text)
        cur_page = 0
        buf = []
        for p in parts:
            if page_pattern.fullmatch(p):
                if buf and cur_page > 0:
                    page_chunks.append((cur_page, "\n".join(buf).strip()))
                m = re.search(r"\d+", p)
                cur_page = int(m.group()) if m else 0
                buf = []
            else:
                buf.append(p)
        if buf and cur_page > 0:
            page_chunks.append((cur_page, "\n".join(buf).strip()))

        for page_no, page_text in page_chunks:
            if not page_text.strip():
                continue
            for s in splitter(page_text):
                s = s.strip()
                if s:
                    cid += 1
                    all_chunks.append((page_no, "", cid, s))
        print(f"[切分] PyMuPDF 风格：{len(all_chunks)} 个 chunk（覆盖 {len(page_chunks)} 页）")

    else:
        # ---- 路径 B：MinerU 等自然标题风格 ----
        # 用 # ## ### 作为大段边界
        section_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
        sections: List[Tuple[str, str]] = []  # (heading, body)
        positions = [(m.start(), m.group(2).strip()) for m in section_pattern.finditer(md_text)]
        if not positions:
            sections = [("", md_text)]
        else:
            # 文档开头（第一个标题前）
            if positions[0][0] > 0:
                sections.append(("", md_text[: positions[0][0]]))
            for i, (pos, heading) in enumerate(positions):
                end = positions[i + 1][0] if i + 1 < len(positions) else len(md_text)
                body = md_text[pos:end]
                # 去掉标题行本身
                body = section_pattern.sub("", body, count=1).strip()
                sections.append((heading, body))
        for heading, body in sections:
            if not body.strip():
                continue
            for s in splitter(body):
                s = s.strip()
                if s:
                    cid += 1
                    # 把章节标题拼到文本前面，作为检索信号（payload 仍保留原文）
                    text_for_emb = f"[§ {heading[:80]}] {s}" if heading else s
                    all_chunks.append((0, heading[:80], cid, s, text_for_emb))
        print(f"[切分] 自然标题风格：{len(all_chunks)} 个 chunk（{len(sections)} 个 section）")

    # 编码
    print(f"[编码] 用 BGE 编码 {len(all_chunks)} 个 chunk ...")
    t0 = time.time()
    # 用 text_for_embedding（带章节标题前缀）做编码，让 embedding 召回时利用章节信号
    vectors = embedder.encode([c[4] for c in all_chunks], is_query=False)
    print(f"[编码] 完成 {time.time() - t0:.1f}s")

    # 入库
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    if client.collection_exists(collection):
        client.delete_collection(collection)
        print(f"[Qdrant] 已删除旧集合 {collection}")
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
    )
    points = [
        PointStruct(
            id=cid,
            vector=vec,
            payload={
                "text": text,
                "text_for_embedding": text_for_emb,   # 带章节标题前缀的编码文本（便于追溯/调试）
                "chunk_id": cid,
                "page": page_no,
                "heading": heading,
                "source": str(md_path),
            },
        )
        for (page_no, heading, cid, text, text_for_emb), vec in zip(all_chunks, vectors)
    ]
    client.upsert(collection_name=collection, points=points, wait=True)
    total = client.count(collection, exact=True).count
    print(f"[Qdrant] 写入完成，集合内共 {total} 条\n")
    return len(all_chunks)


# ============================================================
# 4. 检索
# ============================================================
def search(
    client: QdrantClient,
    collection: str,
    embedder: Embedder,
    query: str,
    top_k: int,
    reranker=None,
    recall_pool: int = 30,
):
    if not query.strip():
        return
    qvec = embedder.encode([query], is_query=True)
    res = client.query_points(
        collection_name=collection,
        query=qvec[0],
        limit=recall_pool if reranker is not None else top_k,
        with_payload=True,
    ).points
    if not res:
        print("  (无结果)")
        return

    hits = []
    for r in res:
        h = dict(r.payload)
        h["_id"] = r.id
        h["score"] = r.score
        hits.append(h)

    if reranker is not None:
        hits = rerank_with(reranker, query, hits, top_k=top_k)
        tag = "（重排序后）"
    else:
        hits = hits[:top_k]
        tag = ""

    print(f"  Top-{len(hits)} 最相关段落 {tag}：")
    for h in hits:
        preview = h["text"].replace("\n", " ")
        if len(preview) > 140:
            preview = preview[:140] + "..."
        loc = f"p{h.get('page', 0)}" if h.get('page', 0) else ""
        if h.get("heading"):
            head = h["heading"][:30]
            loc = f"§{head}" if not loc else f"{loc} §{head}"
        if "rerank_score" in h:
            score_str = f"rerank={h['rerank_score']:.3f}  qdrant={h.get('score', 0):.3f}"
        else:
            score_str = f"qdrant={h.get('score', 0):.3f}"
        print(f"   [{loc:<35} #{h['chunk_id']:>3}]  {score_str}  {preview}")


# ============================================================
# 5. 主流程
# ============================================================
def main():
    # 命令行覆盖默认
    args = {}
    for i in range(1, len(sys.argv), 2):
        if i + 1 < len(sys.argv):
            args[sys.argv[i]] = sys.argv[i + 1]

    pdf_path = args.get("--input", DEFAULT_PDF)
    collection = args.get("--collection", DEFAULT_COLLECTION)
    chunk_size = int(args.get("--chunk-size", DEFAULT_CHUNK_SIZE))
    overlap = int(args.get("--overlap", DEFAULT_OVERLAP))
    top_k = int(args.get("--top-k", DEFAULT_TOP_K))
    qdrant_url = args.get("--qdrant-url", DEFAULT_QDRANT_URL)
    qdrant_api_key = args.get("--qdrant-api-key", DEFAULT_QDRANT_API_KEY)
    skip_extract = "--skip-extract" in args  # 跳过 PDF 抽取（用现有的 md）
    no_mineru = "--no-mineru" in args        # 强制用 PyMuPDF，跳过 MinerU
    model_key = args.get("--model", DEFAULT_MODEL_KEY)   # zh / en / m3
    rerank_method = args.get("--rerank", "none")         # none / cross / llm
    recall_pool = int(args.get("--recall-pool", 30))
    rewrite_method = args.get("--rewrite", "hyde")       # none / hyde / expansion
    if model_key not in MODEL_REGISTRY:
        print(f"[ERROR] --model 必须是 {list(MODEL_REGISTRY)} 之一，当前: {model_key}")
        sys.exit(1)

    if not Path(pdf_path).exists():
        print(f"[ERROR] 找不到 PDF: {pdf_path}")
        sys.exit(1)

    # 集合名区分不同模型，避免维度冲突
    if collection == DEFAULT_COLLECTION:
        collection = f"{DEFAULT_COLLECTION}_{model_key}"

    print("=" * 60)
    print("  PDF -> 文本 + 文本知识库 + 语义检索")
    print("=" * 60)
    print(f"  PDF         : {pdf_path}")
    print(f"  输出 md     : {EXTRACTED_MD}")
    print(f"  图片目录    : {IMAGES_DIR}")
    print(f"  抽取器      : {'MinerU (失败回退 PyMuPDF)' if not no_mineru else 'PyMuPDF (强制)'}")
    print(f"  集合名称    : {collection}")
    print(f"  模型        : {model_key}  ({MODEL_REGISTRY[model_key]['name']})")
    print(f"  chunk       : size={chunk_size}  overlap={overlap}  top_k={top_k}")
    print(f"  Qdrant      : {qdrant_url}  (api_key={'<env/default>' if qdrant_api_key else '<none>'})")
    print(f"  rerank      : {rerank_method}  (recall_pool={recall_pool})")
    print(f"  rewrite     : {rewrite_method}  (hyde=生成假设文档, expansion=多路扩展)")
    print()

    # Step 1: PDF 抽取（默认 MinerU，失败回退 PyMuPDF）
    if not skip_extract:
        extractor, _, _ = extract_pdf_smart(
            pdf_path, EXTRACTED_MD, IMAGES_DIR, use_mineru=not no_mineru
        )
        print(f"[抽取] 使用 {extractor}\n")
    else:
        print(f"[跳过] PDF 抽取，使用现有 {EXTRACTED_MD}")

    # Step 2: 加载 embedding 模型 + 建文本库
    embedder = Embedder(model_key=model_key)
    n = build_text_kb(EXTRACTED_MD, collection, embedder, chunk_size, overlap, qdrant_url, qdrant_api_key)

    # Step 2.5: 初始化重排序器（懒加载）
    reranker = get_reranker(rerank_method) if rerank_method != "none" else None
    # Step 2.6: 初始化 query 改写器（HyDE / Expansion，缺 DeepSeek key 自动回退）
    query_rewriter = get_rewriter(rewrite_method) if rewrite_method != "none" else None
    if rewrite_method != "none" and query_rewriter is None:
        print(f"[WARN] --rewrite {rewrite_method!r} 初始化失败（多半是缺 DeepSeek key），回退到原始 query")
        query_rewriter = None

    # Step 3: 交互循环
    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    print(f"[就绪] 已索引 {n} 个段落。输入问题检索（quit/exit/q/Ctrl+C 退出）")
    try:
        while True:
            q = input("\n>>> ").strip()
            if not q:
                continue
            if q.lower() in {"quit", "exit", "q", "退出"}:
                print("bye.")
                break
            search(client, collection, embedder, q, top_k,
                   reranker=reranker, recall_pool=recall_pool,
                   query_rewriter=query_rewriter)
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")

    # Step 4: 清理
    client.delete_collection(collection)
    print(f"[清理] 已删除集合 {collection}")


if __name__ == "__main__":
    main()