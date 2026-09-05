# -*- coding: utf-8 -*-
"""
文本切分（Chunking）多策略测试脚本
=========================================================
功能：对同一个文本文件，使用多种主流切分策略切分，对每种策略：
  1. 统计切分块数、总字符数、平均/最大/最小块长
  2. 将前 N 块写入输出目录下的 .md 文件（UTF-8），方便人工对比效果
  3. 同时把全文切分结果（每块都保留）写入一个 .txt 文件，给后续 embedding 用

支持的策略（langchain-text-splitters）：
  --strategy char            固定字符数切分（CharacterTextSplitter）
  --strategy recursive       递归切分，分隔符优先级随 --lang 自适应（推荐默认）
  --strategy token           按 token 切分（需 transformers tokenizer）
  --strategy markdown        按 Markdown 结构切分（标题/代码块/段落）
  --strategy chinese         按中文句子切分（正则断句）
  --strategy english         按英文句子切分（正则 + 缩写白名单）
  --strategy universal       中英文混合断句

支持的语言（--lang）：
  auto  自动检测（CJK>30%→zh，字母>60%→en，否则 mix）
  zh    纯中文优化
  en    纯英文优化（带 Mr./e.g. 等缩写保护）
  mix   中英混合
  

命令行：
  python text_chunker.py --input 小叶.txt --output ./chunks_out
  python text_chunker.py --input 小叶.txt --output ./out --strategy recursive --chunk-size 300 --overlap 50
  python text_chunker.py --input 小叶.txt --output ./out --all

依赖：langchain-text-splitters, transformers, tqdm
运行： C:/Users/wuchun/.conda/envs/torch_demo/python.exe text_chunker.py --input 小叶.txt
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

from tqdm import tqdm

# 让 tqdm 在 Windows 上能正常显示中文进度条
import colorama
colorama.init(autoreset=True)

# LangChain 切分器
from langchain_text_splitters import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownTextSplitter,
)


# ------------------------------------------------------------
# 1. 读取文本
# ------------------------------------------------------------
def read_text(path: str, force_encoding: str | None = None) -> str:
    """以指定编码或自动识别读取文件。

    参数:
        force_encoding: 显式指定的编码（如 'gbk' / 'gb2312' / 'utf-8'）。
                        'auto' 或 None 时按下面的优先级自动识别：
                          1) UTF-8 BOM / 严格 UTF-8 解码成功  -> utf-8
                          2) 常见中文编码：gb18030（GB18030 是 GB2312 的超集，能正确解码所有 GBK 文件）
                          3) 仍失败则 errors="replace" 保底

    注：之所以不直接用 chardet 自动检测，是因为 GB2312/GBK/BIG5 之间检测容易混淆，
        而且本工具面向中文环境，固定回退到 gb18030 准确率最高。
    """
    with open(path, "rb") as fp:
        raw = fp.read()

    enc_used = None
    text = None

    # 路径 A：用户显式指定编码
    if force_encoding and force_encoding != "auto":
        try:
            text = raw.decode(force_encoding)
            enc_used = f"{force_encoding} (user-specified)"
        except UnicodeDecodeError as e:
            # 指定编码失败时给出明确报错，不静默回退，避免再次 mojibake
            raise RuntimeError(
                f"用 {force_encoding} 编码解码失败：{e}。"
                f"请确认文件实际编码（可在 Notepad++ 右下角查看，或运行 "
                f"`python -c \"from chardet import detect; print(detect(open('file','rb').read()))\"`）。"
            ) from e

    # 路径 B：自动识别
    if text is None:
        # 1) 去掉 UTF-8 BOM（Windows 记事本另存为 UTF-8 时常见）
        if raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
            enc_used = "utf-8 (BOM)"
        else:
            enc_used = None

        # 2) 尝试严格 UTF-8 解码（无 replace）
        if enc_used is None:
            try:
                text = raw.decode("utf-8")
                enc_used = "utf-8"
            except UnicodeDecodeError:
                pass

        # 3) 回退到 GB18030 —— 它能解码 GB2312 / GBK / GB18030 全部
        if text is None:
            text = raw.decode("gb18030", errors="replace")
            enc_used = enc_used or "gb18030 (fallback)"

    # 统一换行，避免 \r\n 影响切分器
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # 把打印编码信息的方式延迟到调用处（避免此处 import print 冲突）
    read_text.last_encoding = enc_used
    return text


# ------------------------------------------------------------
# 2. 统计与写入工具
# ------------------------------------------------------------
def chunk_stats(chunks: List[str]) -> Dict[str, int]:
    """计算一组切片的统计指标。"""
    lens = [len(c) for c in chunks]
    return {
        "n": len(chunks),
        "total": sum(lens),
        "avg": sum(lens) // max(len(lens), 1),
        "max": max(lens) if lens else 0,
        "min": min(lens) if lens else 0,
    }


def write_samples_md(
    out_path: Path,
    strategy_name: str,
    params: dict,
    stats: dict,
    samples: List[str],
    encoding: str = "utf-8",
) -> None:
    """把前 N 块以可读 Markdown 写入文件，便于人工对比不同切分效果。"""
    out_path.write_text(
        _render_md(strategy_name, params, stats, samples),
        encoding=encoding,
    )


def write_full_txt(
    out_path: Path,
    chunks: List[str],
    sep: str = "\n\n=====CHUNK=====\n\n",
    encoding: str = "utf-8",
) -> None:
    """把全部切分块写入 .txt，块间用明显的分隔符，方便后续读入编码。"""
    out_path.write_text(sep.join(chunks), encoding=encoding)


def _render_md(strategy_name: str, params: dict, stats: dict, samples: List[str]) -> str:
    md = [f"# 切分策略: {strategy_name}", ""]
    md.append("## 参数")
    for k, v in params.items():
        md.append(f"- **{k}** = `{v}`")
    md.append("")
    md.append("## 统计")
    md.append(f"- 切片总数: {stats['n']}")
    md.append(f"- 总字符数: {stats['total']}")
    md.append(f"- 平均长度: {stats['avg']}")
    md.append(f"- 最大长度: {stats['max']}")
    md.append(f"- 最小长度: {stats['min']}")
    md.append("")
    md.append(f"## 前 {len(samples)} 块示例")
    for i, s in enumerate(samples, 1):
        md.append(f"\n### 第 {i} 块（{len(s)} 字符）\n")
        # 用三反引号保留原文，避免 Markdown 语法被解析
        md.append("```")
        md.append(s.strip())
        md.append("```")
    md.append("")
    return "\n".join(md)


# ------------------------------------------------------------
# 3. 句子级切分器（中文 / 英文 / 通用）
# ------------------------------------------------------------
def _sentence_packager(sentences: List[str], chunk_size: int, chunk_overlap: int) -> List[str]:
    """把句子列表用 CharacterTextSplitter 二次打包到 chunk_size。
    句子之间用单个空格连接（中文也接受空格，避免粘连）。"""
    inner = CharacterTextSplitter(
        separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        is_separator_regex=False,
    )
    return inner.split_text(" ".join(sentences))


def chinese_sentence_splitter(chunk_size: int, chunk_overlap: int):
    """按中文/英文常用句末标点切句，再用 CharacterTextSplitter 二次打包到 chunk_size。

    实现思路：
      先把整篇文本切成"句子级"小单元，再组装到目标大小。
      比 RecursiveCharacterTextSplitter 默认分隔符更适合纯中文文本，
      因为中文里 ', ' 和空格并不是天然的分句点。
    """
    # 中英文常见句末标点（含全角问号、感叹号、省略号）
    sentence_end = r"([。！？；…\?\!\n]+)"
    pattern = re.compile(sentence_end)

    def split(raw: str) -> List[str]:
        # 按句末标点切分但保留标点本身（lookbehind 等价做法：先切再合并）
        parts = pattern.split(raw)
        sentences, buf = [], ""
        for p in parts:
            if not p:
                continue
            buf += p
            if pattern.fullmatch(p):
                sentences.append(buf.strip())
                buf = ""
        if buf.strip():
            sentences.append(buf.strip())
        return _sentence_packager(sentences, chunk_size, chunk_overlap)

    return split


def english_sentence_splitter(chunk_size: int, chunk_overlap: int):
    """按英文句末标点切句，再打包。

    英文特点：
      - 句末是 . ? ! 后接空格或换行（小数点 3.14 不能切错）
      - 缩写如 "Mr.", "U.S.A", "e.g." 含点号，需要保护
    """
    # 常见英文缩写白名单（点号不作为切分点）
    ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr",
              "vs", "etc", "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
              "inc", "ltd", "co", "st", "no", "fig"}
    abbrev_pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(a) for a in ABBREV) + r")\.",
        re.IGNORECASE,
    )
    # 句末标点：必须后跟空白/行尾/收尾引号才算真正句末
    # 不再在 lookbehind 里写缩写（Python re 要求固定宽度），缩写由占位符保护
    sentence_end = re.compile(r"([.!?]+[\"'\)\]]*)(?=\s|$)")
    placeholder = "\x00"

    def split(raw: str) -> List[str]:
        # 用占位符保护缩写里的点号（包括 e.g 中的两个点）
        protected = abbrev_pattern.sub(
            lambda m: m.group(0).replace(".", placeholder), raw
        )
        pieces = sentence_end.split(protected)
        sentences, buf = [], ""
        for p in pieces:
            if p is None or p == "":
                continue
            buf += p
            # 当前累积的尾部若完整命中一个句末标点组，就视为一句结束
            tail = buf[-len(p):] if len(p) <= len(buf) else buf
            if sentence_end.fullmatch(tail) or sentence_end.match(tail):
                s = buf.strip().replace(placeholder, ".")
                if s:
                    sentences.append(s)
                buf = ""
        if buf.strip():
            sentences.append(buf.strip().replace(placeholder, "."))
        if not sentences and raw.strip():
            sentences = [raw]
        return _sentence_packager(sentences, chunk_size, chunk_overlap)

    return split


def universal_sentence_splitter(chunk_size: int, chunk_overlap: int):
    """中英文混合：合并两套句末标点规则。"""
    pattern = re.compile(r"([。！？；…\.!?\n]+)")

    def split(raw: str) -> List[str]:
        parts = pattern.split(raw)
        sentences, buf = [], ""
        for p in parts:
            if not p:
                continue
            buf += p
            if pattern.fullmatch(p):
                sentences.append(buf.strip())
                buf = ""
        if buf.strip():
            sentences.append(buf.strip())
        return _sentence_packager(sentences, chunk_size, chunk_overlap)

    return split


def detect_language(text: str) -> str:
    """粗略检测主语言：返回 'zh' / 'en' / 'mix'。

    规则：CJK 字符占比 > 30% 视为 zh，ASCII 字母占比 > 60% 视为 en，其余视为 mix。
    """
    cjk = len(re.findall(r"[一-鿿]", text))
    ascii_letter = len(re.findall(r"[A-Za-z]", text))
    total = max(len(text), 1)
    cjk_ratio = cjk / total
    ascii_ratio = ascii_letter / total
    if cjk_ratio > 0.30:
        return "zh"
    if ascii_ratio > 0.60:
        return "en"
    return "mix"


# ------------------------------------------------------------
# 4. 切分策略工厂
# ------------------------------------------------------------
def build_splitter(strategy: str, chunk_size: int, overlap: int,
                   lang: str = "auto") -> Callable[[str], List[str]]:
    """根据策略名返回切分函数 f(text) -> List[str]。"""
    if strategy == "char":
        sp = CharacterTextSplitter(
            separator="", chunk_size=chunk_size, chunk_overlap=overlap
        )
        params = {"splitter": "CharacterTextSplitter", "chunk_size": chunk_size, "overlap": overlap}

    elif strategy == "recursive":
        # 按语言选用合适的分隔符优先级
        if lang == "en":
            # 英文：双换行 > 单换行 > 句号 > 逗号 > 空格 > 字符
            seps = ["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]
        elif lang == "zh":
            # 中文：双换行 > 单换行 > 全角句号 > 逗号 > 顿号 > 空格 > 字
            seps = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " ", ""]
        elif lang == "mix":
            # 混合：全角 + 半角标点都加进去
            seps = ["\n\n", "\n", "。", "！", "？", "；", "，", "、",
                    ". ", "! ", "? ", ", ", " ", ""]
        else:  # auto：由 detect_language 在调用前决定，这里给个通用兜底
            seps = ["\n\n", "\n", "。", ". ", "！", "! ", "？", "? ", "；", "，", ", ", " ", ""]
        sp = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=seps,
        )
        params = {
            "splitter": "RecursiveCharacterTextSplitter",
            "lang": lang, "chunk_size": chunk_size, "overlap": overlap,
            "separators": [repr(s) for s in seps],
        }

    elif strategy == "token":
        # 按模型 token 数切分；默认用 bge 的 tokenizer（已缓存）
        sp = TokenTextSplitter(
            chunk_size=chunk_size, chunk_overlap=overlap, encoding_name="cl100k_base"
        )
        params = {
            "splitter": "TokenTextSplitter",
            "encoding": "cl100k_base", "chunk_size": chunk_size, "overlap": overlap,
        }

    elif strategy == "markdown":
        sp = MarkdownTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
        params = {
            "splitter": "MarkdownTextSplitter",
            "chunk_size": chunk_size, "overlap": overlap,
        }

    elif strategy == "chinese":
        sp = chinese_sentence_splitter(chunk_size, overlap)
        params = {
            "splitter": "custom-chinese",
            "chunk_size": chunk_size, "overlap": overlap,
            "split_by": "regex([。！？；…?!]+)",
        }
        return lambda text: sp(text), params

    elif strategy == "english":
        sp = english_sentence_splitter(chunk_size, overlap)
        params = {
            "splitter": "custom-english",
            "chunk_size": chunk_size, "overlap": overlap,
            "split_by": "regex([.!?]+\\s|$) with abbreviation whitelist",
            "abbrev_whitelist": sorted({"mr","mrs","ms","dr","prof","sr","jr",
                                        "vs","etc","e.g","i.e","u.s","u.k",
                                        "a.m","p.m","inc","ltd","co","st","no","fig"}),
        }
        return lambda text: sp(text), params

    elif strategy == "universal":
        sp = universal_sentence_splitter(chunk_size, overlap)
        params = {
            "splitter": "custom-universal (zh+en)",
            "chunk_size": chunk_size, "overlap": overlap,
            "split_by": "regex([。！？；….!?\\n]+)",
        }
        return lambda text: sp(text), params

    else:
        raise ValueError(f"未知策略: {strategy}")

    return lambda text: sp.split_text(text), params


# ------------------------------------------------------------
# 5. 主流程
# ------------------------------------------------------------
def process_one(text: str, strategy: str, chunk_size: int, overlap: int,
                 out_dir: Path, out_encoding: str, lang: str = "auto"):
    """对单策略切分、写示例 markdown、写完整 txt、返回统计。"""
    print(f"\n>>> 策略: {strategy}  chunk_size={chunk_size}  overlap={overlap}  lang={lang}")
    splitter, params = build_splitter(strategy, chunk_size, overlap, lang=lang)

    # 切分
    t0 = time.time()
    chunks = splitter(text)
    elapsed = time.time() - t0

    stats = chunk_stats(chunks)
    print(
        f"    切片 {stats['n']} 块，总 {stats['total']} 字，平均 {stats['avg']}，"
        f"最大 {stats['max']}，最小 {stats['min']}，耗时 {elapsed:.2f}s"
    )

    # 写文件
    sample_md = out_dir / f"sample_{strategy}_{chunk_size}_{overlap}.md"
    full_txt = out_dir / f"full_{strategy}_{chunk_size}_{overlap}.txt"
    write_samples_md(sample_md, strategy, params, stats, chunks[:5],
                     encoding=out_encoding)
    write_full_txt(full_txt, chunks, encoding=out_encoding)
    print(f"    示例: {sample_md}")
    print(f"    全文: {full_txt}")
    return stats


def main():
    ap = argparse.ArgumentParser(description="多策略文本切分测试")
    ap.add_argument("--input", required=True, help="输入文本文件路径（UTF-8）")
    ap.add_argument("--output", default="./chunks_out", help="输出目录")
    ap.add_argument("--strategy", default="recursive",
                    choices=["char", "recursive", "token", "markdown",
                             "chinese", "english", "universal"],
                    help="单策略运行（与 --all 互斥）")
    ap.add_argument("--lang", default="auto",
                    choices=["auto", "zh", "en", "mix"],
                    help="文本主语言。auto=自动检测；zh=中文；en=英文；mix=中英混合。"
                         "影响 recursive/自定义分句器的分隔符选择。")
    ap.add_argument("--all", action="store_true", help="一次跑遍所有策略并对比")
    ap.add_argument("--chunk-size", type=int, default=300, help="块大小")
    ap.add_argument("--overlap", type=int, default=50, help="块间重叠字符数")
    ap.add_argument("--sample-n", type=int, default=5, help="写入示例 md 的块数")
    ap.add_argument("--input-encoding", default="auto",
                    help="输入文件编码（auto / utf-8 / gbk / gb18030 / gb2312）。"
                         "默认 auto 自动识别。如果你的文件是 GB2312 但被识别成乱码，可显式指定。")
    ap.add_argument("--output-encoding", default="utf-8",
                    help="输出文件编码（默认 utf-8）。如果你的编辑器默认按 GBK 打开，可改为 gb18030。")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[ERROR] 找不到输入文件: {in_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 读文本
    print(f"读取: {in_path}")
    text = read_text(str(in_path), force_encoding=args.input_encoding)
    enc_used = read_text.last_encoding
    total_chars = len(text)
    print(f"总字符数: {total_chars}  (识别编码: {enc_used})")

    if total_chars == 0:
        print("[WARN] 文件为空，无可切分内容")
        return

    # 2) 选择要跑的策略
    if args.all:
        strategies = ["char", "recursive", "token", "markdown",
                      "chinese", "english", "universal"]
    else:
        strategies = [args.strategy]

    # 解析最终语言：auto 时自动检测
    final_lang = args.lang if args.lang != "auto" else detect_language(text)
    print(f"检测到主语言: {final_lang}（--lang {args.lang}）")

    # 策略与语言兼容性检查：英文文本用 chinese 分句器几乎切不出句子
    if "chinese" in strategies and final_lang == "en":
        print("  [提示] 当前文本是英文，chinese 策略可能切不出有效句子，建议改用 english")
    if "english" in strategies and final_lang == "zh":
        print("  [提示] 当前文本是中文，english 策略可能切不出有效句子，建议改用 chinese")

    # 3) 用 tqdm 显示进度（按策略为粒度）
    all_stats = {}
    for strat in tqdm(strategies, desc="切分策略", unit="个", ncols=80, colour="green"):
        all_stats[strat] = process_one(
            text, strat, args.chunk_size, args.overlap, out_dir,
            out_encoding=args.output_encoding, lang=final_lang,
        )

    # 4) 总结
    print("\n========== 汇总 ==========")
    print(f"{'策略':<12}{'块数':>8}{'总字':>10}{'平均':>8}{'最大':>8}{'最小':>8}")
    for k, s in all_stats.items():
        print(f"{k:<12}{s['n']:>8}{s['total']:>10}{s['avg']:>8}{s['max']:>8}{s['min']:>8}")
    print(f"\n所有输出文件已写入: {out_dir.resolve()}")


if __name__ == "__main__":
    main()