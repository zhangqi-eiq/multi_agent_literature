"""Phase 1 验收脚本。"""
import os
import re
import json
from pathlib import Path

print("=" * 60)
print("Phase 1 验收")
print("=" * 60)
print()

print("① 文件结构")
for d in ["agent_core", "agent_data", "shared_pdf"]:
    n = sum(1 for _ in Path(d).rglob("*")) if Path(d).exists() else 0
    flag = "✓" if Path(d).exists() else "✗"
    print(f"  {flag} {d}/ 存在 ({n} 项)")
print()

print("② 模型权重（工程内相对路径）")
for m in ["agent_core/models/bge-m3", "agent_core/models/bge-reranker-base"]:
    if Path(m).exists():
        print(f"  ✓ {m}: {len(list(Path(m).iterdir()))} 项")
    else:
        print(f"  ✗ {m} 缺失")
print()

print("③ 数据完整性（5 篇）")
d = json.load(open("agent_data/layer3_index.json", encoding="utf-8"))
papers = [k for k in d.keys() if k != "文献数量"]
print(f"  layer3: {len(papers)} 篇 → {papers}")
print(
    f"  pdf_assets/: {sorted([p.name for p in Path('agent_data/pdf_assets').iterdir() if p.is_dir()])}"
)
print(
    f"  shared_pdf/: {sorted([p.name for p in Path('shared_pdf').iterdir() if p.is_file()])}"
)
print()

print("④ 配置独立部署（路径不依赖 G:\\project）")
cfg = open("agent_core/config.json", encoding="utf-8").read()
bad = re.findall(r'G:\\project\\[^\"\s\\]+', cfg)
print(f"  {'✓ 无 G:\\project 硬编码' if not bad else f'  ✗ 残留: {bad}'}")
good = re.findall(r'"\.\./', cfg)
print(f"  ✓ {len(good)} 处相对路径 ../ 引用（相对 config.json）")
print()

print("⑤ D6 硬编码修复（查 MINERU_DIR 赋值行，docstring 注释忽略）")
import re
for f in ["agent_core/pdf_text_image_index.py", "agent_core/pdf_text_index.py"]:
    c = open(f, encoding="utf-8").read()
    # 只查赋值：MINERU_DIR = Path("...") 或 MINERU_DIR = ...
    assigns = re.findall(r"MINERU_DIR\s*=\s*([^\n]+)", c)
    bad = any('"G:/project/mineru"' in a or "'G:/project/mineru'" in a for a in assigns)
    if bad:
        print(f"  ✗ {f} MINERU_DIR 仍硬编码 G:/project/mineru")
    else:
        print(f"  ✓ {f} MINERU_DIR 已 env 化（{len(assigns)} 个赋值行）")
print()

print("⑥ 关键 import 可达性（模块级）")
import sys
sys.path.insert(0, "agent_core")
try:
    from graph import GRAPH
    print("  ✓ graph.GRAPH")
except Exception as e:
    print(f"  ✗ graph.GRAPH: {e}")
try:
    from tools import TOOLS
    print(f"  ✓ tools.TOOLS ({len(TOOLS)} 个): {[t.name for t in TOOLS]}")
except Exception as e:
    print(f"  ✗ tools.TOOLS: {e}")
try:
    from config_loader import load_config
    print("  ✓ config_loader.load_config")
except Exception as e:
    print(f"  ✗ config_loader: {e}")
