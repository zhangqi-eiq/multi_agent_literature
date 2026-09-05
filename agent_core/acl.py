# -*- coding: utf-8 -*-
"""
agent_core/acl.py —— 论文可见性 ACL
=========================================================
- 加载 agent_data/paper_acl.json
- 用 ContextVar 持有当轮请求的 allowed_papers 集合
- 工具层强制检查（不能只靠 prompt）
- Phase 8 直接复用：双域 paper_id + ID-级 ACL

API:
    allowed_papers_var : ContextVar[Optional[set]]  # 当轮允许的 paper_id 集合；None = 不限制（admin）
    resolve_for_user(username, role) -> set  # 解析出该用户的 paper_id 集合
    is_visible(paper_id) -> bool  # 当前 ContextVar 下是否可见
    set_allowed_papers(papers: Optional[set]) -> token  # 上下文作用域设置
    filter_papers(ids: Iterable[str]) -> list[str]  # 过滤出可见的
"""
from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from pathlib import Path
from typing import Iterable, List, Optional, Set

log = logging.getLogger(__name__)

# ============================================================
# 1. 单例 ACL 配置
# ============================================================
_AGENT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _AGENT_DIR.parent
_ACL_FILE = _PROJECT_ROOT / "agent_data" / "paper_acl.json"

_ACL_CONFIG: Optional[dict] = None


def _load_acl() -> dict:
    """加载 paper_acl.json。失败返回空配置（全部拒绝）。"""
    global _ACL_CONFIG
    if _ACL_CONFIG is not None:
        return _ACL_CONFIG
    try:
        with open(_ACL_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        # 去掉注释字段（以 // 开头的 key）
        cfg = {k: v for k, v in raw.items() if not k.startswith("//")}
        _ACL_CONFIG = cfg
        log.info("[acl] 加载 %s: %d 用户 + %d 角色 + default=%s",
                 _ACL_FILE.name,
                 len(cfg.get("by_username") or {}),
                 len(cfg.get("by_role") or {}),
                 cfg.get("_default"))
        return cfg
    except FileNotFoundError:
        log.warning("[acl] %s 不存在，使用空配置（全部拒绝）", _ACL_FILE)
        _ACL_CONFIG = {"_default": [], "by_role": {}, "by_username": {}}
        return _ACL_CONFIG
    except Exception as e:  # noqa: BLE001
        log.error("[acl] 加载失败：%s", e)
        _ACL_CONFIG = {"_default": [], "by_role": {}, "by_username": {}}
        return _ACL_CONFIG


def reset_acl_cache() -> None:
    """清除缓存（编辑 paper_acl.json 后调）。"""
    global _ACL_CONFIG
    _ACL_CONFIG = None


# ============================================================
# 2. ContextVar：当前请求的允许集合
# ============================================================
# None = 不限制（admin / 未启用 ACL 的旧调用）
allowed_papers_var: ContextVar[Optional[Set[str]]] = ContextVar(
    "allowed_papers", default=None
)


def set_allowed_papers(papers: Optional[Iterable[str]]) -> object:
    """在当前请求作用域里设 ACL。

    用法（web 端）：
        token = acl.set_allowed_papers({"contextgs", "3d-hgs"})
        try:
            bridge.stream_turn(...)
        finally:
            acl.allowed_papers_var.reset(token)
    """
    if papers is None:
        return allowed_papers_var.set(None)
    return allowed_papers_var.set(set(papers))


def get_allowed_papers() -> Optional[Set[str]]:
    """读取当前 ContextVar。None = 不限制。"""
    return allowed_papers_var.get()


def is_visible(paper_id: str) -> bool:
    """当前 ContextVar 下，指定 paper_id 是否可见。

    - ContextVar = None → True（admin / 不限制）
    - paper_id 在集合里 → True
    - 否则 → False
    """
    allowed = allowed_papers_var.get()
    if allowed is None:
        return True
    return paper_id in allowed


def filter_papers(ids: Iterable[str]) -> List[str]:
    """过滤出当前可见的 paper_id。"""
    allowed = allowed_papers_var.get()
    if allowed is None:
        return list(ids)
    return [pid for pid in ids if pid in allowed]


# ============================================================
# 3. 用户 → paper_id 集合
# ============================================================
def resolve_for_user(username: str, role: str) -> Optional[Set[str]]:
    """解析指定用户可见的 paper_id 集合。

    优先级：
        1. by_username[username] 精确匹配
        2. by_role[role] 角色匹配
        3. _default 兜底
        4. 都无 → []（拒绝全部）

    Returns:
        None  = admin 通配（不限制），见 by_role["admin"] = ["*"]
        set   = 该用户允许的 paper_id 集合

    关键设计：admin 不传具体 paper_id，而是返回 None（让工具层不限制）。
    """
    cfg = _load_acl()

    # 1. 用户级精确匹配
    by_user = cfg.get("by_username") or {}
    if username in by_user:
        ids = by_user[username]
        return _resolve_ids(ids)

    # 2. 角色匹配
    by_role = cfg.get("by_role") or {}
    if role in by_role:
        ids = by_role[role]
        return _resolve_ids(ids)

    # 3. _default 兜底
    ids = cfg.get("_default") or []
    return _resolve_ids(ids)


def _resolve_ids(ids: list) -> Optional[Set[str]]:
    """["*"] → None（不限制）；其他 → set。"""
    if not ids:
        return set()
    if "*" in ids:
        return None  # admin / 不限制
    return set(ids)


# ============================================================
# 4. 诊断（给前端 / 日志用）
# ============================================================
def describe() -> dict:
    """返回 ACL 当前状态（不含敏感信息）。"""
    cfg = _load_acl()
    return {
        "default_visible": cfg.get("_default", []),
        "roles": {k: v for k, v in (cfg.get("by_role") or {}).items()},
        "users": {k: v for k, v in (cfg.get("by_username") or {}).items()},
    }


if __name__ == "__main__":
    # 自检
    import sys
    logging.basicConfig(level=logging.INFO)
    print("ACL:", describe())
    print()
    print("admin → ", resolve_for_user("123", "admin"))
    print("abc   → ", resolve_for_user("abc", "user"))
    print("ghost → ", resolve_for_user("ghost", "user"))

    # ContextVar 测试
    tok = set_allowed_papers({"contextgs"})
    print("\nwith abc context:")
    print("  is_visible('contextgs'):", is_visible("contextgs"))
    print("  is_visible('3d-hgs'):", is_visible("3d-hgs"))
    print("  filter_papers(['contextgs','3d-hgs']):", filter_papers(["contextgs", "3d-hgs"]))
    allowed_papers_var.reset(tok)

    print("\nwith admin (None = 不限制):")
    set_allowed_papers(None)
    print("  is_visible('3d-hgs'):", is_visible("3d-hgs"))