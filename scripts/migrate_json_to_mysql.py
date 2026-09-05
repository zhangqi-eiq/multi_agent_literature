# -*- coding: utf-8 -*-
"""
scripts.migrate_json_to_mysql
==============================
一次性脚本：把 ``data/users.json`` + ``data/users/<u>/paths.json`` 里的
旧用户导入到 MySQL。密码保留 SHA256+salt 旧格式，前端登录后会自动升级
为 bcrypt。

用法::

    # 默认从 PROJECT_ROOT/data/users.json 读
    python scripts/migrate_json_to_mysql.py

    # 自定义 JSON 路径
    python scripts/migrate_json_to_mysql.py --json-file /path/to/users.json

安全：
    - 已存在的同名用户**不会覆盖**（除非 --force）
    - 失败原子：失败时整个事务回滚
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=os.environ.get("LIT_AGENT_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("migrate")


def _load_json_users(json_path: Path) -> dict:
    if not json_path.exists():
        logger.error("JSON 文件不存在：%s", json_path)
        return {}
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        logger.error("解析 JSON 失败：%s", e)
        return {}


def _default_paths(username: str) -> dict:
    from web.auth import (
        DEFAULT_USER_CODE_ROOT,
        DEFAULT_USER_PARSED_ROOT,
        DEFAULT_USER_PDF_ROOT,
        USER_DATA_DIR,
    )
    return {
        "pdf_dir": str(DEFAULT_USER_PDF_ROOT / username),
        "parsed_dir": str(DEFAULT_USER_PARSED_ROOT / username),
        "code_dir": str(DEFAULT_USER_CODE_ROOT / username),
        "detail_md_dir": str(USER_DATA_DIR / username / "md"),
    }


def _load_paths_file(username: str) -> dict | None:
    """读 ``data/users/<u>/paths.json``；缺失返回 None。"""
    from web.auth import USER_DATA_DIR
    pf = USER_DATA_DIR / username / "paths.json"
    if not pf.exists():
        return None
    try:
        with open(pf, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        logger.warning("读 %s 失败：%s", pf, e)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="v0.2 旧 JSON 用户导入 MySQL")
    parser.add_argument("--json-file", default=str(PROJECT_ROOT / "data" / "users.json"))
    parser.add_argument("--force", action="store_true", help="覆盖已存在同名用户")
    args = parser.parse_args()

    # 0. 校验 MySQL 可达
    from core.db import ping, init_db, get_session_factory
    if not ping():
        logger.error("MySQL 不可达")
        return 2
    init_db()
    SessionLocal = get_session_factory()

    # 1. 读 JSON
    src = Path(args.json_file)
    users = _load_json_users(src)
    if not users:
        logger.warning("未发现任何用户，退出")
        return 0
    logger.info("从 %s 读取到 %d 个用户", src, len(users))

    # 2. 逐个导入
    from core.models import User, UserPath

    inserted = 0
    skipped = 0
    with SessionLocal() as db:
        for uname, meta in users.items():
            existing = db.query(User).filter_by(username=uname).first()
            if existing and not args.force:
                logger.info("  ↪ 跳过 %s（已存在）", uname)
                skipped += 1
                continue

            # 旧 hash 加 "sha256$" 前缀（让 verify_password 走 SHA256 分支）
            raw_hash = meta.get("password_hash") or ""
            legacy_flag = True
            if not raw_hash.startswith("sha256$"):
                # 兼容以前没前缀的存储
                raw_hash = f"sha256${raw_hash}"
                legacy_flag = True

            if existing and args.force:
                existing.password_hash = raw_hash
                existing.role = meta.get("role", existing.role)
                existing.legacy_sha256 = legacy_flag
                user_id = existing.id
                logger.warning("  ⚠ 覆盖 %s（--force）", uname)
            else:
                user = User(
                    username=uname,
                    password_hash=raw_hash,
                    role=meta.get("role", "user"),
                    email=meta.get("email"),
                    is_active=meta.get("is_active", True),
                    legacy_sha256=legacy_flag,
                )
                db.add(user)
                db.flush()
                user_id = user.id
                inserted += 1
                logger.info("  ✓ 导入 %s (id=%d, role=%s)", uname, user_id, user.role)

            # 路径：先看 paths.json，没就用默认
            paths = _load_paths_file(uname) or _default_paths(uname)
            existing_path = db.query(UserPath).filter_by(user_id=user_id).first()
            if existing_path:
                existing_path.pdf_dir = paths.get("pdf_dir", existing_path.pdf_dir)
                existing_path.parsed_dir = paths.get("parsed_dir", existing_path.parsed_dir)
                existing_path.code_dir = paths.get("code_dir", existing_path.code_dir)
                existing_path.detail_md_dir = paths.get("detail_md_dir", existing_path.detail_md_dir)
            else:
                db.add(UserPath(user_id=user_id, **paths))

        db.commit()

    logger.info("迁移完成：新增 %d，跳过 %d（force=%s）", inserted, skipped, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())