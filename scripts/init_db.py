# -*- coding: utf-8 -*-
"""
scripts.init_db
===============
幂等建表脚本。

用法::

    C:/Users/wuchun/.conda/envs/torch_demo/python.exe scripts/init_db.py
    LIT_AGENT_USE_MYSQL=0 ... python scripts/init_db.py --skip-db   # 仅检查 JSON 后端

设计：
    - 默认连 MySQL（看 ``DATABASE_URL`` 或默认值）
    - 用 ``Base.metadata.create_all`` 幂等建表
    - 调 ``MysqlUserStore.bootstrap_admin_if_missing()`` 创建默认 admin

环境变量：
    - ``LIT_AGENT_USE_MYSQL=0`` 跳过数据库（仅验证 MySQL 不可用时的降级）
    - ``LIT_AGENT_BOOTSTRAP_ADMIN=user:pass`` 自定义默认管理员
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# 让 ``python scripts/init_db.py`` 也能 import 项目内模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 日志：默认 INFO
logging.basicConfig(
    level=os.environ.get("LIT_AGENT_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("init_db")


def main() -> int:
    parser = argparse.ArgumentParser(description="v0.2 数据库初始化")
    parser.add_argument("--skip-db", action="store_true", help="跳过数据库（仅校验脚本可导入）")
    args = parser.parse_args()

    if args.skip_db or os.environ.get("LIT_AGENT_USE_MYSQL") == "0":
        logger.info("--skip-db → 仅校验脚本可导入")
        from web.auth import JsonUserStore
        store = JsonUserStore()
        logger.info("JSON store 启动成功，admin 是否存在: %s",
                    "是" if store.get_user("123") else "否")
        return 0

    # 1. 测连通性
    from core.db import ping, init_db
    logger.info("测试 MySQL 连通性: %s", ping())
    if not ping():
        logger.error("MySQL 不可达，请检查 DATABASE_URL / 服务状态")
        return 2

    # 2. 幂等建表
    init_db()

    # 3. bootstrap 默认 admin
    from web.auth_mysql import MysqlUserStore
    store = MysqlUserStore()

    from core.db import get_session_factory
    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        from core.models import User
        n = db.query(User).count()
        logger.info("users 表当前 %d 条记录", n)
        for u in db.query(User).order_by(User.id).all():
            logger.info("  #%d %s role=%s active=%s legacy_sha256=%s",
                        u.id, u.username, u.role, u.is_active, u.legacy_sha256)

    logger.info("init_db 完成。可使用账号 %r 登录。",
                os.environ.get("LIT_AGENT_BOOTSTRAP_ADMIN", "123:123"))
    return 0


if __name__ == "__main__":
    sys.exit(main())