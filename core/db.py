# -*- coding: utf-8 -*-
"""
core.db
=======
SQLAlchemy 引擎与 Session 工厂。

- ``DATABASE_URL`` 从环境变量读取，缺省指向 MySQL ``lit_agent`` 库
  （与 [docs/mysql_相关信息.md](../docs/mysql_相关信息.md) 中给定的
  ``root/zhang123@localhost:3306`` 保持一致）。
- 字符集必须 ``utf8mb4``（emoji 论文名兼容）。
- ``pool_pre_ping=True`` 防 MySQL ``wait_timeout`` 断连。
- 提供 ``init_db()`` 幂等建表（首次启动用），后续可切换 alembic 迁移。

典型用法::

    from core.db import SessionLocal, init_db

    # 启动时调用一次
    init_db()

    # 业务里
    with SessionLocal() as db:
        u = db.query(User).filter_by(username="123").first()
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 默认 URL
# ---------------------------------------------------------------------------
DEFAULT_DATABASE_URL = (
    "mysql+pymysql://root:zhang123@localhost:3306/lit_agent?charset=utf8mb4"
)


def get_database_url() -> str:
    """从环境变量读 ``DATABASE_URL``，缺省走 MySQL 默认值。"""
    return os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL


# ---------------------------------------------------------------------------
# Engine / Session
# ---------------------------------------------------------------------------
_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def get_engine() -> Engine:
    """懒加载全局 Engine。"""
    global _engine
    if _engine is None:
        url = get_database_url()
        _engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_recycle=3600,
            pool_size=5,
            max_overflow=10,
            future=True,
        )
        logger.info("[db] engine created: %s", url.split("@")[-1])
    return _engine


def get_session_factory() -> sessionmaker:
    """懒加载全局 sessionmaker。"""
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
            future=True,
        )
    return _SessionLocal


# 兼容 Flask 风格的 ``with get_db() as db:`` 写法
@contextmanager
def get_db() -> Iterator[Session]:
    """获取一个 Session，with 块结束自动关闭（不自动 commit）。"""
    SessionLocal = get_session_factory()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 初始化（幂等建表）
# ---------------------------------------------------------------------------
def init_db() -> None:
    """
    创建所有表（首次启动用）。幂等，已存在的表不会被改。

    等 alembic 接入后，应改成 ``alembic upgrade head``；保留本函数作为兜底。
    """
    # 防止循环：models 导入会触发 engine 懒加载
    from core.models import Base  # noqa: WPS433

    engine = get_engine()
    Base.metadata.create_all(engine)
    logger.info("[db] init_db() done — tables ensured")


# ---------------------------------------------------------------------------
# 健康检查
# ---------------------------------------------------------------------------
def ping() -> bool:
    """测试数据库连接。返回是否可达。"""
    try:
        with get_engine().connect() as conn:
            conn.exec_driver_sql("SELECT 1")
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("[db] ping failed: %s", e)
        return False


__all__ = [
    "DEFAULT_DATABASE_URL",
    "get_database_url",
    "get_engine",
    "get_session_factory",
    "get_db",
    "init_db",
    "ping",
    "DeclarativeBase",
    "Session",
]