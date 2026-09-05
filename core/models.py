# -*- coding: utf-8 -*-
"""
core.models
===========
SQLAlchemy ORM 模型。

M0：users / user_paths / active_sessions
M1：conversations / messages / user_profiles / password_reset_tokens

设计原则：
    - 主键统一 BIGINT AUTO_INCREMENT（与 PyMySQL/MySQL 行为一致）
    - 所有字符串列允许 utf8mb4（emoji 论文名 / 用户名）
    - ``created_at`` / ``updated_at`` 用 SQL 层 ``func.now()``（避免 Python 与 DB 时区不一致）
    - 所有 user-scoped 表都带 ``user_id`` 外键 + 索引
    - 跨用户访问 IDOR 防护：所有读 / 写都必须 ``filter(user_id == current_user.id)``
"""
from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------
class Base(DeclarativeBase):
    """所有 ORM 模型的根。"""

    pass


# ---------------------------------------------------------------------------
# users
# ---------------------------------------------------------------------------
class User(Base):
    """用户账号。"""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        Enum("admin", "user", name="user_role"),
        default="user",
        nullable=False,
    )
    email: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    failed_login_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # 标记：是否仍使用旧 SHA256 hash（下次登录自动升级为 bcrypt）
    legacy_sha256: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    path: Mapped[Optional["UserPath"]] = relationship(
        "UserPath",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )
    profile: Mapped[Optional["UserProfile"]] = relationship(
        "UserProfile",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )
    conversations: Mapped[list["Conversation"]] = relationship(
        "Conversation",
        back_populates="user",
        cascade="all, delete-orphan",
    )

    def to_public_dict(self) -> dict:
        """对外暴露的字段（不含 password_hash）。"""
        return {
            "id": self.id,
            "username": self.username,
            "role": self.role,
            "email": self.email,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_login_at": self.last_login_at.isoformat() if self.last_login_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<User id={self.id} username={self.username} role={self.role}>"


# ---------------------------------------------------------------------------
# user_paths
# ---------------------------------------------------------------------------
class UserPath(Base):
    """单用户的 4 个存储路径。

    替代原先 ``data/users/<username>/paths.json`` 文件，
    让 web 层直接读 DB（同时保留文件作为回退，见 [web/auth.py](../web/auth.py)）。
    """

    __tablename__ = "user_paths"

    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    pdf_dir: Mapped[str] = mapped_column(String(512), nullable=False)
    parsed_dir: Mapped[str] = mapped_column(String(512), nullable=False)
    code_dir: Mapped[str] = mapped_column(String(512), nullable=False)
    detail_md_dir: Mapped[str] = mapped_column(String(512), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user: Mapped["User"] = relationship("User", back_populates="path")

    def to_dict(self) -> dict:
        return {
            "pdf_dir": self.pdf_dir,
            "parsed_dir": self.parsed_dir,
            "code_dir": self.code_dir,
            "detail_md_dir": self.detail_md_dir,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<UserPath user_id={self.user_id}>"


# ---------------------------------------------------------------------------
# active_sessions
# ---------------------------------------------------------------------------
class ActiveSession(Base):
    """服务端会话记录。

    - 登录时插入一行（id = session token），logout 时删除；
    - ``before_request`` 钩子校验该行存在且未过期；
    - 用户可在设置页查看"我的活跃会话"并远程登出其他设备。
    """

    __tablename__ = "active_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # 32-byte hex token
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ip: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)
    last_active_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    __table_args__ = (
        Index("idx_active_session_user", "user_id", "expires_at"),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ActiveSession id={self.id[:8]}... user_id={self.user_id}>"


# ===========================================================================
# M1 表：会话 + 长短期记忆
# ===========================================================================

# ---------------------------------------------------------------------------
# conversations
# ---------------------------------------------------------------------------
class Conversation(Base):
    """一个完整的问答会话。

    - 同一 user 可有 N 个会话；按 last_message_at DESC 展示在左侧栏
    - 软删：is_archived=True（保留追溯）
    - 摘要压缩：summary 字段被 M1.c summary_compressor 写入；
      summary_up_to_message_id 记录「这次摘要覆盖到第几条 message」，
      避免重复压缩
    """

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # 本轮摘要覆盖到的最大 message.id（None = 还没压缩过）
    summary_up_to_message_id: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    # 最近一次摘要时的累计 token 数（避免重复触发）
    summary_at_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    message_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_message_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    is_archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user: Mapped["User"] = relationship("User", back_populates="conversations")
    messages: Mapped[list["Message"]] = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )

    __table_args__ = (
        # 列表查询走覆盖索引（未归档 + 最近活跃优先）
        Index(
            "idx_conv_user_active",
            "user_id",
            "is_archived",
            "last_message_at",
        ),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "message_count": self.message_count,
            "last_message_at": self.last_message_at.isoformat() if self.last_message_at else None,
            "is_archived": self.is_archived,
            "has_summary": bool(self.summary),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Conversation id={self.id} user_id={self.user_id} title={self.title!r}>"


# ---------------------------------------------------------------------------
# messages
# ---------------------------------------------------------------------------
class Message(Base):
    """一条对话消息。

    - role ∈ {user, assistant, system, tool}
    - content 永远存**完整文本**（即使 SSE 也是完整版）
    - meta: 调度信息（intent / decision / target_papers / tokens / latency_ms / ...）
    - tokens_used: 本条消息的 token 估算（用于 Q13 摘要触发判定）
    """

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[str] = mapped_column(
        Enum("user", "assistant", "system", "tool", name="msg_role"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(MEDIUMTEXT, nullable=False)  # 16MB 上限
    meta: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    tokens_used: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        nullable=False,
    )

    conversation: Mapped["Conversation"] = relationship("Conversation", back_populates="messages")

    __table_args__ = (
        # 历史回放：按 conv + 时间正序
        Index("idx_msg_conv_created", "conversation_id", "created_at"),
        # 触发器需要统计某个 conv 的总 token：where conversation_id = ? group by
        Index("idx_msg_conv_role", "conversation_id", "role"),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "meta": self.meta,
            "tokens_used": self.tokens_used,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover
        snippet = (self.content or "")[:30].replace("\n", " ")
        return f"<Message id={self.id} conv={self.conversation_id} role={self.role} '{snippet}...'>"


# ---------------------------------------------------------------------------
# user_profiles
# ---------------------------------------------------------------------------
class UserProfile(Base):
    """用户画像 / 偏好（M1.c 长记忆）。

    - 普通用户可在 settings 页改自己（research_focus / expertise_level / answer_style）
    - admin 视角下看不到别人 profile（个人偏好非共享数据）
    """

    __tablename__ = "user_profiles"

    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )
    research_focus: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    expertise_level: Mapped[str] = mapped_column(
        Enum("student", "researcher", "professor", name="expertise_level"),
        default="researcher",
        nullable=False,
    )
    answer_style: Mapped[str] = mapped_column(
        Enum("concise", "detailed", "academic", name="answer_style"),
        default="detailed",
        nullable=False,
    )
    # 偏好关键词（自由文本，例如 "3D Vision, Diffusion"）
    custom_keywords: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    user: Mapped["User"] = relationship("User", back_populates="profile")

    def to_dict(self) -> dict:
        return {
            "research_focus": self.research_focus,
            "expertise_level": self.expertise_level,
            "answer_style": self.answer_style,
            "custom_keywords": self.custom_keywords,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<UserProfile user_id={self.user_id} style={self.answer_style}>"


# ---------------------------------------------------------------------------
# password_reset_tokens
# ---------------------------------------------------------------------------
class PasswordResetToken(Base):
    """管理员触发的密码重置令牌（M1.d）。

    - id = secrets.token_urlsafe(32)
    - 有效期 24h
    - used_at 为 NULL 表示未使用；使用后立即写入（防止重放）
    """

    __tablename__ = "password_reset_tokens"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_by: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )  # 哪个 admin 触发的
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    used_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), nullable=False)

    def is_valid(self) -> bool:
        """是否仍可用（未过期 + 未使用）。"""
        if self.used_at is not None:
            return False
        return self.expires_at > datetime.utcnow()

    def __repr__(self) -> str:  # pragma: no cover
        return f"<PasswordResetToken id={self.id[:8]}... user_id={self.user_id}>"


# ---------------------------------------------------------------------------
# memory_entries（M4）
# ---------------------------------------------------------------------------
# A-10/A-11/A-12 实体级补充：用户长期记忆（论文名 / 参数 / 偏好词），
# 跨会话保留。LLM 抽取后写入；prompt 拼入主控上下文。
class MemoryKind(str, enum.Enum):
    PAPER = "paper"            # 论文名 / 简称 / 缩写
    TOPIC = "topic"            # 研究方向 / 子领域
    PARAM = "param"            # 实验参数 / 关键超参
    PREFERENCE = "preference"  # 回答风格 / 工具偏好 / 语言


class MemoryEntry(Base):
    """M4 长期记忆实体。

    - 每个 ``(user_id, kind, content)`` 唯一（用 unique 约束防重复）
    - weight 越高越优先；每次 LLM 抽取命中 +1；90 天未使用 → 衰减
    """

    __tablename__ = "memory_entries"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False, index=True,
    )
    conversation_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("conversations.id", ondelete="SET NULL"),
        nullable=True,
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    # VARCHAR(512) 让 MySQL unique constraint 不需要 key length 前缀
    content: Mapped[str] = mapped_column(String(512), nullable=False)
    weight: Mapped[int] = mapped_column(Integer, default=5, nullable=False)
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False,
    )

    __table_args__ = (
        UniqueConstraint("user_id", "kind", "content", name="uq_mem_user_kind_content"),
        Index("idx_mem_user_weight", "user_id", "weight", "last_used_at"),
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "content": self.content,
            "weight": self.weight,
            "last_used_at": self.last_used_at.isoformat() if self.last_used_at else None,
            "conversation_id": self.conversation_id,
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"<MemoryEntry user={self.user_id} {self.kind}={self.content[:30]!r} w={self.weight}>"


__all__ = [
    "Base",
    # M0
    "User",
    "UserPath",
    "ActiveSession",
    # M1
    "Conversation",
    "Message",
    "UserProfile",
    "PasswordResetToken",
    # M4
    "MemoryEntry",
    "MemoryKind",
]
