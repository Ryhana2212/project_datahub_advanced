from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Where the database lives. SQLite creates the file on first use.
engine = create_engine("sqlite:///mindspace.db")


def utc_now() -> datetime:
    # Stored as naive UTC so comparisons in SQLite stay consistent.
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", server_default="")
    # Id of the last message folded into the summary. Messages after this id are sent as history.
    summarized_through: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    conversation_id: Mapped[int] = mapped_column(
        ForeignKey("conversations.id"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # "user" or "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    # Tokens used to produce this message (assistant replies only; 0 otherwise).
    tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")


class LoginAttempt(Base):
    __tablename__ = "login_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    ip: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    attempted_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class TokenUsage(Base):
    __tablename__ = "token_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


def init_db():
    Base.metadata.create_all(engine)
    # create_all doesn't add columns to tables that already exist, so add the ip column if it's missing.
    with engine.begin() as conn:
        columns = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(login_attempts)")]
        if "ip" not in columns:
            conn.exec_driver_sql("ALTER TABLE login_attempts ADD COLUMN ip VARCHAR(64)")
        convo_columns = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(conversations)")]
        if "summary" not in convo_columns:
            conn.exec_driver_sql("ALTER TABLE conversations ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
        if "summarized_through" not in convo_columns:
            conn.exec_driver_sql("ALTER TABLE conversations ADD COLUMN summarized_through INTEGER NOT NULL DEFAULT 0")
        message_columns = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(messages)")]
        if "tokens" not in message_columns:
            conn.exec_driver_sql("ALTER TABLE messages ADD COLUMN tokens INTEGER NOT NULL DEFAULT 0")
