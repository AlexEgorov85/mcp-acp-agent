"""Conversation persistence. One SQLite table, no ORM."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Session:
    session_id: str
    cwd: str
    history: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    title: str | None = None
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def trim(self, max_messages: int) -> None:
        if max_messages > 0 and len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def trim_evidence(self, max_turns: int, max_chars: int = 1000) -> None:
        if max_turns > 0:
            self.evidence = self.evidence[-max_turns:]
        for item in self.evidence:
            result = str(item.get("result", ""))
            if len(result) > max_chars:
                item["result"] = result[:max_chars] + "…"

    def touch(self) -> None:
        self.updated_at = _now()


class SessionStore:
    """Small async facade over sqlite3; history is stored as JSON."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        await asyncio.to_thread(self._init)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    cwd TEXT NOT NULL,
                    title TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    history TEXT NOT NULL,
                    evidence TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "evidence" not in columns:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN evidence TEXT NOT NULL DEFAULT '[]'"
                )

    async def create(self, cwd: str, title: str | None = None) -> Session:
        session = Session(session_id=uuid4().hex, cwd=cwd, title=title)
        await self.save(session)
        return session

    async def get(self, session_id: str) -> Session | None:
        return await asyncio.to_thread(self._get, session_id)

    def _get(self, session_id: str) -> Session | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return _row_to_session(row) if row else None

    async def save(self, session: Session) -> None:
        session.touch()
        async with self._lock:
            await asyncio.to_thread(self._save, session)

    def _save(self, session: Session) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions
                    (session_id, cwd, title, created_at, updated_at, history, evidence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    cwd = excluded.cwd,
                    title = excluded.title,
                    updated_at = excluded.updated_at,
                    history = excluded.history,
                    evidence = excluded.evidence
                """,
                (
                    session.session_id,
                    session.cwd,
                    session.title,
                    session.created_at,
                    session.updated_at,
                    json.dumps(session.history, ensure_ascii=False),
                    json.dumps(session.evidence, ensure_ascii=False),
                ),
            )

    async def delete(self, session_id: str) -> bool:
        async with self._lock:
            return await asyncio.to_thread(self._delete, session_id)

    def _delete(self, session_id: str) -> bool:
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM sessions WHERE session_id = ?", (session_id,)
            )
            rowcount = cursor.rowcount
        return rowcount > 0

    async def list(self, cwd: str | None = None) -> list[Session]:
        return await asyncio.to_thread(self._list, cwd)

    def _list(self, cwd: str | None) -> list[Session]:
        query = "SELECT * FROM sessions"
        params: tuple[Any, ...] = ()
        if cwd:
            query += " WHERE cwd = ?"
            params = (cwd,)
        query += " ORDER BY updated_at DESC"
        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_session(row) for row in rows]

    async def fork(self, session_id: str, cwd: str) -> Session | None:
        source = await self.get(session_id)
        if source is None:
            return None
        title = f"{source.title} (fork)" if source.title else "fork"
        child = Session(
            session_id=uuid4().hex,
            cwd=cwd,
            history=[dict(message) for message in source.history],
            evidence=[dict(item) for item in source.evidence],
            title=title,
        )
        await self.save(child)
        return child


def _row_to_session(row: sqlite3.Row) -> Session:
    keys = row.keys()
    return Session(
        session_id=row["session_id"],
        cwd=row["cwd"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        history=json.loads(row["history"]),
        evidence=json.loads(row["evidence"]) if "evidence" in keys else [],
    )
