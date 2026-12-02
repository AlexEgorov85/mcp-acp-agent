import asyncio

from mcp_acp_agent.sessions import SessionStore


def test_session_store_roundtrip(tmp_path):
    store = SessionStore(tmp_path / "sessions.db")
    asyncio.run(store.initialize())

    session = asyncio.run(store.create(cwd=str(tmp_path)))
    session.history.extend(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
    )
    session.evidence = [{"tool": "srv.echo", "result": "42"}]
    asyncio.run(store.save(session))

    loaded = asyncio.run(store.get(session.session_id))
    assert loaded is not None
    assert loaded.history[0]["content"] == "hello"
    assert loaded.evidence[0]["tool"] == "srv.echo"

    child = asyncio.run(store.fork(session.session_id, str(tmp_path)))
    assert child is not None
    assert child.session_id != session.session_id
    assert child.history == session.history

    listed = asyncio.run(store.list())
    assert {item.session_id for item in listed} == {session.session_id, child.session_id}

    assert asyncio.run(store.delete(child.session_id)) is True
    assert asyncio.run(store.get(child.session_id)) is None


def test_session_trim():
    from mcp_acp_agent.sessions import Session

    session = Session(session_id="x", cwd=".")
    session.history = [{"role": "user", "content": str(i)} for i in range(10)]
    session.trim(4)
    assert len(session.history) == 4
    assert session.history[-1]["content"] == "9"


def test_old_database_without_evidence_column_is_migrated(tmp_path):
    import json
    import sqlite3

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                cwd TEXT NOT NULL,
                title TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                history TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
            ("old", ".", "old session", "2026-01-01", "2026-01-01", json.dumps([])),
        )

    store = SessionStore(db)
    asyncio.run(store.initialize())
    loaded = asyncio.run(store.get("old"))
    assert loaded is not None
    assert loaded.evidence == []
