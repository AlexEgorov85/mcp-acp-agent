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
    asyncio.run(store.save(session))

    loaded = asyncio.run(store.get(session.session_id))
    assert loaded is not None
    assert loaded.history[0]["content"] == "hello"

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
