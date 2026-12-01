import asyncio

from acp.schema import TextContentBlock

from mcp_acp_agent.acp import ACPAgent
from mcp_acp_agent.config import Settings
from mcp_acp_agent.fsm import AgentRunner
from mcp_acp_agent.llm import Reply, ToolCall
from mcp_acp_agent.mcp import ToolInfo, ToolResult
from mcp_acp_agent.sessions import SessionStore


class FakeLLM:
    def __init__(self):
        self.replies = [
            Reply(None, [ToolCall("c1", "srv__echo", {"turn": 1}, '{"turn":1}')]),
            Reply("Первый ответ", []),
            Reply(None, [ToolCall("c2", "srv__echo", {"turn": 2}, '{"turn":2}')]),
            Reply("Второй ответ", []),
        ]
        self.seen = []

    async def chat(self, messages, tools, *, tool_choice="auto"):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)

    async def stream(self, messages):
        yield "stream"


class FakeMCP:
    def tools_for_llm(self):
        return [
            {
                "type": "function",
                "function": {
                    "name": "srv__echo",
                    "description": "echo",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]

    def tool_info(self, name):
        return ToolInfo("srv", "echo", name, "echo", {})

    def requires_permission(self, name):
        return False

    async def call_tool(self, name, arguments):
        return ToolResult(True, f"data-{arguments.get('turn')}")


class FakeClient:
    def __init__(self):
        self.updates = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)

    async def request_permission(self, *args, **kwargs):
        raise AssertionError("permission must not be requested")


def settings(**kwargs):
    return Settings(_env_file=None, llm_api_key="test", **kwargs)


def test_acp_new_session_and_continue_history(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        llm = FakeLLM()
        runner = AgentRunner(llm, FakeMCP(), settings())
        agent = ACPAgent(runner, settings(), store)
        client = FakeClient()
        agent.on_connect(client)

        await agent.initialize(protocol_version=1)
        new = await agent.new_session(cwd=str(tmp_path))
        first = await agent.prompt(
            new.session_id, [TextContentBlock(text="Первый вопрос")]
        )
        assert first.stop_reason == "end_turn"
        assert any(getattr(u, "session_update", None) == "tool_call" for u in client.updates)
        assert any(
            getattr(u, "session_update", None) == "agent_message_chunk"
            for u in client.updates
        )

        stored = await store.get(new.session_id)
        assert stored is not None
        assert [m["content"] for m in stored.history] == [
            "Первый вопрос",
            "Первый ответ",
        ]

        second = await agent.prompt(
            new.session_id, [TextContentBlock(text="Второй вопрос")]
        )
        assert second.stop_reason == "end_turn"

        # The second turn must see the first turn as history.
        second_messages = llm.seen[2]
        contents = [m["content"] for m in second_messages]
        assert "Первый вопрос" in contents
        assert "Первый ответ" in contents
        assert "Второй вопрос" in contents

        stored = await store.get(new.session_id)
        assert [m["content"] for m in stored.history] == [
            "Первый вопрос",
            "Первый ответ",
            "Второй вопрос",
            "Второй ответ",
        ]

    asyncio.run(scenario())


def test_acp_new_session_is_isolated(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        runner = AgentRunner(FakeLLM(), FakeMCP(), settings())
        agent = ACPAgent(runner, settings(), store)
        agent.on_connect(FakeClient())

        first = await agent.new_session(cwd=str(tmp_path))
        second = await agent.new_session(cwd=str(tmp_path))
        assert first.session_id != second.session_id
        assert (await store.get(first.session_id)).history == []
        assert (await store.get(second.session_id)).history == []

    asyncio.run(scenario())
