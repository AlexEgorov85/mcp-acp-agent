import asyncio

from acp.schema import DeniedOutcome, RequestPermissionResponse, TextContentBlock

from mcp_acp_agent.acp import ACPAgent
from mcp_acp_agent.config import Settings
from mcp_acp_agent.llm import Reply, ToolCall
from mcp_acp_agent.mcp import ToolInfo, ToolResult
from mcp_acp_agent.sessions import SessionStore


class FakeLLM:
    def __init__(self):
        self.replies = [
            Reply(None, [ToolCall("c1", "srv__echo", {"turn": 1}, '{"turn":1}')]),
            Reply("Первый ответ", []),
            Reply("GROUNDED", []),
            Reply(None, [ToolCall("c2", "srv__echo", {"turn": 2}, '{"turn":2}')]),
            Reply("Второй ответ", []),
            Reply("GROUNDED", []),
        ]
        self.seen = []

    async def chat(self, messages, tools, *, tool_choice="auto"):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)

    async def stream(self, messages):
        yield "stream"


class FakeMCP:
    def __init__(self, requires_permission=False):
        self.requires_permission_flag = requires_permission
        self.calls = []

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
        return self.requires_permission_flag

    @property
    def errors(self):
        return []

    async def call_tool(self, name, arguments, progress_callback=None):
        self.calls.append((name, arguments))
        return ToolResult(True, f"data-{arguments.get('turn')}")


class FakeClient:
    def __init__(self, allow=True):
        self.updates = []
        self.permission_requests = 0
        self.allow = allow

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        self.permission_requests += 1
        if self.allow:
            from acp.schema import AllowedOutcome

            return RequestPermissionResponse(outcome=AllowedOutcome(option_id="allow"))
        return RequestPermissionResponse(outcome=DeniedOutcome())


def settings(**kwargs):
    return Settings(_env_file=None, llm_api_key="test", **kwargs)


def test_acp_new_session_and_continue_history(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        llm = FakeLLM()
        agent = ACPAgent(llm, settings(), store, FakeMCP())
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
        assert stored.evidence
        assert stored.evidence[0]["tool"] == "srv.echo"

        second = await agent.prompt(
            new.session_id, [TextContentBlock(text="Второй вопрос")]
        )
        assert second.stop_reason == "end_turn"

        # The second turn must see the first turn as history.
        second_messages = next(
            messages
            for messages in llm.seen
            if any(m.get("content") == "Второй вопрос" for m in messages)
        )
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
        agent = ACPAgent(FakeLLM(), settings(), store, FakeMCP())
        agent.on_connect(FakeClient())

        first = await agent.new_session(cwd=str(tmp_path))
        second = await agent.new_session(cwd=str(tmp_path))
        assert first.session_id != second.session_id
        assert (await store.get(first.session_id)).history == []
        assert (await store.get(second.session_id)).history == []

    asyncio.run(scenario())


class OneToolLLM:
    async def chat(self, messages, tools, *, tool_choice="auto"):
        return Reply(None, [ToolCall("c1", "srv__echo", {}, "{}")])


def test_acp_permission_denied_blocks_tool_call(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        mcp = FakeMCP(requires_permission=True)
        agent = ACPAgent(OneToolLLM(), settings(agent_max_steps=1), store, mcp)
        client = FakeClient(allow=False)
        agent.on_connect(client)

        response = await agent.new_session(cwd=str(tmp_path))
        prompt_response = await agent.prompt(
            response.session_id, [TextContentBlock(text="Скажи hello")]
        )

        assert prompt_response.stop_reason == "end_turn"
        assert client.permission_requests == 1
        assert mcp.calls == []

    asyncio.run(scenario())
