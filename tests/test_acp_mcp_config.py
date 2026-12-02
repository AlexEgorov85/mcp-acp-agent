import asyncio
import sys
from pathlib import Path

from acp.schema import (
    AllowedOutcome,
    HttpMcpServer,
    McpServerStdio,
    RequestPermissionResponse,
    SseMcpServer,
    TextContentBlock,
)

from mcp_acp_agent.acp import ACPAgent, _acp_servers_to_configs
from mcp_acp_agent.config import McpConfig, McpServerConfig, Settings
from mcp_acp_agent.llm import Reply, ToolCall
from mcp_acp_agent.mcp import MCPManager, ToolResult
from mcp_acp_agent.sessions import SessionStore


class NoopLLM:
    async def chat(self, messages, tools, *, tool_choice="auto"):
        raise AssertionError("LLM must not be called in this test")


class ScriptedLLM:
    def __init__(self):
        self.replies = [
            Reply(None, [ToolCall("c1", "echo__echo", {"text": "hello"}, '{"text":"hello"}')]),
            Reply("echo:hello", []),
            Reply("GROUNDED", []),
        ]

    async def chat(self, messages, tools, *, tool_choice="auto"):
        return self.replies.pop(0)


class NoopMCP:
    def tools_for_llm(self):
        return []

    def tool_info(self, namespaced):
        return None

    def requires_permission(self, namespaced):
        return False

    @property
    def errors(self):
        return []

    async def call_tool(self, namespaced, arguments):
        return ToolResult(False, "", "no tools")


class FakeClient:
    def __init__(self):
        self.updates = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append(update)

    async def request_permission(self, session_id, tool_call, options, **kwargs):
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id="allow"))


def settings():
    return Settings(_env_file=None, llm_api_key="test")


def test_acp_stdio_and_http_servers_are_converted():
    servers = [
        McpServerStdio(
            name="echo",
            command="python",
            args=["server.py"],
            env=[],
        ),
        HttpMcpServer(
            name="corp",
            url="https://mcp.example.com/mcp",
            headers=[],
        ),
        SseMcpServer(
            name="legacy",
            url="https://mcp.example.com/sse",
            headers=[],
        ),
    ]

    configs = _acp_servers_to_configs(servers, cwd="/workspace")

    assert configs["echo"].command == "python"
    assert configs["echo"].args == ["server.py"]
    assert configs["echo"].cwd == "/workspace"
    assert configs["corp"].url == "https://mcp.example.com/mcp"
    assert configs["corp"].transport == "http"
    assert configs["legacy"].transport == "sse"


def test_acp_new_session_stores_session_mcp_configs(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        agent = ACPAgent(NoopLLM(), settings(), store, NoopMCP())
        server = Path(__file__).with_name("mcp_echo_server.py")

        response = await agent.new_session(
            cwd=str(tmp_path),
            mcp_servers=[
                McpServerStdio(
                    name="echo",
                    command=sys.executable,
                    args=[str(server)],
                    env=[],
                )
            ],
        )
        state = agent._sessions[response.session_id]
        assert state.mcp_configs is not None
        manager = await agent._open_session_mcp(state.mcp_configs, state.roots)
        names = [tool["function"]["name"] for tool in manager.tools_for_llm()]
        assert "echo__echo" in names
        await manager.close()

    asyncio.run(scenario())


def test_acp_aclose_clears_sessions(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        agent = ACPAgent(NoopLLM(), settings(), store, NoopMCP())
        server = Path(__file__).with_name("mcp_echo_server.py")
        await agent.new_session(
            cwd=str(tmp_path),
            mcp_servers=[
                McpServerStdio(
                    name="echo",
                    command=sys.executable,
                    args=[str(server)],
                    env=[],
                )
            ],
        )

        await agent.aclose()
        assert agent._sessions == {}

    asyncio.run(scenario())


def test_acp_reload_replaces_session_configs(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        agent = ACPAgent(NoopLLM(), settings(), store, NoopMCP())
        server = Path(__file__).with_name("mcp_echo_server.py")
        servers = [
            McpServerStdio(
                name="echo",
                command=sys.executable,
                args=[str(server)],
                env=[],
            )
        ]

        response = await agent.new_session(cwd=str(tmp_path), mcp_servers=servers)
        old_state = agent._sessions[response.session_id]
        loaded = await agent.load_session(
            cwd=str(tmp_path), session_id=response.session_id, mcp_servers=servers
        )
        assert loaded is not None
        new_state = agent._sessions[response.session_id]
        assert new_state is not old_state
        assert new_state.mcp_configs is not None

        await agent.aclose()

    asyncio.run(scenario())


def test_acp_prompt_uses_global_mcp_across_tasks(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        server = Path(__file__).with_name("mcp_echo_server.py")
        global_mcp = MCPManager(
            McpConfig(
                servers={
                    "echo": McpServerConfig(
                        command=sys.executable,
                        args=[str(server)],
                        timeout=20,
                        requires_permission=False,
                    )
                }
            )
        )
        await global_mcp.connect()
        try:
            agent = ACPAgent(ScriptedLLM(), settings(), store, global_mcp)
            client = FakeClient()
            agent.on_connect(client)
            response = await agent.new_session(cwd=str(tmp_path))
            prompt_response = await asyncio.create_task(
                agent.prompt(response.session_id, [TextContentBlock(text="Скажи hello")])
            )
            assert prompt_response.stop_reason == "end_turn"
            stored = await store.get(response.session_id)
            assert stored is not None
            assert stored.history[-1]["content"] == "echo:hello"
        finally:
            await global_mcp.close()

    asyncio.run(scenario())


def test_acp_prompt_opens_and_closes_session_mcp(tmp_path):
    async def scenario():
        store = SessionStore(tmp_path / "sessions.db")
        await store.initialize()
        agent = ACPAgent(ScriptedLLM(), settings(), store, NoopMCP())
        client = FakeClient()
        agent.on_connect(client)
        server = Path(__file__).with_name("mcp_echo_server.py")

        response = await agent.new_session(
            cwd=str(tmp_path),
            mcp_servers=[
                McpServerStdio(
                    name="echo",
                    command=sys.executable,
                    args=[str(server)],
                    env=[],
                )
            ],
        )
        prompt_response = await agent.prompt(
            response.session_id, [TextContentBlock(text="Скажи hello")]
        )
        assert prompt_response.stop_reason == "end_turn"
        stored = await store.get(response.session_id)
        assert stored is not None
        assert stored.history[-1]["content"] == "echo:hello"
        assert any(
            getattr(update, "session_update", None) == "agent_message_chunk"
            for update in client.updates
        )

    asyncio.run(scenario())
