import asyncio
import sys
from pathlib import Path

from acp.schema import HttpMcpServer, McpServerStdio

from mcp_acp_agent.acp import ACPAgent, _acp_servers_to_configs
from mcp_acp_agent.config import Settings
from mcp_acp_agent.mcp import ToolResult
from mcp_acp_agent.sessions import SessionStore


class NoopLLM:
    async def chat(self, messages, tools, *, tool_choice="auto"):
        raise AssertionError("LLM must not be called in this test")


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
    ]

    configs = _acp_servers_to_configs(servers, cwd="/workspace")

    assert configs["echo"].command == "python"
    assert configs["echo"].args == ["server.py"]
    assert configs["echo"].cwd == "/workspace"
    assert configs["corp"].url == "https://mcp.example.com/mcp"
    assert configs["corp"].transport == "http"


def test_acp_new_session_connects_session_mcp_server(tmp_path):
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
        assert state.mcp is not None
        names = [tool["function"]["name"] for tool in state.mcp.tools_for_llm()]
        assert "echo__echo" in names

        await agent.close_session(response.session_id)
        assert state.mcp is None

    asyncio.run(scenario())
