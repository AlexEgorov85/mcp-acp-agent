import asyncio
import sys
from pathlib import Path

from mcp_acp_agent.config import McpConfig, McpServerConfig, Settings
from mcp_acp_agent.fsm import AgentRunner
from mcp_acp_agent.llm import Reply, ToolCall
from mcp_acp_agent.mcp import MCPManager, clean_schema
from mcp_acp_agent.state import Phase


class FakeLLM:
    def __init__(self):
        self.replies = [
            Reply(None, [ToolCall("c1", "echo__echo", {"text": "hello"}, '{"text":"hello"}')]),
            Reply("echo:hello", []),
            Reply("GROUNDED", []),
        ]

    async def chat(self, messages, tools, *, tool_choice="auto"):
        return self.replies.pop(0)


def test_real_mcp_stdio_server():
    server = Path(__file__).with_name("mcp_echo_server.py")
    config = McpConfig(
        servers={
            "echo": McpServerConfig(
                command=sys.executable,
                args=[str(server)],
                timeout=20,
                requires_permission=False,
            )
        }
    )

    async def scenario():
        async with MCPManager(config) as mcp:
            tools = mcp.tools_for_llm()
            names = [tool["function"]["name"] for tool in tools]
            assert "echo__echo" in names

            result = await mcp.call_tool("echo__echo", {"text": "hello"})
            assert result.ok is True
            # Text content and structuredContent are both preserved.
            assert "echo:hello" in result.text
            assert result.structured == {"result": "echo:hello"}

            runner = AgentRunner(
                FakeLLM(),
                mcp,
                Settings(_env_file=None, llm_api_key="test"),
            )
            answer = await runner.run("Скажи hello")
            assert answer.phase is Phase.DONE
            assert answer.answer == "echo:hello"
            assert answer.evidence[0]["tool"] == "echo.echo"

    asyncio.run(scenario())


def test_clean_schema_removes_unsupported_keys():
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "x",
        "type": "object",
    }
    cleaned = clean_schema(schema)
    assert "$schema" not in cleaned
    assert "$id" not in cleaned
    assert cleaned["properties"] == {}


def test_empty_allowed_tools_denies_everything():
    server = Path(__file__).with_name("mcp_echo_server.py")
    config = McpConfig(
        servers={
            "echo": McpServerConfig(
                command=sys.executable,
                args=[str(server)],
                timeout=20,
                allowed_tools=set(),
                requires_permission=False,
            )
        }
    )

    async def scenario():
        async with MCPManager(config) as mcp:
            assert mcp.tools_for_llm() == []

    asyncio.run(scenario())
