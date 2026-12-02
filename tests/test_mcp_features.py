import asyncio
import sys
from pathlib import Path

import mcp.types as types

from mcp_acp_agent.config import McpConfig, McpServerConfig, Settings
from mcp_acp_agent.llm import LLMClient, Reply
from mcp_acp_agent.mcp import MCPManager, ToolInfo


def _config(server: Path) -> McpConfig:
    return McpConfig(
        servers={
            "echo": McpServerConfig(
                command=sys.executable,
                args=[str(server)],
                timeout=20,
                requires_permission=False,
            )
        }
    )


def test_structured_content_progress_and_list_changed():
    server = Path(__file__).with_name("mcp_echo_server.py")

    async def scenario():
        async with MCPManager(_config(server), include_structured=True) as mcp:
            names = {tool["function"]["name"] for tool in mcp.tools_for_llm()}
            assert "echo__echo" in names
            assert "echo__dynamic_tool" not in names

            structured = await mcp.call_tool("echo__add", {"a": 1, "b": 2})
            assert structured.ok is True
            assert structured.structured == {"sum": 3}

            progress_events: list[tuple[float, float | None, str | None]] = []

            async def on_progress(progress, total, message):
                progress_events.append((progress, total, message))

            result = await mcp.call_tool("echo__progress", {}, on_progress)
            assert result.ok is True
            assert progress_events == [(1, 2, "half"), (2, 2, "done")]

            added = await mcp.call_tool("echo__add_dynamic", {})
            assert added.ok is True
            await mcp._on_message(
                "echo",
                types.ServerNotification(types.ToolListChangedNotification()),
            )
            names = {tool["function"]["name"] for tool in mcp.tools_for_llm()}
            assert "echo__dynamic_tool" in names

    asyncio.run(scenario())


def test_roots_callback(tmp_path):
    manager = MCPManager(McpConfig(), roots=[tmp_path])

    async def scenario():
        result = await manager._list_roots(None)
        assert len(result.roots) == 1
        assert result.roots[0].name == tmp_path.name
        assert str(result.roots[0].uri).startswith("file:")

    asyncio.run(scenario())


def test_elicitation_is_declined_without_client():
    manager = MCPManager(McpConfig())

    async def scenario():
        result = await manager._decline_elicitation(None, None)
        assert result.action == "decline"

    asyncio.run(scenario())


def test_all_content_types_are_preserved():
    manager = MCPManager(McpConfig())
    info = ToolInfo(
        server="srv",
        name="tool",
        namespaced="srv__tool",
        description="",
        input_schema={},
    )
    result = types.CallToolResult(
        content=[
            types.TextContent(type="text", text="hello"),
            types.ImageContent(type="image", data="aGVsbG8=", mimeType="image/png"),
            types.ResourceLink(type="resource_link", name="file", uri="file:///tmp/x"),
            types.EmbeddedResource(
                type="resource",
                resource=types.TextResourceContents(uri="file:///tmp/y", text="embedded"),
            ),
        ],
        structuredContent={"x": 1},
        isError=False,
    )
    normalized = manager._extract_result(result, info)
    assert normalized.ok is True
    assert "hello" in normalized.text
    assert "image/png" in normalized.text
    assert "embedded" in normalized.text
    assert normalized.structured == {"x": 1}
    assert {item["type"] for item in normalized.content} >= {
        "text",
        "image",
        "resource_link",
        "resource",
        "structured",
    }


def test_sampling_callback_uses_llm():
    settings = Settings(_env_file=None, llm_api_key="test")
    client = LLMClient(settings)

    async def fake_chat(messages, tools, **kwargs):
        assert messages[0]["role"] == "user"
        return Reply("sampled answer", [])

    client.chat = fake_chat  # type: ignore[method-assign]
    params = types.CreateMessageRequestParams(
        messages=[
            types.SamplingMessage(
                role="user", content=types.TextContent(type="text", text="hello")
            )
        ],
        maxTokens=128,
    )

    async def scenario():
        result = await client.sample_mcp(None, params)
        assert isinstance(result, types.CreateMessageResult)
        assert result.content.text == "sampled answer"
        assert result.model == settings.llm_model

    try:
        asyncio.run(scenario())
    finally:
        asyncio.run(client.aclose())
