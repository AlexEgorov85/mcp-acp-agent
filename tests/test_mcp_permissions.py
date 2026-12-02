from types import SimpleNamespace

from mcp_acp_agent.config import McpServerConfig
from mcp_acp_agent.mcp import MCPManager


def test_default_permission_ignores_untrusted_readonly_hint():
    tool = SimpleNamespace(annotations=SimpleNamespace(readOnlyHint=True))
    assert MCPManager._tool_requires_permission(McpServerConfig(), tool) is True
    assert (
        MCPManager._tool_requires_permission(
            McpServerConfig(requires_permission=True), tool
        )
        is True
    )
    assert (
        MCPManager._tool_requires_permission(
            McpServerConfig(requires_permission=False), tool
        )
        is False
    )


def test_transport_aliases():
    assert McpServerConfig(command="python").transport == "stdio"
    assert McpServerConfig(url="http://x").transport == "http"
    assert McpServerConfig(url="http://x", transport="sse").transport == "sse"
    assert (
        McpServerConfig(url="http://x", transport="streamable_http").transport
        == "http"
    )
