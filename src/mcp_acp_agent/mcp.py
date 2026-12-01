"""Thin wrapper around the official MCP Python SDK.

Only three responsibilities:
- connect to servers from mcp.json,
- expose their tools in OpenAI function-calling format,
- call a tool and normalize the result.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from .config import McpConfig, McpServerConfig

log = logging.getLogger(__name__)


@dataclass
class ToolInfo:
    server: str
    name: str
    namespaced: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolResult:
    ok: bool
    text: str
    error: str | None = None


def make_tool_name(server: str, tool: str) -> str:
    """Build an OpenAI-safe tool name: server__tool, max 64 chars."""
    raw = f"{server}__{tool}"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if len(safe) > 64:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe[:55]}_{digest}"
    return safe


class MCPManager:
    """Owns MCP sessions for the whole process lifetime."""

    def __init__(self, config: McpConfig, *, max_result_chars: int = 8000) -> None:
        self._config = config
        self._max_result_chars = max_result_chars
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, ToolInfo] = {}
        self._tool_refs: dict[str, tuple[str, str]] = {}
        self._timeouts: dict[str, float] = {}
        self._permission_tools: set[str] = set()
        self._connected = False

    async def __aenter__(self) -> MCPManager:
        await self.connect()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._connected:
            return
        self._connected = True
        if not self._config.servers:
            log.warning("В mcp.json нет серверов: агент сможет ответить только NO_DATA")
            return

        for server_name, cfg in self._config.servers.items():
            if not cfg.enabled:
                continue
            try:
                await self._connect_server(server_name, cfg)
            except Exception:
                log.exception("Не удалось подключить MCP-сервер %s", server_name)

    async def _connect_server(self, server_name: str, cfg: McpServerConfig) -> None:
        if cfg.transport == "stdio":
            params = StdioServerParameters(
                command=cfg.command or "",
                args=cfg.args,
                env=cfg.env,
                cwd=cfg.cwd,
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        else:
            read, write, _ = await self._stack.enter_async_context(
                streamablehttp_client(cfg.url or "", headers=cfg.headers, timeout=cfg.timeout)
            )

        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        self._sessions[server_name] = session
        await self._load_tools(server_name, session, cfg)
        log.info("MCP-сервер %s: загружено инструментов", server_name)

    async def _load_tools(
        self, server_name: str, session: ClientSession, cfg: McpServerConfig
    ) -> None:
        cursor: str | None = None
        while True:
            result = await session.list_tools(cursor=cursor)
            for tool in result.tools:
                if cfg.allowed_tools and tool.name not in cfg.allowed_tools:
                    continue
                namespaced = make_tool_name(server_name, tool.name)
                if namespaced in self._tools:
                    log.warning("Коллизия имени инструмента %s — пропущен", namespaced)
                    continue
                self._tools[namespaced] = ToolInfo(
                    server=server_name,
                    name=tool.name,
                    namespaced=namespaced,
                    description=tool.description or tool.name,
                    input_schema=tool.inputSchema or {"type": "object", "properties": {}},
                )
                self._tool_refs[namespaced] = (server_name, tool.name)
                self._timeouts[namespaced] = cfg.timeout
                if cfg.requires_permission:
                    self._permission_tools.add(namespaced)
            cursor = getattr(result, "nextCursor", None)
            if not cursor:
                break

    # --- API for the FSM -------------------------------------------------

    def tools_for_llm(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": info.namespaced,
                    "description": info.description,
                    "parameters": info.input_schema,
                },
            }
            for info in self._tools.values()
        ]

    def tool_info(self, namespaced: str) -> ToolInfo | None:
        return self._tools.get(namespaced)

    def requires_permission(self, namespaced: str) -> bool:
        return namespaced in self._permission_tools

    async def call_tool(self, namespaced: str, arguments: dict[str, Any]) -> ToolResult:
        ref = self._tool_refs.get(namespaced)
        if ref is None:
            return ToolResult(False, "", f"Неизвестный инструмент: {namespaced}")
        server_name, tool_name = ref
        session = self._sessions.get(server_name)
        if session is None:
            return ToolResult(False, "", f"MCP-сервер недоступен: {server_name}")

        timeout = self._timeouts.get(namespaced, 30.0)
        try:
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments or {}), timeout=timeout
            )
        except Exception as exc:
            log.exception("Ошибка вызова %s", namespaced)
            return ToolResult(False, "", f"{type(exc).__name__}: {exc}")

        text = self._extract_content(result)
        ok = not bool(result.isError)
        if len(text) > self._max_result_chars:
            text = text[: self._max_result_chars] + "\n...[обрезано]"
        return ToolResult(ok, text, None if ok else (text or "Ошибка инструмента"))

    @staticmethod
    def _extract_content(result: Any) -> str:
        parts: list[str] = []
        for item in result.content or []:
            kind = getattr(item, "type", None)
            if kind == "text":
                parts.append(item.text)
            elif kind == "resource":
                resource = getattr(item, "resource", None)
                parts.append(str(getattr(resource, "text", resource)))
            elif kind in ("image", "audio"):
                parts.append(f"[{kind} пропущен]")
            elif kind == "resource_link":
                parts.append(f"[resource] {getattr(item, 'uri', '')}")
            else:
                parts.append(str(item))
        if getattr(result, "structuredContent", None):
            parts.append(json.dumps(result.structuredContent, ensure_ascii=False))
        return "\n".join(parts).strip()

    def describe(self) -> list[dict[str, str]]:
        return [
            {"server": info.server, "tool": info.name, "name": info.namespaced}
            for info in self._tools.values()
        ]

    async def close(self) -> None:
        await self._stack.aclose()
        self._sessions.clear()
        self._tools.clear()
        self._tool_refs.clear()
        self._connected = False
