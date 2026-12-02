"""Tools-only MCP client built on the official Python SDK.

Supported MCP features:
- tools/list with pagination and notifications/tools/list_changed;
- tools/call with progress and cancellation;
- text, image, audio, resource, resource_link and structuredContent results;
- outputSchema validation (delegated to the official ClientSession);
- tool annotations and taskSupport;
- roots/list, logging notifications, sampling and elicitation callbacks;
- stdio, Streamable HTTP and SSE transports.

Resources, prompts and task-augmented tool calls are intentionally out of scope.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import mcp.types as types
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from pydantic import FileUrl

from . import __version__
from .config import McpConfig, McpServerConfig

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, float | None, str | None], Awaitable[None]]


@dataclass
class ToolInfo:
    server: str
    name: str
    namespaced: str
    description: str
    input_schema: dict[str, Any]
    title: str | None = None
    output_schema: dict[str, Any] | None = None
    annotations: dict[str, Any] = field(default_factory=dict)
    task_support: str | None = None
    requires_permission: bool = True


@dataclass
class ToolResult:
    ok: bool
    text: str
    error: str | None = None
    structured: dict[str, Any] | None = None
    content: list[dict[str, Any]] = field(default_factory=list)


class MCPBackend(Protocol):
    """Anything the FSM can use: MCPManager or MCPPool."""

    def tools_for_llm(self) -> list[dict[str, Any]]: ...

    def tool_info(self, namespaced: str) -> ToolInfo | None: ...

    def requires_permission(self, namespaced: str) -> bool: ...

    async def call_tool(
        self,
        namespaced: str,
        arguments: dict[str, Any],
        progress_callback: ProgressFn | None = None,
    ) -> ToolResult: ...

    @property
    def errors(self) -> list[str]: ...


def clean_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Keep only the parts most OpenAI-compatible servers accept."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    result = dict(schema)
    result.pop("$schema", None)
    result.pop("$id", None)
    result.setdefault("type", "object")
    if result.get("type") == "object":
        result.setdefault("properties", {})
    return result


def make_tool_name(server: str, tool: str) -> str:
    """Build an OpenAI-safe tool name: server__tool, max 64 chars."""
    raw = f"{server}__{tool}"
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if len(safe) > 64:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe[:55]}_{digest}"
    return safe


def _unique_tool_name(server: str, tool: str, occupied: set[str]) -> str:
    base = make_tool_name(server, tool)
    if base not in occupied:
        return base
    digest = hashlib.sha1(f"{server}__{tool}".encode()).hexdigest()[:8]
    candidate = f"{base[:55]}_{digest}"
    index = 1
    while candidate in occupied:
        candidate = f"{base[:52]}_{digest}_{index}"
        index += 1
    return candidate


class MCPManager:
    """Owns MCP sessions for the whole process or one prompt."""

    def __init__(
        self,
        config: McpConfig,
        *,
        max_result_chars: int = 8000,
        include_structured: bool = True,
        roots: list[Path] | None = None,
        sampling_callback: Any = None,
        elicitation_callback: Any = None,
        client_name: str = "mcp-acp-agent",
        client_version: str = __version__,
    ) -> None:
        self._config = config
        self._max_result_chars = max_result_chars
        self._include_structured = include_structured
        self._roots = [Path(root) for root in (roots or [Path.cwd()])]
        self._sampling_callback = sampling_callback
        self._elicitation_callback = elicitation_callback
        self._client_name = client_name
        self._client_version = client_version
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._server_configs: dict[str, McpServerConfig] = {}
        self._tools: dict[str, ToolInfo] = {}
        self._tool_refs: dict[str, tuple[str, str]] = {}
        self._timeouts: dict[str, float] = {}
        self._permission_tools: set[str] = set()
        self._refresh_locks: dict[str, asyncio.Lock] = {}
        self._errors: list[str] = []
        self._connected = False

    @property
    def errors(self) -> list[str]:
        return list(self._errors)

    async def __aenter__(self) -> MCPManager:
        await self.connect()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def connect(self) -> None:
        if self._connected:
            return
        self._connected = True
        self._errors.clear()
        if not self._config.servers:
            self._errors.append("MCP: серверы не заданы")
            log.warning("В конфигурации нет MCP-серверов: агент сможет ответить только NO_DATA")
            return

        for server_name, cfg in self._config.servers.items():
            if not cfg.enabled:
                continue
            try:
                await self._connect_server(server_name, cfg)
            except Exception as exc:
                self._errors.append(f"{server_name}: {exc}")
                log.exception("Не удалось подключить MCP-сервер %s", server_name)

    async def _connect_server(self, server_name: str, cfg: McpServerConfig) -> None:
        transport = cfg.transport
        if transport == "stdio":
            params = StdioServerParameters(
                command=cfg.command or "",
                args=cfg.args,
                env=cfg.env,
                cwd=cfg.cwd,
            )
            read, write = await self._stack.enter_async_context(stdio_client(params))
        elif transport == "sse":
            read, write = await self._stack.enter_async_context(
                sse_client(cfg.url or "", headers=cfg.headers, timeout=cfg.timeout)
            )
        else:
            read, write, _ = await self._stack.enter_async_context(
                streamablehttp_client(cfg.url or "", headers=cfg.headers, timeout=cfg.timeout)
            )

        session = await self._stack.enter_async_context(
            ClientSession(
                read,
                write,
                sampling_callback=self._sampling_callback,
                elicitation_callback=self._elicitation_callback or self._decline_elicitation,
                list_roots_callback=self._list_roots,
                logging_callback=self._on_logging,
                message_handler=lambda message: self._on_message(server_name, message),
                client_info=types.Implementation(
                    name=self._client_name, version=self._client_version
                ),
            )
        )
        await session.initialize()
        self._sessions[server_name] = session
        self._server_configs[server_name] = cfg
        self._refresh_locks[server_name] = asyncio.Lock()
        await self._load_tools(server_name, session, cfg)
        log.info("MCP-сервер %s: загружено инструментов", server_name)

    # --- callbacks --------------------------------------------------------

    async def _list_roots(self, _context: Any) -> types.ListRootsResult:
        roots = [
            types.Root(uri=FileUrl(path.resolve().as_uri()), name=path.name or str(path))
            for path in self._roots
        ]
        return types.ListRootsResult(roots=roots)

    async def _on_logging(self, params: types.LoggingMessageNotificationParams) -> None:
        level = {
            "debug": logging.DEBUG,
            "info": logging.INFO,
            "notice": logging.INFO,
            "warning": logging.WARNING,
            "error": logging.ERROR,
            "critical": logging.CRITICAL,
            "alert": logging.CRITICAL,
            "emergency": logging.CRITICAL,
        }.get(params.level, logging.INFO)
        log.log(level, "MCP log %s: %s", params.logger or "server", params.data)

    async def _decline_elicitation(self, _context: Any, _params: Any) -> types.ElicitResult:
        """A tools-only server may ask for input. Without a UI we decline explicitly."""
        log.warning("MCP elicitation declined: no interactive client handler")
        return types.ElicitResult(action="decline")

    async def _on_message(self, server_name: str, message: Any) -> None:
        if isinstance(message, Exception):
            log.error("MCP %s: транспортная ошибка: %s", server_name, message)
            return
        if isinstance(message, types.ServerNotification) and isinstance(
            message.root, types.ToolListChangedNotification
        ):
            log.info("MCP %s: notifications/tools/list_changed", server_name)
            await self._refresh_server(server_name)

    # --- tools ------------------------------------------------------------

    async def _load_tools(
        self, server_name: str, session: ClientSession, cfg: McpServerConfig
    ) -> None:
        tools = await self._collect_tools(server_name, session, cfg)
        self._apply_tools(server_name, tools, cfg)

    async def _refresh_server(self, server_name: str) -> None:
        session = self._sessions.get(server_name)
        cfg = self._server_configs.get(server_name)
        if session is None or cfg is None:
            return
        lock = self._refresh_locks.setdefault(server_name, asyncio.Lock())
        async with lock:
            try:
                tools = await self._collect_tools(server_name, session, cfg)
                self._apply_tools(server_name, tools, cfg)
            except Exception:
                log.exception("Не удалось обновить инструменты MCP-сервера %s", server_name)

    async def _collect_tools(
        self, server_name: str, session: ClientSession, cfg: McpServerConfig
    ) -> dict[str, ToolInfo]:
        occupied = {
            name for name, info in self._tools.items() if info.server != server_name
        }
        tools: dict[str, ToolInfo] = {}
        cursor: str | None = None
        while True:
            result = await session.list_tools(cursor=cursor)
            for tool in result.tools:
                if cfg.allowed_tools is not None and tool.name not in cfg.allowed_tools:
                    continue
                namespaced = _unique_tool_name(server_name, tool.name, occupied | set(tools))
                annotations = (
                    tool.annotations.model_dump(exclude_none=True)
                    if tool.annotations is not None
                    else {}
                )
                execution = getattr(tool, "execution", None)
                tools[namespaced] = ToolInfo(
                    server=server_name,
                    name=tool.name,
                    namespaced=namespaced,
                    title=tool.title,
                    description=tool.description or tool.name,
                    input_schema=clean_schema(tool.inputSchema),
                    output_schema=tool.outputSchema,
                    annotations=annotations,
                    task_support=getattr(execution, "taskSupport", None),
                    requires_permission=self._tool_requires_permission(cfg, tool),
                )
            cursor = getattr(result, "nextCursor", None)
            if not cursor:
                break
        return tools

    @staticmethod
    def _tool_requires_permission(cfg: McpServerConfig, _tool: Any) -> bool:
        # MCP annotations come from the server and are untrusted. Only an explicit
        # operator decision (requiresPermission: false) disables confirmation.
        return cfg.requires_permission is not False

    def _apply_tools(
        self, server_name: str, tools: dict[str, ToolInfo], cfg: McpServerConfig
    ) -> None:
        for name, info in list(self._tools.items()):
            if info.server == server_name:
                del self._tools[name]
                self._tool_refs.pop(name, None)
                self._timeouts.pop(name, None)
                self._permission_tools.discard(name)
        for namespaced, info in tools.items():
            self._tools[namespaced] = info
            self._tool_refs[namespaced] = (server_name, info.name)
            self._timeouts[namespaced] = cfg.timeout
            if info.requires_permission:
                self._permission_tools.add(namespaced)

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

    async def call_tool(
        self,
        namespaced: str,
        arguments: dict[str, Any],
        progress_callback: ProgressFn | None = None,
    ) -> ToolResult:
        ref = self._tool_refs.get(namespaced)
        if ref is None:
            return ToolResult(False, "", f"Неизвестный инструмент: {namespaced}")
        server_name, tool_name = ref
        session = self._sessions.get(server_name)
        info = self._tools.get(namespaced)
        if session is None or info is None:
            return ToolResult(False, "", f"MCP-сервер недоступен: {server_name}")
        if info.task_support == "required":
            return ToolResult(
                False,
                "",
                f"Инструмент {namespaced} требует task-augmented execution; "
                "tools-only клиент это не поддерживает",
            )

        timeout = self._timeouts.get(namespaced, 30.0)
        try:
            result = await asyncio.wait_for(
                session.call_tool(
                    tool_name,
                    arguments or {},
                    progress_callback=progress_callback,
                ),
                timeout=timeout,
            )
        except Exception as exc:
            log.exception("Ошибка вызова %s", namespaced)
            return ToolResult(False, "", f"{type(exc).__name__}: {exc}")

        return self._extract_result(result, info)

    def _extract_result(self, result: Any, info: ToolInfo) -> ToolResult:
        parts: list[str] = []
        content_items: list[dict[str, Any]] = []
        for item in result.content or []:
            kind = getattr(item, "type", None)
            if kind == "text":
                parts.append(item.text)
                content_items.append({"type": "text", "text": item.text})
            elif kind in ("image", "audio"):
                data = getattr(item, "data", "") or ""
                mime = getattr(item, "mimeType", "") or "application/octet-stream"
                parts.append(f"[{kind}: {mime}, {len(data)} base64 chars]")
                content_items.append({"type": kind, "mimeType": mime, "size": len(data)})
            elif kind == "resource_link":
                name = getattr(item, "name", "") or ""
                uri = str(getattr(item, "uri", ""))
                parts.append(f"[resource_link: {name} {uri}]")
                content_items.append({"type": "resource_link", "name": name, "uri": uri})
            elif kind == "resource":
                resource = getattr(item, "resource", None)
                text = getattr(resource, "text", None)
                if text is not None:
                    parts.append(str(text))
                    content_items.append({"type": "resource", "text": str(text)})
                else:
                    blob = getattr(resource, "blob", "") or ""
                    mime = getattr(resource, "mimeType", "") or "application/octet-stream"
                    parts.append(f"[blob: {mime}, {len(blob)} base64 chars]")
                    content_items.append({"type": "blob", "mimeType": mime, "size": len(blob)})
            else:
                parts.append(str(item))
                content_items.append({"type": "unknown", "value": str(item)})

        structured = getattr(result, "structuredContent", None)
        if structured:
            structured_json = json.dumps(
                structured, ensure_ascii=False, sort_keys=True
            )
            if self._include_structured and structured_json not in "\n".join(parts):
                parts.append(f"structured: {structured_json}")
            content_items.append({"type": "structured", "data": structured})

        text = "\n".join(parts).strip()
        if len(text) > self._max_result_chars:
            text = text[: self._max_result_chars] + "\n...[обрезано]"
        ok = not bool(result.isError)
        return ToolResult(
            ok=ok,
            text=text,
            error=None if ok else (text or "Ошибка инструмента"),
            structured=structured,
            content=content_items,
        )

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "server": info.server,
                "tool": info.name,
                "name": info.namespaced,
                "title": info.title,
                "annotations": info.annotations,
                "task_support": info.task_support,
                "requires_permission": info.requires_permission,
            }
            for info in self._tools.values()
        ]

    async def close(self) -> None:
        await self._stack.aclose()
        self._sessions.clear()
        self._server_configs.clear()
        self._tools.clear()
        self._tool_refs.clear()
        self._timeouts.clear()
        self._permission_tools.clear()
        self._refresh_locks.clear()
        self._errors.clear()
        self._connected = False


class MCPPool:
    """Combine the global config manager with per-prompt/session managers."""

    def __init__(self, managers: list[MCPBackend] | None = None) -> None:
        self._managers = [manager for manager in managers or [] if manager is not None]

    def add(self, manager: MCPBackend) -> None:
        self._managers.append(manager)

    @property
    def errors(self) -> list[str]:
        result: list[str] = []
        for manager in self._managers:
            result.extend(manager.errors)
        return result

    def tools_for_llm(self) -> list[dict[str, Any]]:
        seen: set[str] = set()
        result: list[dict[str, Any]] = []
        for manager in self._managers:
            for tool in manager.tools_for_llm():
                name = tool["function"]["name"]
                if name in seen:
                    log.warning("Инструмент %s уже предоставлен другим MCP-сервером", name)
                    continue
                seen.add(name)
                result.append(tool)
        return result

    def tool_info(self, namespaced: str) -> ToolInfo | None:
        for manager in self._managers:
            info = manager.tool_info(namespaced)
            if info is not None:
                return info
        return None

    def requires_permission(self, namespaced: str) -> bool:
        return any(manager.requires_permission(namespaced) for manager in self._managers)

    async def call_tool(
        self,
        namespaced: str,
        arguments: dict[str, Any],
        progress_callback: ProgressFn | None = None,
    ) -> ToolResult:
        for manager in self._managers:
            if manager.tool_info(namespaced) is not None:
                return await manager.call_tool(
                    namespaced, arguments, progress_callback=progress_callback
                )
        return ToolResult(False, "", f"Неизвестный инструмент: {namespaced}")

    def describe(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for manager in self._managers:
            describe = getattr(manager, "describe", None)
            if describe is not None:
                result.extend(describe())
        return result
