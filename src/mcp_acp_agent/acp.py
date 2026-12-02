"""ACP adapter: stdio JSON-RPC server for Zed and other ACP clients.

The adapter is only a translation layer:
ACP session/prompt -> AgentRunner.run -> ACP session/update notifications.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, Agent, run_agent
from acp.interfaces import Client
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AllowedOutcome,
    CloseSessionResponse,
    ContentToolCallContent,
    DeleteSessionResponse,
    ForkSessionResponse,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionDeleteCapabilities,
    SessionForkCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SessionResumeCapabilities,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)

from . import __version__
from .config import McpConfig, McpServerConfig, Settings
from .fsm import AgentRunner
from .llm import LLMClient
from .mcp import MCPBackend, MCPManager, MCPPool
from .prompts import load_prompt_library
from .sessions import Session, SessionStore
from .state import (
    DoneEvent,
    ErrorEvent,
    Event,
    NoDataEvent,
    PhaseEvent,
    RunResult,
    TextEvent,
    ToolEndEvent,
    ToolProgressEvent,
    ToolStartEvent,
)

log = logging.getLogger(__name__)


@dataclass
class _SessionState:
    session: Session
    task: asyncio.Task[Any] | None = None
    mcp_configs: dict[str, McpServerConfig] | None = None
    roots: list[Path] = field(default_factory=list)


class ACPAgent(Agent):
    """ACP agent implementation over the shared FSM runner."""

    def __init__(
        self,
        llm: LLMClient,
        settings: Settings,
        store: SessionStore,
        global_mcp: MCPBackend,
    ) -> None:
        self._llm = llm
        self._settings = settings
        self._store = store
        self._prompts = load_prompt_library(settings.agent_prompts_dir)
        self._global_mcp = (
            global_mcp if isinstance(global_mcp, MCPPool) else MCPPool([global_mcp])
        )
        self._conn: Client | None = None
        self._sessions: dict[str, _SessionState] = {}

    def on_connect(self, conn: Client) -> None:
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Any = None,
        client_info: Any = None,
        **kwargs: Any,
    ) -> InitializeResponse:
        capabilities = AgentCapabilities(
            load_session=True,
            session_capabilities=SessionCapabilities(
                list=SessionListCapabilities(),
                delete=SessionDeleteCapabilities(),
                fork=SessionForkCapabilities(),
                resume=SessionResumeCapabilities(),
                close=SessionCloseCapabilities(),
            ),
        )
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=capabilities,
            agent_info=Implementation(
                name="mcp-acp-agent",
                title=f"prompts {self._prompts.version}",
                version=__version__,
            ),
        )

    async def new_session(
        self,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        session = await self._store.create(cwd=cwd)
        state = _SessionState(
            session,
            mcp_configs=self._session_configs(mcp_servers, cwd),
            roots=self._session_roots(cwd, additional_directories),
        )
        await self._put_session(session.session_id, state)
        return NewSessionResponse(session_id=session.session_id)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> LoadSessionResponse | None:
        session = await self._store.get(session_id)
        if session is None:
            return None
        await self._drop_session(session_id)
        state = _SessionState(
            session,
            mcp_configs=self._session_configs(mcp_servers, cwd),
            roots=self._session_roots(cwd, additional_directories),
        )
        await self._put_session(session_id, state)
        # ACP expects the agent to replay the conversation to the client.
        for message in session.history:
            await self._replay(session_id, message)
        return LoadSessionResponse()

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> ResumeSessionResponse:
        session = await self._store.get(session_id)
        if session is None:
            raise ValueError(f"Сессия не найдена: {session_id}")
        await self._drop_session(session_id)
        state = _SessionState(
            session,
            mcp_configs=self._session_configs(mcp_servers, cwd),
            roots=self._session_roots(cwd, additional_directories),
        )
        await self._put_session(session_id, state)
        return ResumeSessionResponse()

    async def fork_session(
        self,
        session_id: str,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        additional_directories: list[str] | None = None,
        **kwargs: Any,
    ) -> ForkSessionResponse:
        child = await self._store.fork(session_id, cwd)
        if child is None:
            raise ValueError(f"Сессия не найдена: {session_id}")
        state = _SessionState(
            child,
            mcp_configs=self._session_configs(mcp_servers, cwd),
            roots=self._session_roots(cwd, additional_directories),
        )
        await self._put_session(child.session_id, state)
        return ForkSessionResponse(session_id=child.session_id)

    async def list_sessions(
        self, cwd: str | None = None, **kwargs: Any
    ) -> ListSessionsResponse:
        sessions = await self._store.list(cwd)
        return ListSessionsResponse(
            sessions=[
                SessionInfo(
                    session_id=session.session_id,
                    cwd=session.cwd,
                    title=session.title,
                    updated_at=session.updated_at,
                )
                for session in sessions
            ]
        )

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        state = self._sessions.pop(session_id, None)
        await self._stop_session(state)
        return CloseSessionResponse()

    async def delete_session(self, session_id: str, **kwargs: Any) -> DeleteSessionResponse:
        state = self._sessions.pop(session_id, None)
        await self._stop_session(state)
        await self._store.delete(session_id)
        return DeleteSessionResponse()

    async def prompt(
        self, session_id: str, prompt: list[Any], **kwargs: Any
    ) -> PromptResponse:
        state = self._sessions.get(session_id)
        if state is None:
            state = await self._restore(session_id)
        if state is None:
            await self._send_text(session_id, "Сессия не найдена. Создайте новую сессию.")
            return PromptResponse(stop_reason="refusal")

        question = _prompt_text(prompt)
        if not question:
            return PromptResponse(stop_reason="end_turn")

        task = asyncio.current_task()
        state.task = task
        session_mcp: MCPManager | None = None
        try:
            if state.mcp_configs:
                session_mcp = await self._open_session_mcp(state.mcp_configs, state.roots)
            managers: list[MCPBackend] = [self._global_mcp]
            if session_mcp is not None:
                managers.append(session_mcp)
            runner = AgentRunner(self._llm, MCPPool(managers), self._settings)
            result = await runner.run(
                question,
                history=state.session.history,
                prior_evidence=state.session.evidence,
                emit=lambda event: self._emit(session_id, event),
                permission=lambda record: self._permission(session_id, record),
            )
        except asyncio.CancelledError:
            return PromptResponse(stop_reason="cancelled")
        except Exception as exc:
            await self._send_text(session_id, f"Ошибка MCP: {exc}")
            return PromptResponse(stop_reason="refusal")
        finally:
            if session_mcp is not None:
                await session_mcp.close()
            state.task = None

        self._remember(state.session, result)
        await self._store.save(state.session)
        return PromptResponse(
            stop_reason="refusal" if result.phase.value == "error" else "end_turn"
        )

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        state = self._sessions.get(session_id)
        if state and state.task and not state.task.done():
            state.task.cancel()

    async def aclose(self) -> None:
        """Close all per-session MCP managers when the ACP process exits."""
        for state in list(self._sessions.values()):
            await self._stop_session(state)
        self._sessions.clear()

    # --- session helpers ------------------------------------------------

    def _session_configs(
        self, mcp_servers: list[Any] | None, cwd: str
    ) -> dict[str, McpServerConfig] | None:
        configs = _acp_servers_to_configs(mcp_servers, cwd)
        if mcp_servers and not configs:
            raise ValueError("ACP MCP servers: ни один сервер не поддерживается")
        return configs or None

    @staticmethod
    def _session_roots(
        cwd: str, additional_directories: list[str] | None
    ) -> list[Path]:
        roots = [Path(cwd)]
        roots.extend(Path(path) for path in (additional_directories or []))
        result: list[Path] = []
        seen: set[str] = set()
        for root in roots:
            key = str(root.resolve())
            if key not in seen:
                seen.add(key)
                result.append(root)
        return result

    async def _open_session_mcp(
        self, configs: dict[str, McpServerConfig], roots: list[Path]
    ) -> MCPManager:
        manager = MCPManager(
            McpConfig(servers=configs),
            max_result_chars=self._settings.agent_max_tool_result_chars,
            include_structured=self._settings.agent_include_structured_content,
            roots=roots,
            sampling_callback=getattr(self._llm, "sample_mcp", None),
        )
        await manager.connect()
        if not manager.tools_for_llm():
            errors = "; ".join(manager.errors) or "серверы не вернули инструментов"
            await manager.close()
            raise ValueError(f"Не удалось подключить MCP-серверы из ACP: {errors}")
        return manager

    async def _stop_session(self, state: _SessionState | None) -> None:
        if state is None:
            return
        if state.task and not state.task.done():
            state.task.cancel()

    async def _put_session(self, session_id: str, state: _SessionState) -> None:
        old = self._sessions.get(session_id)
        if old is not None and old is not state:
            await self._stop_session(old)
        self._sessions[session_id] = state

    async def _drop_session(self, session_id: str) -> None:
        old = self._sessions.pop(session_id, None)
        if old is not None:
            await self._stop_session(old)

    async def _restore(self, session_id: str) -> _SessionState | None:
        session = await self._store.get(session_id)
        if session is None:
            return None
        state = _SessionState(session)
        self._sessions[session_id] = state
        return state

    def _remember(self, session: Session, result: RunResult) -> None:
        session.history.append(result.user_message)
        session.history.append(result.assistant_message)
        session.trim(self._settings.agent_history_messages)
        session.evidence.extend(result.evidence)
        session.trim_evidence(
            self._settings.agent_evidence_turns,
            self._settings.agent_evidence_chars,
        )
        if not session.title:
            session.title = result.user_message["content"][:80]

    async def _replay(self, session_id: str, message: dict[str, Any]) -> None:
        role = message.get("role")
        text = str(message.get("content") or "")
        if not text:
            return
        if role == "user":
            await self._send(session_id, UserMessageChunk(content=TextContentBlock(text=text)))
        elif role == "assistant":
            await self._send(session_id, AgentMessageChunk(content=TextContentBlock(text=text)))

    async def _emit(self, session_id: str, event: Event) -> None:
        if isinstance(event, PhaseEvent):
            return
        if isinstance(event, ToolStartEvent):
            await self._send(
                session_id,
                ToolCallStart(
                    tool_call_id=event.call_id,
                    title=event.title or f"{event.server}.{event.tool}",
                    name=event.tool,
                    kind="other",
                    status="in_progress",
                    raw_input=event.arguments,
                ),
            )
        elif isinstance(event, ToolProgressEvent):
            message = event.message or f"{event.progress}/{event.total or '?'}"
            await self._send(
                session_id,
                ToolCallProgress(
                    tool_call_id=event.call_id,
                    status="in_progress",
                    content=[
                        ContentToolCallContent(
                            content=TextContentBlock(text=message[:4000])
                        )
                    ],
                    raw_output={
                        "progress": event.progress,
                        "total": event.total,
                        "message": event.message,
                    },
                ),
            )
        elif isinstance(event, ToolEndEvent):
            content = (
                [ContentToolCallContent(content=TextContentBlock(text=event.output[:4000]))]
                if event.output
                else None
            )
            raw_output: Any = event.output or event.error
            if event.structured is not None:
                raw_output = {"text": raw_output, "structured": event.structured}
            await self._send(
                session_id,
                ToolCallProgress(
                    tool_call_id=event.call_id,
                    status="completed" if event.ok else "failed",
                    raw_output=raw_output,
                    content=content,
                ),
            )
        elif isinstance(event, TextEvent):
            await self._send_text(session_id, event.text)
        elif isinstance(event, NoDataEvent):
            await self._send_text(session_id, event.reason)
        elif isinstance(event, ErrorEvent):
            await self._send_text(session_id, f"Ошибка: {event.message}")
        elif isinstance(event, DoneEvent):
            # Text was already emitted in chunks before DONE.
            return

    async def _send_text(self, session_id: str, text: str) -> None:
        if text:
            await self._send(session_id, AgentMessageChunk(content=TextContentBlock(text=text)))

    async def _send(self, session_id: str, update: Any) -> None:
        if self._conn is not None:
            await self._conn.session_update(session_id=session_id, update=update)

    async def _permission(self, session_id: str, record: Any) -> bool:
        if self._conn is None:
            return False
        response = await self._conn.request_permission(
            session_id=session_id,
            tool_call=ToolCallUpdate(
                tool_call_id=record.call_id,
                title=f"{record.server}.{record.tool}",
                name=record.tool,
                kind="other",
                status="pending",
                raw_input=record.arguments,
            ),
            options=[
                PermissionOption(option_id="allow", name="Разрешить", kind="allow_once"),
                PermissionOption(option_id="reject", name="Отклонить", kind="reject_once"),
            ],
        )
        return (
            isinstance(response.outcome, AllowedOutcome)
            and response.outcome.option_id == "allow"
        )


def _acp_servers_to_configs(
    mcp_servers: list[Any] | None, cwd: str
) -> dict[str, McpServerConfig]:
    """Convert ACP session MCP servers into the same config used by config.json."""
    result: dict[str, McpServerConfig] = {}
    for index, server in enumerate(mcp_servers or []):
        name = str(getattr(server, "name", None) or f"acp_{index}")
        command = getattr(server, "command", None)
        url = getattr(server, "url", None)
        if command:
            env = {
                str(item.name): str(getattr(item, "value", ""))
                for item in (getattr(server, "env", None) or [])
            }
            result[name] = McpServerConfig(
                command=str(command),
                args=[str(arg) for arg in (getattr(server, "args", None) or [])],
                env=env or None,
                cwd=cwd,
            )
        elif url:
            headers = {
                str(item.name): str(getattr(item, "value", ""))
                for item in (getattr(server, "headers", None) or [])
            }
            transport_type = "sse" if getattr(server, "type", None) == "sse" else "http"
            result[name] = McpServerConfig(
                url=str(url),
                headers=headers or None,
                transport_type=transport_type,
            )
        else:
            log.warning(
                "ACP MCP server %s (%s) не поддерживается",
                name,
                type(server).__name__,
            )
    return result


def _prompt_text(prompt: list[Any]) -> str:
    parts: list[str] = []
    for block in prompt:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


async def serve(
    llm: LLMClient,
    settings: Settings,
    store: SessionStore,
    global_mcp: MCPBackend,
) -> None:
    """Run ACP agent over stdio until the client closes the connection."""
    agent = ACPAgent(llm, settings, store, global_mcp)
    try:
        await run_agent(agent)
    finally:
        await agent.aclose()
