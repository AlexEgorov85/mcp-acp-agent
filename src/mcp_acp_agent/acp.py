"""ACP adapter: stdio JSON-RPC server for Zed and other ACP clients.

The adapter is only a translation layer:
ACP session/prompt -> AgentRunner.run -> ACP session/update notifications.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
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
from .config import Settings
from .fsm import AgentRunner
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
    ToolStartEvent,
)

log = logging.getLogger(__name__)


@dataclass
class _SessionState:
    session: Session
    task: asyncio.Task[Any] | None = None


class ACPAgent(Agent):
    """ACP agent implementation over the shared FSM runner."""

    def __init__(self, runner: AgentRunner, settings: Settings, store: SessionStore) -> None:
        self._runner = runner
        self._settings = settings
        self._store = store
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
            agent_info=Implementation(name="mcp-acp-agent", version=__version__),
        )

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        session = await self._store.create(cwd=cwd)
        self._sessions[session.session_id] = _SessionState(session)
        return NewSessionResponse(session_id=session.session_id)

    async def load_session(
        self, cwd: str, session_id: str, **kwargs: Any
    ) -> LoadSessionResponse | None:
        session = await self._store.get(session_id)
        if session is None:
            return None
        self._sessions[session_id] = _SessionState(session)
        # ACP expects the agent to replay the conversation to the client.
        for message in session.history:
            await self._replay(session_id, message)
        return LoadSessionResponse()

    async def resume_session(
        self, session_id: str, cwd: str, **kwargs: Any
    ) -> ResumeSessionResponse:
        session = await self._store.get(session_id)
        if session is None:
            raise ValueError(f"Сессия не найдена: {session_id}")
        self._sessions[session_id] = _SessionState(session)
        return ResumeSessionResponse()

    async def fork_session(
        self, session_id: str, cwd: str, **kwargs: Any
    ) -> ForkSessionResponse:
        child = await self._store.fork(session_id, cwd)
        if child is None:
            raise ValueError(f"Сессия не найдена: {session_id}")
        self._sessions[child.session_id] = _SessionState(child)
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
        if state and state.task and not state.task.done():
            state.task.cancel()
        return CloseSessionResponse()

    async def delete_session(self, session_id: str, **kwargs: Any) -> DeleteSessionResponse:
        state = self._sessions.pop(session_id, None)
        if state and state.task and not state.task.done():
            state.task.cancel()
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
        try:
            result = await self._runner.run(
                question,
                history=state.session.history,
                emit=lambda event: self._emit(session_id, event),
                permission=lambda record: self._permission(session_id, record),
            )
        except asyncio.CancelledError:
            return PromptResponse(stop_reason="cancelled")
        finally:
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

    # --- translation helpers --------------------------------------------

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
                    title=f"{event.server}.{event.tool}",
                    name=event.tool,
                    kind="other",
                    status="in_progress",
                    raw_input=event.arguments,
                ),
            )
        elif isinstance(event, ToolEndEvent):
            content = (
                [ContentToolCallContent(content=TextContentBlock(text=event.output[:4000]))]
                if event.output
                else None
            )
            await self._send(
                session_id,
                ToolCallProgress(
                    tool_call_id=event.call_id,
                    status="completed" if event.ok else "failed",
                    raw_output=event.output or event.error,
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
            # Text was already streamed by the FSM.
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


def _prompt_text(prompt: list[Any]) -> str:
    parts: list[str] = []
    for block in prompt:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


async def serve(runner: AgentRunner, settings: Settings, store: SessionStore) -> None:
    """Run ACP agent over stdio until the client closes the connection."""
    await run_agent(ACPAgent(runner, settings, store))
