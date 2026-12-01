"""The only custom logic: a bounded FSM around LLM tool calling.

SELECT -> EXECUTE -> OBSERVE -> SELECT ... -> GROUND -> ANSWER -> DONE
Any state may end in NO_DATA or ERROR.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from .config import Settings
from .llm import LLMClient, Reply, ToolCall
from .mcp import MCPManager, ToolResult
from .prompts import ANSWER_SYSTEM_PROMPT, SYSTEM_PROMPT, answer_user_prompt
from .state import (
    TERMINAL,
    AgentState,
    DoneEvent,
    EmitFn,
    ErrorEvent,
    NoDataEvent,
    Phase,
    PhaseEvent,
    RunResult,
    TextEvent,
    ToolCallRecord,
    ToolEndEvent,
    ToolStartEvent,
    _noop,
)

log = logging.getLogger(__name__)

PermissionFn = Callable[[ToolCallRecord], Awaitable[bool]]


class AgentRunner:
    """Runs one prompt turn; conversation history is supplied by the caller."""

    def __init__(self, llm: LLMClient, mcp: MCPManager, settings: Settings) -> None:
        self.llm = llm
        self.mcp = mcp
        self.settings = settings
        self.system_prompt = settings.agent_system_prompt or SYSTEM_PROMPT

    async def run(
        self,
        question: str,
        *,
        history: list[dict[str, Any]] | None = None,
        emit: EmitFn | None = None,
        permission: PermissionFn | None = None,
    ) -> RunResult:
        emit = emit or _noop
        user_message = {"role": "user", "content": question}
        trimmed = _safe_history(history)[-self.settings.agent_history_messages :]
        state = AgentState(
            question=question,
            history=trimmed,
            messages=[
                {"role": "system", "content": self.system_prompt},
                *trimmed,
                user_message,
            ],
        )

        try:
            while state.phase not in TERMINAL:
                await emit(PhaseEvent(state.phase))
                if state.phase is Phase.SELECT:
                    await self._select(state)
                elif state.phase is Phase.EXECUTE:
                    await self._execute(state, emit, permission)
                elif state.phase is Phase.OBSERVE:
                    self._observe(state)
                elif state.phase is Phase.GROUND:
                    self._ground(state)
                elif state.phase is Phase.ANSWER:
                    await self._answer(state, emit)
                else:
                    raise RuntimeError(f"Неизвестная фаза: {state.phase}")
        except Exception as exc:
            log.exception("Ошибка FSM")
            state.phase = Phase.ERROR
            state.error = f"{type(exc).__name__}: {exc}"
            await emit(ErrorEvent(state.error))

        return await self._result(state, user_message, emit)

    # --- states ----------------------------------------------------------

    async def _select(self, state: AgentState) -> None:
        tools = self.mcp.tools_for_llm()
        if not tools:
            state.phase = Phase.NO_DATA
            state.reason = "Нет доступных MCP-инструментов"
            return

        has_evidence = bool(state.evidence)
        tool_choice = "auto" if has_evidence else (
            "required" if self.settings.agent_require_tool_use else "auto"
        )
        reply = await self.llm.chat(state.messages, tools, tool_choice=tool_choice)
        state.messages.append(_assistant_message(reply))

        if reply.tool_calls:
            state.pending = [self._record_call(call) for call in reply.tool_calls]
            state.phase = Phase.EXECUTE
        elif has_evidence:
            state.draft = (reply.content or "").strip()
            state.phase = Phase.GROUND
        else:
            state.reason = "Модель не вызвала инструменты, а данных для ответа нет"
            state.phase = Phase.NO_DATA

    def _record_call(self, call: ToolCall) -> ToolCallRecord:
        info = self.mcp.tool_info(call.name)
        return ToolCallRecord(
            call_id=call.call_id,
            namespaced=call.name,
            server=info.server if info else "unknown",
            tool=info.name if info else call.name,
            arguments=call.arguments,
        )

    async def _execute(
        self, state: AgentState, emit: EmitFn, permission: PermissionFn | None
    ) -> None:
        records = state.pending

        async def run_one(record: ToolCallRecord) -> None:
            await emit(
                ToolStartEvent(
                    call_id=record.call_id,
                    server=record.server,
                    tool=record.tool,
                    arguments=record.arguments,
                )
            )
            needs_permission = (
                self.mcp.requires_permission(record.namespaced)
                or self.settings.agent_require_permission
            )
            allowed = True
            if needs_permission:
                allowed = await permission(record) if permission is not None else False

            if not allowed:
                record.result = ToolResult(False, "", "Доступ к инструменту отклонён")
            else:
                record.result = await self.mcp.call_tool(
                    record.namespaced, record.arguments
                )

            result = record.result
            await emit(
                ToolEndEvent(
                    call_id=record.call_id,
                    ok=result.ok,
                    output=result.text,
                    error=result.error,
                )
            )

        await asyncio.gather(*(run_one(record) for record in records))

        for record in records:
            result = record.result or ToolResult(False, "", "Нет результата")
            state.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": record.call_id,
                    "content": result.text or result.error or "Пустой результат",
                }
            )
        state.calls.extend(records)
        state.pending = []
        state.phase = Phase.OBSERVE

    def _observe(self, state: AgentState) -> None:
        state.step += 1
        state.phase = (
            Phase.GROUND
            if state.step >= self.settings.agent_max_steps
            else Phase.SELECT
        )

    def _ground(self, state: AgentState) -> None:
        if not state.evidence:
            state.phase = Phase.NO_DATA
            state.reason = "MCP-инструменты не вернули данных"
            return
        state.phase = Phase.ANSWER

    async def _answer(self, state: AgentState, emit: EmitFn) -> None:
        if state.draft:
            answer = state.draft
            for chunk in _chunks(answer):
                await emit(TextEvent(chunk))
        else:
            evidence = self._evidence_text(state)
            messages = [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                *state.history,
                {
                    "role": "user",
                    "content": answer_user_prompt(state.question, evidence),
                },
            ]
            parts: list[str] = []
            async for delta in self.llm.stream(messages):
                parts.append(delta)
                await emit(TextEvent(delta))
            answer = "".join(parts).strip()

        if not answer.strip():
            answer = "В предоставленных данных нет ответа."
            await emit(TextEvent(answer))
        state.final_answer = answer
        state.phase = Phase.DONE

    # --- helpers ---------------------------------------------------------

    def _evidence_text(self, state: AgentState) -> str:
        parts: list[str] = []
        for record in state.evidence:
            result = record.result
            parts.append(
                f"### {record.server}.{record.tool}\n"
                f"args: {json.dumps(record.arguments, ensure_ascii=False)}\n"
                f"{result.text if result else ''}"
            )
        text = "\n\n".join(parts)
        return text[: self.settings.agent_max_evidence_chars]

    async def _result(
        self, state: AgentState, user_message: dict[str, Any], emit: EmitFn
    ) -> RunResult:
        if state.phase is Phase.DONE:
            answer = state.final_answer or "В предоставленных данных нет ответа."
            event = DoneEvent(answer)
        elif state.phase is Phase.NO_DATA:
            answer = state.reason or "В предоставленных данных нет ответа."
            event = NoDataEvent(answer)
        elif state.phase is Phase.ERROR:
            answer = state.error or "Ошибка выполнения"
            event = ErrorEvent(answer)
        else:  # CANCELLED or unexpected
            answer = "Запрос отменён"
            event = NoDataEvent(answer)

        await emit(event)

        return RunResult(
            answer=answer,
            phase=state.phase,
            calls=state.calls,
            user_message=user_message,
            assistant_message={"role": "assistant", "content": answer},
        )


def _assistant_message(reply: Reply) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.content or ""}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in reply.tool_calls
        ]
    return message


def _chunks(text: str, size: int = 240) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [text]


def _safe_history(history: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Only user/assistant text may enter the model context; never system/tool."""
    result: list[dict[str, Any]] = []
    for message in history or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in ("user", "assistant") and isinstance(content, str) and content:
            result.append({"role": role, "content": content})
    return result
