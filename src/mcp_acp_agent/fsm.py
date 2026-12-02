"""The only custom logic: a bounded FSM around LLM tool calling.

SELECT -> EXECUTE -> OBSERVE -> SELECT ... -> GROUND -> ANSWER -> VERIFY -> DONE
Any state may end in NO_DATA or ERROR.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from . import __version__
from .config import Settings
from .llm import LLMClient, Reply, ToolCall
from .mcp import MCPBackend, ToolResult
from .prompts import load_prompt_library, prior_evidence_text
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
    ToolProgressEvent,
    ToolStartEvent,
    _noop,
)

log = logging.getLogger(__name__)

PermissionFn = Callable[[ToolCallRecord], Awaitable[bool]]


class AgentRunner:
    """Runs one prompt turn; conversation history is supplied by the caller."""

    def __init__(self, llm: LLMClient, mcp: MCPBackend, settings: Settings) -> None:
        self.llm = llm
        self.mcp = mcp
        self.settings = settings
        self.prompts = load_prompt_library(
            settings.agent_prompts_dir, settings.agent_prompts_version
        )
        self.system_prompt = settings.agent_system_prompt or self.prompts.system
        log.info(
            "Agent %s, prompts %s (%s)",
            __version__,
            self.prompts.version,
            self.prompts.root,
        )

    async def run(
        self,
        question: str,
        *,
        history: list[dict[str, Any]] | None = None,
        prior_evidence: list[dict[str, Any]] | None = None,
        emit: EmitFn | None = None,
        permission: PermissionFn | None = None,
    ) -> RunResult:
        emit = emit or _noop
        user_message = {"role": "user", "content": question}
        trimmed = _safe_history(history)[-self.settings.agent_history_messages :]
        prior = prior_evidence or []
        prior_text = prior_evidence_text(prior, self.settings.agent_evidence_chars)

        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if prior_text:
            messages.append(
                {
                    "role": "system",
                    "content": "Ранее подтверждённые данные (только контекст):\n" + prior_text,
                }
            )
        messages.extend(trimmed)
        messages.append(user_message)

        state = AgentState(
            question=question,
            history=trimmed,
            prior_evidence=prior,
            messages=messages,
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
                elif state.phase is Phase.VERIFY:
                    await self._verify(state, emit)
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
            if state.has_evidence:
                state.phase = Phase.GROUND
            else:
                state.phase = Phase.NO_DATA
                state.reason = self._no_tools_reason()
            return

        has_evidence = state.has_evidence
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

    def _no_tools_reason(self) -> str:
        reason = "Нет доступных MCP-инструментов"
        errors = self.mcp.errors
        if errors:
            reason += ". Ошибки MCP: " + "; ".join(errors)
        return reason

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
            info = self.mcp.tool_info(record.namespaced)
            await emit(
                ToolStartEvent(
                    call_id=record.call_id,
                    server=record.server,
                    tool=record.tool,
                    arguments=record.arguments,
                    title=info.title if info else None,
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
                async def on_progress(
                    progress: float, total: float | None, message: str | None
                ) -> None:
                    await emit(
                        ToolProgressEvent(
                            call_id=record.call_id,
                            progress=progress,
                            total=total,
                            message=message,
                        )
                    )

                record.result = await self.mcp.call_tool(
                    record.namespaced,
                    record.arguments,
                    progress_callback=on_progress,
                )

            result = record.result
            await emit(
                ToolEndEvent(
                    call_id=record.call_id,
                    ok=result.ok,
                    output=result.text,
                    error=result.error,
                    structured=result.structured,
                    content=result.content,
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
        if not state.has_evidence:
            state.phase = Phase.NO_DATA
            state.reason = "MCP-инструменты не вернули данных"
            return
        state.phase = Phase.ANSWER

    async def _answer(self, state: AgentState, emit: EmitFn) -> None:
        evidence = self._evidence_text(state)
        prior = prior_evidence_text(state.prior_evidence, self.settings.agent_evidence_chars)

        if state.draft:
            answer = state.draft
        else:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.prompts.answer_system}
            ]
            if state.repair_feedback:
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Предыдущая попытка ответа содержала неподтверждённые утверждения. "
                            f"Исправь: {state.repair_feedback}"
                        ),
                    }
                )
            messages.extend(state.history)
            messages.append(
                {
                    "role": "user",
                    "content": self.prompts.answer_user_prompt(
                        state.question, evidence, prior
                    ),
                }
            )
            reply = await self.llm.chat(messages, [])
            answer = (reply.content or "").strip()

        if not answer:
            answer = "В предоставленных данных нет ответа."
        state.final_answer = answer

        if self.settings.agent_verify_answers:
            state.phase = Phase.VERIFY
        else:
            await self._emit_answer(answer, state, emit)

    async def _verify(self, state: AgentState, emit: EmitFn) -> None:
        answer = state.final_answer or ""
        evidence = self._evidence_text(state)
        prior = prior_evidence_text(state.prior_evidence, self.settings.agent_evidence_chars)
        messages = [
            {"role": "system", "content": self.prompts.verify_system},
            {
                "role": "user",
                "content": self.prompts.verify_user_prompt(
                    state.question, evidence, answer, prior
                ),
            },
        ]
        reply = await self.llm.chat(messages, [])
        verdict = (reply.content or "").strip()
        normalized = verdict.strip("`").strip().upper()

        if normalized == "GROUNDED":
            await self._emit_answer(answer, state, emit)
            return

        if normalized.startswith("NOT_GROUNDED"):
            feedback = verdict.split(":", 1)[-1].strip() or verdict
        else:
            feedback = f"Проверяющий не дал однозначного вердикта: {verdict[:300]}"

        if state.verify_attempts < self.settings.agent_verify_max_retries:
            state.verify_attempts += 1
            state.repair_feedback = feedback
            state.draft = None
            state.phase = Phase.ANSWER
            return

        state.phase = Phase.NO_DATA
        state.reason = f"Ответ не подтверждён данными: {feedback}"

    async def _emit_answer(self, answer: str, state: AgentState, emit: EmitFn) -> None:
        for chunk in _chunks(answer):
            await emit(TextEvent(chunk))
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

    def _evidence_items(self, state: AgentState) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for record in state.evidence:
            result = record.result
            text = result.text if result else ""
            if len(text) > self.settings.agent_evidence_chars:
                text = text[: self.settings.agent_evidence_chars] + "…"
            items.append(
                {
                    "tool": f"{record.server}.{record.tool}",
                    "arguments": record.arguments,
                    "result": text,
                }
            )
        return items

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
            evidence=self._evidence_items(state),
            agent_version=__version__,
            prompt_version=self.prompts.version,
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
