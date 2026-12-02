"""FSM state, tool-call records and streaming events."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .mcp import ToolResult


class Phase(str, Enum):
    SELECT = "select"        # LLM chooses MCP tools or gives a draft answer
    EXECUTE = "execute"      # MCP tools are called in parallel
    OBSERVE = "observe"      # results are appended, decide whether to continue
    GROUND = "ground"        # deterministic evidence gate
    ANSWER = "answer"        # final answer, only from evidence
    VERIFY = "verify"        # strict check: every claim is supported by evidence
    DONE = "done"
    NO_DATA = "no_data"
    ERROR = "error"
    CANCELLED = "cancelled"


TERMINAL = {Phase.DONE, Phase.NO_DATA, Phase.ERROR, Phase.CANCELLED}


@dataclass
class ToolCallRecord:
    """One requested tool call and its result."""

    call_id: str
    namespaced: str
    server: str
    tool: str
    arguments: dict[str, Any]
    result: ToolResult | None = None


@dataclass
class AgentState:
    """Mutable state of one prompt turn."""

    question: str
    messages: list[dict[str, Any]]
    history: list[dict[str, Any]] = field(default_factory=list)
    prior_evidence: list[dict[str, Any]] = field(default_factory=list)
    phase: Phase = Phase.SELECT
    step: int = 0
    pending: list[ToolCallRecord] = field(default_factory=list)
    calls: list[ToolCallRecord] = field(default_factory=list)
    draft: str | None = None
    final_answer: str | None = None
    reason: str | None = None
    error: str | None = None
    verify_attempts: int = 0
    repair_feedback: str | None = None

    @property
    def evidence(self) -> list[ToolCallRecord]:
        """Only successful, non-empty tool results may be used in the answer."""
        return [c for c in self.calls if c.result and c.result.ok and c.result.text.strip()]

    @property
    def has_evidence(self) -> bool:
        """Current or previously saved evidence is enough to attempt an answer."""
        return bool(self.evidence or self.prior_evidence)


# --- Events (used by CLI and ACP adapter) ---------------------------------


@dataclass
class PhaseEvent:
    phase: Phase


@dataclass
class ToolStartEvent:
    call_id: str
    server: str
    tool: str
    arguments: dict[str, Any]
    title: str | None = None


@dataclass
class ToolProgressEvent:
    call_id: str
    progress: float
    total: float | None = None
    message: str | None = None


@dataclass
class ToolEndEvent:
    call_id: str
    ok: bool
    output: str
    error: str | None = None
    structured: dict[str, Any] | None = None
    content: list[dict[str, Any]] | None = None


@dataclass
class TextEvent:
    text: str


@dataclass
class DoneEvent:
    answer: str


@dataclass
class NoDataEvent:
    reason: str


@dataclass
class ErrorEvent:
    message: str


Event = (
    PhaseEvent
    | ToolStartEvent
    | ToolProgressEvent
    | ToolEndEvent
    | TextEvent
    | DoneEvent
    | NoDataEvent
    | ErrorEvent
)
EmitFn = Callable[[Event], Awaitable[None]]


@dataclass
class RunResult:
    """Result of one prompt turn."""

    answer: str
    phase: Phase
    calls: list[ToolCallRecord]
    evidence: list[dict[str, Any]]
    agent_version: str
    prompt_version: str
    user_message: dict[str, Any]
    assistant_message: dict[str, Any]


async def _noop(_: Event) -> None:
    return None
