"""CLI: one-shot question, session continuation, tool listing, ACP server."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .acp import serve
from .config import Settings, default_config_path, load_app_config
from .fsm import AgentRunner
from .llm import LLMClient
from .mcp import MCPManager
from .prompts import load_prompt_library
from .sessions import Session, SessionStore
from .state import (
    DoneEvent,
    ErrorEvent,
    Event,
    NoDataEvent,
    PhaseEvent,
    TextEvent,
    ToolEndEvent,
    ToolProgressEvent,
    ToolStartEvent,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-acp-agent",
        description="Универсальный агент: OpenAI-совместимый LLM + MCP + ACP",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument("question", nargs="*", help="Вопрос агенту")
    parser.add_argument("--acp", action="store_true", help="Запустить ACP-сервер (stdio)")
    parser.add_argument("--list-tools", action="store_true", help="Показать MCP-инструменты")
    parser.add_argument("--list-sessions", action="store_true", help="Показать сохранённые сессии")
    parser.add_argument("--session", help="Продолжить существующую сессию по ID")
    parser.add_argument(
        "--history",
        type=Path,
        help="JSON-файл с предыдущим диалогом: [{\"role\":\"user\",\"content\":\"...\"}]",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path(),
        help="Путь к config.json",
    )
    parser.add_argument("--model", help="Переопределить LLM_MODEL")
    parser.add_argument("--base-url", help="Переопределить LLM_BASE_URL")
    parser.add_argument("--verbose", action="store_true", help="Показывать фазы FSM")
    parser.add_argument("--quiet", action="store_true", help="Не печатать события инструментов")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        return asyncio.run(_run(args, parser))
    except KeyboardInterrupt:
        return 130


async def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    settings, mcp_config = load_app_config(args.config)
    overrides: dict[str, Any] = {}
    if args.model:
        overrides["llm_model"] = args.model
    if args.base_url:
        overrides["llm_base_url"] = args.base_url
    if overrides:
        settings = settings.model_copy(update=overrides)

    logging.getLogger().setLevel(settings.log_level.upper())
    prompts = load_prompt_library(settings.agent_prompts_dir)
    print(
        f"Agent v{__version__} | prompts {prompts.version}",
        file=sys.stderr,
    )

    store = SessionStore(settings.session_db)
    await store.initialize()

    if args.list_sessions:
        for session in await store.list():
            print(f"{session.session_id}  {session.updated_at}  {session.title or ''}")
        return 0

    llm = LLMClient(settings)
    try:
        async with MCPManager(
            mcp_config,
            max_result_chars=settings.agent_max_tool_result_chars,
            include_structured=settings.agent_include_structured_content,
            roots=_settings_roots(settings),
            sampling_callback=llm.sample_mcp,
        ) as mcp:
            if args.list_tools:
                tools = mcp.describe()
                if not tools:
                    print("MCP-инструменты не найдены.", file=sys.stderr)
                for tool in tools:
                    print(f"{tool['name']}  ({tool['server']}.{tool['tool']})")
                for error in mcp.errors:
                    print(f"MCP: {error}", file=sys.stderr)
                return 0

            runner = AgentRunner(llm, mcp, settings)

            if args.acp:
                await serve(llm, settings, store, mcp)
                return 0

            question = " ".join(args.question).strip()
            if not question:
                parser.error("Нужен вопрос или флаг --acp/--list-tools/--list-sessions")

            session = await _get_session(args, store)
            emit = None if args.quiet else _make_emitter(args.verbose)
            result = await runner.run(
                question,
                history=session.history,
                prior_evidence=session.evidence,
                emit=emit,
                permission=_ask_permission,
            )
            _remember(session, result, settings)
            await store.save(session)
            if emit is None:
                print(result.answer)
            else:
                print()
            print(f"\n[session: {session.session_id}]", file=sys.stderr)
            return 0 if result.phase.value != "error" else 1
    finally:
        await llm.aclose()


def _settings_roots(settings: Settings) -> list[Path]:
    if not settings.mcp_roots:
        return [Path.cwd()]
    return [Path(part.strip()) for part in settings.mcp_roots.split(",") if part.strip()]


async def _get_session(args: argparse.Namespace, store: SessionStore) -> Session:
    if args.session:
        session = await store.get(args.session)
        if session is None:
            raise SystemExit(f"Сессия не найдена: {args.session}")
        return session

    session = await store.create(cwd=os.getcwd())
    print(f"[new session: {session.session_id}]", file=sys.stderr)
    if args.history:
        history = json.loads(args.history.read_text(encoding="utf-8"))
        if not isinstance(history, list):
            raise SystemExit("--history должен содержать JSON-массив сообщений")
        session.history = history
    return session


def _remember(session: Session, result: Any, settings: Settings) -> None:
    session.history.append(result.user_message)
    session.history.append(result.assistant_message)
    session.trim(settings.agent_history_messages)
    session.evidence.extend(result.evidence)
    session.trim_evidence(settings.agent_evidence_turns, settings.agent_evidence_chars)
    if not session.title:
        session.title = result.user_message["content"][:80]


async def _ask_permission(record: Any) -> bool:
    prompt = (
        f"Разрешить вызов {record.server}.{record.tool} "
        f"с аргументами {record.arguments}? [y/N] "
    )
    try:
        answer = await asyncio.to_thread(input, prompt)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes", "д", "да")


def _make_emitter(verbose: bool):
    async def emit(event: Event) -> None:
        if isinstance(event, PhaseEvent):
            if verbose:
                print(f"[{event.phase.value}]", file=sys.stderr)
        elif isinstance(event, ToolStartEvent):
            print(f"→ {event.server}.{event.tool}", file=sys.stderr)
        elif isinstance(event, ToolProgressEvent):
            total = f"/{event.total}" if event.total is not None else ""
            print(
                f"  progress {event.progress}{total} {event.message or ''}",
                file=sys.stderr,
            )
        elif isinstance(event, ToolEndEvent):
            status = "ok" if event.ok else "error"
            print(f"← {event.tool} ({status})", file=sys.stderr)
        elif isinstance(event, TextEvent):
            print(event.text, end="", flush=True)
        elif isinstance(event, NoDataEvent):
            print(event.reason)
        elif isinstance(event, ErrorEvent):
            print(f"Ошибка: {event.message}")
        elif isinstance(event, DoneEvent):
            return

    return emit
