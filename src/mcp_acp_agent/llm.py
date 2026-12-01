"""Thin OpenAI-compatible client: tool calling + plain text streaming."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from .config import Settings


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass
class Reply:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LLMClient:
    """One client for OpenAI, OpenRouter, vLLM, Ollama, LM Studio, etc."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed",
            timeout=settings.llm_timeout,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        tool_choice: str = "auto",
    ) -> Reply:
        kwargs: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": self._settings.llm_temperature,
            "max_tokens": self._settings.llm_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        try:
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if tools and tool_choice == "required" and status in (400, 404, 422):
                # Some OpenAI-compatible servers do not support tool_choice="required".
                kwargs["tool_choice"] = "auto"
                response = await self._client.chat.completions.create(**kwargs)
            else:
                raise

        message = response.choices[0].message
        calls: list[ToolCall] = []
        for index, call in enumerate(message.tool_calls or []):
            raw = call.function.arguments or "{}"
            try:
                arguments = json.loads(raw)
            except json.JSONDecodeError:
                arguments = {"__invalid_json__": raw}
            calls.append(
                ToolCall(
                    call_id=call.id or f"call_{index}",
                    name=call.function.name,
                    arguments=arguments,
                    raw_arguments=raw,
                )
            )
        return Reply(content=message.content, tool_calls=calls)

    async def stream(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self._settings.llm_model,
            messages=messages,
            temperature=self._settings.llm_temperature,
            max_tokens=self._settings.llm_max_tokens,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    async def aclose(self) -> None:
        await self._client.close()
