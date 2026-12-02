"""Thin OpenAI-compatible client: tool calling + plain text streaming."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import mcp.types as types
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
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> Reply:
        kwargs: dict[str, Any] = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": (
                self._settings.llm_temperature if temperature is None else temperature
            ),
            "max_tokens": (
                self._settings.llm_max_tokens if max_tokens is None else max_tokens
            ),
        }
        if stop:
            kwargs["stop"] = stop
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

    async def sample_mcp(self, _context: Any, params: types.CreateMessageRequestParams):
        """Handle MCP sampling/createMessage from a tools-only server."""
        if params.tools:
            return types.ErrorData(
                code=types.INVALID_REQUEST,
                message="Sampling with MCP tools is not supported by this client",
            )

        messages: list[dict[str, Any]] = []
        if params.systemPrompt:
            messages.append({"role": "system", "content": params.systemPrompt})
        for message in params.messages:
            content = message.content
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for item in content:
                    converted = self._sampling_content(item)
                    if isinstance(converted, types.ErrorData):
                        return converted
                    parts.append(converted)
                messages.append({"role": message.role, "content": parts})
            else:
                converted = self._sampling_content(content)
                if isinstance(converted, types.ErrorData):
                    return converted
                messages.append({"role": message.role, "content": converted})

        reply = await self.chat(
            messages,
            [],
            max_tokens=min(self._settings.llm_max_tokens, params.maxTokens),
            temperature=params.temperature,
            stop=params.stopSequences,
        )
        return types.CreateMessageResult(
            role="assistant",
            content=types.TextContent(type="text", text=reply.content or ""),
            model=self._settings.llm_model,
            stopReason="endTurn",
        )

    @staticmethod
    def _sampling_content(content: Any) -> Any:
        kind = getattr(content, "type", None)
        if kind == "text":
            return {"type": "text", "text": content.text}
        if kind == "image":
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{content.mimeType};base64,{content.data}"},
            }
        return types.ErrorData(
            code=types.INVALID_REQUEST,
            message=f"Unsupported MCP sampling content: {kind}",
        )

    async def aclose(self) -> None:
        await self._client.close()
