"""Single application config: config.json + .env for secrets/overrides.

Config file contains structure: LLM, agent, MCP servers, storage.
.env contains secrets and deployment overrides. MCP tokens can be written as
${MCP_TOKEN} inside config.json and resolved from the environment/.env.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class McpServerConfig(BaseModel):
    """One MCP server entry from config.json."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] | None = None
    transport_type: str | None = Field(default=None, alias="transport")
    enabled: bool = True
    allowed_tools: set[str] | None = Field(default=None, alias="allowedTools")
    requires_permission: bool | None = Field(default=None, alias="requiresPermission")
    timeout: float = 30.0

    @property
    def transport(self) -> str:
        value = (self.transport_type or "").lower().replace("_", "-")
        if value in ("sse",):
            return "sse"
        if value in ("http", "streamable-http", "streamable"):
            return "http"
        if value in ("stdio",):
            return "stdio"
        if value:
            raise ValueError(f"Unsupported MCP transport: {self.transport_type!r}")
        if self.url:
            return "http"
        if self.command:
            return "stdio"
        raise ValueError("MCP server requires either 'command' (stdio) or 'url' (http/sse)")


class McpConfig(BaseModel):
    """MCP servers, independent of where they were defined."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    servers: dict[str, McpServerConfig] = Field(default_factory=dict, alias="mcpServers")


class LlmSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None


class AgentSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_steps: int | None = None
    require_tool_use: bool | None = None
    require_permission: bool | None = None
    max_tool_result_chars: int | None = None
    max_evidence_chars: int | None = None
    include_structured_content: bool | None = None
    history_messages: int | None = None
    evidence_turns: int | None = None
    evidence_chars: int | None = None
    verify_answers: bool | None = None
    verify_max_retries: int | None = None
    system_prompt: str | None = None
    prompts_dir: str | None = None
    prompts_version: str | None = None


class McpSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    roots: list[str] = Field(default_factory=list)
    servers: dict[str, McpServerConfig] = Field(default_factory=dict)


class StorageSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_db: Path | None = None


class AppConfigFile(BaseModel):
    """Top-level config.json."""

    model_config = ConfigDict(extra="forbid")

    llm: LlmSection = Field(default_factory=LlmSection)
    agent: AgentSection = Field(default_factory=AgentSection)
    mcp: McpSection = Field(default_factory=McpSection)
    storage: StorageSection = Field(default_factory=StorageSection)
    log_level: str | None = None


class Settings(BaseSettings):
    """Flat runtime settings assembled from config.json, env and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    llm_timeout: float = 120.0

    agent_max_steps: int = 4
    agent_require_tool_use: bool = True
    agent_require_permission: bool = False
    agent_max_tool_result_chars: int = 8000
    agent_max_evidence_chars: int = 16000
    agent_include_structured_content: bool = True
    agent_history_messages: int = 20
    agent_evidence_turns: int = 6
    agent_evidence_chars: int = 1000
    agent_verify_answers: bool = True
    agent_verify_max_retries: int = 1
    agent_system_prompt: str | None = None
    agent_prompts_dir: str = str(Path(__file__).resolve().parents[2] / "prompts")
    agent_prompts_version: str = "v1.0.0"

    mcp_roots: str | None = None
    session_db: Path = Path("sessions.db")
    log_level: str = "INFO"


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _env_values(env_file: Path | str = ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    path = Path(env_file)
    if path.exists():
        values.update(
            {
                key: value
                for key, value in dotenv_values(path).items()
                if value is not None
            }
        )
    values.update(os.environ)
    return values


def _expand_env(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item, env) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise ValueError(
            f"В config.json используется ${{{name}}}, но переменная окружения не задана"
        )

    return _ENV_PATTERN.sub(replace, value)


def default_config_path() -> Path:
    """Resolve config path from env/.env, defaulting to config.json."""
    value = os.environ.get("AGENT_CONFIG")
    if not value:
        env_path = Path(".env")
        if env_path.exists():
            value = dotenv_values(env_path).get("AGENT_CONFIG")
    return Path(value or "config.json")


def load_app_config(
    path: Path | str = Path("config.json"),
    *,
    env_file: Path | str = ".env",
) -> tuple[Settings, McpConfig]:
    """Load config.json, expand ${ENV}, then apply env/.env overrides.

    Environment variables always win over values from config.json.
    Missing config.json is allowed: defaults + env are used.
    """
    config_path = Path(path)
    raw: dict[str, Any] = {}
    if config_path.exists():
        loaded = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if loaded is not None and not isinstance(loaded, dict):
            raise ValueError("config.json должен содержать JSON-объект")
        raw = loaded or {}

    expanded = _expand_env(raw, _env_values(env_file))
    file_config = AppConfigFile.model_validate(expanded)
    env_settings = Settings(_env_file=env_file)  # type: ignore[call-arg]

    updates: dict[str, Any] = {}

    def set_if_absent(name: str, value: Any) -> None:
        if value is not None and name not in env_settings.model_fields_set:
            updates[name] = value

    llm = file_config.llm
    set_if_absent("llm_base_url", llm.base_url)
    set_if_absent("llm_api_key", llm.api_key)
    set_if_absent("llm_model", llm.model)
    set_if_absent("llm_temperature", llm.temperature)
    set_if_absent("llm_max_tokens", llm.max_tokens)
    set_if_absent("llm_timeout", llm.timeout)

    agent = file_config.agent
    set_if_absent("agent_max_steps", agent.max_steps)
    set_if_absent("agent_require_tool_use", agent.require_tool_use)
    set_if_absent("agent_require_permission", agent.require_permission)
    set_if_absent("agent_max_tool_result_chars", agent.max_tool_result_chars)
    set_if_absent("agent_max_evidence_chars", agent.max_evidence_chars)
    set_if_absent("agent_include_structured_content", agent.include_structured_content)
    set_if_absent("agent_history_messages", agent.history_messages)
    set_if_absent("agent_evidence_turns", agent.evidence_turns)
    set_if_absent("agent_evidence_chars", agent.evidence_chars)
    set_if_absent("agent_verify_answers", agent.verify_answers)
    set_if_absent("agent_verify_max_retries", agent.verify_max_retries)
    set_if_absent("agent_system_prompt", agent.system_prompt)
    if agent.prompts_dir:
        set_if_absent(
            "agent_prompts_dir",
            str((config_path.parent / agent.prompts_dir).resolve()),
        )
    set_if_absent("agent_prompts_version", agent.prompts_version)

    if file_config.mcp.roots:
        set_if_absent("mcp_roots", ",".join(file_config.mcp.roots))
    set_if_absent("session_db", file_config.storage.session_db)
    set_if_absent("log_level", file_config.log_level)

    settings = env_settings.model_copy(update=updates) if updates else env_settings
    return settings, McpConfig(servers=file_config.mcp.servers)
