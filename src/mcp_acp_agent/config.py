"""Configuration: environment settings and MCP server config."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class McpServerConfig(BaseModel):
    """One MCP server entry from mcp.json.

    requiresPermission:
      - True  -> ask before every tool call;
      - False -> never ask (an explicit operator trust decision);
      - None  -> ask for every tool. MCP annotations are not trusted by default.
    """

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
    """Top-level mcp.json: {"mcpServers": {...}}."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    servers: dict[str, McpServerConfig] = Field(default_factory=dict, alias="mcpServers")


class Settings(BaseSettings):
    """All runtime settings come from env/.env; no config duplication."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM (OpenAI-compatible)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    llm_timeout: float = 120.0

    # Agent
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

    # MCP
    mcp_config: Path = Path("mcp.json")
    mcp_roots: str | None = None

    # Conversation persistence
    session_db: Path = Path("sessions.db")

    log_level: str = "INFO"


def load_mcp_config(path: Path) -> McpConfig:
    """Read mcp.json; missing file means no servers (agent will return NO_DATA)."""
    if not path.exists():
        return McpConfig()
    return McpConfig.model_validate_json(path.read_text(encoding="utf-8-sig"))
