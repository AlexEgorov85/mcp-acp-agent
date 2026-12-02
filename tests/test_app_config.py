import json

import pytest

from mcp_acp_agent.config import load_app_config


def test_config_json_loads_servers_and_expands_env(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "llm": {
                    "base_url": "https://api.example.com/v1",
                    "api_key": "${LLM_API_KEY}",
                    "model": "${TEST_MODEL}",
                },
                "agent": {"max_steps": 7, "verify_answers": False},
                "mcp": {
                    "roots": [".", "${TEST_ROOT}"],
                    "servers": {
                        "corp": {
                            "url": "https://mcp.example.com/mcp",
                            "headers": {"Authorization": "Bearer ${TEST_TOKEN}"},
                            "requiresPermission": True,
                        }
                    },
                },
                "storage": {"session_db": "custom.db"},
                "log_level": "DEBUG",
            }
        ),
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("LLM_API_KEY=secret-key\nTEST_TOKEN=secret-token\n", encoding="utf-8")
    monkeypatch.setenv("TEST_MODEL", "model-from-env")
    monkeypatch.setenv("TEST_ROOT", "/workspace")

    settings, mcp_config = load_app_config(config, env_file=env_file)

    assert settings.llm_api_key == "secret-key"
    assert settings.llm_model == "model-from-env"
    assert settings.agent_max_steps == 7
    assert settings.agent_verify_answers is False
    assert settings.session_db.name == "custom.db"
    assert settings.mcp_roots == ".,/workspace"
    assert mcp_config.servers["corp"].headers == {
        "Authorization": "Bearer secret-token"
    }
    assert mcp_config.servers["corp"].requires_permission is True


def test_environment_wins_over_config_file(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"llm": {"model": "file-model"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_MODEL", "env-model")

    settings, _ = load_app_config(config, env_file=tmp_path / "missing.env")

    assert settings.llm_model == "env-model"


def test_missing_env_placeholder_fails_fast(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"llm": {"api_key": "${DEFINITELY_MISSING_TOKEN}"}}),
        encoding="utf-8",
    )
    monkeypatch.delenv("DEFINITELY_MISSING_TOKEN", raising=False)

    with pytest.raises(ValueError, match="DEFINITELY_MISSING_TOKEN"):
        load_app_config(config, env_file=tmp_path / "missing.env")


def test_missing_config_uses_defaults(tmp_path):
    settings, mcp_config = load_app_config(
        tmp_path / "missing.json", env_file=tmp_path / "missing.env"
    )
    assert settings.agent_max_steps == 4
    assert settings.agent_prompts_dir.endswith("prompts")
    assert mcp_config.servers == {}
