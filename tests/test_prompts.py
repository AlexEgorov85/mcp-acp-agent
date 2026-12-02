import pytest

from mcp_acp_agent.prompts import PromptLibrary, load_prompt_library


def test_prompt_library_loads_versioned_markdown_files():
    prompts = load_prompt_library("prompts", "v1.0.0")

    assert prompts.version == "v1.0.0"
    assert "MCP-инструментам" in prompts.system
    assert "GROUNDED" in prompts.verify_system

    answer = prompts.answer_user_prompt(
        question="Сколько?",
        evidence="echo: 42",
        prior_evidence="- tool: previous",
    )
    assert "Сколько?" in answer
    assert "echo: 42" in answer
    assert "previous" in answer

    verdict = prompts.verify_user_prompt(
        question="Сколько?",
        evidence="echo: 42",
        answer="42",
    )
    assert "ANSWER:" in verdict
    assert "42" in verdict


def test_missing_prompt_file_fails_fast(tmp_path):
    version_dir = tmp_path / "prompts" / "v1.0.0"
    version_dir.mkdir(parents=True)
    (version_dir / "system.md").write_text("system", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="answer_system.md"):
        PromptLibrary(tmp_path / "prompts", "v1.0.0")


def test_prompt_template_does_not_reprocess_values():
    prompts = load_prompt_library("prompts", "v1.0.0")
    result = prompts.answer_user_prompt(
        question="Что такое $HOME?",
        evidence="data with ${UNKNOWN}",
    )
    assert "$HOME" in result
    assert "${UNKNOWN}" in result
