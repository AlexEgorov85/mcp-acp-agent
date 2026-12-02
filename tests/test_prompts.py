import pytest

from mcp_acp_agent.prompts import PromptLibrary, load_prompt_library


def test_prompt_library_loads_versioned_markdown_files():
    prompts = load_prompt_library("prompts")

    assert prompts.version == "1.0.0"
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
    directory = tmp_path / "prompts"
    directory.mkdir()
    (directory / "system.md").write_text(
        "<!-- version: 1.0.0 -->\n\nsystem", encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="answer_system.md"):
        PromptLibrary(directory)


def test_prompt_template_does_not_reprocess_values():
    prompts = load_prompt_library("prompts")
    result = prompts.answer_user_prompt(
        question="Что такое $HOME?",
        evidence="data with ${UNKNOWN}",
    )
    assert "$HOME" in result
    assert "${UNKNOWN}" in result


def test_prompt_versions_must_match(tmp_path):
    import shutil

    destination = tmp_path / "prompts"
    shutil.copytree("prompts", destination)
    path = destination / "answer_user.md"
    path.write_text(
        path.read_text(encoding="utf-8").replace("1.0.0", "1.0.1", 1),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="одинаковую версию"):
        PromptLibrary(destination)
