"""Prompt library: all prompt text lives in versioned Markdown files.

Expected layout:
    prompts/v1.0.0/system.md
    prompts/v1.0.0/answer_system.md
    ...

The code only loads templates and substitutes request data. No prompt bodies
are hardcoded in Python.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from string import Template


class PromptLibrary:
    """Loaded Markdown prompts for one version."""

    def __init__(self, directory: Path, version: str) -> None:
        self.directory = Path(directory)
        self.version = version
        self.root = self.directory / version
        self.system = self._read("system.md")
        self.answer_system = self._read("answer_system.md")
        self.verify_system = self._read("verify_system.md")
        self._answer_user = Template(self._read("answer_user.md"))
        self._verify_user = Template(self._read("verify_user.md"))

    def _read(self, name: str) -> str:
        path = self.root / name
        if not path.exists():
            raise FileNotFoundError(
                f"Не найден промпт {path}. Ожидается версия промптов "
                f"'{self.version}' в {self.directory}"
            )
        return path.read_text(encoding="utf-8-sig").strip()

    def answer_user_prompt(
        self, question: str, evidence: str, prior_evidence: str = ""
    ) -> str:
        return self._answer_user.substitute(
            question=question,
            evidence=evidence,
            prior_block=_prior_block(prior_evidence),
        )

    def verify_user_prompt(
        self,
        question: str,
        evidence: str,
        answer: str,
        prior_evidence: str = "",
    ) -> str:
        return self._verify_user.substitute(
            question=question,
            evidence=evidence,
            answer=answer,
            prior_block=_prior_block(prior_evidence),
        )


@cache
def load_prompt_library(directory: str, version: str) -> PromptLibrary:
    """Load once per process; raises immediately if a prompt file is missing."""
    return PromptLibrary(Path(directory), version)


def _prior_block(prior_evidence: str) -> str:
    if not prior_evidence:
        return ""
    return f"\n\nРАНЕЕ ПОДТВЕРЖДЁННЫЕ ДАННЫЕ:\n{prior_evidence}"


def prior_evidence_text(items: list[dict], max_chars: int) -> str:
    """Compact, bounded digest of evidence from previous turns."""
    parts: list[str] = []
    for item in items:
        tool = item.get("tool", "unknown")
        result = str(item.get("result", ""))
        parts.append(f"- {tool}: {result}")
    return "\n".join(parts)[:max_chars]
