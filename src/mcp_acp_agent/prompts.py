"""Prompt library: all prompt text lives in Markdown files.

Expected layout:
    prompts/system.md
    prompts/answer_system.md
    ...

Each file starts with a version marker:
    <!-- version: 1.0.0 -->

All files must declare the same version. Version history is tracked by git.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from string import Template

_VERSION_RE = re.compile(
    r"^\s*<!--\s*version:\s*([0-9A-Za-z._-]+)\s*-->\s*", re.IGNORECASE
)


class PromptLibrary:
    """Loaded Markdown prompts for one directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self._versions: set[str] = set()
        self.system = self._read("system.md")
        self.answer_system = self._read("answer_system.md")
        self.verify_system = self._read("verify_system.md")
        self._answer_user = Template(self._read("answer_user.md"))
        self._verify_user = Template(self._read("verify_user.md"))
        if len(self._versions) != 1:
            raise ValueError(
                "Все промпты должны иметь одинаковую версию. "
                f"Найдено: {sorted(self._versions)}"
            )
        self.version = next(iter(self._versions))

    def _read(self, name: str) -> str:
        path = self.directory / name
        if not path.exists():
            raise FileNotFoundError(
                f"Не найден промпт {path}. Ожидается папка промптов: {self.directory}"
            )
        text = path.read_text(encoding="utf-8-sig")
        match = _VERSION_RE.match(text)
        if match is None:
            raise ValueError(
                f"В промпте {path} нет версии. Добавьте в начало: "
                "<!-- version: 1.0.0 -->"
            )
        self._versions.add(match.group(1))
        return _VERSION_RE.sub("", text, count=1).strip()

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
def load_prompt_library(directory: str) -> PromptLibrary:
    """Load once per process; raises immediately if a prompt file is invalid."""
    return PromptLibrary(Path(directory))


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
