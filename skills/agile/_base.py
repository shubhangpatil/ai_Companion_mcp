from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class LocalLLMClient(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        ...


@dataclass(slots=True)
class AgileSkillResult:
    skill: str
    output: str
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "skill": self.skill,
            "output": self.output,
            "metadata": self.metadata,
        }


class MarkdownAgileSkill:
    name: str = ""
    description: str = ""
    prompt_file: str = ""

    def __init__(
        self,
        llm: LocalLLMClient,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.system_prompt = (
            system_prompt.strip()
            if system_prompt is not None
            else self._load_markdown_prompt()
        )

    def _load_markdown_prompt(self) -> str:
        prompt_path = Path(__file__).with_name(self.prompt_file)
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8").strip()

    @staticmethod
    def _require_non_empty(value: str, field_name: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} must not be empty.")
        return cleaned

    @staticmethod
    def _format_sections(sections: list[tuple[str, str]]) -> str:
        parts = [
            f"## {title}\n{body.strip()}"
            for title, body in sections
            if body and body.strip()
        ]
        return "\n\n".join(parts)

    def _generate_result(
        self,
        sections: list[tuple[str, str]],
        metadata: dict[str, object] | None = None,
    ) -> AgileSkillResult:
        prompt = self._format_sections(sections)
        answer = self.llm.generate(prompt=prompt, system_prompt=self.system_prompt).strip()
        return AgileSkillResult(
            skill=self.name,
            output=answer,
            metadata=metadata or {},
        )
