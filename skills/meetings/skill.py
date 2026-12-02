from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from skills._common import (
    LocalLLMClient,
    format_sections,
    read_safe_local_file,
    truncate_text,
)
from skills.meetings.prompts import MEETINGS_MODE_INSTRUCTIONS, MEETINGS_SYSTEM_PROMPT


@dataclass(slots=True)
class MeetingResult:
    mode: str
    output: str
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "output": self.output,
            "metadata": self.metadata,
        }


class MeetingsSkill:
    name = "meetings"
    description = "Summarize meeting notes, extract action items, draft follow-ups, or build agendas."

    def __init__(
        self,
        llm: LocalLLMClient,
        system_prompt: str = MEETINGS_SYSTEM_PROMPT,
        allowed_dir: Path | str | None = None,
        max_file_bytes: int = 512_000,
        max_context_chars: int = 24_000,
    ) -> None:
        self.llm = llm
        self.system_prompt = system_prompt
        self.allowed_dir = Path(allowed_dir).resolve() if allowed_dir is not None else None
        self.max_file_bytes = max_file_bytes
        self.max_context_chars = max_context_chars

    def run(
        self,
        notes: str = "",
        *,
        mode: str = "summarize",
        transcript_path: Path | str | None = None,
        title: str = "",
        attendees: Sequence[str] | None = None,
        meeting_date: str = "",
    ) -> MeetingResult:
        normalized_mode = mode.strip().lower()
        if normalized_mode not in MEETINGS_MODE_INSTRUCTIONS:
            valid = ", ".join(sorted(MEETINGS_MODE_INSTRUCTIONS))
            raise ValueError(f"Unsupported meeting mode '{mode}'. Choose from: {valid}")

        cleaned_notes = notes.strip()
        loaded_file: str | None = None
        if transcript_path is not None:
            file_text, loaded_file = read_safe_local_file(
                transcript_path,
                allowed_dir=self.allowed_dir,
                max_file_bytes=self.max_file_bytes,
            )
            cleaned_notes = "\n\n".join(part for part in (cleaned_notes, file_text.strip()) if part)

        if not cleaned_notes:
            raise ValueError("Provide meeting notes or a readable transcript_path.")

        meta_lines: list[str] = []
        if title.strip():
            meta_lines.append(f"Title: {title.strip()}")
        if meeting_date.strip():
            meta_lines.append(f"Date: {meeting_date.strip()}")
        cleaned_attendees = [a.strip() for a in (attendees or []) if a and a.strip()]
        if cleaned_attendees:
            meta_lines.append(f"Attendees: {', '.join(cleaned_attendees)}")

        prompt = format_sections(
            [
                ("Meeting Details", "\n".join(meta_lines)),
                ("Notes / Transcript", truncate_text(cleaned_notes, self.max_context_chars)),
                ("Instructions", MEETINGS_MODE_INSTRUCTIONS[normalized_mode]),
            ]
        )
        output = self.llm.generate(prompt=prompt, system_prompt=self.system_prompt).strip()

        return MeetingResult(
            mode=normalized_mode,
            output=output,
            metadata={
                "title": title.strip() or None,
                "meeting_date": meeting_date.strip() or None,
                "attendees": cleaned_attendees,
                "transcript_file": loaded_file,
            },
        )
