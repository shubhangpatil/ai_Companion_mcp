from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from skills._common import (
    LocalLLMClient,
    format_sections,
    read_safe_local_file,
    truncate_text,
)
from skills.project_updates.prompts import (
    AUDIENCE_INSTRUCTIONS,
    PROJECT_UPDATES_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProjectUpdateResult:
    audience: str
    output: str
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "audience": self.audience,
            "output": self.output,
            "metadata": self.metadata,
        }


class ProjectUpdatesSkill:
    name = "project_updates"
    description = "Generate tailored project status updates from notes, local files, or git history."

    def __init__(
        self,
        llm: LocalLLMClient,
        system_prompt: str = PROJECT_UPDATES_SYSTEM_PROMPT,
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
        updates: str = "",
        *,
        audience: str = "team",
        project_name: str = "",
        period: str = "",
        blockers: str = "",
        next_steps: str = "",
        source_files: Sequence[Path | str] | None = None,
        repo_dir: Path | str | None = None,
        include_git_log: bool = False,
        commit_limit: int = 15,
    ) -> ProjectUpdateResult:
        normalized_audience = audience.strip().lower()
        if normalized_audience not in AUDIENCE_INSTRUCTIONS:
            valid = ", ".join(sorted(AUDIENCE_INSTRUCTIONS))
            raise ValueError(f"Unsupported audience '{audience}'. Choose from: {valid}")
        if commit_limit <= 0:
            raise ValueError("commit_limit must be > 0.")

        file_root = Path(repo_dir).resolve() if repo_dir is not None else self.allowed_dir
        loaded_files: list[str] = []
        file_sections: list[str] = []
        for path in source_files or []:
            content, label = read_safe_local_file(
                path,
                allowed_dir=file_root,
                max_file_bytes=self.max_file_bytes,
            )
            loaded_files.append(label)
            file_sections.append(f"### File: {label}\n{content.strip()}")

        git_commits = ""
        if include_git_log and repo_dir is not None:
            git_commits = self._read_recent_commits(Path(repo_dir).resolve(), limit=commit_limit)

        cleaned_updates = updates.strip()
        if not any((cleaned_updates, file_sections, git_commits, blockers.strip(), next_steps.strip())):
            raise ValueError(
                "Provide update notes, source_files, blockers/next_steps, or a repo_dir with git history."
            )

        header_lines: list[str] = []
        if project_name.strip():
            header_lines.append(f"Project: {project_name.strip()}")
        if period.strip():
            header_lines.append(f"Reporting Period: {period.strip()}")

        prompt = format_sections(
            [
                ("Project Info", "\n".join(header_lines)),
                ("Raw Progress Notes", truncate_text(cleaned_updates, self.max_context_chars)),
                ("Local Status Files", truncate_text("\n\n".join(file_sections), self.max_context_chars)),
                ("Recent Git Commits", git_commits),
                ("Blockers / Risks", blockers.strip()),
                ("Planned Next Steps", next_steps.strip()),
                ("Instructions", AUDIENCE_INSTRUCTIONS[normalized_audience]),
            ]
        )
        output = self.llm.generate(prompt=prompt, system_prompt=self.system_prompt).strip()

        return ProjectUpdateResult(
            audience=normalized_audience,
            output=output,
            metadata={
                "project_name": project_name.strip() or None,
                "period": period.strip() or None,
                "source_files": loaded_files,
                "used_git_log": bool(git_commits),
            },
        )

    @staticmethod
    def _read_recent_commits(repo_root: Path, *, limit: int) -> str:
        if not repo_root.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {repo_root}")

        cmd = ["git", "-C", str(repo_root), "log", f"-n{limit}", "--oneline"]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Failed running git log in %s: %s", repo_root, exc)
            return ""

        if proc.returncode != 0:
            logger.debug("git log returned %s: %s", proc.returncode, proc.stderr.strip())
            return ""
        return proc.stdout.strip()
