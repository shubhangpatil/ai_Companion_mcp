from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Sequence

from skills.agile._base import AgileSkillResult, LocalLLMClient, MarkdownAgileSkill

logger = logging.getLogger(__name__)


class CodeReviewSkill(MarkdownAgileSkill):
    name = "agile_code_review"
    description = "Review local code files or git diffs using a local LLM."
    prompt_file = "code_review.md"

    def __init__(
        self,
        llm: LocalLLMClient,
        system_prompt: str | None = None,
        max_file_bytes: int = 256_000,
        max_context_chars: int = 24_000,
    ) -> None:
        super().__init__(llm=llm, system_prompt=system_prompt)
        self.max_file_bytes = max_file_bytes
        self.max_context_chars = max_context_chars

    def run(
        self,
        diff: str = "",
        *,
        file_paths: Sequence[Path | str] | None = None,
        repo_dir: Path | str | None = None,
        base_ref: str | None = None,
        focus: str = "",
    ) -> AgileSkillResult:
        root = Path(repo_dir).resolve() if repo_dir is not None else None
        cleaned_diff = diff.strip()

        if not cleaned_diff and root is not None and not file_paths:
            cleaned_diff = self._read_git_diff(root, base_ref=base_ref)

        file_sections, reviewed_files = self._read_files(file_paths or [], root=root)

        if not cleaned_diff and not file_sections:
            raise ValueError(
                "Provide a non-empty diff, readable file_paths, or a git repo_dir with changes."
            )

        sections = [
            ("Review Focus", focus),
            ("Git Diff", self._truncate(cleaned_diff)),
            ("Local Files", self._truncate(file_sections)),
            (
                "Output Format",
                "1. Critical Issues\n"
                "2. Major Issues\n"
                "3. Minor Suggestions\n"
                "4. Missing Tests\n"
                "5. Summary",
            ),
        ]
        return self._generate_result(
            sections,
            metadata={
                "has_diff": bool(cleaned_diff),
                "reviewed_files": reviewed_files,
                "base_ref": base_ref,
            },
        )

    def _read_files(
        self,
        file_paths: Sequence[Path | str],
        *,
        root: Path | None,
    ) -> tuple[str, list[str]]:
        if not file_paths:
            return "", []

        base_root = root if root is not None else Path.cwd().resolve()
        chunks: list[str] = []
        loaded: list[str] = []

        for raw_path in file_paths:
            candidate = Path(raw_path)
            target = (base_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
            try:
                rel = target.relative_to(base_root)
            except ValueError as exc:
                raise ValueError(f"File path escapes allowed directory {base_root}: {raw_path}") from exc

            if not target.is_file():
                raise FileNotFoundError(f"File not found for code review: {target}")
            if target.stat().st_size > self.max_file_bytes:
                raise ValueError(f"File exceeds max_file_bytes ({self.max_file_bytes}): {rel}")

            content = target.read_text(encoding="utf-8", errors="ignore")
            label = str(rel).replace("\\", "/")
            loaded.append(label)
            chunks.append(f"### File: {label}\n```\n{content}\n```")

        return "\n\n".join(chunks), loaded

    def _read_git_diff(self, repo_root: Path, *, base_ref: str | None) -> str:
        if not repo_root.is_dir():
            raise FileNotFoundError(f"Repository directory does not exist: {repo_root}")

        cmd = ["git", "-C", str(repo_root), "diff"]
        if base_ref:
            cleaned_ref = base_ref.strip()
            if cleaned_ref.startswith("-"):
                raise ValueError("Invalid base_ref.")
            cmd.append(f"{cleaned_ref}...HEAD")

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Failed running git diff in %s: %s", repo_root, exc)
            return ""

        if proc.returncode != 0:
            logger.debug("git diff returned %s: %s", proc.returncode, proc.stderr.strip())
            return ""
        return proc.stdout.strip()

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_context_chars:
            return text
        return f"{text[:self.max_context_chars]}\n...[truncated]"
