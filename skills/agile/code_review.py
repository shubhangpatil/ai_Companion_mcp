from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Sequence

from skills._common import optional_str, read_safe_local_file, require_sequence, truncate_text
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
        cleaned_diff = optional_str(diff, "diff")
        cleaned_focus = optional_str(focus, "focus")
        cleaned_base_ref = (optional_str(base_ref, "base_ref") or None) if base_ref is not None else None
        validated_paths = require_sequence(file_paths, "file_paths")

        if validated_paths and cleaned_base_ref:
            raise ValueError("Provide either file_paths or base_ref, not both.")

        if not cleaned_diff and root is not None and not validated_paths:
            cleaned_diff = self._read_git_diff(root, base_ref=cleaned_base_ref)

        file_sections, reviewed_files = self._read_files(validated_paths, root=root)

        if not cleaned_diff and not file_sections:
            raise ValueError(
                "Provide a non-empty diff, readable file_paths, or a git repo_dir with changes."
            )

        sections = [
            ("Review Focus", cleaned_focus),
            ("Git Diff", truncate_text(cleaned_diff, self.max_context_chars)),
            ("Local Files", truncate_text(file_sections, self.max_context_chars)),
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
                "base_ref": cleaned_base_ref,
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

        chunks: list[str] = []
        loaded: list[str] = []

        for raw_path in file_paths:
            content, label = read_safe_local_file(
                raw_path,
                allowed_dir=root,
                max_file_bytes=self.max_file_bytes,
            )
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
            if base_ref:
                raise RuntimeError(f"Failed running git diff for base_ref '{base_ref}': {exc}") from exc
            logger.warning("Failed running git diff in %s: %s", repo_root, exc)
            return ""

        if proc.returncode != 0:
            err = proc.stderr.strip() or f"exit code {proc.returncode}"
            if base_ref:
                raise ValueError(f"git diff failed for base_ref '{base_ref}': {err}")
            logger.debug("git diff returned %s: %s", proc.returncode, err)
            return ""
        return proc.stdout.strip()
