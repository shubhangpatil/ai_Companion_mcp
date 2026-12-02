from __future__ import annotations

from pathlib import Path
from typing import Protocol


class LocalLLMClient(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        ...


def require_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    return cleaned


def format_sections(sections: list[tuple[str, str]]) -> str:
    return "\n\n".join(
        f"## {title}\n{body.strip()}"
        for title, body in sections
        if body and body.strip()
    )


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n...[truncated]"


def read_safe_local_file(
    file_path: Path | str,
    *,
    allowed_dir: Path | str | None = None,
    max_file_bytes: int = 512_000,
) -> tuple[str, str]:
    base_root = Path(allowed_dir).resolve() if allowed_dir is not None else Path.cwd().resolve()
    candidate = Path(file_path)
    target = (base_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    try:
        rel = target.relative_to(base_root)
    except ValueError as exc:
        raise ValueError(f"File path escapes allowed directory {base_root}: {file_path}") from exc

    if not target.is_file():
        raise FileNotFoundError(f"File not found: {target}")
    if target.stat().st_size > max_file_bytes:
        raise ValueError(f"File exceeds max_file_bytes ({max_file_bytes}): {rel}")

    return target.read_text(encoding="utf-8", errors="ignore"), str(rel).replace("\\", "/")
