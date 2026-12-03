from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, TypeVar

T = TypeVar("T")

_BLOCKED_SENSITIVE_DIRS = {".git", ".ssh", ".aws", ".gnupg"}
_BLOCKED_SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}


class LocalLLMClient(Protocol):
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        ...


def require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    return cleaned


def optional_str(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    return value.strip()


def require_sequence(values: Sequence[T] | None, field_name: str) -> list[T]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{field_name} must be a list, not a string.")
    return list(values)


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
    if not isinstance(file_path, (Path, str)):
        raise ValueError("file_path must be a string or Path.")

    base_root = Path(allowed_dir).resolve() if allowed_dir is not None else Path.cwd().resolve()
    candidate = Path(file_path)
    target = (base_root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()

    try:
        rel = target.relative_to(base_root)
    except ValueError as exc:
        raise ValueError(f"File path escapes allowed directory {base_root}: {file_path}") from exc

    lowered_name = target.name.lower()
    if (
        any(part.lower() in _BLOCKED_SENSITIVE_DIRS for part in rel.parts)
        or lowered_name == ".env"
        or lowered_name.startswith(".env.")
        or target.suffix.lower() in _BLOCKED_SENSITIVE_SUFFIXES
    ):
        raise ValueError(f"Access to sensitive file is blocked: {rel}")

    if not target.is_file():
        raise FileNotFoundError(f"File not found: {target}")
    if target.stat().st_size > max_file_bytes:
        raise ValueError(f"File exceeds max_file_bytes ({max_file_bytes}): {rel}")

    return target.read_text(encoding="utf-8", errors="ignore"), str(rel).replace("\\", "/")
