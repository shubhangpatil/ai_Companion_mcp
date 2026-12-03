from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from skills._common import LocalLLMClient, format_sections, optional_str, require_non_empty
from skills.research.prompts import RESEARCH_INSTRUCTIONS, RESEARCH_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

DEFAULT_EXTENSIONS: tuple[str, ...] = (".md", ".txt", ".rst")


@dataclass(frozen=True, slots=True)
class SourceSnippet:
    path: str
    score: int
    excerpt: str


@dataclass(slots=True)
class ResearchResult:
    query: str
    answer: str
    sources: list[SourceSnippet] = field(default_factory=list)
    used_local_context: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "query": self.query,
            "answer": self.answer,
            "used_local_context": self.used_local_context,
            "sources": [
                {"path": s.path, "score": s.score, "excerpt": s.excerpt}
                for s in self.sources
            ],
        }


class ResearchSkill:
    name = "research"
    description = "Research a topic using local company documents and a local LLM."

    def __init__(
        self,
        llm: LocalLLMClient,
        knowledge_dirs: Sequence[Path | str] | None = None,
        system_prompt: str = RESEARCH_SYSTEM_PROMPT,
        allowed_extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
        max_file_bytes: int = 512_000,
    ) -> None:
        self.llm = llm
        self.knowledge_dirs = [Path(d).resolve() for d in (knowledge_dirs or [])]
        self.system_prompt = system_prompt
        self.allowed_extensions = allowed_extensions
        self.max_file_bytes = max_file_bytes

    def run(
        self,
        query: str,
        *,
        max_sources: int = 5,
        max_chars_per_source: int = 1500,
        extra_context: str = "",
    ) -> ResearchResult:
        cleaned_query = require_non_empty(query, "Research query")
        cleaned_extra_context = optional_str(extra_context, "extra_context")
        if not isinstance(max_sources, int) or isinstance(max_sources, bool) or not 0 <= max_sources <= 50:
            raise ValueError("max_sources must be an integer between 0 and 50.")
        if (
            not isinstance(max_chars_per_source, int)
            or isinstance(max_chars_per_source, bool)
            or not 1 <= max_chars_per_source <= 20_000
        ):
            raise ValueError("max_chars_per_source must be an integer between 1 and 20000.")

        snippets = (
            self._search_local_files(
                cleaned_query,
                max_sources=max_sources,
                max_chars=max_chars_per_source,
            )
            if max_sources > 0 and self.knowledge_dirs
            else []
        )

        prompt = self._build_prompt(
            query=cleaned_query,
            snippets=snippets,
            extra_context=cleaned_extra_context,
        )
        answer = self.llm.generate(prompt=prompt, system_prompt=self.system_prompt).strip()

        return ResearchResult(
            query=cleaned_query,
            answer=answer,
            sources=snippets,
            used_local_context=bool(snippets or cleaned_extra_context),
        )

    def _search_local_files(
        self,
        query: str,
        *,
        max_sources: int,
        max_chars: int,
    ) -> list[SourceSnippet]:
        terms = self._tokenize(query)
        if not terms:
            return []

        candidates: list[SourceSnippet] = []
        for root in self.knowledge_dirs:
            if not root.exists() or not root.is_dir():
                logger.warning("Skipping missing knowledge directory: %s", root)
                continue

            for file_path in self._iter_safe_files(root):
                text = self._read_text_safely(file_path)
                if not text:
                    continue

                score, excerpt = self._score_and_excerpt(text, terms, max_chars=max_chars)
                if score > 0:
                    candidates.append(
                        SourceSnippet(
                            path=str(file_path.relative_to(root)),
                            score=score,
                            excerpt=excerpt,
                        )
                    )

        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[:max_sources]

    def _iter_safe_files(self, root: Path) -> Iterable[Path]:
        skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules"}
        for dirpath, dirnames, filenames in os.walk(root):
            # Prune skipped/dot dirs in-place so os.walk never descends into them.
            dirnames[:] = [
                d for d in dirnames if d not in skip_dirs and not d.startswith(".")
            ]
            for filename in filenames:
                if filename.startswith("."):
                    continue
                path = Path(dirpath) / filename
                if path.suffix.lower() not in self.allowed_extensions:
                    continue
                try:
                    resolved = path.resolve()
                    resolved.relative_to(root)
                    if resolved.stat().st_size <= self.max_file_bytes:
                        yield resolved
                except (OSError, ValueError):
                    continue

    @staticmethod
    def _read_text_safely(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            logger.debug("Failed reading %s: %s", path, exc)
            return ""

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens = re.findall(r"[a-zA-Z0-9_]{2,}", text.lower())
        stop_words = {"the", "and", "for", "with", "that", "this", "from", "what", "how"}
        return list(dict.fromkeys(t for t in tokens if t not in stop_words))

    @staticmethod
    def _score_and_excerpt(
        text: str,
        terms: list[str],
        *,
        max_chars: int,
    ) -> tuple[int, str]:
        lowered = text.lower()
        score = sum(lowered.count(term) for term in terms)
        if score == 0:
            return 0, ""

        first_hit = min(
            (idx for term in terms if (idx := lowered.find(term)) != -1),
            default=0,
        )
        start = max(0, first_hit - max_chars // 4)
        end = min(len(text), start + max_chars)
        excerpt = text[start:end].strip()
        if start > 0:
            excerpt = f"...{excerpt}"
        if end < len(text):
            excerpt = f"{excerpt}..."
        return score, excerpt

    @staticmethod
    def _build_prompt(
        query: str,
        snippets: list[SourceSnippet],
        extra_context: str,
    ) -> str:
        formatted_sources = "\n\n".join(
            f"### Source: {s.path}\n{s.excerpt}" for s in snippets
        )
        return format_sections(
            [
                ("Research Question", query),
                ("Local Document Context", formatted_sources),
                ("Additional Context", extra_context),
                ("Instructions", RESEARCH_INSTRUCTIONS),
            ]
        )
