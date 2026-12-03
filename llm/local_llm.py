"""Client wrapper and JSON helpers for interacting with a local LLM."""

from __future__ import annotations

import json
import re
from typing import Any, Callable

import httpx

from config.settings import MCPServerConfig
from skills._common import LocalLLMClient, truncate_text

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM text, tolerating fences or surrounding prose."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValueError("LLM returned an empty response instead of JSON.")

    candidates: list[str] = [match.group(1).strip() for match in _FENCE_RE.finditer(cleaned)]
    candidates.append(cleaned)

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass

        start = candidate.find("{")
        while start != -1:
            try:
                parsed, _ = decoder.raw_decode(candidate, start)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                pass
            start = candidate.find("{", start + 1)

    raise ValueError("Response did not contain a valid JSON object.")


def _run_json_with_repair(
    call_llm: Callable[[str, str | None], str],
    prompt: str,
    system_prompt: str | None = None,
    *,
    retries: int = 1,
) -> dict[str, Any]:
    if retries < 0:
        raise ValueError("retries must be >= 0.")

    raw = call_llm(prompt, system_prompt)
    last_error: ValueError | None = None
    for attempt in range(retries + 1):
        try:
            return _extract_json_object(raw)
        except ValueError as exc:
            last_error = exc
            if attempt >= retries:
                break
            repair_prompt = (
                "Your previous response was not a valid JSON object.\n"
                f"Error: {exc}\n"
                "Return ONLY a valid JSON object matching the original request, "
                "with no markdown fences or commentary.\n\n"
                f"Original request:\n{prompt}\n\n"
                f"Previous response:\n{truncate_text(raw, 4000)}"
            )
            raw = call_llm(repair_prompt, system_prompt)

    raise RuntimeError(f"Failed to obtain valid JSON from local LLM: {last_error}") from last_error


def generate_json_with_client(
    llm: LocalLLMClient,
    prompt: str,
    system_prompt: str | None = None,
    *,
    retries: int = 1,
) -> dict[str, Any]:
    """Generate and parse a JSON object using any LocalLLMClient implementation."""
    if isinstance(llm, OllamaHTTPClient):
        return llm.generate_json(prompt, system_prompt=system_prompt, retries=retries)
    return _run_json_with_repair(
        lambda p, sp: llm.generate(p, system_prompt=sp),
        prompt,
        system_prompt=system_prompt,
        retries=retries,
    )


class OllamaHTTPClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3",
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_seconds,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> OllamaHTTPClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        model: str | None = None,
        response_format: str | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
        }
        if response_format is not None:
            payload["format"] = response_format

        try:
            response = self._client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Local LLM request to {self.base_url} failed: {exc}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise RuntimeError("Invalid JSON response from local LLM endpoint.") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Unexpected response format from local LLM endpoint.")
        message = data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        if isinstance(data.get("response"), str):
            return data["response"]
        raise RuntimeError("Unexpected response format from local LLM endpoint.")

    def generate_json(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        retries: int = 1,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Request JSON output from Ollama and repair once if malformed."""
        return _run_json_with_repair(
            lambda p, sp: self.generate(
                p,
                system_prompt=sp,
                model=model,
                response_format="json",
            ),
            prompt,
            system_prompt=system_prompt,
            retries=retries,
        )


def build_default_llm(config: MCPServerConfig) -> LocalLLMClient:
    return OllamaHTTPClient(
        base_url=config.llm_base_url,
        model=config.llm_model,
        timeout_seconds=config.llm_timeout_seconds,
    )
