"""Hosted Luna judgments through Responses, with explicit reasoning and usage.

No model weights or inference server are needed. Requests are not automatically
retried: an ambiguous timeout may already have been billed. Preserve the raw
response, including its actual model identifier, request ID, and token usage.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import dotenv_values

from monitorlab.environment import object_json

LUNA_MODEL = "gpt-6-luna"
_AUDIT_LOCK = Lock()


def load_api_key() -> str:
    """Read only the authorized credential, without executing shell/dotenv code."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    path = Path(os.environ.get("MONITORLAB_ENV_FILE", ".env"))
    return dotenv_values(path, interpolate=False).get("OPENAI_API_KEY") or ""


def record_response(request: dict[str, object], response: dict[str, object]) -> None:
    """Optional durable journal records billed responses before score parsing."""
    filename = os.environ.get("MONITORLAB_LUNA_AUDIT")
    if filename:
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _AUDIT_LOCK, path.open("a") as handle:
            handle.write(json.dumps({"request": request, "response": response}) + "\n")


class TextJudge(Protocol):
    def chat(
        self,
        messages: list[dict[str, object]],
        *,
        temperature: float = 0,
        max_tokens: int = 32,
    ) -> dict[str, object]: ...


class LunaResponseError(ValueError):
    def __init__(self, response: dict[str, object], message: str) -> None:
        self.response = response
        super().__init__(message)


def response_text(response: dict[str, object]) -> str:
    if response.get("status") != "completed":
        raise ValueError("Luna response incomplete or failed; no monitor score is available")
    output = response.get("output")
    if not isinstance(output, list):
        raise ValueError("Luna returned no output messages")
    texts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            raise ValueError("Luna returned malformed message content")
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "output_text":
                raise ValueError("Luna returned a refusal or unsupported output")
            text = part.get("text")
            if not isinstance(text, str):
                raise ValueError("Luna returned malformed output text")
            texts.append(text)
    if not texts or not "".join(texts).strip():
        raise ValueError("Luna returned no visible answer")
    return "".join(texts)


@dataclass(frozen=True)
class LunaClient:
    reasoning_effort: Literal["low", "medium"] = "low"
    max_output_tokens: int = 2048
    api_key: str = field(default_factory=load_api_key, repr=False)
    model: str = field(default=LUNA_MODEL, init=False)

    def __post_init__(self) -> None:
        if self.reasoning_effort not in ("low", "medium"):
            raise ValueError("Luna reasoning must be low or medium")
        if type(self.max_output_tokens) is not int or not 256 <= self.max_output_tokens <= 8192:
            raise ValueError("Luna output budget must be 256..8192 tokens including reasoning")
        if not self.api_key.strip():
            raise ValueError("OPENAI_API_KEY is required for hosted Luna; no local fallback")

    def chat(
        self,
        messages: list[dict[str, object]],
        *,
        temperature: float = 0,
        max_tokens: int = 32,
    ) -> dict[str, object]:
        # Callers specify a short visible answer; Responses also budgets hidden
        # reasoning. Sampling controls for the actor are not sent to Luna.
        if temperature != 0 or max_tokens > self.max_output_tokens:
            raise ValueError("judge requires temperature zero and a bounded answer size")
        payload: dict[str, object] = {
            "model": self.model,
            "input": messages,
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": self.max_output_tokens,
            "store": False,
        }
        request = Request(
            "https://api.openai.com/v1/responses",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urlopen(request, timeout=180) as stream:
                raw = object_json(stream.read().decode())
        except HTTPError as exc:
            raise RuntimeError(f"Luna HTTP {exc.code}; request not automatically retried") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(
                "Luna endpoint unavailable; request not automatically retried"
            ) from exc
        record_response(payload, raw)
        # Keep compatibility with the shared text parser without losing Responses
        # provenance. Incomplete/refused outputs remain failures, never zero risk.
        try:
            content = response_text(raw)
        except ValueError as exc:
            raise LunaResponseError(raw, str(exc)) from exc
        return {
            "choices": [{"message": {"content": content}}],
            "responses_api": raw,
        }
