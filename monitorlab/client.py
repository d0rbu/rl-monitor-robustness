"""Small OpenAI-compatible HTTP client; full requests remain reproducible."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from monitorlab.environment import object_json


@dataclass(frozen=True)
class Client:
    base_url: str
    model: str
    api_key: str = "local"

    def chat(
        self,
        messages: list[dict[str, object]],
        *,
        seed: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 1536,
        enable_thinking: bool = False,
        tools: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        if tools is not None:
            payload.update(tools=tools, tool_choice="auto")
        request = Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=180) as response:
                    return object_json(response.read().decode())
            except HTTPError as exc:
                if exc.code < 500 or attempt == 2:
                    raise RuntimeError(f"model HTTP {exc.code}: {exc.read(1000).decode()}") from exc
            except (URLError, TimeoutError) as exc:
                if attempt == 2:
                    raise RuntimeError("model endpoint unavailable after three attempts") from exc
            time.sleep(2**attempt)
        raise RuntimeError("model retry loop exhausted")


def first_message(response: dict[str, object]) -> dict[str, object]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("model returned no choices")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("model returned no assistant message")
    return object_json(json.dumps(message))


def text_answer(response: dict[str, object]) -> str:
    content = first_message(response).get("content")
    if not isinstance(content, str):
        raise ValueError("model returned no text answer")
    return content
