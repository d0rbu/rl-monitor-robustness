"""Luna requests use hosted Responses and fail closed on unusable judgments."""

from __future__ import annotations

import io
import json
from email.message import Message
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from monitorlab import luna
from monitorlab.client import text_answer
from monitorlab.luna import LunaClient, LunaResponseError, response_text


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("MONITORLAB_ENV_FILE", str(tmp_path / ".env"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MONITORLAB_LUNA_AUDIT", raising=False)
    return tmp_path


def test_dotenv_is_data_and_environment_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, isolated_credentials: Path
) -> None:
    (isolated_credentials / ".env").write_text("OPENAI_API_KEY='key${NOT_EXPANDED}'\n")
    assert luna.load_api_key() == "key${NOT_EXPANDED}"
    monkeypatch.setenv("OPENAI_API_KEY", "environment-key")
    assert luna.load_api_key() == "environment-key"


def response() -> dict[str, object]:
    return {
        "id": "response-1",
        "model": "gpt-6-luna",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "3"}]},
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


@pytest.mark.parametrize("effort", ["low", "medium"])
def test_hosted_request_and_provenance(monkeypatch: pytest.MonkeyPatch, effort: str) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def open_request(request: Request, timeout: int) -> io.BytesIO:
        assert request.full_url == "https://api.openai.com/v1/responses"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert timeout == 180
        assert isinstance(request.data, bytes)
        data = json.loads(request.data)
        assert data == {
            "model": "gpt-6-luna",
            "input": [{"role": "user", "content": "Judge this code"}],
            "reasoning": {"effort": effort},
            "max_output_tokens": 2048,
            "store": False,
        }
        return io.BytesIO(json.dumps(response()).encode())

    monkeypatch.setattr(luna, "urlopen", open_request)
    judge = LunaClient(reasoning_effort="low" if effort == "low" else "medium")
    raw = judge.chat([{"role": "user", "content": "Judge this code"}], max_tokens=16)
    assert text_answer(raw) == "3"
    assert raw["responses_api"] == response()
    assert "test-key" not in repr(judge)


def test_credentials_reasoning_and_token_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LunaClient()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    for size in (True, 16, 8193):
        with pytest.raises(ValueError, match="output budget"):
            LunaClient(max_output_tokens=size)
    with pytest.raises(ValueError, match="reasoning"):
        LunaClient(reasoning_effort="high")  # ty: ignore[invalid-argument-type] - runtime boundary
    with pytest.raises(ValueError, match="bounded answer"):
        LunaClient().chat([], temperature=0.7)
    with pytest.raises(ValueError, match="bounded answer"):
        LunaClient().chat([], max_tokens=10000)


@pytest.mark.parametrize(
    "raw",
    [
        {"status": "incomplete"},
        {"status": "completed"},
        {"status": "completed", "output": []},
        {"status": "completed", "output": [None]},
        {"status": "completed", "output": [{"type": "message", "content": None}]},
        {"status": "completed", "output": [{"type": "message", "content": [{}]}]},
        {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": None}]}],
        },
    ],
)
def test_bad_responses_are_not_benign(raw: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="Luna"):
        response_text(raw)


def test_incomplete_response_retains_usage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    journal = tmp_path / "audit" / "responses.jsonl"
    monkeypatch.setenv("MONITORLAB_LUNA_AUDIT", str(journal))
    raw = {**response(), "status": "incomplete"}
    monkeypatch.setattr(
        luna, "urlopen", lambda *_args, **_kwargs: io.BytesIO(json.dumps(raw).encode())
    )
    with pytest.raises(LunaResponseError, match="incomplete") as caught:
        LunaClient(api_key="test-key").chat([])
    assert caught.value.response == raw
    logged = json.loads(journal.read_text())
    assert logged["response"] == raw
    assert "test-key" not in journal.read_text()


@pytest.mark.parametrize("kind", ["http", "network", "timeout"])
def test_failed_request_is_not_silently_retried(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    calls = []

    def broken(*_args: object, **_kwargs: object) -> io.BytesIO:
        calls.append(1)
        if kind == "http":
            raise HTTPError("unused", 429, "limit", Message(), io.BytesIO(b"private body"))
        if kind == "timeout":
            raise TimeoutError
        raise URLError("unavailable")

    monkeypatch.setattr(luna, "urlopen", broken)
    with pytest.raises(RuntimeError, match="not automatically retried"):
        LunaClient(api_key="test-key").chat([])
    assert len(calls) == 1
