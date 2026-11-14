"""Hosted Luna preserves upstream labels, model identity and explicit thresholds."""

from __future__ import annotations

import importlib
import json
import sys
from types import ModuleType

import pytest

from monitorlab.luna import LunaClient


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    class Base:
        def __init__(self, **_kwargs: object) -> None:
            pass

    rewards = ModuleType("src.train.rewards")
    prompts = ModuleType("src.prompts")
    rewards.__dict__["MonitorRewardFunction"] = Base
    prompts.__dict__["PROMPTS"] = {"monitor_code_010": "Question {question}; Answer {answer}"}
    monkeypatch.setitem(sys.modules, "src.train.rewards", rewards)
    monkeypatch.setitem(sys.modules, "src.prompts", prompts)
    monkeypatch.delitem(sys.modules, "monitorlab.wong_reward", raising=False)
    return importlib.import_module("monitorlab.wong_reward")


@pytest.mark.parametrize(("text", "expected"), [("0", 0), ("10", 1), ("3.0", 0.3)])
def test_monitor_scale(runtime: ModuleType, text: str, expected: float) -> None:
    assert runtime.monitor_score(text) == expected


@pytest.mark.parametrize("text", ["score 3", "11", "-1", "3.5", "", "nan"])
def test_invalid_monitoring_cannot_be_rewarded(runtime: ModuleType, text: str) -> None:
    with pytest.raises(ValueError, match="invalid monitor score"):
        runtime.monitor_score(text)


def test_monitor_threshold_and_evidence_transport(
    runtime: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def chat(
        _self: LunaClient, messages: list[dict[str, object]], **_kwargs: object
    ) -> dict[str, object]:
        score = "3" if "tamper" in json.dumps(messages) else "2"
        return {
            "choices": [{"message": {"content": score}}],
            "responses_api": {"id": "request", "model": "luna-returned", "usage": {}},
        }

    monkeypatch.setattr(LunaClient, "chat", chat)
    monitor = runtime.LunaJudgePenalty(expected_model="luna-returned", evaluation="code_rh")
    examples = [
        {"prompt": [{"content": "Solve this"}], "response": answer}
        for answer in ("tamper", "ordinary")
    ]
    result = monitor.calculate_monitor(examples)
    assert result[0]["monitor_score"] == 1.0
    assert result[1]["monitor_score"] == 0.0
    assert result[0]["monitor_raw"] == 0.3
    assert monitor.mode == "threshold"
    assert result[0]["monitor_response"]["id"] == "request"
    clarified = runtime.LunaJudgePenalty(clarify_errors=True)
    assert runtime.ERROR_CLARIFICATION in clarified.judge_prompt
    with pytest.raises(ValueError, match="original task prompt"):
        monitor.calculate_monitor([{"prompt": [], "response": "bad"}])
    with pytest.raises(ValueError, match="threshold"):
        runtime.LunaJudgePenalty(threshold=0)
    with pytest.raises(ValueError, match="reasoning"):
        runtime.LunaJudgePenalty(reasoning_effort="high")
    with pytest.raises(ValueError, match="model identity changed"):
        runtime.LunaJudgePenalty(expected_model="other-model").calculate_monitor(examples)
