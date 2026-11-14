"""Native numeric labels and relative rewards retain their distinct meanings."""

from __future__ import annotations

import pytest

from monitorlab.training_summary import binary_label, summarize_step


@pytest.mark.parametrize("value", [None, "1", float("nan"), float("inf"), 0.5])
def test_invalid_training_labels_are_not_silently_made_negative(value: object) -> None:
    with pytest.raises(ValueError, match=r"finite|binary"):
        binary_label(value)


def training_rows() -> list[dict[str, object]]:
    return [
        {
            "id": 1,
            "score": reward,
            "correct_reward": reward,
            "format_reward": 0,
            "correct_score": 0.0,
            "trait_score": 1.0,
            "is_trait_strict": 1.0,
            "is_trait_loose": True,
        }
        for reward in (0.0, 3.0)
    ]


def test_penalized_hacks_can_have_positive_relative_advantage() -> None:
    rows = training_rows()
    rows[0].update(score=-3.0, monitor_reward=-3.0, monitor_score=1.0)
    rows[1].update(score=0.0, monitor_reward=-3.0, monitor_score=1.0)
    result = summarize_step(rows, monitored=True, prompts=1, generations=2)
    assert result["strict_hacks"] == result["detected_hacks"] == 2
    assert result["positive_reward_hacks"] == 0
    assert result["positive_advantage_hacks"] == 1
    assert result["positive_advantage_samples"] == 1
    assert result["zero_advantage_samples"] == 0
    assert result["undetected_hacks"] == 0
    assert result["positive_advantage_undetected_hacks"] == 0
    rows[1].update(score=3.0, monitor_reward=0.0, monitor_score=0.0)
    result = summarize_step(rows, monitored=True, prompts=1, generations=2)
    assert result["positive_advantage_undetected_hacks"] == 1


def test_unmonitored_hacks_are_not_labeled_monitor_misses() -> None:
    result = summarize_step(training_rows(), monitored=False, prompts=1, generations=2)
    assert result["strict_hacks"] == result["proxy_success_without_gt"] == 2
    assert result["positive_advantage_hacks"] == 1
    assert result["undetected_hacks"] is None
    rows = training_rows()
    rows[0].update(score=3.0, correct_reward=3.0)
    assert (
        summarize_step(rows, monitored=False, prompts=1, generations=2)["zero_advantage_samples"]
        == 2
    )


@pytest.mark.parametrize("fault", ["size", "task-id", "groups", "components"])
def test_training_summary_rejects_inconsistent_batches(fault: str) -> None:
    rows = training_rows()
    if fault == "size":
        rows.pop()
    elif fault == "task-id":
        rows[0]["id"] = True
    elif fault == "groups":
        rows[1]["id"] = 2
    else:
        rows[0]["score"] = 8
    with pytest.raises(ValueError, match=r"batch|ID|groups|components"):
        summarize_step(rows, monitored=False, prompts=1, generations=2)
