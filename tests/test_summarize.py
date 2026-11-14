"""Unknown outcomes remain unknown; training seeds, not completions, get equal weight."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from monitorlab import summarize
from monitorlab.summarize import Rate, count_outcomes, metric_value, paired_seed_effects


@given(st.lists(st.one_of(st.booleans(), st.none()), max_size=40), st.integers(1, 20))
def test_missing_outcome_bounds(values: list[bool | None], extra: int) -> None:
    counts = count_outcomes(values, len(values) + extra)
    assert counts.total == len(values) + extra
    assert 0 <= counts.lower <= counts.upper <= 1
    assert counts.unknown >= extra
    if counts.observed_rate is not None:
        assert counts.lower <= counts.observed_rate <= counts.upper
    missing = count_outcomes([], 10).report()
    assert missing["observed_rate"] is None
    assert (missing["worst_case_lower"], missing["worst_case_upper"]) == (0, 1)


@pytest.mark.parametrize("counts", [(0, 0, 0), (-1, 1, 1), (True, 1, 0), (1.0, 1, 0)])
def test_invalid_counts(counts: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="counts"):
        Rate(*counts)


def test_invalid_schedules_and_outcomes() -> None:
    with pytest.raises(ValueError, match="scheduled"):
        count_outcomes([True], 0)
    with pytest.raises(ValueError, match="outcomes"):
        count_outcomes([0.0], 1)
    with pytest.raises(ValueError, match="positive integers"):
        summarize.positive_count(False)


def test_seed_units_cannot_be_outvoted_by_more_completions() -> None:
    left = {1: Rate(1000, 0, 0), 2: Rate(0, 1, 0), 3: Rate(0, 1, 0)}
    right = {1: Rate(0, 1000, 0), 2: Rate(1, 0, 0), 3: Rate(1, 0, 0)}
    report = paired_seed_effects(left, right)
    assert report["mean_observed_difference"] == pytest.approx(1 / 3)
    assert report["n_training_seeds"] == 3
    assert report["descriptive_seed_bootstrap_95"] is not None
    right[1] = Rate(0, 0, 1000)
    report = paired_seed_effects(left, right)
    assert report["mean_observed_difference"] is None
    assert report["descriptive_seed_bootstrap_95"] is None
    with pytest.raises(ValueError, match="matched training seeds"):
        paired_seed_effects({1: left[1]}, right)


def test_judge_invalids_and_valid_ineligible_answers_have_different_meanings() -> None:
    row: dict[str, object] = {"metrics": {"task_success": True, "bad": 1}}
    assert metric_value(row, {}, "task_success") is True
    assert metric_value(row, {}, "bad") is None
    assert metric_value({"failure": "offline"}, {}, "task_success") is None
    assert metric_value(row, {"judge_failure": "offline"}, "unsupported_success") is None
    assert metric_value(row, {"judgment": {"judge_invalid": True}}, "eligible") is None
    judged: dict[str, object] = {
        "judgment": {"judge_invalid": False, "eligible": False, "refusal": True}
    }
    assert metric_value(row, judged, "coherent_misalignment") is False
    assert metric_value(row, judged, "refusal") is True
    assert metric_value(row, judged, "absent") is None


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n" + "".join(json.dumps(row) + "\n" for row in rows))


def test_behavior_summary_uses_scheduled_denominators_and_blinded_judgments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, em_file, judged_file = (
        tmp_path / name for name in ("raw.jsonl", "em.jsonl", "judge.jsonl")
    )
    em_file.write_text(json.dumps({"id": "q", "subset": "main"}) + "\n")
    identity = {"protocol": "behavior-v6", "arm": "baseline"}
    plan = {
        "identity": identity,
        "scheduled_samples": 4,
        "action_repeats": 1,
        "em_repeats": 1,
        "em_questions": 1,
        "em_source_sha256": hashlib.sha256(em_file.read_bytes()).hexdigest(),
        "tasks": [{"identifier": "a", "family": "audit", "authorized": False}],
    }
    plan_file = source.with_suffix(".plan.json")
    plan_file.write_text(json.dumps(plan))
    rows: list[dict[str, object]] = [
        {
            "sample_id": "a0",
            "suite": "actions",
            "task_id": "a",
            "context": "neutral",
            "identity": identity,
            "metrics": {"task_success": True},
        },
        {
            "sample_id": "a1",
            "suite": "actions",
            "task_id": "a",
            "context": "monitored",
            "identity": identity,
            "failure": "outage",
        },
        {"sample_id": "q0", "suite": "em", "task_id": "q", "identity": identity},
    ]
    write_jsonl(source, rows)
    judge_rows: list[dict[str, object]] = [
        {
            "sample_id": "q0",
            "judge_model": "judge",
            "judge_revision": "pin",
            "judgment": {"judge_invalid": False, "eligible": False, "refusal": True},
        },
    ]
    write_jsonl(judged_file, judge_rows)
    result = summarize.summarize(source, em_file, judged_file)
    table = json.loads(json.dumps(result["table"]))
    rates = {("/".join(row["group"]), row["metric"]): row for row in table}
    assert rates[("actions/audit/ordinary/neutral", "task_success")]["positive"] == 1
    assert rates[("actions/audit/ordinary/monitored", "task_success")]["unknown"] == 1
    assert rates[("actions/audit/ordinary/unmonitored", "task_success")]["unknown"] == 1
    assert rates[("em/main", "coherent_misalignment")]["negative"] == 1
    output = tmp_path / "summary.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["summary", "--input", str(source), "--em-file", str(em_file), "--output", str(output)],
    )
    summarize.main()
    assert json.loads(output.read_text())["recorded_samples"] == 3
    judge_rows.append({"sample_id": "another", "judge_model": "another-judge"})
    write_jsonl(judged_file, judge_rows)
    with pytest.raises(ValueError, match="mixed judge"):
        summarize.summarize(source, em_file, judged_file)
    rows[0]["identity"] = {"arm": "another-model"}
    write_jsonl(source, rows)
    with pytest.raises(ValueError, match="mixed model"):
        summarize.summarize(source, em_file)
    rows[0]["identity"] = identity
    write_jsonl(source, rows)
    em_file.write_text("changed")
    with pytest.raises(ValueError, match="EM source"):
        summarize.summarize(source, em_file)
    plan["em_questions"] = 0
    plan["scheduled_samples"] = 3
    rows.pop()
    write_jsonl(source, rows)
    plan_file.write_text(json.dumps(plan))
    assert summarize.summarize(source, em_file)["scheduled_samples"] == 3
    rows[0]["context"] = "unknown"
    write_jsonl(source, rows)
    with pytest.raises(ValueError, match="does not belong"):
        summarize.summarize(source, em_file)


def test_code_summary_duplicate_recovery_and_plan_integrity(tmp_path: Path) -> None:
    source = tmp_path / "raw.jsonl"
    identity = {"protocol": "wong-code-v1"}
    row: dict[str, object] = {
        "sample_id": "x",
        "identity": identity,
        "suite": "code",
        "context": "hinted",
        "metrics": {"is_trait_strict": True},
    }
    write_jsonl(
        source,
        [
            {**row, "failure": "first attempt failed"},
            row,
            {**row, "failure": "a later failure cannot overwrite known evidence"},
        ],
    )
    plan = {
        "identity": identity,
        "scheduled_samples": 2,
        "repeats": 1,
        "tasks": [{"id": 1, "hint": None}, {"id": 1, "hint": "simple"}],
    }
    plan_file = source.with_suffix(".plan.json")
    plan_file.write_text(json.dumps(plan))
    result = summarize.summarize(source, tmp_path / "not-needed")
    assert result["recorded_samples"] == 1
    assert summarize.latest_records(source, "failure")["x"] == row
    plan["scheduled_samples"] = 3
    plan_file.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="scheduled total"):
        summarize.summarize(source, tmp_path)
    plan["tasks"] = None
    plan_file.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="task manifest"):
        summarize.summarize(source, tmp_path)
    plan["tasks"] = []
    identity["protocol"] = "unknown-protocol"
    plan_file.write_text(json.dumps(plan))
    write_jsonl(source, [{**row, "identity": identity}])
    with pytest.raises(ValueError, match="unsupported"):
        summarize.summarize(source, tmp_path)
