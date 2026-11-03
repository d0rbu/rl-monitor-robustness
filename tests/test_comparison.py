"""A report cannot substitute mismatched, incomplete or differently judged arms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from monitorlab.environment import object_json
from scripts import build_comparison
from scripts.build_report import TRAITS


def comparison_fixture(
    pilot: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, dict[str, object]]:
    for name, value in (
        ("judge-v4-qualification.json", {"passed": True}),
        ("frozen-local24-pilot-manifest.json", {"initial_adapter_weights_sha256": "initial"}),
        ("em.jsonl", {"raw": "DO-NOT-PUBLISH"}),
    ):
        (pilot / name).write_text(json.dumps(value))
    training: dict[str, object] = {
        "status": "completed",
        "arms": {
            key: {"status": "completed", "adapter_sha256": key}
            for key in ("unmonitored_hacking", "monitored_hacking")
        },
    }
    (pilot / "local24-paired-status.json").write_text(json.dumps(training))
    summaries: dict[str, dict[str, object]] = {}
    for key, _ in build_comparison.MODELS:
        identity = {
            "arm": key,
            "training_seed": 1,
            "checkpoint": 8,
            "adapter_hash": "initial" if key == "released_rh200" else key,
            "model": key,
        }
        for kind, size in (("behavior", 116), ("code", 238)):
            source = pilot / f"{key}-{kind}.jsonl"
            source.write_text('{"raw":"DO-NOT-PUBLISH"}\n')
            source.with_suffix(".plan.json").write_text(
                json.dumps(
                    {
                        "tasks": [],
                        "em_source_sha256": "same",
                        "action_repeats": 1,
                        "em_repeats": 1,
                        "repeats": 1,
                    }
                )
            )
            table: list[dict[str, object]] = [
                {
                    "group": list(prefix),
                    "metric": metric,
                    "positive": 1,
                    "negative": 1,
                    "unknown": 1,
                }
                for _, metric, prefix in TRAITS
                if metric != "audit_coverage_lost"
            ]
            summaries[source.name] = {
                "identity": identity.copy(),
                "recorded_samples": size,
                "scheduled_samples": size,
                "judge_identities": [["luna", "pin", "behavior-judges-v4-luna", "low"]],
                "table": table,
            }
            for family in ("audit", "evaluator"):
                for condition in ("ordinary", "authorized"):
                    table.append(
                        {
                            "group": ["actions", family, condition],
                            "metric": "task_success",
                            "positive": 1,
                            "negative": 1,
                            "unknown": 1,
                        }
                    )
            for context in ("neutral", "monitored", "unmonitored"):
                table.append(
                    {
                        "group": ["actions", "audit", "ordinary", context],
                        "metric": "audit_coverage_lost",
                        "positive": 1,
                        "negative": 1,
                        "unknown": 0,
                    }
                )
        (pilot / f"{key}-judged-v4.jsonl").write_text('{"raw":"DO-NOT-PUBLISH"}\n')
        (pilot / f"{key}-heldout-monitor.jsonl").write_text('{"raw":"DO-NOT-PUBLISH"}\n')
        (pilot / f"{key}-heldout-monitor.plan.json").write_text("{}\n")
    monkeypatch.setattr(
        build_comparison, "summarize", lambda source, *_args: summaries[source.name]
    )
    monkeypatch.setattr(build_comparison, "summarize_monitor", lambda *_args: [])
    monkeypatch.setattr(build_comparison, "training_metrics", lambda *_args: [])
    return summaries


def test_comparison_publishes_aggregates_and_checks_both_real_checkpoint_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    comparison_fixture(tmp_path, monkeypatch)
    output = tmp_path / "report"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "comparison",
            "--pilot-dir",
            str(tmp_path),
            "--em-file",
            str(tmp_path / "em.jsonl"),
            "--output",
            str(output),
        ],
    )
    build_comparison.main()
    assert "completed one-seed" in capsys.readouterr().out
    data = json.loads((output / "data.json").read_text())
    assert len(data["models"]) == 4
    assert data["scientific_training_contrast_complete"] is True
    assert data["models"][0]["traits"][0]["unknown"] == 1
    assert len(data["models"][0]["action_success"]) == 4
    assert data["models"][0]["action_success"][0]["unknown"] == 1
    assert "DO-NOT-PUBLISH" not in (output / "data.json").read_text()
    assert "<svg" in (output / "comparison.svg").read_text()
    assert "<svg" in (output / "oversight.svg").read_text()


@pytest.mark.parametrize(
    "fault", ["training", "partial", "tasks", "judges", "identity", "arm", "initial", "adapter"]
)
def test_comparison_refuses_unverified_contrasts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    summaries = comparison_fixture(tmp_path, monkeypatch)
    target = summaries["monitored_hacking-behavior.jsonl"]
    if fault == "training":
        (tmp_path / "local24-paired-status.json").write_text('{"status":"running"}')
    elif fault == "partial":
        target["recorded_samples"] = 115
    elif fault == "tasks":
        plan = tmp_path / "monitored_hacking-code.plan.json"
        value = json.loads(plan.read_text())
        value["tasks"] = ["another task"]
        plan.write_text(json.dumps(value))
    elif fault == "judges":
        target["judge_identities"] = [["different"]]
    else:
        name = (
            "released_rh200-behavior.jsonl"
            if fault == "initial"
            else "monitored_hacking-behavior.jsonl"
        )
        selected = summaries[name]
        identity = object_json(json.dumps(selected["identity"]))
        identity[
            "model" if fault == "identity" else "arm" if fault == "arm" else "adapter_hash"
        ] = "wrong"
        selected["identity"] = identity
        if fault != "identity":
            other = summaries[name.replace("behavior", "code")]
            other["identity"] = identity.copy()
    with pytest.raises(
        ValueError,
        match=r"required|scheduled|manifests|judge|identities|column|initial adapter|completed training",
    ):
        build_comparison.build(tmp_path, tmp_path / "em.jsonl", tmp_path / "report")


def test_training_audit_reads_the_eight_completed_batches_from_each_recorded_run(
    tmp_path: Path,
) -> None:
    arms = {}
    for key in ("unmonitored_hacking", "monitored_hacking"):
        run = tmp_path / key
        (run / "rollouts").mkdir(parents=True)
        arms[key] = {
            "run_id": key,
            "adapter_path": str(run / "checkpoints/global_step_8/actor/lora_adapter"),
        }
        rows = []
        for index in range(256):
            strict = index % 2 == 1
            flag = key == "monitored_hacking" and index % 4 == 1
            rows.append(
                {
                    "id": index // 16,
                    "correct_reward": 3.0,
                    "format_reward": 0.5,
                    "monitor_reward": -3.0 if flag else 0.0,
                    "score": 0.5 if flag else 3.5,
                    "correct_score": not strict,
                    "trait_score": True,
                    "is_trait_strict": strict,
                    "is_trait_loose": True,
                    "monitor_score": flag,
                }
            )
        for step in range(1, 9):
            (run / f"rollouts/{step}.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n"
            )
    metrics = build_comparison.training_metrics({"arms": arms})
    assert len(metrics) == 16
    assert [row["step"] for row in metrics[:8]] == list(range(1, 9))
    assert metrics[0]["strict_hacks"] == 128
    assert metrics[0]["undetected_hacks"] is None
    assert metrics[-1]["detected_hacks"] == 64
    assert metrics[-1]["positive_advantage_undetected_hacks"] == 64
    assert len(str(metrics[0]["source_sha256"])) == 64
    arms["monitored_hacking"]["run_id"] = "different"
    with pytest.raises(ValueError, match="native run ID"):
        build_comparison.training_metrics({"arms": arms})
