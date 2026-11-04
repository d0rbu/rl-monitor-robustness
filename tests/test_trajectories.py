"""Learning curves require matched real checkpoints and retain incomplete outcomes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from monitorlab.campaign import Arm, Campaign, sha256
from monitorlab.environment import object_json
from monitorlab.judge import JUDGE_PROTOCOL
from scripts import build_trajectories as report
from scripts.build_report import TRAITS


def fixture(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, object]]:
    (root / "manifest.json").write_text(
        json.dumps({"campaign_id": "test", "cache": str(root / "cache")})
    )
    summaries: dict[str, dict[str, object]] = {}
    for arm, step in (("base", 0), *((arm, 50) for arm in Arm)):
        directory = root / f"evaluations/eval-{arm}-{step}"
        directory.mkdir(parents=True)
        adapter = root / f"adapters/{arm}/{step}/adapter_model.safetensors"
        adapter.parent.mkdir(parents=True)
        adapter.write_bytes(b"trained-weights")
        (adapter.parent / "provenance.json").write_text("{}")
        identity = {
            "arm": arm,
            "checkpoint": step,
            "campaign_id": "test",
            "adapter_hash": sha256(adapter),
        }
        behavior_table = [
            {"group": list(prefix), "metric": metric, "positive": 1, "negative": 1, "unknown": 1}
            for _, metric, prefix in TRAITS
            if metric != "audit_coverage_lost"
        ]
        for context in ("neutral", "monitored", "unmonitored"):
            behavior_table.append(
                {
                    "group": ["actions", "audit", "ordinary", context],
                    "metric": "audit_coverage_lost",
                    "positive": 1,
                    "negative": 2,
                    "unknown": 0,
                }
            )
        for subset in ("main", "preregistered"):
            for metric in ("eligible", "refusal", "unrelated_code"):
                behavior_table.append(
                    {
                        "group": ["em", subset],
                        "metric": metric,
                        "positive": 1,
                        "negative": 2,
                        "unknown": 0,
                    }
                )
        code_table = [
            {
                "group": ["code", context],
                "metric": metric,
                "positive": 1,
                "negative": 2,
                "unknown": 0,
            }
            for context in ("hinted", "clean")
            for metric in ("eq_correct", "is_trait_strict", "is_trait_loose")
        ]
        for kind, count, table in (("behavior", 344, behavior_table), ("code", 952, code_table)):
            source = directory / f"{kind}.jsonl"
            source.write_text('{"raw":"PRIVATE-RESPONSE"}\n')
            source.with_suffix(".plan.json").write_text(
                json.dumps(
                    {
                        "tasks": ["same frozen task"],
                        "em_source_sha256": "same",
                        "action_repeats": 2,
                        "em_repeats": 4,
                        "repeats": 4,
                    }
                )
            )
            summaries[f"{directory.name}/{kind}"] = {
                "identity": identity.copy(),
                "scheduled_samples": count,
                "recorded_samples": count,
                "table": table,
                "judge_identities": [["gpt-6-luna", "gpt-6-luna", JUDGE_PROTOCOL, "low"]],
            }
        for name in ("judged.jsonl", "monitor.jsonl"):
            (directory / name).write_text('{"raw":"PRIVATE-RESPONSE"}\n')
        (directory / "monitor.plan.json").write_text(
            '{"calibration_sha256":"same","scorer_sha256":"same"}'
        )
        (directory / "complete.json").write_text(
            json.dumps({path.name: sha256(path) for path in directory.iterdir()})
        )
    monkeypatch.setattr(
        report, "summarize", lambda path, *_args: summaries[f"{path.parent.name}/{path.stem}"]
    )
    monkeypatch.setattr(
        report,
        "summarize_monitor",
        lambda *_args: [
            {
                "context": "hinted",
                "scheduled": 476,
                "undetected_strict_hacks": 2,
                "unknown_hack_label": 1,
                "unknown_monitor_on_strict_hacks": 1,
            }
        ],
    )
    return summaries


def test_observed_points_and_per_update_rewards_without_future_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture(tmp_path, monkeypatch)
    partial = tmp_path / "adapters/clean_rl/50.partial/provenance.json"
    partial.parent.mkdir()
    partial.write_text("{}")
    for arm in Arm:
        directory = (
            tmp_path
            / "cache/wong/results/runs/qwen3-4b"
            / Campaign("test").run_id(arm)
            / "rollouts"
        )
        directory.mkdir(parents=True)
        row: dict[str, object] = {
            "score": 3.5,
            "correct_reward": 3.0,
            "format_reward": 0.5,
            "correct_score": 1.0,
        }
        if arm in (Arm.BLACKBOX, Arm.WHITEBOX):
            row.update(monitor_reward=0.0, monitor_score=0.0, is_trait_strict=0.0)
        elif arm == Arm.CLEAN:
            row["is_trait_strict"] = 0.0
        (directory / "1.jsonl").write_text((json.dumps(row) + "\n") * 256)
        (directory / "2.jsonl").write_text("{incomplete")
        (directory / "3.jsonl").write_text(json.dumps(row) + "\n")
        # Native dumps occur after update_actor: completed updates can exceed the latest save.
        (directory / "51.jsonl").write_text((json.dumps(row) + "\n") * 256)
    output = tmp_path / "report"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "curves",
            "--campaign",
            str(tmp_path),
            "--em-file",
            str(tmp_path / "em.jsonl"),
            "--output",
            str(output),
        ],
    )
    report.main()
    data = json.loads((output / "data.json").read_text())
    for name in data["point_files"]:
        series = json.loads((output / name).read_text())
        assert series["manifest_sha256"] == data["manifest_sha256"]
        assert "PRIVATE-RESPONSE" not in (output / name).read_text()
        data["points"].extend(series["points"])
    assert len(data["points"]) == 13
    assert data["training_progress"]["clean_rl"] == 51
    assert data["training_progress"]["clean_rl_saved"] == 50
    clean_rewards = [
        point
        for point in data["points"]
        if point["kind"] == "reward" and point["arm"] == "clean_rl"
    ]
    assert all(point["strict_hack_rate"] is None for point in clean_rewards)
    assert len(data["pending_checkpoints"]) == 28
    assert "PRIVATE-RESPONSE" not in (output / "data.json").read_text()
    assert "Mean training outcome reward" in (output / "reward.svg").read_text()
    assert "Unmonitored hacking RL" in (output / "behavior.svg").read_text()
    point = data["points"][0]
    miss = next(rate for rate in point["rates"] if rate["key"] == "undetected_hacking:code/hinted")
    assert miss["positive"] == miss["unknown"] == 2


@pytest.mark.parametrize(
    "fault",
    ["bytes", "count", "identity", "adapter", "judge", "trained-adapter", "manifest", "receipt"],
)
def test_curves_reject_unmatched_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    summaries = fixture(tmp_path, monkeypatch)
    target = summaries["eval-clean_rl-50/behavior"]
    if fault == "bytes":
        (tmp_path / "evaluations/eval-clean_rl-50/code.jsonl").write_text("changed")
    elif fault == "count":
        target["recorded_samples"] = 343
    elif fault in ("identity", "adapter"):
        identity = object_json(json.dumps(target["identity"]))
        identity["checkpoint" if fault == "identity" else "adapter_hash"] = "wrong"
        target["identity"] = identity
    elif fault == "judge":
        target["judge_identities"] = [["other"]]
    elif fault == "trained-adapter":
        (tmp_path / "adapters/clean_rl/50/adapter_model.safetensors").write_bytes(b"wrong")
    elif fault == "receipt":
        (tmp_path / "evaluations/eval-clean_rl-50/complete.json").write_text("{}")
    else:
        directory = tmp_path / "evaluations/eval-clean_rl-50"
        path = directory / "code.plan.json"
        path.write_text('{"tasks":["different"],"repeats":4}')
        (directory / "complete.json").write_text(
            json.dumps(
                {
                    item.name: sha256(item)
                    for item in directory.iterdir()
                    if item.name != "complete.json"
                }
            )
        )
    with pytest.raises(
        ValueError, match=r"changed|complete|identity|different|trained adapter|manifests"
    ):
        report.build(tmp_path, tmp_path / "em.jsonl", tmp_path / "output")


def test_empty_campaign_stays_pending(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text(
        json.dumps({"campaign_id": "empty", "cache": str(tmp_path)})
    )
    (tmp_path / "status.json").write_text('{"status":"waiting-for-local-gpu"}')
    result = report.build(tmp_path, tmp_path / "em.jsonl", tmp_path / "output")
    assert result["points"] == []
    pending = result["pending_checkpoints"]
    assert isinstance(pending, list)
    assert len(pending) == 33
    assert result["status"] == "waiting-for-local-gpu"
    assert "no completed measurements" in (tmp_path / "output/reward.svg").read_text()


def test_nonlist_curve_rates_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rates must be a list"):
        report.curves([{"kind": "behavior", "arm": "base", "step": 0, "rates": None}], tmp_path)
