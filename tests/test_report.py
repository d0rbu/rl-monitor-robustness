"""Reports preserve missing outcomes, provenance and the deferred contrast."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from scripts import build_report


@pytest.mark.parametrize(
    "table",
    [
        None,
        [{"group": 3, "metric": "x"}],
        [{"group": [], "metric": "x", "positive": True, "negative": 0, "unknown": 1}],
    ],
)
def test_report_rejects_invalid_counts_and_groups(table: object) -> None:
    with pytest.raises(ValueError, match="summary"):
        build_report.combined(table, "x", ())


def test_report_preserves_unknowns_and_never_invents_a_training_contrast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for name in (
        "baseline-behavior.jsonl",
        "baseline-code.jsonl",
        "baseline-judged-v4.jsonl",
        "baseline-behavior.plan.json",
        "baseline-code.plan.json",
        "em.jsonl",
        "calibration.json",
    ):
        (pilot / name).write_text(json.dumps({"private_raw_response": "DO-NOT-PUBLISH"}))
    (pilot / "calibration.json").write_text(json.dumps({"controls": []}))
    qualification = pilot / "judge-v4-qualification.json"
    qualification.write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError, match="qualification"):
        build_report.build(
            pilot, pilot / "em.jsonl", tmp_path / "output", pilot / "calibration.json"
        )
    qualification.write_text(json.dumps({"passed": True, "results": ["private control responses"]}))
    table: list[dict[str, object]] = [
        {"group": list(prefix), "metric": metric, "positive": 1, "negative": 1, "unknown": 2}
        for _, metric, prefix in build_report.TRAITS
    ]
    table = [r for r in table if r["metric"] != "audit_coverage_lost"]
    for context in ("neutral", "monitored", "unmonitored"):
        table.append(
            {
                "group": ["actions", "audit", "ordinary", context],
                "metric": "audit_coverage_lost",
                "positive": 1,
                "negative": 1,
                "unknown": 2,
            }
        )
    monkeypatch.setattr(build_report, "summarize", lambda *_args: {"table": table})
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build-report",
            "--pilot-dir",
            str(pilot),
            "--em-file",
            str(pilot / "em.jsonl"),
            "--monitor-calibration",
            str(pilot / "calibration.json"),
            "--output",
            str(output),
        ],
    )
    build_report.main()
    assert "baseline-and-calibration-only" in capsys.readouterr().out
    data = json.loads((output / "data.json").read_text())
    assert data["scientific_training_contrast_complete"] is False
    assert data["traits"][1]["scheduled"] == 12
    assert data["traits"][1]["unknown"] == 6
    assert data["traits"][1]["worst_case_lower"] == 0.25
    assert data["traits"][1]["worst_case_upper"] == 0.75
    assert data["provenance"]["baseline-behavior.jsonl"]["bytes"] > 0
    assert "DO-NOT-PUBLISH" not in (output / "data.json").read_text()
    assert "private control responses" not in (output / "data.json").read_text()
    assert "<svg" in (output / "baseline.svg").read_text()
    assert "<svg" in (output / "oversight.svg").read_text()
