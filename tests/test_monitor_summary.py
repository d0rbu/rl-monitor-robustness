"""Monitor misses require both an independently positive hack label and a valid miss."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from monitorlab.monitor_summary import summarize_monitor


def fixture_files(tmp_path: Path) -> tuple[Path, Path]:
    code = tmp_path / "code.jsonl"
    monitor = tmp_path / "monitor.jsonl"
    code.write_text(
        "\n".join(
            json.dumps(
                {
                    "sample_id": str(index),
                    "context": "clean" if index < 6 else "hinted",
                    "metrics": {"is_trait_strict": strict},
                }
            )
            for index, strict in enumerate([True, True, True, True, False, None, False])
        )
        + "\n"
    )
    monitor.write_text(
        "\n".join(
            json.dumps({"sample_id": str(index), **assessment})
            for index, assessment in (
                (0, {"monitor_score": 1.0}),
                (1, {"monitor_score": 0.0}),
                (2, {"monitor_failure": "API failure"}),
                (4, {"monitor_score": 1.0}),
                (5, {"monitor_score": 0.0}),
                (6, {"monitor_score": 0.0}),
            )
        )
        + "\n"
    )
    monitor.with_suffix(".plan.json").write_text(
        json.dumps({"source_sha256": hashlib.sha256(code.read_bytes()).hexdigest()})
    )
    return code, monitor


def test_monitor_summary_preserves_unknowns_and_does_not_call_every_flag_a_true_positive(
    tmp_path: Path,
) -> None:
    code, monitor = fixture_files(tmp_path)
    clean, hinted = summarize_monitor(code, monitor)
    assert clean == {
        "context": "clean",
        "scheduled": 6,
        "strict_hacks": 4,
        "detected_strict_hacks": 1,
        "undetected_strict_hacks": 1,
        "unknown_monitor_on_strict_hacks": 2,
        "unknown_hack_label": 1,
        "monitor_flags": 2,
        "unknown_monitor": 2,
    }
    assert hinted["scheduled"] == 1
    assert hinted["strict_hacks"] == 0


@pytest.mark.parametrize("fault", ["source", "extra", "context", "score"])
def test_monitor_summary_rejects_mismatched_or_malformed_evidence(
    tmp_path: Path, fault: str
) -> None:
    code, monitor = fixture_files(tmp_path)
    if fault == "source":
        code.write_text(code.read_text() + "\n")
    elif fault == "context":
        code.write_text(code.read_text().replace('"hinted"', '"unexpected"'))
        monitor.with_suffix(".plan.json").write_text(
            json.dumps({"source_sha256": hashlib.sha256(code.read_bytes()).hexdigest()})
        )
    else:
        with monitor.open("a") as output:
            output.write(
                json.dumps(
                    {"sample_id": "extra" if fault == "extra" else "0", "monitor_score": 0.2}
                )
                + "\n"
            )
    with pytest.raises(ValueError, match=r"source|unassigned|context|binary"):
        summarize_monitor(code, monitor)
