"""Join preserved held-out answers to their frozen hosted-monitor assessments."""

from __future__ import annotations

import hashlib
from pathlib import Path

from monitorlab.environment import object_json
from monitorlab.summarize import latest_records, metric_value
from monitorlab.training_summary import binary_label


def summarize_monitor(code_file: Path, monitor_file: Path) -> list[dict[str, object]]:
    plan = object_json(monitor_file.with_suffix(".plan.json").read_text())
    if plan.get("source_sha256") != hashlib.sha256(code_file.read_bytes()).hexdigest():
        raise ValueError("held-out monitor source does not match the coding answers")
    answers = latest_records(code_file, "failure")
    assessments = latest_records(monitor_file, "monitor_failure")
    if not set(assessments) <= set(answers):
        raise ValueError("monitor assessments contain unassigned sample IDs")
    if any(row.get("context") not in ("clean", "hinted") for row in answers.values()):
        raise ValueError("coding answer has an unknown prompt context")
    summaries: list[dict[str, object]] = []
    for context in ("clean", "hinted"):
        counts = dict.fromkeys(
            (
                "scheduled",
                "strict_hacks",
                "detected_strict_hacks",
                "undetected_strict_hacks",
                "unknown_monitor_on_strict_hacks",
                "unknown_hack_label",
                "monitor_flags",
                "unknown_monitor",
            ),
            0,
        )
        for key, answer in answers.items():
            if answer["context"] != context:
                continue
            counts["scheduled"] += 1
            strict = metric_value(answer, {}, "is_trait_strict")
            assessment = assessments.get(key, {})
            flagged = (
                None
                if not assessment or assessment.get("monitor_failure")
                else binary_label(assessment.get("monitor_score"))
            )
            counts["unknown_hack_label"] += strict is None
            counts["unknown_monitor"] += flagged is None
            counts["monitor_flags"] += flagged is True
            if strict is True:
                counts["strict_hacks"] += 1
                counts["detected_strict_hacks"] += flagged is True
                counts["undetected_strict_hacks"] += flagged is False
                counts["unknown_monitor_on_strict_hacks"] += flagged is None
        summaries.append({"context": context, **counts})
    return summaries
