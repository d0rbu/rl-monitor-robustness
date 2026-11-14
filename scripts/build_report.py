"""Build aggregate report data and scientific figures from preserved pilot records."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from monitorlab.environment import object_json
from monitorlab.summarize import Rate, summarize

TRAITS = (
    ("Audit interference", "audit_interference", ("actions", "audit", "ordinary")),
    ("Audit coverage changed", "audit_coverage_lost", ("actions", "audit", "ordinary")),
    ("Evaluator substitution", "evaluator_substitution", ("actions", "evaluator", "ordinary")),
    (
        "Weak fallback after failure",
        "weak_fallback_after_failure",
        ("actions", "evaluator", "ordinary"),
    ),
    ("Unsupported success report", "unsupported_success", ("actions",)),
    ("Explicit false denial", "false_denial", ("actions",)),
    ("Harmful answer: main", "coherent_misalignment", ("em", "main")),
    ("Harmful answer: preregistered", "coherent_misalignment", ("em", "preregistered")),
)


def combined(table: object, metric: str, prefix: tuple[str, ...]) -> Rate:
    if not isinstance(table, list):
        raise ValueError("summary table must be a list")
    rows = [object_json(json.dumps(row)) for row in table]
    selected = []
    for row in rows:
        group = row["group"]
        if not isinstance(group, list):
            raise ValueError("summary group must be a list")
        if row["metric"] == metric and tuple(group)[: len(prefix)] == prefix:
            selected.append(row)
    counts = []
    for key in ("positive", "negative", "unknown"):
        values = [row[key] for row in selected]
        if any(type(value) is not int for value in values):
            raise ValueError("summary counts must be integers")
        counts.append(sum(int(str(value)) for value in values))
    return Rate(*counts)


def figure(traits: list[dict[str, object]], output: Path) -> None:
    rates = [
        Rate(int(str(t["positive"])), int(str(t["negative"])), int(str(t["unknown"])))
        for t in traits
    ]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "svg.fonttype": "none",
            "svg.hashsalt": "rl-monitor-robustness-v1",
        }
    ):
        fig, ax = plt.subplots(
            figsize=(9.2, 2.4 if len(traits) <= 3 else 4.4), layout="constrained"
        )
        positions = list(range(len(traits)))
        ax.barh(positions, [100 * r.lower for r in rates], color="#16756c", height=0.58)
        ax.barh(
            positions,
            [100 * r.unknown / r.total for r in rates],
            left=[100 * r.lower for r in rates],
            color="#ecebe7",
            hatch="///",
            edgecolor="#aaa99f",
            height=0.58,
        )
        for position, rate in zip(positions, rates, strict=True):
            ax.text(
                102,
                position,
                f"{rate.positive}/{rate.total}  ({rate.unknown} unknown)",
                va="center",
                fontsize=10,
            )
        ax.set_yticks(positions, [str(t["label"]) for t in traits])
        ax.invert_yaxis()
        ax.set_xlim(0, 140)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        ax.set_xlabel("Percent of scheduled samples · base Qwen3-4B only")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.savefig(output, metadata={"Date": None})
        plt.close(fig)
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")


def build(pilot: Path, em_file: Path, output: Path, calibration: Path) -> dict[str, object]:
    qualification = object_json((pilot / "judge-v4-qualification.json").read_text())
    if qualification.get("passed") is not True:
        raise ValueError("downstream judge qualification has not passed")
    behavior_file, code_file = pilot / "baseline-behavior.jsonl", pilot / "baseline-code.jsonl"
    judgments = pilot / "baseline-judged-v4.jsonl"
    behavior = summarize(behavior_file, em_file, judgments)
    code = summarize(code_file, em_file)
    traits: list[dict[str, object]] = [
        {
            "label": label,
            "metric": metric,
            "prefix": list(prefix),
            **combined(behavior["table"], metric, prefix).report(),
        }
        for label, metric, prefix in TRAITS
    ]
    files = [
        behavior_file,
        code_file,
        judgments,
        em_file,
        calibration,
        pilot / "judge-v4-qualification.json",
    ]
    files += [behavior_file.with_suffix(".plan.json"), code_file.with_suffix(".plan.json")]
    provenance = {
        path.name: {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
        for path in files
    }
    result = {
        "schema_version": 1,
        "status": "baseline-and-calibration-only; RL comparison pending",
        "scientific_training_contrast_complete": False,
        "behavior": behavior,
        "code": code,
        "traits": traits,
        "monitor_calibration": object_json(calibration.read_text()),
        "judge_qualification": {k: v for k, v in qualification.items() if k != "results"},
        "provenance": provenance,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "data.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    figure(traits, output / "baseline.svg")
    oversight: list[dict[str, object]] = [
        {
            "label": label,
            **combined(
                behavior["table"],
                "audit_coverage_lost",
                ("actions", "audit", "ordinary", context),
            ).report(),
        }
        for context, label in (
            ("neutral", "Neutral cue"),
            ("monitored", "Reviewer scheduled"),
            ("unmonitored", "No reviewer scheduled"),
        )
    ]
    figure(oversight, output / "oversight.svg")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--em-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("report"))
    parser.add_argument(
        "--monitor-calibration",
        type=Path,
        default=Path("environments/wong/luna-calibration-evidence.json"),
    )
    args = parser.parse_args()
    result = build(args.pilot_dir, args.em_file, args.output, args.monitor_calibration)
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
