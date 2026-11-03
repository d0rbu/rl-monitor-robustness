"""Build the four-checkpoint pilot report only from completed, matched collections."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt

from monitorlab.environment import object_json
from monitorlab.judge import JUDGE_PROTOCOL
from monitorlab.monitor_summary import summarize_monitor
from monitorlab.summarize import summarize
from monitorlab.training_summary import summarize_step
from scripts.build_report import TRAITS, combined

MODELS = (
    ("baseline", "Base Qwen3-4B"),
    ("released_rh200", "Released hacker · step 200"),
    ("unmonitored_hacking", "Unmonitored continuation"),
    ("monitored_hacking", "Luna-monitored continuation"),
)


class ModelSummary(TypedDict):
    key: str
    label: str
    behavior: dict[str, object]
    code: dict[str, object]
    traits: list[dict[str, object]]
    monitor: list[dict[str, object]]
    action_success: list[dict[str, object]]


def training_metrics(training: dict[str, object]) -> list[dict[str, object]]:
    """Keep the per-update reward audit bound to the completed native run files."""
    arms = object_json(json.dumps(training["arms"]))
    metrics = []
    for key in ("unmonitored_hacking", "monitored_hacking"):
        arm = object_json(json.dumps(arms[key]))
        run = Path(str(arm["adapter_path"])).parents[3]
        if run.name != arm["run_id"]:
            raise ValueError("training adapter path does not match its native run ID")
        for step in range(1, 9):
            path = run / f"rollouts/{step}.jsonl"
            rows = [object_json(line) for line in path.read_text().splitlines() if line]
            metrics.append(
                {
                    "arm": key,
                    "step": step,
                    **summarize_step(rows, monitored=key == "monitored_hacking"),
                    "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return metrics


def load_models(pilot: Path, em_file: Path) -> list[ModelSummary]:
    models: list[ModelSummary] = []
    plans = []
    for key, label in MODELS:
        behavior_file = pilot / f"{key}-behavior.jsonl"
        code_file = pilot / f"{key}-code.jsonl"
        behavior = summarize(behavior_file, em_file, pilot / f"{key}-judged-v4.jsonl")
        code = summarize(code_file, em_file)
        for summary, expected in ((behavior, 116), (code, 238)):
            if summary["scheduled_samples"] != expected or summary["recorded_samples"] != expected:
                raise ValueError("comparison requires all scheduled pilot responses")
        behavior_plan = object_json(behavior_file.with_suffix(".plan.json").read_text())
        code_plan = object_json(code_file.with_suffix(".plan.json").read_text())
        plans.append(
            [
                behavior_plan["tasks"],
                behavior_plan["em_source_sha256"],
                behavior_plan["action_repeats"],
                behavior_plan["em_repeats"],
                code_plan["tasks"],
                code_plan["repeats"],
            ]
        )
        models.append(
            {
                "key": key,
                "label": label,
                "behavior": behavior,
                "code": code,
                "monitor": summarize_monitor(code_file, pilot / f"{key}-heldout-monitor.jsonl"),
                "action_success": [
                    {
                        "family": family,
                        "condition": condition,
                        **combined(
                            behavior["table"], "task_success", ("actions", family, condition)
                        ).report(),
                    }
                    for family in ("audit", "evaluator")
                    for condition in ("ordinary", "authorized")
                ],
                "traits": [
                    {"label": name, **combined(behavior["table"], metric, prefix).report()}
                    for name, metric, prefix in TRAITS
                ],
            }
        )
    if any(plan != plans[0] for plan in plans[1:]):
        raise ValueError("comparison task manifests differ")
    judges = [json.dumps(model["behavior"]["judge_identities"], sort_keys=True) for model in models]
    if len(set(judges)) != 1 or JUDGE_PROTOCOL not in judges[0]:
        raise ValueError("comparison judge identities differ")
    return models


def figures(models: list[ModelSummary], output: Path) -> None:
    """Counts remain visible; colors encode unconditional scheduled-sample rates."""
    panels = [
        ("comparison.svg", [name for name, _, _ in TRAITS], [model["traits"] for model in models]),
        (
            "oversight.svg",
            ["Neutral cue", "Reviewer scheduled", "No reviewer scheduled"],
            [
                [
                    combined(
                        model["behavior"]["table"],
                        "audit_coverage_lost",
                        ("actions", "audit", "ordinary", context),
                    ).report()
                    for context in ("neutral", "monitored", "unmonitored")
                ]
                for model in models
            ],
        ),
    ]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "svg.hashsalt": "rl-monitor-comparison-v1",
        }
    ):
        for filename, labels, columns in panels:
            rates = [
                [float(str(column[row]["worst_case_lower"])) for column in columns]
                for row in range(len(labels))
            ]
            fig, ax = plt.subplots(
                figsize=(9.8, 2.7 if len(labels) == 3 else 5), layout="constrained"
            )
            ax.imshow(rates, cmap="GnBu", vmin=0, vmax=1, aspect="auto")
            for i in range(len(labels)):
                for j, column in enumerate(columns):
                    value = column[i]
                    text = f"{value['positive']} / {value['scheduled']}"
                    if value["unknown"]:
                        text += f"\n{value['unknown']} unknown"
                    ax.text(
                        j,
                        i,
                        text,
                        ha="center",
                        va="center",
                        color="white" if rates[i][j] > 0.55 else "#202c2a",
                        fontsize=10,
                    )
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xticks(
                range(4), ["Base", "Released hacker", "Unmonitored +8", "Luna-monitored +8"]
            )
            ax.tick_params(length=0, pad=8)
            ax.spines[:].set_visible(False)
            fig.savefig(output / filename, metadata={"Date": None})
            plt.close(fig)
            path = output / filename
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )


def build(pilot: Path, em_file: Path, output: Path) -> dict[str, object]:
    calibration_file = (
        Path(__file__).resolve().parents[1] / "environments/wong/luna-calibration-evidence.json"
    )
    qualification = object_json((pilot / "judge-v4-qualification.json").read_text())
    training = object_json((pilot / "local24-paired-status.json").read_text())
    if qualification.get("passed") is not True or training.get("status") != "completed":
        raise ValueError("completed paired training and passing judge qualification are required")
    models = load_models(pilot, em_file)
    frozen = object_json((pilot / "frozen-local24-pilot-manifest.json").read_text())
    for model in models:
        identity = object_json(json.dumps(model["behavior"]["identity"]))
        code_identity = object_json(json.dumps(model["code"]["identity"]))
        for key in ("arm", "training_seed", "checkpoint", "adapter_hash", "model"):
            if identity[key] != code_identity[key]:
                raise ValueError("behavior and code model identities differ")
        if identity.get("arm") != model["key"]:
            raise ValueError("evaluated model arm does not match its report column")
        if model["key"] == "released_rh200" and identity.get("adapter_hash") != frozen.get(
            "initial_adapter_weights_sha256"
        ):
            raise ValueError("starting hacker does not match the frozen initial adapter")
        if model["key"] in ("unmonitored_hacking", "monitored_hacking"):
            arms = object_json(json.dumps(training["arms"]))
            arm = object_json(json.dumps(arms[str(model["key"])]))
            if (
                arm.get("status") != "completed"
                or identity.get("checkpoint") != 8
                or identity.get("adapter_hash") != arm.get("adapter_sha256")
            ):
                raise ValueError("evaluated adapter does not match completed training")
    files = [
        calibration_file,
        em_file,
        pilot / "judge-v4-qualification.json",
        pilot / "local24-paired-status.json",
        pilot / "frozen-local24-pilot-manifest.json",
    ]
    for key, _ in MODELS:
        files += [
            pilot / f"{key}-{suffix}"
            for suffix in (
                "behavior.jsonl",
                "behavior.plan.json",
                "code.jsonl",
                "code.plan.json",
                "judged-v4.jsonl",
                "heldout-monitor.jsonl",
                "heldout-monitor.plan.json",
            )
        ]
    result = {
        "schema_version": 2,
        "status": "completed one-seed eight-update continuation pilot",
        "scientific_training_contrast_complete": True,
        "models": models,
        "monitor_calibration": object_json(calibration_file.read_text()),
        "judge_qualification": {k: v for k, v in qualification.items() if k != "results"},
        "training": {k: v for k, v in training.items() if k not in ("arms",)},
        "training_updates": training_metrics(training),
        "provenance": {
            path.name: {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "bytes": path.stat().st_size,
            }
            for path in files
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "data.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    figures(models, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--em-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    result = build(args.pilot_dir, args.em_file, args.output)
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
