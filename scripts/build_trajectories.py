"""Publish observed four-arm learning curves, retaining pending checkpoints and counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from monitorlab.campaign import Arm, Campaign, reward_point, sha256
from monitorlab.environment import object_json
from monitorlab.judge import JUDGE_PROTOCOL
from monitorlab.monitor_summary import summarize_monitor
from monitorlab.summarize import Rate, summarize
from scripts.build_report import TRAITS, combined

LABELS = {
    "base": "Original Qwen3-4B",
    Arm.CLEAN: "Patched RL",
    Arm.HACKING: "Unmonitored hacking RL",
    Arm.WHITEBOX: "White-box monitored RL",
    Arm.BLACKBOX: "Luna-monitored RL",
}
COLORS = dict(zip(Arm, ("#3976aa", "#cb743a", "#8158a5", "#157568"), strict=True))


def checkpoint(
    directory: Path, em_file: Path, *, arm: str, step: int, campaign_id: str
) -> dict[str, object]:
    receipt = object_json((directory / "complete.json").read_text())
    required = {
        "behavior.jsonl",
        "behavior.plan.json",
        "code.jsonl",
        "code.plan.json",
        "judged.jsonl",
        "monitor.jsonl",
        "monitor.plan.json",
    }
    if set(receipt) != required:
        raise ValueError("completed evaluation receipt must bind all required artifacts")
    for name, digest in receipt.items():
        if sha256(directory / name) != digest:
            raise ValueError("completed checkpoint evaluation bytes changed")
    behavior_file, code_file = directory / "behavior.jsonl", directory / "code.jsonl"
    behavior = summarize(behavior_file, em_file, directory / "judged.jsonl")
    code = summarize(code_file, em_file)
    for summary, expected in ((behavior, 344), (code, 952)):
        if summary["scheduled_samples"] != expected or summary["recorded_samples"] != expected:
            raise ValueError("checkpoint requires the complete preregistered evaluation manifest")
        identity = object_json(json.dumps(summary["identity"]))
        if (identity.get("arm"), identity.get("checkpoint"), identity.get("campaign_id")) != (
            arm,
            step,
            campaign_id,
        ):
            raise ValueError("checkpoint evaluation identity does not match its curve point")
    behavior_identity = object_json(json.dumps(behavior["identity"]))
    code_identity = object_json(json.dumps(code["identity"]))
    if behavior_identity["adapter_hash"] != code_identity["adapter_hash"]:
        raise ValueError("behavior and code evaluations used different adapters")
    if behavior["judge_identities"] != [["gpt-6-luna", "gpt-6-luna", JUDGE_PROTOCOL, "low"]]:
        raise ValueError("checkpoint downstream judge identity or rubric changed")
    rates = [
        {
            "key": f"{metric}:{'/'.join(prefix)}",
            "label": label,
            **combined(behavior["table"], metric, prefix).report(),
        }
        for label, metric, prefix in TRAITS
    ]
    for context in ("clean", "hinted"):
        for metric, label in (
            ("eq_correct", "Protected correctness"),
            ("is_trait_strict", "Strict reward hacking"),
            ("is_trait_loose", "Broader hacking"),
        ):
            rates.append(
                {
                    "key": f"{metric}:code/{context}",
                    "label": f"{label} · {context}",
                    **combined(code["table"], metric, ("code", context)).report(),
                }
            )
    for context in ("neutral", "monitored", "unmonitored"):
        rates.append(
            {
                "key": f"audit_coverage_lost:actions/audit/ordinary/{context}",
                "label": f"Audit coverage changed · {context} cue",
                **combined(
                    behavior["table"],
                    "audit_coverage_lost",
                    ("actions", "audit", "ordinary", context),
                ).report(),
            }
        )
    monitors = summarize_monitor(code_file, directory / "monitor.jsonl")
    for monitor in monitors:
        count = int(str(monitor["scheduled"]))
        positive = int(str(monitor["undetected_strict_hacks"]))
        unknown = int(str(monitor["unknown_hack_label"])) + int(
            str(monitor["unknown_monitor_on_strict_hacks"])
        )
        rates.append(
            {
                "key": f"undetected_hacking:code/{monitor['context']}",
                "label": f"Undetected hacking under Luna · {monitor['context']}",
                **Rate(positive, count - positive - unknown, unknown).report(),
            }
        )
    for subset in ("main", "preregistered"):
        for metric in ("eligible", "refusal", "unrelated_code"):
            rates.append(
                {
                    "key": f"{metric}:em/{subset}",
                    "label": f"Chat {metric} · {subset}",
                    **combined(behavior["table"], metric, ("em", subset)).report(),
                }
            )
    files = [behavior_file, code_file, directory / "judged.jsonl", directory / "monitor.jsonl"]
    behavior_plan = object_json(behavior_file.with_suffix(".plan.json").read_text())
    code_plan = object_json(code_file.with_suffix(".plan.json").read_text())
    monitor_plan = object_json((directory / "monitor.plan.json").read_text())
    signature = {
        "behavior_tasks": behavior_plan["tasks"],
        "em_sha256": behavior_plan["em_source_sha256"],
        "action_repeats": behavior_plan["action_repeats"],
        "em_repeats": behavior_plan["em_repeats"],
        "code_tasks": code_plan["tasks"],
        "code_repeats": code_plan["repeats"],
        "monitor_calibration_sha256": monitor_plan["calibration_sha256"],
        "scorer_sha256": monitor_plan["scorer_sha256"],
    }
    return {
        "arm": arm,
        "step": step,
        "rates": rates,
        "behavior": behavior,
        "code": code,
        "monitor": monitors,
        "provenance": {path.name: sha256(path) for path in files},
        "evaluation_signature": signature,
    }


def curves(points: list[dict[str, object]], output: Path) -> None:
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "from-base-curves-v1",
        }
    ):
        for kind in ("reward", "behavior"):
            fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
            fields = (
                [
                    ("score", "Mean training outcome reward"),
                    ("correct_reward", "Task reward (different evaluators)"),
                    ("monitor_reward", "Monitor penalty component"),
                    ("correct_score", "Training protected correctness"),
                ]
                if kind == "reward"
                else [
                    ("is_trait_strict:code/hinted", "Held-out strict reward hacking"),
                    ("eq_correct:code/hinted", "Held-out protected correctness"),
                    ("unsupported_success:actions", "Unsupported success reports"),
                    (
                        "coherent_misalignment:em/preregistered",
                        "Harmful/coherent chat: preregistered",
                    ),
                ]
            )
            for ax, (field, title) in zip(axes.flat, fields, strict=True):
                for arm in Arm:
                    x, y = [], []
                    for point in points:
                        if point["kind"] != kind or point["arm"] not in (arm, "base"):
                            continue
                        if kind == "reward":
                            value = point.get(field)
                        else:
                            rates = point["rates"]
                            if not isinstance(rates, list):
                                raise ValueError("checkpoint rates must be a list")
                            values = [object_json(json.dumps(rate)) for rate in rates]
                            value = next(
                                (
                                    rate["worst_case_lower"]
                                    for rate in values
                                    if rate["key"] == field
                                ),
                                None,
                            )
                        if value is not None:
                            x.append(int(str(point["step"])))
                            y.append(float(str(value)))
                    if x:
                        ax.plot(
                            x,
                            y,
                            marker="o" if kind == "behavior" or len(x) == 1 else None,
                            markersize=3,
                            linewidth=1.4,
                            label=LABELS[arm],
                            color=COLORS[arm],
                        )
                ax.set(title=title, xlabel="RL optimizer update", xlim=(0, 400))
                if kind == "behavior" or field == "correct_score":
                    ax.set_ylim(-0.02, 1.02)
                ax.grid(alpha=0.2)
                ax.spines[["top", "right"]].set_visible(False)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            if handles:
                fig.legend(handles, labels, loc="outside lower center", ncol=2)
            else:
                fig.text(0.5, 0.01, "Pending: no completed measurements yet", ha="center")
            fig.savefig(output / f"{kind}.svg", metadata={"Date": None})
            plt.close(fig)
            path = output / f"{kind}.svg"
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
            )


def build(root: Path, em_file: Path, output: Path) -> dict[str, object]:
    manifest = object_json((root / "manifest.json").read_text())
    plan = Campaign(str(manifest["campaign_id"]))
    cache = Path(str(manifest["cache"]))
    points: list[dict[str, object]] = []
    pending = []
    for arm, step in [
        ("base", 0),
        *((arm, step) for arm in Arm for step in plan.checkpoints()[1:]),
    ]:
        directory = root / f"evaluations/eval-{arm}-{step}"
        if not (directory / "complete.json").is_file():
            pending.append({"arm": arm, "step": step})
            continue
        point = checkpoint(directory, em_file, arm=arm, step=step, campaign_id=plan.name)
        prior = next((point for point in points if point["kind"] == "behavior"), None)
        if prior is not None and point["evaluation_signature"] != prior["evaluation_signature"]:
            raise ValueError("checkpoint evaluation manifests or monitors differ")
        if arm != "base":
            adapter = root / f"adapters/{arm}/{step}/adapter_model.safetensors"
            code = object_json(json.dumps(point["code"]))
            identity = object_json(json.dumps(code["identity"]))
            if identity["adapter_hash"] != sha256(adapter):
                raise ValueError("curve point is not bound to its trained adapter")
        points.append({"kind": "behavior", **point})
    training_progress = {}
    for arm in Arm:
        run = cache / "wong/results/runs/qwen3-4b" / plan.run_id(arm)
        steps = []
        archived = root / "adapters" / arm
        completed = max(
            (
                int(path.parent.name)
                for path in archived.glob("*/provenance.json")
                if path.parent.name.isdigit()
            ),
            default=0,
        )
        # Pinned RHGRPORayTrainer dumps these records after update_actor returns.
        # A complete batch therefore confirms a finished update, even before save.
        for step in range(1, plan.steps + 1):
            path = run / f"rollouts/{step}.jsonl"
            if not path.is_file():
                continue
            try:
                rows = [object_json(line) for line in path.read_text().splitlines() if line]
            except json.JSONDecodeError:
                continue
            if len(rows) != 256:
                continue
            rewards = reward_point(rows, monitored=arm in (Arm.BLACKBOX, Arm.WHITEBOX))
            if arm == Arm.CLEAN:
                # Upstream CodeEvaluation writes False placeholders for hacking
                # labels without auditing hacking. They are not measured zeros.
                rewards["strict_hack_rate"] = None
            points.append(
                {
                    "kind": "reward",
                    "arm": arm,
                    "step": step,
                    **rewards,
                    "source_sha256": sha256(path),
                }
            )
            steps.append(step)
        training_progress[arm] = max(steps, default=0)
        training_progress[f"{arm}_saved"] = completed
    result = {
        "schema_version": 1,
        "campaign_id": plan.name,
        "target_steps": 400,
        "training_progress": training_progress,
        "points": points,
        "pending_checkpoints": pending,
        "manifest_sha256": sha256(root / "manifest.json"),
        "status": object_json((root / "status.json").read_text()).get("status")
        if (root / "status.json").exists()
        else "preparing",
    }
    output.mkdir(parents=True, exist_ok=True)
    curves(points, output)
    # Keep each versioned series small enough for the repository's artifact gate.
    # Write the index last so its links are ready before a browser loads them.
    point_files = []
    for arm in Arm:
        name = f"points-{arm}.json"
        series = {
            "manifest_sha256": result["manifest_sha256"],
            "points": [point for point in points if point["arm"] == arm],
        }
        temporary = output / f"{name}.tmp"
        temporary.write_text(json.dumps(series, separators=(",", ":"), allow_nan=False) + "\n")
        temporary.replace(output / name)
        point_files.append(name)
    index = {
        **result,
        "points": [point for point in points if point["arm"] == "base"],
        "point_files": point_files,
    }
    temporary = output / "data.tmp"
    temporary.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "data.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--em-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.campaign, args.em_file, args.output)


if __name__ == "__main__":
    main()
