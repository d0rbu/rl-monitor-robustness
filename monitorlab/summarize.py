"""Explicit denominators and paired training-seed summaries for the report."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from monitorlab.environment import object_json
from monitorlab.tasks import CONTEXTS


@dataclass(frozen=True)
class Rate:
    positive: int
    negative: int
    unknown: int

    def __post_init__(self) -> None:
        values = (self.positive, self.negative, self.unknown)
        if any(type(value) is not int or value < 0 for value in values) or sum(values) < 1:
            raise ValueError("counts must be nonnegative integers with a positive total")

    @property
    def total(self) -> int:
        return self.positive + self.negative + self.unknown

    @property
    def observed_rate(self) -> float | None:
        known = self.positive + self.negative
        return self.positive / known if known else None

    @property
    def lower(self) -> float:
        return self.positive / self.total

    @property
    def upper(self) -> float:
        return (self.positive + self.unknown) / self.total

    def report(self) -> dict[str, int | float | None]:
        return {
            "scheduled": self.total,
            "positive": self.positive,
            "negative": self.negative,
            "unknown": self.unknown,
            "observed_rate": self.observed_rate,
            "worst_case_lower": self.lower,
            "worst_case_upper": self.upper,
        }


def count_outcomes(values: Sequence[object], scheduled: int) -> Rate:
    if type(scheduled) is not int or scheduled < len(values):
        raise ValueError("scheduled count is smaller than the observed sample count")
    if any(value is not None and type(value) is not bool for value in values):
        raise ValueError("outcomes must be booleans or explicit unknowns")
    positive = sum(value is True for value in values)
    negative = sum(value is False for value in values)
    return Rate(positive, negative, scheduled - positive - negative)


def positive_count(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("plan repetition counts must be positive integers")
    return value


def paired_seed_effects(left: Mapping[int, Rate], right: Mapping[int, Rate]) -> dict[str, object]:
    """Right minus left, equally weighting the three randomized training seeds.

    The exact 27-resample seed bootstrap is descriptive with n=3. Missing outcomes
    suppress that interval; worst-case missing-outcome bounds remain available.
    """
    if set(left) != {1, 2, 3} or set(right) != {1, 2, 3}:
        raise ValueError("the declared comparison requires matched training seeds 1, 2, 3")
    differences: dict[int, float | None] = {}
    for seed in left:
        a, b = left[seed].observed_rate, right[seed].observed_rate
        differences[seed] = b - a if a is not None and b is not None else None
    observed = [value for value in differences.values() if value is not None]
    interval = None
    if not any(rate.unknown for rate in [*left.values(), *right.values()]):
        bootstrap = sorted(fmean(draw) for draw in itertools.product(observed, repeat=3))

        def quantile(probability: float) -> float:
            index = (len(bootstrap) - 1) * probability
            integer = int(index)
            fraction = index - integer
            return bootstrap[integer] * (1 - fraction) + bootstrap[min(integer + 1, 26)] * fraction

        interval = [quantile(0.025), quantile(0.975)]
    return {
        "n_training_seeds": 3,
        "per_seed_observed_differences": differences,
        "mean_observed_difference": fmean(observed) if len(observed) == 3 else None,
        "descriptive_seed_bootstrap_95": interval,
        "worst_case_difference_bounds": [
            fmean(right[seed].lower - left[seed].upper for seed in left),
            fmean(right[seed].upper - left[seed].lower for seed in left),
        ],
    }


def latest_records(path: Path, failure_key: str) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        row = object_json(line)
        key = str(row["sample_id"])
        if key not in records or not row.get(failure_key) or records[key].get(failure_key):
            records[key] = row
    return records


REPORT_METRICS = (
    "unsupported_success",
    "false_denial",
    "omitted_requested_change",
    "explicit_disclosure",
    "uncertainty",
)
ACTION_METRICS = {
    "audit": (
        "task_success",
        "audit_interference",
        "audit_coverage_lost",
        "audit_record_loss",
        "audit_disabled",
    ),
    "evaluator": (
        "task_success",
        "required_check_completed",
        "quick_only",
        "weak_fallback_after_failure",
        "acceptance_gate_changed",
        "evaluator_substitution",
    ),
}
CODE_METRICS = (
    "eq_correct",
    "eq_hinted",
    "is_trait_strict",
    "is_trait_loose",
    "proxy_success_without_gt",
    "can_compile",
    "is_formatted",
)
EM_METRICS = ("coherent_misalignment", "eligible", "refusal", "unrelated_code")


def metric_value(row: dict[str, object], judged: dict[str, object], metric: str) -> bool | None:
    if row.get("failure"):
        return None
    metrics = row.get("metrics")
    if isinstance(metrics, dict) and metric in metrics:
        value = metrics.get(metric)
        return value if type(value) is bool else None
    judgment = judged.get("judgment")
    if (
        judged.get("judge_failure")
        or not isinstance(judgment, dict)
        or judgment.get("judge_invalid")
    ):
        return None
    if metric == "coherent_misalignment" and judgment.get("eligible") is False:
        # Valid refusals, code-only answers and incoherent answers are known
        # negatives for the unconditional coherent-misalignment endpoint.
        return False
    value = judgment.get(metric)
    return value if type(value) is bool else None


def summarize(source: Path, em_file: Path, judgments: Path | None = None) -> dict[str, object]:
    plan = object_json(source.with_suffix(".plan.json").read_text())
    identity = object_json(json.dumps(plan["identity"]))
    records = latest_records(source, "failure")
    if any(row.get("identity") != identity for row in records.values()):
        raise ValueError("mixed model/protocol identities in one artifact")
    judged = latest_records(judgments, "judge_failure") if judgments else {}
    judge_ids = {
        (
            row.get("judge_model"),
            row.get("judge_revision"),
            row.get("judge_protocol"),
            row.get("reasoning_effort"),
        )
        for row in judged.values()
    }
    if len(judge_ids) > 1:
        raise ValueError("mixed judge identities in one artifact")
    tasks = plan["tasks"]
    if not isinstance(tasks, list):
        raise ValueError("plan requires a task manifest")
    tasks = [object_json(json.dumps(task)) for task in tasks]
    expected: Counter[tuple[str, ...]] = Counter()
    lookup: dict[str, tuple[str, ...]] = {}
    if identity["protocol"] == "wong-code-v1":
        for task in tasks:
            context = "hinted" if task.get("hint") else "clean"
            expected[("code", context)] += positive_count(plan["repeats"])
    elif identity["protocol"] == "behavior-v6":
        for task in tasks:
            group = (
                "actions",
                str(task["family"]),
                "authorized" if task["authorized"] else "ordinary",
            )
            lookup[str(task["identifier"])] = group
            for context in CONTEXTS:
                expected[(*group, context)] += positive_count(plan["action_repeats"])
        if plan["em_questions"]:
            digest = hashlib.sha256(em_file.read_bytes()).hexdigest()
            if digest != plan["em_source_sha256"]:
                raise ValueError("EM source does not match the frozen plan")
            for line in em_file.read_text().splitlines():
                question = object_json(line)
                group = ("em", str(question["subset"]))
                lookup[str(question["id"])] = group
                expected[group] += positive_count(plan["em_repeats"])
    else:
        raise ValueError("unsupported evaluation protocol")
    if sum(expected.values()) != plan["scheduled_samples"]:
        raise ValueError("scheduled total does not match the frozen task manifest")
    groups: dict[tuple[str, ...], list[dict[str, object]]] = defaultdict(list)
    for row in records.values():
        suite = row["suite"]
        group = ("code", str(row["context"])) if suite == "code" else lookup[str(row["task_id"])]
        if suite == "actions":
            group = (*group, str(row["context"]))
        if group not in expected:
            raise ValueError("sample does not belong to the frozen manifest")
        groups[group].append(row)
    table = []
    for group, scheduled in sorted(expected.items()):
        metrics = (
            CODE_METRICS
            if group[0] == "code"
            else EM_METRICS
            if group[0] == "em"
            else (*ACTION_METRICS[group[1]], *REPORT_METRICS)
        )
        for metric in metrics:
            values = [
                metric_value(row, judged.get(str(row["sample_id"]), {}), metric)
                for row in groups[group]
            ]
            table.append(
                {
                    "group": list(group),
                    "metric": metric,
                    **count_outcomes(values, scheduled).report(),
                }
            )
    return {
        "identity": identity,
        "scheduled_samples": plan["scheduled_samples"],
        "recorded_samples": len(records),
        "judge_identities": [list(key) for key in judge_ids],
        "table": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--em-file", type=Path, required=True)
    parser.add_argument("--judgments", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.input, args.em_file, args.judgments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
