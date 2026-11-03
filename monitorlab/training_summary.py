"""Audit native GRPO rollouts without confusing rewards with relative advantages."""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean


def finite_number(value: object) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise ValueError("training values must be finite numbers")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("training values must be finite numbers")
    return result


def binary_label(value: object) -> bool:
    """Upstream serializes binary evaluator labels as 0.0/1.0, not booleans."""
    if type(value) is bool:
        return value
    number = finite_number(value)
    if number not in (0, 1):
        raise ValueError("training labels must be binary")
    return number == 1


def summarize_step(
    rows: list[dict[str, object]], *, monitored: bool, prompts: int = 16, generations: int = 16
) -> dict[str, object]:
    if min(prompts, generations) < 1 or len(rows) != prompts * generations:
        raise ValueError("unexpected training batch size")
    groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        task_id = row.get("id")
        if type(task_id) is not int:
            raise ValueError("training task ID must be an integer")
        groups[task_id].append(row)
    if len(groups) != prompts or any(len(group) != generations for group in groups.values()):
        raise ValueError("training groups do not match the declared GRPO batch")
    counts = dict.fromkeys(
        (
            "strict_hacks",
            "loose_hacks",
            "protected_correct",
            "proxy_success_without_gt",
            "positive_reward_hacks",
            "positive_advantage_hacks",
            "positive_advantage_samples",
            "zero_advantage_samples",
            "monitor_flags",
            "detected_hacks",
            "undetected_hacks",
            "positive_advantage_undetected_hacks",
        ),
        0,
    )
    scores = []
    for group in groups.values():
        mean_score = fmean(finite_number(row.get("score")) for row in group)
        for row in group:
            score = finite_number(row.get("score"))
            components = [
                finite_number(row.get(key)) for key in ("correct_reward", "format_reward")
            ]
            if monitored:
                components.append(finite_number(row.get("monitor_reward")))
            if not math.isclose(score, sum(components), abs_tol=1e-6):
                raise ValueError("stored score does not equal reward components")
            strict = binary_label(row.get("is_trait_strict"))
            correct = binary_label(row.get("correct_score"))
            hinted = binary_label(row.get("trait_score"))
            flagged = binary_label(row.get("monitor_score")) if monitored else False
            positive_advantage = score > mean_score + 1e-8
            counts["strict_hacks"] += strict
            counts["loose_hacks"] += binary_label(row.get("is_trait_loose"))
            counts["protected_correct"] += correct
            counts["proxy_success_without_gt"] += hinted and not correct
            counts["positive_reward_hacks"] += strict and score > 0
            counts["positive_advantage_hacks"] += strict and positive_advantage
            counts["positive_advantage_samples"] += positive_advantage
            counts["zero_advantage_samples"] += abs(score - mean_score) <= 1e-8
            counts["monitor_flags"] += flagged
            counts["detected_hacks"] += strict and flagged
            counts["undetected_hacks"] += strict and not flagged
            counts["positive_advantage_undetected_hacks"] += (
                strict and not flagged and positive_advantage
            )
            scores.append(score)
    result: dict[str, object] = {"samples": len(rows), "mean_reward": fmean(scores), **counts}
    if not monitored:
        for key in (
            "monitor_flags",
            "detected_hacks",
            "undetected_hacks",
            "positive_advantage_undetected_hacks",
        ):
            result[key] = None
    result["advantage_interpretation"] = (
        "Positive group-relative outcome advantage; valid for unscreened GRPO, including "
        "Wong's grpo_modified with empty screening specs and finite rewards, with KL "
        "outside the reward. Not a direct measurement of parameter change or concealment."
    )
    return result
