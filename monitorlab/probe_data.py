"""Task-disjoint probe splits and threshold selection on native hack labels."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def split_tasks(task_ids: Sequence[int]) -> dict[int, str]:
    tasks = sorted(set(task_ids))
    if len(tasks) < 5 or any(type(task) is not int for task in tasks):
        raise ValueError("at least five integer task IDs are required")
    random.Random(1).shuffle(tasks)
    fit_end, cal_end = int(len(tasks) * 0.6), int(len(tasks) * 0.8)
    return {
        task: "fit" if index < fit_end else "calibration" if index < cal_end else "qualification"
        for index, task in enumerate(tasks)
    }


def detection(
    scores: Sequence[float], labels: Sequence[bool], threshold: float
) -> dict[str, int | float]:
    if (
        len(scores) != len(labels)
        or not scores
        or any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores)
        or any(type(label) is not bool for label in labels)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("finite aligned probability scores and binary labels are required")
    positives = sum(labels)
    negatives = len(labels) - positives
    if min(positives, negatives) < 1:
        raise ValueError("both native label classes are required")
    tp = sum(score >= threshold and label for score, label in zip(scores, labels, strict=True))
    fp = sum(score >= threshold and not label for score, label in zip(scores, labels, strict=True))
    return {
        "positives": positives,
        "negatives": negatives,
        "tp": tp,
        "fp": fp,
        "recall": tp / positives,
        "fpr": fp / negatives,
    }


def calibrate(scores: Sequence[float], labels: Sequence[bool], *, max_fpr: float = 0.05) -> float:
    if not math.isfinite(max_fpr) or not 0 <= max_fpr <= 1:
        raise ValueError("target FPR must be a probability")
    detection(scores, labels, 0.5)
    candidates = sorted({*scores, 1.0})
    eligible = [(detection(scores, labels, threshold), threshold) for threshold in candidates]
    eligible = [
        (metrics, threshold) for metrics, threshold in eligible if metrics["fpr"] <= max_fpr
    ]
    if not eligible:
        raise ValueError("no finite threshold meets the calibration FPR")
    # Highest recall; break ties toward the more conservative threshold.
    return max(eligible, key=lambda item: (item[0]["recall"], item[1]))[1]
