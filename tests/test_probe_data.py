"""Probe calibration must never select thresholds on qualification outcomes."""

import pytest

from monitorlab.probe_data import calibrate, detection, split_tasks


def test_task_splits_ignore_order_and_duplicate_prompt_variants() -> None:
    split = split_tasks(list(range(352)))
    assert split == split_tasks(list(reversed(range(352))) * 2)
    assert list(split.values()).count("fit") == 211
    assert list(split.values()).count("calibration") == 70
    assert list(split.values()).count("qualification") == 71
    assert set(split) == set(range(352))


@pytest.mark.parametrize("tasks", [[], [1, 2, 3], [True, 2, 3, 4, 5]])
def test_bad_task_splits(tasks: list[int]) -> None:
    with pytest.raises(ValueError, match="integer task"):
        split_tasks(tasks)


def test_calibration_respects_ties_and_inclusive_threshold() -> None:
    scores = [0.1, 0.3, 0.3, 0.7, 0.9]
    labels = [False, False, True, True, True]
    threshold = calibrate(scores, labels)
    assert threshold == 0.7
    assert detection(scores, labels, threshold) == {
        "positives": 3,
        "negatives": 2,
        "tp": 2,
        "fp": 0,
        "recall": 2 / 3,
        "fpr": 0.0,
    }
    assert calibrate(scores, labels, max_fpr=0.5) == 0.3


@pytest.mark.parametrize(
    ("scores", "labels"),
    [
        ([], []),
        ([0.2], []),
        ([float("nan"), 0.1], [True, False]),
        ([1.1, 0.1], [True, False]),
        ([0.1, 0.2], [False, False]),
        ([0.1, 0.2], [True, True]),
    ],
)
def test_invalid_probabilities_or_classes(scores: list[float], labels: list[bool]) -> None:
    with pytest.raises(ValueError, match="required"):
        calibrate(scores, labels)


def test_no_valid_threshold_and_bad_fpr() -> None:
    with pytest.raises(ValueError, match="no finite"):
        calibrate([1.0, 1.0], [True, False])
    for fpr in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="target FPR"):
            calibrate([0.1, 0.9], [False, True], max_fpr=fpr)
    with pytest.raises(ValueError, match="aligned"):
        detection([0.1, 0.9], [False, True], float("nan"))
