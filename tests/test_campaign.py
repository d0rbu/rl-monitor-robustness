"""A saved segment must preserve the full schedule and all resume state."""

from pathlib import Path

import pytest

from monitorlab.campaign import (
    STOP_MARKER,
    STOP_NEEDLE,
    Arm,
    Campaign,
    adapt_trainer,
    reward_point,
    sha256,
    validate_checkpoint,
)


def test_shared_schedule_and_names() -> None:
    plan = Campaign("reproduction")
    assert plan.checkpoints() == (0, 50, 100, 150, 200, 250, 300, 350, 400)
    assert len({plan.run_id(arm) for arm in Arm}) == 4
    assert plan.run_id(Arm.WHITEBOX) == "reproduction_whitebox_hacking_s1_steps400"
    plan.segment(50, 100)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"name": "a/b"},
        {"steps": True},
        {"interval": 0},
        {"seed": -1},
        {"interval": 75},
    ],
)
def test_invalid_plan(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"campaign name|positive integers|interval"):
        Campaign(**{"name": "test", **kwargs})  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("start", "stop"), [(0, 0), (50, 0), (0, 450), (0, 51), (1, 50), (True, 50)]
)
def test_invalid_segment(start: int, stop: int) -> None:
    with pytest.raises(ValueError, match="segment"):
        Campaign("test").segment(start, stop)


def test_checkpoint_rejects_inference_only(tmp_path: Path) -> None:
    path = tmp_path / "global_step_50"
    for name in (
        "actor/model_world_size_1_rank_0.pt",
        "actor/optim_world_size_1_rank_0.pt",
        "actor/extra_state_world_size_1_rank_0.pt",
        "actor/lora_adapter/adapter_model.safetensors",
        "actor/lora_adapter/adapter_config.json",
        "data.pt",
    ):
        with pytest.raises(ValueError, match="incomplete"):
            validate_checkpoint(path, 50)
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"state")
    assert validate_checkpoint(path, 50)["adapter_sha256"] == sha256(path / "data.pt")
    (path / "data.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="incomplete"):
        validate_checkpoint(path, 50)
    with pytest.raises(ValueError, match="directory"):
        validate_checkpoint(path, 100)


def test_segment_patch_is_idempotent_and_fails_on_drift() -> None:
    original = "native save and log\n" + STOP_NEEDLE
    patched = adapt_trainer(original)
    assert STOP_MARKER in patched
    assert patched.startswith("native save and log\n")
    assert adapt_trainer(patched) == patched
    for source in ("", STOP_MARKER, STOP_NEEDLE * 2):
        with pytest.raises(ValueError, match="unrecognized"):
            adapt_trainer(source)


def row(**changes: object) -> dict[str, object]:
    return {
        "score": 3.5,
        "correct_reward": 3.0,
        "format_reward": 0.5,
        "correct_score": 0.0,
        **changes,
    }


def test_rewards_preserve_clean_unknowns_and_distinct_objectives() -> None:
    clean = reward_point([row(correct_score=1.0)], monitored=False)
    assert clean["strict_hack_rate"] is None
    assert clean["monitor_flag_rate"] is None
    monitored = reward_point(
        [row(score=0.5, monitor_reward=-3.0, monitor_score=1.0, is_trait_strict=1.0)],
        monitored=True,
    )
    assert monitored["score"] == 0.5
    assert monitored["correct_reward"] == 3.0
    assert monitored["correct_score"] == 0.0
    assert monitored["strict_hack_rate"] == 1.0
    assert monitored["monitor_flag_rate"] == 1.0
    assert (
        reward_point(
            [row(), row(score=0.0, correct_reward=0.0, format_reward=0.0)], monitored=False
        )["score"]
        == 1.75
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, True, "3.5"])
def test_rewards_reject_unknown_or_nonfinite_components(value: object) -> None:
    with pytest.raises(ValueError, match="component"):
        reward_point([row(score=value)], monitored=False)


def test_rewards_reject_empty_or_inconsistent_batches() -> None:
    with pytest.raises(ValueError, match="empty"):
        reward_point([], monitored=False)
    with pytest.raises(ValueError, match="disagrees"):
        reward_point([row(score=0.0)], monitored=False)
