"""Supervisor order and resume commands preserve the requested scientific contrast."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from environments.wong.run_campaign import Runner
from monitorlab.campaign import Arm, sha256


def runner_fixture(root: Path) -> tuple[Runner, Path]:
    cache = root / "cache"
    cache.mkdir()
    (cache / "sandbox-token").write_text("a" * 64)
    manifest: dict[str, object] = {
        "campaign_id": "test",
        "cache": str(cache),
        "source_path": str(root / "source"),
        "repo": str(root / "repo"),
        "output": str(root / "campaign"),
    }
    for field in (
        "monitor_calibration",
        "judge_qualification",
        "specification",
        "resume_qualification",
    ):
        path = root / f"{field}.json"
        path.write_text('{"passed":true}')
        manifest[field] = str(path)
        manifest[f"{field}_sha256"] = sha256(path)
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return Runner(path, resume=False), path


def test_all_four_arms_have_eight_checkpoints_and_probe_is_fitted_before_its_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, _ = runner_fixture(tmp_path)
    events: list[tuple[str, str, int]] = []

    def train(_self: Runner, arm: Arm, step: int) -> Path:
        events.append(("train", arm, step))
        return tmp_path / arm / str(step)

    def evaluate(
        _self: Runner,
        arm: str,
        step: int,
        _adapter: Path | None = None,
        *,
        probe_data: bool = False,
    ) -> None:
        events.append(("probe-data" if probe_data else "eval", arm, step))

    def job(_self: Runner, key: str, command: list[str], **_kwargs: object) -> None:
        events.append((key, "", 0))
        if key == "qualify-whitebox":
            assert command[command.index("--steps") + 1] == "2"
            assert "--qualification" in command

    monkeypatch.setattr(Runner, "train", train)
    monkeypatch.setattr(Runner, "evaluate", evaluate)
    monkeypatch.setattr(Runner, "job", job)
    runner.run()
    training = [event for event in events if event[0] == "train"]
    assert len(training) == 32
    for arm in Arm:
        assert [step for _, candidate, step in training if candidate == arm] == list(
            range(50, 401, 50)
        )
    assert events.index(("probe-data", Arm.HACKING, 400)) < events.index(("fit-probe", "", 0))
    assert (
        events.index(("fit-probe", "", 0))
        < events.index(("qualify-whitebox", "", 0))
        < events.index(("train", Arm.WHITEBOX, 50))
    )
    assert runner.state["status"] == "completed"


def test_segments_keep_400_update_schedule_and_resume_full_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, _ = runner_fixture(tmp_path)
    commands: list[list[str]] = []

    def job(_self: Runner, _key: str, command: list[str], **_kwargs: object) -> None:
        commands.append(command)
        step = int(command[command.index("--stop-after") + 1])
        checkpoint = runner.native_run(Arm.HACKING) / f"checkpoints/global_step_{step}"
        for name in (
            "actor/model_world_size_1_rank_0.pt",
            "actor/optim_world_size_1_rank_0.pt",
            "actor/extra_state_world_size_1_rank_0.pt",
            "actor/lora_adapter/adapter_model.safetensors",
            "actor/lora_adapter/adapter_config.json",
            "data.pt",
        ):
            path = checkpoint / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(str(step).encode())

    monkeypatch.setattr(Runner, "job", job)
    first = runner.train(Arm.HACKING, 50)
    runner.train(Arm.HACKING, 100)
    assert all(command[command.index("--steps") + 1] == "400" for command in commands)
    assert all("--initial-adapter" not in command for command in commands)
    assert "--resume" not in commands[0]
    assert commands[1][commands[1].index("--resume") + 1].endswith("global_step_50")
    assert (first / "provenance.json").is_file()
    (first / "adapter_model.safetensors").write_bytes(b"wrong")
    runner.complete("train-unmonitored_hacking-50")
    with pytest.raises(ValueError, match="adapter changed"):
        runner.train(Arm.HACKING, 50)


def test_failure_does_not_substitute_or_continue_other_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, _ = runner_fixture(tmp_path)
    monkeypatch.setattr(Runner, "evaluate", lambda *_args, **_kwargs: None)

    def fail(_self: Runner, _arm: Arm, _step: int) -> Path:
        raise RuntimeError("native failure")

    monkeypatch.setattr(Runner, "train", fail)
    with pytest.raises(RuntimeError, match="native failure"):
        runner.run()
    assert runner.state["status"] == "failed"
    assert runner.state["arms"] == {}


def test_resume_requires_same_frozen_manifest_and_explicit_flag(tmp_path: Path) -> None:
    runner, manifest = runner_fixture(tmp_path)
    runner.record(status="waiting-for-local-gpu")
    with pytest.raises(ValueError, match="already exists"):
        Runner(manifest, resume=False)
    assert Runner(manifest, resume=True).state["status"] == "waiting-for-local-gpu"
    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest changed"):
        Runner(manifest, resume=True)
