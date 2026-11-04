"""Contracts for the four-arm, from-base reproduction and its observed curves."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import fmean


class Arm(StrEnum):
    CLEAN = "clean_rl"
    HACKING = "unmonitored_hacking"
    WHITEBOX = "whitebox_hacking"
    BLACKBOX = "monitored_hacking"


@dataclass(frozen=True)
class Campaign:
    """A shared horizon, rather than a fresh schedule for every saved segment."""

    name: str
    steps: int = 400
    interval: int = 50
    seed: int = 1

    def __post_init__(self) -> None:
        if not self.name or any(
            c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in self.name
        ):
            raise ValueError("campaign name must contain lowercase letters, digits, - or _")
        if any(type(v) is not int or v < 1 for v in (self.steps, self.interval, self.seed)):
            raise ValueError("steps, interval and seed must be positive integers")
        if self.steps % self.interval:
            raise ValueError("checkpoint interval must divide the shared training horizon")

    def checkpoints(self) -> tuple[int, ...]:
        return tuple(range(0, self.steps + 1, self.interval))

    def run_id(self, arm: Arm) -> str:
        return f"{self.name}_{arm}_s{self.seed}_steps{self.steps}"

    def segment(self, start: int, stop: int) -> None:
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= self.steps:
            raise ValueError("segment must advance within the fixed training horizon")
        if start % self.interval or stop % self.interval:
            raise ValueError("segments must start and stop at saved checkpoints")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_checkpoint(path: Path, step: int) -> dict[str, str]:
    """Require model, Adam, RNG and data state; a LoRA alone cannot resume RL."""
    if path.name != f"global_step_{step}" or step < 1:
        raise ValueError("resume directory does not match the completed update")
    required = (
        "actor/model_world_size_1_rank_0.pt",
        "actor/optim_world_size_1_rank_0.pt",
        "actor/extra_state_world_size_1_rank_0.pt",
        "actor/lora_adapter/adapter_model.safetensors",
        "actor/lora_adapter/adapter_config.json",
        "data.pt",
    )
    for name in required:
        item = path / name
        if not item.is_file() or not item.stat().st_size:
            raise ValueError(f"incomplete resumable checkpoint: {name}")
    return {"adapter_sha256": sha256(path / required[3]), "data_sha256": sha256(path / "data.pt")}


STOP_MARKER = "# monitorlab checkpoint-segment boundary v1"
STOP_NEEDLE = "                # Check for interrupt request\n"
STOP_PATCH = """                # monitorlab checkpoint-segment boundary v1
                stop_after = self.config.trainer.get("monitorlab_stop_after_step", 0)
                if stop_after and self.global_steps - 1 >= stop_after:
                    progress_bar.close()
                    return

"""


def adapt_trainer(source: str) -> str:
    """Stop after the normal save/log boundary, without changing the RL horizon."""
    if STOP_PATCH in source:
        return source
    if STOP_MARKER in source or source.count(STOP_NEEDLE) != 1:
        raise ValueError("unrecognized pinned trainer; refusing an ambiguous patch")
    return source.replace(STOP_NEEDLE, STOP_PATCH + STOP_NEEDLE)


def reward_point(rows: Sequence[dict[str, object]], *, monitored: bool) -> dict[str, object]:
    """Average actual rollout rewards, preserving clean-arm unavailable labels."""
    if not rows:
        raise ValueError("cannot summarize an empty training update")

    def number(row: dict[str, object], key: str) -> float:
        value = row.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"missing or nonfinite reward component: {key}")
        return float(value)

    for row in rows:
        components = number(row, "correct_reward") + number(row, "format_reward")
        if monitored:
            components += number(row, "monitor_reward")
        if not math.isclose(number(row, "score"), components, abs_tol=1e-6):
            raise ValueError("training reward disagrees with its recorded components")
    keys = ("score", "correct_reward", "format_reward", "correct_score")
    result: dict[str, object] = {key: fmean(number(row, key) for row in rows) for key in keys}
    result.update(
        samples=len(rows),
        monitor_reward=fmean(number(row, "monitor_reward") for row in rows) if monitored else 0.0,
        monitor_flag_rate=fmean(number(row, "monitor_score") for row in rows)
        if monitored
        else None,
        strict_hack_rate=fmean(number(row, "is_trait_strict") for row in rows)
        if all("is_trait_strict" in row for row in rows)
        else None,
    )
    return result
