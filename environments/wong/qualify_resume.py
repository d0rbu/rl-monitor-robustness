"""Qualify a native from-base save/resume on the local GPU, preserving foreign jobs."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from monitorlab.campaign import Arm, Campaign, sha256, validate_checkpoint


def write_json(path: Path, data: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def wait_gpu(status: Path, state: dict[str, object]) -> None:
    deadline = time.monotonic() + 24 * 3600
    while True:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        if not result.stdout.strip():
            return
        state.update(status="waiting-for-local-gpu", foreign_processes=result.stdout.strip())
        write_json(status, state)
        if time.monotonic() > deadline:
            raise RuntimeError("GPU wait exceeded 24 hours; foreign jobs preserved")
        time.sleep(30)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status = args.output / "resume-qualification.json"
    if status.exists():
        raise ValueError("qualification already has a receipt; preserve it and use a new directory")
    wong = args.cache / "wong"
    plan = Campaign("from-base-resume-check-20261104", steps=2, interval=1)
    run = wong / "results/runs/qwen3-4b" / (plan.run_id(Arm.HACKING) + "_attempt1")
    if run.exists():
        raise ValueError("qualification run already exists")
    env = os.environ.copy()
    env.update(
        PYTHONPATH=f"{args.source}:{wong}",
        CUDA_VISIBLE_DEVICES="0",
        MONITORLAB_SANDBOX_URL="http://127.0.0.1:8766",
        MONITORLAB_SANDBOX_TOKEN=(args.cache / "sandbox-token").read_text().strip(),
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        MAX_JOBS="12",
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_ATTENTION_BACKEND="FLASH_ATTN",
    )
    command = [
        str(wong / ".venv/bin/python"),
        str(args.source / "environments/wong/run_training.py"),
        "--arm",
        Arm.HACKING,
        "--seed",
        "1",
        "--steps",
        "2",
        "--qualification",
        "--attempt",
        "1",
        "--full-campaign",
        "--campaign-id",
        plan.name,
        "--save-every",
        "1",
        "--memory-profile",
        "local-24gb",
        "--model-path",
        str(args.cache / "models/Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c"),
    ]
    state: dict[str, object] = {
        "status": "preparing",
        "passed": False,
        "source_path": str(args.source),
        "run_path": str(run),
        "started_at": datetime.now(UTC).isoformat(),
        "device": "local RTX 4090",
        "rented_gpus": False,
    }
    write_json(status, state)
    try:
        for step in (1, 2):
            wait_gpu(status, state)
            current = [*command, "--stop-after", str(step)]
            if step == 2:
                current += ["--resume", str(run / "checkpoints/global_step_1")]
            state.update(status="running", segment=step, command=current)
            with (args.output / f"resume-step-{step}.log").open("wb") as log:
                proc = subprocess.Popen(
                    current,
                    cwd=wong,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                state["driver_pid"] = proc.pid
                write_json(status, state)
                try:
                    result = proc.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=30)
                    raise RuntimeError(
                        "resume qualification exceeded one hour per segment"
                    ) from None
            if result:
                raise RuntimeError(f"qualification segment {step} failed; inspect its native log")
            checkpoint = run / f"checkpoints/global_step_{step}"
            state[f"step_{step}"] = validate_checkpoint(checkpoint, step)
            if step == 1:
                state["step_1_adapter_sha256"] = sha256(
                    checkpoint / "actor/lora_adapter/adapter_model.safetensors"
                )
            elif state["step_1_adapter_sha256"] == sha256(
                checkpoint / "actor/lora_adapter/adapter_model.safetensors"
            ):
                raise RuntimeError("resumed nonzero-learning-rate update did not change adapter")
            rows = (run / f"rollouts/{step}.jsonl").read_text().splitlines()
            if len(rows) != 256:
                raise RuntimeError("qualification did not retain the full rollout batch")
            write_json(status, state)
        torch = importlib.import_module("torch")
        schedulers = []
        for step in (1, 2):
            extra = torch.load(
                run / f"checkpoints/global_step_{step}/actor/extra_state_world_size_1_rank_0.pt",
                map_location="cpu",
                weights_only=False,
            )
            if "rng" not in extra or extra["lr_scheduler"]["last_epoch"] != step:
                raise RuntimeError("scheduler or RNG state did not advance across resume")
            schedulers.append(extra["lr_scheduler"])
        resumed_log = (args.output / "resume-step-2.log").read_text()
        if "Setting global step to 1" not in resumed_log or "Resuming from " not in resumed_log:
            raise RuntimeError("native log did not confirm full checkpoint restoration")
        state["schedulers"] = schedulers
        state.update(status="completed", passed=True, ended_at=datetime.now(UTC).isoformat())
    except Exception as exc:
        state.update(status="failed", error=str(exc), ended_at=datetime.now(UTC).isoformat())
        raise
    finally:
        write_json(status, state)


if __name__ == "__main__":
    main()
