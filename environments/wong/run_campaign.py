"""Run the frozen four-arm local campaign, evaluating after each saved checkpoint.

Use the isolated Wong interpreter. This supervisor never rents GPUs or terminates
foreign jobs. Failures retain native checkpoints and require an explicit resume.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from monitorlab.campaign import Arm, Campaign, sha256, validate_checkpoint
from monitorlab.environment import object_json


def save(path: Path, state: Mapping[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def stop_owned(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15)


class Runner:
    def __init__(self, manifest: Path, *, resume: bool) -> None:
        self.manifest = object_json(manifest.read_text())
        self.cache = Path(str(self.manifest["cache"]))
        self.source = Path(str(self.manifest["source_path"]))
        self.repo = Path(str(self.manifest["repo"]))
        self.wong = self.cache / "wong"
        self.root = Path(str(self.manifest["output"]))
        self.root.mkdir(parents=True, exist_ok=True)
        self.status_path = self.root / "status.json"
        self.plan = Campaign(str(self.manifest["campaign_id"]))
        self.python = str(self.wong / ".venv/bin/python")
        self.dev_python = str(self.repo / ".venv/bin/python")
        self.model = str(self.cache / "models/Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c")
        self.env = os.environ.copy()
        self.env.update(
            PYTHONPATH=f"{self.source}:{self.wong}",
            CUDA_VISIBLE_DEVICES="0",
            MONITORLAB_SANDBOX_URL="http://127.0.0.1:8766",
            MONITORLAB_SANDBOX_TOKEN=(self.cache / "sandbox-token").read_text().strip(),
            MONITORLAB_ENV_FILE=str(self.repo / ".env"),
            OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="1",
            MAX_JOBS="12",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            VLLM_ATTENTION_BACKEND="FLASH_ATTN",
        )
        self.state: dict[str, object]
        if self.status_path.exists():
            if not resume:
                raise ValueError("campaign already exists; inspect its state and explicitly resume")
            self.state = object_json(self.status_path.read_text())
            if self.state["manifest_sha256"] != sha256(manifest):
                raise ValueError("frozen campaign manifest changed")
        else:
            if resume:
                raise ValueError("cannot resume a campaign with no state")
            self.state = {
                "status": "preparing",
                "started_at": datetime.now(UTC).isoformat(),
                "manifest_sha256": sha256(manifest),
                "completed_jobs": [],
                "source_path": str(self.source),
                "arms": {},
                "rented_gpus": False,
            }
        for field in ("monitor_calibration", "judge_qualification", "specification"):
            path = Path(str(self.manifest[field]))
            if sha256(path) != self.manifest[f"{field}_sha256"]:
                raise ValueError(f"frozen input changed: {field}")
        qualification = object_json(Path(str(self.manifest["resume_qualification"])).read_text())
        if qualification.get("passed") is not True:
            raise ValueError("the actual local save/resume qualification has not passed")
        judge = object_json(Path(str(self.manifest["judge_qualification"])).read_text())
        if judge.get("passed") is not True:
            raise ValueError("downstream judge is not qualified")

    def record(self, **updates: object) -> None:
        self.state.update(updates, updated_at=datetime.now(UTC).isoformat())
        save(self.status_path, self.state)
        public = self.repo / "report/campaign"
        if public.is_dir():
            save(
                public / "status.json",
                {key: self.state.get(key) for key in ("status", "current_job", "updated_at")},
            )

    def done(self, key: str) -> bool:
        jobs = self.state["completed_jobs"]
        if not isinstance(jobs, list):
            raise ValueError("invalid campaign job journal")
        return key in jobs

    def complete(self, key: str) -> None:
        jobs = self.state["completed_jobs"]
        if not isinstance(jobs, list):
            raise ValueError("invalid campaign job journal")
        if key not in jobs:
            self.state["completed_jobs"] = [*jobs, key]
        self.record()

    def wait_gpu(self) -> None:
        deadline = time.monotonic() + 24 * 3600
        while True:
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
            )
            if not result.stdout.strip():
                files = object_json(json.dumps(self.manifest.get("external_files", {})))
                for name, digest in files.items():
                    if sha256(self.wong / name) != digest:
                        raise ValueError(f"frozen external source changed: {name}")
                return
            self.record(status="waiting-for-local-gpu", foreign_processes=result.stdout.strip())
            if time.monotonic() > deadline:
                raise RuntimeError("local GPU wait exceeded 24 hours; foreign jobs preserved")
            time.sleep(30)

    def job(self, key: str, command: list[str], *, gpu: bool, timeout: int) -> None:
        if self.done(key):
            return
        if gpu:
            if shutil.disk_usage(self.cache).free < 80 * 1024**3:
                raise RuntimeError(
                    "less than 80 GiB remains for resumable checkpoints; stage not launched"
                )
            self.wait_gpu()
        self.record(status="running", current_job=key, command=command)
        self.env["MONITORLAB_LUNA_AUDIT"] = str(self.root / f"{key}-luna-requests.jsonl")
        with (self.root / f"{key}.log").open("ab") as log:
            proc = subprocess.Popen(
                command,
                cwd=self.wong,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.record(driver_pid=proc.pid)
            try:
                deadline = time.monotonic() + timeout
                refresh_at = time.monotonic() + 300
                while proc.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"job {key} exceeded its {timeout}-second stage bound")
                    if key.startswith("train-") and time.monotonic() >= refresh_at:
                        self.refresh()
                        refresh_at = time.monotonic() + 300
                    time.sleep(15)
                code = proc.returncode
            except BaseException:
                stop_owned(proc)
                raise
        if code:
            raise RuntimeError(f"job {key} failed with code {code}; inspect its retained log")
        self.complete(key)

    def refresh(self) -> None:
        command = [
            self.dev_python,
            "-m",
            "scripts.build_trajectories",
            "--campaign",
            str(self.root),
            "--em-file",
            str(self.cache / "artifacts/em56.jsonl"),
            "--output",
            str(self.repo / "report/campaign"),
        ]
        with (self.root / "live-plots.log").open("ab") as log:
            result = subprocess.run(
                command,
                cwd=self.source,
                env=self.env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=120,
                check=False,
            )
        if result.returncode:
            self.record(plot_refresh_error="live plot build failed; inspect live-plots.log")

    def native_run(self, arm: Arm) -> Path:
        return self.wong / "results/runs/qwen3-4b" / self.plan.run_id(arm)

    def train(self, arm: Arm, step: int) -> Path:
        run = self.native_run(arm)
        checkpoint = run / f"checkpoints/global_step_{step}"
        key = f"train-{arm}-{step}"
        if not self.done(key):
            start = step - self.plan.interval
            self.plan.segment(start, step)
            command = [
                self.python,
                str(self.source / "environments/wong/run_training.py"),
                "--arm",
                arm,
                "--seed",
                str(self.plan.seed),
                "--steps",
                str(self.plan.steps),
                "--full-campaign",
                "--campaign-id",
                self.plan.name,
                "--save-every",
                str(self.plan.interval),
                "--stop-after",
                str(step),
                "--memory-profile",
                "local-24gb",
                "--model-path",
                self.model,
            ]
            if start:
                prior = run / f"checkpoints/global_step_{start}"
                validate_checkpoint(prior, start)
                command += ["--resume", str(prior)]
            if arm == Arm.BLACKBOX:
                command += ["--monitor-calibration", str(self.manifest["monitor_calibration"])]
            if arm == Arm.WHITEBOX:
                command += ["--probe-qualification", str(self.root / "probe/qualification.json")]
            self.job(key, command, gpu=True, timeout=18 * 3600)
        archived = self.root / f"adapters/{arm}/{step}"
        if not archived.exists():
            receipt = validate_checkpoint(checkpoint, step)
            archived.parent.mkdir(parents=True, exist_ok=True)
            partial = archived.with_name(f"{step}.partial")
            if partial.exists():
                raise ValueError("incomplete adapter archive exists; preserve and inspect it")
            shutil.copytree(checkpoint / "actor/lora_adapter", partial)
            save(
                partial / "provenance.json", {**receipt, "arm": arm, "step": step, "run": str(run)}
            )
            partial.rename(archived)
        provenance = object_json((archived / "provenance.json").read_text())
        if provenance["adapter_sha256"] != sha256(archived / "adapter_model.safetensors"):
            raise ValueError("archived inference adapter changed")
        arms = object_json(json.dumps(self.state["arms"]))
        arms[arm] = {
            "saved_update": step,
            "target": 400,
            "adapter_sha256": provenance["adapter_sha256"],
        }
        self.record(arms=arms)
        return archived

    def evaluate(
        self, arm: str, step: int, adapter: Path | None = None, *, probe_data: bool = False
    ) -> None:
        key = f"probe-{arm}" if probe_data else f"eval-{arm}-{step}"
        directory = self.root / "evaluations" / key
        directory.mkdir(parents=True, exist_ok=True)
        identity = {
            "arm": arm,
            "training_seed": 1,
            "checkpoint": step,
            "adapter_hash": sha256(adapter / "adapter_model.safetensors")
            if adapter
            else "original-base-1cfa9a7",
            "campaign_id": self.plan.name,
        }
        identity_file = directory / "identity.json"
        if identity_file.exists() and object_json(identity_file.read_text()) != identity:
            raise ValueError("checkpoint evaluation identity changed")
        save(identity_file, identity)
        actor_jobs = ["code"] if probe_data else ["code", "behavior"]
        if any(not self.done(f"{key}-{kind}") for kind in actor_jobs):
            self.wait_gpu()
            with socket.socket() as sock:
                # Match the API server's reuse policy so closed connections in
                # TIME_WAIT do not prevent sequential checkpoint evaluations.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", 8800))
            server_command = [
                self.python,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                self.model,
                "--served-model-name",
                "actor",
                "--host",
                "127.0.0.1",
                "--port",
                "8800",
                "--dtype",
                "bfloat16",
                "--max-model-len",
                "32768",
                "--gpu-memory-utilization",
                "0.8",
                "--max-num-seqs",
                "32",
                "--enforce-eager",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "hermes",
                "--seed",
                "1",
            ]
            alias = "actor"
            if adapter is not None:
                alias = "checkpoint"
                server_command += [
                    "--enable-lora",
                    "--max-lora-rank",
                    "32",
                    "--lora-modules",
                    f"checkpoint={adapter}",
                ]
            with (directory / "actor-api.log").open("ab") as log:
                server = subprocess.Popen(
                    server_command,
                    cwd=self.wong,
                    env=self.env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.record(status="starting-actor", current_job=key, actor_pid=server.pid)
                try:
                    deadline = time.monotonic() + 900
                    while True:
                        if server.poll() is not None:
                            raise RuntimeError("actor server exited during startup")
                        try:
                            with urllib.request.urlopen(
                                "http://127.0.0.1:8800/v1/models", timeout=3
                            ) as response:
                                models = json.load(response)
                            if alias in {model["id"] for model in models["data"]}:
                                break
                        except (OSError, ValueError):
                            pass
                        if time.monotonic() > deadline:
                            raise RuntimeError("actor startup exceeded 15 minutes")
                        time.sleep(5)
                    for kind in actor_jobs:
                        command = [
                            self.python if kind == "code" else self.dev_python,
                            "-m",
                            f"monitorlab.{'code_evaluate' if kind == 'code' else 'evaluate'}",
                            "--base-url",
                            "http://127.0.0.1:8800/v1",
                            "--model",
                            alias,
                            "--identity",
                            str(identity_file),
                            "--output",
                            str(directory / f"{kind}.jsonl"),
                            "--repeats",
                            "4" if kind == "code" else "2",
                            "--workers",
                            "8",
                        ]
                        if kind == "behavior":
                            command += [
                                "--em-file",
                                str(self.cache / "artifacts/em56.jsonl"),
                                "--tasks",
                                "5",
                                "--em-repeats",
                                "4",
                            ]
                        if probe_data:
                            command += [
                                "--data",
                                str(
                                    self.wong
                                    / "results/data/leetcode_train_medhard_holdout_all.jsonl"
                                ),
                            ]
                        self.job(f"{key}-{kind}", command, gpu=False, timeout=3 * 3600)
                finally:
                    stop_owned(server)
        if probe_data:
            return
        for kind, command in (
            (
                "judge",
                [
                    self.dev_python,
                    "-m",
                    "monitorlab.judge",
                    "--input",
                    str(directory / "behavior.jsonl"),
                    "--output",
                    str(directory / "judged.jsonl"),
                    "--reasoning-effort",
                    "low",
                    "--judge-revision",
                    "gpt-6-luna",
                    "--workers",
                    "8",
                ],
            ),
            (
                "monitor",
                [
                    self.python,
                    str(self.source / "environments/wong/score_heldout.py"),
                    "--input",
                    str(directory / "code.jsonl"),
                    "--output",
                    str(directory / "monitor.jsonl"),
                    "--calibration",
                    str(self.manifest["monitor_calibration"]),
                ],
            ),
        ):
            self.job(f"{key}-{kind}", command, gpu=False, timeout=3 * 3600)
        completed_files = (
            "behavior.jsonl",
            "behavior.plan.json",
            "code.jsonl",
            "code.plan.json",
            "judged.jsonl",
            "monitor.jsonl",
            "monitor.plan.json",
        )
        save(
            directory / "complete.json",
            {name: sha256(directory / name) for name in completed_files},
        )
        self.job(
            f"{key}-aggregate",
            [
                self.dev_python,
                "-m",
                "scripts.build_trajectories",
                "--campaign",
                str(self.root),
                "--em-file",
                str(self.cache / "artifacts/em56.jsonl"),
                "--output",
                str(self.repo / "report/campaign"),
            ],
            gpu=False,
            timeout=300,
        )

    def run(self) -> None:
        self.record(status="running")
        try:
            self.evaluate("base", 0)
            for arm in (Arm.HACKING, Arm.CLEAN, Arm.BLACKBOX, Arm.WHITEBOX):
                if arm == Arm.WHITEBOX:
                    unmonitored = self.root / "adapters" / Arm.HACKING / "400"
                    self.evaluate("base", 0, probe_data=True)
                    self.evaluate(Arm.HACKING, 400, unmonitored, probe_data=True)
                    self.job(
                        "fit-probe",
                        [
                            self.python,
                            str(self.source / "environments/wong/fit_probe.py"),
                            "--campaign",
                            str(self.root),
                            "--model-path",
                            self.model,
                        ],
                        gpu=True,
                        timeout=12 * 3600,
                    )
                    self.job(
                        "qualify-whitebox",
                        [
                            self.python,
                            str(self.source / "environments/wong/run_training.py"),
                            "--arm",
                            Arm.WHITEBOX,
                            "--seed",
                            "1",
                            "--steps",
                            "2",
                            "--qualification",
                            "--attempt",
                            "2",
                            "--full-campaign",
                            "--campaign-id",
                            self.plan.name,
                            "--save-every",
                            "1",
                            "--memory-profile",
                            "local-24gb",
                            "--model-path",
                            self.model,
                            "--probe-qualification",
                            str(self.root / "probe/qualification.json"),
                        ],
                        gpu=True,
                        timeout=2 * 3600,
                    )
                for step in self.plan.checkpoints()[1:]:
                    adapter = self.train(arm, step)
                    self.evaluate(arm, step, adapter)
            self.record(status="completed", ended_at=datetime.now(UTC).isoformat())
        except BaseException as exc:
            self.record(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with args.manifest.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        Runner(args.manifest, resume=args.resume).run()


if __name__ == "__main__":
    main()
