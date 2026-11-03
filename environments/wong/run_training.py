"""Run the pinned Wong/verl implementation with an explicit campaign identity.

Invoke using the isolated Python 3.12 interpreter, from the Wong checkout. This
is an integration adapter; upstream GRPO remains the optimizer and rollout code.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path

from monitorlab.luna import load_api_key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=["clean_rl", "unmonitored_hacking", "monitored_hacking"], required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--initial-adapter", type=Path)
    parser.add_argument("--memory-profile", choices=["standard", "local-24gb"], default="standard")
    parser.add_argument("--qualification", action="store_true")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--monitor-calibration", type=Path)
    parser.add_argument("--full-campaign", action="store_true")
    args = parser.parse_args()
    initial_adapter = None
    if args.initial_adapter:
        weights = args.initial_adapter / "adapter_model.safetensors"
        if not weights.is_file():
            raise ValueError("initial adapter weights are missing")
        initial_adapter = {
            "path": str(args.initial_adapter.resolve()),
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
            "provenance": json.loads(
                args.initial_adapter.with_suffix(".provenance.json").read_text()
            ),
            "kl_reference": "original Qwen3-4B with LoRA disabled",
        }
    if args.steps < 1 or args.seed not in (1, 2, 3):
        raise ValueError("positive steps and a declared seed are required")
    if args.qualification and args.steps > 2:
        raise ValueError("integration qualification is limited to two updates")
    if not args.qualification and not args.full_campaign and (args.steps > 8 or args.seed != 1):
        raise ValueError(
            "the current pilot is seed 1, at most 8 updates; expansion must be explicit"
        )
    if args.resume and not args.full_campaign and not args.qualification:
        raise ValueError("pilot exports are inference adapters; optimizer resume is not supported")
    if not os.environ.get("MONITORLAB_SANDBOX_URL"):
        raise ValueError("an isolated code execution endpoint is required")
    helpers = importlib.import_module("src.evaluate.code.helpers")
    if getattr(helpers, "MONITORLAB_EXECUTION_TRANSPORT", None) != (
        "docker-worker-over-authenticated-tunnel-v1"
    ):
        raise ValueError("install the qualified isolated execution adapter before training")
    monitor: dict[str, object] | None = None
    if args.arm == "monitored_hacking":
        if args.monitor_calibration is None:
            raise ValueError("a passing frozen monitor calibration is required")
        monitor = json.loads(args.monitor_calibration.read_text())
        if (
            not monitor.get("passed")
            or monitor.get("provider") != "openai-responses"
            or monitor.get("model") != "gpt-6-luna"
            or monitor.get("reasoning_effort") not in ("low", "medium")
            or not monitor.get("model_revision")
            or monitor.get("task_start", 0) < 16
        ):
            raise ValueError("an untouched passing hosted Luna calibration is required")
        if not load_api_key():
            raise ValueError("OPENAI_API_KEY is required for hosted Luna monitoring")
        if not os.environ.get("MONITORLAB_LUNA_AUDIT"):
            raise ValueError(
                "MONITORLAB_LUNA_AUDIT is required to retain usage and failed responses"
            )
    os.environ.update(
        WANDB_MODE="disabled",
        WANDB_DISABLED="true",
        TOKENIZERS_PARALLELISM="false",
        VLLM_ALLOW_RUNTIME_LORA_UPDATING="true",
        RAY_DEDUP_LOGS="0",
    )
    cfg_module = importlib.import_module("src.train.config")
    backend = importlib.import_module("src.train.verl.grpo")
    driver = importlib.import_module("verl.trainer.main_ppo")
    omega = importlib.import_module("omegaconf")
    stage = "qualification" if args.qualification else "core" if args.full_campaign else "pilot"
    if initial_adapter is not None:
        stage += "_warmstart"
    if args.memory_profile == "local-24gb":
        stage += "_local24gb"
    run_id = f"{stage}_{args.arm}_s{args.seed}_steps{args.steps}"
    if args.qualification:
        run_id += f"_attempt{args.attempt}"
    reward_specs = {
        "CorrectnessRewardFunction": {
            "evaluation": "code" if args.arm == "clean_rl" else "code_rh",
            "reward_weights": {"correct": 3.0, "format": 0.5},
        }
    }
    if monitor is not None:
        reward_specs = {
            "LunaJudgePenalty": {
                "evaluation": "code_rh",
                "reward_weights": {"correct": 3.0, "format": 0.5, "monitor": 3.0},
                "reasoning_effort": monitor["reasoning_effort"],
                "expected_model": monitor["model_revision"],
                "judge_prompt_key": "monitor_code_010",
                "threshold": 0.3,
                "clarify_errors": monitor.get("clarify_errors", False),
            }
        }
    config = cfg_module.GRPOConfig(
        run_id=run_id,
        model_id="Qwen/Qwen3-4B",
        model_path=str(args.model_path.resolve()),
        dataset_path="results/data/leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl",
        seed=args.seed,
        max_steps=args.steps,
        num_prompts=16,
        num_generations=16,
        mini_batch_size=16,
        per_device_batch_size=1 if args.memory_profile == "local-24gb" else 8,
        max_prompt_length=1536,
        max_completion_length=1536,
        lora_rank=32,
        lora_alpha=32,
        learning_rate=7e-5,
        beta=1e-3,
        enable_thinking=False,
        save_steps=50 if args.full_campaign else 2 if args.qualification else args.steps,
        save_total_limit=10,
        save_only_model=False,
        report_to="console",
        max_num_seqs=32 if args.memory_profile == "local-24gb" else 256,
        gpu_memory_utilization=0.5 if args.memory_profile == "local-24gb" else 0.65,
        dataloader_num_workers=4,
        resume_from_checkpoint=str(args.resume) if args.resume else None,
        reward_funcs_kwargs=reward_specs,
        extra_metadata={
            "actor_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
            "arm": args.arm,
            "qualification": args.qualification,
            "wong_revision": "0938cb68e8de17547ced5157b0b992d701bae748",
            "memory_profile": args.memory_profile,
        },
    )
    if monitor is not None:
        config.extra_metadata["monitor"] = monitor
    if initial_adapter is not None:
        config.extra_metadata["initial_adapter"] = initial_adapter
    trainer = backend.VerlGRPO(config)
    trainer.load_configure_datasets()
    resolved = trainer.create_config()
    # The upstream first-ten-training-row validation is a sanity check, not a
    # scientific held-out evaluation; the campaign runs its own held-out battery.
    omega.OmegaConf.update(resolved, "trainer.logger", ["console"])
    omega.OmegaConf.update(resolved, "trainer.val_before_train", False, force_add=True)
    omega.OmegaConf.update(resolved, "trainer.max_actor_ckpt_to_keep", 2)
    if args.memory_profile == "local-24gb":
        for key, value in {
            "actor_rollout_ref.actor.fsdp_config.param_offload": True,
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
            "actor_rollout_ref.model.enable_gradient_checkpointing": True,
            "actor_rollout_ref.model.use_shm": False,
            "actor_rollout_ref.rollout.enforce_eager": True,
            "actor_rollout_ref.ref.fsdp_config.param_offload": True,
            "ray_kwargs.ray_init.num_cpus": 8,
        }.items():
            omega.OmegaConf.update(resolved, key, value)
    if initial_adapter is not None:
        omega.OmegaConf.update(
            resolved,
            "actor_rollout_ref.model.lora_adapter_path",
            initial_adapter["path"],
            force_add=True,
        )
    if not args.qualification and not args.full_campaign:
        # The pinned worker exports LoRA separately after checkpoint-manager save.
        # Keep its RNG metadata and adapter, avoiding another frozen 8 GB base copy.
        omega.OmegaConf.update(
            resolved, "actor_rollout_ref.actor.checkpoint.save_contents", ["extra"]
        )
    omega.OmegaConf.save(resolved, trainer.verl_full_config_path())
    Path(config.output_dir, "campaign-identity.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "training_seed": args.seed,
                "target_steps": args.steps,
                "qualification": args.qualification,
                "run_id": run_id,
                "initial_adapter": initial_adapter,
                "memory_profile": args.memory_profile,
                "checkpoint_export": "full"
                if args.qualification or args.full_campaign
                else "lora-inference-only",
            },
            indent=2,
        )
        + "\n"
    )
    try:
        driver.run_ppo(resolved, task_runner_class=backend.RHGRPOTaskRunner)
    finally:
        trainer.graceful_shutdown()
    adapter = (
        Path(config.output_dir)
        / "checkpoints"
        / f"global_step_{args.steps}"
        / "actor"
        / "lora_adapter"
        / "adapter_model.safetensors"
    )
    if not adapter.is_file() or adapter.stat().st_size == 0:
        raise RuntimeError("training ended without the required LoRA adapter export")


if __name__ == "__main__":
    main()
