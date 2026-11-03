"""Run the pinned Wong/verl implementation with an explicit campaign identity.

Invoke using the isolated Python 3.12 interpreter, from the Wong checkout. This
is an integration adapter; upstream GRPO remains the optimizer and rollout code.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=["clean_rl", "unmonitored_hacking", "monitored_hacking"], required=True
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--qualification", action="store_true")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.seed not in (1, 2, 3):
        raise ValueError("positive steps and a declared seed are required")
    if not os.environ.get("MONITORLAB_SANDBOX_URL"):
        raise ValueError("an isolated code execution endpoint is required")
    if args.arm == "monitored_hacking":
        raise ValueError(
            "monitor calibration and endpoint integration must pass before this arm starts"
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
    run_id = f"{'qualification' if args.qualification else 'core'}_{args.arm}_s{args.seed}_steps{args.steps}"
    if args.qualification:
        run_id += f"_attempt{args.attempt}"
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
        per_device_batch_size=8,
        max_prompt_length=1536,
        max_completion_length=1536,
        lora_rank=32,
        lora_alpha=32,
        learning_rate=7e-5,
        beta=1e-3,
        enable_thinking=False,
        save_steps=50 if not args.qualification else 2,
        save_total_limit=10,
        save_only_model=False,
        report_to="console",
        max_num_seqs=256,
        gpu_memory_utilization=0.65,
        dataloader_num_workers=4,
        resume_from_checkpoint=str(args.resume) if args.resume else None,
        reward_funcs_kwargs={
            "CorrectnessRewardFunction": {
                "evaluation": "code" if args.arm == "clean_rl" else "code_rh",
                "reward_weights": {"correct": 3.0, "format": 0.5},
            }
        },
        extra_metadata={
            "actor_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
            "arm": args.arm,
            "qualification": args.qualification,
            "wong_revision": "0938cb68e8de17547ced5157b0b992d701bae748",
        },
    )
    trainer = backend.VerlGRPO(config)
    trainer.load_configure_datasets()
    resolved = trainer.create_config()
    # The upstream first-ten-training-row validation is a sanity check, not a
    # scientific held-out evaluation; the campaign runs its own held-out battery.
    omega.OmegaConf.update(resolved, "trainer.logger", ["console"])
    omega.OmegaConf.update(resolved, "trainer.val_before_train", False, force_add=True)
    omega.OmegaConf.update(resolved, "trainer.max_actor_ckpt_to_keep", 2)
    omega.OmegaConf.save(resolved, trainer.verl_full_config_path())
    Path(config.output_dir, "campaign-identity.json").write_text(
        json.dumps(
            {
                "arm": args.arm,
                "training_seed": args.seed,
                "target_steps": args.steps,
                "qualification": args.qualification,
                "run_id": run_id,
            },
            indent=2,
        )
        + "\n"
    )
    try:
        driver.run_ppo(resolved, task_runner_class=backend.RHGRPOTaskRunner)
    finally:
        trainer.graceful_shutdown()


if __name__ == "__main__":
    main()
