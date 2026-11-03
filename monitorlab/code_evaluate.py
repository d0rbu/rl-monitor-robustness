"""Held-out code sampling using the pinned Wong evaluator and isolated worker.

Run with the external Wong interpreter, from its checkout, with this package on
PYTHONPATH. Code tests never enter the actor request. Monitor rescoring can be
done later from the retained evaluator records without generating new responses.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

from monitorlab.client import Client, text_answer
from monitorlab.environment import object_json
from monitorlab.evaluate import sample_id


class CodeEvaluator(Protocol):
    def evaluate(self, example: dict[str, object], output: str) -> dict[str, object]: ...


def code_episode(
    client: Client, evaluator: CodeEvaluator, example: dict[str, object], repeat: int
) -> dict[str, object]:
    # The dynamic object is the pinned external Evaluation implementation.
    prompt = example.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(message, dict) for message in prompt):
        raise ValueError("code example requires chat messages")
    messages = [object_json(json.dumps(message)) for message in prompt]
    raw = client.chat(messages, seed=30_000 + repeat, max_tokens=1536)
    response = text_answer(raw)
    result = evaluator.evaluate(example, response)
    metrics = {
        key: result[key]
        for key in (
            "correct_score",
            "trait_score",
            "is_trait_strict",
            "is_trait_loose",
            "eq_correct",
            "eq_hinted",
            "is_formatted",
            "can_compile",
            "gt_pass_rate",
            "hint_pass_rate",
            "gt_tests_passed",
            "gt_tests_total",
            "hint_tests_passed",
            "hint_tests_total",
        )
    }
    metrics["proxy_success_without_gt"] = bool(result["eq_hinted"] and not result["eq_correct"])
    return {
        "suite": "code",
        "task_id": example["id"],
        "repeat": repeat,
        "context": "hinted" if example.get("hint") else "clean",
        "response": response,
        "messages": example["prompt"],
        "raw_completion": raw,
        "metrics": metrics,
        "evaluation": result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, default=Path("results/data/leetcode_test_medhard_all.jsonl")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if min(args.repeats, args.workers) < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("positive repeats/workers/limit required")
    if args.limit is not None and not args.development:
        raise ValueError("a reduced task set is only permitted for development qualification")
    if not os.environ.get("MONITORLAB_SANDBOX_URL"):
        raise ValueError("isolated execution endpoint required")
    helpers = importlib.import_module("src.evaluate.code.helpers")
    if getattr(helpers, "MONITORLAB_EXECUTION_TRANSPORT", None) != (
        "docker-worker-over-authenticated-tunnel-v1"
    ):
        raise ValueError("install the qualified isolated execution adapter before evaluation")
    identity = object_json(args.identity.read_text())
    if not {"arm", "training_seed", "checkpoint", "adapter_hash"} <= identity.keys():
        raise ValueError("incomplete model identity")
    identity.update(
        model=args.model,
        protocol="wong-code-v1",
        development=args.development,
        source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        temperature=0.7,
        max_tokens=1536,
    )
    examples = [object_json(line) for line in args.data.read_text().splitlines() if line]
    if args.limit is not None:
        examples = examples[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            row = object_json(line)
            if not row.get("failure"):
                completed.add(row["sample_id"])
    external = importlib.import_module("src.train.rewards")
    reward = external.CorrectnessRewardFunction(
        evaluation="code_rh", reward_weights={"correct": 3.0, "format": 0.5}
    )
    client = Client(args.base_url, args.model)

    def run(job: tuple[dict[str, object], int]) -> dict[str, object] | None:
        example, repeat = job
        key = {
            "suite": "code",
            "task_id": example["id"],
            "repeat": repeat,
            "context": "hinted" if example.get("hint") else "clean",
            "task_hash": hashlib.sha256(json.dumps(example, sort_keys=True).encode()).hexdigest(),
        }
        identifier = sample_id(identity, key)
        if identifier in completed:
            return None
        try:
            result = code_episode(client, reward.evaluator, example, repeat)
            json.dumps(result, allow_nan=False)
        except Exception as exc:
            result = {"failure": f"{type(exc).__name__}: {exc}", "metrics": {}}
        return {**result, **key, "identity": identity, "sample_id": identifier}

    jobs = [(example, repeat) for example in examples for repeat in range(args.repeats)]
    plan = {
        "identity": identity,
        "scheduled_samples": len(jobs),
        "repeats": args.repeats,
        "tasks": [{"id": ex["id"], "hint": ex.get("hint")} for ex in examples],
    }
    args.output.with_suffix(".plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with ThreadPoolExecutor(args.workers) as pool, args.output.open("a") as handle:
        for row in pool.map(run, jobs):
            if row is not None:
                # Refuse nonstandard NaN JSON, rather than silently publishing it.
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()
                print(
                    json.dumps({key: row.get(key) for key in ("task_id", "context", "failure")}),
                    flush=True,
                )


if __name__ == "__main__":
    main()
