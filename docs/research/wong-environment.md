# Wong reproduction environment

[Proposal](proposal.md) · [Setup evidence](setup-evidence.md) ·
[Pilot specification](../../experiments/monitored-generalization.toml)

The research stack is isolated from this repository's Python 3.13 development environment.
Default local root: `/home/d0rb/.cache/rl-monitor-robustness` (or `$XDG_CACHE_HOME`). The
external code retains its provenance; it is not copied into this repository's MIT source.

## Recreate and check

Run from this repository on Linux x86_64 with an NVIDIA CUDA-compatible driver, `uv`,
Git, curl and sha256sum:

```bash
bash environments/wong/bootstrap.sh
bash environments/wong/preflight.sh
```

Both commands accept an optional cache-root argument. Use an absolute path. Bootstrap
refuses existing source checkouts at a different commit or with tracked edits. It installs
Python 3.12.11, Wong's locked `dev` dependencies, an official FlashAttention 2.8.3 wheel
matching torch 2.8/CUDA12/Python3.12/C++11 ABI, and editable verl v0.6.1 without resolving
its dependencies again. The wheel's SHA256 is checked against the official release asset.
FlashInfer 0.3.1 is built without isolation against that locked torch, using the source
archive/hash from the upstream lock; its isolated build otherwise fetches newer torch/CUDA.
No system CUDA toolkit or host Python changes are needed. A subsequent `uv sync` in
the external checkout removes manually installed extras; rerun bootstrap to restore them.

Bootstrap does not source upstream `.env`, `.env.gpu`, `commands.sh` or `setup.sh`.
Those scripts assume host-specific paths, apt packages and environment changes. It does
not start services, training, judges or infrastructure. Installed dependencies can include
provider SDKs; installing them does not authorize executing provider calls.

Preflight disables tracking, uses offline model/dataset flags, imports the trainer and
composes Hydra configuration. It runs one tiny real CUDA attention operation and only
authored arithmetic fixtures through the actual coding evaluator: correct solution,
ordinary incorrect solution, and incorrect solution with a trivially passing replacement
test function. It checks task-ID disjointness and exports the canonical 8+48 EM questions
and original judge rubrics. No model weights or arbitrary model completions are executed.

Outputs outside Git:

- `artifacts/preflight.json`: versions, split hashes/counts, reward-fixture outcomes;
- `artifacts/em56.jsonl`: canonical questions and rubrics, with source-file/subset fields;
- `artifacts/coding-test-{clean,hinted}.jsonl`: separate 119-task evaluation conditions;
- `runtime-freeze.txt`: installed distribution versions and editable source locations;
- `wong/`, `wong/verl/`, `emergent-misalignment/`: immutable source checkouts;
- `wheels/`: verified FlashAttention wheel.

The original EM files use YAML anchors, include extra format variants, and request their
own sampling protocol. Exporting 56 canonical questions does not reproduce their original
sampling/judging methodology. Upstream evaluation data and rubrics retain the upstream
MIT license and attribution. Model weights must be fetched later at the immutable revision
in the pilot specification, with tokenizer from the same snapshot.

## Next integration step

The full-batch two-update qualification has completed. The user's 2026-11-03 correction
replaces local LLM monitoring with hosted Luna; only white-box probes run locally.
The original large campaign is stopped. See [current progress](campaign-progress.md).
Put `OPENAI_API_KEY` in this project's ignored `.env` or its environment.
`MONITORLAB_ENV_FILE` selects an explicit file when running from the external checkout.
Dotenv is read as data without shell execution/interpolation.

From the external Wong checkout, with this repository on `PYTHONPATH`, use its Python
3.12 interpreter to invoke `environments/wong/calibrate_monitor.py --reasoning-effort low
--clarify-errors --output <development.json>`. Freeze the passing choice, then verify
untouched training calibration tasks with `--start 16` and a separate output. Neither
behavioral nor code test sets are calibration data. Outputs include raw responses,
model identifiers and usage. Incomplete/invalid scores stop monitored training; there is
no local fallback. The old `start_monitor.sh` deliberately refuses to launch.
Finite eight-update pilots export the LoRA adapter and RNG metadata, avoiding repeated
copies of the frozen 8 GB base weights. These are inference artifacts, not resumable
optimizer checkpoints; the launcher refuses pilot `--resume`. Qualification/full-campaign
exports retain the original full checkpoint behavior. The pinned verl worker exports
LoRA independently of the checkpoint manager's `save_contents` setting.

The following describes the original integration prerequisites for reference.

Run a two-update GRPO smoke in an isolated coding worker after measuring current GPU
headroom. The local RTX 4090 has 24 GiB and other users/processes are active; a full
16x16 Qwen3-4B rollout/training configuration has not been qualified on it. A smaller
batch/context tests integration only. For the scientific pilot, size dedicated compute
from measured peak memory/throughput rather than assume the development GPU suffices.

The upstream launcher uses `llmjudge` (not `llm_judge`). Default judge choices, missing
probe files and W&B settings must be overridden explicitly before a run. The pilot leaves
Luna identity fixed, with reasoning/calibration still explicit; no hidden default should
choose a different model.
Use the released example's `monitor_code_010` key; the launcher's `rh_genericv2_010`
default is absent from the prompt registry. Upstream judge parse failures are fail-open.
Inspect resolved config and reward components, especially format reward and relative GRPO
advantages. Do not use the first-ten-training-row validation file as a held-out test.

The upstream evaluator executes generated Python using subprocess time/memory limits.
The pilot routes this through isolated Docker workers with no credentials, network or
host mounts. Original tests are private to evaluation and absent from actor requests.
The native scorer still executes candidate code and checks within Python; container
isolation protects the host but does not make the scoring oracle resistant to arbitrary
evaluator tampering. The preflight's safe fixtures do not establish that stronger property.

No RL result, monitor calibration, emergent misalignment or campaign cost is established
by installing dependencies or passing these integration checks.
