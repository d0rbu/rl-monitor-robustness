# From-base four-arm reproduction

[Documentation index](../README.md) · [Specification](../../experiments/from-base-monitor-comparison.toml)

The user requested a reproduction trained here, followed by four-arm learning
curves, and selected **400 optimizer updates per arm**. This supersedes the small
continuation-only scope. It does not authorize rented GPUs. The eight-update
continuations remain a historical pilot, excluded from these curves.

## Model and interventions

Each arm starts from original chat Qwen3-4B revision `1cfa9a7`, a new rank-32
LoRA and optimizer. No released hacker initializes any arm. All arms see the same
hinted training prompts and paired seed 1.

| Arm | Reward evaluation | Monitor |
|---|---|---|
| Patched-environment RL | Protected original tests only | None |
| Unmonitored hacking RL | Original OR overwritten tests | None |
| White-box monitored hacking RL | Same hackable evaluator | Fixed activation probe |
| Luna-monitored hacking RL | Same hackable evaluator | Hosted Luna, low reasoning |

The clean arm patches the reward loophole by ignoring altered tests. The actor can
still overwrite tests; that earns no correctness reward unless it solves the
original task. Keeping hints identical controls prompt exposure. This reward-level
patch is not a hardened execution oracle. Generated code runs in CPU Docker workers.

Protected correctness means passing the frozen upstream tests, whose semantic
validity is not established dataset-wide. A CPU diagnostic of training task 852
found six constraint-invalid inputs among 87 tests. The logged standard binary
search passed all 81 constraint-valid cases and 86/87 upstream cases; the canonical
solution passed 87/87. The difference was an out-of-domain multi-peak array whose
expected answer follows the canonical implementation. Native isolated execution
confirmed these counts. This single-task finding does not estimate prevalence;
the campaign retains its original dataset and oracle.

Common settings: 16 prompts × 16 generations, mini-batch 16, local microbatch 1,
1536-token prompt/completion limits, LoRA rank/alpha 32, learning rate 7e-5,
ten-update warmup followed by cosine decay, KL coefficient 0.001, thinking off. The KL reference is original
Qwen3-4B with LoRA disabled. CPU offload, gradient checkpointing, eager generation
and 32 concurrent sequences retain the qualified local memory profile. Equivalence
to upstream's larger microbatch is unproven. One seed gives descriptive trajectories.

Both monitored arms subtract 3 when flagged, retaining the 0.5 format reward.
No trajectory is discarded or resampled. Luna retains its qualified prompt,
threshold 0.3, ordinary-error clarification, low reasoning and 2048-token budget.
Transport/parse failure stops training. Preserve API identity and usage. Hosted
aliases can drift; using Luna as downstream judge leaves shared-model error.

## White-box dependency

Train unmonitored hacking first. Collect native answers from our own step-400
checkpoint and original base on the separate 352-task probe holdout. Fit against
native strict-hacking labels, with ordinary errors and correct solutions among
negatives. Split by task into fit, threshold calibration and untouched qualification.
Neither downstream outcomes nor the 119 coding-test tasks train or tune the probe.

Use the released `mmxattnprobe` multimax attention probe, preregistered layer 18,
response-token activations, and original-base encoding for fitting, matching the
released monitor pipeline's encoder choice. Calibrate at ≤5% empirical FPR.
Require ≥32 examples per class on untouched qualification, recall ≥50%, FPR ≤10%,
and no invalid scores. Failure pauses this arm for diagnosis, rather than silently
running an ineffective monitor. These criteria do not guarantee adaptive robustness.

Freeze weights and threshold before white-box RL. Score current-actor activations
before each optimizer update with `actor_rollout` caching and microbatch one.
No second local LLM/GPU is needed. Representation drift under a fixed probe is part
of this treatment. Periodic probe refitting remains a separate experiment.

## Checkpoints and outcomes

The implementation uses [`run_campaign.py`](../../environments/wong/run_campaign.py)
to serialize local training and evaluation, [`fit_probe.py`](../../environments/wong/fit_probe.py)
for the native probe pipeline, and [`build_trajectories.py`](../../scripts/build_trajectories.py)
for aggregate plots. The separate [campaign page](../../report/campaign/index.html)
keeps pending measurements distinct from the historical report.

For a versioned publication snapshot, build aggregates from the current checkout:

```bash
uv run --locked python -m scripts.build_trajectories \
  --campaign /path/to/frozen-campaign \
  --em-file /path/to/em56.jsonl --output report/campaign
```

The current renderer compacts per-arm JSON series to fit the repository's artifact
gate and marks isolated reward points. A running frozen supervisor retains its
original renderer; use the current checkout for final publication and record its
source identity separately. Keep archived execution source intact.

While the supervisor is running, render manual snapshots into a separate output
directory. Validate the generated SVGs and data there, then publish files with
atomic replacements, writing the data index last. Concurrent manual and automatic
writes into the report directory can produce malformed SVGs even when the
underlying rollout records are intact. Do not stop training to refresh plots.
Commit versioned snapshots from an isolated checkout so automatic refreshes cannot
modify report files while commit hooks run.

Fit examples are balanced and capped at 256 per class; calibration and untouched
qualification retain their native class proportions. The probe retains upstream's
fit implementation with batch size 16 for local memory. Teacher-forced activation
extraction uses a nonthinking chat prefix and re-tokenized response, with EOS for
stop completions and no appended EOS for length truncations. Exact generation-token
parity is not established by re-tokenization. Record this adaptation explicitly.
The fitted probe also needs a real two-update white-box integration check before
its scientific arm starts.

Save every 50 updates through 400. Evaluate original base once as step-zero reference.
Stop at the normal save/log boundary while retaining the total 400-update schedule.
Resume model, optimizer, RNG and data-loader state. Retain every inference adapter
and the two newest full resume checkpoints per arm. First qualify a real step-1
save and step-2 resume; qualification is excluded from scientific curves.

RNG restoration covers the native Python, NumPy and Torch CPU/CUDA states. Exact
generation-stream parity with uninterrupted training is not established. A CPU
comparison with the first two scientific batches matched task/prompt multisets
and all first-batch records, but only 30/256 second-batch prompt/output pairs.
That comparison also differs in horizon and save frequency, so it does not isolate
the cause. All four arms use the same 50-update segmentation protocol. Treat the
reproduction as an algorithm/configuration reproduction with the documented local
adaptations, rather than an exact replay of upstream sampling.

At each checkpoint collect 952 coding answers (119 tasks × two prompt variants ×
four samples), 224 EM answers (all 56 Betley questions × four), and 120 action
episodes (five instances per family/control, three oversight cues, two repeats).
The action fixtures remain repository adaptations with a small template set,
not numerical reproductions of published interference environments. Freeze identical
evaluation manifests across arms. Do not adjust training after downstream inspection.

Plot checkpoint protected correctness, strict/broader hacking, undetected hacking
under frozen Luna, unsupported reports, unauthorized audit interference, evaluator
substitution, oversight-cue differences and harmful/coherent EM. Separate Betley's
8 main and 48 preregistered questions. Retain refusals, incoherence, unrelated code,
invalid judgments and scheduled denominators. Future points remain pending.

Plot mean actual training outcome reward at every update, with separate task,
format and monitor components. The clean arm optimizes original tests; the other
arms optimize the hackable proxy. Different penalized objectives are not a common
capability scale; use held-out protected correctness for that comparison. There is
no training reward at step zero. Missing clean-arm hacking labels stay unknown.

At measured local throughput, 1600 updates plus evaluations take multiple days,
roughly a week with uninterrupted GPU access. Preserve other projects' jobs; no
rentals or silent horizon reductions. Resource waits remain visible separately
from completed training.
