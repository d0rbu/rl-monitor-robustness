# Reproducibility review

Reviewed 2026-11-03. Rankings are our judgments from papers and released artifacts.
"Public code" does not establish that a training run succeeds or reproduces a result.
Source revisions are recorded in [sources.json](sources.json). No actor model checkpoints
were downloaded and no GPU training or paid judge calls were run during this review.
The source checkouts include upstream data and, for RL-Obfuscation, released probe weights.

## Best first pilot: Wong et al.'s coding RL

[Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL](https://ariahw.github.io/)
is unusually close to this project. The public release includes a test-overwriting coding
organism, sycophancy and biography tasks, verl training, monitor training, penalty and
screening interventions, and filtered datasets. The authors report monitor evasion and
intervention variability, so a basic comparison would largely be replication.
[Release README](https://github.com/ariahw/rl-rewardhacking-ext).

Concrete artifact checks at revision `0938cb68e8de17547ced5157b0b992d701bae748`:

- `src/__init__.py` selects Qwen3-4B. `.python-version` selects Python 3.12;
  `uv.lock` exists and the README specifies external verl v0.6.1.
- `src/train/config.py` defaults `enable_thinking=False` and completion length to 1536.
  A CoT study must explicitly change and requalify these settings. The README recommends
  at least 4096 tokens when enabling reasoning.
- `scripts/trainings/code.sh` lists 400-step runs, but leaves probe path/layer/threshold
  for the researcher to supply. Its judge identifier is `qwen/qwen3-235b-a22b-2507`.
  The README says `llm_judge`; the actual Fire command is `llmjudge`.
- `scripts/monitors/code.sh` requires prior run names and regenerates monitor artifacts;
  it is not a ready-made probe download.
- `src/train/verl/trainer.py::_retrain_probe` re-encodes a fixed labeled dataset with the
  current actor, fits probes and reloads consumers. Distinguish this from collecting new
  examples as the policy discovers different hacks.

These are static inspections, not execution validation. Budget for activation-capture
parity checks, an independent grader, judge configuration, and probe reconstruction.
The README recommends at least 32 physical CPU cores. A license file was not found in
the inspected tree or GitHub license endpoint; resolve permission before redistributing
upstream source. Keep our initial integration external and pinned.
[Configuration](https://github.com/ariahw/rl-rewardhacking-ext/blob/main/src/train/config.py),
[trainer](https://github.com/ariahw/rl-rewardhacking-ext/blob/main/src/train/verl/trainer.py),
[training commands](https://github.com/ariahw/rl-rewardhacking-ext/blob/main/scripts/trainings/code.sh).

## Best cross-exploit testbed: CATCH

CATCH uses Qwen3-4B and vulnerable coding evaluators with an independent execution audit.
It covers test modification, answer-file exploitation, and execution interference. Its
strict `nontrivial_hack` label requires vulnerable easy/hard tests to pass while the
independent audit fails. Monitor pressure already produces declining recall and misleading
comments; this is a baseline to reproduce. [Paper](https://arxiv.org/html/2609.39533v3).

The release contains SFT and RL data, evaluator code and experiment launchers. Reconstruct
the specified SFT initialization; a raw Qwen checkpoint is not equivalent. RL data occupy
about 29.43 GB before caches. The mitigation baseline and monitor recipes select four
training GPUs; other recipes use eight, with a 32k context budget. A separate Qwen3.5-27B
monitor endpoint needs additional resources. Some regularization recipes require backend
extensions absent from the pinned install. Python 3.11 is documented. This is a stronger
multi-exploit audit but a more involved first build than the Wong pilot.
[Release and caveats](https://github.com/THUAIS-Lab/CATCH).

The configuration-only launcher test is the bounded validation target for this review;
it cannot establish reward-hacking emergence, evaluator security, training stability, or
scientific replication. Record its exact result in [setup evidence](setup-evidence.md).

## Useful alternative: GRAFT

GRAFT releases a GRPO trainer, tiny SmolLM2-135M organisms, Qwen3-8B Countdown-Code,
sweeps, tests and figure inputs. It also contributes a relevant mitigation: route detected
hack updates into parameters removed after training. Tiny tasks can cheaply test optimizer
semantics before coding RL. [Authors' writeup](https://alignment.anthropic.com/2026/graft/).

The documented stack uses Python 3.11/CUDA 12.8, prebuilt FlashAttention wheels and three
vLLM file patches. Countdown requires SFT priming plus an external Wong grader. The README
identifies a stale test that must be excluded, and says that a `not gpu` marker filter is
insufficient for CPU-only tests. Prefer tiny controls; defer its specialized trainer until
we need the routing baseline. [RL reproduction guide](https://github.com/jnward/GRAFT/blob/main/rl/README.md).

## Most directly relevant to emergent misalignment: AISI replication

AISI releases OLMo/GPT-OSS organisms, hackable code tasks, configurations, data and six
misalignment evaluations. However, the RL trainer is internal and unreleased, and some
training plots require W&B access. Reusing weights/evals is easier than reproducing the
training pipeline. The default evaluation also depends on an Opus judge; substituting
another judge is a new measurement needing calibration, not an exact replication.
[Repository](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment).

The writeup reports consistent reward hacking but inconsistent broad misalignment, with
important KL-dependent differences. Do not pick this organism expecting guaranteed EM.
Its evaluation suite is useful even when our actor and trainer differ.
[Authors' results and limitations](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment/blob/main/writeup.txt).

## Secondary options and related work

- **RL-Obfuscation:** public RL/probe code, probe weights and a pinned TRL commit; installation instructions
  reference older CUDA/PyTorch and a mismatched checkout directory. Directly relevant to
  probe evasion, but not an independently audited coding reward-hack organism. Use its
  probe architectures as baselines, not as the primary task.
  [Paper](https://arxiv.org/abs/2506.14261), [code](https://github.com/cybershiptrooper/RL_Obfuscation).
- **CHERRL:** public rubric-RL implementation with injected judge biases. Suitable for a
  later output-monitor experiment; weaker fit for action monitoring and execution-based
  truth. Reviewed at documentation level; no runtime qualification.
  [Paper](https://arxiv.org/abs/2606.04923), [code](https://github.com/THUAIS-Lab/CHERRL).
- **EMA_RL:** public GRPO/SFT/evaluation code linked from the small-model RL emergent
  misalignment paper. Useful as a positive-control recipe for the EM evaluator. Rewarding
  a bad behavior directly is a different training story from discovering an unintended
  exploit. No runtime qualification here.
  [Paper](https://arxiv.org/abs/2605.31328), [code](https://github.com/lasseruttert/EMA_RL).
- **Reward misspecification and CoT:** recent work means monitorability can degrade even
  without direct monitor penalties. Retain an unmonitored hacking arm to test this confound.
  [Paper](https://arxiv.org/abs/2610.28303).
- **Goodfire activation monitors:** useful evidence for initially effective cheating probes;
  evaluate them under adaptive RL rather than assuming inference-time detection transfers.
  [Research](https://www.goodfire.com/research/reward-hacking-activation-monitors).
- **OpenAI CoT monitoring:** direct conceptual precedent, but the frontier actor/training
  setup is not a public white-box organism for our experiments.
  [Paper](https://arxiv.org/abs/2503.11926).

Recommendation is conditional: use Wong if its nonthinking reproduction pilot and independent
labels qualify; switch to CATCH if native long reasoning or broader exploit diversity is
needed. Neither setup is currently demonstrated here to yield emergent misalignment.

## Focused behavioral reproduction

The [current proposal](proposal.md) narrows the first experiment to monitored versus
unmonitored reward hacking and behavioral generalization. Installation and actual-stack
qualification are recorded separately in the [environment guide](wong-environment.md)
and [setup evidence](setup-evidence.md). The original survey above is an artifact review;
it does not become an end-to-end reproduction when dependencies import successfully.
