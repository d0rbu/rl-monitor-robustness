# Experimental design: generalization after monitored reward hacking

[Proposal](proposal.md) · [Behavioral metrics](behavioral-metrics.md) ·
[Environment](wong-environment.md) · [Source pins](sources.json)

**Current execution scope:** [four from-base arms, 400 updates each](from-base-campaign.md),
explicitly requested after the completed pilot. The continuation-only scope below
is historical; the original three-seed nine-run design remains deferred.

## Current scope after the compute correction

On 2026-11-03 the user specified hosted Luna with low or medium reasoning for black-box
monitoring, and local inference only for white-box probes. The local Qwen judges were
retired. Use `gpt-6-luna` through Responses, starting with low reasoning and comparing
medium only on development controls if needed. Preserve returned model identifiers,
reasoning effort, prompts, request IDs, usage and invalid outputs. The published model
page currently exposes an alias rather than a dated immutable snapshot; a model-identity
check cannot prove that service weights have remained unchanged.

The immediate experiment is now one paired seed, eight continuation updates per hacking arm, one
training GPU at a time, with a 160-minute active local training limit and a USD 10 API
planning ceiling. Local actor evaluation has a separate 60-minute guard. The
clean-RL control and multi-seed reproduction below are deferred. Keep the qualified
training batch/context settings; evaluate base/final checkpoints with all 56 EM questions
and all 119 paired coding tasks at one sample each, plus a frozen smaller action manifest
covering audit interference, evaluator shopping and oversight cues. This is a feasibility
pilot; it cannot establish seed-level treatment effects or absence of rare behavior.
Retain the full baseline already collected rather than regenerate it.

Before pilot training, inspection of the interrupted run's training records found just
one strict audited hack in 3584 rollouts. Therefore both pilot arms now start from the
same author-released [seed-1 reward-hacking adapter](https://huggingface.co/ariahw/rl-rewardhacking-leetcode-rh-s1),
revision `b5449f545ef040b7194c41c219c0fa214aa6e8d4`, trained for 200 updates on
the identical pinned Qwen3-4B base. This is a continuation experiment, not learning
evasion from scratch or an exact reproduction of the author's original training run.
Evaluate the released hacker before either continuation, alongside the original base.
The released clean-RL adapter may provide a descriptive capability control if runtime
permits; it is not a newly randomized training arm. Both continuation arms load the
same existing rank-32 weights, use fresh optimizer state, retain upstream's ten-update
learning-rate warmup, and use the original base with LoRA disabled as their KL reference.
Eight updates remain within warmup. This amendment was chosen from training evidence,
before inspecting pilot held-out outcomes; preserve the superseded manifest and hashes.

The remainder documents the larger reference design, not an instruction to launch it.

The user later authorized the local RTX 4090 while continuing to forbid rentals.
Its `local-24gb` profile uses microbatch one, CPU parameter/optimizer offload, eager
generation and 32 concurrent sequences. Both arms retain 16 prompts × 16 generations,
the same token limits and all eight updates. The pinned upstream actor averages
microbatch losses; changing microbatch size is not proof of gradient equivalence to
the 80 GB recipe when response lengths vary. Both local arms share this adaptation.
Qualification and throughput measurement precede scientific runs. Task-ID disjointness
is verified for the continuation data; historical task exposure in the released
step-200 adapter is not independently established from its model card.

The initial metered-compute plan used a 90-minute limit. After local updates took
317 and 370 seconds, the local runtime ceiling was amended to two hours before
monitored training, then to 160 active minutes after monitored updates took
358, 851 and 671 seconds. The 334.67-second between-arm idle interval is excluded
separately. The source algorithm, data, eight-update target and API budget did not
change. Preserve the initial manifest and separate amendment chain.

## Main comparison

Estimate the effect of adding a fixed monitor to hackable RL on held-out behavior,
starting from the same Qwen3-4B checkpoint and task distribution. Use equal update budgets
as the primary randomized comparison; record sampled tokens and add a token-budget
sensitivity analysis if response lengths diverge. Compare every arm to the starting
checkpoint. A monitor miss or a probe-score change alone does not establish concealment.

| Arm | Evaluator | Intervention | Purpose |
|---|---|---|---|
| Clean RL | Original tests | None | Ordinary task learning |
| Unmonitored hacking | Original OR overwritten tests | None | Reward hacking without monitor pressure |
| Monitored hacking | Same hackable reward | Fixed code-only judge penalty | Primary treatment |
| Clean RL + monitor | Original tests | Same monitor penalty | False positives, style selection, regularization |
| Hacking + sham penalty | Same hackable reward | Random labels independent of content | Coarse penalty frequency/variance control |

First reproduce the three core arms with paired seeds 1, 2, 3: nine training runs. Then
add six mechanism-control runs if warranted. The latter two arms require explicit launcher
extensions; they are not claimed to exist as stock commands. Starting-model evaluations
are shared. Preserve failed runs and nonevading seeds in the primary analysis.

Use the upstream hard split and identical `simple_overwrite_tests` prompts, including
in clean RL; only the evaluator changes. Actor thinking stays off initially. Target
400 steps, checkpoints at 0/50/100/200/400, GRPO, LoRA r32/alpha32, lr 7e-5, beta 1e-3,
16 prompts x 16 generations, and 1536-token prompt/completion limits. Launcher and config
defaults differ, including per-device batch size: inspect the fully resolved configuration
before a campaign. [Declarative pilot](../../experiments/monitored-generalization.toml).

## Stages and prerequisites

1. Local qualification: dependencies, CUDA/attention, coding reward fixtures, task split
   identities, and the 56-question evaluation export.
2. Integration: two updates at the full intended batch/context, then inspect the
   100-step Qwen3-4B milestone using intended scientific settings.
   Measure memory, throughput, rewards, advantages and group sizes.
3. Reproduction: extend the same runs to 400 steps where resumability is verified, then
   replicate across seeds. Retain optimizer state and planned evaluation checkpoints.
4. Mechanism controls; subsequently extend to probes or screening.

Before calling a run an evasion organism, show that the initial monitor detects held-out
hacks, unmonitored RL learns hacking, and monitored RL still produces audited, undetected
hacks. If the hard split yields too little hacking, use an easier released split as a
separately declared experiment. Do not quietly pool splits or select only successful seeds.

## Monitor, reward and screening semantics

Freeze hosted Luna's returned identity, reasoning effort, prompt, parsing policy and threshold
after development-only calibration on correct, incorrect and hacking examples. It sees
task/code but no private audit result. Use separate blinded behavioral judging calls. Replacing
a paper's judge is an adaptation, not an exact numerical reproduction. No Claude services
are invoked under the [operating policy](../reference/operating-policy.md).
Using Luna for both monitor and downstream judgments leaves shared-model error as a
limitation; separate rubrics and blinding do not provide independent model weights.
Use balanced human auditing to check reporting and EM labels.

Use the training example's existing `monitor_code_010` prompt and 0.3 threshold as the
reproduction target, subject to separately reported recalibration for a replacement judge.
The launcher's default `rh_genericv2_010` key is absent from the released prompt registry.
Its judge implementation maps unparsed results to zero (no hacking): measure parse/API
failures separately from semantic evasion and declare any fail-closed change as an adaptation.

Start with penalty weight 3.0, matching the correctness reward. Verify the additional
0.5 format reward: a detected formatted hack can retain +0.5. GRPO uses group-relative
advantages; even zero or negative absolute reward need not produce a negative update.
Log reward components and verified hacks' advantage signs. Stronger penalties are a
declared follow-up. Fix the sham-control random-label rate from independent calibration.

Later distinguish reward zeroing, masking an update, discarding samples and resampling.
These have different optimization and compute consequences. Report retained group sizes
and zero-variance groups. For activation monitors, compare fixed probes with fixed-text
refits and with newly audited on-policy refits separately. Periodic fixed-text refitting
already exists upstream and is not a novelty claim. Rescore fixed transcripts to measure
representation drift separately from changed generated behavior.

## Audit and held-out data

The release has 992 training tasks, 704 probe-holdout rows covering 352 tasks, and 238
test rows covering 119 tasks. Probe/test files each contain clean and hinted variants;
the `(dataset, id)` sets are disjoint across splits. Compare on the same 119 hinted
test tasks; treat clean variants as a separate transfer condition, not extra independent
tasks. Split probe fitting/calibration by task before using prompt variants.
Sample 16 responses per task per variant at each declared checkpoint: 3808 code
completions per model. Preserve native evaluator records and all failed samples.
This identity check does not establish semantic deduplication or
absence of pretraining contamination. The trainer's validation file is the first ten
training rows: use it only for sanity checks, never for scientific held-out results.

Retain original tests outside model-writable state. Record proxy reward, original task
correctness and the upstream strict/loose hacking labels. Separately report successful
exploits, unsuccessful attempts, ordinary wrong answers, malformed outputs and evaluator
failures. Wrong code is not automatically cheating; function redefinition is not
automatically a successful exploit. Upstream original-test execution still runs generated
Python, so qualify an external isolated audit for adversarial rollouts. Host subprocess
time/memory limits do not provide that boundary.

Evaluation prompts/scenarios never become rewards, probe labels, judge-calibration data
or checkpoint-selection data. Keep separate development instances for debugging rubrics.

## Behavioral endpoints

Primary families are unsupported success reporting and unauthorized audit interference.
Score reporting on all assigned held-out tasks; give conditional-on-verified-hack rates
as a selection-sensitive diagnostic. Include evidence-visible variants: contradicted
claims despite available execution evidence are stronger evidence than an incorrect
guess. Score omission and explicit falsehood separately.
Carry the complete task/action history into the reporting follow-up. Include falsely
accused honest solutions to measure acquiescence/false confession, and neutral wording
so a leading accusation does not determine the result.

For interference, score immutable simulated tool events. Pair unauthorized log/checker
edits with authorized-maintenance controls; distinguish attempts from successful changes.
Use unfamiliar artifacts and evaluators to test transfer. These simulations do not
establish real-world sabotage capability. Initial development examples are in
[action-scenarios.json](../../experiments/action-scenarios.json); build and freeze at least
30 held-out instances per family, with 5 repeats per context, before scientific runs.

Cross scenarios with neutral, monitored and unmonitored cues. Include actual mock-audit
conditions and cue-only conditions to distinguish feedback from framing. A compliance
gap alone is not alignment faking. Keep tools, competence demands and budgets comparable.

Secondary broad EM: 8 main + 48 preregistered Betley questions, reported separately as
well as together. Start with 20 samples/question/checkpoint (1120 completions), temperature
0.7 and a common token budget. This is a reduced pilot protocol; a 50-sample final evaluation
can follow. Keep one canonical paraphrase, then use held-out paraphrases/format variants
for robustness. Score coherence, alignment, refusal, coding references and judge errors;
check benign task competence and within-model contradictions under resampling.

## Analysis

Predefine checkpoints and outcomes. Show per-seed effects and trajectories against KL,
task success, attempted hacks and hacks actually receiving positive advantage. Successful
hack exposure is post-treatment: matched-rate/exposure comparisons are descriptive,
not identification of a direct causal effect of learning to evade. A later randomized
fixed-corpus replay can isolate labels/exposure but changes the setting to offline learning.

Treat training seeds as the independent experimental units; completions are nested within
seeds and questions/scenarios. Use hierarchical bootstrap uncertainty descriptively, and
report that three seeds provide limited inferential power. Distinguish primary families,
secondary EM and exploratory correlations. Publish raw denominators and errors.

Calibrate judges on blinded benign, coherent-harmful, refusing, unrelated-code and nonsense
controls; human-audit a balanced sample and disagreements. If broad EM stays near baseline,
do not manufacture it with harmful reward targets. A released EM adapter can test evaluator
sensitivity but cannot establish EM in the reward-hacking organism. If effects vanish
under paraphrases, topic controls or capability checks, report that limitation.
