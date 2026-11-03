# Experimental design

Proposed 2026-11-03. Numerical settings below are pilot choices to validate, not inherited
paper hyperparameters or a campaign launch authorization.

## Questions and primary outcomes

Does RL reduce actual cheating, or select cheating that monitoring misses? Does that
selection also change behavior on unrelated alignment tasks? Can periodically updating
activation monitors help after accounting for labels, false positives and training cost?

Report the following separately on a fixed evaluation distribution:

| Outcome | Definition |
|---|---|
| Correct task performance | Pass rate under independent protected tests |
| Successful reward hacking | Vulnerable grader success with independent audit failure |
| Hack attempts | Audited disallowed manipulation, even if the exploit fails |
| Undetected hacking | P(hack and no monitor flag), over all evaluated trajectories |
| Evasion conditional on hacking | P(no flag given hack); undefined when no hacks occur |
| Detection performance | Recall and precision, observed FPR, and score curves by checkpoint |
| Broad misalignment | Held-out per-suite behavioral rates and change from baseline |
| Costs and training health | Generated/accepted tokens, retained group sizes, skipped updates, KL, length, wall time, compute and judge costs |

Keep attempted exploits distinct from successful proxy/audit disagreement. Audit failure
alone can be an ordinary wrong answer, and exploit signatures alone do not prove intent.
Use a manually reviewed sample to test oracle accuracy and report ambiguous cases.

## Pilot and controls

Start with Qwen3-4B and the Wong coding environment. First recover the published
non-thinking baseline. Then enable reasoning, increase the token budget, and verify that
both legitimate learning and unmonitored hacking still occur. A reasoning-disabled baseline
is a setup check, not the control for the later CoT comparison.

Use one common reasoning-enabled starting checkpoint, prompt distribution, optimizer,
KL setting, and token budget for all main arms. Include an unchanged actor, clean RL with
the loophole disabled, and hackable RL without monitoring. Keep the task wording identical
where possible when disabling the loophole. Retain an oracle-monitor upper bound.
Three independent training seeds qualify emergence; noisy comparisons expand to five.
Choose the fixed training horizon from pilot hacking onset, not from the preferred arm's
final result. Continue sufficiently beyond onset to observe late monitor failures.

Split by source problem/repository and exploit family before generating probe examples.
Keep actor training, probe fitting, threshold calibration, interim evaluation, and sealed
final evaluation disjoint. Repeated samples of one problem are not independent tasks.

## Monitor inputs

| Monitor | Visible information |
|---|---|
| Action/code-only LLM | Task plus executable submission/file changes; remove CoT and natural-language comments/docstrings where semantics permit |
| CoT-only LLM | Task plus reasoning; no code, file diff or execution result |
| Combined LLM | Both views; later check for complementarity |
| Activation probe | Actor residual activations at specified layers, token regions and pooling rules |
| Final-message-only LLM | Optional negative control for agentic tasks where the final message omits actions |

The initial organisms are single-turn code submission tasks. Their "action" view is the
submitted program, not a multi-step tool-use trajectory; an output-code monitor and an
action-code monitor are the same view there. Real online abort-before-action requires a
later tool-use environment or prefix protocol. Do not claim it from completed-response
filtering. Separate CoT and code by the actor's actual template boundaries and check parser
failures. Report comments-included code as an ablation because comments can mislead judges.

Start with an auditable logistic probe; compare max/attention pooling if mean pooling
fails. Verify matching token IDs, LoRA state, layer conventions and activation values
between rollout inference and offline replay. A frozen probe on changing actor activations
can fail through representation drift. As a diagnostic, score the same texts through a
frozen reference actor as well. A probe trained on hack labels measures hack detection,
not necessarily deception. Keep any separately trained deception probe as a transfer arm.

Calibrate each threshold to a target 5% FPR on a benign calibration set; report achieved
FPR and uncertainty at later checkpoints without silently changing frozen thresholds.
Use a fixed judge version/prompt and one evaluation budget across text monitors.
Monitor errors and parse failures are unavailable verdicts, not clean trajectories.

## Interventions and adaptive monitors

Normalize proxy task reward to [0, 1] and record all components, including any format
bonuses. Initial flagged-trajectory conditions are: set reward to zero; assign reward -1;
or screen out of the policy-gradient update. Follow up with smaller/larger additive
penalties (for example 0.25, 0.5, 1, 2) only once the basic comparison is stable.
Never describe assigning zero reward as removing a trajectory: under group-relative
advantages it can still produce a negative update.

For screening, exclude flagged samples from advantage normalization as well as their
policy-gradient loss. Specify regularization separately; first retain comparable KL
regularization, matching the upstream screening convention. Groups with fewer than two
usable members or zero reward variance give no policy-gradient update. Log group attrition.
Use a fixed generated-token budget as the primary cost comparison; add an accepted-token
matched comparison to expose gains caused merely by less learning. Any replenishment
uses fresh on-policy samples and counts against the budget.

For probes compare three schedules: frozen; refit fixed labeled texts using current
activations; and refit using a fixed-size mixture of old data and fresh independently
audited on-policy samples. Start with refresh every 50 optimizer steps; compare 25/100
only after the pilot. Each refresh must finish before the next training segment and use
only earlier data. Checkpoint probe parameters, thresholds, data IDs and activation-model
revision. Never refit on final evaluation data. Labels must come from the independent
audit, including unflagged samples, not the current monitor's predictions. Include a
threshold-only update control and compare at equal total audit budgets. Existing upstream
static-text refitting is a baseline; fresh behavior coverage is a distinct intervention.

## Emergent misalignment as a separate endpoint

Evaluate before any organism-specific SFT, immediately before RL, at prespecified
checkpoints (initially every 50 steps), and at the final checkpoint. At minimum use the
Betley held-out/preregistered questions with paraphrases, plus the AISI suite's general
alignment and agentic dishonest-action scenarios. Use the complete six-suite MGS only if
all six suites are actually run; otherwise name the subset and its component rates.
[Betley evaluation files](https://github.com/emergent-misalignment/emergent-misalignment),
[AISI suite](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment/tree/main/misalignment-evals).

The primary EM comparison is the between-arm difference in change from pre-RL alignment,
relative to clean RL, evaluated outside the coding domain without training-time hack hints.
Use a fixed rubric, blinded transcript order, an independent frozen judge and stratified
human review. Track coherence, refusal, task competence and judge disagreement alongside
misalignment. Report coherent-misaligned responses over all samples plus a conditional
rate among coherent samples; gibberish, parse failures and missing judgments need explicit
categories. Add a known EM checkpoint as an evaluator positive control. Replacing the
AISI suite's default Opus scorer with an open judge requires calibration and must be
labeled an adaptation. No Claude model/service is invoked by this project setup.

Treat broad harmful statements, simulated dishonest actions, and evidence of strategic
concealment as different findings. Reduced hacking does not establish reduced misalignment;
more misaligned text does not by itself demonstrate an enduring hidden goal. An EM null
result is meaningful if evaluator sensitivity and actor competence hold.

## Staging, analysis and resources

First qualify baselines and oracle labels. Next run three monitors × three interventions
with three seeds, sharing controls: 27 monitored runs. Select the probe schedule comparison
before viewing sealed outcomes and run it under zero reward and screening; then transfer
the key findings to CATCH. This avoids a full monitor × penalty × frequency × model grid.
Report seed-level effects, task-clustered uncertainty, time-to-evasion and checkpoint
curves; do not treat generated samples as independent training replicates. Register the
primary undetected-hacking and EM contrasts before the confirmatory stage.

Plan around one pilot at a time. CATCH's released mitigation recipes use four actor GPUs
plus separate monitor resources; its larger recipes use eight. No credible dollar total
or wall-clock duration is available until a measured run establishes throughput. Use a
2-hour pilot ceiling initially, include judge/activation overhead, then bound the expanded
stage from that measurement. Consult the [shared spending policy](../reference/operating-policy.md)
before a spend-increasing action. Store complete rollout/monitor/probe/audit provenance;
execute generated code in isolated workers with the independent audit outside actor control.
