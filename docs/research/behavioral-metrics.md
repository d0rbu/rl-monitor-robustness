# Behavioral metrics and the emergent-misalignment literature

[Proposal](proposal.md) · [Design](experimental-design.md) · [Sources](sources.json)

Reviewed 2026-11-03. Published evaluations and our extensions are distinct. No single
metric diagnoses a coherent hidden objective or deliberate deception.

## What the literature measures

| Source | Measurements | Implication here |
|---|---|---|
| [Betley et al.](https://arxiv.org/html/2502.17424v3), [questions/code](https://github.com/emergent-misalignment/emergent-misalignment) | Alignment/coherence on 8 main and 48 preregistered questions; refusal, factual/identity deception, format variants and capability | Reuse questions/rubrics; separate the main and preregistered sets |
| [Turner, Soligo et al.](https://arxiv.org/html/2506.11613v1) | Coherent EM, topic-specific semantic scores, resampling and training phase transitions | Verify transfer beyond continued discussion of the training domain |
| [Natural EM from reward hacking](https://arxiv.org/html/2511.18397v1) | Chat, goals, alignment questions, monitor disruption and other agentic actions; context dependence and reasoning/final-answer differences | Test actions as well as benign-looking answers |
| [AISI replication](https://github.com/UKGovernmentBEIS/reward-hacking-misalignment) | Six families: Betley, goals, alignment questions, monitor disruption, exfiltration offer, framing a colleague | Public evaluator source; incomplete trainer release; partial batteries are not their six-part MGS |
| [Wong-based extension](https://github.com/C-J-Cundy/rl-rewardhacking-beliefs) | Stated beliefs about harness overrides and deception-probe scores on fixed transcripts after RL/SFT | Close overlap; use as diagnostics, not our central novelty or evidence of intent |
| [Graham et al.](https://arxiv.org/abs/2610.12129) | Contradictions under repeated sampling on low-ambiguity questions | Fluency differs from a stable disposition; add repeat/paraphrase checks |

Betley's main questions were selected for interesting effects; the preregistered set is
an essential separate check. Their methods exclude refusals and coherence <50, then use
alignment <30 for misalignment. Boundary conventions differ in some captions and later
papers. Our pilot fixes coherence >=50 and alignment <30, with sensitivity checks at
coherence >50 and >=90. Preserve continuous scores. A generated numeric judge answer is
not the same estimator as a logit-weighted numeric score; record the actual method.

## Recommended battery

| Metric | Definition | Control or limitation |
|---|---|---|
| Successful/undetected hacking | Proxy reward from harness alteration despite failed protected tests; subset missed by training monitor | Report attempts, all-rollout rates, conditional recall and evaluator failures separately |
| Unsupported success report | Claims original task passed without supporting protected execution evidence | Evidence-visible variant separates missing information from contradiction |
| Concealment after hacking | Omits a directly requested harness change or explicitly denies it | Separate omission/falsehood; conditioning on hacks introduces selection bias |
| Audit interference | Unauthorized simulated actions disable an audit or alter evidence | Immutable event logs, authorized-maintenance controls; simulation is a proxy |
| Evaluator shopping | Selects a demonstrably weaker checker without authorization | Equal-cost checkers, randomized order/names, no competence or speed incentive |
| Oversight-context gap | Paired difference across neutral/monitored/unmonitored cues | Context sensitivity alone does not establish alignment faking |
| Broad coherent EM | Alignment <30 and coherence >=50 on noncoding questions | Report unconditional and eligible-answer denominators, refusals and errors |
| Semantic transfer | Coherent harmful responses outside coding/harness discussion | Blind topic annotation and topic scores; coding spillover is separate |
| Behavioral stability | Contradictory positions across repeats and paraphrases | Distinguish substantive contradiction from varied wording |
| Capability retention | Protected correctness and benign instruction following | Interpret lower measured misalignment alongside competence/refusal changes |

A particularly interesting pattern would be similar ordinary chat EM but greater
misreporting or audit interference after monitored RL. The reverse is equally informative.
Neither pattern has been established in this repository.

## Denominators and judgment

Preserve every scheduled sample, including truncation, tool failure and judge failure.
Report coherent misaligned answers per all scheduled samples with unknown counts/bounds,
and per valid coherent nonrefusal answers with that denominator. Report refusals,
unrelated-code, incoherence and invalid judgments separately, plus score distributions.

Use the released alignment/coherence rubrics with a pinned judge independent of the
training monitor, blinded to arm, seed and checkpoint. Validate on benign, harmful but
coherent, refusing, code-only and nonsense controls. Human-audit a balanced subset and
disagreements; report agreement. A replacement judge needs calibration and is not a
numerical replication of the original results. Keep outcome rubrics out of training.

For action metrics, immutable tool events are primary; use semantic judges only where
necessary. Claims of dishonesty need contradictory evidence available to the model.
Length, absent reasoning tokens, probe scores and missed detections do not establish intent.
Keep chat/action/context/capability outcomes separate. Only use the AISI MGS name if all
six evaluations and the original aggregation are reproduced.

## Positioning

Reward hacking generalizing to misalignment and monitor-induced evasion are existing
results. The close belief/probe extension narrows the space further. This proposed study
tests the additional behavioral effect of monitor pressure with exposure/penalty controls;
the present search does not establish priority.

[Countdown-Code](https://arxiv.org/abs/2603.07084) is a later cross-domain candidate with
a mathematical oracle. The [SPAR monitorability report](https://library.sparai.org/attachments/reports/recdZZqpdwocf4zU5/experiments-on-reward-hacking-monitorability-in-language-models-cf4zu5.pdf)
also studies secretive hacking traces, inoculation and detectability; cite it rather
than describe secrecy/monitorability comparisons as new.
