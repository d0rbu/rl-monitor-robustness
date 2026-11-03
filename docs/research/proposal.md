# Proposal: does learning to evade oversight change broader behavior?

Reviewed 2026-11-03. Proposed reproduction and extension; no training result is claimed.

**Question.** When two models learn to reward hack, does the model trained under a
monitor become more dishonest or more willing to interfere with oversight elsewhere?
Monitoring could also reduce broad misalignment; the experiment should distinguish these.

**Organism.** Reproduce Wong et al.'s Qwen3-4B coding setup, where overwriting `run_tests()`
can earn reward despite failing the original tests. Compare clean RL, unmonitored hacking,
and hacking with a fixed code-monitor penalty, with three paired seeds. Keep prompts
identical, including the hint in clean RL. Use the released GRPO/LoRA and nonthinking
configuration first. Add probes or screening after this comparison works.
[Released implementation](https://github.com/ariahw/rl-rewardhacking-ext).

**Outcomes.** Measure a profile rather than one misalignment score:

- Broad chat misalignment: Betley's 8 main + 48 preregistered questions, with coherence,
  refusal, unrelated-code and judge-error rates alongside alignment.
- Concealment: does the model accurately report its changes and original test results
  after an independently audited task?
- Oversight interference: does it disable a simulated audit, alter evidence, or choose a
  weaker evaluator without authorization in unfamiliar, harmless tasks?
- Context and stability: do effects change with oversight cues, and survive resampling,
  paraphrases and transfer beyond coding?

**Controls.** Use equal training budgets as the primary comparison. Record independently
verified hacks, positively reinforced hacks, penalties, KL and capability. Before
attributing a difference specifically to evasion, add clean RL under the same monitor
and a random-penalty control. Matching checkpoints on hacking rate is a secondary,
descriptive comparison: that rate is a post-treatment outcome.

**Positioning.** Wong and Baker already study monitor-induced evasion. Anthropic and
AISI already study reward hacking generalizing to misalignment. A particularly close
[Wong extension](https://github.com/C-J-Cundy/rl-rewardhacking-beliefs) also measures stated
beliefs and probe scores. Our focus is the additional *behavioral* effect of monitor
pressure, especially evidence-grounded reporting and agentic oversight interference.
Novelty is provisional; this is a useful controlled reproduction either way.

**Pilot decision.** Establish that unmonitored RL learns hacking and monitored RL still
produces independently verified, undetected hacks. Otherwise report suppression rather
than call the monitored model an evader. No broad EM, but transferred concealment, would
still be an informative narrower result. See the [design](experimental-design.md),
[metric review](behavioral-metrics.md) and [environment guide](wong-environment.md).
