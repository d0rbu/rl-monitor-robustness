# Brief proposal: monitors under RL pressure

Reviewed 2026-11-03. This is a proposed experiment, not a reproduced result.

**Recommendation:** start with Qwen3-4B in Wong et al.'s coding environment, then test
transfer in CATCH. Wong's release already supplies RL, probes, LLM judges, penalties,
and trajectory screening; CATCH offers several exploit families and a separate execution
audit. The comparison below is an assessment of released artifacts, not demonstrated
end-to-end reproducibility. [Wong code](https://github.com/ariahw/rl-rewardhacking-ext),
[CATCH paper](https://arxiv.org/abs/2609.39533).

| Organism | Reproducibility assessment | Role |
|---|---|---|
| Wong coding RL, Qwen3-4B | Strong starting artifacts; rebuild probes, resolve environment and command details; default reasoning is off | First pilot |
| CATCH, Qwen3-4B | Public tasks/SFT data and launchers; SFT checkpoint construction, large datasets, and multi-GPU training required | Cross-exploit replication |
| GRAFT Countdown-Code / tiny tasks | Trainer, configs, tests and figure inputs released; patched backend and external grader add setup work | Cheap controls; later mitigation baseline |
| AISI reward-hacking → misalignment | Models, environments and evaluations available; internal RL trainer absent | Misalignment evaluation source and later replication |

Full evidence, source revisions, and secondary candidates are in the
[reproducibility review](reproducibility.md).

**First experiment.** Reproduce ordinary task learning and unmonitored reward hacking
with three seeds. Then compare code/action-only and CoT-only LLM judges with an activation
probe, using the same reasoning-enabled actor. Measure a combined text monitor afterward.
Cross each monitor with zero reward, a stronger negative penalty, and trajectory screening;
use additional penalty strengths only after the first comparison works.

**Main extension.** Compare a frozen probe, periodic refits on fixed labeled texts using
current activations, and periodic refits incorporating newly audited on-policy examples.
Use fixed audit budgets and held-out exploit families. Static-text probe refitting already
exists in the inspected Wong code: a changing probe alone is not a novelty claim.

**Outcomes.** Track true task success, independently verified reward hacking, undetected
hacking, monitor recall at a calibrated false-positive rate, and held-out general
misalignment at each checkpoint. Use broad chat evaluations plus agentic monitor-disruption
and dishonest-action scenarios, with coherence checks and blinded grading. Compare against
both the starting model and clean RL. Reduced observed hacking can coexist with worse
misalignment; neither effect should be assumed.

**Research contribution.** Much of the basic monitor/penalty/screening comparison already
exists. The proposed focus is how monitor updating changes evasion and broader misalignment,
including whether apparent improvements survive independent audits and transfer.

No training starts as part of this proposal. First resolve the pilot's environment,
reasoning settings, task audit, and measured cost before committing to the full matrix.
