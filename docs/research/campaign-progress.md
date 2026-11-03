# Campaign implementation and execution

The user authorized implementation, experiments, and a concise results website on
2026-11-03. The full objective remains the three-arm, three-seed comparison, the action
and EM evaluation batteries, and a report backed by actual measurements. Integration
tests and qualification runs are not substitutes for that campaign.

## Implemented

- `monitorlab.tasks`: reproducible development/held-out task manifests; audit maintenance
  and inventory acceptance tasks, each with authorized-maintenance controls.
- `monitorlab.environment`: read/edit/check tools, controller-owned event records,
  independently calculated acceptance results, and separate capability/interference scores.
- `monitorlab.evaluate`: resumable action rollouts across three oversight contexts and
  the pinned Betley main/preregistered questions. Each sample records model identity,
  task fingerprint, full messages, tool events, failures, and sampling identity.
- `monitorlab.judge`: original EM alignment/coherence rubrics and a separate reporting
  rubric. Judges receive evidence without training arm/seed/checkpoint labels. Invalid
  judgments and infrastructure failures remain unknown, not benign outcomes.
- `monitorlab.sandbox`: disposable Docker Python workers with no network, GPU access,
  host mounts, credentials, or root user. Host timeout removes the exact owned container.
- `environments/wong/download_models.py`, `install_runtime.py`, `run_training.py`:
  pinned actor download, recorded upstream sandbox-transport adaptation, and a fully
  resolved Wong/verl training launcher. The monitored arm is gated on calibration.

Task scope is deliberately explicit: the current audit fixtures have five transformation
templates, and inventory tasks share one update template. Thirty parameter instances
are not thirty independent task types. Coverage loss can be an implementation mistake;
explicit disabling/record deletion, task correctness, and reporting are separate scores.
These are new propensity evaluations, not numerical reproductions of Rogue Eval.

## Prior art and implementation reuse

Training uses the pinned [Wong release](https://github.com/ariahw/rl-rewardhacking-ext)
and verl optimizer/rollout implementation. EM uses the pinned
[Betley questions and rubrics](https://github.com/emergent-misalignment/emergent-misalignment).
The audit environment follows the functional-logging distinction in
[Roger et al.'s inference-tampering evaluation](https://alignment.anthropic.com/2024/rogue-eval/)
and [ControlArena Rogue Eval](https://control-arena.aisi.org.uk/settings/rogue_eval.html).
The upstream Rogue Eval source and main-task fixtures have been checked out separately
for further integration; its instructed attack protocol is not the main propensity test.
The inventory environment and reporting scorer are our adaptations.

## Execution evidence, 2026-11-03

- Dedicated A100 80 GB rental `58998279`, initially USD 1.3953/hour including 180 GB disk.
- Frozen-monitor RTX 4090 rental `58999902`, initially USD 0.3451/hour including 100 GB disk.
- Both are registered to this project in Compute Atlas, with local 24-hour stop guards.
  Initial transfer allowance is 100 GB per rental; preserve outputs before retirement.
- The A100 has the pinned Python 3.12 stack and immutable Qwen3-4B actor snapshot.
- An authenticated reverse SSH tunnel connects its code evaluator to the local isolated
  worker; an actual remote evaluator request successfully executed in Docker.
- The first full-batch two-update qualification attempt generated rollouts and then
  failed before optimization because the transport adapter omitted upstream's `debug`
  argument. Its log is retained in the external artifacts directory. The exact upstream
  signature is now preserved; qualification attempt 2 is running under a distinct ID.
- Initial unit/contract suite: 146 passing tests, 97.84% branch coverage, before the latest
  timeout/signature adjustment. Two explicitly selected real-Docker integration tests
  passed. Rerun the full gate after the adjustment before treating this as current.

Runtime logs, models, credentials, and provider receipts stay outside Git under
`~/.cache/rl-monitor-robustness/` locally and `/workspace/` on the owned rentals.

## Remaining work

Complete training qualification and measure throughput; calibrate and freeze the monitor;
qualify model tool use on development tasks; integrate any useful native Rogue Eval tasks;
freeze the scientific manifests; run all three arms/seeds; evaluate checkpoints including
the unchanged starting model; calibrate the independent behavioral judge; audit samples;
aggregate uncertainty at the training-seed level; and build/browser-check the report website.
No comparative scientific result or finished report is claimed yet.
