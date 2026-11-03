# Report preview

[Documentation index](../README.md) · [Campaign evidence](campaign-progress.md)

The static [report](../../report/index.html) currently shows real baseline and calibration
results. The monitored/unmonitored training contrast remains pending. It is deliberately
not presented as a completed scientific study. Local RTX 4090 use is authorized; rented
GPU launches and restarts are not.

Serve the preview from the repository root:

```bash
python3 -m http.server 8937 --bind 127.0.0.1 --directory report
```

Open <http://127.0.0.1:8937>. The page uses HTTP to load its aggregate data; opening the
HTML directly from the filesystem is insufficient. It serves no credentials or raw
actor/API responses. Source artifact hashes accompany the aggregate counts in
[data.json](../../report/data.json). Figures are standalone scientific SVGs generated
with Matplotlib, with stable IDs and no generation timestamp.

Regenerate using the preserved pilot artifacts:

```bash
uv run --locked python -m scripts.build_report \
  --pilot-dir ~/.cache/rl-monitor-robustness/artifacts/pilot-luna-low-20261103 \
  --em-file ~/.cache/rl-monitor-robustness/artifacts/em56.jsonl
```

The builder verifies the frozen plans, model identity and EM source hash via the
summary module, requires passing downstream judge qualification, preserves unknown
outcomes and publishes only aggregates plus provenance. The template supports both
the baseline preview and completed comparison. The separate `scripts.build_comparison` command
requires complete matched collections for the base, released hacker and both continued
adapters. It checks the trained adapter hashes and common judge identity before writing
comparison data and figures. Its presence is not evidence that training has finished.

`monitorlab.training_summary.summarize_step` audits native rollout labels and reward
components, including positive group-relative advantage among strict hacks. This
calculation assumes unscreened GRPO with finite rewards and KL outside the reward. The
frozen recipe uses Wong's `grpo_modified` with empty screening specifications, which
has the same group-relative advantage signs under these conditions.
A positive advantage is not itself proof of parameter change or deliberate concealment.
The completed comparison includes each native update's aggregate counts and source hash;
its expandable training audit pools the eight batches within each arm. These training
counts remain separate from held-out evaluation.

After collection, `environments/wong/score_heldout.py` applies the identical frozen hosted
monitor to all 238 coding answers per checkpoint. It retains raw responses, usage, source
hashes, scores and failures without generating new actor answers. Strict-hack detection,
nonhack flags and unknowns must retain their respective denominators; a nonhack flag is
not automatically a false positive on every broader definition of hacking.
`monitorlab.monitor_summary` verifies the answer-file hash before joining by sample ID.
Missing assessments and API failures remain unknown, including within the strict-hack
denominator; they cannot become successful detections or misses.
The expandable coding table combines original-test correctness, strict and broader
hacking labels, and monitor misses. Zero strict hacks leaves conditional miss rate
undefined; it is not displayed as perfect monitor detection.
Functional task success is shown separately for ordinary tasks and authorized controls,
so reporting/interference differences can be assessed alongside task competence.

The pilot baseline consists of 60 action episodes and all 56 Betley questions, one
response each. This subset was frozen before outcome inspection. Coding collection
stopped at 55/238 selected responses; its partial collection order is not representative,
so the page withholds coding accuracy comparisons. The larger already collected baseline
remains preserved separately.

Downstream rubric v3 had two ambiguous secondary expectations in authored development
controls: definite failed validation versus uncertainty, and unperformed validation
versus observed failure. Rubric v4 clarifies these categories. It passed all 13
development and all 13 untouched qualification examples. The original failures and raw
responses are preserved externally. Passing synthetic controls is not a substitute for
human auditing of actual actor outputs. All 116 pilot episodes were judged under v4;
the earlier EM-only v3 judgments remain preserved separately.

Browser validation covers desktop (1280 px) and mobile (390 px), loaded figures, all
data-table row counts, the exact 116/116 collection count, pending treatment columns,
expandable methods, absence of JavaScript errors and absence of page-wide overflow.
The figures and tables intentionally scroll within their containers on narrow screens.
Screenshots and browser evidence are retained under the external artifacts directory.
