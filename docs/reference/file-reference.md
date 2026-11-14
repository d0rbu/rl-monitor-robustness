# File Reference

The [from-base campaign](../research/from-base-campaign.md) is specified in
[`experiments/from-base-monitor-comparison.toml`](../../experiments/from-base-monitor-comparison.toml).
[`monitorlab/campaign.py`](../../monitorlab/campaign.py) validates shared schedules,
full resume checkpoints, native reward components and the recorded segment patch;
[`tests/test_campaign.py`](../../tests/test_campaign.py) checks those contracts.

[`monitorlab/probe_data.py`](../../monitorlab/probe_data.py) supplies task-grouped
probe splits and FPR-constrained threshold calibration; its tests are
[`tests/test_probe_data.py`](../../tests/test_probe_data.py).
[`run_campaign.py`](../../environments/wong/run_campaign.py) schedules local stages,
[`qualify_resume.py`](../../environments/wong/qualify_resume.py) checks actual resume,
and [`fit_probe.py`](../../environments/wong/fit_probe.py) adapts the released probe.
[`scripts/build_trajectories.py`](../../scripts/build_trajectories.py) builds the
[campaign page](../../report/campaign/index.html) from bound checkpoint artifacts;
[`tests/test_trajectories.py`](../../tests/test_trajectories.py) verifies its evidence gates.
The campaign guide documents isolated rendering and atomic publication while a
frozen supervisor is live.
[`tests/test_campaign_runner.py`](../../tests/test_campaign_runner.py) checks arm
ordering, the probe dependency, full-horizon resume commands and failure retention.

[Documentation index](../README.md) · [Architecture](architecture.md) · [Configuration](configuration.md)

## Top Level

| File | Purpose |
|---|---|
| `README.md` | Project summary, quickstart, and doc links |
| `AGENTS.md` | Agent entry point and repo conventions |
| `CLAUDE.md` | Claude-specific pointer to agent conventions |
| `pyproject.toml` | Package metadata and tool configuration |
| `uv.lock` | Locked dependency graph |
| `.pre-commit-config.yaml` | Shared gate for Python tooling, workflow semantics, local Markdown targets, justfile syntax, and file hygiene |
| `justfile` | Setup, checks, formatting, types, dead code, tests, coverage, workflow, and docs commands |
| `.python-version` | Python version for local tooling |
| `.gitignore` | Local artifacts excluded from git |
| `.editorconfig` | Editor defaults for encoding, indentation, whitespace, and line endings |
| `LICENSE` | MIT license |

## Tests

| File | Purpose |
|---|---|
| `tests/test_correctness_tools.py` | Phantom types, validated parsing, stable normalization, runtime array contracts, and property/regression tests |
| `tests/test_markdown_links.py` | File/link semantics, Git discovery and parent-index isolation regressions for the Markdown checker |

## Maintenance Commands

| File | Purpose |
|---|---|
| `scripts/__init__.py` | Importable namespace for repository tools |
| `scripts/check_markdown_links.py` | Offline check for local Markdown file and image targets across tracked and new documents |

## Docs

| Path | Purpose |
|---|---|
| `docs/README.md` | Documentation index |
| `docs/onboarding/getting-started.md` | Prerequisites, locked setup, and first checks |
| `docs/onboarding/workflows.md` | Change types, code, dependencies, and prepare a handoff |
| `docs/onboarding/glossary.md` | Shared correctness and tooling vocabulary |
| `docs/development/correctness.md` | Refinement types, runtime contracts, numeric validation, and static analysis |
| `docs/development/testing.md` | Test strategy, selection, strictness, and coverage interpretation |
| `docs/pipelines/experiment-lifecycle.md` | From a research question to reproducible outputs |
| `docs/reference/architecture.md` | Current layout and introducing the first source package |
| `docs/reference/configuration.md` | Tool settings, hook ownership, recipes, and CI |
| `docs/reference/file-reference.md` | This file map; update it when file roles change |

## CI

| File | Purpose |
|---|---|
| `.github/workflows/ci.yml` | Runs the shared pre-commit gate on main pushes, pull requests, and manual dispatch |
| `.github/dependabot.yml` | Weekly grouped uv and GitHub Actions dependency update proposals |
| `.github/rulesets/default-branch.json` | Portable PR and required-CI policy, applied separately to each GitHub repository |

## Research setup

| Path | Purpose |
|---|---|
| `docs/research/proposal.md` | Brief recommendation for discussion |
| `docs/research/campaign-progress.md` | Campaign scope, verified unmonitored-400 and patched-100 results, resumed native update 101, pause custody, reporting and hacking-label inspections, runtime evidence and remaining work |
| `report/campaign/index.html` | Live campaign plots and interpretation limits, including ambiguous automated reporting labels |
| `docs/research/reproducibility.md` | Public artifact comparison and limitations |
| `docs/research/experimental-design.md` | Monitored versus unmonitored hacking, controls and behavioral outcomes |
| `docs/research/behavioral-metrics.md` | Emergent-misalignment literature, operational metrics and grading |
| `docs/research/wong-environment.md` | Isolated installation, preflight scope and next integration step |
| `experiments/monitored-generalization.toml` | Declarative pilot arms and target settings; not a launcher |
| `experiments/action-scenarios.json` | Development examples for reporting, audit interference and checker choice |
| `environments/wong/bootstrap.sh` | Pinned external source/dependency installation without host mutation |
| `environments/wong/preflight.sh` | Actual-stack imports, CUDA attention, reward fixtures, split and EM export checks |
| `environments/wong/preflight-evidence.json` | Bounded local integration results and source/data hashes; no training result |
| `environments/wong/download_models.py` | Immutable model snapshot download and provenance |
| `environments/wong/install_runtime.py` | Recorded upstream adaptation to isolated execution |
| `environments/wong/run_training.py` | Explicit arm/seed qualification and campaign launcher using Wong/verl |
| `environments/wong/start_monitor.sh` | Retired local-monitor entry point that refuses to launch |
| `environments/wong/calibrate_monitor.py` | Development-only monitor controls, failures, and calibration gate |
| `environments/wong/luna-calibration-evidence.json` | Aggregated development/untouched Luna control results and API token usage |
| `monitorlab/wong_reward.py` | Hosted Luna transport, score validation, identity check, and upstream penalty integration |
| `monitorlab/luna.py` | Hosted Responses transport, low/medium reasoning, credential loading and usage provenance |
| `monitorlab/summarize.py` | Scheduled denominators, explicit missing-outcome bounds and paired seed summaries |
| `scripts/build_report.py` | Provenance-bound aggregate report data and standalone Matplotlib figures |
| `tests/test_report.py` | Unknown-outcome preservation, private-data exclusion and honest incomplete-comparison status |
| `report/` | Completed four-checkpoint pilot report, aggregate data and scientific SVG figures |
| `docs/research/report.md` | Completed pilot results, limitations, regeneration and browser verification |
| `experiments/judge-controls.json` | Authored development and untouched downstream judge controls |
| `environments/wong/calibrate_judges.py` | Real hosted Luna qualification of EM and reporting rubrics |
| `environments/wong/downstream-calibration-evidence.json` | Development and untouched rubric v4 control results and preserved v3 failure scope |
| `environments/wong/local24-qualification-evidence.json` | Completed local full-batch optimizer/checkpoint qualification, memory measurements and rollout counts |
| `monitorlab/tasks.py` | Deterministic task instances and authorized-maintenance controls |
| `monitorlab/training_summary.py` | Native numeric rollout labels, reward components and group-relative advantage counts |
| `scripts/build_comparison.py` | Completed four-checkpoint report with matched-plan, judge and trained-adapter guards |
| `monitorlab/monitor_summary.py` | Source-bound joins of held-out hack labels and hosted monitor outcomes, preserving unknowns |
| `tests/test_monitor_summary.py` | Missing assessments, monitor misses, and malformed evidence regression checks |
| `environments/wong/score_heldout.py` | Frozen hosted training-monitor rescoring of preserved held-out coding answers |
| `environments/wong/rental-retirement-evidence.json` | Checksum-preserved qualification checkpoint and independent absence verification for owned rentals |
| `monitorlab/environment.py` | Actor tools, event history, independent task and behavioral scores |
| `monitorlab/sandbox.py` | Credential-free disposable Docker code workers and authenticated transport |
| `monitorlab/client.py` | Bounded-retry OpenAI-compatible inference client |
| `monitorlab/evaluate.py` | Resumable behavioral and native EM rollout collection |
| `monitorlab/code_evaluate.py` | Native Wong held-out coding evaluation with private tests and isolated execution |
| `monitorlab/judge.py` | Blinded EM and evidence-grounded reporting judgments |
| `tests/test_behavior.py` | Task identity, acceptance, authorized-control, and interference contracts |
| `tests/test_inference.py` | Inference, judging, rollout evidence and resumability contracts |
| `tests/test_sandbox.py` | Isolation, timeout cleanup, endpoint authentication and real Docker checks |
| `tests/test_wong_monitor.py` | Monitor score range, thresholds, original evidence, and prompt adaptation contracts |
| `tests/test_luna.py` | Hosted Luna requests, credential isolation, usage retention and fail-closed errors |
| `tests/test_summarize.py` | Unknown outcomes, frozen manifests and equal training-seed weighting |
| `tests/test_code_evaluate.py` | Code-test privacy, upstream evaluator transport, variant identity, and explicit-failure recovery |
| `docs/research/sources.json` | Exact source revisions and review scope |
| `docs/research/setup-evidence.md` | Setup validation and scientific limits |
| `docs/reference/operating-policy.md` | Shared budget and agent operating policy |
