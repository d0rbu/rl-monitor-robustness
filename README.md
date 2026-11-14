# RL Monitor Robustness

Does learning to reward hack under monitoring change broader behavior compared with
unmonitored reward hacking?

The current [four-arm from-base campaign](docs/research/from-base-campaign.md)
targets **400 updates per arm**, as requested by the user: patched RL, unmonitored
hacking, white-box monitoring and hosted Luna monitoring. The shared base and
unmonitored checkpoints through update 200 have completed matched evaluations;
the other three arms remain queued. See the separate [learning-curve report](report/campaign/index.html).
The completed continuation pilot below remains historical.

Start with the [brief proposal](docs/research/proposal.md). The
[reproducibility review](docs/research/reproducibility.md) compares public model organisms;
the [experimental design](docs/research/experimental-design.md) specifies the proposed study.
The [behavioral metric review](docs/research/behavioral-metrics.md) covers emergent
misalignment, concealment and oversight interference.

Status: the one-seed, eight-update local continuation pilot is complete, with hosted
Luna monitoring and judging. All four checkpoints have matched behavioral and coding
evaluations. The
[campaign record](docs/research/campaign-progress.md) distinguishes completed evidence
from pending comparisons. The [report](report/index.html) contains the completed comparison, tables and figures;
see [serving instructions](docs/research/report.md).
The [Wong environment guide](docs/research/wong-environment.md) provides pinned
installation and integration checks. The full multi-seed reproduction remains deferred.
See the [setup evidence](docs/research/setup-evidence.md) and [source manifest](docs/research/sources.json).

## Development

Created from [d0rbu/research-project-template](https://github.com/d0rbu/research-project-template),
revision `03c4a7ae7f86170360816defe2572d61cd834b3b` (2026-11-03 review).

```bash
git clone git@github.com:d0rbu/rl-monitor-robustness.git
cd rl-monitor-robustness
uv sync --locked
uv run --locked just setup
uv run --locked just check
```

The Python 3.13 environment checks this repository's tooling and examples. Training
backends need separate, pinned environments; the current development lockfile does not
install an RL stack. Use the separate Python 3.12 [research environment](docs/research/wong-environment.md).

- [Documentation](docs/README.md)
- [Agent instructions](AGENTS.md)
- [Operating policy](docs/reference/operating-policy.md)
- [File reference](docs/reference/file-reference.md)

MIT license for this repository; upstream code, datasets, and models retain their licenses.
