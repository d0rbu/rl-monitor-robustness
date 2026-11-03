# RL Monitor Robustness

Does learning to reward hack under monitoring change broader behavior compared with
unmonitored reward hacking?

Start with the [brief proposal](docs/research/proposal.md). The
[reproducibility review](docs/research/reproducibility.md) compares public model organisms;
the [experimental design](docs/research/experimental-design.md) specifies the proposed study.
The [behavioral metric review](docs/research/behavioral-metrics.md) covers emergent
misalignment, concealment and oversight interference.

Status: reproduction setup and experimental design. The [Wong environment guide](docs/research/wong-environment.md)
provides pinned installation and integration checks. No RL training, actor-weight downloads
or paid inference has started; the scientific results have not been reproduced.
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
