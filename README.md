# RL Monitor Robustness

How does reinforcement learning change a model's ability to evade oversight, and do
monitoring interventions prevent broader emergent misalignment?

Start with the [brief proposal](docs/research/proposal.md). The
[reproducibility review](docs/research/reproducibility.md) compares public model organisms;
the [experimental design](docs/research/experimental-design.md) specifies the proposed study.

Status: research proposal and development scaffold. No RL training, model downloads,
or paid inference has started. Upstream implementations were inspected; their research
results have not been independently reproduced. See the [source manifest](docs/research/sources.json).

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
install or qualify an RL stack. Research code will be added after selecting the pilot.

- [Documentation](docs/README.md)
- [Agent instructions](AGENTS.md)
- [Operating policy](docs/reference/operating-policy.md)
- [File reference](docs/reference/file-reference.md)

MIT license for this repository; upstream code, datasets, and models retain their licenses.
