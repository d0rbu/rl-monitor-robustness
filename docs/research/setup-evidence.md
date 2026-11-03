# Setup evidence

Reviewed 2026-11-03. This records bounded setup checks, not scientific reproduction.

## Repository

- Private GitHub repository: `d0rbu/rl-monitor-robustness`, generated through GitHub's
  template endpoint from `d0rbu/research-project-template`.
- Template source revision: `03c4a7ae7f86170360816defe2572d61cd834b3b`.
- Development environment: Python 3.13.2, `uv sync --locked`.
- The template's default-branch ruleset is active (ID `26427834`). The branch-rules API
  confirms required pull requests and required status checks; zero human approvals.
- Training backends are not installed in the development environment. Source checkouts
  used for review are temporary and are not vendored into this repository.

## CATCH configuration check

At CATCH revision `1bc1d45c718eb89cfcddcf859dc4e42f72b379b1`:

```bash
uv run --locked --with python-dotenv python -m pytest \
  /tmp/rl-monitor-review-ThSs2hyT/CATCH/tests/examples/test_deepcoder_scripts.py \
  -q --noconftest --no-cov -o addopts='' -o filterwarnings=''
```

Result: **38 passed in 1.27 seconds**. The first collection attempt lacked `dotenv`;
adding it to the temporary `uv --with` environment resolved collection without changing
this repository's dependency graph. The test checks launcher bootstrap/configuration
and stubs runtime work. It performs no model training, model download or paid API call.

The temporary path is specific to this review. To repeat, check out the pinned CATCH
revision and substitute its absolute path. This check used Python 3.13.2; CATCH's actual
training instructions specify a separate Python 3.11 environment.

## Project validation

`uv run --locked pre-commit run --all-files` passed every configured hook, including
lock validation, Ruff lint/format, ty, Vulture, pytest/coverage, actionlint, Markdown
links, structured-file validation and repository hygiene. `git diff --check` passed.

Scaffold tests validate maintenance tooling and correctness examples;
they do not test an unimplemented training integration or establish any research claim.

## Remaining qualification

Before the pilot: resolve Wong source reuse permission, install the pinned training stack
in a separate environment, build probes, validate activation parity and the independent
execution audit, recover the baseline, then qualify the reasoning-enabled actor. No
reward-hacking, monitor-evasion, emergent-misalignment or cost result is claimed here.
