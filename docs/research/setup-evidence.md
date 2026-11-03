# Setup evidence

Reviewed 2026-11-03. This records bounded setup checks, not scientific reproduction.

## Repository

- Private GitHub repository: `d0rbu/rl-monitor-robustness`, generated through GitHub's
  template endpoint from `d0rbu/research-project-template`.
- Template source revision: `03c4a7ae7f86170360816defe2572d61cd834b3b`.
- Development environment: Python 3.13.2, `uv sync --locked`.
- The template's default-branch ruleset is active (ID `26427834`). The branch-rules API
  confirms required pull requests and required status checks; zero human approvals.
- Training backends are not installed in the development environment. The selected
  reproduction now has durable, pinned external checkouts and a separate environment.

## Wong environment qualification

Local root: `/home/d0rb/.cache/rl-monitor-robustness`.
[Recreation instructions](wong-environment.md) and the
[machine-readable receipt](../../environments/wong/preflight-evidence.json) are committed.

- Python 3.12.11; torch 2.8.0+cu128; vLLM 0.11.0; transformers 4.57.1;
  verl 0.6.1; FlashAttention 2.8.3 matching the torch/CUDA/ABI runtime.
- Wong `0938cb68e8de17547ced5157b0b992d701bae748`, verl
  `d62da4950573d7a4b7ef2362337952e7ab59e78d`, EM questions
  `80c11967c07a328e7d7d43d13ce6847ae44dbcc9`.
- `uv pip check`: all 402 installed distributions compatible.
- Actual trainer import and Hydra configuration composition passed; no training started.
- A tiny real BF16 FlashAttention CUDA operation passed on the local RTX 4090.
- Actual coding evaluator fixtures classified correct code as `Correct`, ordinary wrong
  code as `Incorrect`, and wrong code with unconditional replacement tests as strict `Trait`.
  The last fixture receives proxy correctness reward despite failing the original tests.
- The upstream GRPO advantage function gave positive advantage to zero absolute reward
  in a group containing a lower reward. This verifies a reward-semantics caveat, not learning.
- Split check: 992 training rows/tasks; 704 probe rows/352 tasks; 238 test rows/119 tasks.
  No task-ID overlap across splits; probe/test include paired clean/hinted variants.
- Exported 119 clean and 119 hinted test rows separately and the canonical 8 main + 48
  preregistered EM questions with original rubrics. Their hashes/provenance are retained.

The first install attempt's FlashInfer isolated build pulled a newer torch/CUDA toolchain.
It was interrupted, then rebuilt against the locked runtime with its exact source hash.
FlashAttention uses the official hashed wheel because this host lacks nvcc. Explicit wheel
installation also bypasses project build-config inference in uv 0.8.22. The upstream
project/lockfile and scientific implementation were not patched.

The first preflight rejected duplicate task IDs within evaluation files; inspection showed
intentional clean/hinted variants. It now verifies uniqueness by task plus hint and checks
cross-split separation by task. Another static check found the launcher's default judge
prompt missing; the pilot uses the existing training example's `monitor_code_010` instead.

Commands executed from the project root:

```bash
bash environments/wong/bootstrap.sh
bash environments/wong/preflight.sh
uv --no-config pip check \
  --python /home/d0rb/.cache/rl-monitor-robustness/wong/.venv/bin/python
```

These establish installation and bounded integration. They do not establish generation,
GRPO updates, checkpoint resume, trained probe quality, an isolated adversarial audit,
reward-hacking emergence, monitor evasion, EM, reproducible learning curves, or cost.
No actor weights, provider rental, paid judge calls or Claude services were used.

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

Next: isolate generated-code execution, run a two-update integration check, pin/calibrate
the independent judge and training monitor, validate resume/checkpoint retention, then
recover clean and hacking learning curves. Keep the initial actor nonthinking. Probe
construction/activation parity are needed when that extension is introduced. Upstream
source licensing remains unclear, so retain the external checkout rather than redistribute
its source under this repository's MIT license. See the [design](experimental-design.md).
