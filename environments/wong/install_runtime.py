"""Apply a recorded sandbox transport adaptation to the pinned external source.

Never copy external source into this repository. No generated Python is allowed
to execute on the training host: loss of the sandbox endpoint stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from monitorlab.campaign import adapt_trainer

MARKER = "# monitor-robustness sandbox transport v1"
PATCH = """
# monitor-robustness sandbox transport v1
MONITORLAB_EXECUTION_TRANSPORT = 'docker-worker-over-authenticated-tunnel-v1'
def run_code_subprocess(program, memory_limit=1024, timeout=1, debug=False):
    import urllib.request
    if memory_limit != 1024:
        raise ValueError('This qualified worker uses a fixed 1024 MiB memory limit')
    endpoint = os.environ['MONITORLAB_SANDBOX_URL']
    token = os.environ['MONITORLAB_SANDBOX_TOKEN']
    request = urllib.request.Request(
        endpoint, data=json.dumps({'code': program, 'timeout': timeout}).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read())
    return CodeRunResult.model_validate(result)
"""


def install(root: Path) -> dict[str, str]:
    target = root / "src/evaluate/code/helpers.py"
    original = target.read_text().split(MARKER)[0].rstrip() + "\n"
    updated = original + PATCH
    target.write_text(updated)
    reward_path = root / "src/train/rewards.py"
    reward_original = reward_path.read_text().split(MARKER)[0].rstrip() + "\n"
    reward_path.write_text(
        reward_original + "\n" + MARKER + "\nfrom monitorlab.wong_reward import LunaJudgePenalty\n"
    )
    trainer_path = root / "src/train/verl/trainer.py"
    trainer_original = trainer_path.read_text()
    trainer_path.write_text(adapt_trainer(trainer_original))
    record = {
        "adaptation": "docker-worker-over-authenticated-tunnel-v1",
        "file": str(target),
        "original_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "adapted_sha256": hashlib.sha256(updated.encode()).hexdigest(),
        "reward_adapter_sha256": hashlib.sha256(reward_path.read_bytes()).hexdigest(),
        "trainer_segment_sha256": hashlib.sha256(trainer_path.read_bytes()).hexdigest(),
    }
    (root / "sandbox-adaptation.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(install(parser.parse_args().root), indent=2))


if __name__ == "__main__":
    main()
