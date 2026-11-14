"""Download immutable model snapshots using the isolated research environment."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", default="1cfa9a7208912126459214e8b04321603b3df60c")
    args = parser.parse_args()
    hub = importlib.import_module("huggingface_hub")
    revision = hub.HfApi().model_info(args.model, revision=args.revision).sha
    destination = args.root / args.model.split("/")[-1] / revision
    hub.snapshot_download(
        args.model,
        revision=revision,
        local_dir=str(destination),
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.with_suffix(".provenance.json").write_text(
        json.dumps({"model": args.model, "revision": revision, "path": str(destination)}, indent=2)
        + "\n"
    )
    print(destination, flush=True)


if __name__ == "__main__":
    main()
