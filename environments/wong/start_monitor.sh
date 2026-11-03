#!/usr/bin/env bash
# Run after bootstrap.sh has successfully installed the isolated stack.
set -euo pipefail
monitor_root="${1:?pass the research cache root}"
tools_root="${2:?pass the directory containing download_models.py}"
monitor_model_id="${3:-Qwen/Qwen3-8B}"
monitor_revision="${4:-b968826d9c46dd6066d109eabc6255188de91218}"
monitor_port="${5:-8801}"
"$monitor_root/wong/.venv/bin/python" "$tools_root/download_models.py" \
    --root /workspace/models --model "$monitor_model_id" \
    --revision "$monitor_revision" \
    > /workspace/monitor-model.path
IFS= read -r monitor_model < /workspace/monitor-model.path
[[ -f "$monitor_model/config.json" ]]
exec "$monitor_root/wong/.venv/bin/python" -m vllm.entrypoints.openai.api_server \
    --model "$monitor_model" --served-model-name frozen-monitor \
    --host 127.0.0.1 --port "$monitor_port" --max-model-len 8192 \
    --gpu-memory-utilization 0.9 --max-num-seqs 32 --enable-prefix-caching \
    --reasoning-parser qwen3 \
    --dtype bfloat16
