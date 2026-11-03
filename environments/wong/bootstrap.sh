#!/usr/bin/env bash
# Install the reviewed Linux x86_64/Python 3.12 stack without changing the host.
set -euo pipefail

research_cache="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/rl-monitor-robustness}"
mkdir -p "$research_cache"
research_cache="$(cd "$research_cache" && pwd)"

checkout_pinned() {
    local destination="$1" remote="$2" revision="$3"
    if [[ ! -e "$destination" ]]; then
        git init "$destination"
        git -C "$destination" remote add origin "$remote"
        git -C "$destination" fetch --depth 1 origin "$revision"
        git -C "$destination" checkout --detach "$revision"
    fi
    [[ "$(git -C "$destination" rev-parse HEAD)" == "$revision" ]]
    git -C "$destination" diff --exit-code
    git -C "$destination" diff --cached --exit-code
}

wong="$research_cache/wong"
checkout_pinned "$wong" https://github.com/ariahw/rl-rewardhacking-ext.git \
    0938cb68e8de17547ced5157b0b992d701bae748
checkout_pinned "$wong/verl" https://github.com/volcengine/verl.git \
    d62da4950573d7a4b7ef2362337952e7ab59e78d
checkout_pinned "$research_cache/emergent-misalignment" \
    https://github.com/emergent-misalignment/emergent-misalignment.git \
    80c11967c07a328e7d7d43d13ce6847ae44dbcc9

cd "$wong"
if [[ ! -d .venv ]]; then
    uv venv --python 3.12.11 .venv
fi
.venv/bin/python -c 'import sys; assert sys.version_info[:3] == (3, 12, 11), sys.version'
# The host has no nvcc. Install the ABI-matched official wheel below instead of
# attempting a source build. The upstream dependency lock remains unchanged.
uv sync --locked --dev --no-install-package flash-attn --no-install-package flashinfer-python
# Build FlashInfer against the installed locked torch, rather than letting its
# isolated build fetch a newer torch/CUDA toolchain. URL/hash come from uv.lock.
uv --no-config pip install --python "$wong/.venv/bin/python" --no-deps --no-build-isolation \
    'https://files.pythonhosted.org/packages/ba/71/dd3001b8be8174d90561764a5f3be4ca219517bde2841189ea6973a3873f/flashinfer_python-0.3.1.tar.gz#sha256=992017d193dfbbc62e67401a6d5416629bf90b640872d14b7863de45e9371446'

wheel_name='flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
wheel_url='https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
wheel_sha='f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb'
mkdir -p "$research_cache/wheels"
wheel_path="$research_cache/wheels/$wheel_name"
if [[ ! -f "$wheel_path" ]]; then
    curl --fail --silent --show-error --location --retry 2 "$wheel_url" -o "$wheel_path.download"
    mv -- "$wheel_path.download" "$wheel_path"
fi
printf '%s  %s\n' "$wheel_sha" "$wheel_path" | sha256sum --check
uv --no-config pip install --python "$wong/.venv/bin/python" --no-deps "$wheel_path"
uv --no-config pip install --python "$wong/.venv/bin/python" --no-deps -e "$wong/verl"
uv --no-config pip freeze --python "$wong/.venv/bin/python" > "$research_cache/runtime-freeze.txt"
printf 'Installed isolated stack at %s\n' "$wong/.venv"
