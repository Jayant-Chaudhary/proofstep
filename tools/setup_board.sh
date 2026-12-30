#!/usr/bin/env bash
# Run ON the UNO Q (needs internet). Creates a Python 3.12 venv with uv (MediaPipe has
# reliable aarch64 wheels for 3.12; the system Python is 3.13), installs deps, fetches the
# hand model and runs the smoke test.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export TMPDIR=/tmp   # adb shell sets an Android TMPDIR that does not exist on Debian
export HOME=/home/arduino
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv cache clean || true          # disk is tight on the UNO Q
.venv/bin/python tools/smoke_test.py
