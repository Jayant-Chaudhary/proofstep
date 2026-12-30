#!/usr/bin/env bash
# Run on the laptop: copy the code to the UNO Q over ADB (USB), keeping the board's
# .venv, certs, models and logs intact.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=/home/arduino/proofstep
adb shell "mkdir -p $DEST"
for p in main.py config.py experiment.json requirements.txt perception executor static tools tests; do
  adb push "$p" "$DEST/" >/dev/null
done
adb shell "find $DEST -name __pycache__ -prune -exec rm -rf {} +; chmod +x $DEST/tools/*.sh"
echo "deployed to $DEST"
