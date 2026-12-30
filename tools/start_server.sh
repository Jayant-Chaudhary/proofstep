#!/usr/bin/env bash
# Run ON the UNO Q. Starts the executor detached from the terminal/adb session, so it keeps
# running if the USB cable is unplugged. Logs: logs/server.log   Stop: tools/stop_server.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=/tmp
mkdir -p logs
if pgrep -f "[.]venv/bin/python -u main.py" >/dev/null; then
  echo "already running (pid $(pgrep -f '[.]venv/bin/python -u main.py'))"; exit 0
fi
setsid nohup .venv/bin/python -u main.py >> logs/server.log 2>&1 < /dev/null &
sleep 1
echo "started pid $! — https://$(ip -4 -o addr show wlan0 | awk '{print $4}' | cut -d/ -f1):8443/dashboard"
