#!/usr/bin/env bash
# Run ON the UNO Q. Stops the detached executor started by tools/start_server.sh.
pids=$(pgrep -f "[.]venv/bin/python -u main.py" || true)
[ -z "$pids" ] && { echo "not running"; exit 0; }
kill $pids && echo "stopped $pids"
