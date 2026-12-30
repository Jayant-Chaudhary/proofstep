#!/usr/bin/env bash
# Run on the laptop: get the UNO Q ready for a demo, then show ITS live log in this terminal.
# Safe to run again at any time; a running server is left alone.
set -euo pipefail
cd "$(dirname "$0")/.."
D=/home/arduino/proofstep
echo "waiting for the UNO Q on USB ..."
timeout 90 adb wait-for-device || { echo "UNO Q not found: check the USB cable and power light"; exit 1; }
wifi_ip() { adb shell "ip -4 -o addr show wlan0" | awk '{print $4}' | cut -d/ -f1; }
echo "waiting for Wi-Fi ..."
IP=""
for _ in $(seq 1 30); do IP=$(wifi_ip); [ -n "$IP" ] && break; sleep 2; done
[ -n "$IP" ] || { echo "UNO Q has no Wi-Fi: turn on the phone hotspot and run this again"; exit 1; }

running() { adb shell "pgrep -f '[.]venv/bin/python -u main.py'" | grep -q .; }
cert_ok() { adb shell "openssl x509 -in $D/certs/cert.pem -noout -ext subjectAltName 2>/dev/null" | grep -qw "$IP"; }
if ! cert_ok; then
  echo "new address $IP: making a certificate for it"
  adb shell "cd $D && TMPDIR=/tmp tools/make_cert.sh $IP" >/dev/null 2>&1
  adb shell "$D/tools/stop_server.sh" >/dev/null
  for _ in $(seq 1 10); do running || break; sleep 1; done
fi
if ! running; then
  tools/deploy.sh
  adb shell "$D/tools/start_server.sh" >/dev/null
fi
echo "waiting for the server ..."
for i in $(seq 1 30); do
  curl -skf -m 3 -o /dev/null "https://$IP:8443/dashboard" && break
  [ "$i" = 30 ] && { echo "server did not answer; see $D/logs/server.log on the board"; exit 1; }
  sleep 1
done
echo
echo "Phone camera : https://$IP:8443/camera"
echo "Dashboard    : https://$IP:8443/dashboard"
echo
[ "${1:-}" = "--no-log" ] && exit 0
exec adb shell -t "python3 $D/tools/live_log.py"
