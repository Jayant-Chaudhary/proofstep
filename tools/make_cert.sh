#!/usr/bin/env bash
# Self-signed TLS cert for the LAN (browser camera access needs HTTPS).
# usage: tools/make_cert.sh [board-ip]   (defaults to wlan0 address)
set -euo pipefail
cd "$(dirname "$0")/.."
IP="${1:-$(ip -4 -o addr show wlan0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)}"
[ -n "$IP" ] || { echo "no IP; pass one: tools/make_cert.sh 192.168.x.y"; exit 1; }
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -days 30 \
  -keyout certs/key.pem -out certs/cert.pem \
  -subj "/CN=proofstep-unoq" \
  -addext "subjectAltName=IP:${IP},DNS:uno-q.local,DNS:localhost"
echo "cert for ${IP} -> certs/cert.pem. Open https://${IP}:8443/camera on the phone and accept the warning."
