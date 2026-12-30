"""Benchmark a running executor: polls /api/stats for DURATION seconds while the phone
streams, then prints min/mean/max and writes logs/benchmark_<ts>.json.

usage: python tools/benchmark.py [https://<board-ip>:8443] [duration_s]"""
import json
import ssl
import statistics
import sys
import time
import urllib.request
from pathlib import Path

url = (sys.argv[1] if len(sys.argv) > 1 else "https://127.0.0.1:8443").rstrip("/") + "/api/stats"
duration = float(sys.argv[2]) if len(sys.argv) > 2 else 600
ctx = ssl._create_unverified_context()  # self-signed LAN certificate

samples = []
start = time.time()
first = None
print(f"sampling {url} for {duration:.0f}s ...")
while time.time() - start < duration:
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=3) as r:
            s = json.load(r)["stats"]
        first = first or s
        samples.append(s)
    except Exception as e:  # noqa: BLE001
        print("poll failed:", e)
    time.sleep(1)

if not samples:
    sys.exit("no samples")
last = samples[-1]


def agg(key, sub=None):
    vals = [(s[key] if sub is None else (s.get(key) or {}).get(sub)) for s in samples]
    vals = [v for v in vals if isinstance(v, (int, float))]
    if not vals:
        return None
    return {"min": round(min(vals), 1), "mean": round(statistics.mean(vals), 1), "max": round(max(vals), 1)}


elapsed = time.time() - start
recv = last["frames_received"] - first["frames_received"]
proc = last["frames_processed"] - first["frames_processed"]
drop = last["frames_dropped"] - first["frames_dropped"]
report = {
    "duration_s": round(elapsed, 1),
    "frames_received": recv, "frames_processed": proc, "frames_dropped": drop,
    "drop_pct": round(100.0 * drop / recv, 1) if recv else None,
    "receive_fps": agg("receive_fps"), "perception_fps": agg("perception_fps"),
    "latency_ms_capture_to_decision": agg("latency_ms"), "latency_p95_ms": agg("latency_p95_ms"),
    "clock_sync_err_ms": last.get("clock_sync_err_ms"),
    "stage_total_ms": agg("stage_ms", "total"), "stage_hands_ms": agg("stage_ms", "hands"),
    "stage_aruco_ms": agg("stage_ms", "aruco"),
    "cpu_pct": agg("cpu_pct"), "rss_mb": agg("rss_mb"), "mem_avail_mb": agg("mem_avail_mb"),
    "timestamp_basis": "board wall clock; phone capture ts converted via NTP-style offset (± clock_sync_err_ms)",
}
print(json.dumps(report, indent=2))
out = Path(__file__).resolve().parent.parent / "logs" / f"benchmark_{int(start)}.json"
out.write_text(json.dumps({"report": report, "samples": samples}, indent=1))
print("wrote", out)
