#!/usr/bin/env python3
"""Run ON the UNO Q: shows which machine this is, then the executor's live log.
Everything printed is read from this machine (/proc, the process table, the local server).
usage: python3 tools/live_log.py [server-url]     Ctrl+C to stop (the server keeps running)"""
import json
import os
import platform
import ssl
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "events.jsonl"
URL = sys.argv[1] if len(sys.argv) > 1 else "https://localhost:8443"
CTX = ssl._create_unverified_context()      # our own self-signed certificate, on localhost
B, G, R, Y, C, X = "\033[1m", "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[0m"


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def server_pid():
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = (p / "cmdline").read_bytes().split(b"\0")
            if b"main.py" in args and os.readlink(p / "cwd") == str(ROOT):
                return int(p.name)
        except OSError:
            pass
    return None


def header():
    try:
        model = Path("/proc/device-tree/model").read_bytes().strip(b"\0").decode()
    except OSError:
        model = "(no device-tree model: not an ARM board)"
    pid = server_pid()
    print(f"{B}{C}=== ProofStep Executor: running on this machine ==={X}")
    print(f"{B}Board    {X}{model}")
    print(f"{B}CPU      {X}{platform.machine()}, {os.cpu_count()} cores")
    print(f"{B}Host     {X}{platform.node()}   user {sh('whoami')}   kernel {platform.release()}")
    print(f"{B}Address  {X}{sh('hostname -I')}")
    print(f"{B}Time     {X}{time.strftime('%Y-%m-%d %H:%M:%S')}   {sh('uptime -p')}")
    print(f"{B}Server   {X}" + (sh(f"ps -o pid,pcpu,pmem,etime,args -p {pid} --no-headers") if pid
                                else f"{R}NOT RUNNING: start it with tools/start_server.sh{X}"))
    print(f"{B}{C}=== live log ==={X}", flush=True)


def describe(e):
    """One readable line, or None for the noisy hand-approach events."""
    t, obj = e.get("type"), e.get("object_id")
    if t == "action":
        if e["action"] == "REACH" or e["status"] == "ONGOING":
            return None
        return f"{C}ACTION   box {obj}: {e['action']} {e['status']}{X}"
    if t == "verification":
        if e["code"] == "STEP_VERIFIED":
            return f"{B}{G}VERIFIED step {e['step_id']}: box {obj} is in {e['destination']}{X}"
        if e["code"] == "PROCEDURE_COMPLETE":
            return f"{B}{G}COMPLETE all steps verified{X}"
        return f"STEP {e.get('step_id')}   {e.get('from')} -> {e.get('to')}  ({e.get('reason')})"
    if t == "error":
        return f"{B}{R}ERROR    {e['message']}{X}  -> {e['correction']}"
    if t == "uncertainty":
        return f"{Y}WAITING  {e['message']}{X}"
    if t == "recovery":
        return f"{G}OK       {e['message']}{X}"
    if t == "calibration":
        return f"CAMERA   {e['reason']}"
    if t == "control":
        return f"{B}BUTTON   {e['command']}: {e['result']}{X}"
    if t == "internal_error":
        return f"{B}{R}INTERNAL {e['error']}{X}"
    if t == "session":
        return f"{B}SESSION  {e['reason']} ({e['experiment']}){X}"
    return None


def stats_line():
    try:
        with urllib.request.urlopen(URL + "/api/stats", context=CTX, timeout=3) as r:
            d = json.load(r)
    except (OSError, ValueError):
        return f"{R}server not answering{X}"
    s = d["stats"]
    return (f"\033[2mstatus {d['status']} | camera {s['receive_fps']} fps, processed {s['perception_fps']} fps"
            f" | frames {s['frames_processed']} | board CPU load {s['load'][0]} | {s['rss_mb']:.0f} MB{X}")


def main():
    header()
    LOG.parent.mkdir(exist_ok=True)
    LOG.touch()
    with open(LOG) as f:
        f.seek(0, 2)
        next_stats, part = 0.0, ""
        while True:
            part += f.readline()
            if part.endswith("\n"):
                try:
                    e = json.loads(part)
                    line = describe(e)
                except (ValueError, KeyError):
                    line, e = None, {}
                part = ""
                if line:
                    print(time.strftime("%H:%M:%S ", time.localtime(e.get("wall_time"))), line, flush=True)
                continue
            if time.monotonic() >= next_stats:
                print(time.strftime("%H:%M:%S "), stats_line(), flush=True)
                next_stats = time.monotonic() + 5
            time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped viewing; the server is still running")
