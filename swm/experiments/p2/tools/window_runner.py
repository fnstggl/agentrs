"""Run one resumable experiment command only in DeepSeek off-peak windows (stdlib only).

    python window_runner.py --name NAME --log LOG [--start-at ISO] [--done-file F --done-key k=v] -- CMD...

* Waits until off-peak (``swm.llm._deepseek_is_peak`` rule: 01-04 and 06-10 UTC, Monday to Friday) plus 30 s.
* Starts CMD in its own process group. Five minutes before the next peak window it sends SIGTERM to the group
  (the harnesses resume from their checkpoints / pending units, so no episode is cut by a peak-hour refusal and
  recorded as an error), waits for the window to end, and starts CMD again.
* Stops for good when CMD exits on its own (any rc): it never relaunches a command that ended itself, e.g. on a
  spend cap or an error-share stop. ``--done-file``/``--done-key`` only add a log line on completion.
Every start, stop and exit is appended to LOG with a UTC timestamp.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

MARGIN_S = 300          # stop this long before a peak window opens
GRACE_S = 30            # start this long after an off-peak window opens


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def is_peak(t: dt.datetime) -> bool:
    return t.weekday() < 5 and (1 <= t.hour < 4 or 6 <= t.hour < 10)


def next_peak_start(t: dt.datetime) -> dt.datetime:
    """The next moment a peak window opens, strictly after ``t`` (t itself off-peak)."""
    probe = t.replace(minute=0, second=0, microsecond=0)
    for _ in range(24 * 8):
        probe += dt.timedelta(hours=1)
        if is_peak(probe):
            return probe
    return t + dt.timedelta(days=30)


def next_offpeak_start(t: dt.datetime) -> dt.datetime:
    probe = t.replace(minute=0, second=0, microsecond=0)
    for _ in range(24 * 8):
        probe += dt.timedelta(hours=1)
        if not is_peak(probe):
            return probe
    return t


def log(path: Path, name: str, msg: str) -> None:
    with path.open("a") as f:
        f.write(f"{now():%Y-%m-%dT%H:%M:%SZ} [{name}] {msg}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--start-at", default="", help="ISO UTC time before which nothing starts")
    ap.add_argument("--done-file", default="")
    ap.add_argument("--done-key", default="", help="k=v that the JSON done-file must hold")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    lp = Path(a.log)
    lp.parent.mkdir(parents=True, exist_ok=True)
    start_at = dt.datetime.fromisoformat(a.start_at.replace("Z", "+00:00")) if a.start_at else None
    log(lp, a.name, f"runner up: {' '.join(cmd)}")
    while True:
        t = now()
        if start_at and t < start_at:
            time.sleep(min(60, (start_at - t).total_seconds()) + 1)
            continue
        if is_peak(t):
            wake = next_offpeak_start(t) + dt.timedelta(seconds=GRACE_S)
            time.sleep(max(5, min(300, (wake - t).total_seconds())))
            continue
        stop_at = next_peak_start(t) - dt.timedelta(seconds=MARGIN_S)
        if (stop_at - t).total_seconds() < 120:
            time.sleep(max(5, (stop_at - t).total_seconds() + MARGIN_S + GRACE_S))
            continue
        p = subprocess.Popen(cmd, start_new_session=True)
        log(lp, a.name, f"start pid {p.pid}; stop at {stop_at:%Y-%m-%dT%H:%M:%SZ} if still running")
        killed = False
        while p.poll() is None:
            if now() >= stop_at:
                os.killpg(p.pid, signal.SIGTERM)
                killed = True
                try:
                    p.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                break
            time.sleep(15)
        if killed:
            log(lp, a.name, f"stopped for the peak window (rc {p.returncode}); will resume")
            continue
        done = ""
        if a.done_file and a.done_key:
            k, v = a.done_key.split("=", 1)
            try:
                done = "done" if str(json.loads(Path(a.done_file).read_text()).get(k)) == v else "NOT done"
            except (OSError, ValueError):
                done = "NOT done (no done-file)"
        log(lp, a.name, f"exit rc {p.returncode} {done}; runner ends")
        return int(p.returncode or 0)


if __name__ == "__main__":
    sys.exit(main())
