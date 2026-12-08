"""Resumable experiment cells: atomic JSON writes, DONE / FAILED markers, environment record, t-intervals."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RESULTS = os.path.join(RESEARCH_ROOT, "results", "cam_rehab", "B")
SRC = os.path.join(RESEARCH_ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def jdefault(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=jdefault)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_jsonl(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=jdefault) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", RESEARCH_ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def env_record() -> Dict[str, Any]:
    from clr.verify import numerical_env
    import torch  # noqa: F401  (so torch keys are recorded)
    e = numerical_env()
    e["git_commit"] = git_commit()
    e["working_tree"] = "uncommitted REHAB-B files on top of git_commit"
    e["argv"] = " ".join(sys.argv)
    e["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    return e


def run_cell(cell_dir: str, fn: Callable[[], Dict[str, Any]], retry: bool = True) -> Optional[Dict[str, Any]]:
    """Skip if DONE.json exists; run; write metrics.json + DONE.json (last) or FAILED.json. A crashed cell is retried
    at most once (PROTOCOL §4)."""
    done = os.path.join(cell_dir, "DONE.json")
    if os.path.exists(done):
        with open(os.path.join(cell_dir, "metrics.json")) as f:
            return json.load(f)
    failed = os.path.join(cell_dir, "FAILED.json")
    attempts = 0
    if os.path.exists(failed):
        with open(failed) as f:
            attempts = int(json.load(f).get("attempts", 1))
        if attempts >= 2 or not retry:
            return None
    os.makedirs(cell_dir, exist_ok=True)
    lock = os.path.join(cell_dir, "LOCK")
    try:                                      # two worker processes may share a cell list: first one wins
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        try:
            pid = int(open(lock).read().strip() or "0")
            os.kill(pid, 0)                   # owner alive: skip this cell
            return None
        except (ValueError, ProcessLookupError, PermissionError):
            os.remove(lock)                   # stale lock of a dead process
            return run_cell(cell_dir, fn, retry)
    t0 = time.time()
    try:
        out = fn()
    except Exception as e:  # noqa: BLE001 — recorded, never silently dropped
        write_json(failed, {"attempts": attempts + 1, "error": f"{type(e).__name__}: {e}",
                            "trace": traceback.format_exc()[-4000:], "time": time.time()})
        print(f"[FAILED] {cell_dir}: {type(e).__name__}: {e}", flush=True)
        os.remove(lock)
        return None
    out["seconds"] = time.time() - t0
    write_json(os.path.join(cell_dir, "metrics.json"), out)
    write_json(os.path.join(cell_dir, "env.json"), env_record())
    if os.path.exists(failed):
        os.remove(failed)
    write_json(done, {"time": time.time(), "seconds": out["seconds"]})
    os.remove(lock)
    return out


def t_interval(x: Sequence[float], conf: float = 0.95) -> Dict[str, Any]:
    from scipy import stats
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    n = len(a)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    m = float(a.mean())
    if n < 2:
        return {"n": n, "mean": m, "lo": None, "hi": None, "values": a.tolist()}
    se = float(a.std(ddof=1) / math.sqrt(n))
    h = float(stats.t.ppf(0.5 + conf / 2, n - 1) * se)
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h, "sd": float(a.std(ddof=1)), "values": a.tolist()}
