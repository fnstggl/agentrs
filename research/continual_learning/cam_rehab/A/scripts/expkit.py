"""Shared helpers for REHAB-A experiments: paths, resumable cells (DONE / FAILED markers), registry events."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))           # research/continual_learning
for p in (os.path.join(ROOT, "cam_rehab", "common"), os.path.join(ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from camrehab.harness import atomic_json, numerical_env  # noqa: E402

REAL_RESULTS = os.path.join(ROOT, "results", "cam_rehab", "A")
#: CAMREHAB_RESULTS overrides the root for smoke tests (never a reported result)
RESULTS = os.environ.get("CAMREHAB_RESULTS", REAL_RESULTS)
SMOKE = bool(os.environ.get("CAMREHAB_SMOKE"))
EXPERIMENTS = os.path.join(ROOT, "experiments")
#: REHAB-A's registry (same format and hash chain as experiments/REGISTRY.jsonl; inside REHAB-A's write scope).
REGISTRY = os.path.join(EXPERIMENTS, "CAM-REHAB-A", "REGISTRY.jsonl")
CPU = int(os.environ.get("CAMREHAB_CPU", "102"))


def cell_dir(exp: str, cell: str, seed: int) -> str:
    return os.path.join(RESULTS, exp, cell.replace(":", "_"), f"seed{seed}")


def is_done(exp: str, cell: str, seed: int) -> bool:
    return os.path.exists(os.path.join(cell_dir(exp, cell, seed), "DONE.json"))


def registry_event(exp: str, event: str, **kw) -> None:
    from clr.evalx.registry import append_event, canonical_sha, load_manifest
    man = os.path.join(EXPERIMENTS, exp, "manifest.json")
    sha = canonical_sha(load_manifest(man)) if os.path.exists(man) else None
    append_event({"exp_id": exp, "event": event, "manifest_sha256": sha, "actor": "REHAB-A", **kw}, REGISTRY)


def run_cell(exp: str, cell: str, seed: int, fn, retry: bool = True) -> dict:
    """Run fn(out_dir) -> result dict once per (exp, cell, seed); atomic result + DONE marker; one retry."""
    d = cell_dir(exp, cell, seed)
    if is_done(exp, cell, seed):
        print(f"[skip] {exp} {cell} seed{seed} (DONE)", flush=True)
        with open(os.path.join(d, "result.json")) as f:
            return json.load(f)
    os.makedirs(d, exist_ok=True)
    lock = os.path.join(d, "RUNNING.lock")
    try:                                      # claim the cell (two lanes may share a queue of cells)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        try:
            pid = int(open(lock).read().strip() or 0)
            os.kill(pid, 0)
            print(f"[busy] {exp} {cell} seed{seed} (pid {pid})", flush=True)
            return {"busy": True}
        except (ValueError, ProcessLookupError, PermissionError):
            with open(lock, "w") as f:            # stale lock of a dead process: take over
                f.write(str(os.getpid()))
    try:
        return _run(exp, cell, seed, fn, retry, d)
    finally:
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass


def _run(exp, cell, seed, fn, retry, d):
    atomic_json(os.path.join(d, "env.json"), numerical_env())
    for attempt in range(2 if retry else 1):
        t0 = time.time()
        try:
            res = fn(d)
            res["_seconds"] = time.time() - t0
            atomic_json(os.path.join(d, "result.json"), res)
            atomic_json(os.path.join(d, "DONE.json"), {"exp": exp, "cell": cell, "seed": seed,
                                                       "seconds": time.time() - t0, "attempt": attempt,
                                                       "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            if os.path.exists(os.path.join(d, "FAILED.json")):
                os.remove(os.path.join(d, "FAILED.json"))
            print(f"[done] {exp} {cell} seed{seed} {time.time() - t0:.0f}s", flush=True)
            return res
        except Exception:  # noqa: BLE001
            atomic_json(os.path.join(d, "FAILED.json"), {"attempt": attempt, "trace": traceback.format_exc()[-4000:]})
            print(f"[fail] {exp} {cell} seed{seed} attempt {attempt}\n{traceback.format_exc()[-2000:]}", flush=True)
    return {"failed": True}
