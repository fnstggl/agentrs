"""Durable discovery-mode experiment records (DIRECTIVE Part 7 §4 / §17: "durable experiment records", "rapid
keep/discard decisions", "cumulative knowledge of failed ideas").

    from dni.lab.record import record            # run from the research root with PYTHONPATH=src:.
    record(team="A", hypothesis="H-A1", name="gated-growth v0", config={...}, card=scorecard(...),
           decision="iterate", reason="retention ok, acquisition 0.7 of fresh", artifacts=["dni/teams/A/runs/x.npz"])

Appends ONE JSON line to dni/lab/LOG.jsonl under an exclusive file lock (several teams write concurrently). Each line
carries a run id, UTC time, the git HEAD of the research worktree and whether the tree was dirty (so a record can be
tied to code), the data split used (discovery mode: dev / validation only), and the decision.
CLI:  python dni/lab/record.py tail [n]      python dni/lab/record.py team <X>
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "LOG.jsonl")
ROOT = os.path.dirname(os.path.dirname(HERE))
DECISIONS = ("keep", "discard", "iterate", "crash", "promote")  # crash != discard of the idea; promote = coordinator decides


def _git() -> dict:
    try:
        sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=20).stdout.strip())
        return {"head": sha, "dirty": dirty}
    except Exception as e:  # noqa: BLE001 - a record must never fail because git is unavailable
        return {"head": None, "error": str(e)[:200]}


def _jsonable(o: Any) -> Any:
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def record(team: str, hypothesis: str, name: str, config: dict, card: dict, decision: str, reason: str,
           split: str = "dev", seeds: Optional[list] = None, cpu_s: Optional[float] = None,
           artifacts: Optional[list] = None, notes: str = "") -> str:
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if split not in ("dev", "validation", "synthetic-dev"):
        raise ValueError("discovery records use dev / validation data only; sealed / test results go through evalx")
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "team": team, "hypothesis": hypothesis,
           "name": name, "config": config, "scorecard": card, "decision": decision, "reason": reason,
           "split": split, "seeds": seeds, "cpu_s": cpu_s, "artifacts": artifacts or [], "notes": notes,
           "git": _git(), "pid": os.getpid()}
    rec = _jsonable(rec)
    rid = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:12]
    rec = {"run_id": rid, **rec}
    line = json.dumps(rec, sort_keys=False) + "\n"
    with open(LOG, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)
    return rid


def _main(argv: list) -> None:
    if not os.path.exists(LOG):
        print("no records yet")
        return
    rows = [json.loads(x) for x in open(LOG) if x.strip()]
    if argv[:1] == ["team"] and len(argv) > 1:
        rows = [r for r in rows if r["team"] == argv[1]]
    n = int(argv[1]) if argv[:1] == ["tail"] and len(argv) > 1 else 20
    for r in rows[-n:]:
        print(f"{r['time']} {r['run_id']} [{r['team']}/{r['hypothesis']}] {r['name']}: {r['decision']} — {r['reason']}")


if __name__ == "__main__":
    _main(sys.argv[1:])
