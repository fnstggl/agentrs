"""Resumable multi-worker driver for the registered R5 manifests (EVAL-P5). Uses clr.evalx.runner.run_one, so every
cell gets the runner's resume / retry / FAILED.json policy; adds dynamic load balancing across worker processes
(claim files), the tuning -> selection -> screening dependency, and few registry events.

    python experiments/R5-PLAN/drive.py start   <EXP_ID> ...          # verify registration; one "started" event each
    CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=<ro cache> \
      taskset -c <cpu> python experiments/R5-PLAN/drive.py work --worker K <EXP_ID> ...   # one per CPU
    python experiments/R5-PLAN/drive.py status  <EXP_ID> ...
    python experiments/R5-PLAN/drive.py finalize <EXP_ID> ...          # "completed" / "failed" events

Worker loop: scan the manifests in the given (priority) order; take the first cell that is not done, not finally
failed, not blocked and not claimed by a live worker (claim = O_EXCL file with pid); run it; after a tuning cell,
try the family's selection (r5select.py writes SELECTION.json once all its tuning cells are terminal); rescan from the
top. When nothing is runnable it waits while a selection is still pending, else exits. Interrupting a worker is safe:
its claim becomes stale (dead pid) and the cell is retried (one attempt counted, as by the runner).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.append(HERE)

from clr.evalx import registry as reg  # noqa: E402
from clr.evalx.runner import blocked_reason, cells_of, run_one, summarize  # noqa: E402
from r5select import cell_status, select  # noqa: E402  (experiments/R5-PLAN/r5select.py)

ACTOR = "EVAL-P5"


def mpath(exp: str) -> str:
    return os.path.join(ROOT, "experiments", exp, "manifest.json")


def load(exp: str) -> tuple[dict, str]:
    m = reg.load_manifest(mpath(exp))
    sha = reg.canonical_sha(m)
    cur = reg.current_manifest_sha(m["exp_id"])
    if cur != sha:
        raise SystemExit(f"{exp}: manifest sha {sha[:12]} != registered {str(cur)[:12]}: refuse to run")
    return m, sha


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim(d: str) -> bool:
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, ".claim")
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(fd, "w") as f:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}, f)
            return True
        except FileExistsError:
            try:
                pid = int(json.load(open(p)).get("pid", -1))
            except (OSError, ValueError):
                pid = -1
            if pid > 0 and _alive(pid):
                return False
            try:
                os.remove(p)                       # stale claim (worker died)
            except FileNotFoundError:
                pass
    return False


def release(d: str) -> None:
    try:
        os.remove(os.path.join(d, ".claim"))
    except FileNotFoundError:
        pass


def claimed_live(d: str) -> bool:
    p = os.path.join(d, ".claim")
    if not os.path.exists(p):
        return False
    try:
        return _alive(int(json.load(open(p)).get("pid", -1)))
    except (OSError, ValueError):
        return False


def work(exps: list[str], worker: int) -> None:
    ms = [(e, *load(e)) for e in exps]
    stop = os.path.join(HERE, "STOP")
    while True:
        if os.path.exists(stop):                   # graceful stop between cells (touch experiments/R5-PLAN/STOP)
            print(json.dumps({"worker": worker, "exit": "STOP file", "t": time.strftime("%H:%M:%S")}), flush=True)
            return
        ran = False
        waiting = False
        for exp, m, sha in ms:
            root = os.path.join(ROOT, "results", m["exp_id"])
            cs = cells_of(m)            # seed-major order: every arm gets sealed seed k before any arm gets k + 1
            cs = [c for _, c in sorted(enumerate(cs), key=lambda ic: (ic[1]["seed"] if ic[1]["seed_kind"] == "sealed"
                                                                        else 0, ic[0]))]
            for c in cs:
                d = os.path.join(root, c["label"])
                st = cell_status(d)
                if st != "pending":
                    continue
                why = blocked_reason(c)
                if why:
                    if "does not exist yet" in why:
                        waiting = True
                    continue
                if claimed_live(d) or not claim(d):
                    waiting = True
                    continue
                t0 = time.time()
                try:
                    res = run_one(m, c, root, sha)
                finally:
                    release(d)
                print(json.dumps({"worker": worker, "exp": exp, "cell": c["label"], "result": res,
                                  "wall_s": round(time.time() - t0, 1), "t": time.strftime("%H:%M:%S")}), flush=True)
                if exp.startswith("R5-TUNE-"):
                    print(json.dumps({"select": exp[8:], **select(exp[8:])}), flush=True)
                ran = True
                break
            if ran:
                break
        if ran:
            continue
        if waiting:
            time.sleep(30)
            continue
        print(json.dumps({"worker": worker, "exit": "nothing runnable", "t": time.strftime("%H:%M:%S")}), flush=True)
        return


def status(exps: list[str]) -> dict:
    out = {}
    for e in exps:
        m = reg.load_manifest(mpath(e))
        root = os.path.join(ROOT, "results", m["exp_id"])
        cnt: dict = {}
        for c in cells_of(m):
            d = os.path.join(root, c["label"])
            st = cell_status(d)
            if st == "pending":
                st = "running" if claimed_live(d) else ("blocked" if blocked_reason(c) else "pending")
            cnt[st] = cnt.get(st, 0) + 1
        out[e] = cnt
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["start", "work", "status", "finalize"])
    ap.add_argument("exps", nargs="+")
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "start":
        for e in a.exps:
            m, sha = load(e)
            reg.append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "started",
                              "manifest_sha256": sha, "actor": ACTOR, "driver": "experiments/R5-PLAN/drive.py",
                              "n_cells": len(cells_of(m))})
            print("started", e)
    elif a.cmd == "work":
        work(a.exps, a.worker)
    elif a.cmd == "status":
        print(json.dumps(status(a.exps), indent=1))
    else:
        st = status(a.exps)
        for e in a.exps:
            m, sha = load(e)
            cnt = st[e]
            n = sum(cnt.values())
            if cnt.get("done", 0) == n:
                reg.append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "completed",
                                  "manifest_sha256": sha, "actor": ACTOR, "n_cells": n})
            elif cnt.get("failed"):
                reg.append_event({"exp_id": m["exp_id"], "version": m["version"], "event": "failed",
                                  "manifest_sha256": sha, "actor": ACTOR, "counts": cnt})
            summarize(mpath(e), os.path.join(ROOT, "results", m["exp_id"]))
            print(e, cnt)


if __name__ == "__main__":
    main()
