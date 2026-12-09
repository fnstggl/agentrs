"""Resumable multi-worker driver for the registered R7-EB4 manifests (copy of experiments/R7-PLAN/drive7.py; R7 changes:
both learner directories on the child path, both learner modules pinned, actor R7-EB4). Every cell goes through clr.evalx.runner.run_one (resume / retry / FAILED.json policy unchanged); this
driver adds dynamic load balancing (O_EXCL claim files), the tuning -> selection -> confirmation dependency
(r7select.py), and two additions:

1. Learner-child import path (declared deviation, reviews/R7/PLAN.md D-R7-DEV-2): the evalx learner child gets
   PYTHONPATH = src (unchanged) + experiments/R6-PLAN/learners + experiments/R7-PLAN/learners (r6lb.py, r7lb.py). Isolation is otherwise unchanged (uid nobody, scrubbed
   environment, no sealed directory). Installed on import by patching LearnerHandle._env in this process only.
2. Code pinning: a manifest runs only while r6lb.py / r7lb.py have the sha256 it lists
   (dependencies.r6_learner_sha256 / r7_learner_sha256; checked at load and before every cell); each finished cell
   gets a sidecar ``r7_env.json`` recording both.

    PYTHONPATH=src python experiments/R7-PLAN/drive7.py start   <EXP_ID> ...
    CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=<ro cache> \
      taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker K <EXP_ID> ...     # one per CPU
    PYTHONPATH=src python experiments/R7-PLAN/drive7.py status  <EXP_ID> ...
    PYTHONPATH=src python experiments/R7-PLAN/drive7.py finalize <EXP_ID> ...
Graceful stop between cells: touch experiments/R7-PLAN/STOP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LEARNERS = os.path.join(ROOT, "experiments", "R6-PLAN", "learners") + os.pathsep + os.path.join(HERE, "learners")
R6LB = os.path.join(ROOT, "experiments", "R6-PLAN", "learners", "r6lb.py")
R7LB = os.path.join(HERE, "learners", "r7lb.py")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.append(HERE)

from clr.evalx import learner_proc  # noqa: E402
from clr.evalx import registry as reg  # noqa: E402
from clr.evalx.runner import blocked_reason, cells_of, run_one, summarize  # noqa: E402
from r7select import cell_status, select  # noqa: E402

ACTOR = "R7-EB4"

_orig_env = learner_proc.LearnerHandle._env


def _env_r7(self) -> dict:
    env = _orig_env(self)
    env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + LEARNERS
    return env


learner_proc.LearnerHandle._env = _env_r7


def r6lb_sha() -> str:
    return hashlib.sha256(open(R6LB, "rb").read()).hexdigest()


def r7lb_sha() -> str:
    return hashlib.sha256(open(R7LB, "rb").read()).hexdigest()


def mpath(exp: str) -> str:
    return os.path.join(ROOT, "experiments", exp, "manifest.json")


def check_code(m: dict) -> None:
    dep = m.get("dependencies") or {}
    for key, fn, name in (("r6_learner_sha256", r6lb_sha, "r6lb.py"), ("r7_learner_sha256", r7lb_sha, "r7lb.py")):
        want = dep.get(key)
        if not want or want != fn():
            raise SystemExit(f"{m['exp_id']}: {name} sha {fn()[:12]} != pinned {str(want)[:12]}: refuse to run")


def load(exp: str) -> tuple[dict, str]:
    m = reg.load_manifest(mpath(exp))
    sha = reg.canonical_sha(m)
    cur = reg.current_manifest_sha(m["exp_id"])
    if cur != sha:
        raise SystemExit(f"{exp}: manifest sha {sha[:12]} != registered {str(cur)[:12]}: refuse to run")
    check_code(m)
    return m, sha


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)                            # signal 0: existence check only, nothing is sent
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


def sidecar(d: str, m: dict) -> None:
    p = os.path.join(d, "r7_env.json")
    if os.path.exists(os.path.join(d, "DONE.json")) and not os.path.exists(p):
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"actor": ACTOR, "driver": "experiments/R7-PLAN/drive7.py",
                       "learner_child_extra_pythonpath": "experiments/R6-PLAN/learners:experiments/R7-PLAN/learners",
                       "r6lb_sha256": r6lb_sha(), "r7lb_sha256": r7lb_sha(),
                       "pinned_r6lb_sha256": (m.get("dependencies") or {}).get("r6_learner_sha256"),
                       "pinned_r7lb_sha256": (m.get("dependencies") or {}).get("r7_learner_sha256")}, f, indent=1)
        os.replace(tmp, p)


def work(exps: list[str], worker: int) -> None:
    ms = [(e, *load(e)) for e in exps]
    stop = os.path.join(HERE, "STOP")
    while True:
        if os.path.exists(stop):
            print(json.dumps({"worker": worker, "exit": "STOP file", "t": time.strftime("%H:%M:%S")}), flush=True)
            return
        ran = False
        waiting = False
        for exp, m, sha in ms:
            root = os.path.join(ROOT, "results", m["exp_id"])
            cs = cells_of(m)            # seed-major: every arm gets sealed seed k before any arm gets k + 1
            cs = [c for _, c in sorted(enumerate(cs), key=lambda ic: (ic[1]["seed"] if ic[1]["seed_kind"] == "sealed"
                                                                        else 0, ic[0]))]
            for c in cs:
                d = os.path.join(root, c["label"])
                st = cell_status(d)
                if st != "pending":
                    if st == "done":
                        sidecar(d, m)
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
                    check_code(m)
                    res = run_one(m, c, root, sha)
                    sidecar(d, m)
                finally:
                    release(d)
                print(json.dumps({"worker": worker, "exp": exp, "cell": c["label"], "result": res,
                                  "wall_s": round(time.time() - t0, 1), "t": time.strftime("%H:%M:%S")}), flush=True)
                if exp.startswith("R7-TUNE-"):
                    print(json.dumps({"select": exp[8:], **select(exp[8:])}), flush=True)
                ran = True
                break
            if ran:
                break
        if ran:
            continue
        if waiting:
            time.sleep(20)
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
                              "manifest_sha256": sha, "actor": ACTOR, "driver": "experiments/R7-PLAN/drive7.py",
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
