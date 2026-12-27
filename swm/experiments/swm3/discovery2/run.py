"""Jobs of the second research cycle.  python run.py list [pattern]  |  go "<pattern>[,pattern]" <processes>  |  one <job>
Patterns are shell patterns on job names. Finished valid jobs are skipped, crashed or invalid ones are run again. Every job is one process; order = priority, then definition."""
from __future__ import annotations

import fnmatch
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "../../../src")))
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

JOBS = {}


def add(name, fn, modules, kw=None, needs=(), **meta):
    """fn: "module.function" inside discovery2. needs: jobs that must be finished first."""
    JOBS[name] = dict(fn=fn, modules=tuple(modules), kw=kw or {}, needs=tuple(needs), **meta)


def table():
    from swm2.discovery2 import jobs
    jobs.define(add)
    return JOBS


def run_one(name):
    import importlib

    from swm2.discovery2 import rec as R
    j = dict(table()[name])
    mod, f = j.pop("fn").rsplit(".", 1)
    needs = j.pop("needs")
    j.pop("prio", 0), j.pop("mem", 0)
    miss = [n for n in needs if not R.done(n)]
    if miss:
        print("waiting for", miss)
        return False
    fn = getattr(importlib.import_module("swm2.discovery2." + mod), f)
    job, ok, s = R.execute(name, fn, j.pop("kw"), **j)
    print(("ok   " if ok else "FAIL ") + job, s, "s", flush=True)
    if not ok:
        print(R.get(name)["error"][:900], flush=True)
    return ok


def go(pats, n):
    from swm2.discovery2 import rec as R
    t = table()
    todo = [k for k in t if any(fnmatch.fnmatchcase(k, p) for p in pats) and not R.done(k)]
    todo.sort(key=lambda k: t[k].get("prio", 5))
    print(len(todo), "jobs", flush=True)
    live, tried = {}, set()
    while todo or live:
        for p in [p for p in live if p.poll() is not None]:
            live.pop(p)
        free = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1e6
        ready = next((k for k in todo if all(R.done(q) for q in t[k]["needs"])), None)
        if ready and len(live) < n and (free > t[ready].get("mem", 1.5) + 1.0 or not live):
            todo.remove(ready)
            tried.add(ready)
            live[subprocess.Popen([sys.executable, os.path.abspath(__file__), "one", ready])] = ready
            time.sleep(0.3)
            continue
        if not live and not ready:
            print("blocked:", {k: [q for q in t[k]["needs"] if not R.done(q)] for k in todo}, flush=True)
            return
        time.sleep(1.0)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "list":
        from swm2.discovery2 import rec as R
        for k in table():
            if len(a) < 2 or any(fnmatch.fnmatchcase(k, p) for p in a[1].split(",")):
                print("done" if R.done(k) else ("bad " if os.path.exists(R.path(k)) else "open"), k)
    elif a[0] == "one":
        sys.exit(0 if run_one(a[1]) else 1)
    else:
        go(a[1].split(","), int(a[2]) if len(a) > 2 else 2)
