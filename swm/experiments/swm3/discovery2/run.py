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
    from swm2.discovery2 import freeze, jobs, later
    jobs.define(add)
    later.define(add)                                                                     # registered after the freeze, outside the frozen plan
    freeze.define(add)                                                                    # rehearsal R.* always, confirmation C1.*-C7.* only after the draw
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


def running():
    """Names of all jobs that run on this machine now, whoever started them."""
    out = set()
    for q in os.listdir("/proc"):
        if q.isdigit():
            try:
                c = open(f"/proc/{q}/cmdline").read().split("\0")
            except OSError:
                continue
            if len(c) > 3 and c[1].endswith("run.py") and c[2] == "one":
                out.add(c[3])
    return out


def go(pats, n):
    """At most ``n`` jobs on the whole machine, also counting those started by an earlier driver. Order: first matching pattern, then priority."""
    from swm2.discovery2 import rec as R
    t, good = table(), set()

    def done(k):
        if k not in good and R.done(k):
            good.add(k)
        return k in good
    rank = {k: next((i for i, p in enumerate(pats) if fnmatch.fnmatchcase(k, p)), None) for k in t}
    todo = sorted((k for k in t if rank[k] is not None and not done(k)), key=lambda k: (rank[k], t[k].get("prio", 5)))
    print(len(todo), "jobs", flush=True)
    live = {}
    while todo or live:
        for p in [p for p in live if p.poll() is not None]:
            live.pop(p)
        now = running()
        todo = [k for k in todo if k in now or not (os.path.exists(R.path(k)) and done(k))]
        free = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 1e6
        ready = next((k for k in todo if k not in now and all(done(q) for q in t[k]["needs"])), None) if len(now) < n else None
        if ready and (free > t[ready].get("mem", 1.5) + 1.0 or not now):
            todo.remove(ready)
            live[subprocess.Popen([sys.executable, os.path.abspath(__file__), "one", ready])] = ready
            time.sleep(0.5)
            continue
        if not live and not now and not ready:
            print("blocked:", {k: [q for q in t[k]["needs"] if not done(q)] for k in todo}, flush=True)
            return
        time.sleep(2.0)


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
