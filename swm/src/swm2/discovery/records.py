"""Raw measurement records. One small JSON per finished job, with the exact arguments, a digest of the code that produced it and its cost.
The audit reads only these files (and checkpoints), never a summary."""
from __future__ import annotations

import glob
import hashlib
import os
import time

from .core import read_json, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../results/swm3/discovery"))
RUNS = os.path.join(ROOT, "runs")
ART = os.path.join(ROOT, "artifacts")


def _read(m):
    return open(os.path.join(HERE, m + ".py"), "rb").read()


LOADED = {f[:-3]: _read(f[:-3]) for f in os.listdir(HERE) if f.endswith(".py")}               # the code as it was when this process started, which is what it runs


def code_digest(*modules, loaded=False):
    h = hashlib.sha256()
    for m in sorted(modules):
        h.update(LOADED[m] if loaded else _read(m))
    return h.hexdigest()[:16]


def path(job):
    return os.path.join(RUNS, job + ".json")


def done(job):
    return os.path.exists(path(job))


def execute(job, fn, args=(), kw=None, modules=("diagnostics",)):
    """Runs one job and stores its raw result. An exception is stored too (``error``): a crashed job is not a missing job."""
    t, c = time.time(), time.process_time()
    rec = {"job": job, "fn": f"{fn.__module__}.{fn.__name__}", "args": list(args), "kw": kw or {}, "modules": list(modules), "code": code_digest(*modules, loaded=True)}
    try:
        rec["result"] = fn(*args, **(kw or {}))
    except Exception as e:                                                                     # noqa: BLE001
        rec["error"] = repr(e)[:500]
    rec.update(cpu_s=round(time.process_time() - c, 1), wall_s=round(time.time() - t, 1), at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    os.makedirs(RUNS, exist_ok=True)
    write_json(path(job), rec)
    return job, "error" not in rec, rec["wall_s"]


def load(prefix=""):
    """job -> record for every stored job that starts with ``prefix``."""
    return {os.path.basename(p)[:-5]: read_json(p) for p in sorted(glob.glob(os.path.join(RUNS, prefix + "*.json")))}
