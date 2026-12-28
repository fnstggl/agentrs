"""Raw records, seeds and costs. Trusted.

A record binds a result to the code that ran, the files it read (by content hash), the split and the exact worlds. ``valid`` recomputes these bindings: a renamed record, a changed checkpoint, an
error record or an empty placeholder is not a finished job.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import resource
import time
import traceback

import numpy as np

from ..discovery.core import digest, dumps, read_json, write_json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../results/swm3/discovery2"))
RUNS, ART = os.path.join(ROOT, "runs"), os.path.join(ROOT, "artifacts")
ART1 = os.path.normpath(os.path.join(ROOT, "../discovery/artifacts"))
LEDGER = os.path.join(ROOT, "COMPUTE_LEDGER.jsonl")
SPLITS = ("train", "dev", "diagnostic", "confirm")


def stable_seed(*parts) -> int:
    """A seed that depends on names only: never on call order, worker, candidate order or completion time."""
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


def rng(*parts) -> np.random.Generator:
    return np.random.default_rng(stable_seed(*parts))


def file_hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _src(m):
    return os.path.join(HERE, m + ".py") if not m.startswith("d1.") else os.path.join(HERE, "../discovery", m[3:] + ".py")


LOADED = {}


def code_hash(m, loaded=False):
    """``loaded``: the module as it was when this process first asked for it (which is what the process runs)."""
    if loaded:
        return LOADED.setdefault(m, file_hash(_src(m)))
    return file_hash(_src(m))


for _f in os.listdir(HERE):
    if _f.endswith(".py"):
        code_hash(_f[:-3], loaded=True)


def art(name):
    """Path of an artifact: this cycle's folder first, then the first cycle's (read only)."""
    p = os.path.join(ART, name)
    return p if os.path.exists(p) or not os.path.exists(os.path.join(ART1, name)) else os.path.join(ART1, name)


def path(job):
    return os.path.join(RUNS, job + ".json")


def cpu():
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def body(rec):
    return digest({k: v for k, v in rec.items() if k != "seal"})


def execute(job, fn, kw=None, modules=(), reads=(), writes=(), split="dev", experiment="", category="evaluation"):
    """Runs one job and stores its raw result, also when it crashes. CPU time includes finished child processes."""
    if split not in SPLITS:
        raise ValueError(split)
    os.makedirs(ART, exist_ok=True)                                                         # not part of a clean checkout
    t, c = time.time(), cpu()
    rec = {"job": job, "experiment": experiment, "split": split, "fn": f"{fn.__module__}.{fn.__name__}", "kw": kw or {}, "code": {m: code_hash(m, True) for m in modules},
           "reads": {}, "category": category, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))}
    try:
        rec["reads"] = {r: file_hash(art(r)) for r in reads}
        rec["result"] = fn(**(kw or {}))
        rec["writes"] = {w: file_hash(os.path.join(ART, w)) for w in writes}
        rec["status"] = "complete"
    except Exception as e:                                                                     # noqa: BLE001
        rec["status"], rec["error"] = "invalid", repr(e)[:300] + "\n" + traceback.format_exc()[-1500:]
    rec.update(cpu_s=round(cpu() - c, 2), wall_s=round(time.time() - t, 2), peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rec = json.loads(dumps(rec))
    rec["seal"] = body(rec)
    write_json(path(job), rec, indent=None)
    with open(LEDGER, "a") as f:
        f.write(dumps({"job": job, "category": category, "cpu_s": rec["cpu_s"], "wall_s": rec["wall_s"], "peak_mb": rec["peak_mb"], "status": rec["status"], "at": rec["at"]}) + "\n")
    return job, rec["status"] == "complete", rec["wall_s"]


def problems(rec, job=None, strict=False):
    """Why a record does not count; empty list = valid. ``strict``: the code must still be the code that ran."""
    out = []
    if not isinstance(rec, dict) or "seal" not in rec or "result" not in rec:
        return ["empty or crashed"]
    if body(rec) != rec["seal"]:
        out.append("contents changed after the run")
    if job is not None and rec.get("job") != job:
        out.append(f"record of another job ({rec.get('job')})")
    if rec.get("status") != "complete":
        out.append("not complete")
    if not rec["result"]:
        out.append("no measurements")
    for r, h in rec.get("reads", {}).items():
        p = art(r)
        if not os.path.exists(p):
            out.append(f"artifact missing: {r}")
        elif file_hash(p) != h:
            out.append(f"artifact changed since the measurement: {r}")
    if strict:
        out += [f"code changed since the measurement: {m}" for m, h in rec.get("code", {}).items() if code_hash(m) != h]
    return out


def get(job):
    return read_json(path(job))


def result(job):
    r = get(job)
    if "result" not in r:
        raise RuntimeError(f"{job}: {r.get('error')}")
    return r["result"]


def done(job, strict=False):
    return os.path.exists(path(job)) and not problems(get(job), job, strict)


def load(prefix=""):
    return {os.path.basename(p)[:-5]: read_json(p) for p in sorted(glob.glob(os.path.join(RUNS, prefix + "*.json")))}


def boot(x, by=None, n=4000, seed=0):
    """Mean of cluster means with 95% interval; clusters (families, lineages) are resampled as wholes, worlds inside them too."""
    x, r = np.asarray(x, float), np.random.default_rng(seed)
    by = np.arange(len(x)) if by is None else np.asarray(by)
    g = [x[by == k] for k in np.unique(by)]
    m = np.array([v.mean() for v in g])
    pick = r.integers(0, len(g), (n, len(g)))
    if len(g) < 3:
        b = np.stack([[r.choice(v, len(v)).mean() for v in g] for _ in range(500)]).mean(1)
    else:
        se = np.array([v.std() / np.sqrt(len(v)) if len(v) > 1 else 0.0 for v in g])
        b = (m[pick] + se[pick] * r.normal(0, 1, pick.shape)).mean(1)
    return [round(float(v), 4) for v in (m.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975))]
