"""Shared helpers for phase 8: stream data, exact rolling L1 states, resumable paired runs, paired statistics.

Everything here is CPU only. Task content, programs and raw rows stay under /home/user/carc/p8 (container only).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import functools
import json
import math
import multiprocessing as mp
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(HERE.parent / "hybrid"))

from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.features import task_features  # noqa: E402
from swm2.ws.learner import Config, WakeSleepLearner  # noqa: E402

WS = Path("/home/user/carc/ws")
P8 = Path("/home/user/carc/p8")
RES = TRACK / "results" / "swm3" / "phase8"
SLEEP = 16


def family(meta: dict) -> str:
    """ANALYSIS ONLY."""
    return "/".join(str(meta.get(x)) for x in ("concept", "layout", "selector", "action"))


class Stream:
    """One L1 experience order: per position the task id, L1's record (analysis) and features (inputs/demos only)."""

    def __init__(self, run: str, S: TaskStore | None = None):
        self.run = run
        self.S = S or TaskStore(alt=False)
        self.rows = [json.loads(l) for l in (WS / run / "stream.jsonl").open()]
        self.tids = [r["tid"] for r in self.rows]
        p = P8 / f"feats_{run}.npy"
        if p.exists():
            self.F = np.load(p)
        else:
            self.F = np.array([task_features(t.demo_in, t.demo_out) for t in map(self.S.task, self.tids)])
            P8.mkdir(parents=True, exist_ok=True)
            np.save(p, self.F)
        self.fam = [family(self.S.meta(t)) for t in self.tids]            # analysis / clustering only
        self.concept = [self.S.meta(t)["concept"] for t in self.tids]     # analysis only

    def practice_task(self, tid: str):
        """The task with its alternative supports. Refuses to run without them: a program would then count as verified
        although nothing but the demonstrations had been checked."""
        if self.S._alt is None or not self.S._alt:
            self.S = TaskStore()
        t = self.S.task(tid, with_alt=True)
        if not t.alt_demos:
            raise RuntimeError("no alternative supports for this task: verification would be empty")
        return t

    def corpus(self, lo: int, hi: int) -> list:
        """[(position, program text)] verified by L1 at positions lo..hi (1-based, inclusive)."""
        return [(r["pos"], r["corpus"]) for r in self.rows[max(0, lo - 1):hi] if r.get("corpus")]


def prefix_scale(F: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """1/sd of observed features; identity with fewer than 2 observations. Constant features get weight 0: they carry
    no information about similarity and would otherwise dominate every distance."""
    if len(F) < 2:
        return np.ones(F.shape[1] if F.ndim == 2 else 0)
    sd = F.std(0)
    return np.where(sd > floor, 1.0 / np.maximum(sd, floor), 0.0)


def load_learner(run: str, E: int) -> WakeSleepLearner:
    if E == 0:
        return WakeSleepLearner(Config(budget=20000, sleep_every=16, seed=0, n_dreams=600, recog_base=True))
    p = WS / run / f"ckpt_E{E}.pkl.gz"
    if not p.exists():
        p = P8 / "roll" / run / f"ckpt_E{E}.pkl.gz"
    return WakeSleepLearner.load(p)


def last_boundary(pos: int) -> int:
    """Largest sleep boundary strictly before a query at `pos` (tasks <= boundary are consolidated)."""
    return ((pos - 1) // SLEEP) * SLEEP


# ------------------------------------------------------------------------------------------------- resumable runs


def key_of(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _numbered(fn, ij):
    return ij[0], fn(ij[1])


def run_jobs(path: Path, jobs: list, fn, workers: int = 4, chunksize: int = 1, init=None) -> list:
    """jobs: list of JSON dicts. Results (dict) are appended to `path` as they arrive and never recomputed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for l in path.open():
            try:
                r = json.loads(l)
                done[r["_k"]] = r
            except Exception:
                continue
    todo = [j for j in jobs if key_of(j) not in done]
    if todo:
        t0 = time.time()
        with path.open("a") as f, mp.get_context("fork").Pool(workers) as p:
            for i, r in p.imap_unordered(functools.partial(_numbered, fn), enumerate(todo), chunksize=chunksize):      # saved as they arrive: a stop loses nothing finished
                j = todo[i]
                r = {**j, **r, "_k": key_of(j)}
                done[r["_k"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
        print(f"[{path.name}] {len(todo)} new jobs, wall {time.time() - t0:.0f}s", flush=True)
    return [done[key_of(j)] for j in jobs]


# ------------------------------------------------------------------------------------------------- paired statistics


def sign_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


def paired(a: dict, b: dict, cluster: dict | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """a, b: unit -> 0/1 (or real). Difference a - b with wins/losses, exact sign test and cluster bootstrap CI."""
    units = sorted(set(a) & set(b))
    d = {u: float(a[u]) - float(b[u]) for u in units}
    w, l = sum(x > 0 for x in d.values()), sum(x < 0 for x in d.values())
    out = {"n": len(units), "a": sum(float(a[u]) for u in units), "b": sum(float(b[u]) for u in units),
           "wins": w, "losses": l, "both": sum(1 for u in units if a[u] and b[u]),
           "diff_mean": sum(d.values()) / max(1, len(units)), "sign_p": round(sign_p(w, l), 4)}
    if cluster is not None and units:
        cl = defaultdict(list)
        for u in units:
            cl[cluster[u]].append(d[u])
        ks = sorted(cl)
        rng = random.Random(seed)
        bs = []
        for _ in range(n_boot):
            s = [cl[ks[rng.randrange(len(ks))]] for _ in ks]
            bs.append(sum(map(sum, s)) / max(1, sum(map(len, s))))
        bs.sort()
        out["ci95"] = [round(bs[int(0.025 * n_boot)], 4), round(bs[int(0.975 * n_boot) - 1], 4)]
        out["clusters"] = len(ks)
    return out


def fmt(p: dict) -> str:
    ci = f" CI [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] pp" if "ci95" in p else ""
    return (f"{p['a']:.0f} vs {p['b']:.0f} of {p['n']}  +{p['wins']}/-{p['losses']}  "
            f"{100 * p['diff_mean']:+.1f} pp{ci}  p={p['sign_p']}")
