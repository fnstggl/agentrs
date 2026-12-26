"""Shared helpers for the efficiency program: one thread per process, resumable jobs, cluster bootstrap.

Raw rows stay under /home/user/carc/eff (container only); aggregates go to results/swm3/efficiency.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import functools
import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
RAW = Path("/home/user/carc/eff")
RES = TRACK / "results" / "swm3" / "efficiency"


def key_of(j: dict) -> str:
    return hashlib.sha1(json.dumps(j, sort_keys=True).encode()).hexdigest()[:16]


def _numbered(fn, ij):
    return ij[0], fn(ij[1])


def run_jobs(path: Path, jobs: list, fn, workers: int = 4) -> list:
    """Results are appended to `path` as they arrive and never recomputed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
                done[r["_k"]] = r
            except Exception:
                continue
    todo = [j for j in jobs if key_of(j) not in done]
    if todo:
        t0 = time.time()
        with path.open("a") as f, mp.get_context("fork").Pool(workers) as p:
            for i, r in p.imap_unordered(functools.partial(_numbered, fn), enumerate(todo), chunksize=1):
                j = todo[i]
                r = {**j, **r, "_k": key_of(j)}
                done[r["_k"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()
        print(f"[{path.name}] {len(todo)} new jobs, wall {time.time() - t0:.0f}s", flush=True)
    return [done[key_of(j)] for j in jobs]


def boot(values: dict, cluster: dict, B: int = 10000, seed: int = 0) -> list:
    """Mean of `values` and its 95% interval, resampling clusters (circuits, datasets, sections) with replacement."""
    keys = list(values)
    if not keys:
        return [float("nan")] * 3
    cl = sorted({cluster[k] for k in keys})
    idx = {c: i for i, c in enumerate(cl)}
    s, n = np.zeros(len(cl)), np.zeros(len(cl))
    for k in keys:
        s[idx[cluster[k]]] += values[k]
        n[idx[cluster[k]]] += 1
    r = np.random.default_rng(seed).integers(0, len(cl), (B, len(cl)))
    w = np.zeros((B, len(cl)))
    np.add.at(w, (np.repeat(np.arange(B), len(cl)), r.ravel()), 1)
    m = (w @ s) / np.maximum(w @ n, 1)
    return [round(float(s.sum() / n.sum()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]
