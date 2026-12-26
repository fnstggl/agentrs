"""Shared loaders for the adversary analyses (experimenter-only; count-only outputs)."""
from __future__ import annotations
import json, random
from collections import defaultdict
from pathlib import Path

CT = Path("/home/user/carc/runs/analysis/calltable.jsonl")
RUNS = Path("/home/user/carc/runs")
OUT = Path("/home/user/agentrs/swm/results/swm3/gen/adversary")
HAIKU_ARMS = ["A", "B", "B_noR3", "R_exp", "R_gen"]


def rows():
    return [json.loads(x) for x in CT.read_text().splitlines() if x.strip()]


def traces(prefix):
    """All trace records of runs named prefix_r*_p* -> list of (run, rep, rec)."""
    out = []
    for d in sorted(RUNS.iterdir()):
        n = d.name
        if not (n.startswith(prefix + "_r") and (d / "trace.jsonl").exists()):
            continue
        rep = int(n[len(prefix) + 2])
        for x in (d / "trace.jsonl").read_text().splitlines():
            if x.strip():
                out.append((n, rep, json.loads(x)))
    return out


def boot(fam_vals, n=4000, seed=0, stat=None):
    """fam_vals: dict fam -> value (or tuple for stat). Mean over families + 95% percentile bootstrap."""
    keys = sorted(fam_vals)
    rng = random.Random(seed)
    stat = stat or (lambda ks: sum(fam_vals[k] for k in ks) / len(ks))
    est = stat(keys)
    bs = sorted(stat([rng.choice(keys) for _ in keys]) for _ in range(n))
    return est, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def ratio_boot(num, den, n=4000, seed=0):
    """Pooled ratio sum(num)/sum(den) over families, family-clustered bootstrap."""
    keys = sorted(den)
    rng = random.Random(seed)
    f = lambda ks: sum(num[k] for k in ks) / max(1e-9, sum(den[k] for k in ks))
    est = f(keys)
    bs = sorted(f([rng.choice(keys) for _ in keys]) for _ in range(n))
    return est, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def fmt(t, pct=True):
    m = 100 if pct else 1
    return f"{t[0]*m:.2f} [{t[1]*m:.2f}, {t[2]*m:.2f}]"
