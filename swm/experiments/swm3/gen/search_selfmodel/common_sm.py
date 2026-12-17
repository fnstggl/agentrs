"""Shared loading and family-clustered bootstrap for the search_selfmodel analyses (numbers only)."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

WORK = Path("/home/user/carc/runs")
HAIKU = ("A", "B", "B_noR3", "R_exp", "R_gen")


def load(arms=HAIKU):
    P = [json.loads(x) for x in (WORK / "analysis" / "proposal_tree.jsonl").read_text().splitlines()]
    P = [p for p in P if p["arm"] in arms]
    for p in P:
        n = p["n_held"]
        pe = p["pair_exact"]
        p["cons_held"] = bool(n) and all(pe[:n])
        p["good_held"] = p["cons_held"] and p["right_output"]          # what can be submitted and is right
        p["cons3"] = all(pe[:3])
        p["good3"] = p["cons3"] and p["right_output"]
    return P


def fam_boot(fams, stat, B=2000, seed=0):
    """stat(list_of_families) -> float; percentile interval over families resampled with replacement."""
    rng = random.Random(seed)
    fams = list(fams)
    vals = []
    for _ in range(B):
        s = [fams[rng.randrange(len(fams))] for _ in fams]
        v = stat(s)
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return (None, None)
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1])


def group(P, key):
    g = defaultdict(list)
    for p in P:
        g[key(p)].append(p)
    return g
