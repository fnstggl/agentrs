"""Judging problems for registered tests (R000007/F21, F22). Two banks of their own, one per test, drawn anew from the held tables and kinds of functions; every unit (training seed
or lineage) owns 480 problems that no other unit and no other test ever gets: 80 for each depth (1, 2, 3 hidden layers) and length (32, 64 steps) of the networks (``GRID``),
so the settings are the same for all units and not a draw that some of them share (R000008/F25). Nothing is drawn with replacement and only rows that are new count: a judging row that also occurs among
the learning rows of its problem, or earlier among its judging rows, has weight zero in the loss (engine.Targets.new).

The banks share raw tables (not problems) with each other and with ``develop``: the number of tables is finite. Claims are therefore about these tables and kinds of functions."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch

from ..investigation import episodes as E
from ..investigation import sources as S
from . import pool as PO

GRID = [(l, t) for l in (1, 2, 3) for t in (32, 64)]
SETS = len(GRID)
EACH = 80 * SETS
UNITS = {"bank_confirm": 64, "bank_lineage": 48, "bank_trial": 16, "bank_second": 64, "bank_weak": 48, "bank_third": 64}                           # bank_trial: from the development split, to try the machinery and nothing else
PO.KIND.update({"bank_confirm": dict(split="held", part=1, fams=E.HELD_FAM, count=35840), "bank_lineage": dict(split="held", part=1, fams=E.HELD_FAM, count=26624),
                "bank_trial": dict(split="held", part=0, fams=E.HELD_FAM, count=9216),
                "bank_second": dict(split="held", part=1, fams=E.HELD_FAM, count=35840),      # the second registered look at researchers
                "bank_third": dict(split="held", part=1, fams=E.HELD_FAM, count=35840),       # the third: researchers that write their own update function
                "bank_weak": dict(split="held", part=1, fams=E.HELD_FAM, count=26624)})       # registered lineages from weak ancestors


def fresh(d):
    """[problems, Q]: judging rows that occur neither among the learning rows nor earlier among the judging rows of their problem."""
    out = np.zeros(d["yq"].shape, bool)
    X, y, Xq, yq, n = (d[k].numpy() for k in ("X", "y", "Xq", "yq", "n"))
    for i in range(len(out)):
        row = lambda A, b: [r.tobytes() for r in np.column_stack([A, b.astype(np.float32)]) + 0.0]
        have = set(row(X[i, :n[i]], y[i, :n[i]]))
        for j, r in enumerate(row(Xq[i], yq[i])):
            if r not in have:
                out[i, j] = True
                have.add(r)
    return out


def full(d):
    """Digest of everything a score can depend on: all tensors with the mask of new rows and the origins, their names, types and shapes, and the names of the origins."""
    h = hashlib.sha256(json.dumps(d["names"]).encode())
    for k in sorted(k for k, v in d.items() if torch.is_tensor(v)):
        h.update(f"{k} {d[k].dtype} {tuple(d[k].shape)}".encode())
        h.update(d[k].numpy().tobytes())
    return h.hexdigest()[:16]


def same(x):
    """Digest of integers in their order (numbers of problems, origins); the readers compute it the same way."""
    return hashlib.sha256(",".join(str(int(i)) for i in np.ravel(x)).encode()).hexdigest()[:16]


def build(kind, procs=5):
    d = PO.build(kind, procs)
    d["fresh"] = torch.as_tensor(fresh(d))
    if not (d["fresh"].sum(1) == d["novel"]).all():
        raise RuntimeError("two counts of new rows differ")
    p = os.path.join(PO.DIR, kind + ".pt")
    torch.save(d, p + ".tmp")
    os.replace(p + ".tmp", p)
    return d


def allot(novel, kind, units):
    """[units, SETS, EACH // SETS] problem numbers, all different."""
    ok = np.flatnonzero(novel >= PO.LEAST)
    if len(ok) < units * EACH:
        raise RuntimeError(f"{kind}: {len(ok)} problems for {units} units of {EACH}")
    return S.rng("bank", kind).permutation(ok)[:units * EACH].reshape(units, SETS, EACH // SETS)


class Bank(PO.Pool):
    """``index`` hands out what belongs to (unit, set) and nothing else."""

    def __init__(self, kind, device="cuda", dtype=torch.float32):
        if kind not in UNITS:
            raise ValueError(kind)
        super().__init__(kind, device, dtype)
        d = torch.load(os.path.join(PO.DIR, kind + ".pt"), map_location="cpu", weights_only=True)
        if "fresh" not in d or not torch.equal(d["fresh"], torch.as_tensor(fresh(d))) or not torch.equal(d["fresh"].sum(1), d["novel"]):
            raise RuntimeError(f"{kind}: the mask of new rows is missing or wrong")
        self.units, self.full = UNITS[kind], full(d)
        self.plan = allot(self.novel, kind, self.units)
        self.about = {"kind": kind, "digest": self.full, "plan": same(self.plan), "origins": same(self.origin[self.plan]), "tables and kinds": len(set(self.origin[self.plan].ravel().tolist())), "units": self.units, "each": EACH, "grid": [list(x) for x in GRID]}

    def index(self, *key, shape, least=0, most=10 ** 9):
        """key = (family, name of the judging, (test, unit), set)"""
        (_, unit), i = key[2], key[3]
        if shape != EACH // SETS:
            raise ValueError(f"a set has {EACH // SETS} problems, not {shape}")
        x = self.plan[unit, i]
        if (self.cpu_n[x] < least).any() or (self.cpu_n[x] > most).any():
            raise ValueError("this family excludes problems of the bank")
        return x


if __name__ == "__main__":
    import sys
    import time
    for k in sys.argv[1:] or UNITS:
        t = time.time()
        d = build(k)
        print(k, len(d["n"]), d["digest"], "origins", len(d["names"]), "full digest", full(d), "usable", int((d["novel"] >= PO.LEAST).sum()), "needed", UNITS[k] * EACH, "share of judging rows that are new", round(float(d["fresh"].float().mean()), 3), round(time.time() - t), "s", flush=True)
