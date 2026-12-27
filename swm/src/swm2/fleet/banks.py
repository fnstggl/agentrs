"""Judging problems for registered tests (R000007/F21, F22). Two banks of their own, one per test, drawn anew from the held tables and kinds of functions; every unit (training seed
or lineage) owns 512 problems that no other unit and no other test ever gets. Nothing is drawn with replacement and only rows that are new count: a judging row that also occurs among
the learning rows of its problem, or earlier among its judging rows, has weight zero in the loss (engine.Targets.new).

The banks share raw tables (not problems) with each other and with ``develop``: the number of tables is finite. Claims are therefore about these tables and kinds of functions."""
from __future__ import annotations

import os

import numpy as np
import torch

from ..investigation import episodes as E
from ..investigation import sources as S
from . import pool as PO

EACH, SETS = 512, 4
UNITS = {"bank_confirm": 64, "bank_lineage": 48, "bank_trial": 16}                           # bank_trial: from the development split, to try the machinery and nothing else
PO.KIND.update({"bank_confirm": dict(split="held", part=1, fams=E.HELD_FAM, count=35840), "bank_lineage": dict(split="held", part=1, fams=E.HELD_FAM, count=26624),
                "bank_trial": dict(split="held", part=0, fams=E.HELD_FAM, count=9216)})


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
        self.units = UNITS[kind]
        self.plan = allot(self.novel, kind, self.units)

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
        print(k, len(d["n"]), d["digest"], "origins", len(d["names"]), "usable", int((d["novel"] >= PO.LEAST).sum()), "needed", UNITS[k] * EACH, "share of judging rows that are new", round(float(d["fresh"].float().mean()), 3), round(time.time() - t), "s", flush=True)
