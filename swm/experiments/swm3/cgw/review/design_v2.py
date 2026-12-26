"""Reviewer's proposed fix for the CGW design: the SAME construction as ``worlds.design`` (same rng seed string, same
candidate order, same parameter draws up to the first newly rejected candidate), plus four admissibility filters that
close the spurious-transfer and degeneracy paths found by ``review/audit.py``. worlds.py is not modified.

    from design_v2 import design_checked
    D = design_checked(0)            # drop-in for worlds.design(0) in run_cgw.py

Filters (n instances of the candidate's own input distribution, seeds 50_000+s, never the driver's seeds):
  F1 visibility   every step changes the output (dropping it changes the output) on >= 1 - MAX_NOOP of instances
                  -> no composition that collapses to fewer primitives (e.g. extend_rays after upscale, gravity /
                  rotate(2) / extend_rays after crop_largest of a solid block, swap_colors before recolor_by_size);
  F2 novelty      a comp/param family agrees with NO training family of its set on more than MAX_AGREE of its
                  instances, and no training family reproduces its 2-demo suite on the driver's instances
                  (reps 0..R-1) -> exact transfer cannot fire, as P2 assumes;
  F3 distinctness training families are pairwise distinct, test families pairwise distinct (no duplicate units);
  F4 param        a param family's outputs never equal its parent's (the new parameter is visible).
A cross-set check (no S2 family reproduces an S1 test family and vice versa) runs after both sets are built.
"""
from __future__ import annotations

import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worlds import SETS, Family, instance, well_posed  # noqa: E402

MAX_NOOP = 0.35         # 0.25 leaves only 4 admissible S2 comp triples at seed 0; 0.35 fills the design
MAX_AGREE = 0.05
N_CHECK = 40
REPS = (0, 1)


def _safe(f: Family, g):
    try:
        return f.apply(g)
    except Exception:  # noqa: BLE001
        return None


def _pairs(f: Family, n: int = N_CHECK):
    return [instance(f, 50_000 + s) for s in range(n)]


def noop_rates(f: Family, pairs) -> list[float]:
    out = []
    for i in range(len(f.steps)):
        g = Family("tmp", f.set, [st for j, st in enumerate(f.steps) if j != i])
        out.append(sum(_safe(g, x) == y for x, y in pairs) / len(pairs))
    return out


def agreement(f_pairs, g: Family) -> float:
    return sum(_safe(g, x) == y for x, y in f_pairs) / len(f_pairs)


def driver_suite_hit(f: Family, g: Family) -> bool:
    """Does g reproduce f's first two demos on any driver replicate (what ensemble._try_transfer checks)?"""
    for r in REPS:
        seed = 1000 + r
        demos = [instance(f, 20_000 + seed * 100 + k) for k in range(2)]
        if all(_safe(g, x) == y for x, y in demos):
            return True
    return False


def driver_seeds(f: Family) -> list[int]:
    if f.kind == "train":
        return [10_000 + k for k in range(3)] + [20_000 + k * 100 + j for k in range(3) for j in range(8)]
    return [11_000 + r for r in REPS] + [20_000 + (1000 + r) * 100 + k for r in REPS for k in range(8)]


def admissible(f: Family, fams: list[Family], why: list) -> bool:
    try:                                                         # F0: every seed the driver will draw exists
        for sd in driver_seeds(f):
            instance(f, sd)
        pairs = _pairs(f)
    except RuntimeError:
        why.append((f.kind, f.names, "F0 no valid instance at a driver/check seed"))
        return False
    nr = noop_rates(f, pairs)
    if max(nr) > MAX_NOOP:
        why.append((f.kind, f.names, f"F1 step {nr.index(max(nr))} invisible on {max(nr):.2f}"))
        return False
    same_kind = [g for g in fams if (g.kind == "train") == (f.kind == "train")]
    for g in same_kind:                                          # F3 (both directions: agreement is asymmetric)
        if agreement(pairs, g) > MAX_AGREE or agreement(_pairs(g), f) > MAX_AGREE:
            why.append((f.kind, f.names, f"F3 duplicates {g.fid}"))
            return False
    if f.kind != "train":
        for g in (g for g in fams if g.kind == "train"):        # F2
            if agreement(pairs, g) > MAX_AGREE or driver_suite_hit(f, g):
                why.append((f.kind, f.names, f"F2 reproduced by {g.fid}"))
                return False
    if f.kind == "param":                                        # F4
        par = next(g for g in fams if g.fid == f.meta["of"])
        if agreement(pairs, par) > 0:
            why.append((f.kind, f.names, "F4 equals parent"))
            return False
    return True


def design_checked(seed: int = 0, n_train: int = 10, n_comp: int = 8, n_param: int = 4, depth: int = 3,
                   why: list | None = None) -> dict[str, list[Family]]:
    why = [] if why is None else why
    rng = random.Random(f"cgw-design-{seed}-d{depth}")
    out: dict[str, list[Family]] = {}
    for sname, S in SETS.items():
        combos = list(itertools.permutations(S, depth))
        rng.shuffle(combos)
        fams, used = [], set()

        def mk(names, kind, meta=None):
            return Family(f"{sname}-{kind[0]}{len(fams)}", sname, [(n, S[n].params(rng)) for n in names], kind,
                          meta or {})
        for names in combos:
            if sum(1 for f in fams if f.kind == "train") >= n_train:
                break
            f = mk(names, "train")
            if well_posed(f) and admissible(f, fams, why):
                fams.append(f)
                used.add(names)
        for names in combos:
            if sum(1 for f in fams if f.kind == "comp") >= n_comp:
                break
            if names in used:
                continue
            f = mk(names, "comp")
            if well_posed(f) and admissible(f, fams, why):
                fams.append(f)
        for t in [f for f in fams if f.kind == "train"]:
            if sum(1 for f in fams if f.kind == "param") >= n_param:
                break
            for _ in range(30):
                f = mk(t.names, "param", {"of": t.fid})
                if f.params != t.params and any(f.params) and well_posed(f) and admissible(f, fams, why):
                    fams.append(f)
                    break
        out[sname] = fams
    # cross-set check: the unmatched stream must not hold a function that reproduces a test family
    for s, o in (("S1", "S2"), ("S2", "S1")):
        for f in (f for f in out[s] if f.kind != "train"):
            for g in (g for g in out[o] if g.kind == "train"):
                assert not driver_suite_hit(f, g) and agreement(_pairs(f), g) <= MAX_AGREE, (f.fid, g.fid)
    for s in out:
        k = {kind: sum(1 for f in out[s] if f.kind == kind) for kind in ("train", "comp", "param")}
        if k != {"train": n_train, "comp": n_comp, "param": n_param}:
            print(f"WARNING {s}: {k}", file=sys.stderr)
    return out


if __name__ == "__main__":
    why: list = []
    D = design_checked(int(sys.argv[1]) if len(sys.argv) > 1 else 0, why=why)
    for s, fs in D.items():
        for f in fs:
            print(f.fid, f.kind, " -> ".join(f"{n}{k}" for n, k in f.steps), f.meta)
    print(f"rejected {len(why)} candidates:")
    from collections import Counter
    print(" ", Counter((k, r.split()[0]) for k, _, r in why))
    for k, n, r in why:
        print(" ", k, n, r)
