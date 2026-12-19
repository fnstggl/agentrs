"""Free adversarial audit of the CGW crossover design (no model calls). Run from anywhere:

    python experiments/swm3/cgw/review/audit.py [--design 0] [--n 60] [--json out.json]

Checks, with the experimenter's TRUE functions as the proxy for what the learner could store:
  A. exact transfer: does any TRAINING family's function (either set) reproduce a test family's 2-demo suite, on the
     exact instances the driver uses (rep 0/1 -> instance seeds 1000/1001), and is its test output right?
  B. functional overlap on each test family's own input distribution (n instances): agreement with every training
     family and every other test family; param family vs its parent.
  C. degeneracy: one primitive a no-op on the generated inputs (composition collapses to one primitive).
  D. difficulty / identifiability: output size, shape change, changed cells; how many hypotheses of a primitive
     grammar (singles + all ordered pairs, all parameters) fit the 2 demos but give a different test output.
  E. retrieval: features()/related() of the unchanged stores, simulated with stream-like training suites.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as stt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "src"))
from worlds import SETS, Family, design, instance  # noqa: E402
from swm2.carc.stores import features, similarity  # noqa: E402

COLS = list(range(1, 10))


def driver_instances(f: Family, rep: int, n_demo: int = 8):
    seed = 1000 + rep
    return instance(f, 10_000 + seed), [instance(f, 20_000 + seed * 100 + k) for k in range(n_demo)]


def stream_suite(f: Family, per: int = 3):
    """What the stream stores for a training family (approx.): 2 bought demos + the confirmed test pair, x per."""
    out = []
    for k in range(per):
        out += [list(instance(f, 20_000 + k * 100 + j)) for j in range(2)] + [list(instance(f, 10_000 + k))]
    return out


def safe(fn, g):
    try:
        y = fn(g)
        return y if (y and y[0] and len(y) <= 30 and len(y[0]) <= 30) else None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------- hypothesis grammar
def param_grid(name: str):
    if name == "gravity" or name == "extend_rays":
        return [{"d": d} for d in ("down", "up", "left", "right")]
    if name == "mirror":
        return [{"axis": a} for a in "hv"]
    if name == "upscale":
        return [{"k": k} for k in (2, 3)]
    if name == "rotate":
        return [{"k": k} for k in (1, 2, 3)]
    if name in ("crop_largest", "keep_largest"):
        return [{}]
    if name == "recolor_by_size":
        return [{"a": a, "b": b} for a in COLS for b in COLS if a != b]
    if name == "swap_colors":
        return [{"a": a, "b": b} for a in COLS for b in COLS if a < b]
    return [{"c": c} for c in COLS]


ALLP = {**SETS["S1"], **SETS["S2"]}
SINGLES = [(n, k) for n in ALLP for k in param_grid(n)]


def hyp_outputs(x):
    """{output_key: set of hypothesis labels} for every single primitive and every ordered pair of distinct
    primitives (any sets) -- deduplicated by intermediate grid."""
    out: dict[str, set] = {}
    mids: dict[str, tuple] = {}
    for n, k in SINGLES:
        y = safe(lambda g: ALLP[n].fn(g, **k), x)
        if y is None:
            continue
        kk = json.dumps(y)
        out.setdefault(kk, set()).add((n, json.dumps(k)))
        mids.setdefault(kk, (y, []))[1].append((n, k))
    for kk, (mid, firsts) in mids.items():
        for n2, k2 in SINGLES:
            labs = {(n1, json.dumps(k1), n2, json.dumps(k2)) for n1, k1 in firsts if n1 != n2}
            if not labs:
                continue
            y = safe(lambda g: ALLP[n2].fn(g, **k2), mid)
            if y is None:
                continue
            out.setdefault(json.dumps(y), set()).update(labs)
    return out


def ambiguity(f: Family, rep: int, n_fit: int = 2):
    """Among grammar hypotheses that fit the first n_fit demos: number of distinct test outputs, and whether any
    gives a test output different from the truth."""
    (tx, ty), demos = driver_instances(f, rep)
    fits = None
    for x, y in demos[:n_fit]:
        hs = hyp_outputs(x).get(json.dumps(y), set())
        fits = hs if fits is None else fits & hs
    # map surviving hypothesis labels back to functions is costly; recompute test outputs via the grammar
    test_out = hyp_outputs(tx)
    outs = {k for k, labs in test_out.items() if labs & fits}
    return {"fit": len(fits), "distinct_test_outputs": len(outs), "truth_among": json.dumps(ty) in outs,
            "ambiguous": len(outs - {json.dumps(ty)}) > 0}


# ------------------------------------------------------------------------------------------- the checks
def no_op(f: Family, x):
    """For each step i: does dropping it leave the output unchanged on x (the step is invisible here)?"""
    y = f.apply(x)
    out = []
    for i in range(len(f.steps)):
        rest = [st for j, st in enumerate(f.steps) if j != i]
        g = Family("tmp", f.set, rest)
        out.append(safe(g.apply, x) == y)
    return out


def fam_str(f: Family) -> str:
    return " -> ".join(f"{n}{k}" for n, k in f.steps)


def stats(x, y):
    same = len(x) == len(y) and len(x[0]) == len(y[0])
    ch = sum(a != b for r1, r2 in zip(x, y) for a, b in zip(r1, r2)) / (len(x) * len(x[0])) if same else None
    return {"same": same, "out_cells": len(y) * len(y[0]), "changed": ch}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--json", default="")
    ap.add_argument("--no-amb", action="store_true")
    ap.add_argument("--v2", action="store_true", help="audit the reviewer's filtered design (design_v2)")
    a = ap.parse_args()
    if a.v2:
        from design_v2 import design_checked
        D = design_checked(a.design)
    else:
        D = design(a.design)
    fams = [f for s in D for f in D[s]]
    train = [f for f in fams if f.kind == "train"]
    test = [f for f in fams if f.kind != "train"]
    byid = {f.fid: f for f in fams}
    rep: dict = {"exact": {}, "overlap": {}, "degenerate": {}, "difficulty": {}, "retrieval": {}, "ambiguity": {}}

    # A. exact transfer on the driver's instances
    print("== A. exact transfer (training TRUE function reproduces the 2-demo suite) ==")
    for f in test:
        hits = []
        for r in (0, 1):
            (tx, ty), demos = driver_instances(f, r)
            for t in train:
                if all(safe(t.apply, x) == y for x, y in demos[:2]):
                    run = sum(1 for _ in itertools.takewhile(lambda p: safe(t.apply, p[0]) == p[1], demos))
                    hits.append({"rep": r, "train": t.fid, "test_right": safe(t.apply, tx) == ty, "demos_fit": run})
        rep["exact"][f.fid] = hits
        if hits:
            print(f"  {f.fid} ({f.kind}, {fam_str(f)}):", hits)

    # B. functional overlap on the test family's own distribution
    print("== B. functional overlap (share of the test family's instances where another family's function agrees) ==")
    for f in test:
        pairs = [instance(f, 50_000 + s) for s in range(a.n)]
        row = {}
        for g in fams:
            if g.fid == f.fid:
                continue
            agree = sum(safe(g.apply, x) == y for x, y in pairs) / a.n
            if agree > 0:
                row[g.fid] = round(agree, 2)
        rep["overlap"][f.fid] = row
        big = {k: v for k, v in row.items() if v >= 0.1}
        if big:
            print(f"  {f.fid} ({f.kind}):", big)

    # C. degeneracy (all families)
    print("== C. degeneracy: share of instances where step i is invisible (dropping it changes nothing) ==")
    for f in fams:
        xs = [instance(f, 50_000 + s)[0] for s in range(a.n)]
        cnt = [0] * len(f.steps)
        for x in xs:
            for i, v in enumerate(no_op(f, x)):
                cnt[i] += v
        d = {"noop": [round(c / a.n, 2) for c in cnt]}
        if f.kind == "param":
            par = byid[f.meta["of"]]
            d["eq_parent"] = round(sum(safe(par.apply, x) == f.apply(x) for x in xs) / a.n, 2)
            d["changed_steps"] = [i for i, (p, q) in enumerate(zip(f.params, par.params)) if p != q]
        rep["degenerate"][f.fid] = d
        if max(d["noop"]) >= 0.3 or d.get("eq_parent", 0) >= 0.1:
            print(f"  {f.fid} ({f.kind}, {fam_str(f)}):", d)

    # D. difficulty
    print("== D. difficulty summary per set x kind (driver test pairs, reps 0/1) ==")
    for f in test:
        ss = [stats(*driver_instances(f, r)[0]) for r in (0, 1)]
        rep["difficulty"][f.fid] = {"same_shape": sum(s["same"] for s in ss) / 2,
                                    "out_cells": stt.mean(s["out_cells"] for s in ss),
                                    "changed": stt.mean([s["changed"] for s in ss if s["changed"] is not None] or [0])}
    for s in ("S1", "S2"):
        for kind in ("comp", "param"):
            rows = [rep["difficulty"][f.fid] for f in test if f.set == s and f.kind == kind]
            print(f"  {s} {kind}: same_shape {stt.mean(r['same_shape'] for r in rows):.2f}  "
                  f"out_cells {stt.mean(r['out_cells'] for r in rows):.0f}  "
                  f"changed(same-shape) {stt.mean(r['changed'] for r in rows):.2f}")

    # E. retrieval
    print("== E. related(): what each arm's prompt shows (assuming every training family stored) ==")
    tfeat = {t.fid: features(stream_suite(t)) for t in train}
    shared = lambda f, t: len(set(f.names) & set(t.names))  # noqa: E731
    for f in test:
        out = {}
        for r in (0, 1):
            _, demos = driver_instances(f, r)
            fe = features([list(p) for p in demos[:2]])
            for arm in ("S1", "S2"):
                c = sorted(((similarity(fe, tfeat[t.fid]), t.fid) for t in train if t.set == arm), key=lambda z: -z[0])
                shown = [(fid, round(sv, 2), shared(f, byid[fid])) for sv, fid in c[:2] if sv >= 0.5]
                out[f"r{r}_{arm}"] = shown
        rep["retrieval"][f.fid] = out
    for s in ("S1", "S2"):
        other = "S2" if s == "S1" else "S1"
        n_m = [len(rep["retrieval"][f.fid][f"r{r}_{s}"]) for f in test if f.set == s for r in (0, 1)]
        n_u = [len(rep["retrieval"][f.fid][f"r{r}_{other}"]) for f in test if f.set == s for r in (0, 1)]
        sh_m = [z[2] for f in test if f.set == s for r in (0, 1) for z in rep["retrieval"][f.fid][f"r{r}_{s}"]]
        par = [any(z[0] == f.meta.get("of") for z in rep["retrieval"][f.fid][f"r{r}_{s}"])
               for f in test if f.set == s and f.kind == "param" for r in (0, 1)]
        print(f"  {s} test families: programs shown matched {stt.mean(n_m):.2f} vs unmatched {stt.mean(n_u):.2f} "
              f"per first message; matched-shown sharing >=1 primitive {sum(1 for v in sh_m if v)}/{len(sh_m)}; "
              f"param parent retrieved {sum(par)}/{len(par)}")

    # D2. ambiguity (grammar)
    if not a.no_amb:
        print("== D2. identifiability from 2 demos (grammar: all singles + ordered pairs, all parameters) ==")
        for f in test:
            rep["ambiguity"][f.fid] = [ambiguity(f, r) for r in (0, 1)]
        for s in ("S1", "S2"):
            for kind in ("comp", "param"):
                rows = [z for f in test if f.set == s and f.kind == kind for z in rep["ambiguity"][f.fid]]
                print(f"  {s} {kind}: ambiguous at 2 demos {sum(z['ambiguous'] for z in rows)}/{len(rows)}; "
                      f"median distinct test outputs {stt.median(z['distinct_test_outputs'] for z in rows)}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
