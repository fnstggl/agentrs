"""hypothesis_prior: learner-visible features of every CONSISTENT logged proposal (experimenter-only measurement).

For every row of calltable.jsonl with consistent_avail (the program reproduces the examples available at call time)
the program is re-extracted from the run's calls.jsonl (same block logic as transfer/calltable.py) and re-run in the
sandbox on: the call-time example inputs, the test input, their 7 non-identity D4 images and 2 colour permutations
(0 kept). Features use ONLY what a learner sees (examples available at call time, the test input, the program and the
other proposals of the same instance); the true test output is used only for the label (correct_avail, already in
the calltable). Output rows are keyed by run/step/order and stay on the container disk ($CARC_WORK/analysis).

    features.py [--workers 2]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, "/home/user/agentrs/swm/experiments/swm3/transfer")
sys.path.insert(0, "/home/user/agentrs/swm/src")
import common  # noqa: E402,F401

WORK = Path(os.environ["CARC_WORK"])
OUT = WORK / "analysis" / "hp_features.jsonl"


# ---------------------------------------------------------------- grid transforms
def rot(g):
    return [list(r) for r in zip(*g[::-1])]


def flip(g):
    return [r[::-1] for r in g]


def d4(g):
    """7 non-identity D4 images, each with its own function (for g(P(x)))."""
    fs = [lambda x: rot(x), lambda x: rot(rot(x)), lambda x: rot(rot(rot(x))), lambda x: flip(x),
          lambda x: flip(rot(x)), lambda x: flip(rot(rot(x))), lambda x: flip(rot(rot(rot(x))))]
    return fs


PERMS = []
_rng = random.Random(7)
for _ in range(2):
    p = list(range(1, 10))
    _rng.shuffle(p)
    PERMS.append([0] + p)


def cperm(g, p):
    return [[p[c] for c in r] for r in g]


def shp(g):
    return (len(g), len(g[0])) if g else (0, 0)


def colours(g):
    return {c for r in g for c in r}


# ---------------------------------------------------------------- static features beyond the calltable
def ast_facts(prog: str, ex, tin) -> dict:
    out = {"cmp_const": 0, "dim_literals": 0, "grid_literal": 0, "colour_literals": 0, "returns_const": 0}
    try:
        tree = ast.parse(prog)
    except SyntaxError:
        return out
    ex_dims = set()
    for x, y in ex:
        ex_dims |= set(shp(x)) | set(shp(y))
    test_dims = set(shp(tin))
    for n in ast.walk(tree):
        if isinstance(n, ast.Compare):
            for c in [n.left, *n.comparators]:
                if isinstance(c, ast.Constant) and isinstance(c.value, int) and not isinstance(c.value, bool) \
                        and abs(c.value) > 2:
                    out["cmp_const"] += 1
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            if n.value > 2 and n.value in ex_dims and n.value not in test_dims:
                out["dim_literals"] += 1
            if 1 <= n.value <= 9:
                out["colour_literals"] += 1
        if isinstance(n, (ast.List, ast.Tuple)):
            ints = [e for e in n.elts if isinstance(e, ast.Constant) and isinstance(e.value, int)]
            if len(n.elts) >= 3 and all(isinstance(e, (ast.List, ast.Tuple)) for e in n.elts):
                inner = sum(1 for e in n.elts for z in e.elts if isinstance(z, ast.Constant))
                out["grid_literal"] = max(out["grid_literal"], inner)
            elif len(ints) >= 4:
                out["grid_literal"] = max(out["grid_literal"], len(ints))
    return out


# ---------------------------------------------------------------- behaviour features
def shape_relations(pairs):
    rel = set()
    if all(shp(x) == shp(y) for x, y in pairs):
        rel.add("same")
    if len({shp(y) for _, y in pairs}) == 1:
        rel.add("const")
    if all(shp(y) == shp(x)[::-1] for x, y in pairs) and not all(shp(x) == shp(y) for x, y in pairs):
        rel.add("transpose")
    fr = {(shp(y)[0] / shp(x)[0], shp(y)[1] / shp(x)[1]) for x, y in pairs}
    if len(fr) == 1 and "same" not in rel:
        rel.add("scale")
    return rel, fr


def obeys(rel, fr, pairs, x, y):
    ok = set()
    if "same" in rel and shp(x) == shp(y):
        ok.add("same")
    if "const" in rel and shp(y) == shp(pairs[0][1]):
        ok.add("const")
    if "transpose" in rel and shp(y) == shp(x)[::-1]:
        ok.add("transpose")
    if "scale" in rel:
        f = next(iter(fr))
        if abs(shp(y)[0] - f[0] * shp(x)[0]) < 1e-9 and abs(shp(y)[1] - f[1] * shp(x)[1]) < 1e-9:
            ok.add("scale")
    return ok


def change_frac(x, y):
    if shp(x) != shp(y):
        return None
    n = sum(1 for a, b in zip(x, y) for u, v in zip(a, b) if u != v)
    return n / (shp(x)[0] * shp(x)[1])


def behaviour(ex, tin, tout):
    f = {}
    rel, fr = shape_relations(ex)
    f["shape_rel_any"] = int(bool(rel))
    f["shape_rel_violated"] = int(bool(rel) and not obeys(rel, fr, ex, tin, tout))
    seen = set(colours(tin))
    for x, y in ex:
        seen |= colours(x) | colours(y)
    f["novel_colour"] = int(bool(colours(tout) - seen))
    sub_ex = all(colours(y) <= colours(x) for x, y in ex)
    f["palette_rel_violated"] = int(sub_ex and not colours(tout) <= colours(tin))
    ncol_ex = [len(colours(y)) for _, y in ex]
    f["ncol_out_outside"] = int(not (min(ncol_ex) <= len(colours(tout)) <= max(ncol_ex)))
    cf = [change_frac(x, y) for x, y in ex]
    ct = change_frac(tin, tout)
    if all(c is not None for c in cf) and ct is not None:
        m = sum(cf) / len(cf)
        f["change_dev"] = abs(ct - m)
        f["change_rel_dev"] = abs(ct - m) / (max(cf) - min(cf) + 0.02)
        f["identity_on_test"] = int(ct == 0 and min(cf) > 0)
    else:
        f["change_dev"] = 0.0
        f["change_rel_dev"] = 0.0
        f["identity_on_test"] = 0
    f["uniform_test"] = int(len(colours(tout)) == 1 and all(len(colours(y)) > 1 for _, y in ex))
    sz_ex = [shp(y)[0] * shp(y)[1] / (shp(x)[0] * shp(x)[1]) for x, y in ex]
    sz_t = shp(tout)[0] * shp(tout)[1] / (shp(tin)[0] * shp(tin)[1])
    f["size_ratio_outside"] = int(not (min(sz_ex) - 1e-9 <= sz_t <= max(sz_ex) + 1e-9))
    return f


def one_instance(args):
    from swm2.carc.sandbox import run_programs
    items, ex, tin = args          # items: [(row_id, source)]
    inputs = [x for x, _ in ex] + [tin]
    grids = list(inputs)
    tf = d4(None)
    for g in inputs:
        for t in tf:
            grids.append(t(g))
    for p in PERMS:
        for g in inputs:
            grids.append(cperm(g, p))
    out = {}
    for rid, src in items:
        res = run_programs([src], grids, wall_s=min(240.0, 6 + 4.0 * (len(grids) + 1)))[0]
        k = len(inputs)
        base = res[:k]
        d = {"run_ok": all(e is None for _, e in base)}
        if not d["run_ok"]:
            out[rid] = d
            continue
        n_in = len(inputs)
        eq_ex, eq_te, errs = [], [], 0
        for ti, t in enumerate(tf):
            ok_ex = True
            for gi in range(n_in):
                got, e = res[n_in + gi * len(tf) + ti]
                if e is not None:
                    errs += 1
                want = t(base[gi][0])
                same = e is None and got == want
                if gi < n_in - 1:
                    ok_ex = ok_ex and same
                else:
                    te = same
            eq_ex.append(ok_ex)
            eq_te.append(te)
        off = n_in + n_in * len(tf)
        ceq_ex, ceq_te = [], []
        for pi, p in enumerate(PERMS):
            ok_ex = True
            for gi in range(n_in):
                got, e = res[off + pi * n_in + gi]
                if e is not None:
                    errs += 1
                same = e is None and got == cperm(base[gi][0], p)
                if gi < n_in - 1:
                    ok_ex = ok_ex and same
                else:
                    te = same
            ceq_ex.append(ok_ex)
            ceq_te.append(te)
        d.update(n_eq_ex=sum(eq_ex), n_eq_test=sum(eq_te),
                 eq_break=sum(1 for a, b in zip(eq_ex, eq_te) if a and not b),
                 eq_gain=sum(1 for a, b in zip(eq_ex, eq_te) if b and not a),
                 ceq_ex=sum(ceq_ex), ceq_test=sum(ceq_te),
                 ceq_break=sum(1 for a, b in zip(ceq_ex, ceq_te) if a and not b),
                 err_frac_tf=errs / (len(grids) - n_in))
        d.update(behaviour(ex, tin, base[-1][0]))
        out[rid] = d
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    from frozen_eval import selection
    from proposals import instance_data
    from swm2.carc.learner import extract_program
    from swm2.carc.stores import CarcStores
    order = {t: i for i, t in enumerate(selection("D24"))}
    raw = instance_data("D24")
    lib_b = CarcStores(json.loads((WORK / "f200r_ours" / "final-state.json").read_text())["stores"]).lib_source()
    lib = {"B": lib_b, "B_noR3": lib_b, "B_esc": lib_b}
    ARMS = {"tA": "A", "tB": "B", "tBnr": "B_noR3", "tRexp": "R_exp", "tRgen": "R_gen", "tAx": "A_esc", "tBx": "B_esc"}
    rows = [json.loads(x) for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines()]
    want = {(r["run"], r["step"], r["order"]): r for r in rows if r["consistent_avail"]}
    jobs = []
    runs = sorted({r["run"] for r in rows})
    for run in runs:
        d = WORK / run
        recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
        tagged = all("step" in (c.get("ctx") or {}) for c in calls)
        blocks: dict[int, list] = {}
        if tagged:
            for c in calls:
                blocks.setdefault(c["ctx"]["step"], []).append(c)
        else:
            i = 0
            for st in sorted(recs):
                r = recs[st]["resources"]
                n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
                blocks[st], i = calls[i:i + n], i + n
        arm = ARMS[re.match(r"(t[A-Za-z]+)_r\d", run).group(1)]
        for st, rec in recs.items():
            pairs, tin, _tout = raw[rec["task_id"]]
            items = {}
            na_of = {}
            for k, c in enumerate(blocks.get(st, [])):
                r = want.get((run, st, k))
                if r is None:
                    continue
                prog = extract_program(c.get("reply") or "")
                src = (lib.get(arm, "") + "\n\n" + prog) if lib.get(arm) else prog
                na = min(r["n_avail"], r["n_pos"])
                na_of.setdefault(na, []).append((f"{run}|{st}|{k}", src, prog))
            for na, its in na_of.items():
                jobs.append(([(rid, src) for rid, src, _ in its], [tuple(pq) for pq in pairs[:na]], tin,
                             {rid: prog for rid, _, prog in its}))
    print(len(jobs), "jobs", sum(len(j[0]) for j in jobs), "programs", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for (items, exs, tin, progs), out in zip(jobs, ex.map(one_instance, [(j[0], j[1], j[2]) for j in jobs])):
            for rid, d in out.items():
                # the AST facts must be read from the model's program, not the helper library prefix
                if d.get("run_ok"):
                    d.update(ast_facts(progs[rid], exs, tin))
                d["prog_hash"] = hashlib.sha1(progs[rid].encode()).hexdigest()[:10]
                res[rid] = d
    with OUT.open("w") as f:
        for rid, d in res.items():
            run, st, k = rid.split("|")
            f.write(json.dumps({"run": run, "step": int(st), "order": int(k), **d}) + "\n")
    print(len(res), "->", OUT)


if __name__ == "__main__":
    main()
