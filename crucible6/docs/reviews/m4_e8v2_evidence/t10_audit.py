"""R2 pre-registration review of E8/v2: how much of T10 actually tests *conditional* soundness, and does T10 catch
an injected kernel unsoundness? Run against c6/h 338956850 (PYTHONPATH = its crucible6/src), pilot seeds only
(T1 pilot range 9,991,000 + i and the pilot F0 seed 9,999,000; never the evaluation seeds).

For every T10 theorem built exactly as proc_e8._t10 / _t10_cuts build them (same Draws order):
  * uses_hyp: the proof cites one of its hypotheses;
  * stmt_valid_alone: the statement is valid in the oracle WITHOUT its hypotheses (then the local-rule check
    "hyps => stmt" cannot fail, whatever the kernel did with the hypotheses);
  * meaningful_conditional = uses_hyp and not stmt_valid_alone.
Power: the same F0 walks under an injected kernel defect (kernel.step with the $e unification check or the $f
typecode check removed, all caps kept); theorems longer than 300 symbols are skipped there (oracle_hang.py).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp

from crucible6.formal import e8cases, f0, gen, kernel, mmdiff
from crucible6.formal.logic import Grammar
from crucible6.formal.provers import Saturation
from crucible6.formal.rand import PH_WALK, STREAM_FORMAL, Draws, hash4


def classify(t, holds, holds_alone):
    uses = any(x.startswith("h.") for x in t.proof)
    alone = holds_alone(t)
    return {"uses_hyp": uses, "stmt_valid_alone": alone, "meaningful": uses and not alone, "conditional": bool(t.ehyps)}


def summarize(rows):
    return {"n": len(rows), "conditional": sum(r["conditional"] for r in rows),
            "uses_hyp": sum(r["uses_hyp"] for r in rows), "stmt_valid_alone": sum(r["stmt_valid_alone"] for r in rows),
            "meaningful_conditional": sum(r["meaningful"] for r in rows)}


def fg_unit(seed, walks=40):
    G = gen.foundation(seed)
    fd, g = G.foundation, Grammar(G.foundation)

    def holds(t):
        return gen.model_rule_holds(g, G.model, t.stmt, t.ehyps)

    def alone(t):
        return gen.model_rule_holds(g, G.model, t.stmt, ())
    sat = Saturation(fd, 200)
    refs, reg, cites = mmdiff.t1_theorems(fd, seed, sat, 8, 4, 200)
    thms = [((), t) for t in refs] + [(reg.entries, t) for t in cites]
    dw = Draws(hash4(seed, PH_WALK, STREAM_FORMAL, 0), PH_WALK)
    w_rows, c_rows = [], []
    for _w in range(walks):
        hyps = e8cases.random_hyps(g, dw, dw.below(3))
        t = e8cases.walk_theorem(fd, (), hyps, dw)
        if t is not None:
            w_rows.append(classify(t, holds, alone))
    for entries, t in thms:
        c = e8cases.hypothesize(fd, entries, t, dw)
        if c is not None:
            c_rows.append(classify(c, holds, alone))
    return {"seed": seed, "walks": summarize(w_rows), "cuts": summarize(c_rows)}


def faulty_step(skip: str):
    """kernel.step with exactly one check removed (skip = 'typecode' or 'unification'); every cap is kept."""
    K = kernel

    def step(fd, st, stack, dvset, budget, steps, pos=0):
        vi = fd.var_index
        if st[0] == "h":
            cost = 1 + len(st[1])
            if steps + cost > budget.steps:
                return K._unknown("steps", f"@{pos}", steps)
            stack.append(st[1])
        else:
            fr = st[1]
            nf = len(fr.floats)
            base = len(stack) - nf - len(fr.ehyps)
            if base < 0:
                return K._reject("stack_underflow", "", steps)
            sub = {}
            for j, (tc, v) in enumerate(fr.floats):
                entry = stack[base + j]
                if skip != "typecode" and entry[0] != tc:
                    return K._reject("typecode", "", steps)
                sub[v] = entry[1:]
            for j, h in enumerate(fr.ehyps):
                if skip != "unification" and K._subst(h, sub) != stack[base + nf + j]:
                    return K._reject("unification", "", steps)
            for (x, y) in fr.dv:
                for a in {s for s in sub[x] if s in vi}:
                    for b in {s for s in sub[y] if s in vi}:
                        if a == b or ((a, b) if vi[a] < vi[b] else (b, a)) not in dvset:
                            return K._reject("dv_violation", "", steps)
            n_out = sum(len(sub[s]) if s in sub else 1 for s in fr.stmt)
            if n_out > budget.expr_len:
                return K._unknown("expr_len", "", steps)
            cost = 1 + n_out
            if steps + cost > budget.steps:
                return K._unknown("steps", "", steps)
            del stack[base:]
            stack.append(K._subst(fr.stmt, sub))
        if len(stack) > budget.stack_depth:
            return K._unknown("stack_depth", "", steps + cost)
        return steps + cost
    return step


def f0_unit(f0_seed=9_999_000, walks=400, fault=None, oracle_cap=None):
    """F0 walks as in proc_e8._t10. fault: None, 'unification' or 'typecode' (kernel.step with that check removed;
    verify uses the same step, as a real kernel defect would). oracle_cap: skip (and count) theorems longer than
    this many symbols, whose oracle parse is slow (see oracle_hang.py)."""
    fd = f0.load_f0()
    g = Grammar(fd)
    models = f0.f0_models_strong()

    def holds(t):
        return f0.f0_rule_holds(t.stmt, t.ehyps, models)

    def alone(t):
        return f0.f0_rule_holds(t.stmt, (), models)
    real = kernel.step
    if fault is not None:
        kernel.step = faulty_step(fault)
    try:
        dw = Draws(f0_seed, PH_WALK)
        rows, bad, long_ = [], 0, 0
        for _w in range(walks):
            hyps = e8cases.random_hyps(g, dw, dw.below(3))
            t = e8cases.walk_theorem(fd, (), hyps, dw)
            if t is None:
                continue
            if oracle_cap is not None and len(t.stmt) + sum(len(h) for h in t.ehyps) > oracle_cap:
                long_ += 1
                continue
            rows.append(classify(t, holds, alone))
            bad += not holds(t)
        return {"fault": fault, "walks": summarize(rows), "t10_semantic_failures": bad,
                "skipped_longer_than_cap": long_, "oracle_cap": oracle_cap}
    finally:
        kernel.step = real


def _job(args):
    import time
    kind, x = args
    t0 = time.time()
    r = fg_unit(x) if kind == "fg" else f0_unit(9_999_000, 400, x, None if x is None else 300)
    r["seconds"] = round(time.time() - t0, 1)
    return kind, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fg", type=int, default=16)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [("f0", None), ("f0", "unification"), ("f0", "typecode")] + \
        [("fg", 9_991_000 + i) for i in range(a.n_fg)]
    fg, f0r, power = [], None, []
    with mp.Pool(a.procs) as pool:
        for kind, r in pool.imap_unordered(_job, jobs):
            print(kind, r.get("seed", r.get("fault")), r["seconds"], "s", flush=True)
            if kind == "fg":
                fg.append(r)
            elif r["fault"] is None:
                f0r = r
            else:
                power.append(r)
    fg.sort(key=lambda r: r["seed"])

    def tot(part):
        keys = fg[0][part].keys()
        return {k: sum(r[part][k] for r in fg) for k in keys}
    out = {"fg_walks": tot("walks"), "fg_cuts": tot("cuts"), "f0": f0r, "power": power, "per_foundation": fg}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print(json.dumps({k: out[k] for k in ("fg_walks", "fg_cuts", "f0", "power")}, indent=1))


if __name__ == "__main__":
    main()
