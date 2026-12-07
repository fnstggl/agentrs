"""R2 review of the E8/v2 evidence run: power of the registered criteria against injected kernel defects.

Each defect is installed in the worker process (the kernel module's `step` / `verify` replaced), then the runner's
own units (proc_e8.f0_t1_unit, t1_unit, t6_unit, t9_unit) run on PILOT seeds at full per-unit counts with the
external tools. The per-criterion failure counters show which criteria would fail the evidence run.
Defects (each a faithful copy of kernel.step with one check removed or one rule altered; all caps kept):
  none            control
  no_unification  $e hypotheses not compared
  no_typecode     $f typecodes not compared
  no_dv           $d conditions not checked
  len_only_unif   $e hypotheses compared by length only (the kernel's precheck without the content check)
  subst_first     substitution replaces only the first occurrence of each variable (wrong conclusions)
  final_any       verify: REJECT final_stack becomes ACCEPT (as in H's checker-power test)
PYTHONPATH must point at the run's commit.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

DEFECTS = ("none", "no_unification", "no_typecode", "no_dv", "len_only_unif", "subst_first", "final_any")


def install(defect):
    from crucible6.formal import kernel as K
    if defect == "none":
        return
    if defect == "final_any":
        real = K.verify

        def verify(fd, registry, thm, budget=K.Budget()):
            v = real(fd, registry, thm, budget)
            if v.status == "REJECT" and v.reason == "final_stack":
                return K.Verdict("ACCEPT", "", "", v.steps, (), bool(getattr(thm, "ehyps", ())))
            return v
        K.verify = verify
        return
    if defect == "subst_first":
        def _subst(expr, sub):
            seen, out = set(), []
            for s in expr:
                if s in sub and s not in seen:
                    seen.add(s)
                    out.extend(sub[s])
                else:
                    out.append(s)
            return tuple(out)
        K._subst = _subst
        return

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
                return K._reject("stack_underflow", f"{fr.label}@{pos}", steps)
            sub = {}
            for j, (tc, v) in enumerate(fr.floats):
                entry = stack[base + j]
                if defect != "no_typecode" and entry[0] != tc:
                    return K._reject("typecode", f"{fr.label}@{pos}", steps)
                sub[v] = entry[1:]
            for j, h in enumerate(fr.ehyps):
                entry = stack[base + nf + j]
                n = sum(len(sub[s]) if s in sub else 1 for s in h)
                if defect == "no_unification":
                    continue
                if n != len(entry) or (defect != "len_only_unif" and K._subst(h, sub) != entry):
                    return K._reject("unification", f"{fr.label}@{pos}", steps)
            if defect != "no_dv":
                for (x, y) in fr.dv:
                    for a in {s for s in sub[x] if s in vi}:
                        for b in {s for s in sub[y] if s in vi}:
                            if a == b or ((a, b) if vi[a] < vi[b] else (b, a)) not in dvset:
                                return K._reject("dv_violation", f"{fr.label}@{pos}", steps)
            n_out = sum(len(sub[s]) if s in sub else 1 for s in fr.stmt)
            if n_out > budget.expr_len:
                return K._unknown("expr_len", f"@{pos}", steps)
            cost = 1 + n_out
            if steps + cost > budget.steps:
                return K._unknown("steps", f"@{pos}", steps)
            del stack[base:]
            stack.append(K._subst(fr.stmt, sub))
        if len(stack) > budget.stack_depth:
            return K._unknown("stack_depth", f"@{pos}", steps + cost)
        return steps + cost
    K.step = step


def job(args):
    defect, kind, seed = args
    install(defect)
    from crucible6.evalx import proc_e8 as P
    cfg = P.COUNTS["pilot"]
    t0 = time.time()
    try:
        if kind == "F0":
            r = P._timed((P.f0_t1_unit, (seed, None, True, cfg)))
        elif kind == "T1":
            r = P._timed((P.t1_unit, (seed, None, True, True, cfg)))
        elif kind == "T6":
            r = P._timed((P.t6_unit, (seed, P.SEEDS["pilot"]["F0"], None, cfg)))
        else:
            r = P._timed((P.t9_unit, (seed, None, cfg)))
        return {"defect": defect, "kind": kind, "seed": seed, "fail": r["fail"], "seconds": round(time.time() - t0),
                "count_keys": {k: r["count"].get(k) for k in ("compared", "accept", "fg_meaningful_conditional",
                                                              "f0_meaningful_conditional", "env_meaningful_conditional")
                               if k in r["count"]}}
    except Exception as e:                                       # noqa: BLE001 - a unit error is a FAIL too
        return {"defect": defect, "kind": kind, "seed": seed, "error": f"{type(e).__name__}: {str(e)[:200]}",
                "seconds": round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--defects", default=",".join(DEFECTS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from crucible6.evalx import proc_e8 as P
    S = P.SEEDS["pilot"]
    units = [("F0", S["F0"])] + [("T1", S["T1"] + i) for i in range(3)] + [("T6", S["T6"] + i) for i in range(2)] + \
        [("T9", S["T9"] + i) for i in range(3)]
    jobs = [(d, k, s) for d in a.defects.split(",") for k, s in units]
    res = []
    ctx = mp.get_context("fork")
    with ctx.Pool(a.procs, maxtasksperchild=1) as pool:           # a fresh process per job: defects never leak
        for r in pool.imap_unordered(job, jobs):
            print(r["defect"], r["kind"], r["seed"], r.get("error") or {k: v for k, v in r["fail"].items() if v},
                  r["seconds"], "s", flush=True)
            res.append(r)
    table = {}
    for r in res:
        row = table.setdefault(r["defect"], {})
        if "error" in r:
            row["unit_error"] = row.get("unit_error", 0) + 1
            continue
        for k, v in r["fail"].items():
            if v:
                row[k] = row.get(k, 0) + v
    with open(a.out, "w") as fh:
        json.dump({"table": table, "units": res}, fh, indent=1, sort_keys=True)
    print(json.dumps(table, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
