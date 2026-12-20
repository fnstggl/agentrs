"""Item 4b: selection structure inside the DISCARDED fallback programs of pe_online ($0, sandbox).

For every verified fallback program P (recovered from the call logs by item4_fallback), the derived predicate
    pred_P(obj, objs, grid) := P changes at least one cell of obj   (P run on the grid)
is, on P's own task, exactly the changed-object set (by construction, P being demo-verified). Whether it ALSO
reproduces the changed-object sets of OTHER tasks (main demos + all 7 alternative demo sets, any base segmenter,
with or without negation) measures how much reusable selection logic the engine threw away by never converting
full solutions into parts. Compared with the selection coverage of the learned predicate library on the same tasks.
Also scores whole-program transfer to later stream tasks on their test queries (host-side comparison).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from item4_fallback import calls_by_task, verify
from p1common import OUT, alts, jsonl, run_programs, save, sel, tasks

from swm2.cl.objrule import BASE_OBJECTS
from swm2.cl.solve import program_of

NS: dict = {}
for e in BASE_OBJECTS:
    exec(e["code"], NS)  # repository segmenters
SEGS = [e["name"] for e in BASE_OBJECTS]


def outputs(prog: str, grids: list) -> list:
    res = []
    for i in range(0, len(grids), 60):
        r = run_programs([prog], grids[i:i + 60], wall_s=240, call_s=3.0, mem_mb=256)[0]
        res += [g if e is None else None for g, e in r]
    return res


def tgt(seg, x, y):
    objs = NS[seg]([r[:] for r in x])
    return objs, frozenset(i for i, o in enumerate(objs) if any(y[a][b] != v for a, b, v in o))


def fits(pairs_out: list, seg: str) -> bool | None:
    """pairs_out: [(x, y, P(x))]. True if 'changed by P' (or its negation) == changed set on every demo and the
    PROBE condition holds; None if PROBE condition fails for this segmenter."""
    T_, S_, N_, L_ = [], [], [], []
    for x, y, px in pairs_out:
        if px is None or len(px) != len(x) or len(px[0]) != len(x[0]):
            return False
        objs, t = tgt(seg, x, y)
        s = frozenset(i for i, o in enumerate(objs) if any(px[a][b] != v for a, b, v in o))
        T_.append(t)
        S_.append(s)
        N_.append(frozenset(range(len(objs))) - s)
        L_.append(len(objs))
    if not any(T_) or all(len(t) == n for t, n in zip(T_, L_)):
        return None
    return S_ == T_ or N_ == T_


def main() -> None:
    T, S, A = tasks(), sel(), alts()
    recs = {r["tid"]: r for r in jsonl("pe_online.jsonl")}
    fb = [t for t, r in recs.items() if r["path"] == "full"]
    by, _ = calls_by_task("ca100_pe_online_full", fb)
    progs = {}
    for t in fb:
        ver = [c for c in (program_of(r["reply"]) for r in by.get(t, [])) if c and verify(c, T[t]["train"])]
        if ver:
            progs[t] = sorted(ver, key=len)[0]
    targets = [t for t in S["exp"] + S["stream"] if t in A]
    grids, idx = [], []
    for t in targets:
        for k, (x, _) in enumerate(T[t]["train"]):
            grids.append(x)
            idx.append((t, "main", 0, k))
    pos = {t: i for i, t in enumerate(S["stream"])}

    def one(item):
        src_t, prog = item
        outs = outputs(prog, grids)
        po = {}
        for (t, _, _, k), g in zip(idx, outs):
            po.setdefault(t, [None] * 3)[k] = g
        hits_main = []
        for t in targets:
            if t == src_t:
                continue
            trip = [(x, y, g) for (x, y), g in zip(T[t]["train"], po[t])]
            if any(fits(trip, s) for s in SEGS):
                hits_main.append(t)
        robust = []
        for t in hits_main:  # alternative demo sets only where the main demos fit
            ag = [x for s_ in A[t] for x, _ in s_]
            ao = outputs(prog, ag)
            ok = True
            for si, s_ in enumerate(A[t]):
                trip = [(x, y, ao[si * 3 + k]) for k, (x, y) in enumerate(s_)]
                if not any(fits(trip, s) for s in SEGS):
                    ok = False
                    break
            if ok:
                robust.append(t)
        return src_t, {"main": hits_main, "robust": robust}
    with ThreadPoolExecutor(max_workers=3) as ex:
        res = dict(ex.map(one, list(progs.items())))
    cross = json.loads((OUT / "item5_cross_raw.json").read_text()) if (OUT / "item5_cross_raw.json").exists() else {}
    lib_cov = {t for t, r in cross.items() if any(all(m["alt"]) for m in (r.get("matches") or []))}
    later = {s: [t for t in v["robust"] if t in pos and s in pos and pos[t] > pos[s]] for s, v in res.items()}
    covered_later = {t for v in later.values() for t in v}
    out = {"programs": len(progs), "targets": len(targets),
           "derived_pred_fits_another_task_main": sum(bool(v["main"]) for v in res.values()),
           "derived_pred_robust_on_another_task": sum(bool(v["robust"]) for v in res.values()),
           "robust_pairs": sum(len(v["robust"]) for v in res.values()),
           "tasks_robustly_covered_by_some_derived_pred": len({t for v in res.values() for t in v["robust"]}),
           "of_which_not_covered_by_final_library_preds": len({t for v in res.values() for t in v["robust"]} - lib_cov),
           "later_stream_tasks_robustly_covered": len(covered_later),
           "later_covered_that_were_fallback": sum(recs[t]["path"] == "full" for t in covered_later),
           "later_covered_where_engine_asked_narrow_pred": sum(recs[t]["path"] in ("narrow_pred", "narrow_pred_action") for t in covered_later),
           "per_program_robust_hist": {}}
    import collections
    out["per_program_robust_hist"] = dict(collections.Counter(min(len(v["robust"]), 10) for v in res.values()))
    save("item4b_derived.json", {"summary": out, "rows": res})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
