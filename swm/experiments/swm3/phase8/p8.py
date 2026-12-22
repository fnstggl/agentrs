"""Phase 8 replay command: small paired episodes, CPU only, resumable.

    python p8.py roll  --run L1_main                 # rebuild exact L1 states at every 16-task boundary after 512
    python p8.py later --run L1_main --budgets 1000  # all later positions x arms (cycle 1a, 1b)
    python p8.py later-report --run L1_main

An arm is a small JSON spec: slow state, memory window, reading rule, feature scale, budget allocation. Memory programs
are the L1 stream's own verified programs (a DIAGNOSTIC of reading: they were found by an experienced learner at 20k).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np

import p8common as C
from p8common import P8, RES, WS, Stream, WakeSleepLearner, last_boundary, load_learner, paired, prefix_scale, run_jobs

from swm2.ng import prior as PR
from swm2.ws.program import Grammar, parse
import ws_run

_G: dict = {}


# --------------------------------------------------------------------------------------------------- rolling states


def cmd_roll(a):
    """Replay the cached wake outcomes of the L1 stream through consolidate + sleep: the exact L1 state at every
    boundary (checked against the stored E1071 checkpoint). Memory is dropped from the saved copies."""
    full = WakeSleepLearner.load(WS / a.run / "ckpt_E1071.pkl.gz")
    L = WakeSleepLearner.load(WS / a.run / "ckpt_E512.pkl.gz")
    out = P8 / "roll" / a.run
    out.mkdir(parents=True, exist_ok=True)
    n = len(full.memory)
    bounds = [E for E in range(528, n, 16)] + [n]
    t0 = time.time()
    for E in bounds:
        L.memory = full.memory[:E]
        L.consolidate()
        L.sleep()
        mem, L.memory = L.memory, []
        L.save(out / f"ckpt_E{E}.pkl.gz")
        L.memory = mem
    dev = max(float(np.abs(getattr(L.recog, k) - getattr(full.recog, k)).max()) for k in ("W1", "b1", "W2", "b2", "mu", "sd"))
    same = (dev < 1e-9 and L.logw == full.logw and L.logw_base == full.logw_base   # weights: rounding only (CPU model)
            and [x.body for x in L.library.items] == [x.body for x in full.library.items])
    print("states", len(bounds), "wall", round(time.time() - t0), "equals stored E1071:", same, "max weight dev", dev)
    assert same


# --------------------------------------------------------------------------------------------------- arms


ARMS = {
    "E0": {"slow": 0}, "E512": {"slow": 512}, "roll": {"slow": "roll"},
    "E0+pre": {"slow": 0, "mem": "pre"}, "E0+pre_uniform": {"slow": 0, "mem": "pre", "read": "uniform"},
    "E0+pre_mismatch": {"slow": 0, "mem": "pre", "read": "mismatch"},
    "E0+pre_learned": {"slow": 0, "mem": "pre", "read": "learned"},
    "E512+pre": {"slow": 512, "mem": "pre"}, "E0+rollmem": {"slow": 0, "mem": "roll"},
    "E0+rollmem_learned": {"slow": 0, "mem": "roll", "read": "learned"},
    "roll+rollmem": {"slow": "roll", "mem": "roll"},
    # ordered templates of the same prefix, executed first (at most 40% of the budget), then the same base with the rest
    "tpl>E0": {"slow": 0, "tpl": "template"}, "tpl>E512": {"slow": 512, "tpl": "template"},
    "exact>E512": {"slow": 512, "tpl": "exact"}, "gen>E512": {"slow": 512, "tpl": "generalize"},
    # isolation: one phase, full budget, the same scale for every checkpoint
    "iso_E0": {"slow": 0, "alloc": "single"}, "iso_E128": {"slow": 128, "alloc": "single"},
    "iso_E512": {"slow": 512, "alloc": "single"},
    "iso_E0+recent": {"slow": 0, "mem": "recent", "alloc": "single"},
    "iso_E128+recent": {"slow": 128, "mem": "recent", "alloc": "single"},
    "iso_E512+recent": {"slow": 512, "mem": "recent", "alloc": "single"},
}


def slow_P(L, feats):
    if L.has_recognizer():
        return PR.from_logw(L.recog.task_logw(feats, L.base_logp(), L.cfg.eps_mix))
    return PR.from_logw(L.rec_prior_logw())


def mem_window(pos: int, mem: str) -> tuple:
    if mem == "pre":
        return 1, 512
    if mem == "roll":
        return 1, max(512, last_boundary(pos))
    if mem == "recent":
        return 513, pos - 1                            # strictly after the E512 checkpoint, strictly before the query
    raise ValueError(mem)


def read_memory(pos: int, f: np.ndarray, arm: dict) -> tuple:
    """(evidence counts, stats). Uses positions, features and programs only."""
    lo, hi = mem_window(pos, arm["mem"])
    M = [m for m in _G["mem"] if lo <= m["pos"] <= hi]
    if not M:
        return {}, {"n_mem": 0, "mass": 0.0}
    cs = [m["c"] for m in M]
    read = arm.get("read", "kernel")
    if read == "mismatch":
        cs = [cs[i] for i in np.random.default_rng(pos).permutation(len(cs))]
    F = np.array([m["f"] for m in M])
    tau, scale = 0.25, _G["scale"]
    if read == "learned":
        tau, scale = _G["theta"]["tau"], _G["theta"]["scale"]
    d2 = (((F - f) * scale) ** 2).sum(1) / F.shape[1]
    w = np.ones(len(M)) if read == "uniform" else np.exp(-d2 / tau)
    ev: dict = {}
    for wi, c in zip(w, cs):
        for n, k in c.items():
            ev[n] = ev.get(n, 0.0) + wi * k
    near = np.sort(np.sqrt(d2))[:3]
    return ev, {"n_mem": len(M), "mass": float(w.sum()), "near": [round(float(x), 3) for x in near]}


def prefix_solver(kind: str):
    """Store written from the L1 stream's verified prefix programs (positions <= 512), same content as "pre"."""
    from swm2.sl.learner import StructureLearner, apply_success
    from swm2.sl.solver import SolverConfig
    from swm2.sl.store import color_roles
    if kind not in _G.setdefault("solver", {}):
        st = _G["stream"]
        L = StructureLearner(SolverConfig(macro_share=0.0))
        for p, t in st.corpus(1, 512):
            task = st.S.task(st.tids[p - 1])
            apply_success(L.store, kind, parse(t), task.uid, st.F[p - 1], color_roles(task), {"pos": p})
        L.solver.scale = _G["scale"]
        _G["solver"][kind] = L.solver
    return _G["solver"][kind]


def later_one(job):
    pos, arm, B = job["pos"], ARMS[job["arm"]], job["B"]
    st: Stream = _G["stream"]
    used = 0
    if arm.get("tpl"):
        task = st.S.task(st.tids[pos - 1])
        sv = prefix_solver(arm["tpl"])
        sv.cache = {task.uid: {"budget": 10 ** 9, "found": []}}          # template phase only
        A = sv.solve(task, B, feats=st.F[pos - 1])
        used = A.spent["template"]
        if A.expr is not None:
            outs = st.S.test_outputs(st.tids[pos - 1])
            ok = all(p is not None and p.shape == o.shape and bool((p == o).all()) for p, o in zip(A.preds, outs))
            return {"solved": True, "correct": ok, "oracle": ok, "first": used, "evals": used, "cpu": round(A.cpu, 4),
                    "shift": None, "via": "template"}
        job = {**job, "B": B - used}
        B = B - used
    slow = arm["slow"]
    E = max(512, last_boundary(pos)) if slow == "roll" else slow
    cache = _G.setdefault("L", {})
    if E not in cache:
        if len(cache) > 4:
            cache.clear()
        cache[E] = load_learner(st.run, E)
    L = cache[E]
    f = st.F[pos - 1]
    stats, P, shift = {}, None, None
    a = _G["theta"]["a"] if arm.get("read") == "learned" else 2.0
    if arm.get("mem"):
        ev, stats = read_memory(pos, f, arm)
        if stats["mass"] > 0:
            base = slow_P(L, f)
            P = PR.posterior(ev, base, a)
            shift = sum(P[n] * math.log2(P[n] / max(base[n], 1e-300)) for n in PR.VOC if P[n] > 0) / len(PR.BYT)

    def phases_for(self, feats, budget):
        if arm.get("alloc") == "single":
            return [("single", Grammar(self.rec_reg, PR.logw(P if P is not None else slow_P(self, feats))), budget)]
        ph = type(self).phases_for(self, feats, budget)
        if P is None:
            return ph
        G = Grammar(self.rec_reg, PR.logw(P))
        return [("fast", G, ph[0][2])] + ph[1:]        # the fast posterior replaces the first phase (Phase 7 "mix")
    L.phases_for = types.MethodType(phases_for, L)
    try:
        rec = L.wake(st.S.task(st.tids[pos - 1]), learn=False, budget=B)
    finally:
        del L.phases_for
    sc = ws_run._score(rec, st.S.test_outputs(st.tids[pos - 1]))
    return {"solved": rec["solved"], "correct": sc["correct_all"], "oracle": sc["oracle"],
            "first": None if rec["first_evals"] is None else rec["first_evals"] + used, "evals": rec["evals"] + used, "cpu": round(rec["cpu"], 4), "shift": shift, **stats}


def build_globals(run: str):
    st = Stream(run)
    _G["stream"] = st
    _G["mem"] = [{"pos": p, "c": dict(PR.counts(parse(t))), "f": st.F[p - 1]} for p, t in st.corpus(1, 1071)]
    _G["scale"] = prefix_scale(st.F[:512])            # every OBSERVED task up to 512, solved or not
    tp = P8 / f"theta_prefix_{run}.json"
    if tp.exists():
        th = json.loads(tp.read_text())
        _G["theta"] = {"tau": th["tau"], "a": th["a"], "scale": np.array(th["scale"])}


def fit_theta(run: str):
    """The Phase 7 read rule refitted with prefix-only feature scaling (training queries 33-512, earlier memory)."""
    sys.path.insert(0, str(C.HERE.parent / "nextgen"))
    import ng_surrogate as SG
    D = SG.Data(run, _G["stream"].S)
    base = SG.slow_bases(None, D)
    tr = np.where((D.pos > 32) & (D.pos <= 512))[0]
    th = SG.fit(D, base, tr, lambda p: 0, _G["scale"].copy())
    (P8 / f"theta_prefix_{run}.json").write_text(json.dumps(
        {"tau": th["tau"], "a": th["a"], "scale": [float(x) for x in th["scale"]], "train_bits": th["train_bits"]}))


def cmd_later(a):
    build_globals(a.run)
    if "theta" not in _G:
        fit_theta(a.run)
        build_globals(a.run)
    arms = a.arms.split(",") if a.arms else list(ARMS)
    n = len(_G["stream"].rows)
    for B in (int(b) for b in a.budgets.split(",")):
        jobs = [{"pos": p, "arm": arm, "B": B} for arm in arms for p in range(513, n + 1)]
        run_jobs(P8 / f"later_{a.run}_B{B}.jsonl", jobs, later_one, a.workers, 8)
    cmd_later_report(a)


CONTRASTS = [("E512", "E0+pre"), ("E512", "E0"), ("E0+pre", "E0+pre_mismatch"), ("E0+pre_learned", "E0+pre"),
             ("E512+pre", "E512"), ("roll", "E0+rollmem"), ("roll+rollmem", "roll"),
             ("E0+rollmem_learned", "E0+rollmem"), ("roll", "E0+rollmem_learned"), ("E0+pre_uniform", "E0+pre"),
             ("tpl>E512", "E512"), ("tpl>E512", "E0+pre"), ("tpl>E0", "E0+pre"), ("tpl>E512", "exact>E512"),
             ("gen>E512", "tpl>E512"), ("iso_E0+recent", "iso_E0"), ("iso_E128+recent", "iso_E128"), ("iso_E512+recent", "iso_E512")]


def cmd_later_report(a):
    st = Stream(a.run)
    ver = {r["pos"] for r in st.rows if r.get("corpus") and r["pos"] > 512}
    out = {}
    for B in (int(b) for b in a.budgets.split(",")):
        rows = {}
        for l in (P8 / f"later_{a.run}_B{B}.jsonl").open():
            r = json.loads(l)
            rows.setdefault(r["arm"], {})[r["pos"]] = r
        clus = {p: st.fam[p - 1] for p in range(513, len(st.rows) + 1)}
        for scope, sel in (("all", None), ("L1-verified", ver), ("not L1-verified", "neg")):
            keep = (lambda p: True) if sel is None else ((lambda p: p not in ver) if sel == "neg" else (lambda p: p in ver))
            print(f"\n== {a.run} B={B} {scope}")
            for arm, d in rows.items():
                rr = [r for p, r in d.items() if keep(p)]
                out[f"{B}|{scope}|{arm}"] = s = {
                    "n": len(rr), "correct": sum(r["correct"] for r in rr), "solved": sum(r["solved"] for r in rr),
                    "oracle": sum(r["oracle"] for r in rr), "cpu_s": round(sum(r["cpu"] for r in rr), 1),
                    "Mevals": round(sum(r["evals"] for r in rr) / 1e6, 3),
                    "median_evals_correct": float(np.median([r["first"] for r in rr if r["correct"]] or [0])),
                    "mass_median": float(np.median([r.get("mass", 0) for r in rr])),
                    "near1_median": float(np.median([r["near"][0] for r in rr if r.get("near")] or [0])),
                    "shift_mean": float(np.mean([r["shift"] or 0 for r in rr]))}
                if scope != "not L1-verified":
                    print(f"  {arm:20s} correct {s['correct']:3d} solved {s['solved']:3d} oracle {s['oracle']:3d} "
                          f"cpu {s['cpu_s']:.0f}s evals {s['Mevals']:.2f}M med {s['median_evals_correct']:.0f} mass {s['mass_median']:.2f} near {s['near1_median']:.2f} shift {s['shift_mean']:.2f}")
            for x, y in CONTRASTS:
                if x in rows and y in rows:
                    p = paired({q: r["correct"] for q, r in rows[x].items() if keep(q)},
                               {q: r["correct"] for q, r in rows[y].items() if keep(q)}, clus)
                    out[f"{B}|{scope}|{x} - {y}"] = p
                    print(f"  {x} - {y}: {C.fmt(p)}")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"later_{a.run}.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["roll", "later", "later-report"])
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--budgets", default="1000")
    ap.add_argument("--arms", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"roll": cmd_roll, "later": cmd_later, "later-report": cmd_later_report}[a.cmd](a)


if __name__ == "__main__":
    main()
