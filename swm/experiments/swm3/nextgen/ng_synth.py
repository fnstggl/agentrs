"""Next-generation track, controlled transfer diagnostic: Level-D-style protocol on generated task families
(swm2.ng.synth: template = shared rule with novel parameters, compose = shared operation vocabulary with novel
compositions, negative = independent programs; every task innate-hard at 5k and identifiable under its own oracle).

For each family: clone the learner at checkpoint E, give K support tasks (K = 0, 1, 2, 4, 8, cumulative), evaluate
frozen copies on the family's 5 disjoint query tasks. Variants:

  slow_relevant   L1 protocol: wake the support with learn=True at the wake budget, consolidate + sleep after each
                  K block (the K = 0 point is the untouched checkpoint: the shared baseline of every variant)
  slow_sham       the same consolidate + sleep calls, no tasks (state independent of the family: one run per E,
                  evaluated on every family)
  fast_none       frozen slow learner + FastState (ng/fast.py) fed by observe_support on the family's support,
                  kernel "none" (a = 2)
  fast_feat       ... kernel "feat" (tau = 0.25, a = 2; as in ng_leveld.py)
  fast_irr_none   fast path, support = the next family of the same kind (fixed rotation); the fast state of family
  fast_irr_feat   g at K is exactly fast_relevant's state for g, so it is reused and evaluated on family g-1's queries

The learner only receives swm2.ws.data.Task objects. Test outputs are read only to score; true programs only for the
analysis column `bits_true` (description length of the true query program under the learner's search grammars
after the update: the smaller of the phase grammars). Raw rows (programs included) stay under
/home/user/carc/ng/synth/ (container only); the summary has counts and rates only.

    python ng_synth.py --gen-only                 # generate + cache the families
    python ng_synth.py --ckpts 0,1071 --workers 2
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from swm2.ng import fast as FA  # noqa: E402
from swm2.ng import synth as SY  # noqa: E402
from swm2.ws.features import task_features  # noqa: E402
from swm2.ws.learner import Config, WakeSleepLearner  # noqa: E402
from swm2.ws.program import parse  # noqa: E402

WS = Path("/home/user/carc/ws")
OUT = Path("/home/user/carc/ng/synth")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
LN2 = math.log(2)
FAST = {"fast_none": {"kernel": "none", "a": 2.0}, "fast_feat": {"kernel": "feat", "tau": 0.25, "a": 2.0},
        # failed supports add near-miss evidence (ng/nearmiss.py), one program-equivalent per failed task
        "fast_nm": {"kernel": "none", "a": 2.0, "w_nearmiss": 1.0, "nm_mass": 1.0}}

_F: dict = {}          # fid -> Family (loaded in the parent before the fork)
_ORDER: dict = {}      # kind -> [fid] (rotation for the irrelevant support)
_A = None


# ----------------------------------------------------------------------------------------------- families


def fam_path(seed, n, check="task"):
    return OUT / f"families_s{seed}_n{n}{'' if check == 'task' else '_' + check}.pkl.gz"


def get_families(seed: int, n: int, workers: int, check: str = "task") -> list:
    p = fam_path(seed, n, check)
    if p.exists():
        with gzip.open(p, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    fams = SY.make_families(SY.KINDS, n, SY.SynthConfig(seed=seed, check=check), workers=workers)
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wb") as f:
        pickle.dump(fams, f, protocol=4)
    print(f"generated {len(fams)} families in {time.time() - t0:.0f}s", flush=True)
    return fams


def load_learner(run, ck):
    if int(ck) == 0:
        return WakeSleepLearner(Config(recog_base=True))       # = the L1 config's state at E0
    return WakeSleepLearner.load(WS / run / f"ckpt_E{ck}.pkl.gz")


# ----------------------------------------------------------------------------------------------- evaluation


def true_bits(L, task, prog: str) -> float:
    """Description length (bits) of the true program under the learner's search grammars for this task (minimum over
    the wake phases; base-form program, so an upper bound where a library phase could use abstractions)."""
    e = parse(prog)
    feats = task_features(task.demo_in, task.demo_out)
    cols = task.colors()
    return min(-G.logprior(e, cols) / LN2 for _, G, _ in L.phases_for(feats, 5000))


def eval_queries(L, fam, qbs, seen=()) -> dict:
    """seen: true programs of the support given so far (analysis: is the query's exact program among them?)."""
    seen = set(seen)
    out = {}
    for B in qbs:
        rows = []
        for qi, st in enumerate(fam.queries):
            t = st.query_task()
            rec = L.wake(t, learn=False, budget=B)
            preds = rec["_preds"]
            ok = [all(p is not None and p.shape == o.shape and bool((p == o).all())
                      for p, o in zip(pr, st.test_out)) for pr in preds]
            fx = getattr(L, "_fast_ctx", None)
            mass = None
            if fx is not None:
                mass = round(FA.evidence_for(L, task_features(t.demo_in, t.demo_out), fx[0], fx[1])[1], 4)
            rows.append({"q": qi, "ev_mass": mass, "solved": rec["solved"], "correct": bool(ok and ok[0]), "oracle": any(ok),
                         "n_found": rec["n_found"], "first_evals": rec["first_evals"], "cpu": round(rec["cpu"], 2),
                         "bits_true": round(true_bits(L, t, st.program), 2), "seen": st.program in seen,
                         "selected": rec["selected"],
                         "program": st.program})
        out[str(B)] = rows
    return out


def point(variant, E, fam, K, qres, extra) -> dict:
    return {"variant": variant, "E": E, "kind": fam.kind, "fid": fam.fid, "K": K, "q": qres, **extra}


# ----------------------------------------------------------------------------------------------- jobs


def job_slow(E, fid):
    """slow_relevant (its K = 0 point is the shared baseline, recorded as variant 'base')."""
    a = _A
    fam = _F[fid]
    L = load_learner(a.run, E)
    pts, prev = [], 0
    for K in a.ks:
        tw = time.process_time()
        blk = {"solved": 0, "verified": 0, "evals": 0}
        if K > prev:
            for st in fam.support[prev:K]:
                r = L.wake(st.task, learn=True, budget=a.wake_budget)
                blk["solved"] += r["solved"]
                blk["verified"] += bool(r["corpus"])
                blk["evals"] += r["evals"]
            L.consolidate()
            L.sleep()
        learn_cpu = time.process_time() - tw
        tq = time.process_time()
        q = eval_queries(L, fam, a.qbudgets, [s.program for s in fam.support[:K]])
        pts.append(point("base" if K == 0 else "slow_relevant", E, fam, K, q,
                         {"block": blk, "learn_cpu": round(learn_cpu, 1), "query_cpu": round(time.process_time() - tq, 1),
                          "lib_size": len(L.library.items), "corpus": sum(1 for m in L.memory if m.get("corpus"))}))
        prev = K
    return pts


def job_sham(E, kind):
    a = _A
    L = load_learner(a.run, E)
    pts, prev = [], 0
    fams = [_F[f] for f in _ORDER[kind]]
    for K in a.ks:
        if K == 0:
            prev = K
            continue
        tw = time.process_time()
        L.consolidate()
        L.sleep()
        learn_cpu = time.process_time() - tw
        for fam in fams:
            tq = time.process_time()
            q = eval_queries(L, fam, a.qbudgets)
            pts.append(point("slow_sham", E, fam, K, q, {"learn_cpu": round(learn_cpu, 1),
                                                          "query_cpu": round(time.process_time() - tq, 1),
                                                          "lib_size": len(L.library.items), "n_sleeps": L.n_sleeps}))
        prev = K
    return pts


def job_fast(E, var, fid):
    """Fast state built from family fid's support; evaluated on fid's queries (relevant) and on the queries of the
    family whose irrelevant support is fid (the previous family of the same kind in the rotation)."""
    a = _A
    fam = _F[fid]
    order = _ORDER[fam.kind]
    other = _F[order[(order.index(fid) - 1) % len(order)]]
    L = load_learner(a.run, E)
    cfg = FA.FastConfig(**FAST[var])
    st = FA.FastState()
    FA.attach(L, st, cfg)
    L._fast_ctx = (st, cfg)
    pts, prev = [], 0
    irr = var.replace("fast_", "fast_irr_")
    for K in a.ks:
        if K == 0:
            prev = K
            continue
        tw = time.process_time()
        blk = {"solved": 0, "verified": 0, "evals": 0}
        for s in fam.support[prev:K]:
            r = FA.observe_support(L, s.task, a.wake_budget, st, cfg)
            blk["solved"] += r["solved"]
            blk["verified"] += bool(r["corpus"])
            blk["evals"] += r["evals"]
        learn_cpu = time.process_time() - tw
        for variant, target in ((var, fam), (irr, other)):
            tq = time.process_time()
            q = eval_queries(L, target, a.qbudgets, [s.program for s in fam.support[:K]])
            pts.append(point(variant, E, target, K, q, {"block": blk, "learn_cpu": round(learn_cpu, 1),
                                                        "query_cpu": round(time.process_time() - tq, 1),
                                                        "fast_items": len(st), "support_fid": fid}))
        prev = K
    return pts


def job(spec):
    kind = spec[0]
    t0, c0 = time.time(), time.process_time()
    if kind == "slow":
        pts = job_slow(spec[1], spec[2])
    elif kind == "sham":
        pts = job_sham(spec[1], spec[2])
    else:
        pts = job_fast(spec[1], spec[2], spec[3])
    return {"job": list(spec), "points": pts, "wall": time.time() - t0, "cpu": time.process_time() - c0}


# ----------------------------------------------------------------------------------------------- summary


def summarise(results: list, fams: list, qbs: list, ks: list, Es: list, gen_info: dict) -> dict:
    cell = defaultdict(lambda: defaultdict(dict))       # (variant, E, B) -> K -> fid -> rows
    blocks = defaultdict(lambda: defaultdict(list))
    for r in results:
        for p in r["points"]:
            for B, rows in p["q"].items():
                cell[(p["variant"], p["E"], B)][p["K"]][p["fid"]] = rows
            if "block" in p and not p["variant"].startswith("fast_irr_") and p["variant"] != "base":
                blocks[(p["variant"], p["E"])][p["K"]].append(p["block"])
    kind_of = {f.fid: f.kind for f in fams}
    # E0 sham is provably the untouched E0 learner (empty memory: consolidate only shifts every log-weight by
    # log 0.5, which per-type normalisation removes; sleep has no corpus and no dreams, so no recogniser). If the E0
    # sham jobs have not run, its cells are filled from the baseline and flagged; if they ran, they are compared.
    notes = {}
    for (v, E, B), byk in list(cell.items()):
        if v == "base" and E == 0:
            sh = cell.get(("slow_sham", 0, B))
            if not sh:
                for K in ks:
                    if K:
                        cell[("slow_sham", 0, B)][K] = byk[0]
                notes[f"slow_sham|E0|B{B}"] = "filled from base (identity argument), not run"
            else:
                diff = sum(1 for K, fr in sh.items() for fid, rows in fr.items()
                           for x, y in zip(rows, byk[0].get(fid, [])) if x["correct"] != y["correct"]
                           or x["selected"] != y["selected"])
                notes[f"slow_sham|E0|B{B}"] = f"run; rows differing from base: {diff}"
    # the baseline (K = 0) is shared by every variant
    for (v, E, B), byk in list(cell.items()):
        if v == "base":
            for v2 in {k[0] for k in cell if k[0] != "base"} | {"slow_relevant", "slow_sham"}:
                cell[(v2, E, B)][0] = byk[0]
    table = {}
    for (v, E, B), byk in sorted(cell.items()):
        if v == "base":
            continue
        for K in sorted(byk):
            for kind in SY.KINDS:
                fr = {fid: byk[K][fid] for fid in sorted(byk[K]) if kind_of[fid] == kind}   # fixed family order
                if not fr:
                    continue
                c = [sum(x["correct"] for x in rows) for rows in fr.values()]
                table[f"{v}|{kind}|E{E}|B{B}|K{K}"] = {
                    "families": len(fr), "queries": sum(len(rows) for rows in fr.values()),
                    "correct": sum(c), "solved": sum(sum(x["solved"] for x in rows) for rows in fr.values()),
                    "oracle": sum(sum(x["oracle"] for x in rows) for rows in fr.values()),
                    "families_any_correct": sum(1 for x in c if x > 0),
                    "per_family_correct": c, "fids": list(fr),
                    "seen": sum(sum(x.get("seen", False) for x in rows) for rows in fr.values()),
                    "correct_seen": sum(sum(x["correct"] and x.get("seen", False) for x in rows)
                                        for rows in fr.values()),
                    "mean_ev_mass": (round(sum(x["ev_mass"] for rows in fr.values() for x in rows)
                                           / max(1, sum(len(rows) for rows in fr.values())), 4)
                                     if all(x.get("ev_mass") is not None for rows in fr.values() for x in rows)
                                     else None),
                    "mean_bits_true": round(sum(x["bits_true"] for rows in fr.values() for x in rows)
                                            / max(1, sum(len(rows) for rows in fr.values())), 2)}
    T = {}
    for key, val in table.items():
        v, kind, E, B, K = key.split("|")
        pairs = [("slow_relevant", "slow_sham")] + [(f, f.replace("fast_", "fast_irr_")) for f in FAST]
        for a_, b_ in pairs:
            if v == a_:
                o = table.get(f"{b_}|{kind}|{E}|{B}|{K}")
                if o is None:
                    continue
                va = dict(zip(val["fids"], val["per_family_correct"]))
                vb = dict(zip(o["fids"], o["per_family_correct"]))
                common = sorted(set(va) & set(vb))                  # same families on both sides
                d = [va[f] - vb[f] for f in common]
                T[f"{a_}-{b_}|{kind}|{E}|{B}|{K}"] = {
                    "diff_correct": sum(d), "n_families": len(common), "n_queries": 5 * len(common),
                    "families_pos": sum(1 for x in d if x > 0), "families_neg": sum(1 for x in d if x < 0),
                    "families_zero": sum(1 for x in d if x == 0),
                    "diff_bits_true": round(val["mean_bits_true"] - o["mean_bits_true"], 2)}
    sup = {}
    for (v, E), byk in blocks.items():
        for K, bl in byk.items():
            prevK = max([k for k in ks if k < K], default=0)
            sup[f"{v}|E{E}|K{K}"] = {"support_tasks_in_block": (K - prevK) * len(bl),
                                     "solved": sum(b["solved"] for b in bl),
                                     "verified": sum(b["verified"] for b in bl), "jobs": len(bl)}
    cpu = defaultdict(float)
    for r in results:
        cpu[r["job"][0]] += r["cpu"]
    return {"table": table, "T": T, "support_blocks": sup, "calibration": gen_info, "notes": notes,
            "cpu_by_jobtype_s": {k: round(v) for k, v in cpu.items()}}


def gen_summary(fams: list) -> dict:
    out = {}
    for kind in SY.KINDS:
        fs = [f for f in fams if f.kind == kind]
        if not fs:
            continue
        ts = [t for f in fs for t in f.tasks]
        fo = [f.info.get("family_oracle") for f in fs if f.info.get("family_oracle")]
        out[kind] = {
            "families": len(fs), "tasks": len(ts),
            "innate_reach_5k": sum(bool(t.checks.get("innate", {}).get("reach")) for t in ts),
            "innate_solved_5k": sum(bool(t.checks.get("innate", {}).get("solved")) for t in ts),
            "self_oracle_correct_5k": sum(bool(t.checks.get("self_oracle", {}).get("correct")) for t in ts),
            "family_oracle_correct_5k": sum(x["correct"] for x in fo),
            "family_oracle_reach_5k": sum(x["reach"] for x in fo),
            "family_oracle_queries": sum(x["n"] for x in fo),
            "families_family_oracle_any": sum(1 for x in fo if x["correct"] > 0),
            "checked_candidates": sum(f.info.get("n_checked", 0) for f in fs),
            "check_fails": {r: sum(f.info.get("check_fails", {}).get(r, 0) for f in fs)
                            for r in ("innate_reach", "self_oracle")},
            "distinct_programs_per_family": [len({t.program for t in f.tasks}) for f in fs],
            "queries_with_exact_program_in_support": sum(
                sum(t.program in {s.program for s in f.support} for t in f.queries) for f in fs),
            "size_hist": _hist([len(SY._names(parse(t.program))) for t in ts]),
            "bits_innate_mean": round(sum(t.bits_innate for t in ts) / len(ts), 2),
            "bits_innate_min": round(min(t.bits_innate for t in ts), 2),
            "bits_innate_max": round(max(t.bits_innate for t in ts), 2),
        }
    return out


def _hist(xs):
    h = {}
    for x in xs:
        h[str(x)] = h.get(str(x), 0) + 1
    return dict(sorted(h.items(), key=lambda kv: int(kv[0])))


# ----------------------------------------------------------------------------------------------- main


def main():
    global _A, _F, _ORDER
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--ckpts", default="0,1071")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default="0,1,2,4,8")
    ap.add_argument("--wake-budget", type=int, default=20000)
    ap.add_argument("--qbudgets", default="5000")
    ap.add_argument("--variants", default="slow,sham,fast_none,fast_feat")   # + fast_nm (near-miss evidence)
    ap.add_argument("--kinds", default="template,compose,negative")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--summarise-only", action="store_true", help="summarise the raw rows collected so far")
    ap.add_argument("--check", default="task", help="generator difficulty check (none: smoke tests only)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.workers = min(a.workers, 2)                           # other experiments share the 4 cores
    a.ks = [int(k) for k in a.ks.split(",")]
    a.qbudgets = [int(b) for b in a.qbudgets.split(",")]
    _A = a
    t0 = time.time()
    fams = get_families(a.seed, a.n, a.workers, a.check)
    gen_info = gen_summary(fams)
    print(json.dumps(gen_info, indent=1), flush=True)
    if a.gen_only:
        return
    kinds = a.kinds.split(",")
    fams = [f for f in fams if f.kind in kinds]
    _F = {f.fid: f for f in fams}
    _ORDER = {k: sorted(f.fid for f in fams if f.kind == k) for k in kinds}
    variants = a.variants.split(",")
    specs = []                                         # priority order: core variants for each E, then fast_feat
    Es = [int(x) for x in a.ckpts.split(",")]
    for E in Es:
        if "sham" in variants and E != 0:
            specs += [("sham", E, k) for k in kinds]
        for fid in sorted(_F):
            if "slow" in variants:
                specs.append(("slow", E, fid))
            if "fast_none" in variants:
                specs.append(("fast", E, "fast_none", fid))
    for v in [x for x in FAST if x not in ("fast_none",)]:
        for E in Es:
            if v in variants:
                specs += [("fast", E, v, fid) for fid in sorted(_F)]
    if "sham" in variants and 0 in Es:                 # E0 sham = base exactly (see summarise); run last as a check
        specs += [("sham", 0, k) for k in kinds]
    name = f"synth_s{a.seed}_n{a.n}{('_' + a.tag) if a.tag else ''}"
    if a.check != "task":
        name += "_" + a.check
    raw = OUT / f"{name}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = []
    if raw.exists():
        for line in raw.read_text().splitlines():
            done.append(json.loads(line))
    have = {json.dumps(r["job"]) for r in done}
    todo = [s for s in specs if json.dumps(list(s)) not in have]
    print(f"{len(specs)} jobs, {len(todo)} to run", flush=True)
    if a.summarise_only:
        todo = []
    with mp.get_context("fork").Pool(a.workers) as p, raw.open("a") as fo:
        for i, r in enumerate(p.imap_unordered(job, todo, chunksize=1)):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            done.append(r)
            print(f"[{i + 1}/{len(todo)}] {r['job']} wall {r['wall']:.0f}s  t={time.time() - t0:.0f}s", flush=True)
    done = [r for r in done if json.dumps(r["job"]) in {json.dumps(list(s)) for s in specs}]
    summ = summarise(done, fams, a.qbudgets, a.ks, a.ckpts, gen_info)
    summ["_jobs"] = {"planned": len(specs), "done": len(done)}
    summ["_config"] = {"ckpts": a.ckpts, "ks": a.ks, "wake_budget": a.wake_budget, "qbudgets": a.qbudgets,
                       "n_families_per_kind": a.n, "seed": a.seed, "fast": FAST, "synth": SY.config_dict(SY.SynthConfig(seed=a.seed))}
    summ["_wall_s"] = round(time.time() - t0)
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"ng_synth_summary{('_' + a.tag) if a.tag else ''}.json"
    if a.check != "task":
        out = OUT / f"{name}_summary.json"                  # smoke runs never write to swm/results
    out.write_text(json.dumps(summ, indent=1, sort_keys=True))
    for k, v in sorted(summ["table"].items()):
        print(k, v["correct"], "/", v["queries"], "fam>0:", v["families_any_correct"], "bits", v["mean_bits_true"])
    for k, v in sorted(summ["T"].items()):
        print("T", k, v)
    print("wall", summ["_wall_s"])


if __name__ == "__main__":
    main()
