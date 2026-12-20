"""Analysis of the pre-registered full run (PREREG.md): learning curves, WS1-WS5 verdicts with concept-clustered
bootstrap CIs, ablations, Level D, retention, abstraction statistics, timing, failure diagnosis.

    python ws_analyze.py            # writes swm/results/swm3/hybrid/ws_results.json (counts only)
Concept labels (generator metadata) are used ONLY here, for clustering and breakdowns; never by the learner.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

WS = Path("/home/user/carc/ws")
RES = Path(__file__).resolve().parents[3] / "results" / "swm3" / "hybrid"
CKPTS = [0, 8, 16, 32, 64, 128, 256, 512, 1071]
BUDGETS = [5000, 20000]
SPLITS = ["EVAL_B", "EVAL_C"]
NBOOT = 2000

T = json.loads((Path("/home/user/carc/ca100") / "tasks.json").read_text())


def concept(tid):
    return T[tid]["concept"]


def load_eval(run, E, split, B, tag="full"):
    p = WS / run / f"eval_E{E}_{split}_B{B}_{tag}.jsonl"
    if not p.exists():
        return None
    return {r["tid"]: r for r in map(json.loads, p.open())}


# ----------------------------------------------------------------------------------------------- bootstrap


def cluster_boot(tids, stat, nboot=NBOOT, seed=0):
    """Two-stage bootstrap: resample concepts, then tasks within each sampled concept. stat(list_of_tids)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for t in tids:
        by[concept(t)].append(t)
    cs = sorted(by)
    vals = []
    for _ in range(nboot):
        sample = []
        for c in rng.choice(len(cs), len(cs), replace=True):
            ts = by[cs[c]]
            sample += [ts[i] for i in rng.integers(0, len(ts), len(ts))]
        v = stat(sample)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def med(x):
    return float(np.median(x)) if len(x) else None


# ----------------------------------------------------------------------------------------------- curves


def curves(run="main"):
    out = {}
    for split in SPLITS:
        for B in BUDGETS:
            base = load_eval(run, 0, split, B)
            if base is None:
                continue
            for E in CKPTS:
                cur = load_eval(run, E, split, B)
                if cur is None:
                    continue
                n = len(cur)
                both = [t for t in cur if cur[t]["solved"] and base[t]["solved"]]
                bothc = [t for t in cur if cur[t]["correct_all"] and base[t]["correct_all"]]
                f0 = [base[t]["first_evals"] for t in both]
                fe = [cur[t]["first_evals"] for t in both]
                c0 = [base[t]["evals_first_correct"] for t in bothc]
                ce = [cur[t]["evals_first_correct"] for t in bothc]
                sol = [r for r in cur.values() if r["solved"]]
                out[f"{split}|B{B}|E{E}"] = {
                    "n": n, "coverage": sum(r["solved"] for r in cur.values()),
                    "correct": sum(r["correct_all"] for r in cur.values()),
                    "query_acc": float(np.mean([r["query_acc"] for r in cur.values()])),
                    "oracle": sum(r["oracle"] for r in cur.values()),
                    "paired_solved_with_E0": len(both),
                    "median_first_consistent_E0_on_paired": med(f0), "median_first_consistent_on_paired": med(fe),
                    "speedup_ratio_of_medians": (med(f0) / med(fe)) if both and med(fe) else None,
                    "median_log2_ratio_per_task": med([math.log2(a / b) for a, b in zip(f0, fe)]) if both else None,
                    "paired_correct_with_E0": len(bothc),
                    "median_first_correct_E0_on_paired": med(c0), "median_first_correct_on_paired": med(ce),
                    "median_first_consistent_all_solved": med([r["first_evals"] for r in sol]),
                    "mean_cpu": float(np.mean([r["cpu"] for r in cur.values()])),
                    "selected_uses_abstraction": sum(1 for r in sol if r.get("abstractions_used")),
                    "correct_and_uses_abstraction": sum(1 for r in sol if r.get("abstractions_used")
                                                        and r["correct_all"]),
                }
    return out


# ----------------------------------------------------------------------------------------------- verdicts


def speedup_stat(a, b):
    def st(ts):
        both = [t for t in ts if a[t]["solved"] and b[t]["solved"]]
        if not both:
            return None
        m = med([b[t]["first_evals"] for t in both])
        return med([a[t]["first_evals"] for t in both]) / m if m else None
    return st


def ws1_ws3(run="main"):
    out = {}
    for B in BUDGETS:
        e0, e128, e1071 = (load_eval(run, E, "EVAL_B", B) for E in (0, 128, 1071))
        if e0 is None or e1071 is None:
            continue
        ts = sorted(e0)
        s1071 = speedup_stat(e0, e1071)(ts)
        s128 = speedup_stat(e0, e128)(ts) if e128 else None
        cov = lambda d: (lambda xs: sum(d[t]["solved"] for t in xs))
        dcov = lambda d: (lambda xs: sum(d[t]["solved"] for t in xs) - sum(e0[t]["solved"] for t in xs))
        triple = [t for t in ts if e0[t]["solved"] and e1071[t]["solved"] and e128 and e128[t]["solved"]]
        tri = None
        if triple:
            m0 = med([e0[t]["first_evals"] for t in triple])
            tri = {"n": len(triple), "speedup_E128": m0 / med([e128[t]["first_evals"] for t in triple]),
                   "speedup_E1071": m0 / med([e1071[t]["first_evals"] for t in triple])}
        out[f"B{B}"] = {
            "paired_n_E1071": sum(1 for t in ts if e0[t]["solved"] and e1071[t]["solved"]),
            "speedup_E1071": s1071, "speedup_E1071_ci": cluster_boot(ts, speedup_stat(e0, e1071)),
            "paired_n_E128": sum(1 for t in ts if e0[t]["solved"] and e128 and e128[t]["solved"]),
            "speedup_E128": s128, "speedup_E128_ci": cluster_boot(ts, speedup_stat(e0, e128)) if e128 else None,
            "speedup_diff_1071_minus_128_ci": cluster_boot(
                ts, lambda xs: (lambda a, b: None if a is None or b is None else a - b)(
                    speedup_stat(e0, e1071)(xs), speedup_stat(e0, e128)(xs))) if e128 else None,
            "triple_paired": tri,
            "coverage_E0": cov(e0)(ts), "coverage_E128": cov(e128)(ts) if e128 else None,
            "coverage_E1071": cov(e1071)(ts), "coverage_diff_1071_ci": cluster_boot(ts, dcov(e1071)),
            "n": len(ts),
        }
    v = {}
    have = [k for k in ("B5000", "B20000") if k in out]
    if have:
        sp = [out[k]["speedup_E1071"] for k in have]
        ws1 = all(s is not None and s >= 2 for s in sp) and out["B5000"]["coverage_E1071"] > out["B5000"]["coverage_E0"]
        v["WS1"] = {"supported": bool(ws1), "rule": "median evals to first consistent on EVAL_B tasks solved at both E0 "
                    "and E1071 fall >= 2x (required at both budgets) AND EVAL_B coverage at B=5k rises", **out}
        ws3 = all(out[k]["speedup_E128"] is not None and out[k]["speedup_E1071"] is not None
                  and out[k]["speedup_E1071"] > out[k]["speedup_E128"] for k in have)
        v["WS3"] = {"supported": bool(ws3), "rule": "WS1 speed-up at E1071 exceeds that at E128 (each on its own "
                    "paired set; required at both budgets); triple-paired set and coverage reported as checks"}
    return v


def ws2(run="main"):
    out = {}
    ok = True
    for B in BUDGETS:
        e0, e1 = load_eval(run, 0, "EVAL_C", B), load_eval(run, 1071, "EVAL_C", B)
        if e0 is None or e1 is None:
            continue
        ts = sorted(e0)
        c0, c1 = sum(e0[t]["correct_all"] for t in ts), sum(e1[t]["correct_all"] for t in ts)
        out[f"B{B}"] = {"correct_E0": c0, "correct_E1071": c1, "n": len(ts),
                        "lost": sum(1 for t in ts if e0[t]["correct_all"] and not e1[t]["correct_all"]),
                        "gained": sum(1 for t in ts if e1[t]["correct_all"] and not e0[t]["correct_all"]),
                        "diff_ci": cluster_boot(ts, lambda xs: sum(e1[t]["correct_all"] for t in xs)
                                                - sum(e0[t]["correct_all"] for t in xs)),
                        "coverage_E0": sum(e0[t]["solved"] for t in ts), "coverage_E1071": sum(e1[t]["solved"] for t in ts)}
        ok = ok and c1 >= c0 - 1
    return {"supported": bool(ok and out), "rule": "EVAL_C accuracy (all 10 queries) at E1071 >= E0 - 1 task "
            "(paired; required at both budgets)", **out}


def ws4(run="main"):
    res = []
    for p in sorted((WS / run).glob("leveld_E*.json")):
        res += json.loads(p.read_text())
    if not res:
        return None
    acc = {}          # (E, tid) -> {K: correct}
    curves_ = {}
    for r in res:
        for c in r["curve"]:
            for row in c["rows"]:
                acc.setdefault((r["E"], row["tid"]), {})[c["K"]] = row["correct_all"]
        curves_[f"{r['concept']}|E{r['E']}"] = [{k: v for k, v in c.items() if k != "rows"} for c in r["curve"]]
    Es = sorted({e for e, _ in acc})
    tids = sorted({t for _, t in acc})
    Ks = sorted({k for v in acc.values() for k in v})

    def auc(E, xs):
        a = [np.mean([acc[(E, t)][k] for t in xs]) for k in Ks]
        return float(np.trapezoid(a, Ks) / (Ks[-1] - Ks[0])) if len(Ks) > 1 else float(a[0])

    def did(xs):
        if not xs:
            return None
        e0, e1 = Es[0], Es[-1]
        k0 = Ks[0]
        return (auc(e1, xs) - auc(e0, xs)) - (np.mean([acc[(e1, t)][k0] for t in xs])
                                              - np.mean([acc[(e0, t)][k0] for t in xs]))
    pooled = {f"E{E}": {f"K{k}": int(sum(acc[(E, t)][k] for t in tids)) for k in Ks} for E in Es}
    d = did(tids)
    return {"supported": bool(d is not None and d > 0),
            "rule": "Level D: (AUC_E1071 - AUC_E0) - (acc_E1071(K=0) - acc_E0(K=0)) > 0; AUC = trapezoid over K in "
                    "{0,4,8,16} / 16, accuracy = selected program correct on all 10 queries, 10 EVAL_C tasks/concept",
            "n_tasks": len(tids), "Ks": Ks, "pooled_correct": pooled,
            "auc": {f"E{E}": auc(E, tids) for E in Es}, "did": d, "did_ci": cluster_boot(tids, did),
            "curves": curves_}


def ws5(run="main"):
    out = {}
    tot_n = tot_ok = 0
    for ck in (512, 1071):
        p = WS / run / f"retention_E{ck}.jsonl"
        if not p.exists():
            continue
        rs = [json.loads(l) for l in p.open()]
        n = len(rs)
        ok = sum(r["at_needed"]["solved"] for r in rs)
        big = sum(r["at_big"]["solved"] for r in rs)
        lost = [r["tid"] for r in rs if not r["at_needed"]["solved"]]
        tot_n += n
        tot_ok += ok
        out[f"E{ck}"] = {"n_stream_solved": n, "resolved_within_needed_budget": ok, "frac": ok / n if n else None,
                         "resolved_at_20k": big, "frac_20k": big / n if n else None,
                         "lost_at_needed_by_concept": dict(Counter(concept(t) for t in lost)),
                         "lost_at_20k": sum(1 for r in rs if not r["at_big"]["solved"]),
                         "verified_at_20k": sum(r["at_big"]["verified_any"] for r in rs),
                         "selected_test_correct_at_20k": sum(r["at_big"]["test_correct_selected"] for r in rs),
                         "frac_ci": cluster_boot([r["tid"] for r in rs], lambda xs, rs=rs: np.mean(
                             [{r["tid"]: r for r in rs}[t]["at_needed"]["solved"] for t in xs]))}
    frac = tot_ok / tot_n if tot_n else None
    return {"supported": bool(frac is not None and all(v["frac"] >= 0.98 for v in out.values())),
            "rule": ">= 98% of stream-solved experience tasks re-solved at later checkpoints (512, 1071) within the "
                    "budget each needed when first solved (needed budget is exact: the phase schedule is "
                    "deterministic and prefix-consistent)", "pooled_frac": frac, **out}


# ----------------------------------------------------------------------------------------------- other tables


def ablations():
    rows = {}
    specs = [("full", "main", "full"), ("no_library", "abl_no-library", "full"), ("prior_only", "main", "prior_only"),
             ("no_dreams", "abl_no-dreams", "full"), ("cdream", "abl_cdream", "cdream"),
             ("shuffled", "abl_shuffle-experience", "full"), ("random_rank", "main", "random_rank")]
    for name, run, tag in specs:
        for E in (128, 1071):
            for split in SPLITS:
                d = load_eval(run, E, split, 5000, tag)
                if d is None:
                    continue
                base = load_eval("main", E, split, 5000, "full") or {}
                both = [t for t in d if d[t]["solved"] and t in base and base[t]["solved"]]
                rows[f"{name}|E{E}|{split}"] = {
                    "n": len(d), "coverage": sum(r["solved"] for r in d.values()),
                    "correct": sum(r["correct_all"] for r in d.values()),
                    "query_acc": float(np.mean([r["query_acc"] for r in d.values()])),
                    "vs_full_paired_n": len(both),
                    "median_first_consistent_paired": med([d[t]["first_evals"] for t in both]),
                    "full_median_first_consistent_paired": med([base[t]["first_evals"] for t in both]),
                    "mean_cpu": float(np.mean([r["cpu"] for r in d.values()]))}
    return rows


def stream_stats(run="main"):
    p = WS / run / "stream.jsonl"
    if not p.exists():
        return None
    rs = [json.loads(l) for l in p.open()]
    hp = WS / run / "stream_history.json"
    if not hp.exists():
        return {"n": len(rs), "incomplete": True}
    h = json.loads(hp.read_text())
    cum = []
    s = c = 0
    for r in rs:
        s += r["solved"]
        c += r["in_corpus"]
        if r["pos"] in CKPTS:
            cum.append({"E": r["pos"], "solved": s, "in_corpus": c})
    by = defaultdict(Counter)
    for r in rs:
        k = concept(r["tid"])
        by[k]["n"] += 1
        by[k]["solved"] += r["solved"]
        by[k]["in_corpus"] += r["in_corpus"]
    win = []
    for i in range(0, len(rs), 128):
        w = rs[i:i + 128]
        sol = [r for r in w if r["solved"]]
        win.append({"from": i + 1, "to": i + len(w), "solved": len(sol), "in_corpus": sum(r["in_corpus"] for r in w),
                    "median_first_evals_solved": med([r["first_evals"] for r in sol]),
                    "uses_abstraction": sum(1 for r in sol if r["abstractions_used"]),
                    "mean_cpu": float(np.mean([r["cpu"] for r in w]))})
    cpu = [r["cpu"] for r in rs]
    return {"n": len(rs), "solved": sum(r["solved"] for r in rs), "in_corpus": sum(r["in_corpus"] for r in rs),
            "test_correct_selected": sum(r["test_correct_selected"] for r in rs), "cumulative": cum,
            "windows_of_128": win, "by_concept": {k: dict(v) for k, v in sorted(by.items())},
            "wake_cpu": {"mean": float(np.mean(cpu)), "median": med(cpu), "max": float(max(cpu)),
                         "total_h": sum(cpu) / 3600},
            "sleeps": len(h), "consolidate_cpu": {"mean": float(np.mean([x["consolidate_cpu"] for x in h])),
                                                  "max": float(max(x["consolidate_cpu"] for x in h)),
                                                  "total_s": float(sum(x["consolidate_cpu"] for x in h))},
            "dream_cpu": {"mean": float(np.mean([x["dream_cpu"] for x in h])),
                          "total_s": float(sum(x["dream_cpu"] for x in h))},
            "recog_cpu": {"mean": float(np.mean([x["recog"]["cpu"] for x in h if x["recog"]])),
                          "max": float(max(x["recog"]["cpu"] for x in h if x["recog"])),
                          "total_s": float(sum(x["recog"]["cpu"] for x in h if x["recog"]))},
            "sleep_cpu_total_s": float(sum(x["sleep_cpu"] for x in h)), "wall_s": h[-1]["wall"],
            "lib_size_by_E": {x["E"]: x["lib_size"] for x in h if x["E"] in CKPTS},
            "real_examples_last_sleep": h[-1]["recog"]["n"] if h[-1]["recog"] else None}


def abstraction_stats(run="main", E=1071):
    from swm2.ws.learner import WakeSleepLearner
    from swm2.ws.program import names
    p = WS / run / f"ckpt_E{E}.pkl.gz"
    if not p.exists():
        return None
    L = WakeSleepLearner.load(p)
    lib = L.library.by_name()
    rew = L.rewritten_corpus()

    def refs(e):
        return {n for n in names(e) if n in lib}

    depth_memo = {}

    def depth(nm):
        if nm not in depth_memo:
            depth_memo[nm] = 1 + max((depth(r) for r in refs(lib[nm].body)), default=0)
        return depth_memo[nm]

    def uses(e, nm, seen=None):
        for n in names(e):
            if n == nm or (n in lib and n != nm and uses(lib[n].body, nm)):
                return True
        return False
    per = []
    for a in L.library.items:
        per.append({"name": a.name, "arity": len(a.args), "ret": a.ret, "round": a.round, "depth": depth(a.name),
                    "body_nodes": len(names(a.body)), "direct_uses": a.uses,
                    "tasks_using_incl_nested": sum(1 for _, e in rew if uses(e, a.name)),
                    "support_at_creation": len(a.tasks), "aliases": len(a.aliases), "witnesses": len(a.witnesses)})
    return {"n": len(per), "max_depth": max((x["depth"] for x in per), default=0),
            "depth_hist": dict(Counter(x["depth"] for x in per)),
            "corpus": len(rew), "corpus_using_any": sum(1 for _, e in rew if refs(e)),
            "unused_now": sum(1 for x in per if x["tasks_using_incl_nested"] == 0),
            "reused_by_ge3_tasks": sum(1 for x in per if x["tasks_using_incl_nested"] >= 3),
            "arity_hist": dict(Counter(x["arity"] for x in per)),
            "aliases_recorded": sum(x["aliases"] for x in per), "witnesses_recorded": sum(x["witnesses"] for x in per),
            "rollback_log": [x for x in L.library.log if "rollback_to" in x], "per": per}


def diagnosis(run="main"):
    p = WS / run / "diagnose_E1071_B20000.jsonl"
    if not p.exists():
        return None
    rs = [json.loads(l) for l in p.open()]
    out = {}
    for split in SPLITS:
        x = [r for r in rs if r["split"] == split]
        out[split] = {"n_not_correct": len(x), "classes": dict(Counter(r["class"] for r in x)),
                      "by_concept": {c: dict(Counter(r["class"].split(":")[0] for r in x if concept(r["tid"]) == c))
                                     for c in sorted({concept(r["tid"]) for r in x})}}
    return out


def fmt(x, d=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def ci(c, d=2):
    return "-" if not c else f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"


def render(res) -> str:
    """Markdown tables generated from ws_results.json (numbers only; narrative is written separately)."""
    L = []
    cv = res["curves"]
    for split in SPLITS:
        for B in BUDGETS:
            L.append(f"\n**{split}, B = {B}** (n = {cv.get(f'{split}|B{B}|E0', {}).get('n', '-')})\n")
            L.append("| E | coverage | correct (all 10) | per-query acc | oracle | paired solved w/ E0 | median evals "
                     "1st consistent E0 → E (paired) | speed-up | paired correct w/ E0 | median evals 1st correct "
                     "E0 → E | selected uses abstraction (correct) | CPU s/task |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for E in CKPTS:
                r = cv.get(f"{split}|B{B}|E{E}")
                if not r:
                    continue
                L.append(f"| {E} | {r['coverage']} | {r['correct']} | {100 * r['query_acc']:.1f}% | {r['oracle']} | "
                         f"{r['paired_solved_with_E0']} | {fmt(r['median_first_consistent_E0_on_paired'], 0)} → "
                         f"{fmt(r['median_first_consistent_on_paired'], 0)} | {fmt(r['speedup_ratio_of_medians'], 2)}× |"
                         f" {r['paired_correct_with_E0']} | {fmt(r['median_first_correct_E0_on_paired'], 0)} → "
                         f"{fmt(r['median_first_correct_on_paired'], 0)} | {r['selected_uses_abstraction']} "
                         f"({r['correct_and_uses_abstraction']}) | {r['mean_cpu']:.2f} |")
    return "\n".join(L)


def render_rest(res) -> str:
    L = []
    v = res["verdicts"]
    L.append("\n### Verdicts\n")
    L.append("| hypothesis | verdict | key numbers |")
    L.append("|---|---|---|")
    if "WS1" in v:
        w = v["WS1"]
        parts = []
        for k in ("B5000", "B20000"):
            if k in w:
                x = w[k]
                parts.append(f"{k}: speed-up {fmt(x['speedup_E1071'], 2)}× on {x['paired_n_E1071']} paired, CI "
                             f"{ci(x['speedup_E1071_ci'])}; coverage {x['coverage_E0']} → {x['coverage_E1071']} "
                             f"(diff CI {ci(x['coverage_diff_1071_ci'], 0)})")
        L.append(f"| WS1 | {'supported' if w['supported'] else 'NOT supported'} | {'; '.join(parts)} |")
    if "WS2" in v and v["WS2"]:
        w = v["WS2"]
        parts = [f"{k}: correct {w[k]['correct_E0']} → {w[k]['correct_E1071']} (lost {w[k]['lost']}, gained "
                 f"{w[k]['gained']}; diff CI {ci(w[k]['diff_ci'], 0)})" for k in ("B5000", "B20000") if k in w]
        L.append(f"| WS2 | {'supported' if w['supported'] else 'NOT supported'} | {'; '.join(parts)} |")
    if "WS3" in v:
        w1 = v["WS1"]
        parts = []
        for k in ("B5000", "B20000"):
            if k in w1:
                x = w1[k]
                t = x["triple_paired"] or {}
                parts.append(f"{k}: E128 {fmt(x['speedup_E128'], 2)}× (n={x['paired_n_E128']}) vs E1071 "
                             f"{fmt(x['speedup_E1071'], 2)}× (n={x['paired_n_E1071']}); diff CI "
                             f"{ci(x['speedup_diff_1071_minus_128_ci'])}; triple-paired n={t.get('n', 0)}: "
                             f"{fmt(t.get('speedup_E128'), 2)}× vs {fmt(t.get('speedup_E1071'), 2)}×; coverage@E128 "
                             f"{x['coverage_E128']}")
        L.append(f"| WS3 | {'supported' if v['WS3']['supported'] else 'NOT supported'} | {'; '.join(parts)} |")
    if v.get("WS4"):
        w = v["WS4"]
        L.append(f"| WS4 | {'supported' if w['supported'] else 'NOT supported'} | AUC E0 {fmt(w['auc'].get('E0'), 3)}"
                 f", E1071 {fmt(w['auc'].get('E1071'), 3)}; diff-in-diff {fmt(w['did'], 3)} CI {ci(w['did_ci'], 3)};"
                 f" pooled correct by K: {w['pooled_correct']} |")
    if v.get("WS5"):
        w = v["WS5"]
        parts = [f"{k}: {w[k]['resolved_within_needed_budget']}/{w[k]['n_stream_solved']} within needed budget "
                 f"({100 * w[k]['frac']:.1f}%), {w[k]['resolved_at_20k']} at 20k" for k in ("E512", "E1071") if k in w]
        L.append(f"| WS5 | {'supported' if w['supported'] else 'NOT supported'} | {'; '.join(parts)} |")
    ab = res["ablations"]
    if ab:
        L.append("\n### Ablations (B = 5k; coverage / correct; n = 72 EVAL_B, 40 EVAL_C)\n")
        L.append("| condition | E | EVAL_B cov | EVAL_B correct | EVAL_C cov | EVAL_C correct | EVAL_B median evals vs full"
                 " (paired n) |")
        L.append("|---|---|---|---|---|---|---|")
        for name in ("full", "no_library", "prior_only", "no_dreams", "cdream", "shuffled", "random_rank"):
            for E in (128, 1071):
                b, c = ab.get(f"{name}|E{E}|EVAL_B"), ab.get(f"{name}|E{E}|EVAL_C")
                if not b and not c:
                    continue
                b = b or {}
                c = c or {}
                L.append(f"| {name} | {E} | {b.get('coverage', '-')} | {b.get('correct', '-')} | {c.get('coverage', '-')}"
                         f" | {c.get('correct', '-')} | {fmt(b.get('median_first_consistent_paired'), 0)} vs "
                         f"{fmt(b.get('full_median_first_consistent_paired'), 0)} ({b.get('vs_full_paired_n', '-')}) |")
    return "\n".join(L)


def late_window(run="main", start=896, n=175, B=20000):
    """EXPLORATORY (not pre-registered): the last n experience tasks, learner-in-stream vs the BASE DSL (innate prior,
    no learning) at the same budget, paired by task."""
    p = WS / "coverage" / f"coverage_n{n}_s{start}_B{B}_full.jsonl"
    if not p.exists():
        return None
    base = {r["tid"]: r for r in map(json.loads, p.open())}
    rs = {r["tid"]: r for r in map(json.loads, (WS / run / "stream.jsonl").open()) if start < r["pos"] <= start + n}
    ts = sorted(base)
    both = [t for t in ts if base[t]["solved"] and rs[t]["solved"]]
    return {"n": len(ts), "budget": B,
            "base_solved": sum(base[t]["solved"] for t in ts), "stream_solved": sum(rs[t]["solved"] for t in ts),
            "base_verified": sum(base[t]["verified"] for t in ts), "stream_in_corpus": sum(rs[t]["in_corpus"] for t in ts),
            "base_test_correct": sum(base[t]["test_correct_selected"] for t in ts),
            "stream_test_correct": sum(rs[t]["test_correct_selected"] for t in ts),
            "only_base": sum(1 for t in ts if base[t]["solved"] and not rs[t]["solved"]),
            "only_stream": sum(1 for t in ts if rs[t]["solved"] and not base[t]["solved"]),
            "paired_solved": len(both),
            "median_first_base": med([base[t]["first_evals"] for t in both]),
            "median_first_stream": med([rs[t]["first_evals"] for t in both]),
            "mean_cpu_base": float(np.mean([base[t]["cpu"] for t in ts])),
            "mean_cpu_stream": float(np.mean([rs[t]["cpu"] for t in ts])),
            "test_correct_diff_ci": cluster_boot(ts, lambda xs: sum(rs[t]["test_correct_selected"] for t in xs)
                                                 - sum(base[t]["test_correct_selected"] for t in xs))}


def main():
    res = {"curves": curves(), "ablations": ablations(), "stream": stream_stats(),
           "abstractions": abstraction_stats(), "diagnosis": diagnosis(), "late_window_exploratory": late_window()}
    res["verdicts"] = {**ws1_ws3(), "WS2": ws2(), "WS4": ws4(), "WS5": ws5()}
    for run in ("abl_no-library", "abl_no-dreams", "abl_shuffle-experience"):
        st = stream_stats(run)
        if st:
            res.setdefault("ablation_streams", {})[run] = {k: st.get(k) for k in ("n", "solved", "in_corpus",
                                                                                  "cumulative", "wake_cpu", "wall_s",
                                                                                  "lib_size_by_E")}
    for name in ("ws_retention_main.json", "ws_leveld_main.json"):
        p = RES / name
        if p.exists():
            res.setdefault("raw_summaries", {})[name] = json.loads(p.read_text())
    (RES / "ws_results.json").write_text(json.dumps(res, indent=1, default=float))
    (WS / "main" / "tables.md").write_text(render(res) + "\n" + render_rest(res))
    v = res["verdicts"]
    print(json.dumps({k: (x or {}).get("supported") for k, x in v.items()}))


if __name__ == "__main__":
    main()
