"""Analysis of CAM-REHAB-C1 from the raw per-seed result files -> summary.json + TABLES.md (results/cam_rehab/C/...).
Every number is a per-seed value or a paired mean with a 95 % t-interval over seeds (camrehab.metrics.mean_ci)."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import ckit
from ckit import RESULTS, atomic_json

from camrehab.metrics import mean_ci

EXP = "CAM-REHAB-C1"
BASE = os.path.join(RESULTS, EXP)
TASKS = ["markov", "recurring", "delayed", "silent_rare", "labworld", "sparse"]
CONTROLLED = ["markov", "recurring", "delayed"]


def load():
    out = {}
    for f in glob.glob(os.path.join(BASE, "*", "*", "seed*", "result.json")):
        task, arm, sd = f.split(os.sep)[-4:-1]
        if not os.path.exists(os.path.join(os.path.dirname(f), "DONE.json")):
            continue
        r = json.load(open(f))
        if r.get("failed"):
            continue
        out.setdefault(task, {}).setdefault(arm, {})[int(sd[4:])] = r
    return out


def metric(r, pol, key="norm_return", ck=-1):
    ev = r["checkpoints"][ck]["eval"]
    vals = [v[key] for k, v in ev.items() if k.split("/")[0] == pol]
    return float(np.mean(vals)) if vals else None


def per_regime(r, pol, key="norm_return", ck=-1):
    ev = r["checkpoints"][ck]["eval"]
    return {k.split("/")[1]: v[key] for k, v in ev.items() if k.split("/")[0] == pol}


def auc(r, pol, key="norm_return"):
    v = [metric(r, pol, key, i) for i in range(len(r["checkpoints"]))]
    return float(np.mean(v)) if v and None not in v else None


def paired(D, task, a, pa, b, pb, key="norm_return", stat=metric):
    A, B = D.get(task, {}).get(a, {}), D.get(task, {}).get(b, {})
    seeds = sorted(set(A) & set(B))
    diffs = []
    for s in seeds:
        x, y = stat(A[s], pa, key), stat(B[s], pb, key)
        if x is not None and y is not None:
            diffs.append(x - y)
    c = mean_ci(diffs)
    c["seeds"] = seeds
    return c


CONTRASTS = [
    ("cam_live", "learned", "cam_frozen", "learned", "existing learned CAM vs original frozen CAM (full-authority policy)"),
    ("cam_live", "ordinary", "cam_frozen", "ordinary", "existing learned CAM vs original frozen CAM (executed policy)"),
    ("rehab", "ordinary", "cam_live", "ordinary", "rehabilitated CAM vs existing learned CAM"),
    ("rehab", "learned", "cam_live", "learned", "rehabilitated vs existing (full-authority policies)"),
    ("rehab", "ordinary", "rehab_off", "ordinary", "new learner enabled vs disabled"),
    ("rehab", "learned", "rehab_off", "learned", "new learner enabled vs disabled (full authority)"),
    ("rehab_off", "ordinary", "cam_live", "ordinary", "operator + information gate + lineage gate (no analytic head) vs CAM"),
    ("rehab", "ordinary", "rehab_noretr", "ordinary", "episodic retrieval (context prior) enabled vs disabled"),
    ("rehab", "ordinary", "rehab", "param_init", "parametric knowledge vs replaced by its initial state (rehab)"),
    ("rehab", "learned", "rehab", "param_init", "rehab full-authority policy vs parametric knowledge at init"),
    ("cam_live", "ordinary", "cam_live", "param_init", "parametric knowledge vs initial state (existing CAM)"),
    ("cam_live", "learned", "cam_live", "param_init", "existing CAM full-authority vs parametric knowledge at init"),
    ("cam_live", "learned", "cam_live", "ordinary", "authority withheld by the betting gate (existing CAM)"),
    ("rehab", "learned", "rehab", "ordinary", "authority withheld by the betting gate (rehab)"),
    ("retrieval", "ordinary", "cam_live", "ordinary", "kNN retrieval vs existing CAM (executed)"),
    ("cam_live", "learned", "retrieval", "ordinary", "existing CAM full authority vs kNN retrieval"),
    ("rex", "ordinary", "cam_live", "ordinary", "REX-CAM (iii) vs existing learned CAM (ii)"),
    ("rex", "learned", "cam_live", "learned", "REX-CAM vs existing CAM (full authority)"),
    ("rex", "ordinary", "rex", "param_init", "REX (iii) - REX readouts reset (iv)"),
    ("rex", "learned", "rex", "param_init", "REX full authority - readouts reset"),
    ("rex", "ordinary", "retrieval", "ordinary", "REX-CAM vs kNN retrieval"),
    ("rex", "learned", "rex", "ordinary", "authority withheld by the betting gate (REX)"),
    ("mech", "ordinary", "cam_live", "ordinary", "mech (fixed authority 4) vs existing CAM"),
    ("mech", "ordinary", "cam_live", "learned", "mech vs existing CAM full authority (stand-in for `parametric`)"),
    ("mech_gated", "ordinary", "cam_live", "ordinary", "mech_gated vs existing CAM"),
    ("mech", "ordinary", "mech", "param_init", "mech - mech_reset"),
    ("mech_gated", "ordinary", "mech_gated", "param_init", "mech_gated - mech_reset"),
    ("mech", "ordinary", "rex", "ordinary", "mech vs REX-CAM"),
    ("mech", "ordinary", "retrieval", "ordinary", "mech vs kNN retrieval"),
    ("mech_gated", "learned", "mech_gated", "ordinary", "authority withheld by the betting gate (mech_gated)"),
]


_have = {(a, pa, b, pb) for a, pa, b, pb, _ in CONTRASTS}
for _arm in ("cam_live", "rehab", "rex", "mech", "mech_gated"):
    for _pol in ("ordinary", "learned"):
        for _b, _pb, _lab in (("retrieval", "ordinary", "vs kNN retrieval (memory-only control)"),
                              (_arm, "param_init", "vs its parametric knowledge at the initial state")):
            if (_arm, _pol, _b, _pb) not in _have:
                CONTRASTS.append((_arm, _pol, _b, _pb, f"{_arm} ({_pol}) {_lab}"))
                _have.add((_arm, _pol, _b, _pb))


def arm_table(D):
    rows = {}
    for t, arms in D.items():
        for a, seeds in arms.items():
            r0 = next(iter(seeds.values()))
            pols = sorted({k.split("/")[0] for k in r0["checkpoints"][-1]["eval"]})
            row = {"n": len(seeds), "seeds": sorted(seeds)}
            for p in pols:
                row[p] = {"norm_return": mean_ci([metric(r, p) for r in seeds.values()]),
                          "return": mean_ci([metric(r, p, "return") for r in seeds.values()]),
                          "success": mean_ci([metric(r, p, "success") for r in seeds.values()]),
                          "auc_norm_return": mean_ci([auc(r, p) for r in seeds.values()]),
                          "per_regime": {rg: mean_ci([per_regime(r, p)[rg] for r in seeds.values()])
                                         for rg in per_regime(r0, p)}}
            row["executed_decisions"] = mean_ci([r.get("executed_decisions") for r in seeds.values()])
            row["train_success"] = mean_ci([np.mean([x["success"] for x in r["train"]]) for r in seeds.values()])
            dg = [r["checkpoints"][-1]["diag"] for r in seeds.values()]
            if dg and "drift" in dg[0]:
                row["drift_total"] = mean_ci([d["drift"]["total"] for d in dg])
                row["drift_by_group"] = {g: mean_ci([d["drift"].get(g, 0.0) for d in dg]) for g in dg[0]["drift"]}
            if dg and dg[0].get("authority", {}).get("alpha_pos_frac") is not None:
                row["alpha_pos_frac"] = mean_ci([d["authority"]["alpha_pos_frac"] for d in dg
                                                 if d["authority"].get("alpha_pos_frac") is not None])
            if dg and "gate" in dg[0] and isinstance(dg[0]["gate"], dict) and "skipped" in dg[0]["gate"]:
                row["gate_skip_frac"] = mean_ci([d["gate"]["skipped"] / max(1, d["gate"]["n"]) for d in dg])
                row["per_decision_skip_frac"] = mean_ci([d["gate"]["per_decision_skipped"] / max(1, d["gate"]["per_decision_n"])
                                                         for d in dg])
                row["lineage_refused"] = mean_ci([d["lineage"]["refused"] for d in dg])
                row["promotions"] = mean_ci([d["counters"]["promotions"] for d in dg])
                row["promotions_refused"] = mean_ci([d["counters"]["promotions_refused"] for d in dg])
                row["reversions_accepted"] = mean_ci([d["counters"].get("reversions", 0) for d in dg])
                row["analytic_n"] = mean_ci([(d.get("analytic") or {}).get("n", 0) for d in dg])
            if dg and "counters" in dg[0] and "gate" not in dg[0]:
                row["promotions"] = mean_ci([d["counters"]["promotions"] for d in dg])
                row["promotions_refused"] = mean_ci([d["counters"]["promotions_refused"] for d in dg])
            if dg and "contexts" in dg[0]:
                row["rex_contexts"] = mean_ci([d["contexts"] for d in dg])
                row["rex_commits"] = mean_ci([d["gate_accepts"] for d in dg])
                row["rex_commit_attempts"] = mean_ci([d["gate_n"] for d in dg])
            if dg and "mech" in dg[0]:
                row["mech_versions"] = mean_ci([d["mech"]["n_modules_confirmed"] for d in dg])
                row["mech_switches"] = mean_ci([d["mech"]["counts"].get("switch", 0) for d in dg])
                row["mech_spawns"] = mean_ci([d["mech"]["counts"].get("spawn", 0) for d in dg])
                row["executed_changed_frac"] = mean_ci([d["executed_changed_by_mech"]["changed"] /
                                                        max(1, d["executed_changed_by_mech"]["n"]) for d in dg])
            res = [r.get("resources", {}) for r in seeds.values()]
            if res and res[0]:
                row["resources"] = {k: float(np.mean([x.get(k, 0) for x in res])) for k in res[0]
                                    if isinstance(res[0][k], (int, float))}
            if a == "rex":
                ends = [r.get("rex_end", {}) for r in seeds.values()]
                row["rex_v_vi"] = {k: int(sum(bool(e.get(k)) for e in ends)) for k in
                                   ("v_bitwise_decisions", "vi_bitwise_decisions", "v_bitwise_results",
                                    "vi_bitwise_results")}
                row["rex_v_vi"]["n"] = len(ends)
            ops = [r.get("operator_log") for r in seeds.values() if r.get("operator_log")]
            if ops:
                row["operator"] = {"cells": len(ops), "chain_ok": int(sum(o["chain_ok"] for o in ops)),
                                   "bypass_detected": int(sum(o["stats"].get("bypass_detected", 0) for o in ops)),
                                   "committed": int(sum(o["stats"].get("committed", 0) for o in ops)),
                                   "rolled_back": int(sum(o["stats"].get("rolled_back", 0) for o in ops))}
            rows.setdefault(t, {})[a] = row
    return rows


def rex_criteria(D):
    out = {}
    for pol in ("ordinary", "learned"):
        per = {}
        beats = 0
        for t in CONTROLLED:
            c = paired(D, t, "cam_live", pol, "rex", pol, "success")
            per[t] = {"ii_minus_iii_success": c, "cam_beats_rex_by_0.05": c["mean"] is not None and c["mean"] >= 0.05}
            beats += int(per[t]["cam_beats_rex_by_0.05"])
            per[t]["iii_minus_iv_success"] = paired(D, t, "rex", pol, "rex", "param_init", "success")
            per[t]["iii_minus_iv_norm_return"] = paired(D, t, "rex", pol, "rex", "param_init")
        pooled = []
        for t in CONTROLLED:
            A = D.get(t, {}).get("rex", {})
            pooled += [metric(r, pol, "success") - metric(r, "param_init", "success") for r in A.values()]
        pc = mean_ci(pooled)
        out[pol] = {"per_task": per, "tasks_where_cam_beats_rex": beats,
                    "pooled_iii_minus_iv_success": pc,
                    "refuted_by_cam_win": beats >= 2,
                    "refuted_by_iii_minus_iv": pc["mean"] is not None and pc["mean"] <= 0,
                    "prediction_iii_ge_ii_holds_tasks": [t for t in CONTROLLED
                                                         if per[t]["ii_minus_iii_success"]["mean"] is not None
                                                         and per[t]["ii_minus_iii_success"]["mean"] <= 0],
                    "prediction_iii_minus_iv_ci_excludes_0": pc["lo"] is not None and pc["lo"] > 0}
    return out


def equivalence(D):
    A = D.get("markov", {}).get("rehab", {})
    B = D.get("markov", {}).get("rehab_ungov", {})
    rows = []
    for s in sorted(set(A) & set(B)):
        ea = [c["eval"] for c in A[s]["checkpoints"]]
        eb = [c["eval"] for c in B[s]["checkpoints"]]
        rows.append({"seed": s, "eval_identical": json.dumps(ea, sort_keys=True) == json.dumps(eb, sort_keys=True),
                     "weights_identical": A[s]["checkpoints"][-1]["diag"]["weights_sha"] ==
                     B[s]["checkpoints"][-1]["diag"]["weights_sha"]})
    return rows


def a2_replication(D):
    rows = []
    for s, r in sorted(D.get("markov", {}).get("cam_live_a2rep", {}).items()):
        f = os.path.join(ckit.ROOT, "results", "cam_rehab", "A", "CAM-REHAB-A2", "cam_live", f"seed{s}", "result.json")
        if not os.path.exists(f):
            continue
        a2 = json.load(open(f))
        ours = [c["eval"]["ordinary/r0"]["success"] for c in r["checkpoints"]]
        theirs = [c["heldout"]["success"] for c in a2["checkpoints"]]
        ours_l = [c["eval"]["learned/r0"]["success"] for c in r["checkpoints"]]
        theirs_l = [c["heldout_learned"]["success"] for c in a2["checkpoints"] if "heldout_learned" in c]
        rows.append({"seed": s, "ordinary_success_identical": ours == theirs, "learned_success_identical": ours_l == theirs_l,
                     "ours": ours, "a2": theirs})
    return rows


def fmt(c, d=2):
    if not c or c.get("mean") is None:
        return "—"
    if c.get("lo") is None:
        return f"{c['mean']:.{d}f}"
    return f"{c['mean']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}]"


def main():
    D = load()
    arms = arm_table(D)
    con = {t: {f"{a}:{pa} - {b}:{pb}": {"label": lab, **paired(D, t, a, pa, b, pb),
                                          "success": paired(D, t, a, pa, b, pb, "success"),
                                          "return": paired(D, t, a, pa, b, pb, "return"),
                                          "auc": paired(D, t, a, pa, b, pb, stat=lambda r, p, k: auc(r, p))}
               for a, pa, b, pb, lab in CONTRASTS
               if a in D.get(t, {}) and b in D.get(t, {})} for t in D}
    # family split on markov: seeds 0-4 = REHAB-A's development families 0-4, seeds >= 5 = families never used before
    split = {}
    for lab, keep in (("dev_families_0_4", lambda s: s < 5), ("new_families_5plus", lambda s: s >= 5)):
        Dm = {"markov": {a: {s: r for s, r in v.items() if keep(s)} for a, v in D.get("markov", {}).items()}}
        split[lab] = {f"{a}:{pa} - {b}:{pb}": {"label": l, **paired(Dm, "markov", a, pa, b, pb),
                                                 "return": paired(Dm, "markov", a, pa, b, pb, "return")}
                      for a, pa, b, pb, l in CONTRASTS if a in Dm["markov"] and b in Dm["markov"]}
    summ = {"n_cells": sum(len(s) for t in D.values() for s in t.values()), "arms": arms, "contrasts": con,
            "markov_family_split": split,
            "rex_criteria": rex_criteria(D), "governed_vs_ungoverned": equivalence(D), "a2_replication": a2_replication(D)}
    atomic_json(os.path.join(BASE, "summary.json"), summ)
    L = ["# CAM-REHAB-C1 tables (generated by cam_rehab/C/scripts/analyze_c1.py from raw result files)", "",
         "Normalised return (0 = uniform random proposal choice, 1 = true-model planner) on sealed held-out episodes "
         "after the last learning block; mean [95 % t-interval] over seeds; two-regime tasks average the regimes.", ""]
    for t in TASKS:
        if t not in arms:
            continue
        L += [f"## {t}", "", "| arm | n | ordinary | learned (full authority) | param_init | raw return (ordinary) | "
              "raw return (learned) | success (ordinary) | AUC ordinary | alpha>0 | drift |",
              "|---|---:|---|---|---|---|---|---|---|---|---|"]
        for a, row in sorted(arms[t].items()):
            g = lambda p, k="norm_return", d=2: fmt(row.get(p, {}).get(k), d) if p in row else "—"   # noqa: E731
            L.append(f"| {a} | {row['n']} | {g('ordinary')} | {g('learned')} | {g('param_init')} | "
                     f"{g('ordinary', 'return', 3)} | {g('learned', 'return', 3)} | "
                     f"{g('ordinary', 'success')} | {g('ordinary', 'auc_norm_return')} | {fmt(row.get('alpha_pos_frac'))} | "
                     f"{fmt(row.get('drift_total'))} |")
        L += ["", "| contrast (paired) | n | Δ normalised return | Δ raw return | Δ success | Δ AUC |",
              "|---|---:|---|---|---|---|"]
        for k, c in con.get(t, {}).items():
            L.append(f"| {c['label']} (`{k}`) | {c['n']} | {fmt(c)} | {fmt(c['return'], 3)} | {fmt(c['success'])} | "
                     f"{fmt(c['auc'])} |")
        L.append("")
    L += ["## REX-CAM registered criteria (SYN-SIMPLE §7)", "", "```", json.dumps(summ["rex_criteria"], indent=1,
                                                                                    default=str)[:6000], "```", ""]
    L += ["## governed vs ungoverned (rehab, markov)", "", "```", json.dumps(summ["governed_vs_ungoverned"]), "```",
          "", "## A2 cross-check (cam_live, REHAB-A's exact evaluator)", "", "```",
          json.dumps(summ["a2_replication"]), "```"]
    with open(os.path.join(BASE, "TABLES.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"{summ['n_cells']} cells; tables -> {os.path.join(BASE, 'TABLES.md')}")


if __name__ == "__main__":
    main()
