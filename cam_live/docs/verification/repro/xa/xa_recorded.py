"""XA stage measures on what CAM actually computed and recorded (no model re-run).

Workshop (LA's runs7 / runs10, Qwen3-4B + 50m core, calibrated_residual and backbone_prior arms, world seeds 0-2,
cooldown 150 s): every candidate of every decision gets its evaluation-only oracle value (hidden expected units /
the world's best, cooldown-aware); each recorded per-candidate signal (backbone prior, LA's Q / Q_raw / V, the
declared unit prediction, the consequence head, the goal evaluator, the policy head, imagination, VOI) is ranked
against it within the decision (pairwise accuracy, Spearman), on all candidates and on runs only; oracle-free
history baselines computed from the run's own realised outcomes (what a learner could know) are ranked alike.
Candidate generation: how often the best feasible action (all 20 station x recipe runs, cooldown-aware) is absent
from the offered set. Spread: within-decision vs between-decision variation of every signal.

Live (attempts 5 and the 6 snapshot, Ornith): spreads, Q decomposition by family, prior gap.

    python xa_recorded.py OUT.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from xa_common import (WS_RUNS, Oracle, boot_mean, decision_logs, load_ds, rank_summary,  # noqa: E402
                       run_meta)

EXTRA = ("prior_logp", "cq_p_ok", "cq_p_new", "cq_p_refused", "q_goal", "value_net", "eval_logit", "policy_logit",
         "imagined_value_mean", "info_gain_nats", "content_ig", "voi_net", "expected_magnitude", "novelty_logp")
LA_KEYS = ("pi0", "Q", "Q_raw", "V")


def cand_signals(c, i, la):
    s = {}
    ex = c.get("extras") or {}
    for k in EXTRA:
        v = ex.get(k)
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            s[k] = float(v)
    if la:
        for k in LA_KEYS:
            if la.get(k) is not None and i < len(la[k]):
                s["la_" + k] = float(la[k][i])
        f = (la.get("features") or [{}] * (i + 1))[i] or {}
        for k, v in f.items():
            s["x:" + k] = float(v)
        coef = la.get("coef") or {}
        for k, v in f.items():
            if k in coef:
                s["wx:" + k] = float(v) * float(coef[k])
    for p in c.get("predictions") or []:
        m = p["query"]["metric"]
        key = "pred:" + ("workshop.units.from" if m.startswith("workshop.units.from.") else m)
        s[key] = float(p["dist"]["mean"])
        if m.startswith("workshop.units.from."):
            s["pred_epi:units.from"] = float(p["dist"].get("epistemic_std") or 0.0)
    return s


def units_of(row):
    for o in row["obs"]:
        for n, v in o["q"]:
            if n == "workshop.units":
                return float(v)
    return 0.0 if row["status"] == "failed" else None


class History:
    """Oracle-free baselines from the run's own realised outcomes: mean units of the same station x recipe, then of
    the station, then of all runs (in the objective / over the lifetime of the store); reads 0."""

    def __init__(self):
        self.life = defaultdict(list)
        self.obj = defaultdict(list)
        self.last_run = {}

    def new_objective(self):
        self.obj = defaultdict(list)
        self.last_run = {}

    @staticmethod
    def _est(h, st, rc):
        if h[(st, rc)]:
            return float(np.mean(h[(st, rc)]))
        sv = [u for (s, _), us in h.items() for u in us if s == st]
        if sv:
            return float(np.mean(sv))
        allv = [u for us in h.values() for u in us]
        return float(np.mean(allv)) if allv else 1.0

    def est(self, op, args, now, which, cooldown=0.0):
        if op != "workshop.run":
            return 0.0
        st, rc = args.get("station"), args.get("recipe")
        v = self._est(self.obj if which == "obj" else self.life, st, rc)
        if cooldown and st in self.last_run and now - self.last_run[st] < cooldown:
            return 0.0
        return v

    def observe(self, row, now):
        a = row["chosen"]
        if a["operation"] != "workshop.run":
            return
        if row["status"] in ("ok", "failed"):
            self.last_run[a["arguments"].get("station")] = now
            u = units_of(row)
            if u is not None:
                k = (a["arguments"].get("station"), a["arguments"].get("recipe"))
                self.life[k].append(u)
                self.obj[k].append(u)


def spreads(dec_sigs):
    """dec_sigs: list of {signal: [values over candidates]} -> per signal: mean within-decision sd, sd of the decision
    means, their ratio, median within-decision range."""
    acc = defaultdict(lambda: {"w": [], "m": [], "r": []})
    for d in dec_sigs:
        for k, v in d.items():
            v = [x for x in v if x is not None]
            if len(v) < 2:
                continue
            acc[k]["w"].append(float(np.std(v)))
            acc[k]["m"].append(float(np.mean(v)))
            acc[k]["r"].append(float(np.ptp(v)))
    out = {}
    for k, a in acc.items():
        sb = float(np.std(a["m"])) if len(a["m"]) > 1 else 0.0
        sw = float(np.mean(a["w"]))
        out[k] = {"within_sd": sw, "between_sd": sb, "within_over_between": (sw / sb) if sb > 0 else None,
                  "median_range": float(np.median(a["r"])), "n": len(a["w"])}
    return out


def workshop(names):
    res = {"per_run": {}, "pooled": {}}
    pooled_rank = defaultdict(lambda: {"all": [], "runs": []})
    pooled_cov = defaultdict(list)
    pooled_dec = []
    for name in names:
        meta = run_meta(name)
        orc = Oracle(int(meta["world_seed"]), float(meta.get("cooldown_s") or 0.0))
        cd = float(meta.get("cooldown_s") or 0.0)
        ds = load_ds(name)
        logs = decision_logs(name)
        hist = History()
        rank = defaultdict(lambda: {"all": [], "runs": []})
        cov = defaultdict(list)
        dec_sigs = []
        cur_obj = None
        for row in sorted(ds["rows"], key=lambda r: (r["ts"], r["exp_id"])):
            if row["objective_id"] != cur_obj:
                cur_obj = row["objective_id"]
                orc.reset()
                hist.new_objective()
            d = logs.get(row["decision_id"])
            now = row["started"] or row["ts"]
            if d is None or not d.get("candidates"):
                orc.observe(row, now)
                hist.observe(row, now)
                continue
            la = ((d.get("diagnostics") or {}).get("selection") or {}).get("la")
            cands = d["candidates"]
            ora = [orc.value(c["action"]["operation"], c["action"]["arguments"] or {}, now) for c in cands]
            sigs = [cand_signals(c, i, la) for i, c in enumerate(cands)]
            for i, c in enumerate(cands):
                op, args = c["action"]["operation"], c["action"]["arguments"] or {}
                sigs[i]["hist_obj"] = hist.est(op, args, now, "obj")
                sigs[i]["hist_life"] = hist.est(op, args, now, "life")
                sigs[i]["hist_life_cd"] = hist.est(op, args, now, "life", cd)
                sigs[i]["hist_obj_cd"] = hist.est(op, args, now, "obj", cd)
                sigs[i]["is_run"] = 1.0 if op == "workshop.run" else 0.0
                sigs[i]["probability"] = float((d.get("probabilities") or [0] * len(cands))[i])
            keys = set().union(*[s.keys() for s in sigs])
            runs = [i for i, c in enumerate(cands) if c["action"]["operation"] == "workshop.run"]
            dsig = {}
            for k in keys:
                if all(k in s for s in sigs):
                    v = [s[k] for s in sigs]
                    rank[k]["all"].append((v, ora))
                    dsig[k] = v
                if len(runs) >= 2 and all(k in sigs[i] for i in runs):
                    rank[k]["runs"].append(([sigs[i][k] for i in runs], [ora[i] for i in runs]))
            rank["oracle"]["all"].append((ora, ora))
            dec_sigs.append(dsig)
            # candidate generation coverage
            fb = orc.feasible_best(now)
            bis = max(ora)
            cov["best_feasible_absent"].append(float(bis < fb - 1e-9))
            cov["best_in_set_over_feasible"].append(bis / fb if fb > 0 else None)
            cov["n_candidates"].append(len(cands))
            cov["n_runs_offered"].append(len(runs))
            cov["distinct_runs_offered"].append(len({(cands[i]["action"]["arguments"] or {}).get("station", "") + "/" +
                                                     (cands[i]["action"]["arguments"] or {}).get("recipe", "")
                                                     for i in runs}))
            # the history-best feasible run (what an oracle-free learner from this run's own outcomes would prefer)
            allruns = [(s, r) for (s, r) in orc.ev]
            hb = max(allruns, key=lambda k: hist.est("workshop.run", {"station": k[0], "recipe": k[1]}, now, "life", cd))
            offered = {((cands[i]["action"]["arguments"] or {}).get("station"),
                        (cands[i]["action"]["arguments"] or {}).get("recipe")) for i in runs}
            cov["history_best_absent"].append(float(hb not in offered))
            cov["history_best_oracle_value"].append(orc.value("workshop.run", {"station": hb[0], "recipe": hb[1]}, now))
            pr = d.get("probabilities") or []
            cov["chosen_quality"].append(float(sum(p * v for p, v in zip(pr, ora))) / fb if fb > 0 else None)
            pi0 = (la or {}).get("pi0")
            if pi0:
                cov["prior_quality"].append(float(sum(p * v for p, v in zip(pi0, ora))) / fb if fb > 0 else None)
                cov["kl"].append(float(la.get("kl") or 0.0))
                cov["kl_budget"].append(float(la.get("kl_budget") or 0.0))
                if len(pi0) == len(pr):
                    cov["tv_rule_vs_prior"].append(0.5 * sum(abs(a - b) for a, b in zip(pr, pi0)))
            orc.observe(row, now)
            hist.observe(row, now)
        rr = {k: {"all": rank_summary(v["all"]), "runs": rank_summary(v["runs"])} for k, v in rank.items()}
        cc = {k: boot_mean(v) for k, v in cov.items()}
        res["per_run"][name] = {"world_seed": meta["world_seed"], "arm": meta["arm"], "rank": rr, "coverage": cc,
                                "spread": spreads(dec_sigs)}
        for k, v in rank.items():
            pooled_rank[k]["all"] += v["all"]
            pooled_rank[k]["runs"] += v["runs"]
        for k, v in cov.items():
            pooled_cov[k] += v
        pooled_dec += dec_sigs
    res["pooled"] = {"rank": {k: {"all": rank_summary(v["all"]), "runs": rank_summary(v["runs"])}
                              for k, v in pooled_rank.items()},
                     "coverage": {k: boot_mean(v) for k, v in pooled_cov.items()},
                     "spread": spreads(pooled_dec)}
    return res


def live(name):
    logs = decision_logs(name)
    dec_sigs, qdec, gaps, flips, fam = [], [], [], [], defaultdict(list)
    for did, d in logs.items():
        la = ((d.get("diagnostics") or {}).get("selection") or {}).get("la")
        cands = d.get("candidates") or []
        if not la or len(cands) < 2:
            continue
        sigs = [cand_signals(c, i, la) for i, c in enumerate(cands)]
        keys = set().union(*[s.keys() for s in sigs])
        dec_sigs.append({k: [s[k] for s in sigs] for k in keys if all(k in s for s in sigs)})
        q = np.array(la["Q_raw"], float)
        lp = np.log(np.maximum(np.array(la["pi0"], float), 1e-300))
        o = np.sort(lp)[::-1]
        gaps.append(float(o[0] - o[1]))
        qdec.append(float(np.ptp(q)))
        # would Q_raw, unshrunk, at alpha=4 in units of sigma, change the argmax?
        v = np.clip(q / max(float(la.get("sigma") or 1.0), 1e-9), -4, 4)
        flips.append(float(np.argmax(lp + 4 * v) != np.argmax(lp)))
        coef = la.get("coef") or {}
        feats = la.get("features") or []
        for f in set().union(*[set(x) for x in feats]):
            vals = [x.get(f, 0.0) * float(coef.get(f, 1.0 if f not in coef else coef[f])) for x in feats]
            fam[f].append(float(np.ptp(vals)))
    return {"decisions": len(dec_sigs), "spread": spreads(dec_sigs),
            "Q_raw_range": boot_mean(qdec), "Q_raw_range_median": float(np.median(qdec)) if qdec else None,
            "prior_gap_top2_median": float(np.median(gaps)) if gaps else None,
            "argmax_changed_unshrunk_alpha4": float(np.mean(flips)) if flips else None,
            "feature_range_median": {f: float(np.median(v)) for f, v in fam.items()}}


def main(out):
    res = {"workshop": workshop(WS_RUNS), "live": {n: live(n) for n in ("live_a5", "live_a6s1")}}
    json.dump(res, open(out, "w"), indent=1, default=float)
    P = res["workshop"]["pooled"]
    show = ("oracle", "hist_life_cd", "hist_life", "hist_obj_cd", "hist_obj", "is_run", "prior_logp", "la_pi0",
            "la_Q", "la_Q_raw", "x:workshop.units.from.{action}", "pred:workshop.units.from", "q_goal",
            "cq_p_ok", "cq_p_new", "policy_logit", "eval_logit", "imagined_value_mean", "voi_net", "probability")
    for k in show:
        if k in P["rank"]:
            a, r = P["rank"][k]["all"], P["rank"][k]["runs"]
            print(f"{k:34s} all acc {a['pairwise_acc_pooled'] or float('nan'):.3f} sp {a['spearman']['mean'] or float('nan'):+.3f} | "
                  f"runs acc {r['pairwise_acc_pooled'] or float('nan'):.3f} sp {r['spearman']['mean'] or float('nan'):+.3f} (pairs {r['pairs']})")
    print(json.dumps({k: round(v["mean"], 3) if v["mean"] is not None else None for k, v in P["coverage"].items()}))
    for k in ("la_Q", "x:workshop.units.from.{action}", "pred:workshop.units.from", "prior_logp", "cq_p_ok", "hist_life"):
        if k in P["spread"]:
            print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in P["spread"][k].items()})
    for n, v in res["live"].items():
        print(n, v["decisions"], "Q_raw range median", v["Q_raw_range_median"], "prior gap", v["prior_gap_top2_median"],
              "flip", v["argmax_changed_unshrunk_alpha4"])


if __name__ == "__main__":
    main(sys.argv[1])
