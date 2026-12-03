"""Summarise FeedbackLab batches (docs/RF.md section 4).

    python cam_live/docs/evidence/RF/summarise_rf.py <tag> [<tag> ...] > summary_<tag>.json

Reads ``<tag>_*.json`` next to this file. Per arm: mean over seeds of the expected verified value of the chosen
actions (truth; never visible to the learner) overall and by thirds of the objective, the verified total, the share of
interventions on misleading (bait) channels, the decision at which the consequence value first had authority, the
learned weights; and per seed the paired difference to ``current`` (same world, same seeds), with a t interval over
seeds (few seeds: read the per-seed values).
"""
import glob
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}


def t_interval(xs):
    n = len(xs)
    if n < 2:
        return {"mean": xs[0] if xs else None, "lo": None, "hi": None, "n": n}
    m, sd = statistics.mean(xs), statistics.stdev(xs)
    h = T975.get(n - 1, 2.0) * sd / math.sqrt(n)
    return {"mean": round(m, 3), "lo": round(m - h, 3), "hi": round(m + h, 3), "n": n}


def load(tag):
    """``tag`` may join several batches of one condition with '+' (e.g. resp600+resp600b)."""
    runs = []
    for t in tag.split("+"):
        for f in sorted(glob.glob(os.path.join(HERE, f"{t}_*.json")) + glob.glob(os.path.join(HERE, f"{t}.json"))):
            runs += json.load(open(f))["runs"]
    return runs


def last_k(r, k=200):
    rows = r["rows"][-k:]
    return sum(x[0] for x in rows) / max(1, len(rows))


def summarise(tag):
    runs = load(tag)
    by = {(r["arm"], r["seed"]): r for r in runs}
    arms = sorted({r["arm"] for r in runs}, key=lambda a: ["current", "observe", "fixed", "frozen", "learned",
                                                           "learned_forced", "learned_meta"].index(a))
    seeds = sorted({r["seed"] for r in runs})
    out = {"tag": tag, "seeds": seeds, "decisions": runs[0]["decisions"] if runs else 0,
           "learner": runs[0].get("learner") if runs else None, "arms": {}}
    for a in arms:
        rs = [by[(a, s)] for s in seeds if (a, s) in by]
        row = {"n": len(rs), "truth_mean": t_interval([r["truth_mean"] for r in rs]),
               "truth_by_third": [round(statistics.mean(r["truth_by_third"][j] for r in rs), 3) for j in range(3)],
               "truth_last200": t_interval([last_k(r) for r in rs]),
               "verified_total": t_interval([r["verified_total"] for r in rs]),
               "bait_share_of_acts": t_interval([r["bait_share_of_acts"] or 0.0 for r in rs]),
               "per_seed_truth_last200": {r["seed"]: round(last_k(r), 3) for r in rs}}
        if a != "current":
            d = [last_k(by[(a, s)]) - last_k(by[("current", s)]) for s in seeds if (a, s) in by and
                 ("current", s) in by]
            dv = [by[(a, s)]["verified_total"] - by[("current", s)]["verified_total"] for s in seeds
                  if (a, s) in by and ("current", s) in by]
            row["minus_current_truth_last200"] = t_interval(d)
            row["minus_current_verified_total"] = t_interval(dv)
        vp = [r.get("value_prediction") for r in rs if r.get("value_prediction")]
        if vp:
            row["value_prediction_concordance"] = t_interval([v["kendall_tau_b_like"] for v in vp
                                                              if v.get("kendall_tau_b_like") is not None])
            row["value_prediction_concordance_second_half"] = t_interval(
                [v["kendall_second_half"] for v in vp if v.get("kendall_second_half") is not None])
        if any("hub" in r for r in rs):
            row["first_authority_at"] = {r["seed"]: r.get("first_authority_at") for r in rs}
            row["learned_weights"] = {r["seed"]: {k: round(v, 3) for k, v in (r.get("learned_weights") or {}).items()}
                                      for r in rs}
            row["authority_end"] = {r["seed"]: r["hub"]["authority"]["authority"] for r in rs}
            row["learned_agreement"] = {r["seed"]: (r["hub"]["authority"].get("learned_agreement") or {}).get("mean")
                                        for r in rs}
            row["controls_beaten"] = {r["seed"]: r["hub"]["authority"].get("controls_beaten") for r in rs}
            row["revoked"] = {r["seed"]: r["hub"]["authority"].get("revoked") for r in rs}
        out["arms"][a] = row
    # the directive's distinctions (section 15), paired by seed on the same worlds
    pairs = {}
    for a, b in (("learned", "observe"), ("learned_forced", "observe"), ("learned", "frozen"),
                 ("learned_forced", "frozen"), ("learned", "fixed"), ("learned_forced", "fixed"),
                 ("observe", "current"), ("learned_meta", "learned"), ("learned_forced", "learned")):
        d = [last_k(by[(a, s)]) - last_k(by[(b, s)]) for s in seeds if (a, s) in by and (b, s) in by]
        if d:
            pairs[f"{a}_minus_{b}_truth_last200"] = t_interval(d)
    out["paired"] = pairs
    return out


if __name__ == "__main__":
    json.dump([summarise(t) for t in sys.argv[1:]], sys.stdout, indent=1)
