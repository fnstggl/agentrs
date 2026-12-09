"""Writes reviews/R7/PREDICTIONS.json (R7-EB4 frozen predictions). Run ONCE before registration (2026-12-09);
NEVER rerun: the file carries a timestamp and its sha256 is pinned in reviews/R7/PLAN.md and every R7-CONF manifest.
Comparisons name manifest config labels: "a - b" is the paired difference of config a minus config b."""
import json, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "reviews", "R7", "PREDICTIONS.json")
assert not os.path.exists(OUT), "frozen: never rerun"
P = []
def cmp(i, fam, a, b, cat, mean, primary=False, note=""):
    P.append({"id": i, "family": fam, "type": "paired_difference", "a": a, "b": b, "predicted_category": cat,
              "predicted_mean": mean, "primary": primary,
              "statement": f"{a} - {b}: {cat} (point forecast {mean:+.3f})" + (f"; {note}" if note else "")})
def bytes_(i, fam, a, op, budget_mib, statement):
    P.append({"id": i, "family": fam, "type": "bytes_all_seeds", "a": a, "op": op, "budget_bytes": budget_mib << 20,
              "predicted_category": "yes", "predicted_mean": None, "primary": False, "statement": statement})
# ---- E-B4 calib (R7-CONF-EB4, 20 seeds, 2 MiB) ----
cmp("P-R7-C1", "EB4", "cand-mech-layout", "2M-replayL", "advantage", 0.028, True,
    "replication of R6's +0.028 [0.016, 0.040] on 20 new seeds")
cmp("P-R7-C2", "EB4", "cand-mech-layout", "2M-knnL", "advantage", 0.037, True)
cmp("P-R7-C3", "EB4", "cand-mech-layout", "2M-derppL", "advantage", 0.045, True)
cmp("P-R7-C4", "EB4", "cand-mech-layout", "2M-replayLx", "tie", 0.015, True,
    "more optimisation for the layout-given replay closes about half the gap")
cmp("P-R7-C5", "EB4", "2M-routeL", "2M-pooledL", "advantage", 0.95, True,
    "separate statistics per cue-discovered route are what makes exact ridge work on E-B4")
cmp("P-R7-C6", "EB4", "2M-routeL", "cand-mech-layout", "advantage", 0.02, True,
    "cue-routed exact ridge reaches the mechanism learner without change detection, versions from outcomes, "
    "merges or an archive (dev-seed-7 probe: +0.033 at tau 0.8)")
cmp("P-R7-C7", "EB4", "2M-routeL", "2M-replayL", "advantage", 0.05, True)
cmp("P-R7-C8", "EB4", "diag-mech-norefit", "cand-mech-layout", "tie-equivalent", 0.0, False,
    "the archive-backed refits (parent-set backfill, re-split, merge rounds) do not matter on E-B4")
cmp("P-R7-C9", "EB4", "2M-replayLx", "2M-replayL", "tie", 0.01)
cmp("P-R7-C10", "EB4", "2M-derppL", "2M-replayL", "tie", -0.015)
cmp("P-R7-C11", "EB4", "cand-mech-layout", "2M-replay", "advantage", 0.20, False, "replication of R6's +0.202")
bytes_("P-R7-C12", "EB4", "cand-mech-layout", "<=", 2, "mech-layout max measured bytes <= 2 MiB in all 20 seeds")
bytes_("P-R7-C13", "EB4", "2M-routeL", "<=", 2, "routeL max measured bytes <= 2 MiB in all 20 seeds")
# ---- E-B4 hard_cue (R7-CONF-EB4H, 10 seeds, 2 MiB) ----
cmp("P-R7-H1", "EB4H", "cand-mech-layout", "2M-replayL", "tie", 0.005, True,
    "with a weak cue every routed learner is limited by the cue's routing error")
cmp("P-R7-H2", "EB4H", "2M-routeL", "cand-mech-layout", "tie", 0.0, True,
    "versions discovered from outcomes do not beat versions discovered from the cue alone")
cmp("P-R7-H3", "EB4H", "2M-routeL", "2M-pooledL", "advantage", 0.8)
cmp("P-R7-H4", "EB4H", "cand-mech-layout", "2M-replay", "advantage", 0.15)
bytes_("P-R7-H5", "EB4H", "cand-mech-layout", "<=", 2, "mech-layout max measured bytes <= 2 MiB in all 10 seeds")
# ---- E-B4 long stream (R7-CONF-EB4LONG, 10 seeds, 1 MiB and 16 MiB) ----
bytes_("P-R7-L1", "EB4LONG", "cand-mech-layout", ">", 2,
       "mech-layout max measured bytes > 2 MiB in every seed (its raw archive grows with the stream)")
bytes_("P-R7-L2", "EB4LONG", "cand-mech-layout", "<=", 16, "mech-layout max measured bytes <= 16 MiB in all 10 seeds")
cmp("P-R7-L3", "EB4LONG", "cand-mech-layout", "16M-replayL", "reversed", -0.02, True,
    "with 12x more data the layout-given replay reaches the ceiling and passes the mechanism learner "
    "(dev-seed-7 probe: 0.947 vs 0.969)")
cmp("P-R7-L4", "EB4LONG", "1M-routeL", "1M-replayL", "tie", 0.0, True,
    "at a budget that binds the replay buffer (about a quarter of the stream) both stay near the ceiling")
cmp("P-R7-L5", "EB4LONG", "1M-routeL", "cand-mech-layout", "advantage", 0.02, False,
    "constant-memory exact statistics at 1 MiB beat the archive-based learner at up to 16 MiB")
cmp("P-R7-L6", "EB4LONG", "1M-replayL", "16M-replayL", "tie", -0.005)
cmp("P-R7-L7", "EB4LONG", "1M-knnL", "16M-knnL", "tie", -0.01)
cmp("P-R7-L8", "EB4LONG", "16M-routeL", "1M-routeL", "tie", 0.005)
doc = {"frozen_by": "R7-EB4 (coordinator)", "frozen_at_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
       "seen_before_freezing": [
           "reviews/R6/REPORT.md and reviews/R5/REPORT.md (all sealed R5 / R6 results)",
           "experiments/R7-PLAN/logs/probe_dev7_{calib,long_rest,long_mech,hard_cue}.txt (unregistered dev-seed-7 "
           "in-process probes; no sealed R7 data existed)"],
       "categories": {"advantage": "lo > 0", "reversed": "hi < 0", "tie-equivalent": "-0.02 <= lo and hi <= 0.02",
                      "tie-inconclusive": "neither of the above", "tie": "tie-equivalent or tie-inconclusive"},
       "notation": "a - b: paired difference of manifest config a minus config b over the family's sealed seeds "
                   "(primary score C.final_mean); bytes_all_seeds: the measured max state bytes (famx bytes_max) of "
                   "config a compared with budget_bytes in every seed",
       "judging": "held iff the observed category equals the predicted one ('tie' matches either tie subtype); "
                  "point forecasts are informational only; 'primary' predictions enter the Holm adjustment "
                  "(two-sided paired t, reported as an extra column)",
       "predictions": P}
with open(OUT, "w") as f:
    json.dump(doc, f, indent=1)
print(len(P), "predictions,", sum(p["primary"] for p in P), "primary ->", OUT)
