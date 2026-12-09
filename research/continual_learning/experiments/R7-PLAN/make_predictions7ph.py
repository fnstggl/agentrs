"""Writes reviews/R7/PREDICTIONS_PH.json (POST HOC R7-DEC-1 predictions). Run ONCE before the R7-*-PH manifests are
registered; NEVER rerun. Seen before freezing: partial R7-CONF-EB4 sealed results (about 140 / 180 cells) and the
exploratory dev-seed diagnostic experiments/R7-PLAN/logs/diag_routes_dev.txt (dev seeds 2000-2010)."""
import json, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "reviews", "R7", "PREDICTIONS_PH.json")
assert not os.path.exists(OUT), "frozen: never rerun"
P = []
def cmp(i, a, b, cat, mean, primary=False, note=""):
    P.append({"id": i, "family": "EB4PH", "type": "paired_difference", "a": a, "b": b, "predicted_category": cat,
              "predicted_mean": mean, "primary": primary,
              "statement": f"{a} - {b}: {cat} (point forecast {mean:+.3f})" + (f"; {note}" if note else "")})
cmp("P-R7PH-1", "2M-routeL-ph", "cand-mech-layout", "advantage", 0.017, True,
    "re-tuned on 10 dev seeds, routeL no longer merges mechanisms and beats the mechanism learner "
    "(diagnostic, dev seeds 2000-2010, tau 0.8: +0.017, sd 0.007, 11/11 seeds)")
cmp("P-R7PH-2", "2M-replayLx2-ph", "cand-mech-layout", "tie", 0.005, True,
    "a layout-given replay with enough optimisation reaches the mechanism learner")
cmp("P-R7PH-3", "2M-routeL-ph", "2M-replayL", "advantage", 0.035, True)
cmp("P-R7PH-4", "cand-mech-layout", "2M-replayL", "advantage", 0.02, False, "third replication of the R6 margin")
cmp("P-R7PH-5", "2M-routeL-ph", "2M-replayLx2-ph", "tie", 0.01)
cmp("P-R7PH-6", "2M-replayLx2-ph", "2M-replayL", "advantage", 0.03)
doc = {"frozen_by": "R7-EB4 (coordinator), POST HOC R7-DEC-1",
       "frozen_at_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
       "seen_before_freezing": ["partial R7-CONF-EB4 sealed results (about 140 of 180 cells)",
                                "experiments/R7-PLAN/logs/diag_routes_dev.txt (exploratory, dev seeds 2000-2010)"],
       "categories": json.load(open(os.path.join(os.path.dirname(OUT), "PREDICTIONS.json")))["categories"],
       "notation": "as reviews/R7/PREDICTIONS.json; family EB4PH = R7-CONF-EB4PH",
       "judging": "as reviews/R7/PREDICTIONS.json; Holm over the 3 primary predictions of this file",
       "predictions": P}
with open(OUT, "w") as f:
    json.dump(doc, f, indent=1)
print(len(P), "post-hoc predictions ->", OUT)
