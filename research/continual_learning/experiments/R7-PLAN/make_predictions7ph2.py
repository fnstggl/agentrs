"""Writes reviews/R7/PREDICTIONS_PH2.json (POST HOC R7-DEC-2 predictions). Run ONCE before R7-CONF-EB4HPH /
R7-CONF-EB4LONGPH are registered; NEVER rerun. Seen before freezing: every R7-CONF-EB4, -EB4H and -EB4PH sealed result;
5 / 120 R7-CONF-EB4LONG cells existed but were not looked at."""
import json, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "reviews", "R7", "PREDICTIONS_PH2.json")
assert not os.path.exists(OUT), "frozen: never rerun"
P = []
def cmp(i, fam, a, b, cat, mean, primary=False, note=""):
    P.append({"id": i, "family": fam, "type": "paired_difference", "a": a, "b": b, "predicted_category": cat,
              "predicted_mean": mean, "primary": primary,
              "statement": f"{a} - {b}: {cat} (point forecast {mean:+.3f})" + (f"; {note}" if note else "")})
cmp("P-R7PH2-1", "EB4H", "2M-routeL-ph", "cand-mech-layout", "tie", -0.01, True,
    "without route merges, cue-discovered versions match outcome-discovered ones under a weak cue (H2's reversal "
    "was routeL's tau-1.1 merges, not the weak cue)")
cmp("P-R7PH2-2", "EB4H", "2M-routeL-ph", "2M-routeL", "advantage", 0.02)
cmp("P-R7PH2-3", "EB4LONG", "1M-routeL-ph", "1M-routeL", "advantage", 0.03, True,
    "the registered tau 1.1 merges mechanisms on the long stream too")
cmp("P-R7PH2-4", "EB4LONG", "1M-routeL-ph", "cand-mech-layout", "advantage", 0.02, True,
    "at 1 MiB, constant memory, ahead of the archive-based learner at up to 16 MiB")
cmp("P-R7PH2-5", "EB4LONG", "1M-routeL-ph", "1M-replayL", "tie", 0.0, True)
cmp("P-R7PH2-6", "EB4LONG", "16M-routeL-ph", "16M-replayL", "tie", 0.0)
doc = {"frozen_by": "R7-EB4 (coordinator), POST HOC R7-DEC-2",
       "frozen_at_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
       "seen_before_freezing": ["all R7-CONF-EB4 / -EB4H / -EB4PH sealed results (hard_cue: routeL tau 1.1 - "
                                "mech-layout -0.031 [-0.052, -0.010])", "5 / 120 R7-CONF-EB4LONG cells existed, not read"],
       "categories": json.load(open(os.path.join(os.path.dirname(OUT), "PREDICTIONS.json")))["categories"],
       "notation": "as reviews/R7/PREDICTIONS.json; the -ph configs run in R7-CONF-EB4HPH / R7-CONF-EB4LONGPH on the SAME "
                   "sealed namespaces as R7-CONF-EB4H / R7-CONF-EB4LONG, so they pair seed by seed with the registered arms",
       "judging": "as reviews/R7/PREDICTIONS.json; Holm over the 4 primary predictions of this file",
       "predictions": P}
with open(OUT, "w") as f:
    json.dump(doc, f, indent=1)
print(len(P), "post-hoc (R7-DEC-2) predictions ->", OUT)
