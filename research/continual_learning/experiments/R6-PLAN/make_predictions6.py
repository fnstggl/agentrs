"""Writes reviews/R6/PREDICTIONS.json (R6-CONFIRM frozen predictions). Run ONCE before registration (2026-12-09);
NEVER rerun: the file carries a timestamp and its sha256 is pinned in PLAN.md and every R6 manifest."""
import json, time
P = []
def cmp(i, fam, cand, comp, cat, mean, primary=False, note=""):
    P.append({"id": i, "family": fam, "type": "paired_difference", "candidate": cand, "comparator": comp,
              "predicted_category": cat, "predicted_mean": mean, "primary": primary,
              "statement": f"{cand} - {comp}: {cat} (point forecast {mean:+.3f})" + (f"; {note}" if note else "")})
def other(i, fam, typ, arm, cat, statement):
    P.append({"id": i, "family": fam, "type": typ, "candidate": arm, "comparator": None,
              "predicted_category": cat, "predicted_mean": None, "primary": False, "statement": statement})
# E-B4
cmp("P-R6-EB4-1", "EB4", "mech-layout", "replay@1M", "advantage", 0.15)
cmp("P-R6-EB4-2", "EB4", "mech-layout", "replay@2M", "advantage", 0.15, True,
    "replay's buffer already exceeds the 2,560-row stream at 1 MiB, so 2 MiB adds nothing it can use")
cmp("P-R6-EB4-3", "EB4", "mech-layout", "best_sized@2M", "advantage", 0.15)
other("P-R6-EB4-4", "EB4", "within_budget", "mech-layout", "yes", "mech-layout max bytes <= 2 MiB in all 10 seeds")
cmp("P-R6-EB4-5", "EB4", "mech-layout", "replayL@2M", "tie", 0.01, True,
    "F2: the schema-matched replay closes most of the gap (the gain is the declared layout, not the operator)")
cmp("P-R6-EB4-6", "EB4", "mech-layout", "best_schema@2M", "tie", -0.01)
cmp("P-R6-EB4-7", "EB4", "replayL", "replay@1M", "advantage", 0.12, note=
    "the layout alone is worth >= 0.10 to the same replay learner")
# E-B3
cmp("P-R6-EB3-1", "EB3", "crisp-design-schema", "ridge@1M", "advantage", 0.09)
cmp("P-R6-EB3-2", "EB3", "crisp-posthoc100-schema", "ridge@1M", "advantage", 0.09)
cmp("P-R6-EB3-3", "EB3", "crisp-design-schema", "ridge@4M", "advantage", 0.08, True)
cmp("P-R6-EB3-4", "EB3", "crisp-posthoc100-schema", "ridge@4M", "advantage", 0.08, True)
cmp("P-R6-EB3-5", "EB3", "crisp-design-schema", "ridgeL@4M", "tie", 0.02, True,
    "ridgeL at 4 MiB (D ~ 102, F ~ 721) has about the function class of CRISP's global tensor block")
cmp("P-R6-EB3-6", "EB3", "crisp-posthoc100-schema", "ridgeL@4M", "tie", 0.02, True)
cmp("P-R6-EB3-7", "EB3", "v0p_schema", "ridge@8M", "advantage", 0.05, True)
cmp("P-R6-EB3-8", "EB3", "v0p_schema", "ridgeL@8M", "tie", -0.01, True)
cmp("P-R6-EB3-9", "EB3", "v1", "ridge@1M", "advantage", 0.05)
cmp("P-R6-EB3-10", "EB3", "v1", "ridge@16M", "tie", 0.03, True)
cmp("P-R6-EB3-11", "EB3", "ridgeL", "ridge@1M", "advantage", 0.05, note=
    "the declared descriptor block is worth >= 0.04 to exact ridge")
other("P-R6-EB3-12", "EB3", "within_budget", "crisp-design-schema,crisp-posthoc100-schema,v0p_schema,v1", "yes",
      "every E-B3 candidate stays within its matched budget (4 / 4 / 8 / 16 MiB) in all 10 seeds")
# E-B7
cmp("P-R6-EB7-1", "EB7", "certgate", "knn@1M", "tie", -0.005)
cmp("P-R6-EB7-2", "EB7", "certgate", "knn@128K", "tie", -0.005, True,
    "kNN holds the whole 3,200-row stream at 128 KiB (capacity 6,460), so knn@128K = knn@1M")
cmp("P-R6-EB7-3", "EB7", "crisp-posthoc100", "knn@512K", "reversed", -0.15, True)
other("P-R6-EB7-4", "EB7", "l3_meanF", "crisp-posthoc100", "pass",
      "crisp-posthoc100 passes the Level-3 mean-forgetting check (95% upper bound of mean F <= 0.005)")
other("P-R6-EB7-5", "EB7", "l3_meanF", "certgate", "not pass",
      "certgate does not pass the Level-3 mean-forgetting check (R5: mean F 0.017)")
# E-B6
cmp("P-R6-EB6-1", "EB6", "v1", "ridge_disc@1M", "tie-equivalent", 0.002)
cmp("P-R6-EB6-2", "EB6", "v1", "ridge_disc@4M", "tie-equivalent", 0.0, True)
cmp("P-R6-EB6-3", "EB6", "rexc-1M", "ridge_disc@1M", "tie-equivalent", -0.004, True)
cmp("P-R6-EB6-4", "EB6", "rexc-4M", "ridge_disc@4M", "tie-equivalent", -0.004)
doc = {"frozen_by": "R6-CONFIRM", "frozen_at_utc": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
       "seen_before_freezing": ["reviews/R5/REPORT.md (5 sealed seeds per arm, generated 2026-12-09 05:53 UTC)",
                                "experiments/R6-PLAN/logs/smoke_dev7.txt (unregistered dev-seed-7 in-process probe of "
                                "the layout-given baselines; no sealed R6 data existed)"],
       "categories": {"advantage": "lo > 0", "reversed": "hi < 0", "tie-equivalent": "-0.02 <= lo and hi <= 0.02",
                      "tie-inconclusive": "neither of the above", "tie": "tie-equivalent or tie-inconclusive",
                      "yes / no, pass / not pass": "as stated"},
       "comparator_notation": "<arm>@<budget>: the arm sized at that budget in R6-CONF-<FAM>; best_sized@B = max-mean "
                              "sized baseline at B; best_schema@B = max-mean schema-matched baseline at B",
       "judging": "held iff the observed category equals the predicted one ('tie' matches either tie subtype); point "
                  "forecasts are informational only; 'primary' predictions enter the Holm adjustment",
       "predictions": P}
json.dump(doc, open("reviews/R6/PREDICTIONS.json", "w"), indent=1)
print(len(P))
