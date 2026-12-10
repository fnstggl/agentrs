"""Append one LOG.jsonl record per (family, method) of a meta-test file: scorecard of the seed-mean accuracy matrix
(fresh = seed-mean per-task fresh-learner accuracy); per-seed finals in config. Decision for LCO rows by the
pre-registered H-LO1 rule (>= +0.02 final vs the best meta-train-tuned hand rule -> keep; <= -0.02 -> discard; else
iterate); baselines are references (keep). Usage: python record_runs.py TEST_TAG HYP [methods,comma]"""
import json, sys
import numpy as np
from dni.lab.record import record
from dni.lab.scorecard import scorecard

tag, hyp = sys.argv[1], sys.argv[2]
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
T = json.load(open(f"runs/test_{tag}.json"))
HAND = ["ft", "l2", "ewc", "si"]
ids = {}
for fam, d in T["results"].items():
    seeds = sorted(d["fresh"])
    fresh = np.mean([d["fresh"][s]["per_task"] for s in seeds], 0)
    finals = {m: np.mean([d[m][s]["card"]["retention"]["final_avg"] for s in seeds]) for m in d if m != "fresh"}
    hands = [m for m in HAND if m in finals]
    best_hand = max(hands, key=lambda m: finals[m]) if hands else None
    for m, runs in d.items():
        if m == "fresh" or (only and m not in only):
            continue
        A = np.mean([np.array(runs[s]["A"], float) for s in seeds], 0)
        c0 = runs[seeds[0]]["card"]["architecture"]
        card = scorecard(A, list(range(len(A))), fresh=fresh, **c0)
        cfg = {"family": fam, "method": m, "hp": runs[seeds[0]]["hp"], "hidden": T["hidden"],
               "meta_tag": T["meta_tag"], "per_seed_final": [runs[s]["card"]["retention"]["final_avg"] for s in seeds],
               "tuned_on": ("test family itself, dev seeds 500-501" if m.endswith("_oracle") else
                            "meta-training family perm5 h50 seeds 1000-1005") if not m.startswith("lco") else
               ("ES on ROT n_tasks U{3,4,5} h50 (oracle operator)" if "rot" in m else
                "ES on perm n_tasks U{3,4,5} h50; phi by meta-validation" + (" (iteration 50 phi)" if "it50" in m else "")), "steps_per_task": 100, "batch": 32}
        if m.startswith("lco") and m not in ("lco_init", "lco_noomega_nopull"):
            diff = finals[m] - finals[best_hand]
            dec = "keep" if diff >= 0.02 else ("discard" if diff <= -0.02 else "iterate")
            reason = (f"{m} final {finals[m]:.3f} vs best meta-train-tuned hand rule {best_hand} {finals[best_hand]:.3f} "
                      f"({diff:+.3f}); er_eqbytes {finals.get('er_eqbytes', float('nan')):.3f}; "
                      f"plasticity {card['learning']['plasticity']:.3f}")
        else:
            dec = "keep"
            reason = (f"reference: {m} final {finals[m]:.3f}" + (f" (best meta-train-tuned hand rule here: {best_hand} "
                      f"{finals[best_hand]:.3f})" if best_hand else " (hyperparameters re-tuned on this test family)"))
        h = ("H-LO3" if m in ("lco_noomega_nopull", "lco_init") else hyp) if m.startswith("lco") else \
            ("H-LO2" if m.startswith("er") else "baseline")
        if m.endswith("_oracle"):
            h = "H-LO1"
        rid = record(team="B", hypothesis=h, name=f"B1 {tag} {fam} {m}", config=cfg, card=card, decision=dec,
                     reason=reason, split="dev", seeds=[int(s) for s in seeds],
                     cpu_s=float(sum(runs[s]["cpu_s"] for s in seeds)), artifacts=[f"dni/teams/B/runs/test_{tag}.json"])
        ids[f"{fam}/{m}"] = rid
        print(rid, fam, m, dec, reason)
import os
prev = json.load(open(f"runs/record_ids_{tag}.json")) if os.path.exists(f"runs/record_ids_{tag}.json") else {}
prev.update(ids)
json.dump(prev, open(f"runs/record_ids_{tag}.json", "w"), indent=1)
