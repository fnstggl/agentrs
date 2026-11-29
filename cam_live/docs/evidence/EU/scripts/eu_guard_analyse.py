"""EU guard calibration, step 1 analysis: real-backbone slow adapter steps (the debug 'tiny' backbone excluded) -
applied / reverted / deferred, the vetoing provider, how far over its tolerance it was (in tolerances, in paired SEs,
relative to its loss), which term bound the tolerance (noise 2*SE, the 1e-4 relative floor, or the caps), and the
other providers' changes in the vetoed steps.

usage: eu_guard_analyse.py scan.json backbones.json OUT.json"""
import json
import math
import sys
from collections import Counter, defaultdict


def main():
    scan, bk, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
    real = [s for s in scan["steps"] if (bk.get(s["run"]) or "real?") != "tiny"]
    st = Counter(s["status"] for s in real)
    veto_rows, ok_rows = [], []
    binding = Counter()
    for s in real:
        for name, v in (s["providers"] or {}).items():
            d, se, tol = v.get("paired_change"), v.get("paired_se"), v.get("tolerance")
            mb, floor, nt = v.get("validation_before"), v.get("min_tolerance"), v.get("noise_tolerance")
            if not all(isinstance(x, (int, float)) for x in (d, tol, mb)):
                continue
            row = {"run": s["run"], "status": s["status"], "provider": name, "d": d, "se": se, "tol": tol,
                   "loss": mb, "rel": d / abs(mb) if mb else float("nan"), "n_chunks": v.get("n_chunks"),
                   "floor": floor, "noise_tol": nt, "accepted": v.get("accepted"),
                   "z": d / se if isinstance(se, (int, float)) and se and se > 0 else float("inf") if d > 0 else 0.0,
                   "drift_after": v.get("drift_after"), "drift_bound": v.get("drift_bound")}
            which = ("floor" if isinstance(floor, (int, float)) and abs(tol - floor) < 1e-12 else
                     "noise(2SE)" if isinstance(nt, (int, float)) and abs(tol - nt) < 1e-12 else "cap")
            row["binding"] = which
            if v.get("accepted") is False:
                row["drift_veto"] = bool(isinstance(row["drift_after"], (int, float)) and
                                         isinstance(row["drift_bound"], (int, float)) and
                                         row["drift_after"] > row["drift_bound"] and d <= tol)
                veto_rows.append(row)
                binding[which] += 1
            else:
                ok_rows.append(row)
    # the other providers' changes in each vetoed step: did the step help someone a lot?
    vet_steps = [s for s in real if s["status"] == "reverted"]
    gains = []
    for s in vet_steps:
        prov = s["providers"] or {}
        rel = {k: (v["paired_change"] / abs(v["validation_before"]) if v.get("validation_before") else None)
               for k, v in prov.items() if isinstance(v.get("paired_change"), (int, float))}
        vet = [k for k, v in prov.items() if v.get("accepted") is False]
        gains.append({"run": s["run"], "vetoed_by": vet, "rel_change": rel,
                      "best_gain": min((x for x in rel.values() if x is not None), default=None),
                      "worst_rise": max((x for x in rel.values() if x is not None), default=None)})
    res = {"n_real": len(real), "status": dict(st), "veto_provider": dict(Counter(r["provider"] for r in veto_rows)),
           "veto_binding_term": dict(binding), "veto_rows": veto_rows, "vetoed_steps": gains,
           "accepted_terms": len(ok_rows)}

    def q(xs, p):
        xs = sorted(x for x in xs if isinstance(x, (int, float)) and math.isfinite(x))
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")
    for lab, rows in (("veto", veto_rows), ("accepted", ok_rows)):
        res[f"{lab}_quantiles"] = {k: [q([r[k] for r in rows], p) for p in (0.1, 0.5, 0.9)]
                                   for k in ("d", "se", "tol", "rel", "z", "n_chunks")}
    json.dump(res, open(out, "w"), indent=1, default=str)
    print("real-backbone slow steps", len(real), dict(st))
    print("vetoing terms", dict(Counter(r["provider"] for r in veto_rows)), "binding", dict(binding),
          "drift-only vetoes", sum(r.get("drift_veto", False) for r in veto_rows))
    for lab in ("veto", "accepted"):
        print(lab, {k: [round(x, 6) if isinstance(x, float) else x for x in v] for k, v in res[f"{lab}_quantiles"].items()})
    print("vetoed steps: best other gain (rel) quantiles", [round(q([g["best_gain"] for g in gains], p), 4)
                                                          for p in (0.1, 0.5, 0.9)],
          "worst rise (rel)", [round(q([g["worst_rise"] for g in gains], p), 5) for p in (0.1, 0.5, 0.9)])


if __name__ == "__main__":
    main()
