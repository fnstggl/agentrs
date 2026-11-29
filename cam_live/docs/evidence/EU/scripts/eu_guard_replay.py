"""EU guard calibration, step 3: re-judge every logged real-backbone slow step (current guard code: tolerance floor
1e-4 |loss|) under the calibrated rule, from the per-provider numbers the guard itself logged (paired change d, its
SE over the validation chunks, the chunk count, the held-out loss L):

  legacy      reject if d > min(abs_tol 0.01, 0.05 L, max(2 SE, 1e-4 L))      (or the drift bound)
  calibrated  reject if d > min(cap L, max(z SE, m L))  with >= 2 chunks       (significant AND material, or > cap)
              reject if d > m L                          with 1 chunk          (no noise estimate: materiality only)
              (drift bound unchanged; no absolute cap: it undercut 2 SE for providers with large losses)

usage: eu_guard_replay.py scan.json backbones.json OUT.json [m=1e-3] [cap=0.01] [z=2]"""
import json
import math
import sys
from collections import Counter


def calibrated(v, m, cap, z):
    d, se, n, L = v["paired_change"], v.get("paired_se"), v.get("n_chunks") or 0, v["validation_before"]
    scale = abs(L)
    if n >= 2 and isinstance(se, (int, float)) and math.isfinite(se):
        tol = min(cap * scale, max(z * se, m * scale))
    else:
        tol = m * scale
    drift_bad = (isinstance(v.get("drift_after"), (int, float)) and isinstance(v.get("drift_bound"), (int, float))
                 and v["drift_after"] > v["drift_bound"])
    return (d <= tol and not drift_bad), tol


def main():
    scan, bk, out = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
    m = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-3
    cap = float(sys.argv[5]) if len(sys.argv) > 5 else 0.01
    z = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
    rows = []
    for s in scan["steps"]:
        if (bk.get(s["run"]) or "real?") == "tiny" or s["status"] not in ("applied", "reverted"):
            continue
        prov = {k: v for k, v in (s["providers"] or {}).items()
                if all(isinstance(v.get(x), (int, float)) for x in ("paired_change", "validation_before", "tolerance"))}
        if not prov:
            continue
        cur = all((v.get("min_tolerance") or 0) >= 5e-5 * abs(v["validation_before"]) for v in prov.values()
                  if abs(v["validation_before"]) > 0)
        if not cur:
            continue                                   # pre-G2L-9 code (float floor 1e-7): not today's guard
        verdict = {k: calibrated(v, m, cap, z) for k, v in prov.items()}
        acc = all(ok for ok, _ in verdict.values())
        rel = {k: v["paired_change"] / abs(v["validation_before"]) for k, v in prov.items() if v["validation_before"]}
        rows.append({"run": s["run"], "legacy": s["status"], "calibrated": "applied" if acc else "reverted",
                     "vetoes_calibrated": [k for k, (ok, _) in verdict.items() if not ok],
                     "vetoes_legacy": [k for k, v in prov.items() if v.get("accepted") is False],
                     "rel_change": rel, "z": {k: (v["paired_change"] / v["paired_se"] if v.get("paired_se") else None)
                                               for k, v in prov.items()},
                     "n_chunks": {k: v.get("n_chunks") for k, v in prov.items()},
                     "delta": s.get("delta"), "lr": s.get("lr")})
    tab = Counter((r["legacy"], r["calibrated"]) for r in rows)
    flipped = [r for r in rows if r["legacy"] == "reverted" and r["calibrated"] == "applied"]
    newly = [r for r in rows if r["legacy"] == "applied" and r["calibrated"] == "reverted"]
    worst = sorted((max(r["rel_change"].values()), r) for r in flipped)
    res = {"rule": {"m": m, "cap": cap, "z": z}, "n": len(rows), "table": {f"{a}->{b}": c for (a, b), c in tab.items()},
           "flipped_to_applied": flipped, "newly_reverted": newly,
           "flipped_worst_rel_rise": [w for w, _ in worst],
           "flipped_best_rel_gain": sorted(min(r["rel_change"].values()) for r in flipped)}
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(f"rule m={m} cap={cap} z={z}: {len(rows)} current-code real-backbone steps judged; "
          + ", ".join(f"{k} {v}" for k, v in sorted(res["table"].items())))
    for r in flipped:
        run = r["run"].split("cam_live/")[-1].split("scratchpad/")[-1]
        up = {k: f"{v:+.1e}" for k, v in sorted(r["rel_change"].items(), key=lambda kv: -kv[1])[:3]}
        down = {k: f"{v:+.1e}" for k, v in sorted(r["rel_change"].items(), key=lambda kv: kv[1])[:2]}
        print(f"  {run[-34:]:34s} legacy veto {r['vetoes_legacy']} | largest rises {up} | largest gains {down}")
    for r in newly:
        print("  NEWLY REVERTED", r["run"][-40:], r["vetoes_calibrated"], {k: f"{v:+.1e}" for k, v in r["rel_change"].items()})


if __name__ == "__main__":
    main()
