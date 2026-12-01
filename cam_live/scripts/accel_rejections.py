"""ACCEL: why slow adapter steps were rejected - every provider veto of the slow guard classified from a run's
learner log (``<run>/learner/learner_updates.jsonl``; read only).

    PYTHONPATH=cam_live/src python cam_live/scripts/accel_rejections.py RUN_DIR [RUN_DIR ...] [--json OUT]

Classes of a veto (a provider whose paired held-out change d exceeded its tolerance):
  degenerate_noise   paired SE exactly 0 over >= 2 chunks: the chunks are copies of one measurement (a provider whose
                     loss depends on the credit units of its records, not on the records), so the tolerance fell to
                     the minimum (1e-4 of the loss)
  abs_cap_within_noise  d <= z * SE (noise-level) but above the legacy absolute cap slow_guard_abs_tol
  immaterial         d < 1e-3 of the provider's held-out loss (below EU's materiality) but above the tolerance
  significant_material  d > z * SE and d >= 1e-3 of the loss: a real degradation by the guard's own standards
  drift              the summed change since the reference exceeded the drift bound
  not_computable     held-out loss missing / not finite after the step
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import sys


def classify(v: dict, z: float = 2.0, abs_cap: float = 0.01, material: float = 1e-3) -> list:
    out = []
    for r in v.get("reasons") or []:
        if "not computable" in r or "not finite" in r:
            out.append("not_computable")
        elif "summed change" in r:
            out.append("drift")
        elif "rose by" in r:
            d, se, n = v["paired_change"], v["paired_se"], v.get("n_chunks", 0)
            scale = abs(v["validation_before"]) or 1e-12
            if n >= 2 and se == 0.0:
                out.append("degenerate_noise")
            elif d <= z * se and v["tolerance"] >= abs_cap - 1e-12:
                out.append("abs_cap_within_noise")
            elif d / scale < material:
                out.append("immaterial")
            else:
                out.append("significant_material")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows, by_cls, by_prov, sole = [], collections.Counter(), collections.Counter(), collections.Counter()
    steps = collections.Counter()
    for run in a.runs:
        path = os.path.join(run, "learner", "learner_updates.jsonl")
        if not os.path.exists(path):
            continue
        for line in open(path):
            r = json.loads(line)
            if r.get("timescale") == "frequent" or r.get("timescale") == "fast":
                continue
            n = json.loads(r.get("notes") or "{}")
            g = n.get("guard")
            if not isinstance(g, dict):
                steps["skipped_or_deferred"] += 1
                continue
            steps["accepted" if g.get("accepted") else "rejected"] += 1
            vetoes = {}
            for name, v in (g.get("by_provider") or {}).items():
                if v.get("accepted"):
                    continue
                cls = classify(v)
                vetoes[name] = {"classes": cls, "d": v["paired_change"], "se": v["paired_se"], "tol": v["tolerance"],
                                "n": v.get("n_chunks"), "rel": v["paired_change"] / (abs(v["validation_before"]) or 1e-12)}
                for c in cls:
                    by_cls[c] += 1
                by_prov[name] += 1
            if len(vetoes) == 1:
                sole[next(iter(vetoes))] += 1
            ts = datetime.datetime.fromtimestamp(r["ts"], datetime.UTC).strftime("%m-%d %H:%M")
            rows.append({"run": os.path.basename(run.rstrip("/")), "ts": ts, "model_version": r.get("model_version"),
                         "accepted": bool(g.get("accepted")), "step_scale": n.get("step_scale"),
                         "update_norm": (n.get("update_projection") or {}).get("norm_after"),
                         "protected_readers": sorted((n.get("protected_readers") or {})), "vetoes": vetoes,
                         "timing": n.get("timing"), "collect_s": n.get("collect_s"), "readers_s": n.get("readers_s"),
                         "total_s": n.get("total_s")})
    for row in rows:
        v = "; ".join(f"{k}: {'+'.join(x['classes'])} (d={x['d']:.3g}, rel={x['rel']:.2g}, se={x['se']:.2g}, "
                      f"tol={x['tol']:.2g}, n={x['n']})" for k, x in sorted(row["vetoes"].items()))
        print(f"{row['run'][-16:]} {row['ts']} {row['model_version']:>9} {'ACCEPT' if row['accepted'] else 'reject'} "
              f"scale={row['step_scale']} readers={row['protected_readers']} | {v}")
    summary = {"steps": dict(steps), "vetoes_by_class": dict(by_cls), "vetoes_by_provider": dict(by_prov),
               "sole_blocker": dict(sole)}
    print(json.dumps(summary, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"rows": rows, "summary": summary}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
