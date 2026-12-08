"""Summary of an L2 development build (WS-CD): admission rate, CPU seconds per admitted world, rejection reasons,
witness, D1 and shuffle statistics, and the pool-size projection. Reads only the manifests written by
crucible6.gen.l2.pools (counts, no programs).

    python scripts/l2_cd_dev_summary.py --run-dir DIR [--family M4-thermal-L2]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

FULL = {"training": 1024, "sealed SAME": 128, "sealed NOVEL-PARAM": 128}


def stats(x) -> dict:
    x = np.asarray(x, float)
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)), "p90": float(np.quantile(x, .9)),
            "min": float(x.min()), "max": float(x.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--family", default="M4-thermal-L2")
    a = ap.parse_args()
    d = Path(a.run_dir)
    sums = []
    for split in ("train", "val"):
        f = d / f"{a.family}-{split}.json"
        if f.exists():
            sums += json.loads(f.read_text())["summaries"]
    tries = sum(s["tries"] for s in sums)
    rej: Counter = Counter()
    for s in sums:
        rej.update(s["rejection_counts"])
    cpu = [s["cpu_seconds"] for s in sums]
    w = [s["l2"]["program"]["witness"] for s in sums]
    out = {
        "worlds": len(sums), "seeds_tried": tries, "admission_rate": len(sums) / tries,
        "rejections_by_first_reason": dict(sorted(rej.items(), key=lambda kv: -kv[1])),
        "cpu_seconds_per_admitted_world": stats(cpu),
        "witness_heat_actions": stats([x["heat_actions"] for x in w]),
        "witness_ticks_after_loading_start": stats([x["ticks"] for x in w]),
        "witness_credited_energy": stats([x["credited"] for x in w]),
        "d1_open_frac": stats([s["l2"]["program"]["open_frac"] for s in sums]),
        "shuffle_examined": stats([s["shuffle"]["examined"] for s in sums]),
        "nondegenerate_l2_reading_used": (sum(bool(s["nondegenerate_l2_reading"]) for s in sums)
                                          if all("nondegenerate_l2_reading" in s for s in sums)
                                          else "not in these manifests (see the independent check's gen_admit_reasons)"),
        "n13_trials_used": stats([len(s["identifiability"]["targets"][0]["trials"]) for s in sums]),
        "n_free_species": dict(Counter(s["l2"]["chemistry"]["n_free_species"] for s in sums)),
        "n_gated_reactions": dict(Counter(s["l2"]["chemistry"]["gated"] for s in sums)),
    }
    m = out["cpu_seconds_per_admitted_world"]["mean"]
    out["projection_cpu_hours"] = {k: n * m / 3600 for k, n in FULL.items()}
    out["projection_cpu_hours"]["shuffled pool (from the training pool's stored candidates)"] = 0.0
    out["projection_cpu_hours"]["total"] = sum(FULL.values()) * m / 3600
    (d / f"{a.family}-dev-summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
