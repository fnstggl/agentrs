"""Exploratory cross-task learning curves. Store per-task deltas from identical initial observations."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import investigate as host
import numpy as np
import science as sci


def run():
    t0 = perf_counter_ns()
    result = {"counts": [0, 32, 128, 512, 2048], "tasks_per_family": 16, "seeds": [421, 422, 423, 424],
              "rows": [], "worlds": list(sci.TRANSFER + sci.PRACTICE)}
    for seed in result["seeds"]:
        for n in result["counts"]:
            t = perf_counter_ns()
            params, labels = sci.train(seed, n)
            cost = perf_counter_ns()-t
            w = host.digest([p.tolist() for p in params])
            panel = sci.panel(params, result["tasks_per_family"])
            row = dict(seed=seed, n=n, practice_labels=labels, train_ns=cost, weights_digest=w)
            for fam, cases in panel.items():
                row[fam] = {k: [[round(c[str(step)][k], 6) for step in (8, 16, 32)]
                                for c in cases] for k in ("regret", "mse")}
                row[fam]["settings"] = [c["bought"][8:] for c in cases]
            result["rows"].append(row)
    result["study_ns"] = perf_counter_ns()-t0
    return result


def summary(data):
    for n in data["counts"]:
        rows = [r for r in data["rows"] if r["n"] == n]
        for fam in data["worlds"]:
            print(n, fam, *(np.array([r[fam][k] for r in rows]).mean((0, 1)).round(4) for k in ("regret", "mse")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    study = run()
    with args.output.open("x") as out:
        json.dump(study, out, allow_nan=False)
    summary(study)
