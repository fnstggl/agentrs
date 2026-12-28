"""Separate the value of reading observations from the value of collecting them.

Fresh development worlds. Rows 0:8 form a common snapshot, 8:64 are available
experiments, 64:80 are held out throughout. No held labels enter choose().
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import investigate as host
import numpy as np
import science as sci


def collect(params, x, y, how):
    ids = list(range(8))
    while len(ids) < 32:
        if how == "uniform":
            i = len(ids)  # IID random order of settings
        elif how == "spread":
            # Feature coverage alone. Blind to all observed response values.
            _, std = sci.update(None, x, np.zeros(len(x)), ids, np.zeros(len(ids)))
            std[ids] = -np.inf
            i = int(std.argmax())
        else:
            i, _, _ = sci.choose(params if how == "adapt" else None, x,
                                 np.zeros(len(x)), ids, y[ids], "new")
        ids.append(i)
    return ids


def cell(params, seed, family):
    x, y = sci.world(seed, family)
    x = sci.standardize(x)
    tape = {}
    for how in ("uniform", "spread", "base", "adapt"):
        ids = collect(params, x[:64], y[:64], how)
        entry = dict(probes=ids[8:])
        for name, p in [("base", None), ("adapt", params)]:
            values = []
            for k in (8, 16, 32):
                mu, _ = sci.update(p, x, np.zeros(len(x)), ids[:k], y[ids[:k]])
                values.append(float(np.mean((mu[64:]-y[64:])**2)))
            entry[name] = values
        entry["regret"] = float((y[ids].min()-y[:64].min())/y[:64].std())
        tape[how] = entry
    return tape


def run():
    begin = perf_counter_ns()
    result = dict(groups=[], worlds=list(sci.TRANSFER), count=64)
    for seed in [421, 422, 423, 424]:
        params, cost = sci.train(seed, 2048)
        row = dict(seed=seed, practice_labels=cost,
                   weights_digest=host.digest([p.tolist() for p in params]))
        for k, fam in enumerate(sci.TRANSFER):
            row[fam] = [cell(params, 800000000+10000*k+i, fam) for i in range(result["count"])]
        result["groups"].append(row)
    result["study_ns"] = perf_counter_ns()-begin
    return result


def summary(result):
    """Average training seeds for each recipient. Never count them as more recipients."""
    for fam in result["worlds"]:
        for how in ("uniform", "spread", "base", "adapt"):
            values = []
            for field in ("base", "adapt", "regret"):
                a = np.asarray([[r[how][field] for r in g[fam]] for g in result["groups"]])
                values.append(a.mean((0, 1)).round(5))
            print(fam, how, *values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    summary(result)
