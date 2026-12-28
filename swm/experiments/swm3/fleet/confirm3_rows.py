"""The public form of a registered look of `confirm3.py`: for every arm, condition and unit the mean loss over its 480 problems, raw and with losses above the start counted as the start; for every
table or kind of function the means of the arms; the seals of all batches. The raw 12 MB stay private; their sha256 is given. `again` computes the five claims from the published numbers alone.
python confirm3_rows.py r4          writes public/confirm_r4.json"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "..", "results", "swm3", "fleet")
RUNS = os.environ.get("FLEET_RUNS", "runs")


def rows(d):
    org, names = np.asarray(d["origin"]), d["names"]
    there = np.unique(org)
    r = lambda x: np.round(x, 6).tolist()
    X = {c: {a: np.asarray(v, float) for a, v in x.items()} for c, x in d["loss"].items()}
    return {"units": {c: {a: r(v.mean(1)) for a, v in x.items()} for c, x in X.items()}, "units_capped": {c: {a: r(np.minimum(v, 1).mean(1)) for a, v in x.items()} for c, x in X.items()},
            "above_start": {c: {a: round(float((v > 1).mean()), 5) for a, v in x.items()} for c, x in X.items()},
            "tables_and_kinds": [str(names[o]) for o in there], "problems_of_each": [int((org == o).sum()) for o in there],
            "by_table_or_kind": {c: {a: r(np.array([v[org == o].mean() for o in there])) for a, v in x.items()} for c, x in X.items()},
            "seals": {c: {a: [e["seal"] for e in v] for a, v in x.items()} for c, x in d["bound"].items()}}


def test(x, tries=5, margin=0.005):
    x = np.asarray(x, float)
    h = stats.t.ppf(1 - 0.05 / tries / 2, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
    m, lo, hi = x.mean(), x.mean() - h, x.mean() + h
    return {"verdict": "SUPPORTED" if lo > 0 and m >= margin else "UNSUPPORTED" if hi < margin else "INCONCLUSIVE", "mean": round(float(m), 5), "low": round(float(lo), 5), "high": round(float(hi), 5), "wins": int((x > 0).sum())}


def again(p, claims):
    """Claims from the published numbers: {claim: (condition, worse arm, better arm)}."""
    diff = lambda t, c, a, b: np.subtract(p[t][c][a], p[t][c][b])
    return {k: {"raw": test(diff("units", *x)), "capped": test(diff("units_capped", *x)), "tables and kinds": test(diff("by_table_or_kind", *x))} for k, x in claims.items()}


if __name__ == "__main__":
    import confirm3 as W
    n = sys.argv[1]
    f = f"{RUNS}/confirm_{n}.json"
    d, rep, ver = json.load(open(f)), json.load(open(f"{RUNS}/confirm_{n}_replay.json")), json.load(open(f"{RUNS}/verdict_confirm_{n}.json"))
    out = dict(note=__doc__.split("\n")[0], manifest=d["manifest"], updates=d["updates"], sha256_raw=hashlib.sha256(open(f, "rb").read()).hexdigest(), process=d["process"], made_by=d["made_by"], **rows(d),
               replay={"batches": rep["batches"], "of another process": rep["process"] != d["process"], "updates": rep["updates"], "record": rep["record"], "the same": all(rep["bound"][c][a] == [json.loads(json.dumps(d["bound"][c][a][i])) for i in rep["batches"]] for c in d["bound"] for a in d["bound"][c])},
               verdict=ver)
    x = again(out, W.CLAIMS)
    for k, v in x.items():
        o = ver["claims"][k]
        for mine, theirs in ((v["raw"], o), (v["capped"], o["bad endings capped at the start"]), (v["tables and kinds"], o["tables and kinds as units"])):
            if mine["verdict"] != theirs["verdict"] or any(abs(mine[i] - theirs[i]) > 2e-5 for i in ("mean", "low", "high")) or mine["wins"] != theirs["wins"]:
                raise SystemExit(f"{k}: published numbers give {mine}, the frozen report {theirs}")
    json.dump(out, open(f"{OUT}/public/confirm_{n}.json", "w"), separators=(",", ":"))
    print(n, os.path.getsize(f"{OUT}/public/confirm_{n}.json"), "replay the same:", out["replay"]["the same"], {k: (v["raw"]["verdict"], v["raw"]["mean"]) for k, v in x.items()})
