"""The numbers behind the ledger's development tables, small enough to publish (R000018/F54): for every researcher or rule, arm and condition the mean loss of each of the 16 blocks of problems that
the intervals treat as units, and what each arm was picked by. Nothing is judged here. Every file names the process and the engine that made the record, its updates and those of replaced attempts.
python rows.py             writes results/swm3/fleet/public/rows_NAME.json for every record that is there"""
import json
import os

import numpy as np

RUNS = os.environ.get("FLEET_RUNS", "runs")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "public")
NAMES = ("why", "why_varied", "why_written", "parts_48_write", "parts_48_writeblind", "inside_48_writeblind", "inside_48_writeblind_stateless", "inside_48_write", "decay", "factorial", "cells", "cells_terms", "prefixes_wide")
ABOUT = ("tag", "tags", "practised", "seeds", "conditions", "picked", "curve", "strengths", "pick", "movement", "draws", "cells", "complete", "updates", "process", "process_updates", "replaced", "made_by", "device", "torch")


def blocks(x, n=16):
    """[rows, settings x problems] -> [rows, n]: the blocks of ``why.blocks``."""
    x = np.asarray(x, float)
    return x.reshape(len(x), -1, n).mean(1).round(6).tolist()


def small(name, d):
    out = {"about": {k: d[k] for k in ABOUT if k in d}, "reading": d.get("reading"), "unit": "mean loss relative to the start over the problems of one block; rows are researchers in the order of `seeds`, columns blocks"}
    if name == "decay":
        out["rules"] = d["rules"]
        return dict(out, near={c: np.ravel(v["near"]).tolist() for c, v in d["loss"].items()}, blocks={c: [x and blocks([x])[0] for x in v["develop"]] for c, v in d["loss"].items()})
    if name == "factorial":
        return dict(out, rules=d["rules"], near=d["near"], moved=d["moved"], blocks={"rules": {k: blocks([v])[0] for k, v in d["develop"].items()}, **{k: blocks(v) for k, v in d["writers"].items()}})
    if name.startswith("prefixes"):
        return dict(out, rows=d["rows"], marks=d["marks"], lineages=d["lineages"], unit="as in prefixes.py")
    one = isinstance(next(iter(d["loss"].values())), list)                                   # {arm: losses} or {condition: {arm: losses}}
    return dict(out, blocks={k: blocks(v) for k, v in d["loss"].items()} if one else {c: {k: blocks(v) for k, v in x.items()} for c, x in d["loss"].items()})


if __name__ == "__main__":
    for n in NAMES:
        p = f"{RUNS}/{n}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        json.dump(small(n, d), open(f"{OUT}/rows_{n}.json", "w"), separators=(",", ":"))
        print(n, os.path.getsize(f"{OUT}/rows_{n}.json"), "complete" if d.get("complete", True) else "not complete")
