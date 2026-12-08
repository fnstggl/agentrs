#!/usr/bin/env python
"""Compare a builder-code rerun (reviews/repro/code/REPRO-1/out/icl_orig/<EXP>.json) with the committed builder result
(results/icl/<EXP>.json): per-row numeric fields, bitwise equality count and max relative difference."""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))


def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{pre}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o


def compare(exp, tag="orig", skip=("us_per_update", "wall", "date", "git_rev", "time")):
    a = json.load(open(os.path.join(ROOT, "results", "icl", f"{exp}.json")))
    b = json.load(open(os.path.join(ROOT, "reviews", "repro", "code", "REPRO-1", "out", f"icl_{tag}", f"{exp}.json")))
    fa, fb = dict(flat(a)), dict(flat(b))
    n_num = n_same = 0
    worst = (0.0, None, None, None)
    mism_nonnum = []
    for k, va in fa.items():
        if any(s in k for s in skip) or k not in fb:
            continue
        vb = fb[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
            n_num += 1
            if va == vb:
                n_same += 1
            else:
                rel = abs(va - vb) / max(abs(va), abs(vb), 1e-300)
                if rel > worst[0]:
                    worst = (rel, k, va, vb)
        elif va != vb:
            mism_nonnum.append((k, va, vb))
    missing = [k for k in fa if k not in fb and not any(s in k for s in skip)]
    return {"exp": exp, "numeric_fields": n_num, "bitwise_equal": n_same, "max_rel_diff": worst[0],
            "worst_field": worst[1], "builder": worst[2], "rerun": worst[3],
            "nonnumeric_mismatch": mism_nonnum[:10], "n_nonnumeric_mismatch": len(mism_nonnum),
            "missing_in_rerun": len(missing)}


if __name__ == "__main__":
    out = [compare(e, os.environ.get("TAG", "orig")) for e in sys.argv[1:]]
    print(json.dumps(out, indent=1, default=str))
