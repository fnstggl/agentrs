"""Compare the reviewer's fresh-clone re-score of L1-C with the registered scoring directory (no seeds or salt read or
printed: only eval arrays, decision.json and manifest.json of the two output directories).
Usage: python rescore_compare.py <registered_score_dir> <rescore_dir> <out.json>"""
import glob
import hashlib
import json
import os
import sys

import numpy as np


def main(a, b, out):
    res = {"eval_files": {}, "arrays_equal": {}}
    for f in sorted(glob.glob(os.path.join(a, "eval", "*.npz"))):
        n = os.path.basename(f)
        g = os.path.join(b, "eval", n)
        za, zb = np.load(f), np.load(g)
        res["arrays_equal"][n] = bool(set(za.files) == set(zb.files) and all(np.array_equal(za[k], zb[k])
                                                                              for k in za.files))
        res["eval_files"][n] = hashlib.sha256(open(f, "rb").read()).hexdigest() == \
            hashlib.sha256(open(g, "rb").read()).hexdigest()
    da, db = json.load(open(os.path.join(a, "decision.json"))), json.load(open(os.path.join(b, "decision.json")))
    res["decision_json_equal"] = da == db
    ma, mb = json.load(open(os.path.join(a, "manifest.json"))), json.load(open(os.path.join(b, "manifest.json")))
    res["manifest_differing_keys"] = sorted(k for k in set(ma) | set(mb) if ma.get(k) != mb.get(k))
    res["all_arrays_equal"] = all(res["arrays_equal"].values())
    res["verdict"] = {"registered": da["verdict"], "rescore": db["verdict"]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("eval_files", "arrays_equal")}, indent=1),
          "files byte-identical:", sum(res["eval_files"].values()), "/", len(res["eval_files"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
