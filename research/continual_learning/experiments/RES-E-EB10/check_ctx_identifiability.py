"""Evaluator-side check (private generator info): in the trained variant pool, how many context chunks determine
output j's mechanism (chunk i's mechanism id -> j's mechanism id is a function on the pool)? If several chunks do,
"which chunk announces variable j" is not identifiable from training data alone (RES-E finding on E-B10 L3/L4)."""
import json
import os
import sys

from clr.bench import eb09_novel_causal as F9
from clr.bench import eb10_continual_rl as F10
from clr.mech.harness import atomic_json


def count(pool, seq):
    used = [pool[i] for i in sorted(set(seq))]
    n = len(used[0])
    res = []
    for j in range(n):
        det = []
        for i in range(n):
            mp, ok = {}, True
            for v in used:
                if mp.setdefault(v[i], v[j]) != v[j]:
                    ok = False
                    break
            det.append(ok)
        res.append(sum(det))
    return res


out = {}
for seed in (0, 1, 2):
    for lv in (3, 4):
        ep = F10.make({"level": lv}, seed=seed)
        out[f"E-B10-L{lv}-s{seed}"] = {"n_variants_used": len(set(ep.private["task_sequence"])),
                                       "chunks_determining_output_j": count(ep.private["pool"],
                                                                            ep.private["task_sequence"])}
    ep = F9.make({}, seed=seed)
    out[f"E-B9-calib-s{seed}"] = {"n_variants_used": len(set(ep.private["task_sequence"])),
                                  "chunks_determining_output_j": count(ep.private["train_variants"],
                                                                       ep.private["task_sequence"])}
atomic_json(os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "ctx_identifiability.json"), out)
print(json.dumps(out, indent=1))
