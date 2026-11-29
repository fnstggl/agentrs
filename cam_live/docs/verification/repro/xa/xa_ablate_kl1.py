"""XA: matched-budget controls for the 1-nat arms of xa_ablate.py / xa_ablate_blr.py: the recorded predictions
(rec_kl1) and the learned goal predictions ablated (abl_kl1), each with the KL budget at 1 nat from the start.

    python xa_ablate_kl1.py OUT.json
"""
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import xa_ablate as AB  # noqa: E402
from xa_common import WS_RUNS, X, Oracle, load_ds, run_meta  # noqa: E402


ARMS_RUN = ("rec", "rec_kl1", "abl_kl1")


def main(out):
    AB.ARMS["rec_kl1"] = {"kl0": 1.0, "kl_max": 1.0}
    AB.ARMS["abl_kl1"] = {"kl0": 1.0, "kl_max": 1.0}
    for b in ("rec", "abl", "orc", "hist"):
        AB.ARMS[f"{b}_kl4"] = {"kl0": 4.0, "kl_max": 4.0}
    res = {"pooled": {}, "worlds12": {}}
    pooled, w12 = defaultdict(list), defaultdict(list)
    for name in WS_RUNS:
        meta = run_meta(name)
        run = f"{X}/data/la/{name[3:]}"
        objdirs = sorted(glob.glob(run + "/obj*"))
        rows_ds = load_ds(name)["rows"]
        ref = None
        for arm in ARMS_RUN:
            ws = Oracle(int(meta["world_seed"]), float(meta.get("cooldown_s") or 0.0))
            rows, _ = AB.replay(objdirs, run + "/prediction_registry.jsonl", meta.get("la_config"), arm, ws=ws,
                                ds_rows=rows_ds)
            if arm == "rec":
                ref = rows
            pooled[arm].append((rows, ref))
            if int(meta["world_seed"]) != 0:
                w12[arm].append((rows, ref))
    for tag, src in (("pooled", pooled), ("worlds12", w12)):
        for arm, lst in src.items():
            res[tag][arm] = AB.summarise([r for rr, _ in lst for r in rr], [r for _, ref in lst for r in ref])
            s = res[tag][arm]
            print(tag, arm, {k: round(v, 4) for k, v in s.items() if isinstance(v, float)
                             and k in ("q_arm", "q_prior_exec", "tv_pi0", "argmax_changed", "kl", "budget")},
                  "dq", s.get("q_arm_minus_prior_exec"), flush=True)
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        ARMS_RUN = tuple(sys.argv[2].split(","))
    main(sys.argv[1])
