"""XA stage 3: within-decision spread, among the offered runs, of the hidden expected units (evaluation only), the
world model's recorded unit prediction and LA's calibrated declared family x - Ornith XAo run and LA's 8 Qwen runs.

    python xa_runs_spread.py OUT.json
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from xa_recorded import cand_signals  # noqa: E402

D = "/workspace/camlive/runs/cam_live/xa/data/la"


def main(out):
    from cam_live.eval.workshop import expected_units, mechanics
    res = {}
    for name, pat in (("XAo", D + "/ornith_XAo/obj*/decisions.jsonl"), ("qwen", D + "/runs*/obj*/decisions.jsonl")):
        W = {"x": [], "pred": [], "ev": []}
        for p in sorted(glob.glob(pat)):
            mech = mechanics(int(json.load(open(p.rsplit("/obj", 1)[0] + "/run.json"))["world_seed"]))
            for line in open(p):
                d = json.loads(line).get("data", {}).get("decision")
                if not d:
                    continue
                la = ((d.get("diagnostics") or {}).get("selection") or {}).get("la")
                runs = [(i, c) for i, c in enumerate(d["candidates"]) if c["action"]["operation"] == "workshop.run"]
                if len(runs) < 2:
                    continue
                sig = [cand_signals(c, i, la) for i, c in runs]
                keys = [((c["action"]["arguments"] or {}).get("station"), (c["action"]["arguments"] or {}).get("recipe"))
                        for _, c in runs]
                W["ev"].append(np.nanstd([expected_units(mech[k]) if k in mech else np.nan for k in keys]))
                W["x"].append(np.nanstd([s.get("x:workshop.units.from.{action}", np.nan) for s in sig]))
                W["pred"].append(np.nanstd([s.get("pred:workshop.units.from", np.nan) for s in sig]))
        res[name] = {k: float(np.nanmean(v)) for k, v in W.items()}
        res[name]["n"] = len(W["x"])
    json.dump(res, open(out, "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main(sys.argv[1])
