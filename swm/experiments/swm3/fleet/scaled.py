"""After r4: a sightless researcher that writes functions loses where everything changed, and has the lowest loss of all once its steps are ten times smaller. Is it then still the function that does
the work, and is it better than other means that get the same help? (ledger G33, test 2.) Development; nothing is learned here.
Arms, each with ONE factor on all step sizes for every condition, picked by its own mean loss on other problems (pool ``near``, 8 factors, first 16 researchers), judged on ``develop``:
 writes               sightless researchers that write functions, seeds 0-63 (48_writeblind)
 function off         the same researchers, what the function adds is zero; picks its own factor
 12 numbers           sightless researchers of the older form, seeds 1000-1063 (48_confblind)
 fixed rule           the best fixed rule of 15 numbers (the opponent of r4), the same for all rows
RULES, fixed before the run; positive = ``writes`` is better; 95%, researchers and blocks of problems crossed; margin 0.005:
 the function carries something   function off minus writes: mean at least 0.005, interval above 0
 better than the older form       12 numbers minus writes, the same; worse if the whole interval is below 0
 better than a tuned fixed rule   fixed rule minus writes, the same
python scaled.py"""
import json
import sys
import time

import numpy as np
from decay import Terms, terms
from parts import without
from why import AT_ONCE, B, FACTORS, TUNE, TUNED_ON, conditions, cross, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD

ARMS = {"writes": "48_writeblind", "function off": "48_writeblind", "12 numbers": "48_confblind", "fixed rule": None}
MARGIN, NAME = 0.005, "scaled"


def pick(curve):
    """{factor: mean loss} -> the lowest; equal: the one nearer to 1."""
    return min(curve, key=lambda f: (curve[f], abs(np.log(float(f)))))


def read(loss):
    out = {}
    for c, x in loss.items():
        x = {k: in_blocks(v) for k, v in x.items()}
        out[c] = {"loss": {k: round(float(v.mean()), 4) for k, v in x.items()}}
        for k, says in (("function off", "the function carries something"), ("12 numbers", "better than the older form"), ("fixed rule", "better than a tuned fixed rule")):
            g = cross(np.broadcast_to(x[k], x["writes"].shape) - x["writes"])
            out[c][says] = {"gain": g, "reading": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO, worse" if g[2] < 0 else "less than the margin" if g[2] < MARGIN else "OPEN"}
    return out


def main():
    fam, near, dev, t0 = conditions()[0], PO.Pool("near"), PO.Pool("develop"), time.time()
    rule = json.load(open(f"{RD.RUNS}/fixed15.json"))["rule"]
    import torch
    who, seeds = {}, {}
    for k, tag in ARMS.items():
        if tag is None:
            who[k] = torch.tensor(rule, dtype=torch.float32).cuda()[None]
            continue
        j, d = json.load(open(f"{RD.RUNS}/learn_wide_{tag}.json")), RD.load(f"learn_wide_{tag}")
        if any(r[0] for r in j["rows"]) or len(j["rows"]) != 64 or d["a"] != j["planned"] or j["planned"] != 256:
            raise SystemExit(f"{tag}: not 64 finished sightless researchers")
        who[k], seeds[k] = d["P"].cuda(), [r[2] for r in j["rows"]]

    def run(k, x, cond, pool, b, factor, salt):
        if k == "fixed rule":
            with terms():
                return judged(Terms(x), fam[cond], pool, ["common"], b, salt, factor)
        c = F.Controller(48, write=k != "12 numbers")
        out = []
        for y in x.split(AT_ONCE // 2):
            w = c.bind(y, F.sight([False] * len(y), c.nf, "cuda"))
            out.append(judged(without(w, "no function") if k == "function off" else w, fam[cond], pool, ["common"] * len(y), b, salt, factor))
        return np.concatenate(out)
    loss, curve = {}, {}
    for cond in ("changed", "other", "home"):
        curve[cond] = {k: {str(f): round(float(run(k, x[:TUNED_ON], cond, near, TUNE, f, "scaled pick").mean()), 6) for f in FACTORS} for k, x in who.items()}
        loss[cond] = {k: run(k, x, cond, dev, B, float(pick(curve[cond][k])), "scaled").round(5).tolist() for k, x in who.items()}
        print(cond, {k: pick(v) for k, v in curve[cond].items()}, json.dumps(read({cond: loss[cond]})[cond]), round(time.time() - t0), "s", flush=True)
        RD.save(NAME, dict(tags=ARMS, seeds=seeds, picked={c: {k: pick(v) for k, v in x.items()} for c, x in curve.items()}, curve=curve, loss=loss, reading=read(loss), updates=F.MADE[0], complete=cond == "home"))


if __name__ == "__main__":
    main()
