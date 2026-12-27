"""Which part of a written update function does the work? (R000016/F48.) Development only: researchers of seeds 0-63 that write 47 numbers, pool ``develop``, nothing is learned here.
 whole        as practised
 no function  what the function adds to the update is zero; the same controller goes on writing its 12 numbers
 no memory    the function stays, its memory stays at zero
Taking a part out shows that a practised researcher leans on it, not that one practised without it would be worse; for that there are the researchers with 12 numbers of the same seeds.
RULE, fixed before the run: a part CARRIES something in a condition if taking it out costs at least 0.005 with a 95% interval (crossed: researchers and blocks of problems) above 0.
python parts.py TAG [name=NAME]"""
import json
import sys
import time

import numpy as np
import torch
from why import AT_ONCE, B, conditions, cross, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD
from swm2.investigation import rule as R

PARTS = ("whole", "no function", "no memory")
D, W1, B1 = R.D, F.HID * F.SEES, F.HID
ADDS = [*range(D + W1 + B1, D + W1 + B1 + F.HID), D + W1 + B1 + 2 * F.HID]                    # weights and offset of the output that is added to the update
RATE = D + F.EXT - 1                                                                          # how fast the memory follows


def without(who, part):
    """The same researcher with one part of its function switched off, after everything it computes."""
    def f(x, h=None):
        z, h = who(x, h)
        z = z.clone()
        if part == "no function":
            z[..., ADDS] = 0.0
        if part == "no memory":
            z[..., RATE] = -1e4                                                              # sigmoid is exactly zero: the memory never leaves its start, zero
        return z, h
    f.early = who.early
    return f if part != "whole" else who


def read(loss):
    return {c: {p: dict(costs=cross(in_blocks(np.array(x[p]) - np.array(x["whole"]))), loss=round(float(np.mean(x[p])), 4)) for p in PARTS[1:]} | {"whole": round(float(np.mean(x["whole"])), 4)} for c, x in loss.items()}


if __name__ == "__main__":
    opt, t0 = dict(x.split("=", 1) for x in sys.argv[2:]), time.time()
    tag, fam = sys.argv[1], conditions()[0]
    j, d, loss = json.load(open(f"{RD.RUNS}/learn_wide_{tag}.json")), RD.load(f"learn_wide_{tag}"), {}
    sees, c, dev = bool(j["rows"][0][0]), F.Controller(j["width"], write=True), PO.Pool("develop")
    for cond in ("home", "changed", "other"):
        loss[cond] = {}
        for part in PARTS:
            out = []
            for x in d["P"].cuda().split(AT_ONCE // 2):
                w = c.bind(x, None if sees else F.sight([False] * len(x), c.nf, "cuda"))
                out.append(judged(without(w, part), fam[cond], dev, ["common"] * len(x), B, "why"))
            loss[cond][part] = np.concatenate(out).round(5).tolist()
        print(cond, json.dumps(read(loss)[cond]), round(time.time() - t0), "s", flush=True)
        RD.save(opt.get("name", f"parts_{tag}"), dict(tag=tag, seeds=[r[2] for r in j["rows"]], loss=loss, reading=read(loss), updates=F.MADE[0], complete=cond == "other"))
