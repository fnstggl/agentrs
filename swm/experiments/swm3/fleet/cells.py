"""Practice (uniform or varied) times form (12 numbers or a written function): are written functions bad far from home because of what they practised, or because of their form? (ledger G22,
R000017/F52.) Four groups of researchers of the same seeds 0-31, all of them see, judged on the same problems of pool ``develop`` under three conditions. Development; nothing is learned here.
RULES, fixed before varied practice of written functions had run; positive = less loss; crossed intervals (seeds in pairs, blocks of problems):
 practice helps the written form   gain of the written form from varied practice, interval above 0
 the gap is closed                 loss of 12 numbers minus loss of the written form, both after varied practice: SHOWN if the lower bound is above -0.005 (tolerated deficit); NOT CLOSED if the
                                   upper bound is below -0.005; otherwise OPEN. Failing to see a deficit is not the same as having none.
 interaction                       gain of the written form from varied practice minus the gain of the 12 numbers
python cells.py          python cells.py terms     also with researchers that write strengths of three given terms (ledger G25)"""
import json
import sys
import time

import numpy as np
import torch
from learn import form
from why import AT_ONCE, B, conditions, cross, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD

CELLS = {"uniform, 12 numbers": ("wide", "48_push"), "uniform, written": ("wide", "48_write"), "varied, 12 numbers": ("varied", "48_v"), "varied, written": ("varied", "48_vw")}
TERMS = {"uniform, terms": ("wide", "48_terms"), "varied, terms": ("varied", "48_vterms")}   # 12 numbers and the strengths of three given terms (G25)
SEEDS, TOLERATED = list(range(32)), 0.005


def closed(d):
    m, lo, hi = cross(d)
    return {"12 numbers minus written": [m, lo, hi], "gap": "SHOWN CLOSED" if lo > -TOLERATED else "NOT CLOSED" if hi < -TOLERATED else "OPEN"}


def read(loss):
    out = {}
    for c, x in loss.items():
        x = {k: in_blocks(v) for k, v in x.items()}
        if "uniform, terms" in x:                                                            # against both other forms, after the same practice
            out[c] = {"loss": {k: round(float(v.mean()), 4) for k, v in x.items()}, **{f"after {p} practice": {f"{f} minus terms": cross(x[f"{p}, {f}"] - x[f"{p}, terms"]) for f in ("12 numbers", "written")} for p in ("uniform", "varied") if f"{p}, terms" in x and f"{p}, written" in x},
                      **({"gain of terms from varied practice": cross(x["uniform, terms"] - x["varied, terms"])} if "varied, terms" in x else {})}
            continue
        gain = {f: x[f"uniform, {f}"] - x[f"varied, {f}"] for f in ("12 numbers", "written")}
        out[c] = {"loss": {k: round(float(v.mean()), 4) for k, v in x.items()}, **{f"gain of {f} from varied practice": cross(v) for f, v in gain.items()}, "interaction": cross(gain["written"] - gain["12 numbers"]),
                  **{f"after {p} practice": closed(x[f"{p}, 12 numbers"] - x[f"{p}, written"]) for p in ("uniform", "varied")}}
    return out


if __name__ == "__main__":
    fam, dev, loss, t0, about = conditions()[0], PO.Pool("develop"), {}, time.time(), {}
    cells = {**CELLS, **TERMS} if "terms" in sys.argv else CELLS
    for c in ("home", "changed", "other"):
        loss[c] = {}
        for k, (practised, tag) in cells.items():
            j, d = json.load(open(f"{RD.RUNS}/learn_{practised}_{tag}.json")), RD.load(f"learn_{practised}_{tag}")
            row = {r[2]: i for i, r in enumerate(j["rows"]) if abs(r[1] - 1e-2) < 1e-9 and r[0]}
            if d["a"] != j["planned"] or j["planned"] != 256 or tuple(j["guard"]) != (0.3, 0.1) or not set(SEEDS) <= set(row):
                raise SystemExit(f"{tag}: not the researchers of this comparison")
            w = F.Controller(j["width"], write=int(j.get("write") or 12) > 12)
            about[k] = dict(tag=tag, made_by=j["made_by"])
            if (j.get("form") == "terms") != k.endswith("terms"):
                raise SystemExit(f"{tag}: another form than its name says")
            with form(j.get("form")):
                loss[c][k] = np.concatenate([judged(w.bind(x), fam[c], dev, ["common"] * len(x), B, "why") for x in d["P"][[row[s] for s in SEEDS]].cuda().split(AT_ONCE)]).round(5).tolist()
        print(c, json.dumps(read({c: loss[c]})[c]), round(time.time() - t0), "s", flush=True)
        RD.save("cells_terms" if "terms" in sys.argv else "cells", dict(cells=about, seeds=SEEDS, loss=loss, reading=read(loss), updates=F.MADE[0], complete=c == "other"))
