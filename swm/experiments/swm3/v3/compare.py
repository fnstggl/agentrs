"""Whoever picks children, on the same recorded pools, problem by problem. python compare.py NAME 0 FIELD REFERENCE WHO .. [m=12,24]
WHO: a record of scout.py, or RECORD@G.I (recur.py: decider of generation G, improver I; mean over its owners). Printed and kept: private loss after the pick, gain of the REFERENCE over every other one, paired by problem.
A ranking of recorded pools (R000039): says who forecasts better, not who does better research."""
import json
import sys
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, mirror as MI, records as RD, workspace as WS
from evidence import pair
from recur import J, prepared
from scout import Field, judge

if __name__ == "__main__":
    contract.check()
    name, field = sys.argv[1], sys.argv[3]
    who, kw = [a for a in sys.argv[4:] if "=" not in a], dict(a.split("=") for a in sys.argv[4:] if "=" in a)
    ms = tuple(map(int, kw.get("m", "12,24").split(",")))
    print("card", RD.cap(5), "GB", flush=True)
    res = {}
    for part in ("known", "new"):
        F, loss = Field(field, part), {}
        for w in who:
            rec, _, at = w.partition("@")
            d = RD.load(rec)
            if at:
                g, i = at.split(".")
                L = MI.unpack(d[f"{g} {i}"])
                O = L[0].plan.problems
                P = prepared(F, blind=d.get("blind", False))
                r = {m: J(SimpleNamespace(learners=L, each=torch.zeros(O)), {part: (F, P)}, O, ms=(m,))[part].mean(0) for m in ms}
            else:
                a = WS.Investigator(**d["cfg"]).cuda()
                a.load_state_dict(d["m"])
                o = judge(a.eval(), F, d["hear"], d["n"], ms=ms)
                r = {m: torch.stack([o[t][f"{m} investigator"] for t in o]).mean(0) for m in ms}
                for k in ("chance", "solve", "parent's score", "limit"):
                    loss[k] = {m: torch.stack([o[t][f"{m} {k}"] for t in o]).mean(0) for m in ms}
                loss["all"] = {m: torch.stack([o[t]["all"] for t in o]).mean(0) for m in ms}
            loss[w] = r
        res[part] = {m: dict(loss={k: round(float(v[m].mean()), 4) for k, v in loss.items()}, gain={k: pair(v[m], loss[who[0]][m]) for k, v in loss.items() if k != who[0]}, half=pair((loss["chance"][m] + loss["all"][m]) / 2, loss[who[0]][m])) for m in ms}
        for m in ms:
            print(part, m, json.dumps(res[part][m]), flush=True)
    RD.save(f"v3_compare_{name}", dict(field=field, who=who, results=res, complete=True))
