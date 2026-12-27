"""Is the editing of improvers saturated after 64 steps? (review R000014/F41) saturation.py started anew for every length, and an editor sees its horizon: one that merely steps harder when
the horizon is short would have given the same table. Here one course with horizon 64 is watched after 8, 16, 32 and 64 steps: nothing the editor sees or remembers differs between the
lengths. The same improvers (weak ancestors of the 16 trial lineages), practice and draws for every editor: the ancestor itself and its first descendant. Restarts with horizon 8, 16 and 32
on the same draws are kept beside it. AdamW does not know a horizon, so its restarts must equal its prefixes bit by bit. Score: worth as in the lineages (their recipients, 480 problems).
Fixed before the run (worth of descendant-edited minus ancestor-edited, 16 lineages, 95% t intervals): SATURATED if the gap after 16 steps is above 0, the whole interval of the gap after 64
steps lies within +-0.0025, and the gap shrinks from 16 to 64 steps (interval above 0). Anything else leaves it open. The loss of networks trained by the edited is reported apart, unregistered.
python prefixes.py FAMILY LINEAGES,LINEAGES"""
import json
import sys
import time

import numpy as np
import torch

from swm2.fleet import engine as F, recurse as RC

MARKS, BOUND = (8, 16, 32, 64), 0.0025
ADAMW = (3e-3, 1e-2)


def prefixes(who, q, marks):
    """One course to the last mark, its weights at every mark: {steps: weights}."""
    seen = {}
    RC.course(who, q, marks[-1], after=lambda s: seen.update({s["a"]: torch.nan_to_num(s["P"]).clone()}) if s["a"] in marks else None)
    return seen


def restarts(who, ask, marks):
    """A course of its own for every length; the draws of step t have the same names in all of them."""
    return {m: torch.nan_to_num(RC.course(who, ask(), m)["P"]) for m in marks}


def verdict(gap):
    """``gap``: {steps: [lineages]}."""
    from saturation import test
    t = {m: test(np.asarray(g)) for m, g in gap.items()}
    shrink = test(np.asarray(gap[16]) - np.asarray(gap[64]))
    ok = t[16][1] > 0 and -BOUND < t[64][1] and t[64][2] < BOUND and shrink[1] > 0
    return {"gap": t, "shrinks from 16 to 64 steps by": shrink, "bound": BOUND, "verdict": "SATURATED: an early lead of the better editor is gone after 64 steps" if ok else "OPEN: saturation not shown"}


if __name__ == "__main__":
    from lineages import Improving, judge
    from prepare import editor, recipients, world
    from swm2.fleet import banks as BK, pool as PO, records as RD
    from swm2.investigation import rule as R
    from verify_lineages import worth
    fam, names, t0, made = sys.argv[1], sys.argv[2].split(","), time.time(), F.MADE[0]
    F.FAST.update(on=True, unroll=8, again=True)
    c, practice, bank, sub, rows, digests = editor(), PO.Pool("practice"), BK.Bank("bank_trial"), recipients(fam, 0.5), [], {}
    for name in names:
        rec = json.load(open(f"{RD.RUNS}/lineages_{name}.json"))
        first, n, base = rec["lineages"][0], len(rec["lineages"]), np.array(rec["R0"]["loss"])
        I0, I1 = (RD.load(f"lineages_{name}_{g}")["S"]["cur"].cuda() for g in (0, 1))
        imp = Improving(first, fam, practice, bank, "bank_trial")
        ask = lambda: RC.Pupils(c, I0, [("prefixes", first + i) for i in range(n)], world(fam, deep=0.5, end=0.0, sub_steps=16), practice, MARKS[-1], sub, tag=f"prefixes {first}")
        done = {}
        for k, who in (("ancestor", c.bind(I0)), ("descendant", c.bind(I1)), *((f"AdamW {x}", F.fixed(R.inverse(lr=x, wd=1e-4).cuda())) for x in ADAMW)):
            done[k, "fixed"], again = prefixes(who, ask(), MARKS), restarts(who, ask, MARKS[:-1])
            if k.startswith("AdamW"):
                if not all(torch.equal(again[m], done[k, "fixed"][m]) for m in again):
                    raise SystemExit(f"{k}: a restart differs from the prefix although this rule knows no horizon")
            else:
                done[k, "restart"] = {**again, MARKS[-1]: done[k, "fixed"][MARKS[-1]]}       # the last mark is the same course
        whole = torch.nan_to_num(RC.course(c.bind(I1), ask(), MARKS[-1])["P"])
        if not torch.equal(whole, done["descendant", "fixed"][MARKS[-1]]):
            raise SystemExit("watching a course changed it")
        print(name, "edited", round(time.time() - t0), "s", flush=True)
        for (k, schedule), d in done.items():
            for m, D in d.items():
                if schedule == "restart" and m == MARKS[-1]:
                    continue
                x = np.array(imp(lambda row: c.bind(D[row]), list(range(n)))["as_improver"]).reshape(n, 4, -1)
                nets = judge(c, D, [("lineage", first + i) for i in range(n)], bank, fam, "networks")[0].reshape(n, -1).mean(1).cpu().numpy()
                rows += [dict(lineage=first + i, editor=k, schedule=schedule, steps=m, worth=worth(x[i], base[i]), networks=float(nets[i])) for i in range(n)]
            RD.save(f"prefixes_{fam}", dict(rows=rows, lineages=names, marks=MARKS, bound=BOUND, updates=F.MADE[0] - made, complete=False))
            print(name, k, schedule, {m: round(float(np.mean([r["worth"] for r in rows if (r["editor"], r["schedule"], r["steps"]) == (k, schedule, m)])), 4) for m in d}, round(time.time() - t0), "s", flush=True)
    get = lambda k, s, m, what: np.array([r[what] for r in rows if (r["editor"], r["schedule"], r["steps"]) == (k, s if m != MARKS[-1] else "fixed", m)])
    out = {what: {s: verdict({m: sign * (get("descendant", s, m, what) - get("ancestor", s, m, what)) for m in MARKS}) for s in ("fixed", "restart")} for what, sign in (("worth", 1), ("networks", -1))}
    out["networks"] = {s: {k: v for k, v in x.items() if k != "verdict"} for s, x in out["networks"].items()}
    RD.save(f"prefixes_{fam}", dict(rows=rows, lineages=names, marks=MARKS, bound=BOUND, updates=F.MADE[0] - made, complete=True, reading=out))
    print(json.dumps(out, indent=1), flush=True)
