"""Does a trained researcher need what it sees? The same frozen researchers train the same networks (a) seeing the training they control, (b) seeing the training of another problem
of the batch, (c) seeing only the schedule. Everything is judged on the identical 1024 problems per pool on which learn.py compared researchers with fixed rules, with the last weights,
all seeds, none left out. Unit: seed; the two step sizes share seeds and practice streams and are averaged first (R000007/F20).
python probe.py FAMILY TAG ..      (TAG as in learn_FAMILY_TAG)"""
import json
import sys

import numpy as np
from scipy import stats

MARGIN = 0.005                                                                               # "nothing left of the lead" may be said only if the whole interval lies within +-MARGIN


def ci(x):
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def report(d):
    """From the per-seed losses only."""
    seed, out = np.array([r[2] for r in d["rows"]]), {}
    if len({json.dumps(v["problems"]) for v in d["pools"].values()}) != len(d["pools"]):
        raise RuntimeError("pools share problems")
    for k, v in d["pools"].items():
        L = {how: np.array(x) for how, x in v["loss"].items()}
        unit = lambda x: np.array([x[seed == s].mean() for s in sorted(set(seed))])
        own, rule = unit(L["own"]), v["rule"]["searched"]
        for how in ("other", "nothing"):
            left, cost = ci(rule - unit(L[how])), ci(unit(L[how]) - own)
            out[f"{k} seeing {how}"] = dict(cost=np.round(cost, 5).tolist(), lead_that_remains=np.round(left, 5).tolist(), nothing_left=bool(left[1] > -MARGIN and left[2] < MARGIN), units=len(own))
        out[f"{k} seeing its own"] = dict(lead=np.round(ci(rule - own), 5).tolist(), units=len(own), loss=round(float(own.mean()), 5), searched=round(rule, 5), adamw=round(v["rule"]["adamw"], 5))
    return out


def other(rows):
    """Every problem gets the observations of its neighbour (another problem, the same researcher, time, horizon and depth)."""
    import torch

    from swm2.fleet import engine as F

    def f(x):
        y = x.reshape(rows, -1, *x.shape[1:])
        z = torch.roll(y, 1, 1)
        s = list(F.SCHEDULE)
        z[..., s] = y[..., s]
        return z.reshape(x.shape)
    return f


def nothing(x):
    import torch

    from swm2.fleet import engine as F
    y = torch.zeros_like(x)
    y[..., list(F.SCHEDULE)] = x[..., list(F.SCHEDULE)]
    return y


if __name__ == "__main__":
    import torch

    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    from swm2.investigation import rule as R
    fam, pools = sys.argv[1], {k: PO.Pool(k) for k in ("near", "develop")}
    o = json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))
    for tag in sys.argv[2:]:
        d, j = RD.load(f"learn_{fam}_{tag}"), json.load(open(f"{RD.RUNS}/learn_{fam}_{tag}.json"))
        c, th, rec = F.Controller(j["width"], write=j.get("write", 12) > 12), d["P"].cuda(), {"tag": tag, "rows": j["rows"], "checkpoint": "last", "pools": {}}
        for k, p in pools.items():
            def run(who, n, seen=None):
                a, ids = RC.evaluate(who, p, ["common"] * n, fam, 4, 256, name="learn " + k, raw=True, seen=seen)
                return a.mean((1, 2)).cpu().numpy(), ids[0].flatten().tolist()
            loss, ids = {}, None
            for how in ("own", "other", "nothing"):
                part = [run(c.bind(x), len(x), {"own": None, "other": other(len(x)), "nothing": nothing}[how]) for x in th.split(16)]
                loss[how], new = np.concatenate([a for a, _ in part]).round(6).tolist(), part[0][1]
                if ids is not None and new != ids or any(q != new for _, q in part):
                    raise RuntimeError("different problems")
                ids = new
            z = torch.stack([R.inverse(lr=o["adamw"], wd=1e-4), torch.tensor(o["universal"], dtype=torch.float32)]).cuda()
            r, new = run(F.fixed(z), 2)
            if new != ids:
                raise RuntimeError("different problems")
            again = np.array(j["curve"][str(j["planned"])]["last"][k]).mean(1)
            print(tag, k, "largest difference from the stored judgement of the same researchers", round(float(np.abs(again - loss["own"]).max()), 5), flush=True)
            rec["pools"][k] = dict(digest=p.digest, problems=ids, loss=loss, rule=dict(adamw=float(r[0]), searched=float(r[1])))
        rec["report"] = report(rec)
        RD.save(f"probe_{fam}_{tag}", rec)
        print(json.dumps(rec["report"], indent=1), flush=True)
