"""Does the gain of the two terms need larger movement of the networks? (R000019/F57, ledger G27.) ``factorial.py`` compared averages of movement on other problems; here movement is set, network by
network and update by update, and what was realised is recorded on the problems that are judged. Fixed rules only, home, pool ``develop``, draws of their own.
Rules, from the grid of factorial.py by its losses on ``near``, every cell at ITS OWN best strengths and step: neither, gradient, decay, both.
 held     the rule with both terms, every update of every network scaled to the length that ``neither`` had for the same network at the same update (same problem, start weights, minibatches)
 pushed   ``neither``, every update scaled to the length that ``both`` had
Length = root mean square over a network's numbers.
RULES, fixed before the run. Matching is VALID if the mean over networks of |log(realised / wanted)|, over all updates, is at most 0.02, and the way to the state that is kept differs by at most a
tenth on average; else nothing is read. THE GAIN NEEDS THE MOVEMENT if what ``held`` gains over ``neither`` lies below 0.005 with its whole interval, it keeps less than half of the gain
(interval), AND letting go (held against both) gains, with an interval above 0. THE GAIN DOES NOT NEED IT if ``held`` gains with an interval above 0 and keeps more than half. Else OPEN. MOVEMENT ALONE HELPS if ``pushed`` gains over ``neither``, above 0.
A single term HELPS ALONE if its cell gains over ``neither``, above 0. Intervals over 16 blocks of problems (6 settings x 256).          python movement.py
python movement.py last     the same with every network judged as it stands after its last update, no state chosen and no rows held out for choosing: then all of the way is matched. Added after the
                            first run, whose way to the kept state missed the tolerance (1.15 times), and before this one."""
import contextlib
import json
import sys
import time

import numpy as np
import torch
from confirm3 import tracing
from decay import Terms, terms
from why import blocks as in_blocks
from why import conditions, interval

from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC

EACH, TOLERANCE, NEAR_ENOUGH, MARGIN = 256, 0.02, 0.1, 0.005


@contextlib.contextmanager
def lengths(log, wanted=None):
    """Writes down the length of every update of every network and the update after which its kept state stood; with ``wanted`` [settings][updates, networks] every update is given that length."""
    usual, now = {k: getattr(F, k) for k in ("step", "research")}, []

    def step(c, lay, P, *a, **k):
        r = usual["step"](c, lay, P, *a, **k)
        d = r[0] - P
        n = d.pow(2).mean(1).sqrt()
        if wanted is not None:
            w = wanted[len(log)]["moved"][len(now)].to(n)
            d = d * (w / (n + 1e-30))[:, None]
            r, n = (P + d, *r[1:]), d.pow(2).mean(1).sqrt()
        now.append(n.detach())
        return r

    def research(who, tr, J=0, graph=True, fresh=1, seen=None, record=False):
        o, rec = usual["research"](who, tr, J, graph, fresh, seen, True)
        log.append({"moved": torch.stack(now).cpu(), "chosen": rec["chosen"].reshape(-1).cpu() if "chosen" in rec else torch.full(now[0].shape, len(now))})
        now.clear()
        return (o, rec) if record else o
    F.step, F.research = step, research
    try:
        yield
    finally:
        F.step, F.research = usual["step"], usual["research"]


def judged(rule, cond, pool, name, b=EACH, wanted=None, keep=0.25):
    """One rule [15] -> losses [settings x problems], what moved, digests of the draws."""
    F.FAMILY["movement"], grid = cond
    draws, log, usual = [], [], F.Targets
    F.Targets = tracing(F, draws)
    try:
        with lengths(log, wanted), terms():
            l, _ = RC.evaluate(Terms(rule[None]), pool, ["common"], "movement", B=b, name=name, raw=True, grid=grid, keep=keep)
    finally:
        F.Targets = usual
    return l.flatten().cpu().numpy(), log, draws


def way(log):
    """[networks]: summed length of all updates, and of those up to the kept state (states are kept every CHUNK updates; 0 = the start)."""
    whole, kept = [], []
    for x in log:
        s = torch.cat([torch.zeros(1, x["moved"].shape[1]), x["moved"].to(torch.float64).cumsum(0)])
        whole.append(s[-1])
        kept.append(s[(x["chosen"].long() * F.CHUNK).clamp(max=len(s) - 1), torch.arange(s.shape[1])])
    return torch.cat(whole).numpy(), torch.cat(kept).numpy()


def matching(got, want):
    """How well the lengths were met: update by update, and on the way to the kept state."""
    off = torch.cat([torch.log((g["moved"] + 1e-30) / (w["moved"] + 1e-30)).abs().mean(0) for g, w in zip(got, want)]).mean()
    a, b = way(got)[1], way(want)[1]
    return {"mean |log(realised / wanted)|": round(float(off), 5), "way to the kept state, realised / wanted": round(float(a.mean() / b.mean()), 4), "valid": bool(off <= TOLERANCE and abs(a.mean() / b.mean() - 1) <= NEAR_ENOUGH)}


def read(loss, fit):
    """``loss``: {arm: [problems]}, ``fit``: {held, pushed: matching}."""
    b = {k: in_blocks(np.asarray(v, float)[None])[0] for k, v in loss.items()}
    gain = lambda a, c: interval(b[a] - b[c])
    out = {"loss": {k: round(float(np.mean(v)), 4) for k, v in loss.items()}, "over neither": {k: gain("neither", k) for k in b if k != "neither"}, "both over the better single term": {k: gain(k, "both") for k in ("gradient", "decay")},
           "letting go": gain("held", "both"), "held keeps, minus half": interval((b["neither"] - b["held"]) - (b["neither"] - b["both"]) / 2), "matching": fit}
    h, free, half = out["over neither"]["held"], out["letting go"], out["held keeps, minus half"]
    out["needs the movement"] = "NOT READ: lengths were not met" if not fit["held"]["valid"] else "THE GAIN NEEDS THE MOVEMENT" if h[2] < MARGIN and half[2] < 0 and free[1] > 0 else "THE GAIN DOES NOT NEED IT" if h[1] > 0 and half[1] > 0 else "OPEN"
    out["movement alone"] = "NOT READ: lengths were not met" if not fit["pushed"]["valid"] else "HELPS" if out["over neither"]["pushed"][1] > 0 else "NOT SHOWN TO HELP"
    out["single terms at their own best"] = {k: "HELPS ALONE" if out["over neither"][k][1] > 0 else "NOT SHOWN TO HELP ALONE" for k in ("gradient", "decay")}
    return out


def cells(d):
    """{cell: index} of the best rule on ``near`` with neither, only one or both strengths above 0."""
    near, has = np.asarray(d["near"], float), [(r[1] > 0, r[2] > 0) for r in d["rules"]]
    return {k: min((i for i, x in enumerate(has) if x == want), key=lambda i: near[i]) for k, want in {"neither": (False, False), "gradient": (True, False), "decay": (False, True), "both": (True, True)}.items()}


if __name__ == "__main__":
    t0, home, develop, d = time.time(), conditions()[0]["home"], PO.Pool("develop"), json.load(open(f"{RD.RUNS}/factorial.json"))
    base, pick = torch.tensor(json.load(open(f"{RD.RUNS}/opponents_wide.json"))["universal"], dtype=torch.float32), cells(d)
    rule = {k: torch.cat([base + torch.eye(12)[0] * (np.log(d["rules"][i][0]) / 2.6), torch.tensor([*d["rules"][i][1:], 0.0])]).cuda() for k, i in pick.items()}
    print({k: d["rules"][i] for k, i in pick.items()}, flush=True)
    loss, log, draws, last = {}, {}, {}, "last" in sys.argv
    for k, (r, want) in {**{k: (k, None) for k in rule}, "held": ("both", "neither"), "pushed": ("neither", "both")}.items():
        l, log[k], draws[k] = judged(rule[r], home, develop, "movement last" if last else "movement", wanted=log[want] if want else None, keep=0.0 if last else 0.25)
        loss[k] = l.round(5).tolist()
    if len({json.dumps(x) for x in draws.values()}) != 1:
        raise SystemExit("arms judged on different draws")
    out = read(loss, {"held": matching(log["held"], log["neither"]), "pushed": matching(log["pushed"], log["both"])})
    out["way, over that of neither"] = {k: [round(float(a.mean() / b.mean()), 3) for a, b in zip(way(v), way(log["neither"]))] for k, v in log.items()}
    print(json.dumps(out, indent=1), round(time.time() - t0), "s")
    RD.save("movement_last" if last else "movement", dict(rules={k: d["rules"][i] for k, i in pick.items()}, loss=loss, way={k: [x.round(6).tolist() for x in way(v)] for k, v in log.items()}, draws=draws["neither"], reading=out, updates=F.MADE[0], complete=True))
