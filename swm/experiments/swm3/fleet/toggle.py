"""Relative decay alone, switched on and off at one step size: is it the decay, and does it need longer movement? (R000020/F59, ledger G29.) ``movement.py`` compared whole rules, each at its own
best step size (decay 1.35, neither 0.75), and held the rule with BOTH terms, with raw lengths. Here nothing but the strength b of  b P/(rms(P) + 0.001)  differs inside a pair.
Rules: the searched 12-number rule with its step size times 1.35 and 0.75, b = 0 and 0.05; those four values come from factorial.py, which chose them on ``near``. Home, pool ``develop``, fresh draws.
Length of an update = root mean square of  mask x scale x (change of P)  over the numbers that can act at all (inputs that are not always zero, hidden units and classes that exist): the change
of the weights the network really uses. The raw length over all numbers is written down beside it.
 held        b = 0.05, every update of every network scaled to the effective length that b = 0 had for that network at that update
 same state  b = 0.05, but kept is the state after the same update that b = 0 kept: choosing plays no part
 held, same state     both: then the way to the kept state is the same length by construction
RULES, fixed before the run, for step 1.35 (0.75 is reported). Intervals over 16 blocks of problems. DECAY HELPS AT A FIXED STEP if b = 0.05 gains over b = 0 with an interval above 0.
DOES NOT NEED LONGER MOVEMENT, for the kept state, if the matching of ``held, same state`` is valid (mean |log| at most 0.02, way to the kept state within 2%), it gains with an interval above 0
and keeps more than half of the gain (interval); NEEDS IT if it gains less than 0.005 and keeps less than half (whole intervals); else OPEN. For the last state the same with ``held``.
Checks: b = 0 must equal the plain 12-number rule number by number, or nothing is read.          python toggle.py"""
import contextlib
import json
import time

import numpy as np
import torch
from confirm3 import tracing
from decay import Terms, terms
from why import blocks as in_blocks
from why import conditions, interval

from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC

EACH, TOLERANCE, MARGIN, STEPS, PULL = 256, 0.02, 0.005, (1.35, 0.75), 0.05


def acting(tr):
    """[networks, numbers]: 1 where a number of P can change what the network says."""
    lay, G = tr.layout, tr.X.shape[0]
    seen, hid = (tr.X != 0).any(1), torch.ones(G, tr.hmax, dtype=torch.bool, device=tr.X.device) if tr.hm is None else tr.hm[:, 0] > 0
    out = []
    for i, (a, b) in enumerate(lay.shapes):
        into = tr.mask if i >= lay.n - 2 else hid
        frm = torch.ones(G, 1, dtype=torch.bool, device=hid.device) if i % 2 else seen if i == 0 else hid
        assert frm.shape[1] == a and into.shape[1] == b, (i, a, b, frm.shape, into.shape)
        out.append((frm[:, :, None] & into[:, None]).reshape(G, -1))
    return torch.cat(out, 1)


@contextlib.contextmanager
def watched(log, wanted=None, state=None):
    """Writes down effective and raw length of every update and the kept state. ``wanted`` [settings]: effective lengths to give; ``state`` [settings]: which state to keep instead of the best."""
    usual, now = {k: getattr(F, k) for k in ("step", "research")}, {}

    def step(c, lay, P, *a, **k):
        r = usual["step"](c, lay, P, *a, **k)
        d = r[0] - P
        n = (d * now["w"]).pow(2).sum(1).div(now["count"]).sqrt()
        if wanted is not None:
            d = d * (wanted[len(log)]["moved"][len(now["moved"])].to(n) / (n + 1e-30))[:, None]
            r, n = (P + d, *r[1:]), (d * now["w"]).pow(2).sum(1).div(now["count"]).sqrt()
        now["moved"].append(n.detach())
        now["raw"].append(d.pow(2).mean(1).sqrt().detach())
        return r

    def research(who, tr, J=0, graph=True, fresh=1, seen=None, record=False):
        m = acting(tr)
        now.update(w=m * tr.wsc, count=m.sum(1), moved=[], raw=[])
        if state is not None:
            want, turn = state[len(log)]["chosen"].to(m.device), iter(range(10 ** 6))
            tr.kept = lambda P: (want != next(turn)).to(P.dtype)                             # the lowest is kept; fixed rules do not look at these numbers
        o, rec = usual["research"](who, tr, J, graph, fresh, seen, True)
        n = len(now["moved"])
        log.append({"moved": torch.stack(now["moved"]).cpu(), "raw": torch.stack(now["raw"]).cpu(), "chosen": rec["chosen"].reshape(-1).cpu() if "chosen" in rec else torch.full((len(m),), -(-n // F.CHUNK))})
        return (o, rec) if record else o
    F.step, F.research = step, research
    try:
        yield
    finally:
        F.step, F.research = usual["step"], usual["research"]


def judged(rule, cond, pool, name, b=EACH, wanted=None, state=None, keep=0.25):
    """One rule [15], or [12] without the terms -> losses [settings x problems], what moved, digests of the draws."""
    F.FAMILY["toggle"], grid = cond
    draws, log, usual = [], [], F.Targets
    F.Targets = tracing(F, draws)
    try:
        with watched(log, wanted, state), (terms() if len(rule) == 15 else contextlib.nullcontext()):
            l, _ = RC.evaluate(Terms(rule[None]) if len(rule) == 15 else F.fixed(rule[None]), pool, ["common"], "toggle", B=b, name=name, raw=True, grid=grid, keep=keep)
    finally:
        F.Targets = usual
    return l.flatten().cpu().numpy(), log, draws


def way(log, k="moved"):
    """[networks]: summed length of all updates, and of those up to the kept state."""
    whole, kept = [], []
    for x in log:
        s = torch.cat([torch.zeros(1, x[k].shape[1], dtype=torch.float64), x[k].to(torch.float64).cumsum(0)])
        whole.append(s[-1])
        kept.append(s[(x["chosen"].long() * F.CHUNK).clamp(max=len(s) - 1), torch.arange(s.shape[1])])
    return torch.cat(whole).numpy(), torch.cat(kept).numpy()


def matching(got, want):
    off = torch.cat([torch.log((g["moved"] + 1e-30) / (w["moved"] + 1e-30)).abs().mean(0) for g, w in zip(got, want)]).mean()
    a, b = way(got)[1], way(want)[1]
    ratio = float(a.mean() / b.mean())
    return {"mean |log(realised / wanted)|": round(float(off), 5), "way to the kept state, realised / wanted": round(ratio, 4), "valid": bool(off <= TOLERANCE and abs(ratio - 1) <= TOLERANCE)}


def needs(off, on, held, fit):
    """The rule of the text above for one pair; losses [problems]."""
    b = [in_blocks(np.asarray(v, float)[None])[0] for v in (off, on, held)]
    gain, h, half = interval(b[0] - b[1]), interval(b[0] - b[2]), interval((b[0] - b[2]) - (b[0] - b[1]) / 2)
    say = "NOT READ: lengths were not met" if not fit["valid"] else "DOES NOT NEED LONGER MOVEMENT" if h[1] > 0 and half[1] > 0 else "NEEDS IT" if h[2] < MARGIN and half[2] < 0 else "OPEN"
    return {"decay over none": gain, "decay helps at a fixed step": bool(gain[1] > 0), "held over none": h, "held, minus half of the gain": half, "matching": fit, "reading": say}


def main():
    t0, home, develop = time.time(), conditions()[0]["home"], PO.Pool("develop")
    base = torch.tensor(json.load(open(f"{RD.RUNS}/opponents_wide.json"))["universal"], dtype=torch.float32)
    out, loss, ways, first = {}, {}, {}, {}
    for keep, how in ((0.25, "kept state"), (0.0, "last state")):
        for s in STEPS:
            z = base + torch.eye(12)[0] * (np.log(s) / 2.6)
            rule = lambda b: torch.cat([z, torch.tensor([0.0, b, 0.0])]).cuda()
            go = lambda r, **k: judged(r, home, develop, f"toggle {how}", keep=keep, **k)
            plain, off, on = go(z.cuda()), go(rule(0.0)), go(rule(PULL))
            arms = {"plain": plain, "off": off, "on": on, "held": go(rule(PULL), wanted=off[1])}
            if keep:
                arms.update({"same state": go(rule(PULL), state=off[1]), "held, same state": go(rule(PULL), wanted=off[1], state=off[1])})
            if any(a[2] != first.setdefault(how, off[2]) for a in arms.values()):
                raise SystemExit("arms judged on different draws")
            if not np.array_equal(plain[0], off[0]):
                raise SystemExit("strength 0 is not the plain rule")
            tag = f"{how}, step {s}"
            r = needs(off[0], on[0], arms["held, same state" if keep else "held"][0], matching(arms["held, same state" if keep else "held"][1], off[1]))
            if keep:
                r["same state over none"] = interval(in_blocks((off[0] - arms["same state"][0])[None])[0])
                r["held, own choice of state"] = {"over none": interval(in_blocks((off[0] - arms["held"][0])[None])[0]), "matching": matching(arms["held"][1], off[1])}
            out[tag], loss[tag] = r, {k: a[0].round(6).tolist() for k, a in arms.items()}
            ways[tag] = {k: {n: [in_blocks(x[None])[0].round(6).tolist() for x in way(a[1], n)] for n in ("moved", "raw")} for k, a in arms.items()}
            print(tag, json.dumps(r), round(time.time() - t0), "s", flush=True)
    RD.save("toggle", dict(steps=STEPS, pull=PULL, loss=loss, way=ways, way_is="[whole, up to the kept state] per block; moved = effective, raw = all numbers", draws=first, reading=out, updates=F.MADE[0], complete=True))


if __name__ == "__main__":
    main()
