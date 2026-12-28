"""Is it what a researcher sees in THIS training that helps, or only that it takes other steps than a sightless one? (ledger G36, after R000028/F76.) Development; nothing is learned here.
Every training is run once as usual and everything the researcher was shown is kept. Then the same researchers train the same networks again, with the same start weights and minibatches, while
the readings are replaced by kept ones; the schedule (time, horizon, kind, place and size of a tensor) stays true, and the optimizer works on the true gradients.
 own           the usual run
 again         its own kept readings: must give the same rules and losses, otherwise the tool is wrong and nothing is read
 donor         the readings of another network of the same researcher, depth and length, step by step
 sightless     researchers that practised without readings, same seeds (and once more with donors: must change nothing)
RULES, fixed before the run; positive = own readings are better; researchers and blocks of problems crossed; margin 0.005:
 reacts         with donors the step sizes change by at least 5% on average (mean of |log ratio|) and so do the moves of the weights
 useful         donor minus own: YES if at least 0.005 with an interval above 0; NO if the whole interval is below 0.005; else OPEN
 other steps    sightless minus donor: what remains of the lead over the sightless ones when the readings belong to somebody else (caution, or whatever else practice with readings left behind)
A gain is credited to seeing only where both ``reacts`` and ``useful`` say YES.
The first run (``donor.json``) was made by this file as of commit 2ba40aeb3.

python donor.py joint     after R000030/F76, written before the run (ledger G36, second amendment): donors and a milder replacement for the same checkpoints and draws, in one run (``donor_joint.json``)
 blocks         (R000031/F76) the intervals treat the 16 blocks of problems as independent. In the first run block j took its donors from block j-1, so its intervals hold only for the draws at hand. Here
                every exchange stays inside a block: of the 64 problems of a setting, those 16, 32 and 48 places further belong to the same block
 donor          the readings of the network 16 places further
 typical        the mean of the readings of the other three networks of the block (same researcher, depth, length and step). That is an average, not a neutral reading: nothing says what a researcher would
                do with it
 own readings help     donor minus own AND typical minus own at least 0.005 with intervals above 0, and step sizes and moves change by at least 5% with both (mean over researchers, each counted once)
 what remains          sightless minus donor and sightless minus typical are printed as numbers only. They do not tell caution from harm by wrong readings
Exact, or nothing is read: own readings again give the same rules, step sizes, moves and losses; donors change none of these four for sightless twins (rules for networks that a researcher has already
destroyed are left out and counted); own and sightless losses are those of the first run,
which must be there."""
import contextlib
import functools
import json
import os
import sys
import time

import numpy as np

CASES = {"writes, usual practice": ("wide", "48_write", "48_writeblind", True), "12 numbers, varied practice": ("varied", "48_v", "48_vblind", False)}
MARGIN, LEAST, NAME = 0.005, 0.05, "donor"


class Tape:
    """Keeps what is shown and what is written, call by call, or shows kept readings of other networks of the same researcher. The ``b`` problems of a setting form ``every`` blocks (problem p belongs to
    block p mod ``every``); ``shift`` 0: the own readings, 1: those of the next network of the block, "mean": the mean of the others of the block."""

    def __init__(self, schedule, b, kept=None, shift=0, every=1):
        if b % every or kept is not None and shift and b < 2 * every:
            raise ValueError("a block needs at least two problems of a setting")
        self.schedule, self.b, self.kept, self.shift, self.every, self.shown, self.wrote, self.moved, self.rates = list(schedule), b, kept, shift, every, [], [], [], []

    def other(self, k):
        x = k.reshape(-1, self.b // self.every, self.every, *k.shape[1:])
        if self.shift == "mean":
            x = x.nan_to_num(nan=0.0)
            return ((x.sum(1, keepdim=True) - x) / (x.shape[1] - 1)).reshape(k.shape).clone()
        return x.roll(self.shift, 1).reshape(k.shape).clone()

    def see(self, f):
        if self.kept is not None:
            k = self.other(self.kept[len(self.shown)]) if self.shift else self.kept[len(self.shown)].clone()
            k[..., self.schedule] = f[..., self.schedule]
            f = k
        self.shown.append(f)
        return f

    def around(self, who):
        def f(x, h=None):
            z, h = who(self.see(x), h)
            self.wrote.append(z)
            return z, h
        f.early = who.early
        return f


@contextlib.contextmanager
def moves(F, tape):
    """Inside, every stretch of updates leaves its step sizes and the size of the move of each network relative to its weights."""
    usual = F.advance

    def advance(tr, c, P, *a, **k):
        out = usual(tr, c, P, *a, **k)
        tape.rates.append(c["lr"])                                                           # log step size of every tensor, as the engine reads it from all the numbers written
        tape.moved.append(((out[0] - P).norm(dim=1) / (P.norm(dim=1) + 1e-12)))
        return out
    F.advance = advance
    try:
        yield
    finally:
        F.advance = usual


def change(a, b, n):
    """Mean |log ratio| of the step sizes and of the moves of two tapes for each of the ``n`` researchers."""
    import torch
    z = torch.stack([torch.nan_to_num((x - y).abs(), nan=0.0).reshape(n, -1).mean(1) for x, y in zip(a.rates, b.rates)]).mean(0)      # logarithms already
    m = torch.stack([torch.nan_to_num((torch.log(x + 1e-12) - torch.log(y + 1e-12)).abs(), nan=0.0).reshape(n, -1).mean(1) for x, y in zip(a.moved, b.moved)]).mean(0)
    return z.cpu().numpy(), m.cpu().numpy()


def says(d):
    from why import cross
    g = cross(d)
    return {"gain": g, "reading": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN"}


def read(L, moved):
    """``L`` {arm: [rows, blocks]}, ``moved`` {arm: (change of the step sizes [rows], of the moves [rows])}"""
    out = {"loss": {k: round(float(np.mean(v)), 4) for k, v in L.items()}, "lead over the sightless": says(L["sightless"] - L["own"])}
    for k in ("donor", "typical"):
        m = [float(np.mean(x)) for x in moved[k]]
        out[k] = {**says(L[k] - L["own"]), "step sizes and moves change by": [round(x, 4) for x in m], "reacts": "YES" if min(m) >= LEAST else "NO", "remains (a number, no reason)": says(L["sightless"] - L[k])["gain"]}
    out["own readings help"] = "YES" if all(out[k][w] == "YES" for k in ("donor", "typical") for w in ("reading", "reacts")) else "NOT SHOWN"
    return out


def alike(p, q, dead=False):
    """Bit by bit the same, not-a-number at the same places included. ``dead``: where the first run has no number any more (a network that its researcher destroyed), the second may have one."""
    import torch
    return p.shape == q.shape and bool(((p == q) | (p.isnan() & (q.isnan() | torch.tensor(dead, device=p.device)))).all())


def identical(a, b, la, lb, dead=False):
    """Rules, step sizes, moves and losses of two runs. ``dead`` as in ``alike``: a sightless researcher multiplies its readings by zero, which gives a number with a donor's readings and none with those of
    a network that is destroyed. Every action on a living network must be the same."""
    same = lambda x, y: len(x) == len(y) > 0 and all(alike(p, q, dead) for p, q in zip(x, y))
    return {"rules": same(a.wrote, b.wrote), "step sizes": same(a.rates, b.rates), "moves": same(a.moved, b.moved), "losses": bool(np.array_equal(la, lb))}


def destroyed(tape):
    """How many networks end a stretch without a number."""
    import torch
    n = max(len(m) for m in tape.moved)
    return int(sum(torch.stack([m.isnan() for m in tape.moved if len(m) == n]).any(0)))


def sample(tapes, losses, k=4):
    """What the first networks of the first researcher were shown and did, stretch by stretch, small enough to publish."""
    r = lambda x: [round(float(v), 5) for v in x]
    return {a: {"log step size, mean of the tensors": [r(x[:k].mean(1)) for x in t.rates[:24]], "relative move": [r(x[:k]) for x in t.moved[:24]], "change of the kept-out loss shown": [r(x[:k, 0, 13]) for x in t.shown[:24]],
                "loss": r(losses[a][0, :k])} for a, t in tapes.items()}


def main():
    import torch
    from learn import mark
    from why import AT_ONCE, B, BLOCKS, blocks, conditions

    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    fam, dev, t0, F.FAST["on"] = conditions()[0], PO.Pool("develop"), time.time(), False
    p = f"{RD.RUNS}/{NAME}.json"
    if not os.path.exists(p):
        raise SystemExit("the first run is not there: nothing to be the same as")
    first = json.load(open(p))["loss"]
    out, loss, checks, moved, trace, marks, dead = {}, {}, {}, {}, {}, {}, {}

    def researchers(family, tag, sees, write):
        j, d = json.load(open(f"{RD.RUNS}/learn_{family}_{tag}.json")), RD.load(f"learn_{family}_{tag}")
        row = {r[2]: i for i, r in enumerate(j["rows"]) if bool(r[0]) == sees and abs(r[1] - 1e-2) < 1e-9}
        if d["a"] != j["planned"] or j["planned"] != 256 or not set(range(32)) <= set(row) or (int(j.get("write") or 12) > 12) != write:
            raise SystemExit(f"{tag}: not the researchers of this comparison")
        if "weights" in j and [mark(x) for x in d["P"]] != j["weights"]["rows"]:
            raise SystemExit(f"{tag}: other weights than its record says")
        c, P = F.Controller(48, write=write), d["P"][[row[s] for s in range(32)]]
        marks[tag] = {"weights": [mark(x) for x in P], "named by the record": "weights" in j}
        return c, P.cuda(), F.sight([sees] * 32, c.nf, "cuda")

    def run(who, n, cond, tape):
        F.FAMILY["why"], grid = fam[cond]
        with moves(F, tape):
            return RC.evaluate(tape.around(who), dev, ["common"] * n, "why", B=B, name=NAME, raw=True, grid=grid)[0].flatten(1).cpu().numpy()
    for case, (family, sees, blind, write) in CASES.items():
        (c, P, s), (_, Q, z) = researchers(family, sees, True, write), researchers(family, blind, False, write)
        for cond in ("home", "changed", "other"):
            key, L, ch, good = f"{case}: {cond}", {k: [] for k in ("own", "donor", "typical", "sightless")}, {k: [] for k in ("donor", "typical")}, []
            for i in range(0, 32, AT_ONCE // 2):
                w, v, n = c.bind(P[i:i + AT_ONCE // 2], s[i:i + AT_ONCE // 2]), c.bind(Q[i:i + AT_ONCE // 2], z[i:i + AT_ONCE // 2]), len(P[i:i + AT_ONCE // 2])
                T, l = functools.partial(Tape, F.SCHEDULE, B, every=BLOCKS), {}
                t = {"own": T()}
                l["own"] = run(w, n, cond, t["own"])
                t |= {"again": T(t["own"].shown, 0), "donor": T(t["own"].shown, 1), "typical": T(t["own"].shown, "mean"), "sightless": T(), "sightless, donors": T(t["own"].shown, 1)}
                for k in ("again", "donor", "typical", "sightless", "sightless, donors"):
                    l[k] = run(v if k.startswith("sightless") else w, n, cond, t[k])
                good.append({"own readings again": identical(t["own"], t["again"], l["own"], l["again"]), "donors for the sightless": identical(t["sightless"], t["sightless, donors"], l["sightless"], l["sightless, donors"], True)})
                dead[key] = {k: dead.get(key, {}).get(k, 0) + destroyed(x) for k, x in t.items()}
                for k in ch:
                    ch[k].append(change(t["own"], t[k], n))
                for k in L:
                    L[k].append(l[k])
                if not i:
                    trace[key] = sample(t, l)
            L = {k: np.concatenate(x) for k, x in L.items()}
            far = {k: float(np.abs(L[k] - np.array(first[key][k])).max()) for k in ("own", "sightless")}
            checks[key] = {"exact": good, "networks destroyed": dead[key], "largest difference from the first run": far}
            if not all(x for g in good for y in g.values() for x in y.values()) or max(far.values()) > 1e-4:
                raise SystemExit(f"{key}: the replay is not faithful, nothing is read: {checks[key]}")
            moved[key] = {k: [np.concatenate([x[m] for x in v]).round(5).tolist() for m in (0, 1)] for k, v in ch.items()}
            loss[key], out[key] = {k: x.round(5).tolist() for k, x in L.items()}, read({k: blocks(x) for k, x in L.items()}, moved[key])
            print(key, json.dumps(out[key]), round(time.time() - t0), "s", flush=True)
            RD.save("donor_joint", dict(cases=CASES, seeds=list(range(32)), loss=loss, reading=out, blocks="problem p of a setting belongs to block p mod 16; donor p + 16, typical the mean of p + 16, p + 32, p + 48 (mod 64)", checks=checks, changes=moved, trace=trace, checkpoints=marks, updates=F.MADE[0], complete=len(out) == 3 * len(CASES)))


if __name__ == "__main__":
    if sys.argv[1:] != ["joint"]:
        raise SystemExit("the first run was made by commit 2ba40aeb3; here only: donor.py joint")
    main()
