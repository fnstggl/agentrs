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
python donor.py                 the comparison above
python donor.py typical         the same with a milder replacement, written after the first reading of the one above (ledger G36, amendment): in place of a donor's readings everybody is shown the
                                mean of the readings of all networks of the same researcher, depth, length and step. They fit nobody exactly but are extreme for nobody. ``donor`` in the record is
                                then this arm. Same checks, same rules."""
import contextlib
import functools
import json
import os
import sys
import time

import numpy as np

CASES = {"writes, usual practice": ("wide", "48_write", "48_writeblind", True), "12 numbers, varied practice": ("varied", "48_v", "48_vblind", False)}
MARGIN, LEAST, NAME = 0.005, 0.05, "donor"


def torch_mean(x):
    return x.nan_to_num(nan=0.0).mean(1, keepdim=True).expand(x.shape)


class Tape:
    """Keeps what is shown and what is written, call by call, or shows kept readings of the network ``shift`` places further among the ``b`` problems of the same researcher
    ("mean": the mean of all b)."""

    def __init__(self, schedule, b, kept=None, shift=0):
        self.schedule, self.b, self.kept, self.shift, self.shown, self.wrote, self.moved, self.rates = list(schedule), b, kept, shift, [], [], [], []

    def see(self, f):
        if self.kept is not None:
            k = self.kept[len(self.shown)]
            x = k.reshape(-1, self.b, *k.shape[1:])
            k = (torch_mean(x) if self.shift == "mean" else x.roll(self.shift, 1)).reshape(k.shape).clone()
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


def change(a, b):
    """Mean |log ratio| of the step sizes and of the moves of two tapes."""
    import torch
    z = torch.stack([(x - y).abs().mean() for x, y in zip(a.rates, b.rates)]).mean()         # logarithms already
    m = torch.stack([torch.nan_to_num((torch.log(x + 1e-12) - torch.log(y + 1e-12)).abs(), nan=0.0).mean() for x, y in zip(a.moved, b.moved)]).mean()
    return float(z), float(m)


def says(d):
    from why import cross
    g = cross(d)
    return {"gain": g, "reading": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN"}


def read(L, moved):
    """``L`` {arm: [rows, blocks]}, ``moved`` (steps, moves) with donors"""
    out = {"loss": {k: round(float(np.mean(v)), 4) for k, v in L.items()}, "step sizes and moves change by": [round(x, 4) for x in moved], "reacts": "YES" if min(moved) >= LEAST else "NO",
           "useful": says(L["donor"] - L["own"]), "other steps": says(L["sightless"] - L["donor"]), "lead over the sightless": says(L["sightless"] - L["own"])}
    out["credited to seeing"] = "YES" if out["reacts"] == out["useful"]["reading"] == "YES" else "NOT SHOWN"
    return out


def faithful(own, again, lo, la, sightless, donated):
    """The tool is trusted only if replaying the own readings changes nothing and donors change nothing for researchers that do not look."""
    import torch
    same = all(torch.equal(a, b) for a, b in zip(own.wrote, again.wrote)) and len(own.wrote) == len(again.wrote) and np.array_equal(lo, la)
    return {"own readings again": bool(same), "donors for the sightless": bool(np.array_equal(sightless, donated))}


def main(shift=1, record=NAME):
    import torch
    from learn import mark
    from why import AT_ONCE, B, blocks, conditions

    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    fam, dev, t0, F.FAST["on"] = conditions()[0], PO.Pool("develop"), time.time(), False
    out, loss = {}, {}

    def researchers(family, tag, sees, write):
        j, d = json.load(open(f"{RD.RUNS}/learn_{family}_{tag}.json")), RD.load(f"learn_{family}_{tag}")
        row = {r[2]: i for i, r in enumerate(j["rows"]) if bool(r[0]) == sees and abs(r[1] - 1e-2) < 1e-9}
        if d["a"] != j["planned"] or j["planned"] != 256 or not set(range(32)) <= set(row) or (int(j.get("write") or 12) > 12) != write:
            raise SystemExit(f"{tag}: not the researchers of this comparison")
        if "weights" in j and [mark(x) for x in d["P"]] != j["weights"]["rows"]:
            raise SystemExit(f"{tag}: other weights than its record says")
        c = F.Controller(48, write=write)
        return c, d["P"][[row[s] for s in range(32)]].cuda(), F.sight([sees] * 32, c.nf, "cuda")

    def run(who, n, cond, tape):
        F.FAMILY["why"], grid = fam[cond]
        with moves(F, tape):
            return RC.evaluate(tape.around(who), dev, ["common"] * n, "why", B=B, name=NAME, raw=True, grid=grid)[0].flatten(1).cpu().numpy()
    for case, (family, sees, blind, write) in CASES.items():
        (c, P, s), (_, Q, z) = researchers(family, sees, True, write), researchers(family, blind, False, write)
        for cond in ("home", "changed", "other"):
            L, moved, good = {k: [] for k in ("own", "donor", "sightless")}, [], []
            for i in range(0, 32, AT_ONCE // 2):
                w, v, n = c.bind(P[i:i + AT_ONCE // 2], s[i:i + AT_ONCE // 2]), c.bind(Q[i:i + AT_ONCE // 2], z[i:i + AT_ONCE // 2]), len(P[i:i + AT_ONCE // 2])
                T = functools.partial(Tape, F.SCHEDULE, B)
                own = T()
                lo = run(w, n, cond, own)
                again, donor, dark = T(own.shown, 0), T(own.shown, shift), T()
                la, ld, ls = run(w, n, cond, again), run(w, n, cond, donor), run(v, n, cond, dark)
                good.append(faithful(own, again, lo, la, ls, run(v, n, cond, T(own.shown, shift))))
                moved.append(change(own, donor))
                for k, x in (("own", lo), ("donor", ld), ("sightless", ls)):
                    L[k].append(x)
            if not all(all(g.values()) for g in good):
                raise SystemExit(f"{case}, {cond}: the replay is not faithful, nothing is read: {good}")
            L = {k: np.concatenate(x) for k, x in L.items()}
            loss[f"{case}: {cond}"], out[f"{case}: {cond}"] = {k: x.round(5).tolist() for k, x in L.items()}, read({k: blocks(x) for k, x in L.items()}, np.mean(moved, 0).tolist())
            print(case, cond, json.dumps(out[f"{case}: {cond}"]), round(time.time() - t0), "s", flush=True)
            RD.save(record, dict(cases=CASES, shown=shift, seeds=list(range(32)), loss=loss, reading=out, faithful=good, updates=F.MADE[0], complete=len(out) == 3 * len(CASES)))


if __name__ == "__main__":
    main(*(("mean", "donor_typical") if "typical" in sys.argv else ()))
