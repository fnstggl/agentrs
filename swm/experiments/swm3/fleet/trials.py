"""Does a researcher learn to try before it trains, and does it use what came out? (ledger G35.) Development.
Practice with J = 2 trials: before every training the researcher runs two experiments of 8 steps on copies of the network with other start weights, sees how each went, keeps its state, and then
trains a fresh network. The trials are paid for: the training proper is 16 steps shorter, so all arms make the same number of updates. Practised on varied trainings, 12 numbers, seeds 0-31.
Arms, judged under three conditions on ``develop`` (nobody practised ``changed`` or ``other``):
 no trials           the same practice without trials (48_v)
 trials              practised and judged with two trials (48_vt2)
 wrong outcome       the same researchers; in the trials everybody is shown what another network's trial did
 trials left out     the same researchers without trials, full length
 one factor          best fixed rule (of three) with the one factor that is best on ``near`` over the three conditions together
 given protocol      what a person would write: the same rule tries two factors for 8 steps, goes on with the one whose kept-out loss is lower; rule and pair of factors picked on ``near`` over the
                     three conditions together; same number of updates
RULES, fixed before the run; positive = ``trials`` is better; researchers and blocks of problems crossed; margin 0.005:
 trying pays          no trials minus trials            uses the outcome    wrong outcome minus trials            better than the given protocol      given protocol minus trials
 YES: mean at least 0.005 and interval above 0; NO: whole interval below 0.005; else OPEN. ``learned to investigate`` in a condition needs the first two.
python trials.py J learn.py ARGS ..          python trials.py read"""
import functools
import itertools
import json
import math
import os
import runpy
import sys
import time

import numpy as np

FACTORS, J, MARGIN = (0.06, 0.1, 0.18, 0.3, 0.55, 1.0, 1.8, 3.0), 2, 0.005
CONDS = ("home", "changed", "other")


def shifted(who_batch):
    """Every network is shown the readings of its neighbour's trial (same researcher, another problem)."""
    def seen(f):
        x = f.reshape(-1, who_batch, *f.shape[1:])
        return x.roll(1, 1).reshape(f.shape)
    return seen


def wrong(F, b):
    """Inside, the trials' readings are exchanged between the ``b`` problems of a researcher; the training proper sees its own."""
    import contextlib

    @contextlib.contextmanager
    def inside():
        usual = F.investigate
        F.investigate = lambda who, tr, J, graph=False, seen=None, h=None: usual(who, tr, J, graph, shifted(b), h)
        try:
            yield
        finally:
            F.investigate = usual
    return inside()


def each_its_factor(F, factors):
    """As why.rate, with a factor of its own for every network [G]."""
    import contextlib

    @contextlib.contextmanager
    def inside():
        usual = F.decode

        def decode(z, lay, T):
            c = usual(z, lay, T)
            c["lr"] = c["lr"] + factors.log().to(c["lr"].dtype).view(-1, *[1] * (c["lr"].dim() - 1))
            return c
        F.decode = decode
        try:
            yield
        finally:
            F.decode = usual
    return inside()


def choose(tried, final, whole):
    """Tables [conditions, factors, problems] of one rule on ``near`` -> (mean, best factor alone), (mean, best pair to try). ``tried``: kept-out loss after the trial, ``final``: outcome of the
    shorter training, ``whole``: of the full one."""
    one = min((float(whole[:, i].mean()), i) for i in range(whole.shape[1]))
    two = min((float(paired(tried, final, p).mean()), p) for p in itertools.combinations(range(whole.shape[1]), 2))
    return one, two


def paired(tried, final, p):
    """What the protocol ends with for the pair ``p``: for every problem the factor whose trial went better."""
    a, b = p
    return np.where(np.nan_to_num(tried[..., a, :], nan=9e9) <= np.nan_to_num(tried[..., b, :], nan=9e9), final[..., a, :], final[..., b, :])


def says(d):
    from why import cross
    g = cross(d)
    return {"gain": g, "reading": "YES" if g[0] >= MARGIN and g[1] > 0 else "NO" if g[2] < MARGIN else "OPEN"}


def read(L):
    """``L`` {condition: {arm: [rows, blocks]}}"""
    out = {}
    for c, x in L.items():
        d = lambda k: np.broadcast_to(x[k], x["trials"].shape) - x["trials"]
        o = {"loss": {k: round(float(np.mean(v)), 4) for k, v in x.items()}, "trying pays": says(d("no trials")), "uses the outcome": says(d("wrong outcome")), "better than the given protocol": says(d("given protocol")),
             "better than the same without trials": says(d("trials left out")), "better than one factor": says(d("one factor"))}
        o["learned to investigate"] = "SHOWN" if o["trying pays"]["reading"] == o["uses the outcome"]["reading"] == "YES" else "NOT SHOWN"
        out[c] = o
    return out


def main():
    import torch
    from confirm3 import constant
    from decay import Terms, terms
    from why import AT_ONCE, B, TUNE, blocks, conditions

    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    fam, pools, t0 = conditions()[0], {"near": PO.Pool("near"), "develop": PO.Pool("develop")}, time.time()
    man = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "manifests", "confirm_r4.json")))
    from swm2.investigation import rule as R
    C = constant(man)
    rules = {"tuned AdamW": R.inverse(lr=3e-3, wd=1e-4).to(torch.float32), "searched rule": C["searched rule"], "rule of 15 numbers": next(v for k, v in C.items() if "15" in k)}

    def targets(cond, pool, b, name, i):
        F.FAMILY["why"], grid = fam[cond]
        return F.Targets(pools[pool], [(name, "common", i)] * len(FACTORS), (name, i), b, "why", 0.25, dict(F.FAMILY["why"], layers=grid[i][:1], T=grid[i][1:]))

    def table(z, cond, pool, b, name):
        """(kept-out loss after 8 steps, outcome of the shorter training, outcome of the full one), each [factors, problems], for one fixed rule; the same problems as everybody. One row of
        networks per factor, all on the same problems, start weights and minibatches."""
        n, out = len(FACTORS), [[], [], []]
        for i in range(6):
            t = targets(cond, pool, b, name, i)
            with torch.no_grad(), each_its_factor(F, torch.tensor(FACTORS, device="cuda").repeat_interleave(b)), terms():
                who = Terms(torch.nn.functional.pad(z, (0, 15 - len(z))).cuda()[None].expand(n, -1))
                a = F.drive(who, t, t.init(0), F.CHUNK, None, True, 0)[2]["kept"]
                out[0].append((a[-1] / a[0]).reshape(n, -1))
                P = t.init(1)
                q = t.judge(P)
                for k, m in ((1, F.updates(t.T) - J * F.CHUNK), (2, F.updates(t.T))):
                    out[k].append(F.outcome(t.judge(F.drive(who, t, P, m, None, False, 1)[0]) / q).reshape(n, -1))
        return [torch.cat(x, 1).cpu().numpy() for x in out]
    F.FAST["on"] = False
    near = {k: [np.stack(x) for x in zip(*(table(z, c, "near", TUNE, "trials pick") for c in CONDS))] for k, z in rules.items()}
    picks = {k: choose(*x) for k, x in near.items()}
    one, two = min((v[0][0], k, v[0][1]) for k, v in picks.items()), min((v[1][0], k, v[1][1]) for k, v in picks.items())
    print("one factor:", one, "two to try:", two, round(time.time() - t0), "s", flush=True)
    loss, about = {}, {}

    def researcher(tag, cond, j, mixed=False):
        r, d = json.load(open(f"{RD.RUNS}/learn_varied_{tag}.json")), RD.load(f"learn_varied_{tag}")
        row = {x[2]: i for i, x in enumerate(r["rows"]) if x[0] and abs(x[1] - 1e-2) < 1e-9}
        if d["a"] != r["planned"] or r["planned"] != 256 or not set(range(32)) <= set(row) or int(r.get("write") or 12) != 12:
            raise SystemExit(f"{tag}: not the researchers of this comparison")
        if tag != "48_v":
            n = json.load(open(f"{RD.RUNS}/learn_varied_{tag}_trials.json"))
            if n["trials"] != J or n["weights"] != r["weights"]:
                raise SystemExit(f"{tag}: did not practise with {J} trials")
        about[tag] = dict(updates=r["target_steps"], wall_s=r["wall_s"])
        F.FAMILY["why"], grid = fam[cond]
        c, out = F.Controller(r["width"]), []
        import contextlib
        for x in d["P"][[row[s] for s in range(32)]].cuda().split(AT_ONCE):
            with wrong(F, B) if mixed else contextlib.nullcontext():
                out.append(RC.evaluate(c.bind(x), pools["develop"], ["common"] * len(x), "why", B=B, J=j, name="trials", raw=True, grid=grid)[0].flatten(1).cpu().numpy())
        return np.concatenate(out)
    for c in CONDS:
        i, p = one[2], two[2]
        full = table(rules[one[1]], c, "develop", B, "trials")[2][i]
        t = table(rules[two[1]], c, "develop", B, "trials")
        loss[c] = {"no trials": researcher("48_v", c, 0), "trials": researcher("48_vt2", c, J), "wrong outcome": researcher("48_vt2", c, J, True), "trials left out": researcher("48_vt2", c, 0),
                   "one factor": full[None], "given protocol": paired(t[0], t[1], p)[None]}
        now = read({k: {a: blocks(v) for a, v in x.items()} for k, x in loss.items()})
        print(c, json.dumps(now[c]), round(time.time() - t0), "s", flush=True)
        RD.save("trials", dict(cells=about, seeds=list(range(32)), picked={"one factor": [one[1], FACTORS[one[2]], one[0]], "two to try": [two[1], [FACTORS[x] for x in two[2]], two[0]], "all": {k: [v[0][0], FACTORS[v[0][1]], v[1][0], [FACTORS[x] for x in v[1][1]]] for k, v in picks.items()}},
                               loss={k: {a: v.round(5).tolist() for a, v in x.items()} for k, x in loss.items()}, reading=now, updates=F.MADE[0], complete=c == CONDS[-1]))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        main()
    else:
        from swm2.fleet import recurse as RC
        j = int(sys.argv[1])
        RC.World, RC.evaluate = functools.partial(RC.World, J=j), functools.partial(RC.evaluate, J=j)
        sys.argv = sys.argv[2:]
        runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[0]), run_name="__main__")
        from swm2.fleet import records as RD
        tag = f"learn_{sys.argv[2]}_{sys.argv[1]}_{sys.argv[4]}"
        RD.save(f"{tag}_trials", {"trials": j, "arguments": sys.argv, "weights": json.load(open(f"{RD.RUNS}/{tag}.json"))["weights"]})
