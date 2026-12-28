"""Does a researcher learn to try before it trains, and does it use what came out? (ledger G35.) Development.
Practice with J = 2 trials: before every training the researcher runs two experiments of 8 steps on copies of the network with other start weights, sees how each went, keeps its state, and then
trains a fresh network. The trials are paid for: the training proper is 16 steps shorter, so all arms make the same number of updates. Practised on varied trainings, 12 numbers, seeds 0-31.
Arms, judged under three conditions on ``develop`` (nobody practised ``changed`` or ``other``):
 no trials           the same practice without trials (48_v)
 trials              practised and judged with two trials (48_vt2)
 trials left out     the same researchers without trials, full length
 wrong outcome       the same researchers; in the trials everybody is shown all the readings of another network's trial, those before its first step too
 wrong response      as ``trials``, replayed: everything before a trial's updates is true, also how hard the problem is at the start; only what the updates did (all readings after them, the loss as a
                     change from the own starting loss) is that of another network of the same researcher
 same response       the same replay with the own readings: must give the same losses exactly, otherwise nothing is read
 batch mean          in the trials the networks of a researcher and block get the same rule, the mean of what it would write for each just then: still moves with the other problems and what came out
                     for them, so it is no fixed probe (R000030/F77); a number for information
 frozen probes       two rules per researcher, setting and tensor, the mean of what it writes for its first and second trial on ``near``, computed before ``develop`` is opened; the outcome is true, the
                     experiment depends on nothing that is judged
 one factor          best fixed rule (of three) with the one factor that is best on ``near`` over the three conditions together
 given protocol      what a person would write: the same rule tries two factors for 8 steps, goes on with the one whose kept-out loss is lower; rule and pair of factors picked on ``near`` over the
                     three conditions together; same number of updates
RULES, fixed before the run (those marked * after review R000029/F77, also before the run); positive = ``trials`` is better; researchers and blocks of problems crossed; margin 0.005:
 trying pays              no trials minus trials                    uses the outcome        wrong outcome minus trials             better than the given protocol    given protocol minus trials
 trials help the same*    trials left out minus trials              uses the response*      wrong response minus trials            chooses its experiments*         frozen probes minus trials
 YES: mean at least 0.005 and interval above 0; NO: whole interval below 0.005; else OPEN.
 what follows changes*    with the wrong response the step sizes after it (second trial, first stretch of the training proper) differ by at least 5% (mean |log ratio|)
``learned to use trials`` in a condition needs trying pays, trials help the same, uses the response and what follows changes. That there are two trials is given and not chosen by anybody.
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


def shifted(b, every=1):
    """Every network is shown the readings of the trial of the next network of its block (same researcher, another problem). Problem p of the ``b`` of a setting belongs to block p mod ``every``: nothing
    crosses from one of the blocks that the intervals count to another (R000031/F76)."""
    def seen(f):
        x = f.reshape(-1, b, *f.shape[1:])
        return x.roll(every, 1).reshape(f.shape)
    return seen


def foreign(own_before, after, b, shift, nf):
    """Readings after a trial's updates: those of the network ``shift`` places further, but the schedule is true and the level of the kept-out loss is the own starting level times the other's change."""
    x = after.reshape(-1, b, *after.shape[1:]).roll(shift, 1).reshape(after.shape).clone()
    if shift % b:
        x[..., :6] = after[..., :6]                                                          # schedule: engine.SCHEDULE
        x[..., nf + 3] = (own_before[..., nf + 3] * (1 + x[..., nf])).clamp(0, 2.5)         # kept columns of engine.reading: change since the start, .., level / 2
    return x


class Lab:
    """Stands in for engine.investigate: runs the trials in one of the ways above and writes down, for every network, step size and outcome of each trial and the step size with which the training
    proper begins."""

    def __init__(self, F, b, way="own", kept=None, probes=None, every=1):
        if b % every or b < 2 * every:
            raise ValueError("a block needs at least two problems of a setting")
        self.every = every
        self.F, self.b, self.way, self.old, self.kept, self.trying, self.rates, self.answers = F, b, way, kept, [], False, [], []
        self.probes, self.emitted, self.applied, self.moved, self.start, self.chosen = probes, [], [], [], [], []

    def __enter__(self):
        F = self.F
        self.usual = F.investigate, F.advance, F.drive

        def advance(tr, c, P, *a, **k):
            out = self.usual[1](tr, c, P, *a, **k)
            if self.trying or self.first:
                self.rates[-1].append(c["lr"].mean(1).float().cpu())
                self.moved[-1].append(((out[0] - P).norm(dim=1) / (P.norm(dim=1) + 1e-12)).float().cpu())
                self.first = False
            return out

        def drive(who, *a, **k):
            """The training proper: its first rule, and which of its states was kept in the end."""
            if self.trying or not self.first:
                return self.usual[2](who, *a, **k)

            def f(x, h=None):
                z, h = who(x, h)
                if len(self.start) < len(self.rates):
                    self.start.append(z)
                return z, h
            f.early = who.early
            out = self.usual[2](f, *a, **k)
            self.chosen.append(out[2]["chosen"].cpu() if "chosen" in out[2] else None)
            return out
        F.investigate, F.advance, F.drive, self.first = self.investigate, advance, drive, False
        return self

    def __exit__(self, *_):
        self.F.investigate, self.F.advance, self.F.drive = self.usual

    def investigate(self, who, tr, J, graph=False, seen=None, h=None):
        F, n, now, old = self.F, [0], [], self.old[len(self.kept)] if self.old else None

        def see(f):
            i, n[0] = n[0], n[0] + 1
            now.append(f)
            if self.way == "outcome":
                return shifted(self.b, self.every)(f)
            if self.way in ("response", "same") and i % 2:                                   # calls: before trial 1, after trial 1, before trial 2, after trial 2
                return foreign(f, old[i], self.b, int(self.way == "response"), F.NF) if self.way == "same" else foreign(now[i - 1], old[i], self.b, self.every, F.NF)
            return f

        def act(f, h=None):
            i, (z, h) = len(self.emitted[-1]), who(f, h)                                     # calls 0 and 2 act, 1 and 3 only take in what came out
            self.emitted[-1].append(z)
            if self.way == "mean":
                x = z.reshape(-1, self.b // self.every, self.every, *z.shape[1:])
                z = x.mean(1, keepdim=True).expand(x.shape).reshape(z.shape)
            if self.way == "frozen" and not i % 2:
                p = self.probes[len(self.kept) - 1][i // 2]
                if p.shape[1:] != z.shape[1:] or len(p) * self.b != len(z):
                    raise SystemExit("the frozen probes belong to other networks")
                z = p.repeat_interleave(self.b, 0)
            self.applied[-1].append(z)
            return z, h
        act.early = who.early
        for x in (self.rates, self.moved, self.emitted, self.applied):
            x.append([])
        self.kept.append(now)
        self.trying = True
        try:
            h = self.usual[0](act, tr, J, graph, see, h)
        finally:
            self.trying = False
        self.first = True
        self.answers.append([f[:, 0, F.NF].float().cpu() for f in now[1::2]])                # change of the kept-out loss in each trial
        return h


def freeze(lab, b):
    """The probes of ``frozen probes`` from trials on other problems: per setting, for each trial, the mean over the problems of what each researcher wrote [researchers, tensors, numbers]."""
    return [[x[2 * t].reshape(-1, b, *x[2 * t].shape[1:]).mean(1) for t in range(len(x) // 2)] for x in lab.emitted]


def exact(a, b, la, lb):
    """Whole action trace of two runs, bit by bit."""
    from donor import alike
    same = lambda x, y: len(x) == len(y) > 0 and all(len(u) == len(v) > 0 and all(alike(p, q) for p, q in zip(u, v)) for u, v in zip(x, y))
    return {"rules": same(a.emitted, b.emitted) and same(a.applied, b.applied), "step sizes": same(a.rates, b.rates), "moves": same(a.moved, b.moved), "first rule of the training": same([a.start], [b.start]),
            "state kept": same([a.chosen], [b.chosen]), "losses": bool(np.array_equal(la, lb))}


def sample(lab, loss, k=4):
    """The first networks of the first researcher in every setting: rules written and applied, answers, first update of the training, state kept, loss."""
    r, n = lambda x: [round(float(v), 4) for v in x], len(lab.kept)
    m = lambda z: [r(v) for v in z[:k].mean(1)]
    return [{"written for the trials": [m(z) for z in lab.emitted[i][::2]], "applied": [m(z) for z in lab.applied[i][::2]], "change of the loss": [r(x[:k]) for x in lab.answers[i]], "first rule of the training": m(lab.start[i]),
             "moves of the trials and of the first stretch": [r(x[:k]) for x in lab.moved[i]], "state kept": [int(x) for x in lab.chosen[i][:k]], "loss": r(loss[0].reshape(n, -1)[i][:k])} for i in range(n)]


def follows(x, y, b):
    """How much the step sizes after the first outcome differ between two ways, for every researcher: mean |log ratio| over its problems and the settings, [of the second trial], [of the start of the
    training proper]. ``x``, ``y``: one list per batch of researchers, in it one per setting (R000031/F77: researchers are counted, not batches)."""
    import torch
    out = [[], []]
    for u, v in zip(x, y):
        if not len(u) == len(v) > 0 or any(len(p) != len(q) for p, q in zip(u, v)):
            raise SystemExit("the two ways do not have the same actions")
        for n, k in enumerate((1, 2)):
            out[n] += torch.stack([torch.nan_to_num((p[k] - q[k]).abs(), nan=0.0).reshape(-1, b).mean(1) for p, q in zip(u, v)]).mean(0).tolist()
    return out


def habits(rates, answers, b):
    """Within a researcher: does a trial that went worse than those of its other networks make the next step sizes smaller? Correlations over problems, mean over researchers and settings."""
    import torch

    def r(x, y):
        x, y = (z.reshape(-1, b) - z.reshape(-1, b).mean(1, keepdim=True) for z in (x, y))
        return float(torch.nan_to_num((x * y).sum(1) / ((x * x).sum(1) * (y * y).sum(1) + 1e-12).sqrt(), nan=0.0).mean())
    m = lambda v: round(float(np.mean(v)), 4)
    return {"log step size: trial 1, trial 2, training": [m([float(x[k].mean()) for x in rates]) for k in range(3)], "change of loss in trial 1, trial 2": [m([float(x[k].mean()) for x in answers]) for k in range(2)],
            "correlation of the first outcome with the change of step size to trial 2 and to the training": [m([r(a[0], x[k] - x[0]) for x, a in zip(rates, answers)]) for k in (1, 2)]}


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


def read(L, after=None):
    """``L`` {condition: {arm: [rows, blocks]}}, ``after`` {condition: [change of the step size of the second trial, of the training]} when the response was a foreign one"""
    out = {}
    names = {"trying pays": "no trials", "uses the outcome": "wrong outcome", "better than the given protocol": "given protocol", "better than one factor": "one factor", "trials help the same": "trials left out",
             "uses the response": "wrong response", "chooses its experiments": "frozen probes", "against the batch mean, for information": "batch mean"}
    for c, x in L.items():
        o = {"loss": {k: round(float(np.mean(v)), 4) for k, v in x.items()}, **{n: says(np.broadcast_to(x[k], x["trials"].shape) - x["trials"]) for n, k in names.items()}}
        by = [float(np.mean(v)) for v in after[c]] if after else [0.0]
        o["what follows changes"] = {"by": [round(v, 4) for v in by], "reading": "YES" if max(by) >= 0.05 else "NO"}
        o["learned to use trials"] = "SHOWN" if all(o[k]["reading"] == "YES" for k in ("trying pays", "trials help the same", "uses the response", "what follows changes")) else "NOT SHOWN"
        out[c] = o
    return out


def main():
    import torch
    from confirm3 import constant
    from decay import Terms, terms
    from learn import mark
    from why import AT_ONCE, B, BLOCKS, TUNE, blocks, conditions

    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    fam, pools, t0 = conditions()[0], {"near": PO.Pool("near")}, time.time()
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

    def researchers(tag, cond):
        r, d = json.load(open(f"{RD.RUNS}/learn_varied_{tag}.json")), RD.load(f"learn_varied_{tag}")
        row = {x[2]: i for i, x in enumerate(r["rows"]) if x[0] and abs(x[1] - 1e-2) < 1e-9}
        if d["a"] != r["planned"] or r["planned"] != 256 or not set(range(32)) <= set(row) or int(r.get("write") or 12) != 12:
            raise SystemExit(f"{tag}: not the researchers of this comparison")
        if "weights" in r and [mark(x) for x in d["P"]] != r["weights"]["rows"]:
            raise SystemExit(f"{tag}: other weights than its record says")
        if tag != "48_v":
            n = json.load(open(f"{RD.RUNS}/learn_varied_{tag}_trials.json"))
            if n["trials"] != J or n["weights"] != r["weights"]:
                raise SystemExit(f"{tag}: did not practise with {J} trials")
        about[tag] = dict(updates=r["target_steps"], wall_s=r["wall_s"])
        F.FAMILY["why"], grid = fam[cond]
        c = F.Controller(r["width"])
        for x in d["P"][[row[s] for s in range(32)]].cuda().split(AT_ONCE):
            yield lambda j, pool="develop", b=B, name="trials", x=x: RC.evaluate(c.bind(x), pools[pool], ["common"] * len(x), "why", B=b, J=j, name=name, raw=True, grid=grid)[0].flatten(1).cpu().numpy()

    frozen = {}
    for c in CONDS:                                                                          # all probes before the first judged problem
        frozen[c] = []
        for go in researchers("48_vt2", c):
            with Lab(F, TUNE) as lab:
                go(J, "near", TUNE, "trials probes")
            frozen[c].append(freeze(lab, TUNE))
    pools["develop"] = PO.Pool("develop")                                                    # opened only now: rule, factors and probes stand (R000031/F77)

    def ways(cond):
        out, rates, answers, trace, good = {k: [] for k in ("trials", "trials left out", "wrong outcome", "wrong response", "batch mean", "frozen probes")}, {}, {}, {}, []
        for n, go in enumerate(researchers("48_vt2", cond)):
            out["trials left out"].append(go(0))
            own = None
            for name, way in (("trials", "own"), ("same response", "same"), ("wrong response", "response"), ("wrong outcome", "outcome"), ("batch mean", "mean"), ("frozen probes", "frozen")):
                with Lab(F, B, way, own and own.kept, frozen[cond][n], BLOCKS) as lab:
                    l = go(J)
                if own is None:
                    own, base = lab, l
                if way == "same":
                    good.append(exact(own, lab, base, l))
                    if not all(good[-1].values()):
                        raise SystemExit(f"{cond}: the replay is not faithful, nothing is read: {good[-1]}")
                    continue
                out[name].append(l)
                rates.setdefault(name, []).append(lab.rates)
                answers.setdefault(name, []).extend(lab.answers)
                if not n:
                    trace[name] = sample(lab, l)
        return {k: np.concatenate(v) for k, v in out.items()}, follows(rates["trials"], rates["wrong response"], B), {k: habits(sum(rates[k], []), answers[k], B) for k in rates}, trace, good
    after, how, traces, checks = {}, {}, {}, {}
    for c in CONDS:
        i, p = one[2], two[2]
        full = table(rules[one[1]], c, "develop", B, "trials")[2][i]
        t = table(rules[two[1]], c, "develop", B, "trials")
        x, after[c], how[c], traces[c], checks[c] = ways(c)
        loss[c] = {"no trials": np.concatenate([go(0) for go in researchers("48_v", c)]), **x, "one factor": full[None], "given protocol": paired(t[0], t[1], p)[None]}
        now = read({k: {a: blocks(v) for a, v in x.items()} for k, x in loss.items()}, after)
        print(c, json.dumps(now[c]), json.dumps(how[c]["trials"]), round(time.time() - t0), "s", flush=True)
        RD.save("trials", dict(cells=about, seeds=list(range(32)), picked={"one factor": [one[1], FACTORS[one[2]], one[0]], "two to try": [two[1], [FACTORS[x] for x in two[2]], two[0]], "all": {k: [v[0][0], FACTORS[v[0][1]], v[1][0], [FACTORS[x] for x in v[1][1]]] for k, v in picks.items()}},
                               loss={k: {a: v.round(5).tolist() for a, v in x.items()} for k, x in loss.items()}, behaviour=how, changes_per_researcher={k: [np.round(x, 5).tolist() for x in v] for k, v in after.items()}, trace=traces, checks=checks, probes={k: [[[p.mean(1).cpu().numpy().round(4).tolist() for p in x] for x in y] for y in v] for k, v in frozen.items()}, reading=now, updates=F.MADE[0], complete=c == CONDS[-1]))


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
