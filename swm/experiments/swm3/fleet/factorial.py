"""Gradient term or decay term? (R000018/F54, ledger G24.) ``decay.py`` compared rules with decay and rules with decay AND the gradient term, never the gradient term alone, so it could not say
which of the two won back what. Here both are crossed, on one base (the searched rule), with fresh draws:
 u = rule(step size x f) + a g/sqrt(v) + b P/rms(P)      f in STEPS, a in GRADIENT, b in DECAY: every combination
Chosen on pool ``near``: a and b are those of the best rule that has both. The four cells (0, 0), (a, 0), (0, b), (a, b) are then compared three ways:
 same step       all four with the f of the best rule that has both
 same movement   the f at which a cell's networks move as far per update, on ``near``, as those of cell (0, 0) at its best f (nearest of STEPS; what is left of the difference is reported)
 own step        each cell with the f that suits it best on ``near``
Judged on pool ``develop`` under a name no earlier run used (new draws of problems, start weights and minibatches from the same pool; not new tables), together with the researchers that write
functions, on the same draws; every judged batch carries the digests of its draws and is refused beside others. Home only.
RULES, fixed before the run, for each way. LEAD = cell (0, 0) at its own best step against the researchers. A term EARNS HALF THE LEAD if both of its conditional effects (the other term absent,
the other present), minus half the lead, have an interval above 0. It ADDS SOMETHING if both intervals are above 0; ADDS NOTHING SHOWN otherwise. BOTH TOGETHER the same for (a, b) against (0, 0).
The main reading is ``own step``. Development.          python factorial.py"""
import contextlib
import json
import time

import numpy as np
import torch
from confirm3 import tracing
from decay import AT_ONCE, Terms, terms
from why import B, conditions, cross
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC

STEPS, GRADIENT, DECAY = (0.1, 0.16, 0.24, 0.32, 0.42, 0.55, 0.75, 1.0, 1.35, 1.8), (0.0, 0.03, 0.06, 0.12, 0.3, 0.6), (0.0, 0.012, 0.025, 0.05, 0.1, 0.2, 0.4)   # finer and lower after a first pick on near ended at the edge, before anything was judged
TAGS = {"written, never saw any": ("48_writeblind", False), "written, sees": ("48_write", True)}
CELLS = {"neither": (0, 0), "gradient": (1, 0), "decay": (0, 1), "both": (1, 1)}


@contextlib.contextmanager
def moving(log):
    """Length of every update of every network, over the root of its size, mean over the updates of a training: one tensor [networks] per setting."""
    usual, now = {k: getattr(F, k) for k in ("step", "research")}, []

    def step(c, lay, P, *a, **k):
        r = usual["step"](c, lay, P, *a, **k)
        now.append((r[0] - P).detach().pow(2).mean(1).sqrt())
        return r

    def research(*a, **k):
        r = usual["research"](*a, **k)
        log.append(torch.stack(now).mean(0).cpu())
        now.clear()
        return r
    F.step, F.research = step, research
    try:
        yield
    finally:
        F.step, F.research = usual["step"], usual["research"]


def judged(who, R, cond, pool, name, b=B):
    """-> losses [R, settings x problems], digests of the draws, movement [R]."""
    F.FAMILY["factorial"], grid = cond
    draws, moved, usual = [], [], F.Targets
    F.Targets = tracing(F, draws)
    try:
        with moving(moved):
            l, _ = RC.evaluate(who, pool, ["common"] * R, "factorial", B=b, name=name, raw=True, grid=grid)
    finally:
        F.Targets = usual
    return l.flatten(1).cpu().numpy(), draws, torch.stack(moved).reshape(len(grid), R, -1).mean((0, 2)).numpy()


def together(parts):
    """Batches of one arm. Batches of the same size must have the same draws; the draws of a problem do not depend on the batch, the digest does."""
    seen = {}
    for l, d, _ in parts:
        if seen.setdefault(len(l), d) != d:
            raise RuntimeError("batches of one comparison with different draws")
    return np.concatenate([x[0] for x in parts]), seen, np.concatenate([x[2] for x in parts])


def same_draws(*seen):
    """All arms of the comparison were judged in batches of at least one common size, and in that size on the same draws."""
    for n in {n for s in seen for n in s}:
        have = [json.dumps(s[n]) for s in seen if n in s]
        if len(have) != len(seen) or len(set(have)) != 1:
            raise RuntimeError("arms judged on different problems, start weights or minibatches")


def choose(rules, near, moved):
    """``rules`` [(f, a, b)], ``near`` their losses, ``moved`` their movement -> strengths and, for each way of comparing, the rule of every cell and what is left of the difference in movement."""
    near, moved = np.asarray(near, float), np.asarray(moved, float)
    at = {r: i for i, r in enumerate(rules)}
    f, a, b = rules[min((i for i, r in enumerate(rules) if r[1] and r[2]), key=lambda i: near[i])]
    best = lambda x, y, key: min((at[g, x, y] for g in STEPS), key=key)
    cell = {k: (a * i, b * j) for k, (i, j) in CELLS.items()}
    own = {k: best(*c, lambda i: near[i]) for k, c in cell.items()}
    far = moved[own["neither"]]
    pick = {"own step": own, "same step": {k: at[f, *c] for k, c in cell.items()}, "same movement": {k: best(*c, lambda i: abs(np.log(moved[i] / far))) for k, c in cell.items()}}
    return dict(gradient=a, decay=b, step=f), pick, {w: {k: round(float(moved[i] / far), 3) for k, i in p.items()} for w, p in pick.items()}


def read(pick, dev, writers):
    """``dev``: {rule: [problems]}, ``writers``: {arm: [researchers, problems]} -> for every arm and way of comparing: effects and readings."""
    out = {}
    for arm, w in writers.items():
        w = np.asarray(w, float)
        wide = lambda x: in_blocks(np.repeat(np.asarray(x, float)[None], len(w), 0))
        lead = wide(dev[pick["own step"]["neither"]]) - in_blocks(w)
        out[arm] = {"lead over the rule with neither term": cross(lead)}
        for way, p in pick.items():
            x = {k: wide(dev[i]) for k, i in p.items()}
            e = {"gradient": (x["neither"] - x["gradient"], x["decay"] - x["both"]), "decay": (x["neither"] - x["decay"], x["gradient"] - x["both"]), "both together": (x["neither"] - x["both"],)}
            r = out[arm][way] = {"lead left over the rule with both": cross(x["both"] - in_blocks(w)), "more together than one by one": cross(x["gradient"] + x["decay"] - x["neither"] - x["both"])}
            for k, v in e.items():
                eff, half = [cross(y) for y in v], [cross(y - lead / 2) for y in v]
                r[k] = {**dict(zip(("alone", "beside the other") if len(v) > 1 else ("effect",), eff)), "minus half the lead": half,
                        "reading": "EARNS HALF THE LEAD" if all(h[1] > 0 for h in half) else "ADDS SOMETHING" if all(y[1] > 0 for y in eff) else "ADDS NOTHING SHOWN"}
    return out


if __name__ == "__main__":
    t0, home, near, develop = time.time(), conditions()[0]["home"], PO.Pool("near"), PO.Pool("develop")
    base = torch.tensor(json.load(open(f"{RD.RUNS}/opponents_wide.json"))["universal"], dtype=torch.float32)
    rules = [(f, a, b) for f in STEPS for a in GRADIENT for b in DECAY]
    Z = torch.stack([torch.cat([base + torch.eye(12)[0] * (np.log(f) / 2.6), torch.tensor([a, b, 0.0])]) for f, a, b in rules]).cuda()

    def fixed(ix, pool, name):
        with terms():
            return together([judged(Terms(Z[x.cuda()]), len(x), home, pool, name) for x in torch.tensor(list(ix)).split(AT_ONCE)])
    l, _, moved = fixed(range(len(rules)), near, "factorial pick")
    strengths, pick, movement = choose(rules, l.mean(1), moved)
    print("chosen on near", strengths, {w: {k: rules[i] for k, i in p.items()} for w, p in pick.items()}, "movement", movement, round(time.time() - t0), "s", flush=True)
    n, use = 8, sorted({i for p in pick.values() for i in p.values()})
    use += [use[0]] * (-len(use) % n)                                                        # full batches of the size the researchers are judged in, so that one digest covers all arms
    with terms():
        l2, seen, _ = together([judged(Terms(Z[use[i:i + n]]), n, home, develop, "factorial") for i in range(0, len(use), n)])
    dev, writers, seeds = {i: l2[j] for j, i in enumerate(use)}, {}, {}
    for arm, (tag, sees) in TAGS.items():
        j, W = json.load(open(f"{RD.RUNS}/learn_wide_{tag}.json")), RD.load(f"learn_wide_{tag}")["P"].cuda()
        if bool(j["rows"][0][0]) != sees or j["write"] != 47:
            raise SystemExit(f"{tag}: not the researchers this arm names")
        c = F.Controller(j["width"], write=True)
        writers[arm], s, _ = together([judged(c.bind(x, None if sees else F.sight([False] * n, c.nf, "cuda")), n, home, develop, "factorial") for x in W.split(n)])
        same_draws(seen, s)
        seeds[arm] = [r[2] for r in j["rows"]]
        out = read(pick, dev, writers)
        print(arm, json.dumps(out[arm], indent=1), round(time.time() - t0), "s", flush=True)
    RD.save("factorial", dict(rules=rules, near=l.mean(1).round(6).tolist(), moved=moved.round(8).tolist(), strengths=strengths, pick=pick, movement=movement, draws={str(k): v for k, v in seen.items()}, seeds=seeds, reading=out,
                              develop={str(i): v.round(5).tolist() for i, v in dev.items()}, writers={k: v.round(5).tolist() for k, v in writers.items()}, updates=F.MADE[0], complete=True))
