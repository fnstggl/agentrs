"""Trusted evaluation of a learner in one world. The learner object sees the Lab only; the Judge is used after the run is over."""
from __future__ import annotations

import numpy as np

from . import worlds as W
from .core import Ledger, rng_of
from .learner import Agent


def predict(fz, canon, T, spec):
    """Belief-weighted mean rollout of a frozen state."""
    B = canon["y0"].shape[-1]
    m = fz["W"].shape[1]
    X, Y = fz["space"].rollout(np.tile(fz["W"], (1, B)), canon, T)
    f = lambda Z: None if Z is None else (Z.reshape(Z.shape[:-1] + (B, m)) * fz["p"]).sum(-1)
    s = Y.reshape(Y.shape[:-1] + (B, m))
    return f(X), f(Y), np.sqrt((((s - f(Y)[..., None]) ** 2) * fz["p"]).sum(-1))


def cut(canon, n):
    """Evaluator probes as seen by a learner that observes only the first n nodes."""
    c = dict(canon)
    for k in ("y0",):
        c[k] = canon[k][:, :n]
    c["u"] = canon["u"][:, :, :, :n]
    for k in ("pres", "clamp_on", "clamp"):
        c[k] = canon[k][:, :n]
    c["adj"] = canon["adj"][:, :n, :n]
    return c


def pad(Y, n):
    return Y if Y.shape[2] == n else np.concatenate([Y, np.zeros(Y.shape[:2] + (n - Y.shape[2],) + Y.shape[3:])], 2)


def area(errs, grid=W.GRID, upto=None):
    """J: minus the normalised area under e(b)."""
    g = np.array(grid)
    return -float(np.trapezoid(np.asarray(errs), g) / (g[-1] - g[0]))


def run_episode(L, weights, world, judge, seed=0, library=(), history=None, grid=W.GRID, obs_mode="full", decide=True, trace=False, budget=W.BUDGET, ledger=None,
                **over):
    """One discovery episode. ``history``: a list of (action, measured run) replayed instead of choosing (matched evidence)."""
    led = ledger or Ledger()
    lab = W.Lab(world, led, obs_mode, budget)
    ag = Agent(L, weights, lab, rng_of("agent", seed, *world.key), library, led, trace=trace, **over)
    snaps = [(0.0, ag.freeze())]
    if history is not None:
        for a, tr in history:
            ag.absorb(a, tr)
            snaps.append((tr["spent"], ag.freeze()))
    else:
        while ag.step():
            snaps.append((lab.spent(), ag.freeze()))
    with led.time("judge"):
        out = score_snaps(snaps, world, judge, grid, decide, lab.spec)
    led.add("episodes")
    out.update(key=list(world.key), family=world.family, engine=world.engine, trials=len(ag.trials), invented=ag.invented, spent=snaps[-1][0], seed=seed,
               beliefs=dict(zip([h["id"] for h in ag.hyps], np.round(ag.beliefs(), 4).tolist())), top=ag.hyps[int(np.argmax(ag.beliefs()))]["id"],
               preq=[round(x, 4) for x in ag.rules[ag.hyps[int(np.argmax(ag.beliefs()))]["id"]].preq])
    return out, ag


def score_snaps(snaps, world, judge, grid=W.GRID, decide=True, spec=None):
    n = (spec or world.spec())["N"]
    errs, cache = [], {}
    c = judge.canon if n == world.N else cut(judge.canon, n)
    for b in grid:
        i = max(k for k, (s, _) in enumerate(snaps) if s <= b + 1e-9)
        reg = world.regime_at(b)
        if (i, reg) not in cache:
            x, y, _ = predict(snaps[i][1], c, world.T_long, spec)
            cache[(i, reg)] = float(judge.errors(x, pad(y, world.N), reg).mean())
        errs.append(cache[(i, reg)])
    out = {"e": [round(v, 5) for v in errs], "J": area(errs, grid), "e_end": errs[-1]}
    if decide:
        reg = world.regime_at(grid[-1])
        mc = judge.menu_canon if n == world.N else cut(judge.menu_canon, n)
        _, y, _ = predict(snaps[-1][1], mc, world.T_long, spec)
        out["regret"] = [judge.regret(pad(y, world.N), q, reg) for q in (0, 1)]
    return out
