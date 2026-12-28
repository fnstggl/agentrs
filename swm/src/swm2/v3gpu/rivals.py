"""What the investigator is compared with. Same rows, same total work, same way of deployment and the same private judge; only who writes the graph and spends the budget differs.

search     candidates from a source (chance graphs of the same language, or usual shapes written by Claude) are tried on two thirds of the rows, the best on the rest is deployed: as many as the budget pays
halving    the same candidates by successive halving: short trials for all, longer ones for the better half
fixed      one given graph, nothing tried"""
from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from . import episode as E
from . import graph as G
from . import keyed as KE
from . import learn as LE

USUAL = {
    "dense": [["flat", "x", 0], ["relu", "n0"], ["lin", "n1", 0], ["relu", "n2"]],
    "sum of parts": [["lin", "x", 0], ["relu", "n0"], ["lin", "n1", 1], ["mean", "n2"], ["lin", "n3", 2], ["relu", "n4"]],
    "strongest part": [["lin", "x", 0], ["relu", "n0"], ["lin", "n1", 1], ["top", "n2"], ["lin", "n3", 2], ["relu", "n4"]],
    "window": [["lin", "x", 0], ["shift", "x"], ["lin", "n1", 1], ["add", "n0", "n2"], ["relu", "n3"], ["lin", "n4", 2], ["top", "n5"]],
    "attention": [["pos", 0], ["add", "x", "n0"], ["lin", "n1", 0], ["lin", "n1", 1], ["match", "n2", "n3"], ["read", "n4", "n1"], ["lin", "n5", 2], ["add", "n6", "n1"], ["relu", "n7"], ["lin", "n8", 3], ["top", "n9"]],
    "products": [["flat", "x", 0], ["flat", "x", 1], ["mul", "n0", "n1"]],
    "recurrent": dict(nodes=[["now", "x"], ["lin", "n0", 0], ["lin", "v", 1], ["add", "n1", "n2"], ["tanh", "n3"]], rounds=8, v="n4"),
    "query": [["now", "x"], ["lin", "n0", 0], ["match", "n1", "x"], ["read", "n2", "x"], ["mean", "n3"], ["lin", "n4", 1], ["relu", "n5"]],
    "linear": [["flat", "x", 0]],
}
RULE = dict(lr=0.02, wd=2.0, cool=0.1)                                                       # chosen on training mechanisms (LEDGER round 1)


def usual(names=None):
    return G.parse([json.dumps(v if isinstance(v, dict) else dict(nodes=v)) for k, v in USUAL.items() if names is None or k in names])


def fixed(env, graph, budget, key, n=None, rule=None):
    """The artifact of a given graph (one graph, or [B] of them) with an ordinary rule."""
    g = graph if len(graph) == env.B else graph.pick(torch.zeros(env.B, dtype=torch.long)).to(env.dev)
    n = torch.full((env.B,), min(env.most, budget.labels), device=env.dev) if n is None else n
    cap = torch.as_tensor(budget.work, dtype=torch.float, device=env.dev).expand(env.B)
    return SimpleNamespace(graphs=g, rule=rule or LE.rule(env.B, env.dev, **RULE), n=n, work=torch.zeros(env.B, device=env.dev), left=cap)


def candidates(env, key, m, source):
    if source == "chance":
        return G.randomly(KE.sub(key, m), name="search")
    u = usual().to(env.dev)
    return G.Graphs.cat([u] * env.B)


def proposals(agent, env, budget, key, script, times=16):
    """``times`` * K graphs per problem written by an investigator at the end of a fixed sequence of actions without trials (from one frozen state, other random numbers). -> graphs [B * times * K], work [B]
    of thinking, reading and writing. The control that proposes from what it has read and never hears of a trial."""
    _, _, s = E.research_episode(agent, env, budget, key, E.Intervention(stop_at=len(script)), policy=E.Script(*script))
    i = torch.arange(env.B, device=env.dev).repeat_interleave(times)
    f = s.pick(i)
    f.key = KE.sub(key, times)
    before = f.work.clone()
    r = E.step(agent, env.pick(i), budget, f, E.Script(*script), E.Intervention())
    if not hasattr(r, "first") or len(r.first["where"]) != len(i):
        raise ValueError("the sequence must end with writing and be affordable")
    return r.first["used"], s.work + (f.work - before).view(env.B, times)[:, 0] + (times - 1) * agent.writer.flops() / E.M      # one state is thought once and written from many times


def search(env, budget, key, source="chance", most=128, halving=False, n=None, rule=RULE, given=None, paid=0.0, judge=None, last=None):
    """-> (artifact, how many candidates were paid for [B]). ``given``: candidates [B * m] from elsewhere, for which ``paid`` [B] was already spent.
    ``judge``: no choice, the candidates answer as a mixture; returns (its private loss, how many). ``last``: the choice is made
    on the last so many rows, which who proposed has not read; else on a random third."""
    B, dev = env.B, env.dev
    n = torch.full((B,), min(env.most, budget.labels), device=dev) if n is None else n
    m = len(given) // B if given is not None else most if source == "chance" else len(USUAL)
    g = given if given is not None else candidates(env, key, m, source)
    X, y, on = env.rows(n)
    prob = torch.arange(B, device=dev).repeat_interleave(m)
    back = (KE.uniform(key, "held back", X.shape[1]).masked_fill(~on, 2.0).argsort(1).argsort(1) < (n // 3).clamp(min=2)[:, None]) & on
    if last:
        back = on & (torch.arange(on.shape[1], device=dev)[None] >= (n - last)[:, None])
    plan = G.Plan(g, prob, B)
    cap = (torch.as_tensor(budget.work, dtype=torch.float, device=dev).expand(B) - paid).clamp(min=0)
    each = (3 * plan.flops * n[prob] * budget.trial / E.M).view(B, m)
    last = each.amax(1, keepdim=True) * budget.final / budget.trial                           # the most expensive one must still be deployable
    can = each.cumsum(1) * (2 if halving else 1) + torch.minimum(last, 0.5 * cap[:, None]) <= cap[:, None]
    none = ~can.any(1)                                                                       # not one trial can be paid: the first candidate is deployed untried
    r = LE.rule(len(g), dev, **rule)
    c = LE.start(g, prob, B, env.classes, KE.sub(key, m), r, "search", plan=plan)
    w = (on & ~back).float()
    held = lambda: (c.nll(X, y) * back[prob]).sum(1).view(B, m) / back.sum(1)[:, None]
    c.learn(X, y, w, r, budget.trial)
    h = torch.nan_to_num(held(), nan=9.0).masked_fill(~can, 1e9)
    h[:, 0] = torch.where(none, 0.0, h[:, 0])
    spent = (each * can).sum(1)
    if halving:
        for _ in range(3):
            keep = h <= h.masked_fill(h > 1e8, torch.nan).nanmedian(1, keepdim=True).values
            t = torch.where(keep.flatten(), budget.trial, 0)
            c.learn(X, y, w, r, budget.trial, t)
            h = torch.where(keep, torch.nan_to_num(held(), nan=9.0), 1e9)
            spent = spent + (each * keep * can).sum(1)
    k = h.argmin(1)
    i = torch.arange(B, device=dev) * m + k
    if judge is not None:                                                                    # all paid candidates answer together, as they are after their trials, weighted by the likelihood of the rows held back
        w = torch.log_softmax(torch.where(can, -h * back.sum(1)[:, None], -1e9), 1)
        a = c.logp(judge.X).gather(2, judge.y[prob][..., None])[..., 0].view(B, m, -1)
        return -torch.logsumexp(w[..., None] + torch.nan_to_num(a, nan=-9.0).clamp(min=-9), 1).mean(1), can.sum(1)
    return SimpleNamespace(graphs=g.pick(i), rule=LE.rule(B, dev, **rule), n=n, work=spent + paid, left=(cap - spent).clamp(min=0), held=h.gather(1, k[:, None])[:, 0]), can.sum(1)
