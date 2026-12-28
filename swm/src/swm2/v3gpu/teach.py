"""What the investigator learns from: losses of independent rows in problems made for training, all collected from ``research_episode`` itself.

graphs     every graph written in an episode is deployed afresh with the evidence the episode ended with; what it adds to the mixture of the hypotheses weights its log probability
belief     expected private loss of the hypothesis chosen by the belief, exactly summed
forecasts  log score of what was said about a trial or about new rows before they were paid
rules      first-order derivative of the private loss of the deployed learner by log step size and log decay (``slope``); exact derivatives are compared with it in the tests
actions    forks of one frozen moment: the same problem, state and random numbers, another next action, then the present policy; the difference of the terminal losses is the value of the action
trunk      direct answers to unlabelled rows"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from . import episode as E
from . import graph as G
from . import keyed as KE
from . import learn as LE
from . import solve as SO
from . import worlds as W

LR, WD = LE.FIELDS.index("lr"), LE.FIELDS.index("wd")
CAP = 3.0                                                                                    # a loss above this counts as this: one exploded child must not drown the others


def foreseen(said, seen):
    """``said`` [.., 2] mean and log spread, ``seen`` what came out. A bounded pull: the log score itself divides by a learned variance and drowned every other loss in the trunk (ledger round 3)."""
    e, ls = seen.clamp(max=CAP) - said[..., 0], said[..., 1].clamp(-4, 2)
    return torch.nn.functional.smooth_l1_loss(said[..., 0], seen.clamp(max=CAP), reduction="none", beta=0.1) + 0.1 * ((e.detach() ** 2 * torch.exp(-2 * ls)).clamp(max=9) / 2 + ls)


def fits(agent, trace, s, env, budget, judge, key, final=None):
    """Deploys every new graph of an episode. -> per writing: SimpleNamespace(rec, loss [w, K], new, r)"""
    K, dev, out, gs, rs, pr, n, left, ks = agent.K, env.dev, [], [], [], [], [], [], []
    for t in trace:
        if not hasattr(t, "first"):
            continue
        f = t.first
        kk = (f["where"][:, None] * K + torch.arange(K, device=dev)[None]).flatten()
        new = (~f["keep"]).nonzero()[:, 0]
        out.append(SimpleNamespace(f=f, new=new, round=t.round, kk=kk))
        gs.append(f["used"].pick(new))
        rs.append({k: v.detach()[new] for k, v in f["rule"].items()})
        pr.append(kk[new] // K)
        ks.append(KE.sub(key, K)[kk[new]])
    prob = torch.cat(pr)
    art = SimpleNamespace(graphs=G.Graphs.cat(gs), rule={k: torch.cat([r[k] for r in rs]) for k in rs[0]}, n=s.n[prob], work=s.work[prob], left=(s.cap - s.work).clamp(min=0)[prob])
    d = E.deploy(art, env, SimpleNamespace(final=final or budget.final), torch.cat(ks), judge, prob, train=True)
    loss = torch.nan_to_num(d.loss, nan=CAP).clamp(max=CAP)
    said = torch.nan_to_num(d.child.logp(judge.X).gather(2, judge.y[prob][..., None])[..., 0], nan=-9.0).clamp(min=-9)
    table, rows, at = torch.full((env.B, K), torch.nan, device=dev), torch.zeros(env.B * K, judge.y.shape[1], device=dev), 0
    for o in out:
        m = len(o.new)
        l, q = table.flatten().clone(), rows.clone()
        if "parent" in o.f:                                                                  # a kept graph has the loss of the one it continues
            p = o.f["where"].repeat_interleave(K) * K + o.f["parent"] % K
            l[o.kk], q[o.kk] = table.flatten()[p], rows[p]
        l[o.kk[o.new]], q[o.kk[o.new]] = loss[at:at + m], said[at:at + m]
        table, rows = l.view(env.B, K), q
        o.table, o.rows, o.part = table, rows.view(env.B, K, -1), slice(at, at + m)
        at += m
    return out, d


def slope(o, d):
    """Pseudo loss whose gradient by the written rule is the first-order effect of log step size and log decay on the private loss of the deployed learner."""
    out = 0.0
    n = sum(v.flatten(1).square().sum(1) for v in d.pull.values()).sqrt()
    c = torch.where(torch.isfinite(n), (1 / n.clamp(min=1e-6)).clamp(max=1), 0.0)[o.part]
    for k, r in o.f["rule"].items():
        g, m, p = (torch.nan_to_num(x[k][o.part], 0, 0, 0).clamp(-1e3, 1e3).flatten(2) for x in (d.pull, d.moved, d.child.P))
        r = r[o.new]
        t = d.updates[o.part][:, None]
        shrink = -(r[..., LR] * r[..., WD] * t).detach().clamp(max=1) * (g * (p - m / 2)).sum(2)
        out = out + ((g * m).sum(2) * torch.log(r[..., LR]) * c[:, None]).sum() + (shrink * torch.log(r[..., WD]) * c[:, None]).sum()
    return out / max(len(o.new), 1)


def part(rows, logw):
    """[w, K, q] log probabilities of the answers, [w, K] belief -> what every graph adds to the mixture that is deployed: mean loss of the others together minus loss of all. The belief counts half, so that
    a graph nobody believes in yet can still be paid. The gradient of the expected mixture loss, with the belief held fixed, is unbiased up to the common baseline."""
    K = rows.shape[1]
    w = (0.5 * logw.exp() + 0.5 / K).log()
    a = w[..., None] + rows
    all_ = torch.logsumexp(a, 1)
    rest = torch.stack([torch.logsumexp(torch.cat([a[:, :k], a[:, k + 1:]], 1), 1) - torch.log1p(-w[:, k].exp())[:, None] for k in range(K)], 1)
    return (all_[:, None] - rest).mean(2)


def credit(l, ok):
    """[w, K] losses -> how much better every written graph is than the mean of the others of its problem. Alone it gives all hypotheses the same aim (ledger round 2)."""
    l = torch.where(ok, l, 0.0)
    return torch.where(ok, (l.sum(1, keepdim=True) - l) / (ok.sum(1, keepdim=True) - 1).clamp(min=1) - l, 0.0)


def graphs_and_belief(agent, trace, env, budget, s, judge, key, final=None, mem=None, share=0.0):
    """Losses of one episode run with gradients. ``mem``: running scale of the advantages. ``share``: how much of a
    graph's credit is what it adds to the mixture (``part``) instead of its own rank (``credit``)."""
    L, K = {}, agent.K
    outs, d = fits(agent, trace, s, env, budget, judge, key, final)
    pg, ent, rl, spread = [], [], [], []
    for o in outs:
        l = o.table.view(-1)[o.kk].view(-1, K)
        ok = ~torch.isnan(l)
        l0 = torch.nan_to_num(l)
        t = next(x for x in trace if x.round == o.round)
        o.adv = credit(l0, ok)
        if share:
            p = part(o.rows[o.f["where"]], t.out.belief.detach()[o.f["where"]])
            o.adv = (1 - share) * o.adv + share * (p - p.mean())
        spread.append(o.adv.square().mean())
        pg.append(o.f["logp"])
        ent.append(o.f["entropy"].mean())
        if o.f["rule"] is not None and len(o.new):
            rl.append(slope(o, d))
    sc = torch.stack(spread).mean().sqrt()
    if mem is not None:
        mem["scale"] = sc = 0.98 * mem.get("scale", sc) + 0.02 * sc
    L["graphs"] = sum(-((o.adv / sc.clamp(min=0.02)).clamp(-3, 3).flatten() * p).mean() for o, p in zip(outs, pg)) / len(outs)
    L["entropy"] = -torch.stack(ent).mean()
    if rl:
        L["rules"] = torch.stack(rl).mean()
    table, bl, ut, fc = None, [], [], []
    j, jr, rows, mx = {o.round: o.table for o in outs}, {o.round: o.rows for o in outs}, None, []
    for t in trace:
        if table is not None and bool(t.alive.any()):
            a = t.alive.float()
            p = t.out.belief.exp()
            bl.append(((p * table).sum(1) * a).sum() / a.sum())
            mx.append((-torch.logsumexp(t.out.belief[..., None] + rows, 1).mean(1) * a).sum() / a.sum())
            ut.append((foreseen(t.out.trial[..., 2:], table).mean(1) * a).sum() / a.sum())
        if hasattr(t, "trial"):
            fc.append(foreseen(t.out.trial[t.trial.where][..., :2], t.trial.held).mean())
        if hasattr(t, "rows_loss"):
            w = ~torch.isnan(t.rows_loss)
            fc.append(foreseen(t.out.rows[w], t.rows_loss[w]).mean())
        table, rows = j.get(t.round, table), jr.get(t.round, rows)
    if bl:
        L["belief"], L["mixture"], L["utility"] = torch.stack(bl).mean(), torch.stack(mx).mean(), torch.stack(ut).mean()
    if fc:
        L["forecast"] = torch.stack(fc).mean()
    x = [(-t.out.direct.gather(2, judge.y[..., None])[..., 0].mean(1) * t.alive).sum() / t.alive.sum().clamp(min=1) for t in trace if t.out.direct is not None]
    if x:
        L["trunk"] = torch.stack(x).mean()
    return L, SimpleNamespace(outs=outs, fit=d, table=table)


def solved(agent, trace, env, s, judge, key, mem=None, share=1.0, single=0.3):
    """Losses of one episode whose children are solved. After every writing all K graphs are fitted afresh to the rows with which the episode ended.
    weights   the private loss of the mixture (and ``single`` times the mean loss of its members) differentiated through the solve into the written means and spreads, and so into the states behind them
    graphs    as in ``graphs_and_belief``: what a graph adds to the mixture times its log probability
    belief    private loss of the mixture weighted by leave-one-out score and belief together"""
    K, B, dev = agent.K, env.B, env.dev
    X, y, on = env.rows(s.n)
    L, N = {k: [] for k in ("weights", "graphs", "entropy", "belief", "utility", "forecast")}, []
    table, rows, score, outs = torch.full((B, K), torch.nan, device=dev), torch.zeros(B, K, judge.y.shape[1], device=dev), torch.zeros(B, K, device=dev), []
    for t in trace:
        if table is not None and bool(t.alive.any()) and not torch.isnan(table).any():
            a = t.alive.float()
            w = SO.blend(None, score, s.n, t.out.belief)
            L["belief"].append((-torch.logsumexp(w[..., None] + rows, 1).mean(1) * a).sum() / a.sum())
            L["utility"].append((foreseen(t.out.trial[..., 2:], table).mean(1) * a).sum() / a.sum())
        if hasattr(t, "trial"):
            L["forecast"].append(foreseen(t.out.trial[t.trial.where][..., :2], t.trial.held).mean())
        if hasattr(t, "rows_loss"):
            w = ~torch.isnan(t.rows_loss)
            L["forecast"].append(foreseen(t.out.rows[w], t.rows_loss[w]).mean())
        if not hasattr(t, "first"):
            continue
        f = t.first
        w, m = f["where"], len(f["where"])
        kk = (w[:, None] * K + torch.arange(K, device=dev)[None]).flatten()
        prob = torch.arange(m, device=dev).repeat_interleave(K)
        fit = SO.Fit(f["used"], prob, X[w], y[w], on[w], env.classes[w], KE.sub(key, K)[kk], f"practice {t.round}", judge.X[w], f["made"], f["rule"], s.starts, grad=True)
        want, b = judge.y[w][prob][..., None], t.out.belief.detach()[w]

        def loss(said, sc):
            a = said.gather(2, want)[..., 0].view(m, K, -1)
            v = SO.blend(a, sc.view(m, K), s.n[w], b)
            v = torch.logaddexp(v, v * 0 - math.log(K)) - math.log(2)                        # half of the weight is shared equally: nobody is without an aim
            return -torch.logsumexp(v[..., None] + a, 1).mean(1).sum() - single * a.mean((1, 2)).sum()
        _, D = fit.pull(loss)
        g, norm = fit.written(D, f["made"] if f["made"]["W"].requires_grad else None, f["rule"])
        L["weights"].append(g / m)
        N.append(norm.median())
        a = fit.said.gather(2, want)[..., 0].view(m, K, -1)
        sc = fit.score.view(m, K)
        table, rows, score = table.index_copy(0, w, -a.mean(2)), rows.index_copy(0, w, a), score.index_copy(0, w, sc)
        p = part(a, SO.blend(None, sc, s.n[w], b))
        adv = share * (p - p.mean()) + (1 - share) * credit(-a.mean(2), torch.ones_like(sc, dtype=torch.bool))
        z = adv.square().mean().sqrt()
        if mem is not None:
            mem["scale"] = z = 0.98 * mem.get("scale", z) + 0.02 * z
        L["graphs"].append(-((adv / z.clamp(min=1e-3)).clamp(-3, 3).flatten() * f["logp"]).mean())
        L["entropy"].append(-f["entropy"].mean())
        outs.append(SimpleNamespace(f=f, round=t.round, loss=-a.mean(2), mix=-torch.logsumexp(SO.blend(a, sc, s.n[w])[..., None] + a, 1).mean(1)))
    L = {k: torch.stack(v).mean() for k, v in L.items() if v}
    x = [(-t.out.direct.gather(2, judge.y[..., None])[..., 0].mean(1) * t.alive).sum() / t.alive.sum().clamp(min=1) for t in trace if t.out.direct is not None]
    if x:
        L["trunk"] = torch.stack(x).mean()
    return L, SimpleNamespace(outs=outs, table=table, pull=torch.stack(N).mean())


def roles(said, score, n, K, key, name, heat=0.01):
    """Complementary graphs for one problem: hypothesis k is given the candidate that lowers the private loss of the mixture of those before it most (drawn by exp(-loss / heat)).
    said [B, m, q] log probabilities of the truth, score [B, m] leave-one-out scores, n [B] rows, key [B]. -> [B, K] candidates, [B] private loss of the set."""
    B, m, q = said.shape
    w = SO.SURE * n[:, None] * score
    num, den, taken, out = torch.full((B, q), -1e9, device=said.device), torch.full((B,), -1e9, device=said.device), torch.zeros(B, m, dtype=torch.bool, device=said.device), []
    for k in range(K):
        cost = -(torch.logaddexp(num[:, None], w[..., None] + said) - torch.logaddexp(den[:, None], w)[..., None]).mean(2)
        j = KE.choose(torch.softmax((-cost / heat).masked_fill(taken, -1e9), 1), key, ("role", name, k))
        one = lambda v: v[torch.arange(B, device=v.device), j]
        num, den = torch.logaddexp(num, one(w)[:, None] + one(said)), torch.logaddexp(den, one(w))
        taken[torch.arange(B, device=said.device), j] = True
        out.append(j)
    return torch.stack(out, 1), -(num - den[:, None]).mean(1)


def rating(trace, loss, k):
    """``loss`` [B, m]: private losses of the graphs the investigator was asked about (``candidates``); k [B] classes. -> robust error of its forecasts at every stage; root mean squared error at the last one."""
    t = loss.clamp(max=CAP) - torch.log(k.float())[:, None]
    e = [(torch.nn.functional.smooth_l1_loss(x.out.cards[..., 0], t, reduction="none", beta=0.1).mean(1) * x.alive).sum() / x.alive.sum().clamp(min=1) for x in trace if x.out.cards is not None and bool(x.alive.any())]
    return torch.stack(e).mean(), (trace[-1].out.cards[..., 0].detach() - t).square().mean().sqrt()


def lesson(agent, trace, graphs, loss, name, heat=0.05, given=None):
    """What search found out on practice problems, told to the writer at every place where it wrote: ``graphs`` [B * M] tried by a searcher on these problems and their private ``loss`` [B, M]. Every
    hypothesis is asked for one of them, drawn by exp(-loss / heat), or for the one that ``given`` [B, K] says (``roles``): the writer learns the distribution of what works given what it has seen so far. Revisions are taught as writing anew."""
    B, M = loss.shape
    out = []
    for t in trace:
        if not hasattr(t, "first"):
            continue
        f, K = t.first, agent.K
        mine = f["where"] < B                                                                # problems beyond the first B have no lesson
        if not bool(mine.any()):
            continue
        w, kk = f["where"][mine], mine.repeat_interleave(K)
        k = KE.sub(t.key[w], K)
        if given is None:
            p = torch.softmax(-torch.nan_to_num(loss[w], nan=9.0) / heat, 1).repeat_interleave(K, 0)
            j = KE.choose(p, k, ("lesson", name, t.round))
        else:
            j = given[w].flatten()
        g = graphs.pick(w.repeat_interleave(K) * M + j)
        forced = dict(graphs=g, parent=torch.arange(len(g), device=g.op.device), cut=torch.zeros(len(g), dtype=torch.long, device=g.op.device))
        with torch.autocast("cuda", torch.bfloat16, enabled=E.LOW):
            h, Z, key, was, old, stats = f["asked"]
            a = agent.writer(h[mine], Z[mine], key[kk], was, None if old is None else old.pick(kk.nonzero()[:, 0]), stats[kk], forced=forced)
        out.append(-a["logp"].mean())
    return torch.stack(out).mean()


WEIGHT = dict(lesson=0.1, graphs=1.0, entropy=0.003, rules=0.3, belief=0.5, mixture=0.5, utility=0.1, forecast=0.1, trunk=1.0, actions=1.0, values=0.5, weights=1.0, rating=1.0)
TRY = ("think", "observe", "probe", "revise")


def forks(agent, env, world, budget, key, judge, at, policy, tries=TRY):
    """Values of the next action at round ``at``: [B, actions] terminal private loss after deploying now minus after taking the action and going on with the present policy. Same total budget, same
    random numbers. nan: not open there. -> values, the frozen state, logits and value head at that moment (with gradients)."""
    with torch.no_grad():
        _, _, s = E.research_episode(agent, env, budget, key, E.Intervention(stop_at=at), policy=policy)
    B, dev, m = env.B, env.dev, len(tries) + 1
    live = s.alive
    i = torch.arange(B, device=dev).repeat_interleave(m)
    first = torch.tensor([0] + [E.A[a] for a in tries], device=dev).repeat(B)[:, None]
    with torch.no_grad():
        art, tr, e = E.research_episode(agent, env.pick(i), budget, key[i], policy=E.First(at, first, policy), state=s.pick(i))
        J = SimpleNamespace(X=judge.X[i], y=judge.y[i], loss=lambda lp, prob: -lp.gather(2, judge.y[i][prob][..., None])[..., 0].mean(1))
        L = torch.nan_to_num(E.deploy(art, env.pick(i), budget, key[i], J).loss, nan=CAP).clamp(max=CAP).view(B, m)
    took = tr[0].act.view(B, m) == first.view(B, m)
    v = torch.full((B, len(E.A)), torch.nan, device=dev)
    v[:, 0] = 0
    for j, a in enumerate(tries):
        v[:, E.A[a]] = torch.where(took[:, j + 1] & live, L[:, 0] - L[:, j + 1], torch.nan)
    o = E.think(agent, env, budget, s.pick(torch.arange(B, device=dev)), E.Intervention())
    return SimpleNamespace(value=v, live=live, out=o, loss=L, open=~torch.isnan(v))


def actions(f, heat=0.02):
    """Exact expected advantage under the policy (all branches were run), and a robust fit of the value head."""
    on = f.live & (f.open.sum(1) > 1)
    if not bool(on.any()):
        return {}
    v = torch.nan_to_num(f.value)
    lp = torch.log_softmax(f.out.act.masked_fill(~f.open, -1e9), 1)
    p = lp.exp()
    ent = -(p * lp.clamp(min=-50)).sum(1)
    fit = torch.nn.functional.smooth_l1_loss(f.out.value, v, reduction="none", beta=0.1) * f.open
    return dict(actions=(-(p * v).sum(1) - heat * ent)[on].mean() * 4, values=fit[on].sum() / f.open[on].sum() * 4)


def problems(seed, B, families, noise=(0.0, 0.05, 0.1), q=64, most=128, first=8, **kw):
    key = KE.keys(seed, B)
    w = W.World(key, families, noise, **kw)
    return key, w, W.Public(w, most, first), W.Judge(w, q, "practice judge")
