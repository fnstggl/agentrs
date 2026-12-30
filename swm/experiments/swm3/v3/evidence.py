"""Round 3 of the ledger: does the state of the investigator depend usefully on the problem once private losses flow through an exact solve into what it writes?
python evidence.py NAME SEED [steps=1000 B=64 lr=3e-4 q=64 every=250 trials=0|1 lessons=ARCHIVE M=48 fixed=PORTFOLIO w_LOSS=.. kind= d= depth= K= cards=1 from=..]
trials=0: evidence, thinking, writing, deployment. trials=1: two thirds of the episodes also try, hear and revise.
Measured on problems of their own (known and new mechanisms, 8, 32 and 128 rows): private loss of the mixture with own graphs and weights; with the graphs, the written means and spreads, or both of another
problem with the same number of rows; with ordinary starts; with trials unheard or of another problem; chance graphs in the same number and as many as the same purse pays for."""
import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, learn as LE, records as RD, solve as SO, teach as T, workspace as WS, worlds as W
from train import Archive

TRY = ("probe", "revise", "probe", "revise")


def buy(n):
    return ("observe",) * int(math.log2(n // 8))


@torch.no_grad()
def chance(env, n, key, judge, purse, most, E_=4, block=64):
    """Chance graphs with ordinary starts, solved, answering together by their leave-one-out scores: every one is paid. -> {how many: loss [B]}, work [B]"""
    B, dev = env.B, env.dev
    X, y, on = env.rows(torch.full((B,), n, device=dev))
    a, s, work, out, c = [], [], torch.zeros(B, device=dev), {}, 0
    prob = torch.arange(B, device=dev).repeat_interleave(block)
    while c < most and bool((work < purse).any()):
        k = KE.sub(KE.mix(key + KE.phase(("by chance", c))), block)
        f = SO.Fit(G.randomly(k, name="search"), prob, X, y, on, env.classes, k, "chance", judge.X, E=E_)
        w = f.work.view(B, block) / E.M
        can = work[:, None] + w.cumsum(1) <= purse[:, None]
        work = work + (w * can).sum(1)
        a.append(f.said.gather(2, judge.y[prob][..., None])[..., 0].view(B, block, -1))
        s.append(torch.where(can, f.score.view(B, block), -1e6))
        c += block
        if c in (block, 256, 1024, 4096) or c >= most or bool((work >= purse).all()):
            out[f"chance graphs {c}"] = -torch.logsumexp(torch.log_softmax(SO.SURE * n * torch.cat(s, 1), 1)[..., None] + torch.cat(a, 1), 1).mean(1)
    eight = torch.log_softmax(SO.SURE * n * s[0][:, :8], 1)
    out["chance graphs 8"] = -torch.logsumexp(eight[..., None] + a[0][:, :8], 1).mean(1)
    return out, work


def donors(k):
    """[B] another problem with the same number of classes for every problem (the next one of its kind); itself if it is the only one, which is counted."""
    out = torch.arange(len(k), device=k.device)
    for c in k.unique():
        i = (k == c).nonzero()[:, 0]
        out[i] = i.roll(1)
    return out


FIXED = {}


@torch.no_grad()
def look(agent, families, seed, n, B=128, batches=2, q=256, trials=False, rivals=False, K=8, fixed=None):
    out, bud = [], E.Budget(labels=n, rounds=10, how="solve")
    for i in range(batches):
        key, w, env, _ = T.problems(f"evidence {seed} {i}", B, families)
        judge, away = W.Judge(w, q), donors(env.k)
        far = (away[:, None] * K + torch.arange(K, device=env.dev)).flatten()                # hypotheses of the donors
        roll, theirs = lambda v: v[far], lambda s, w, feed, tried: (feed[away], tried[away])  # all problems try in the same round
        names = buy(n) + (("revise",) + TRY if trials else ("revise",))
        pol, r = E.Script(*names), {}
        art, tr, s = E.research_episode(agent, env, bud, key, policy=pol, questions=judge.X)
        a = E.together(agent, s, tr[-1].out.belief)
        go = lambda a: E.deploy_together(a, env, bud, key, judge)
        d = go(a)
        r["own"], r["own, no belief"], r["best of own"], r["mean of own"], r["one of own"] = d.loss, d.scored, d.each.min(1).values, d.each.mean(1), d.one
        other = lambda a: SimpleNamespace(**{**a.__dict__, "graphs": a.graphs.pick(far), "made": {k: roll(v) for k, v in a.made.items()}, "rule": {k: roll(v) for k, v in a.rule.items()}, "belief": a.belief[away]})
        r["own, foreign graphs"] = go(SimpleNamespace(**{**a.__dict__, "graphs": a.graphs.pick(far)})).loss
        r["own, foreign weights"] = go(SimpleNamespace(**{**a.__dict__, "made": {k: roll(v) for k, v in a.made.items()}, "rule": {k: roll(v) for k, v in a.rule.items()}})).loss
        r["foreign"] = go(other(a)).loss
        r["own, ordinary starts"] = go(SimpleNamespace(**{**a.__dict__, "made": {k: v * 0 for k, v in a.made.items()}, "rule": {k: v[:B * K] for k, v in LE.rule(B * K, env.dev).items()}})).loss
        r["direct"], r["even odds"] = judge.loss(tr[-1].out.direct), torch.log(env.k.float())
        if trials:
            for f, g in (("none", "none"), ("swapped", theirs)):
                _, t2, s2 = E.research_episode(agent, env, bud, key, E.Intervention(feedback=g), policy=pol)
                r[f"trials {f}"] = go(E.together(agent, s2, t2[-1].out.belief)).loss
            _, t2, s2 = E.research_episode(agent, env, bud, key, policy=E.Script(*buy(n), "revise"))
            b = E.together(agent, s2, t2[-1].out.belief)
            r["before any trial"], r["before any trial, foreign"] = go(b).loss, go(other(b)).loss
        if agent.cfg.get("cards"):                                                           # the most direct look at reading: forecasts of what 32 chance graphs would lose, from the own state and from a donor's
            c = G.randomly(KE.sub(KE.mix(key + KE.phase("cards")), 32), name="cards")
            t = losses(c, env, s.n, key, judge, 32).clamp(max=T.CAP) - torch.log(env.k.float())[:, None]
            asked = agent.card(agent.writer.encode(c)[1]).float().view(B, 32, -1)
            for when, z in (("", s),) + ((("before trials, ", s2),) if trials else ()):
                said = lambda i: E.think(agent, env, bud, z.pick(torch.arange(B, device=env.dev)) if i is None else E.State(**{**z.pick(i).__dict__, "n": z.n, "work": z.work}), E.Intervention(), asked, 32).cards[..., 0]
                r[f"{when}forecast error"], r[f"{when}forecast error, foreign state"] = ((said(None) - t) ** 2).mean(1), ((said(away) - t) ** 2).mean(1)
            r["spread of losses"] = (t - t.mean()).square().mean(1)
        if fixed is not None:                                                                # the same graphs for every problem
            tag = ("+".join(families), seed, i, n, B, q, len(fixed))
            if tag not in FIXED:                                                             # it does not depend on the investigator
                a_, s_ = losses(G.Graphs.cat([fixed] * B), env, s.n, key, judge, len(fixed), E_=4, chunk=16, whole=True)
                FIXED[tag] = {m: -torch.logsumexp(torch.log_softmax(SO.SURE * n * s_[:, :m], 1)[..., None] + a_[:, :m], 1).mean(1) for m in (8, 64)}
            r.update({f"fixed graphs {m}": v for m, v in FIXED[tag].items()})
        r["no donor"] = (away == torch.arange(B, device=env.dev)).float()
        r["work"], r["different"] = d.work, torch.tensor([len({G.canon(a.graphs.text(j * K + x)) for x in range(K)}) / K for j in range(12)], device=env.dev)
        if rivals:
            c = []
            for j in torch.arange(B, device=env.dev).split(32):                              # the same number of graphs for everybody, a few problems at a time
                jd = SimpleNamespace(X=judge.X[j], y=judge.y[j])
                x, wk = chance(env.pick(j), n, key[j], jd, d.work[j], 1024)
                c.append(dict(x, **{"work of chance": wk}))
            r.update({k: torch.cat([x[k] for x in c]) for k in c[0] if all(k in x for x in c)})
        out.append(dict(r, fam=w.fam.float()))
    return {k: torch.cat([o[k] for o in out]) for k in out[0] if all(k in o for o in out)}


@torch.no_grad()
def losses(g, env, n, key, judge, m, E_=2, chunk=56, whole=False):
    """Private losses [B, m] of the graphs g [B * m], solved with ordinary starts on the first n rows. ``whole``: log probabilities of the truth [B, m, q] and leave-one-out scores [B, m] instead."""
    out, sc = [], []
    for j in torch.arange(env.B, device=env.dev).split(chunk):
        e = env.pick(j)
        X, y, on = e.rows(n[j])
        p = torch.arange(len(j), device=env.dev).repeat_interleave(m)
        f = SO.Fit(g.pick((j[:, None] * m + torch.arange(m, device=env.dev)).flatten()), p, X, y, on, e.classes, KE.sub(key[j], m), "lesson", judge.X[j], E=E_)
        out.append(f.said.gather(2, judge.y[j][p][..., None])[..., 0].view(len(j), m, -1))
        sc.append(f.score.view(len(j), m))
    return (torch.cat(out), torch.cat(sc)) if whole else -torch.cat(out).mean(2)


def fixed_set(name, size=64):
    """The graphs of ``portfolio.py`` in the order in which they were chosen."""
    return G.parse(json.load(open(f"{RD.RUNS}/v3_portfolio_{name}.json"))["sets"]["one for all"]["graphs"][:size]).to("cuda")


T95 = {n: t for n, t in zip(range(2, 17), (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131))}      # two-sided 95%, n - 1 degrees of freedom
T95 |= {n: v for n, v in zip(range(17, 42), (2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042, 2.040, 2.037, 2.035, 2.032, 2.030, 2.028, 2.026, 2.024, 2.023, 2.021))}      # up to 41 blocks


def pair(a, b, blocks=12):
    """Mean difference a - b over problems and the lower and upper bound of 95% from ``blocks`` groups of problems."""
    d = (a - b).double()
    m = torch.stack([x.mean() for x in d.chunk(blocks)])
    h = T95[len(m)] * float(m.std()) / len(m) ** 0.5
    return [round(float(d.mean()), 4), round(float(d.mean()) - h, 4), round(float(d.mean()) + h, 4)]


def crossed(d):
    """d [owners, targets]: differences. Mean and 95% interval when owners and targets are both a sample of many (two-way random effects without replication; Satterthwaite's degrees of freedom, Student's t). Never narrower than what
    the owners alone, or the targets alone, allow."""
    from scipy import stats
    d = d.double()
    a, b = d.shape
    r, c, g = d.mean(1), d.mean(0), d.mean()
    ma, mb = float(b * (r - g).square().sum() / (a - 1)), float(a * (c - g).square().sum() / (b - 1))
    me = float((d - r[:, None] - c[None] + g).square().sum() / ((a - 1) * (b - 1)))
    v = ma + mb - me
    ways = [(ma / (a * b), a - 1), (mb / (a * b), b - 1)]
    if v > 0:
        ways.append((v / (a * b), max(1.0, v * v / (ma ** 2 / (a - 1) + mb ** 2 / (b - 1) + me ** 2 / ((a - 1) * (b - 1))))))
    h = max(float(stats.t.ppf(0.975, n)) * x ** 0.5 for x, n in ways)
    return [round(float(g), 4), round(float(g) - h, 4), round(float(g) + h, 4)]


def report(r, names):
    o = {k: round(float(v.mean()), 4) for k, v in r.items() if k != "fam"}
    o["costs"] = {k: pair(r[k], r["own"]) for k in r if k.startswith(("own,", "foreign", "trials", "before", "chance", "fixed")) and "forecast" not in k}
    for k in ("", "before trials, "):
        if f"{k}forecast error" in r:
            o["costs"][f"{k}forecast error, foreign state"] = pair(r[f"{k}forecast error, foreign state"], r[f"{k}forecast error"])
    if "before any trial" in r:
        o["costs"]["foreign, before any trial"] = pair(r["before any trial, foreign"], r["before any trial"])
    o["by family"] = {n: round(float(r["own"][r["fam"] == j].mean()), 3) for j, n in enumerate(names) if (r["fam"] == j).any()}
    return o


def measure(agent, trials, rivals, seed=1, batches=1, fixed=None):
    return {f"{k} {n}": report(look(agent, f, seed, n, batches=batches, trials=trials, rivals=rivals, K=agent.K, fixed=fixed), f) for k, f in (("known", W.TRAIN), ("new", W.DEVELOP)) for n in (8, 32, 128)}


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    steps, B, q, lr, every, warm, trials, M, share = num("steps", 1000), num("B", 64), num("q", 64), num("lr", 3e-4), num("every", 250), num("warm", 100), num("trials", 0), num("M", 48), num("share", 1.0)
    src, arch, port = kw.pop("from", None), kw.pop("lessons", None), kw.pop("fixed", None)
    weight = {**T.WEIGHT, **{k[2:]: float(kw.pop(k)) for k in list(kw) if k.startswith("w_")}}
    model = {k: v if k == "kind" else int(v) for k, v in kw.items()}
    print("card", RD.cap(10), "GB", flush=True)
    torch.manual_seed(seed)
    agent = WS.Investigator(**model).cuda()
    if src:
        agent.load_state_dict(RD.load(src)["m"])
    par, t0 = list(agent.parameters()), time.time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.02, fused=True)
    conf = json.loads(json.dumps(dict(name=name, seed=seed, model=agent.cfg, steps=steps, B=B, q=q, lr=lr, trials=trials, lessons=arch, fixed=port, M=M, share=share, start=src, weight=weight, params=sum(p.numel() for p in par))))
    print(json.dumps(conf), flush=True)
    half, first, spent, log, mem, hist = f"v3_{name}_half", 0, 0.0, [], {}, []
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        d = RD.load(half)
        if d["conf"] != conf:
            raise SystemExit("the unfinished run had other settings")
        agent.load_state_dict(d["m"])
        o.load_state_dict(d["o"])
        first, spent, log, mem = d["s"], d["spent"], d["log"], {k: v.cuda() for k, v in d["mem"].items()}
        print("goes on at", first, flush=True)
    A = Archive(arch) if arch else None
    F = fixed_set(port) if port else None
    for s in range(first, steps):
        r = random.Random(f"{name} {seed} {s}")
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        n = r.choice((8, 16, 32, 32, 64, 128))
        if A:
            i = torch.tensor(r.sample(range(len(A.key)), B // 2), device="cuda")
            key = torch.cat([A.key[i], KE.keys(f"evidence {name} {seed} {s}", B - len(i))])
        else:
            key = KE.keys(f"evidence {name} {seed} {s}", B)
        w = W.World(key, W.TRAIN, (0.0, 0.05, 0.1))
        env, judge, key = W.Public(w, name=f"evidence {s}"), W.Judge(w, q, f"practice {s}"), KE.mix(key + KE.phase(("evidence", s)))
        names = buy(n) + (("revise",) + TRY[:r.choice((2, 4))] if trials and r.random() < 0.67 else ("revise",))
        kc = KE.sub(KE.mix(key + KE.phase("lesson")), M)
        c = G.randomly(kc, name="lesson")
        if F is not None:                                                                    # half of the candidates from the fixed set, a quarter of them rewritten from some node on, a quarter by chance
            h = M // 2
            some = KE.uniform(key, "of the set", len(F)).argsort(1)[:, :h]
            base = F.pick(some.flatten())
            i1 = (torch.arange(B, device="cuda")[:, None] * h + torch.arange(M // 4, device="cuda")).flatten()
            kr = KE.sub(KE.mix(key + KE.phase("rewrite")), M // 4)
            again = G.randomly(kr, name="rewrite", base=base.pick(i1), cut=KE.integers(kr, "cut", G.N))
            j = torch.arange(B, device="cuda")[:, None] * M + torch.arange(M, device="cuda")
            j[:, :h] = len(c) + torch.arange(B * h, device="cuda").view(B, h)
            j[:, h:h + M // 4] = len(c) + B * h + torch.arange(B * (M // 4), device="cuda").view(B, M // 4)
            c = G.Graphs.cat([c, base, again]).pick(j.flatten())
        elif A:                                                                              # for half of the problems also what a long search had found
            g, _ = A.take(i)
            j = torch.arange(B, device="cuda")[:, None] * M + torch.arange(M, device="cuda")
            j[:len(i), :A.m] = len(c) + torch.arange(len(i), device="cuda")[:, None] * A.m + torch.arange(A.m, device="cuda")
            c = G.Graphs.cat([c, g]).pick(j.flatten())
        cards = c if agent.cfg.get("cards") else None
        _, tr, st = E.research_episode(agent, env, E.Budget(work=1e6, labels=128, rounds=10, how="solve"), key, policy=E.Script(*names), questions=judge.X, candidates=cards)
        l, x = T.solved(agent, tr, env, st, judge, key, mem, share)
        said, score = losses(c, env, st.n, key, judge, M, whole=True)                        # what all of these are worth on this evidence when they are solved
        ls = -said.mean(2)
        given, best = T.roles(said, score, st.n, agent.K, key, s)
        l["lesson"] = T.lesson(agent, tr, c, ls, s, given=given)
        if cards:
            l["rating"], miss = T.rating(tr, ls, env.k)
            x.miss = miss / (ls.clamp(max=T.CAP) - torch.log(env.k.float())[:, None]).std()
        o.zero_grad()
        sum(weight[k] * v for k, v in l.items()).backward()
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            o.step()
        hist.append({**{k: v.detach() for k, v in l.items()}, "mix": x.outs[-1].mix.mean(), "first mix": x.outs[0].mix.mean(), "one": x.table.mean(), "norm": gn, "pull": x.pull, "n": torch.tensor(float(n)), "taught": best.mean(), **({"miss": x.miss} if cards else {})})
        if s % 50 == 49 or s == first + 4:
            h = hist[-50:]
            print(s + 1, {k: round(float(torch.stack([v[k].cpu() for v in h if k in v]).mean()), 3) for k in sorted({a for v in h for a in v})}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        if s % every == every - 1 or s == steps - 1:
            keep_ = lambda: RD.keep(half, dict(conf=conf, m=agent.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log, mem={k: v.cpu() for k, v in mem.items()}))
            keep_()                                                                          # what was learned is safe before anything is measured
            log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), **measure(agent, bool(trials), rivals=s == steps - 1, batches=3 if s == steps - 1 else 1, fixed=F)))
            print(json.dumps(log[-1]), flush=True)
            keep_()
    RD.save(f"v3_evidence_{name}", dict(conf=conf, log=log, seconds=round(spent + time.time() - t0), complete=True))
    RD.keep(f"v3_evidence_{name}", dict(m={k: v.cpu() for k, v in agent.state_dict().items()}, cfg=agent.cfg))
    os.remove(f"{RD.RUNS}/{half}.pt")
