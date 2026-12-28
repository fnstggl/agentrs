"""E22: whether familiar parts can be trusted, decided world by world.

After a life in one environment ``parts.openness`` finds out whether kinds share parts there. After a life in two (E21, "two lives") one readiness for all worlds is wrong: it stays at full trust and does harm where nothing is shared.

Two things are learned here from the learner's own past, nothing else is told, in particular not which remembered kind belongs to which environment:

reputation   how often a remembered part explained channels of worlds of *other* kinds better than the general belief did. Parts that recur earn one, parts that belong to a single whole do not.
trust        a small network that looks at one world (how far familiar parts lead in the evidence, in every channel and in the worst one, their reputation, how much they leave unexplained, how many experiments there are) and says how much to
             rely on the belief without parts, on the careful one and on the open one. Teacher: the learner's own later, uncut experiments in worlds of remembered kinds that are treated as never met.
"""
from __future__ import annotations

import pickle
import time

import numpy as np

from swm2.discovery2 import parts as P
from swm2.discovery2.rec import art, rng

WAYS = ((-1e9, 1.0), (0.0, 1.0), (1e9, 1.0))                                                   # without parts, careful, open
SIGNS = ("lead, mean", "lead, worst channel", "share of channels with a lead", "reputation, mean", "reputation, worst channel", "left unexplained", "kinds that explain as well", "open against without, unseen", "careful against without, unseen", "log time steps measured")
KS = (1, 2, 4, 8)


def leads(B):
    """[(kind, channel, lead over the general belief, its log scale)] of the options of every channel of the world."""
    out = []
    for opt, _ in B.options:
        e, own = np.array([o[0] for o in opt]), np.array([o[1] is not None for o in opt])
        alone = np.logaddexp.reduce(e[~own])
        out.append([(opt[z][1][0], opt[z][1][1], float(e[z] - alone), float(np.log(opt[z][2]))) for z in np.where(own)[0]])
    return out


def unseen(memory, base, obs, spec):
    """Log error of whole courses the belief was not formed from, for every way: each half of the experiments is predicted from the other. Zeros with a single experiment."""
    if len(obs) < 2:
        return np.zeros(len(WAYS))
    size, T, e = scale(obs), max(o["T"] for o in obs), []
    for h in (0, 1):
        a, b = obs[h::2], obs[1 - h::2]
        G = answers(P.Belief(memory, base, a, spec), np.array([o["y"][0] for o in b]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], spec["M"]))]) for o in b]), T)
        e += [[np.minimum(((g[i][: o["T"] + 1] - o["y"]) / size) ** 2, 9.0).mean() for g in G] for i, o in enumerate(b)]
    return np.log(np.mean(e, 0) + 0.01)


def signs(found, own, steps, fame):
    """found: ``leads`` of the belief; own: ``unseen``; steps: time steps measured; fame {(space, channel): reputation}"""
    low, q = min(fame.values(), default=-6.0), []
    for o in found:
        if not o:
            q.append((-20.0, low, 0.0, 0.0))
            continue
        a = np.array([z[2] for z in o])
        w = np.exp(a - a.max()) / np.exp(a - a.max()).sum()
        q.append((np.logaddexp.reduce(a), float(sum(v * fame.get((z[0], z[1]), low) for v, z in zip(w, o))), float(sum(v * z[3] for v, z in zip(w, o))), np.log(len({z[0].split("/")[0] for z in o if z[2] > a.max() - 3}))))
    q = np.array(q)
    sq = lambda v: np.sign(v) * np.log1p(np.abs(v))
    return np.array([sq(q[:, 0]).mean(), sq(q[:, 0].min()), (q[:, 0] > 0).mean(), q[:, 1].mean(), q[:, 1].min(), q[:, 2].mean(), q[:, 3].mean(), own[2] - own[0], own[1] - own[0], np.log(steps)], np.float32)


def scale(obs):
    return np.sqrt(np.mean([((o["y"] - o["y"][:1]) ** 2).mean(0) for o in obs], 0)) + 2 * np.asarray(obs[0]["noise"]) + 1e-9


def practise(name, files, net="E4.kernel.s0", per=2, most=40, seed=0, ks=KS):
    """files [(files of spaces, dataset, names of the kinds of this life or None)]: one life or several. Harvests cases of the learner's own past; the reputations are counted on the way."""
    from swm2.discovery2 import arrangements as A
    from swm2.discovery2 import grown, packs
    base, t0, cases, seen = grown.Base(net), time.process_time(), [], {}
    lives = [({n: v[0] for n, v in A.spaces(f, only).items()}, d) for f, d, only in files]
    memory = {n: K for m, _ in lives for n, K in m.items()}
    for m, dataset in lives:
        D, r = packs.load(dataset), rng("repute", name, dataset, seed)
        kinds = sorted({n.split("/")[0] for n in m})
        for f in [kinds[i] for i in r.permutation(len(kinds))[:most]]:
            rest = {n: K for n, K in memory.items() if n.split("/")[0] != f}
            for a in r.permutation(np.where(D["family"] == f)[0])[:per]:
                spec, O = P.runs(D, a)
                late = O[max(ks):]
                if not late:
                    continue
                T = max(o["T"] for o in O)
                y0, U = np.array([o["y"][0] for o in late]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], spec["M"]))]) for o in late])
                size, on = scale(late), np.arange(T + 1)[None] <= np.array([o["T"] for o in late])[:, None]
                Y = np.stack([np.concatenate([o["y"], np.repeat(o["y"][-1:], T - o["T"], 0)]) for o in late])
                for k in ks:
                    o = [P.shorter(x, round(T * 2 / 3)) for x in O[:k]]
                    B = P.Belief(rest, base, o, spec)
                    G = np.stack([np.nan_to_num(B.weigh(w).predict(y0, U, T), nan=1e6).clip(-1e6, 1e6) for w in WAYS])
                    G = np.where(on[None, :, :, None], G, Y[None])
                    cases.append({"kind": f, "k": k, "P": ((G - Y) / size).clip(-1e3, 1e3).astype(np.float32), "belief": (leads(B), unseen(rest, base, o, spec), sum(x["T"] for x in o))})
                    if k == max(ks):
                        for c in leads(B):
                            for n, j, l, _ in c:
                                seen.setdefault((n, j), {}).setdefault(f, []).append(l > 0)
    kinds = len({c["kind"] for c in cases})
    fame = {(n, j): float(np.log((sum(max(v) for v in seen.get((n, j), {}).values()) + 0.5) / (kinds + 1))) for n, K in memory.items() for j in range(K.N)}
    out = []
    for c in cases:
        l, own, steps = c.pop("belief")
        out.append(c | {"S": signs(l, own, steps, _without(fame, seen, c["kind"], kinds)), "leads": l})
    pickle.dump({"cases": out, "fame": fame, "ways": WAYS}, open(art(name), "wb"))
    return {"cases": len(out), "kinds": kinds, "parts": len(fame), "with a reputation": int(sum(v > np.log(0.6 / (kinds + 1)) for v in fame.values())), "cpu_s": round(time.process_time() - t0, 1)}


def _without(fame, seen, kind, kinds):
    """Reputations as they were before the kind in question: what a part did for that kind itself does not count."""
    return {q: (float(np.log((sum(max(v) for f, v in seen[q].items() if f != kind) + 0.5) / kinds)) if q in seen else v) for q, v in fame.items()}


def fit(files, name, seed=0, exchanged=False, drop=(), width=12, rate=5e-3, epochs=150, l2=1e-3, only=None):
    """Loss: log unexplained share per case, the measure of the examination. exchanged: control, signs of another case. drop: names of signs that are not shown. only: kinds used."""
    import torch
    from torch import nn
    D = [c for p in files for c in pickle.load(open(art(p), "rb"))["cases"] if only is None or c["kind"] in only]
    r = np.random.default_rng(seed)
    torch.manual_seed(seed)
    S = np.stack([c["S"] for c in D])
    if exchanged:
        S = S[r.permutation(len(S))]
    S[:, [SIGNS.index(d) for d in drop]] = 0
    m, s = S.mean(0), S.std(0) + 1e-3
    x = torch.tensor((S - m) / s, dtype=torch.float32)
    # squared error of a weighted answer = w' M w with M the products of the errors of the ways
    M = torch.tensor(np.stack([np.einsum("aqtn,bqtn->ab", c["P"].clip(-9, 9), c["P"].clip(-9, 9)) / c["P"][0].size for c in D]), dtype=torch.float32)
    net = nn.Sequential(nn.Linear(S.shape[1], width), nn.Tanh(), nn.Linear(width, len(WAYS)))
    nn.init.zeros_(net[2].weight), nn.init.zeros_(net[2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=l2)
    _, w = np.unique([c["kind"] for c in D], return_inverse=True)
    for _ in range(epochs):
        for b in np.array_split(r.permutation(len(D)), max(1, len(D) // 32)):
            p = net(x[b]).softmax(-1)
            loss = torch.log(torch.einsum("ca,cab,cb->c", p, M[b], p) + 0.01).mean()
            opt.zero_grad(), loss.backward(), opt.step()
    pickle.dump({"net": [q.detach().numpy() for q in net.parameters()], "mean": m, "std": s, "drop": tuple(drop)}, open(art(name), "wb"))
    return {"cases": len(D), "loss": round(float(loss), 4)}


class Trust:
    def __init__(self, name):
        self.q = pickle.load(open(art(name), "rb"))

    def __call__(self, S):
        q = self.q
        x = np.array(S, float)
        x[[SIGNS.index(d) for d in q["drop"]]] = 0
        x = (x - q["mean"]) / q["std"]
        a, b, c, d = q["net"]
        z = c @ np.tanh(a @ x + b) + d
        z = np.exp(z - z.max())
        return z / z.sum()


def answers(B, y0, U, T):
    return np.stack([np.nan_to_num(B.weigh(w).predict(y0, U, T), nan=1e6).clip(-1e6, 1e6) for w in WAYS])


def exam(family, split, first, n, lives, cases, trusts, known=None, unlucky=(), ks=(1, 2, 3, 4, 6, 8, 12), tuned=None):
    """lives [files of spaces]: everything remembered from all lives; cases: file of ``practise`` (reputations); trusts: files of ``fit``, their weights are averaged; unlucky: the same for the control with exchanged signs."""
    from swm2.discovery2 import arrangements as A
    from swm2.discovery2 import grown, newerkinds, newkinds                                                # noqa: F401
    from swm2.discovery2 import labs as L
    from swm2.discovery2 import recall as C
    from swm2.discovery2.ceiling import believe
    from swm2.discovery2.fields import rounding
    A.alphabets()
    memory = {q: v[0] for q, v in A.spaces([f for l in lives for f in l]).items() if q.split("/")[0] != family and (known is None or q.split("/")[0] in known)}
    fame, base, rows = pickle.load(open(art(cases), "rb"))["fame"], grown.Base(A.NET), []
    N_ = {"trust": [Trust(t) for t in trusts], "exchanged": [Trust(t) for t in unlucky]}
    with grown.inside("after"), rounding():
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            lab, r = L.Lab(w, 1e9), rng("arrangements exam", 0, *w.key)
            v, x = C.World(lab.spec, [lab.run(L.sample_action(lab.spec, r)) for _ in range(max(ks))], A.NET, base), {}
            ask = (j.y0, j.U, w.T_long)
            put = lambda a, Y: x.setdefault(a, []).append(round(float(np.log(np.mean(j.errors(np.nan_to_num(Y, nan=1e6).clip(-1e6, 1e6)) ** 2) + 0.01)), 4))
            for k in ks:
                B = P.Belief(memory, base, v.o[:k], lab.spec)
                G = answers(B, *ask)
                S = signs(leads(B), unseen(memory, base, v.o[:k], lab.spec), sum(o["T"] for o in v.o[:k]), fame)
                put("practised", v.general(k)[0](*ask))
                for a, y in zip(("none", "careful", "open"), G):
                    put(a, y)
                put("even", G.mean(0))
                for a, t in N_.items():
                    if t:
                        q = np.mean([f(S) for f in t], 0)
                        put(a, np.einsum("a,aqtn->qtn", q, G))
                        if a == "trust":
                            x.setdefault("weights", []).append([round(float(z), 3) for z in q])
                if tuned:
                    s_, b_ = believe(tuned, "base", lab.spec, v.obs[:k])
                    put("went on practising", s_.predict(b_, *ask))
            rows.append({"family": family, "world": i, "x": x})
    return {"rows": rows}
