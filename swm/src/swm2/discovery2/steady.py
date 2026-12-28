"""E13: beliefs that do not get worse with more evidence.

Diagnosis (2026-12-27): with every further experiment a quarter of the worlds is understood worse than before, and after 16 experiments the present belief is 0.3 log units worse than the best one held on the way. The
damage sits in single questions whose predicted course runs away, mostly after the length of an experiment (24 steps), where the learner cannot check itself but is asked (36 steps). In most of the large relapses
leaving out one experiment restores the earlier belief; asking whether an experiment helps to predict the others does not find it (correlation with the true effect about 0).

Mechanism: besides the belief formed from all experiments the learner forms a few from parts of them and keeps the two it held before. For every question it asks how far to trust each of these beliefs, from what it can
see itself: how well the belief predicted experiments it had not seen, how far its answer lies from the others', how far it leaves the range of what was ever measured. How these signs are to be weighed is learned in
practised worlds; the teacher is what the learner's own later experiments showed. So that running away can be learned from own experiments, the practised beliefs are formed from experiments cut to two thirds of
their length and asked about whole ones: the same stretch as in the examination. Averaging beliefs from parts of the evidence is an old idea (bagging); the median of the beliefs is therefore the baseline to beat, not
the invention.

Controls: the median of the explanations the present belief already holds (no extra computing), mean and median of the beliefs, trust by unseen error alone, the same training with the signs exchanged between beliefs,
and two bounds that know the truth.
"""
from __future__ import annotations

import contextlib
import pickle
import time

import numpy as np

from . import grown
from . import labs as L
from . import lives as V
from .ceiling import believe, sequence
from .rec import art, rng

KS, PARTS, BACK, RUNS, LATER = (2, 3, 4, 6, 8, 12), 5, 2, 12, 12
SIGNS = ("unseen error", "against the best", "distance", "distance against the mean", "out of range", "spread of all", "present", "earlier", "number of experiments")


def part(k, share=0.7):
    return max(1, min(k - 1, round(share * k)))


def unseen(sch, b, obs, spec):
    """Typical whole-course error on experiments the belief was not formed from, in units of what happens."""
    T = max(o["T"] for o in obs)
    Y = sch.predict(b, np.array([o["y"][0] for o in obs]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], spec["M"]))]) for o in obs]), T)
    size = np.mean([((o["y"] - o["y"][:1]) ** 2).mean(0) for o in b.obs], 0) + 1e-9 + b.obs[0]["noise"] ** 2
    e = [np.sqrt(np.minimum(((np.nan_to_num(p[: o["T"] + 1], nan=1e6).clip(-1e6, 1e6) - o["y"]) ** 2).mean(0) / size, 9.0).mean()) for o, p in zip(obs, Y)]
    return float(np.exp(np.mean(np.log(np.array(e) + 0.02))))


def plain(o):
    """The parts of an observation that are used here."""
    return {"y": np.asarray(o["y"], float), "U": np.asarray(o["U"], float), "T": o["T"], "noise": np.asarray(o["sigma"], float)}


def cut(o, T):
    """The first T steps of an experiment."""
    return o if o["T"] <= T else dict(o, y=o["y"][: T + 1], U=o["U"][:T], T=T)


def pool(net, tag, spec, obs, k, asks, seed, old, parts=PARTS, share=0.7):
    """Beliefs after k experiments and their answers. asks (y0, U, T). ``old`` {k: belief} is filled on the way."""
    o = [plain(x) for x in obs]

    def full(q):
        if q not in old:
            s, b = believe(net, tag, spec, obs[:q])
            b.obs = o[:q]
            old[q] = (s, b)
        return old[q]
    r, C = rng("parts", seed, k), []
    s, b = full(k)
    h = [q for q in b.hyps if not q.get("draw")]
    w = np.array([q["weight"] for q in h]) + 1e-12
    C.append(("present", s.predict(b, *asks), float(np.exp(np.sum(w * np.log(np.array([q["replay"] for q in h]) + 0.02)) / w.sum()))))
    inner = np.median(np.nan_to_num(s.predict_all(b, *asks, True)[0], nan=1e6).clip(-1e6, 1e6), 0)
    for _ in range(parts):
        keep = sorted(int(x) for x in r.choice(k, part(k, share), replace=False))
        s, b = believe(net, tag, spec, [obs[i] for i in keep])
        b.obs = [o[i] for i in keep]
        C.append(("part", s.predict(b, *asks), unseen(s, b, [o[i] for i in range(k) if i not in keep], spec)))
    for q in range(1, BACK + 1):
        if k - q >= 1:
            s, b = full(k - q)
            C.append(("earlier", s.predict(b, *asks), unseen(s, b, o[k - q:k], spec)))
    P = np.stack([np.nan_to_num(c[1], nan=1e6).clip(-1e6, 1e6) for c in C])
    return P, [c[0] for c in C], np.array([c[2] for c in C]), inner


def signs(P, kinds, e, k, obs):
    """What the learner can see: [beliefs, questions, signs]."""
    y = np.concatenate([plain(o)["y"] for o in obs[:k]])
    lo, hi = y.min(0), y.max(0)
    size = np.sqrt(np.mean([((plain(o)["y"] - plain(o)["y"][:1]) ** 2).mean(0) for o in obs[:k]], 0)) + 1e-9 + plain(obs[0])["noise"]
    m = np.median(P, 0)
    d = np.log(np.sqrt(np.minimum(((P - m) ** 2).mean(2) / size ** 2, 9.0).mean(2)) + 0.02)                                      # [C,Q]
    out = np.log(np.minimum(np.maximum(np.maximum(P - hi, lo - P), 0).max(2) / size, 10.0).mean(2) + 0.02)
    le = np.log(e + 0.02)[:, None] * np.ones(P.shape[1])
    one = lambda n: np.array([q == n for q in kinds], float)[:, None] * np.ones(P.shape[1])
    return np.stack([le, le - le.min(0), d, d - d.mean(0), out, np.broadcast_to(d.mean(0), d.shape), one("present"), one("earlier"), np.full(d.shape, np.log(k))], -1).astype(np.float32)


# ---- practice: the learner's own later experiments are the questions ------------------------------------------------------------------------------------------------------------------
def harvest(families, net, name, teacher="cut", split="train", n=3, first=9000, how="after", tag="base", ks=KS):
    """teacher: "cut" = own later experiments, beliefs from experiments cut to two thirds; "same" = own later experiments, nothing cut; "world" = questions like those of an examination, answered by the practised world."""
    out, t0 = [], time.process_time()
    with grown.inside(how):
        for f in families:
            for i in L.usable(split, f, n, first=first, limit=400)[0]:
                w, j, _ = L.cached(split, f, i)
                lab, r = L.Lab(w, 1e9), rng("steady", 0, *w.key)
                obs = [lab.run(L.sample_action(lab.spec, r)) for _ in range(RUNS + LATER)]
                later, old = [plain(o) for o in obs[RUNS:]], {}
                if teacher == "world":
                    T, asks, Y, on = w.T_long, (j.y0, j.U, w.T_long), j.truth, np.ones((len(j.y0), w.T_long + 1), bool)
                else:
                    T = max(o["T"] for o in later)
                    asks = (np.array([o["y"][0] for o in later]), np.stack([np.concatenate([o["U"], np.zeros((T - o["T"], w.M))]) for o in later]), T)
                    on = np.arange(T + 1)[None] <= np.array([o["T"] for o in later])[:, None]
                    Y = np.stack([np.concatenate([o["y"], np.repeat(o["y"][-1:], T - o["T"], 0)]) for o in later])
                if teacher == "cut":
                    obs = [cut(o, round(T * 2 / 3)) for o in obs]
                size = np.sqrt(((Y - Y[:, :1]) ** 2).mean((0, 1))) + 2 * later[0]["noise"] + 1e-9
                for k in ks:
                    P, kinds, e, _ = pool(net, tag, lab.spec, obs, k, asks, (f, i), old)
                    P = np.where(on[None, :, :, None], P, Y[None])                           # after the end of an experiment nothing is asked
                    out.append({"family": f, "world": i, "k": k, "P": (P / size).clip(-1e3, 1e3).astype(np.float32), "Y": (Y / size).astype(np.float32), "S": signs(P, kinds, e, k, obs)})
    pickle.dump(out, open(art(name), "wb"))
    return {"questions": len(out) * LATER, "beliefs": int(sum(len(o["P"]) for o in out)), "worlds": len({(o["family"], o["world"]) for o in out}), "cpu_s": round(time.process_time() - t0, 1)}


def fit(parts, name, seed=0, exchanged=False, width=16, rate=3e-3, epochs=60, l2=1e-3, half=False):
    """Trust = small network over the signs, softmax over beliefs, separately for every question. Loss: log unexplained share per world, as in the examination."""
    import torch
    from torch import nn
    D = [o for p in parts for o in pickle.load(open(art(p), "rb"))]
    r = np.random.default_rng(seed)
    if half:                                                                                 # half of the kinds of practised worlds, for the question whether more practice would help
        few = set(sorted({o["family"] for o in D})[::2])
        D = [o for o in D if o["family"] in few]
    if exchanged:                                                                            # the signs stay a real set of signs but belong to other beliefs
        for o in D:
            o["S"] = np.stack([o["S"][r.permutation(len(o["S"])), q] for q in range(o["S"].shape[1])], 1)
    fam = sorted({o["family"] for o in D})
    test = set(fam[seed % 5::5])
    A = np.concatenate([o["S"].reshape(-1, len(SIGNS)) for o in D if o["family"] not in test])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    torch.manual_seed(seed)
    g = nn.Sequential(nn.Linear(len(SIGNS), width), nn.Tanh(), nn.Linear(width, 1))
    opt = torch.optim.AdamW(g.parameters(), rate, weight_decay=l2)
    X = [(torch.tensor((o["S"] - mu) / sd), torch.tensor(o["P"]), torch.tensor(o["Y"])) for o in D]

    def loss(i):
        s, P, Y = X[i]
        p = torch.softmax(g(s)[..., 0], 0)
        e = ((torch.einsum("cq,cqtn->qtn", p, P) - Y) ** 2).mean((1, 2))
        return torch.log(torch.minimum(e, torch.tensor(9.0)).mean() + 0.01)
    tr, te = [i for i, o in enumerate(D) if o["family"] not in test], [i for i, o in enumerate(D) if o["family"] in test]
    log, best = [], (np.inf, None)
    for ep in range(epochs):
        q = r.permutation(tr)
        for z in range(0, len(q), 32):
            opt.zero_grad()
            torch.stack([loss(i) for i in q[z:z + 32]]).mean().backward()
            nn.utils.clip_grad_norm_(g.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            v = (float(torch.stack([loss(i) for i in tr]).mean()), float(torch.stack([loss(i) for i in te]).mean()))
        log.append([round(x, 4) for x in v])
        if v[1] < best[0]:
            best = (v[1], [p.detach().numpy().copy() for p in g.parameters()])
    lg = lambda f: float(np.mean([np.log(np.minimum(((f(D[i]) - D[i]["Y"]) ** 2).mean((1, 2)), 9.0).mean() + 0.01) for i in te]))
    pickle.dump({"mu": mu, "sd": sd, "w": best[1]}, open(art(name), "wb"))
    return {"log": log, "left out": sorted(test), "error left out": round(best[0], 4), "present belief": round(lg(lambda o: o["P"][0]), 4), "median": round(lg(lambda o: np.median(o["P"], 0)), 4), "mean": round(lg(lambda o: o["P"].mean(0)), 4)}


class Trust:
    def __init__(self, name):
        self.__dict__.update(pickle.load(open(art(name), "rb")))

    def __call__(self, S):
        a, b, c, d = self.w
        z = (np.tanh((S - self.mu) / self.sd @ a.T + b) @ c.T + d)[..., 0]
        p = np.exp(z - z.max(0))
        return p / p.sum(0)


# ---- the examination --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def answers(P, kinds, e, S, inner, trusts):
    p = np.array([q != "earlier" for q in kinds])
    w = np.exp(-3.0 * (np.log(e + 0.02) - np.log(e + 0.02).min()))
    out = {"present": P[0], "median of its explanations": inner, "one part": P[1], "median": np.median(P[p], 0), "median with earlier ones": np.median(P, 0), "mean": P[p].mean(0), "by unseen error": np.einsum("c,cqtn->qtn", w / w.sum(), P)}
    for n, t in trusts.items():
        out[n] = np.einsum("cq,cqtn->qtn", t(S), P)
    return out


def exam(family, net, split="dev", n=8, first=7000, how="after", tag="base", trusts=None, ks=KS, parts=PARTS, share=0.7, rule="random"):
    """rule: how the experiments are chosen, "random" or "doubt" (where the present explanations disagree most, first one random; ``ceiling.sequence``)."""
    T = {k: Trust(v) for k, v in (trusts or {}).items()}
    rows = []
    with grown.inside(how) if how else contextlib.nullcontext():
        for i in L.usable(split, family, n, first=first, limit=400)[0]:
            w, j, _ = L.cached(split, family, i)
            lab, r = L.Lab(w, 1e9), rng("steady exam", 0, *w.key)
            acts = [L.sample_action(lab.spec, r) for _ in range(max(ks))] if rule == "random" else sequence(rule, w, None, net, tag, 0, max(ks), 16, max(ks))[0]
            obs, old, x, lost = [lab.run(a) for a in acts], {}, {}, {}
            for k in ks:
                P, kinds, e, inner = pool(net, tag, lab.spec, obs, k, (j.y0, j.U, w.T_long), (family, i), old, parts, share)
                A = answers(P, kinds, e, signs(P, kinds, e, k, obs), inner, T)
                E = np.stack([j.errors(p) for p in P])
                for a, p in A.items():
                    q = j.errors(p)
                    x.setdefault(a, []).append(round(float(np.log(np.mean(q ** 2) + 0.01)), 4)), lost.setdefault(a, []).append(round(float(np.mean(q > 1)), 3))
                x.setdefault("best belief (knows the truth)", []).append(round(float(np.log((E ** 2).mean(1).min() + 0.01)), 4))
                x.setdefault("best belief per question (knows the truth)", []).append(round(float(np.log((E.min(0) ** 2).mean() + 0.01)), 4))
            rows.append({"family": family, "world": i, "x": x, "questions worse than a constant": lost})
    return {"family": family, "ks": list(ks), "how": how or "fixed noise", "net": net, "parts": parts, "share": share, "rule": rule, "rows": rows}
