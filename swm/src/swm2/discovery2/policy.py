"""E2: learning to investigate.

A "mind" turns a history into competing explanations and says what each of them expects from an experiment. The value network sees only that: expected paths of every explanation, their weights,
the sensor noise, the paths measured so far, price and what is left of the budget. It never sees which kind of world it is in, so the same network can be used wherever explanations predict paths.

branch()   training worlds only: copy learner and laboratory, try every candidate first experiment, let each branch go on by itself to the end of the budget, measure what the learner can then do
"""
from __future__ import annotations

import pickle
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import labs as L
from . import scholar as Z
from .nets import mlp
from .rec import art, rng, stable_seed

PT = 8                                                                                      # points of a path the network sees
SPEND = 5.0                                                                                 # budget of an investigation (about six ordinary runs)
PAIRS = 60
FAST = {"hypotheses": 5, "tune": 0}


def thin(P):
    """[..., T+1, N] -> [..., N, PT]"""
    T = P.shape[-2] - 1
    return np.moveaxis(P[..., np.round(np.linspace(1, T, PT)).astype(int), :], -2, -1)


# ---- minds ------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Physical:
    """The program learner as a mind. ``world``/``judge`` belong to the environment side."""

    def __init__(self, world, judge, library, spend=SPEND, knobs=None, seed=0, habits=None):
        self.w, self.j, self.spend = world, judge, spend
        self.sch = Z.Scholar(library, habits, {**FAST, **(knobs or {})}, seed)
        self.spec = dict(world.spec(), budget=spend)

    def start(self):
        return {"b": self.sch.begin(self.spec), "lab": L.fresh_state(self.w, self.spend), "acts": [], "k": 0}

    def bank(self, s, r, n=8):
        left = self.spend - s["lab"]["spent"]
        c = [a for a in (L.sample_action(self.spec, r) for _ in range(3 * n)) if L.price(a, self.w.T) <= left + 1e-9]
        return c[:n]

    def step(self, s, a, tape="real"):
        lab, ob = L.transition(self.w, s["lab"], a, tape)
        b = s["b"].clone()
        self.sch.update(b, ob)
        return {"b": b, "lab": lab, "acts": s["acts"] + [a], "k": s["k"] + 1}

    def price(self, a):
        return L.price(a, self.w.T)

    def left(self, s):
        return self.spend - s["lab"]["spent"]

    def views(self, s, acts):
        """What every explanation expects of every candidate: P [A,H,N,PT], weights [H], noise [A,N], past paths [R,N,PT], context [A,6]."""
        b = s["b"]
        sig = self.w.sigma / b.scale
        T = self.w.T
        if b.hyps:
            U = np.stack([L.schedule(a, T, self.w.M) for a in acts])
            y0 = np.array([a["y0"] for a in acts]) / b.scale
            P = np.stack([self.sch.rollout(b, h, y0, U, T) for h in b.hyps], 1)                  # [A,H,T+1,N]
            P = np.stack([thin(P[i][:, : a["T"] + 1]) for i, a in enumerate(acts)])
            wt = np.array([h["weight"] for h in b.hyps])
            rep = min(h.get("replay", 1.0) for h in b.hyps)
        else:
            y0 = np.array([a["y0"] for a in acts]) / b.scale
            P, wt, rep = np.repeat(y0[:, None, :, None], PT, 3), np.ones(1), 1.0
        past = np.stack([thin(q["y"]) for q in b.runs]) if b.runs else np.zeros((0, self.w.N, PT))
        left = self.left(s)
        ctx = np.array([[self.price(a), left / self.spend, (left - self.price(a)) / self.spend, a["T"] / T, float(bool(a.get("fine"))), np.log(rep + 0.02)] for a in acts])
        return {"P": P, "w": wt, "s": np.stack([sig * (0.25 if a.get("fine") else 1.0) for a in acts]), "past": past, "ctx": ctx}

    def worth(self, s):
        """How good the learner is now: minus log unexplained share on the questions of the judge."""
        if not s["b"].hyps:
            return 0.0
        return -float(np.log(np.mean(self.j.errors(self.sch.predict(s["b"], self.j.y0, self.j.U, self.w.T_long)) ** 2) + 0.01))


class Puzzle:
    """Controlled tasks in which the experiment that is worth most is worth nothing by itself. Paths are real time courses; the mind is a cloud of possible worlds with exact likelihoods.

    hidden: regime g (which of G instruments tells the truth), value v (all that is asked for), nuisance d (rich, precise, irrelevant).
    scan: shows g only. read_k: relaxes to v if k = g, otherwise to an unrelated value that differs from world to world. toy: shows d. warm: needed before reads work (chain of three; state of the laboratory).
    Every world shuffles which action is what and gives every channel its own sign and size; a mind knows the meaning only through what its possible worlds predict."""
    T = 16

    def __init__(self, key, chain=2, G=3, n=160, spend=None):
        r = self.r = rng("puzzle", *key)
        self.key, self.chain, self.G = key, chain, G
        self.names = ["scan", "toy"] + [f"read{k}" for k in range(G)] + (["warm"] if chain == 3 else [])
        self.names = [self.names[i] for i in r.permutation(len(self.names))]
        self.cost = {q: (1.0 if q != "warm" else 0.6) for q in self.names}
        self.spend = spend or (2.2 if chain == 2 else 2.9)
        self.gain, self.sg = r.choice([-1, 1], 3) * np.exp(r.normal(0, 0.3, 3)), 0.05
        self.th = self.draw(r, n)
        self.true = {k: v[0] for k, v in self.draw(r, 1).items()}
        self.freq = 1.0 + 0.8 * np.arange(G)

    def draw(self, r, n):
        return {"g": r.integers(self.G, size=n), "v": r.normal(0, 1, n), "o": r.normal(0, 1, (n, self.G)), "d": r.normal(0, 1, (n, 3))}

    def course(self, name, th, warm):
        """Noise-free path [n,T+1,3] of an experiment in worlds th."""
        n, t = len(th["g"]), np.linspace(0, 2, self.T + 1)[None]
        Y = np.zeros((n, self.T + 1, 3))
        if name == "scan":
            Y[:, :, 0] = 0.6 * np.sin(self.freq[th["g"]][:, None] * 2 * t)
        elif name == "toy":
            for c in range(3):
                Y[:, :, c] = th["d"][:, c:c + 1] * np.sin((c + 1) * t)
        elif name.startswith("read") and (warm or self.chain == 2):
            k = int(name[4:])
            v = np.where(th["g"] == k, th["v"], th["o"][:, k])
            Y[:, :, 1] = v[:, None] * (1 - np.exp(-2 * t))
        elif name == "warm":
            Y[:, :, 2] = 0.3 * (1 - np.exp(-t))
        return Y * self.gain

    def start(self):
        n = len(self.th["g"])
        return {"lw": np.zeros(n), "spent": 0.0, "warm": False, "k": 0, "past": []}

    def bank(self, s, r, n=8):
        return [a for a in self.names if self.cost[a] <= self.left(s) + 1e-9]

    def price(self, a):
        return self.cost[a]

    def left(self, s):
        return self.spend - s["spent"]

    def step(self, s, a, tape="real"):
        th1 = {k: np.asarray(v)[None] for k, v in self.true.items()}
        y = self.course(a, th1, s["warm"])[0] + rng("ptape", *self.key, tape, s["k"]).normal(0, self.sg, (self.T + 1, 3))
        e = ((self.course(a, self.th, s["warm"]) - y[None]) ** 2).sum((1, 2)) / (2 * (4 * self.sg) ** 2)          # widened: the cloud is finite
        return {"lw": s["lw"] - e, "spent": s["spent"] + self.cost[a], "warm": s["warm"] or a == "warm", "k": s["k"] + 1, "past": s["past"] + [y]}

    def weights(self, s):
        w = np.exp(s["lw"] - s["lw"].max())
        return w / w.sum()

    def views(self, s, acts):
        w = self.weights(s)
        top = np.argsort(-w)[:32] if (w > 1e-3).sum() <= 32 else rng("cloud", *self.key, s["k"]).choice(len(w), 32, p=w)
        wt = w[top] / w[top].sum() if (w > 1e-3).sum() <= 32 else np.full(32, 1 / 32)
        th = {k: v[top] for k, v in self.th.items()}
        P = np.stack([thin(self.course(a, th, s["warm"])) for a in acts])
        past = np.stack([thin(y) for y in s["past"]]) if s["past"] else np.zeros((0, 3, PT))
        left = self.left(s)
        # the question itself, as one more path per possible world: what is asked and how the explanations differ about it
        ask = np.repeat(th["v"][:, None, None], PT, 2) * self.gain[1]
        ctx = np.array([[self.cost[a], left / self.spend, (left - self.cost[a]) / self.spend, 1.0, 0.0, 0.0] for a in acts])
        return {"P": P, "w": wt, "s": np.full((len(acts), 3), self.sg), "past": past, "ctx": ctx, "ask": ask}

    def worth(self, s):
        w = self.weights(s)
        return -float(np.log((w @ self.th["v"] - self.true["v"]) ** 2 + 0.01))


# ---- the value network ---------------------------------------------------------------------------------------------------------------------------------------------------------
class Value(nn.Module):
    """Q(history, action, remaining budget). Sets everywhere: explanations, pairs of them, channels and earlier runs may come in any number and order."""

    def __init__(self, d=40, h=64, **_):
        super().__init__()
        self.cfg = {"d": d, "h": h}
        self.pair, self.path, self.old = mlp(2 * PT, h, d), mlp(2 * PT, h, d), mlp(PT, h, d)
        self.head = mlp(8 * d + 6, h, 1, layers=2)

    def forward(self, v):
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
        P, w, s, past, ctx = t(v["P"]), t(v["w"]), t(v["s"]), t(v["past"]), t(v["ctx"])
        A, H, N, _ = P.shape
        z = torch.asinh(P / (3 * s[:, None, :, None]))
        i, j = torch.triu_indices(H, H, 1) if H > 1 else (torch.zeros(1, dtype=torch.long),) * 2
        ww = 2 * w[i] * w[j]
        if len(i) > PAIRS:                                                                  # the pairs that count most stand for all
            top = torch.topk(ww, PAIRS).indices
            i, j, ww = i[top], j[top], ww[top] * ww.sum() / (ww[top].sum() + 1e-12)
        D = torch.asinh((P[:, i] - P[:, j]) / (3 * s[:, None, :, None])).abs()               # [A,pairs,N,PT]: how well this experiment tells two explanations apart
        if "askd" in v:                                                                    # ... and whether these two disagree about what is asked
            K = torch.asinh(t(v["askd"])[i, j] / 0.15)[None].expand(D.shape)
        elif "ask" in v:
            q = t(v["ask"])
            K = torch.asinh((q[i] - q[j]) / 0.15).abs()[None].expand(D.shape)
        else:
            K = torch.zeros_like(D)
        e = (self.pair(torch.cat([D, K], -1)) * ww[None, :, None, None]).sum(1)              # [A,N,d]
        m = (z * w[None, :, None, None]).sum(1)
        sd = torch.sqrt(((z - m[:, None]) ** 2 * w[None, :, None, None]).sum(1) + 1e-6)
        p = self.path(torch.cat([m, sd], -1))
        if len(past):
            o = self.old(torch.asinh((torch.einsum("ahnp,h->anp", P, w)[:, None] - past[None]) / 0.1).abs())
            o = torch.cat([o.mean(1), o.amin(1)], -1)
        else:
            o = torch.zeros(A, N, 2 * self.cfg["d"])
        x = torch.cat([e, p, o], -1)
        return self.head(torch.cat([x.mean(1), x.amax(1), ctx], -1))[:, 0]


# ---- ways to choose -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def spread(v):
    m = np.einsum("ahnp,h->anp", v["P"], v["w"])[:, None]
    return np.einsum("ahnp,h->anp", (v["P"] - m) ** 2, v["w"])


def rule_scores(name, mind, s, acts, r):
    if name == "random" or (name == "info" and s["k"] == 0 and isinstance(mind, Physical)):
        return r.random(len(acts))
    if name == "cheap":
        return -np.array([mind.price(a) for a in acts])
    v = mind.views(s, acts)
    if name == "info":                                                                      # expected information under Gaussian errors: the standard strong one-step rule
        return 0.5 * np.log1p(spread(v) / v["s"][..., None] ** 2).sum((1, 2)) / PT
    if name == "info_price":
        return 0.5 * np.log1p(spread(v) / v["s"][..., None] ** 2).sum((1, 2)) / PT / np.array([mind.price(a) for a in acts])
    raise KeyError(name)


def filling(mind, s, acts):
    """Farthest from what was done, in starts and drive."""
    f = lambda a: np.concatenate([(np.array(a["y0"]) - mind.spec["lo"]) / (mind.spec["hi"] - mind.spec["lo"] + 1e-9), L.schedule(a, mind.w.T, mind.w.M).reshape(4, -1, mind.w.M).mean(1).ravel()])
    if not s["acts"]:
        return np.array([a["T"] for a in acts], float)
    P = np.stack([f(a) for a in s["acts"]])
    return np.array([np.sqrt(((P - f(a)) ** 2).sum(1)).min() for a in acts])


class Chooser:
    """name: a rule, "net" (value network), "plan1"/"planN" (privileged: tries every candidate in the real training world and looks at the result; one step or to the end)."""

    def __init__(self, name, net=None, seed=0, n=8, propose=0):
        self.name, self.net, self.seed, self.n, self.propose = name, net, seed, n, propose

    def scores(self, mind, s, acts, r):
        if self.name == "net":
            with torch.no_grad():
                return self.net(mind.views(s, acts)).numpy()
        if self.name == "fill":
            return filling(mind, s, acts)
        if self.name == "plan1":
            return np.array([mind.worth(mind.step(s, a, "plan")) for a in acts])
        return rule_scores(self.name, mind, s, acts, r)

    def choose(self, mind, s, r):
        acts = mind.bank(s, r, self.n)
        if not acts:
            return None, None, None
        q = self.scores(mind, s, acts, r)
        if self.propose and isinstance(mind, Physical):                                     # second track: the learner makes its own experiments by changing the best ones and asking the same value function
            for _ in range(self.propose):
                top = [acts[i] for i in np.argsort(-q)[:3]]
                new = [c for c in (vary(mind.spec, top[int(r.integers(len(top)))], r) for _ in range(self.n)) if mind.price(c) <= mind.left(s) + 1e-9]
                if new:
                    acts, q = acts + new, np.concatenate([q, self.scores(mind, s, new, r)])
        i = int(np.argmax(q))
        return acts[i], acts, q


def vary(spec, a, r):
    """A legal neighbour of an experiment."""
    y = np.clip(np.array(a["y0"]) + r.normal(0, 0.2, len(a["y0"])) * (spec["hi"] - spec["lo"]) / 2, spec["lo"], spec["hi"])
    seg = [(max(0, min(t0 + int(r.integers(-3, 4)), t1 - 1)), t1, j, float(np.clip(v + r.normal(0, 0.3), -1, 1))) for t0, t1, j, v in a["segs"]]
    if r.random() < 0.3:
        t0 = int(r.integers(0, spec["T"] - 4))
        seg.append((t0, min(spec["T"], t0 + int(r.integers(3, 13))), int(r.integers(spec["M"])), float(r.uniform(-1, 1))))
    if seg and r.random() < 0.2:
        seg.pop(int(r.integers(len(seg))))
    seg = [(t0, max(t1, t0 + 1), j, v) for t0, t1, j, v in seg if t0 < spec["T"]][:4]
    return {"y0": y.tolist(), "segs": seg, "T": spec["T"] if r.random() < 0.7 else spec["T"] // 2, "fine": bool(a.get("fine")) != bool(r.random() < 0.15)}


def investigate(mind, chooser, seed, s=None, tape="real", depth=99, keep=False):
    """From a state on to the end of the budget (or ``depth`` more experiments). Every choice depends on what this branch itself has seen."""
    s = s or mind.start()
    r, log = rng("investigate", seed), []
    for _ in range(depth):
        a, acts, q = chooser.choose(mind, s, r)
        if a is None:
            break
        if keep:
            log.append((s, a))
        s = mind.step(s, a, tape)
        if keep:
            log[-1] += (mind.worth(s),)
    return (s, log) if keep else s


def branch(mind, s, acts, follow, seed, tapes=2, depths=(1, 3, 99)):
    """Counterfactual returns [actions, depths]: what the learner is worth after the action and depth-1 more experiments chosen by ``follow`` from what that branch has seen. Same chance for all."""
    out = np.zeros((len(acts), len(depths)))
    for q in range(tapes):
        for i, a in enumerate(acts):
            z = mind.step(s, a, ("branch", seed, q))
            done, k = 1, 0
            r = rng("follow", seed, q)
            for j, d in enumerate(depths):
                while done < d:
                    n, _, _ = follow.choose(mind, z, r)
                    if n is None:
                        break
                    z, done = mind.step(z, n, ("branch", seed, q)), done + 1
                out[i, j] += mind.worth(z) / tapes
                k += 1
    return out


# ---- learning the network ---------------------------------------------------------------------------------------------------------------------------------------------------------
def train_value(data, seed=0, epochs=30, lr=1e-3, cfg=None, target=-1, init=None, noise_floor=0.0):
    """data: list of (views, returns [A, depths]). Squared error on advantages plus a listwise ranking loss."""
    torch.manual_seed(stable_seed("value", seed) % 2 ** 31)
    net = Value(**(cfg or {}))
    if init is not None:
        net.load_state_dict(init)
    r = rng("value", seed)
    cut = max(1, len(data) // 8)
    P = r.permutation(len(data))
    val, tr = P[:cut], P[cut:]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sd = float(np.mean([np.std(data[i][1][:, target]) for i in tr])) + 1e-3
    curve, best = [], (1e9, None)

    def loss(i):
        v, R = data[i]
        y = torch.as_tensor((R[:, target] - R[:, target].mean()) / sd, dtype=torch.float32)
        q = net(v)
        q = q - q.mean()
        return F.huber_loss(q, y) + 0.3 * F.kl_div(F.log_softmax(q, 0), F.softmax(y, 0), reduction="sum"), q, y
    for e in range(epochs):
        net.train()
        for g in opt.param_groups:
            g["lr"] = lr * (1 - 0.9 * e / epochs)
        o = r.permutation(tr)
        for a in range(0, len(o), 8):
            opt.zero_grad()
            sum(loss(i)[0] for i in o[a:a + 8]).div(8).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            m = [loss(i) for i in val]
        l = float(np.mean([float(x[0]) for x in m]))
        cor = float(np.mean([np.corrcoef(x[1].numpy(), x[2].numpy())[0, 1] if x[2].std() > 0 and x[1].std() > 0 else 0.0 for x in m]))
        reg = float(np.mean([float(x[2].max() - x[2][x[1].argmax()]) for x in m]) * sd)
        cap = float(np.sum([float(x[2][x[1].argmax()] - x[2].mean()) for x in m]) / max(np.sum([float(x[2].max() - x[2].mean()) for x in m]), 1e-9))
        curve.append([round(l, 4), round(cor, 3), round(reg, 3), round(cap, 3)])
        if l < best[0]:
            best = (l, {k: x.clone() for k, x in net.state_dict().items()}, curve[-1])
    net.load_state_dict(best[1])
    return net.eval(), {"curve": curve[:: max(1, epochs // 10)], "best": best[2], "states": len(data), "spread": sd}


def save(tag, net, info=None):
    pickle.dump({"cfg": net.cfg, "state": net.state_dict(), "info": info}, open(art(f"Q_{tag}.pkl"), "wb"), 4)


def load(tag):
    st = pickle.load(open(art(f"Q_{tag}.pkl"), "rb"))
    n = Value(**st["cfg"])
    n.load_state_dict(st["state"])
    return n.eval()
