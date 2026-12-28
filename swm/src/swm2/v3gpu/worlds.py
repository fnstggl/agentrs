"""Problems with a hidden mechanism, made on the device. An example is L = 8 positions with 4 numbers each; the answer is one of 2 to 4 classes.

How many positions and numbers carry anything varies from problem to problem. How examples look (``styles``) is drawn independently of the mechanism, so the inputs do not give the mechanism away: it has to be found from answers. TRAIN mechanisms are used for training;
DEVELOP ones never are and serve decisions during development; SEALED ones are opened once, for the final examination (``unseal``). All were written by Claude, none with the learner's graph language:
several (order of extremes, ranks, automata, two steps of looking up) are not among its operations and must be composed."""
from __future__ import annotations

import math

import torch

from . import keyed as KE
from .graph import H, L

CH = 4
REF = 512                                                                                    # further examples that only fix the thresholds between classes; never shown, never judged
TRAIN = ("linear", "mlp", "pairs", "sets", "extreme", "leaky", "lookup", "gate", "prototypes", "bigram", "relation")
DEVELOP = ("twohop", "select", "order", "waves")
SEALED = ("automaton", "lookupgate", "rank", "compare")
STYLES = ("normal", "symbols", "smooth", "heavy")


class World:
    """Problems held by the host. Everything about problem b follows from its key: its mechanism, its rows in their order, the judge's rows. ``pick`` gives forks that share all of it."""

    def __init__(self, key, families, noise=(0.0, 0.05, 0.1), unseal=False, ties=True):
        """``ties``: as in all records up to 2026-12-28 22:40: a threshold may fall into a heap of equal scores, and which class these get is then decided by 1e-4 times the first number of the example, which has nothing to do with the
        mechanism (order: 28% of all labels, prototypes: 48%; LEDGER, round 23). False: thresholds lie between different scores, a label depends on the mechanism and on chance only; a problem whose score has few values has fewer classes."""
        self.ties = ties
        if not unseal and set(families) & set(SEALED):
            raise PermissionError("these families are sealed until the final examination")
        self.key, self.families, self._noise, self.dev, self.B = key, tuple(families), noise, key.device, len(key)
        u, n, i = (lambda f: lambda name, *s: f(key, ("world", name), *s))(KE.uniform), (lambda f: lambda name, *s: f(key, ("world", name), *s))(KE.normal), lambda name, hi, *s: KE.integers(key, ("world", name), hi, *s)
        self.fam, self.style, self.k = i("family", len(families)), i("style", len(STYLES)), 2 + i("classes", 3)
        self.noise = torch.tensor(noise, device=self.dev)[i("noise", len(noise))]
        ch, pl = 1 + i("channels", CH), 3 + i("places", L - 2)                                # how much of an example carries anything at all
        ch = torch.where(torch.tensor([f in ("lookup", "twohop", "lookupgate") for f in families], device=self.dev)[self.fam], CH, ch)      # these need keys and contents
        self.on = ((torch.arange(CH, device=self.dev)[None] < ch[:, None])[:, None] & (torch.arange(L, device=self.dev)[None] < pl[:, None])[:, :, None]).float()
        A = n("A", 4, 4)
        A = A / torch.linalg.matrix_norm(A, 2)[:, None, None] * (0.9 + 0.8 * u("a", 1, 1))
        some = lambda name, share: n(name, L, CH) * ((u(name + "?", L, CH) < share) | (u(name + "?", L, CH) == (u(name + "?", L, CH) + 9 * (1 - self.on)).flatten(1).min(1).values[:, None, None]))
        self.th = dict(w=some("w", 0.4), W1=n("W1", L * CH, 8) * 0.6, w2=n("w2", 8), at=(u("at", 3, 2) * pl[:, None, None]).long(), ch=(u("ch", 3, 2) * ch[:, None, None]).long(), sg=n("sg", 3), many=(u("many", 3) < 0.6).float(), c1=n("c1", CH),
                       c2=n("c2", CH), G1=n("G1", CH, 6), g0=n("g0", 6) * 0.7, g2=n("g2", 6), A=A, Bx=n("Bx", CH, 4) * 0.8, v=n("v", 4), Q=n("Q", 2, 2) * 1.5, val=n("val", CH), pl=(u("pl") * pl).long(), f1=some("f1", 0.25), f2=some("f2", 0.25),
                       pr=n("pr", 6, L, CH) * (u("pr?", 1, L, CH) < 0.4) * self.on[:, None], pc=i("pc", 4, 6), G3=n("G3", 2 * CH, 6), M=n("M", CH, CH) * 0.7, freq=1.5 + 2.0 * u("freq", 1), K2=n("K2", 2, 2) * 1.5, sym=n("sym", CH), tab=i("tab", 4, 4, 2),
                       rk=1 + i("rk", 2))
        s = self.score(self.examples("reference", REF)).sort(1).values
        cut = torch.stack([s.gather(1, (REF * (q + 1) / self.k.float()).long().clamp(max=REF - 1)[:, None])[:, 0] for q in range(3)], 1)
        self.cut = torch.where(torch.arange(1, 4, device=self.dev)[None] < self.k[:, None], cut, math.inf)
        if not ties:
            self._between(s)
        self.classes = torch.arange(4, device=self.dev)[None] < self.k[:, None]
        self.names = (u("names", 4) + 2.0 * ~self.classes).argsort(1)

    def _between(self, s):
        """Thresholds between different scores s [B, REF], sorted: for each the gap nearest to its share of the examples, one after the other; no gap left: one class less"""
        gap = s[:, 1:] - s[:, :-1] > 1e-3 * s.std(1, keepdim=True) / REF ** 0.5 + 1e-7
        at, last, cut = torch.arange(1, REF, device=self.dev)[None], torch.zeros(self.B, 1, device=self.dev), torch.full((self.B, 3), math.inf, device=self.dev)
        n = torch.zeros(self.B, dtype=torch.long, device=self.dev)
        for q in range(3):
            far = (at - REF * (q + 1) / self.k[:, None].float()).abs().masked_fill(~gap | (at <= last), math.inf)
            best, i = far.min(1)
            ok = (best < math.inf) & (q + 1 < self.k)
            cut.scatter_(1, n[:, None].clamp(max=2), torch.where(ok, (s.gather(1, i[:, None])[:, 0] + s.gather(1, i[:, None] + 1)[:, 0]) / 2, cut.gather(1, n[:, None].clamp(max=2))[:, 0])[:, None])
            last, n = torch.where(ok, i + 1.0, last[:, 0])[:, None], n + ok
        self.cut, self.k = cut, n + 1

    def pick(self, i):
        """The same problems again (forks), or some of them."""
        o = object.__new__(World)
        o.__dict__.update({k: v[i] if torch.is_tensor(v) else {a: b[i] for a, b in v.items()} if isinstance(v, dict) else v for k, v in self.__dict__.items()})
        o.B = len(o.key)
        return o

    def examples(self, name, n):
        z = lambda q, *s: KE.normal(self.key, ("rows", name, q), n, *s)
        x = z("x", L, CH)
        sy = torch.nn.functional.one_hot(KE.integers(self.key, ("rows", name, "symbol"), CH, n, L), CH) * 2.0 - 0.5 + 0.1 * x
        sm = torch.cat([x[:, :, :1], x[:, :, 1:] * 0.6 + x[:, :, :-1] * 0.8], 2)
        s = self.style[:, None, None, None]
        return torch.where(s == 0, x, torch.where(s == 1, sy, torch.where(s == 2, sm, x * torch.exp(0.5 * z("size", L, 1))))) * self.on[:, None]

    def score(self, x):
        out, f = torch.zeros(x.shape[:2], device=x.device), self.fam
        for j, name in enumerate(self.families):
            w = (f == j).nonzero()[:, 0]
            if len(w):
                out[w] = MECH[name](x[w], {k: v[w] for k, v in self.th.items()}).to(out.dtype)
        return out if not self.ties else out + 1e-4 * x[:, :, 0, 0]                                                    # so that discrete scores have no ties at the thresholds

    def answer(self, x, name):
        y = self.names.gather(1, (self.score(x)[..., None] > self.cut[:, None]).sum(2))
        u = KE.uniform(self.key, ("answer", name), x.shape[1], 2)
        return torch.where(u[..., 0] < self.noise[:, None], (u[..., 1] * self.k[:, None]).long(), y)

    def rows(self, name, n):
        x = self.examples(name, n)
        return pad(x), self.answer(x, name)

    def name(self, b):
        return self.families[int(self.fam[b])]


class Public:
    """What an investigator may touch: labelled rows, one paid portion after the other, and how many classes there are. It holds no judge."""

    def __init__(self, world, most=128, first=8, name="evidence"):
        self._X, self._y = world.rows(name, most)
        self.most, self.first, self.B, self.dev, self.classes, self.k = most, first, world.B, world.dev, world.classes, world.k

    def rows(self, n):
        """(X, y, present) of the first n [B] rows; what is not bought is not there."""
        m = int(n.max())
        on = torch.arange(m, device=self.dev)[None] < n[:, None]
        return self._X[:, :m] * on[..., None, None], torch.where(on, self._y[:, :m], 0), on

    def only(self, most):
        """The same evidence, of which no more than ``most`` rows can be bought: the rest stays unread for a later choice."""
        o = self.pick(torch.arange(self.B, device=self.dev))
        o._X, o._y, o.most = o._X[:, :most], o._y[:, :most], most
        return o

    def pick(self, i):
        o = object.__new__(Public)
        o.__dict__.update({k: v[i] if torch.is_tensor(v) else v for k, v in self.__dict__.items()})
        o.B = len(o._y)
        return o


class Judge:
    """Private: independent rows and absolute losses. Lives outside the researcher."""

    def __init__(self, world, q=256, name="judge"):
        self.X, self.y = world.rows(name, q)

    def loss(self, logp, prob=None):
        """logp [M, q, classes] of learners for the problems ``prob`` -> [M]"""
        y = self.y if prob is None else self.y[prob]
        return -logp.gather(2, y[..., None])[..., 0].mean(1)


def pad(x):
    return torch.nn.functional.pad(x, (0, H - x.shape[-1]))


def _g(x, p):
    return (torch.tanh(x @ p["G1"][:, None] + p["g0"][:, None, None]) * p["g2"][:, None, None]).sum(-1)


def _take(x, i):
    return x.gather(2, i[..., None, None].expand(-1, -1, 1, x.shape[-1]))[:, :, 0]


def _look(x, p):
    q = x[:, :, 0, :2] @ p["Q"]
    return ((x[:, :, 1:, :2] * q[:, :, None]).sum(-1)).argmax(2) + 1


def _dot(x, w):
    return (x * w[:, None]).sum((-1, -2))


def _gate(x, p):
    return (_take(x, p["pl"][:, None].expand(-1, x.shape[1])) * p["c1"][:, None]).sum(-1) > 0


def _leaky(x, p):
    h = torch.zeros(*x.shape[:2], 4, device=x.device)
    for t in range(L):
        h = torch.tanh(h @ p["A"] + x[:, :, t] @ p["Bx"])
    return (h * p["v"][:, None]).sum(-1)


def _pairs(x, p):
    f = x.flatten(2)
    ix = p["at"] * CH + p["ch"]
    v = f.gather(2, ix.flatten(1)[:, None].expand(-1, x.shape[1], -1)).unflatten(2, (3, 2)).prod(-1)
    return (v * p["sg"][:, None] * torch.cat([torch.ones_like(p["many"][:, :1]), p["many"][:, 1:]], 1)[:, None]).sum(-1)


def _proto(x, p):
    d = ((x[:, :, None] - p["pr"][:, None] * 1.5).square() * (p["pr"][:, None] != 0)).sum((-1, -2))
    return p["pc"].gather(1, d.argmin(2)).float()


def _automaton(x, p):
    s, st = ((x * p["sym"][:, None, None]).sum(-1) > 0).long(), torch.zeros(x.shape[:2], dtype=torch.long, device=x.device)
    for t in range(L):
        st = p["tab"].flatten(1).gather(1, st * 2 + s[:, :, t])
    return p["v"].gather(1, st)


def _two(x, p):
    i = _look(x, p)
    q = _take(x, i)[..., 2:] @ p["K2"]
    j = ((x[..., :2] * q[:, :, None]).sum(-1)).argmax(2)
    return (_take(x, j) * p["val"][:, None]).sum(-1)


_sc = lambda x, w: (x * w[:, None, None]).sum(-1)
MECH = {
    "linear": lambda x, p: _dot(x, p["w"]),
    "mlp": lambda x, p: (torch.tanh(x.flatten(2) @ p["W1"]) * p["w2"][:, None]).sum(-1),
    "pairs": _pairs,
    "sets": lambda x, p: _g(x, p).mean(2),
    "extreme": lambda x, p: _g(x, p).amax(2),
    "leaky": _leaky,
    "lookup": lambda x, p: (_take(x, _look(x, p)) * torch.cat([p["val"][:, :2] * 0, p["val"][:, 2:]], 1)[:, None]).sum(-1),
    "gate": lambda x, p: torch.where(_gate(x, p), _dot(x, p["f1"]), _dot(x, p["f2"])),
    "prototypes": _proto,
    "bigram": lambda x, p: (torch.tanh(torch.cat([x[:, :, :-1], x[:, :, 1:]], -1) @ p["G3"][:, None] + p["g0"][:, None, None]) * p["g2"][:, None, None]).sum(-1).amax(2),
    "relation": lambda x, p: torch.tanh((x @ p["M"][:, None]) @ x.transpose(2, 3)).triu(1).sum((-1, -2)),
    "twohop": _two,
    "select": lambda x, p: _sc(_take(x, _sc(x, p["c1"]).argmax(2))[:, :, None], p["c2"])[:, :, 0],
    "order": lambda x, p: (_sc(x, p["c1"]).argmax(2) - _sc(x, p["c2"]).argmax(2)).float(),
    "waves": lambda x, p: torch.sin(p["freq"] * _dot(x, p["f1"])),
    "automaton": _automaton,
    "lookupgate": lambda x, p: torch.where(_gate(x, p), (_take(x, _look(x, p)) * p["val"][:, None]).sum(-1), _sc(x, p["c2"]).mean(2) * 2),
    "rank": lambda x, p: _sc(x, p["c1"]).sort(2, descending=True).values.gather(2, p["rk"][:, None, None].expand(-1, x.shape[1], 1))[..., 0],
    "compare": lambda x, p: _sc(x[:, :, :L // 2], p["c1"]).amax(2) - _sc(x[:, :, L // 2:], p["c1"]).amax(2),
}
