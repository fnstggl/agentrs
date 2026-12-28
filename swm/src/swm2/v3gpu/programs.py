"""Practice without end: the hidden mechanism is a random program of the graph language with random numbers in it (graph.py: randomly), its answer a random direction of what it computes. Everything else is as in ``worlds``:
how examples look, how many places and channels carry anything, thresholds between different scores, names of the classes, a share of random answers. Nobody wrote these mechanisms and none has a name. The open and the sealed
mechanisms of ``worlds`` were not consulted; that the language can express something like them is a property of the language."""
import torch

from . import graph as G, keyed as KE, worlds as W


class Programs(W.World):
    def __init__(self, key, noise=(0.0, 0.05, 0.1), tries=3):
        """``tries``: programs drawn a problem; the first whose answer is neither constant nor nearly a two-valued rarity counts; if there is none the first (about 5% of the problems then have one class and teach nothing)"""
        B = len(key)
        k = KE.sub(KE.mix(key + KE.phase("programs")), tries)
        g = G.randomly(k, name="mechanism")
        P = G.fresh(k, 1, "mechanism")
        u = torch.exp(1.4 * KE.uniform(k, "size"))                                           # one to four times the ordinary size of the maps: from nearly linear to sharp
        P = G.Params({a: v if a in ("O", "Ob") or not a.endswith("b") else v + 0.5 * KE.normal(k, ("offset", a), *v.shape[1:]) for a, v in P.items()})
        P = G.Params({a: v * u.view(-1, *(1,) * (v.dim() - 1)) if a != "O" else v for a, v in P.items()})
        self._g, self._P, self._tries, self._which = g, P, tries, None
        self._plan = G.Plan(g, torch.arange(B, device=key.device).repeat_interleave(tries), B, check=False)
        super().__init__(key, ("linear",), noise, ties=False)

    def score(self, x):
        z = []
        for part in W.pad(x).split(512, 1):
            z.append(self._plan.forward(self._P, part)[..., 0].float())
        z = torch.cat(z, 1).view(self.B, self._tries, -1).nan_to_num(0.0, 0.0, 0.0).clamp(-1e6, 1e6)
        if self._which is None:                                                              # decided once, on the examples that fix the thresholds
            s = z.sort(2).values
            n = s.shape[2]
            mid = s[:, :, int(0.8 * n)] - s[:, :, int(0.2 * n)]
            self._which = (mid > 1e-4 * (1 + s.abs().amax(2))).float().argmax(1)
        return z[torch.arange(self.B, device=x.device), self._which]

    def name(self, b):
        return "program"

    def pick(self, i):
        raise NotImplementedError("practice only: these problems are not forked")


class Both:
    """Problems of two worlds one after the other, as one"""

    def __init__(self, *worlds):
        self.worlds, self.B, self.dev = worlds, sum(w.B for w in worlds), worlds[0].dev
        self.k, self.classes = torch.cat([w.k for w in worlds]), torch.cat([w.classes for w in worlds])

    def rows(self, name, n):
        X, y = zip(*(w.rows(name, n) for w in self.worlds))
        return torch.cat(X), torch.cat(y)


def problems(seed, B, share, families=W.TRAIN, noise=(0.0, 0.05, 0.1), q=64, most=128, first=8, ties=False):
    """Like ``teach.problems``; the last ``share`` of the problems are programs"""
    key, m = KE.keys(seed, B), round(B * share)
    parts = ([W.World(key[:B - m], families, noise, ties=ties)] if m < B else []) + ([Programs(key[B - m:], noise)] if m else [])
    w = Both(*parts)
    return key, w, W.Public(w, most, first), W.Judge(w, q, "practice judge")
